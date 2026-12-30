#include "runtime/ffn.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/cpu_nvfp4.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"

#include <algorithm>
#include <vector>

namespace smiddy::runtime {

void DenseMlp::free_all() {
  gate_up_proj.free_all();
  gate_proj.free_all();
  up_proj.free_all();
  down_proj.free_all();
  enabled = false;
}

bool DenseMlp::has_offloaded_weights() const {
  return enabled && (gate_proj.offloaded || up_proj.offloaded ||
                     gate_up_proj.offloaded || down_proj.offloaded);
}

const LinearProj* DenseMlp::first_offloaded_nvfp4() const {
  if (!enabled) return nullptr;
  if (has_fused_gate_up) {
    if (gate_up_proj.offloaded && gate_up_proj.is_nvfp4) return &gate_up_proj;
    if (down_proj.offloaded && down_proj.is_nvfp4) return &down_proj;
  } else {
    if (gate_proj.offloaded && gate_proj.is_nvfp4) return &gate_proj;
    if (up_proj.offloaded && up_proj.is_nvfp4) return &up_proj;
    if (down_proj.offloaded && down_proj.is_nvfp4) return &down_proj;
  }
  return nullptr;
}

cudaError_t DenseMlp::run(
    RuntimeContext& ctx,
    int M,
    DensePrefetchState& pf,
    const LinearProj* next_layer_pf) const {
  cudaError_t ce = cudaSuccess;
  const bool cpu_fused_mlp =
      (M >= 1 && M <= RuntimeContext::kMaxVerifyM && !ctx.in_graph_capture &&
       ctx.cpu_offload_gemv && ctx.cpu_pool != nullptr &&
       ctx.h_cpu_in != nullptr && ctx.h_cpu_out != nullptr &&
       down_proj.offloaded && down_proj.is_nvfp4 && down_proj.h_raw_parts == 1 &&
       ((has_fused_gate_up && gate_up_proj.offloaded && gate_up_proj.is_nvfp4 && gate_up_proj.h_raw_parts == 2) ||
        (!has_fused_gate_up && gate_proj.offloaded && gate_proj.is_nvfp4 && gate_proj.h_raw_parts == 1 &&
         up_proj.offloaded && up_proj.is_nvfp4 && up_proj.h_raw_parts == 1)));
  if (cpu_fused_mlp) {
    ce = cudaMemcpyAsync(ctx.h_cpu_in, ctx.h, static_cast<size_t>(M) * ctx.mc.hidden_size * 2,
                         cudaMemcpyDeviceToHost, ctx.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
    if (ce == cudaSuccess) {
      cpu::bf16_to_f32(ctx.h_cpu_in, ctx.cpu_x_f32.data(), M * ctx.mc.hidden_size);
      const uint8_t* gb = has_fused_gate_up ? gate_up_proj.h_raw_b[0] : gate_proj.h_raw_b[0];
      const uint8_t* gs = has_fused_gate_up ? gate_up_proj.h_raw_s[0] : gate_proj.h_raw_s[0];
      float gpts = has_fused_gate_up ? gate_up_proj.h_raw_pts[0] : gate_proj.h_raw_pts[0];
      const uint8_t* ub = has_fused_gate_up ? gate_up_proj.h_raw_b[1] : up_proj.h_raw_b[0];
      const uint8_t* us = has_fused_gate_up ? gate_up_proj.h_raw_s[1] : up_proj.h_raw_s[0];
      float upts = has_fused_gate_up ? gate_up_proj.h_raw_pts[1] : up_proj.h_raw_pts[0];
      if (M == 1) {
        cpu::nvfp4_dense_mlp_f32(
            *ctx.cpu_pool, ctx.cpu_x_f32.data(),
            gb, gs, gpts, ub, us, upts,
            down_proj.h_raw_b[0], down_proj.h_raw_s[0], down_proj.h_raw_pts[0],
            ctx.cpu_mid_f32.data(), ctx.cpu_y_f32.data(),
            ctx.mc.hidden_size, ctx.mc.ffn_dim, ctx.use_geglu);
      } else {
        cpu::nvfp4_dense_mlp_batch_f32(
            *ctx.cpu_pool, ctx.cpu_x_f32.data(), M,
            gb, gs, gpts, ub, us, upts,
            down_proj.h_raw_b[0], down_proj.h_raw_s[0], down_proj.h_raw_pts[0],
            ctx.cpu_mid_f32.data(), ctx.cpu_y_f32.data(),
            ctx.mc.hidden_size, ctx.mc.ffn_dim, ctx.use_geglu);
      }
      cpu::f32_to_bf16(ctx.cpu_y_f32.data(), ctx.h_cpu_out, M * ctx.mc.hidden_size);
      ce = cudaMemcpyAsync(ctx.mlp_out, ctx.h_cpu_out, static_cast<size_t>(M) * ctx.mc.hidden_size * 2,
                           cudaMemcpyHostToDevice, ctx.stream);
    }
    return ce;
  }

  if (pf.enabled && has_fused_gate_up) {
    bool gu_off = gate_up_proj.offloaded && gate_up_proj.is_nvfp4;
    bool dn_off = down_proj.offloaded && down_proj.is_nvfp4;
    if (gu_off && pf.pf_proj == &gate_up_proj) {
      int gu_slot = pf.pf_slot;
      int dn_slot = gu_slot ^ 1;
      pf.pf_proj = nullptr;
      if (dn_off) {
        ce = prefetch_dense_nvfp4(ctx, down_proj, dn_slot);
      } else if (next_layer_pf != nullptr) {
        ce = prefetch_dense_nvfp4(ctx, *next_layer_pf, dn_slot);
        if (ce == cudaSuccess) { pf.pf_proj = next_layer_pf; pf.pf_slot = dn_slot; }
      }
      if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, gate_up_proj, gu_slot, ctx.h, ctx.gate_buf);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream);
      }
      if (dn_off) {
        if (ce == cudaSuccess && next_layer_pf != nullptr) {
          ce = prefetch_dense_nvfp4(ctx, *next_layer_pf, gu_slot);
          if (ce == cudaSuccess) { pf.pf_proj = next_layer_pf; pf.pf_slot = gu_slot; }
        }
        if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, down_proj, dn_slot, ctx.mid_buf, ctx.mlp_out);
      } else if (ce == cudaSuccess) {
        ce = run_linear(ctx, down_proj, ctx.mid_buf, ctx.mlp_out, M);
      }
      return ce;
    }
    if (!gu_off && dn_off && pf.pf_proj == &down_proj) {
      int dn_slot = pf.pf_slot;
      int next_slot = dn_slot ^ 1;
      pf.pf_proj = nullptr;
      ce = run_linear(ctx, gate_up_proj, ctx.h, ctx.gate_buf, M);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream);
      }
      if (ce == cudaSuccess && next_layer_pf != nullptr) {
        ce = prefetch_dense_nvfp4(ctx, *next_layer_pf, next_slot);
        if (ce == cudaSuccess) { pf.pf_proj = next_layer_pf; pf.pf_slot = next_slot; }
      }
      if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, down_proj, dn_slot, ctx.mid_buf, ctx.mlp_out);
      return ce;
    }
    ce = run_linear(ctx, gate_up_proj, ctx.h, ctx.gate_buf, M);
    if (ce == cudaSuccess) {
      ce = ctx.use_geglu
          ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream)
          : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream);
    }
    if (ce == cudaSuccess) ce = run_linear(ctx, down_proj, ctx.mid_buf, ctx.mlp_out, M);
    return ce;
  }

  if (has_fused_gate_up) {
    ce = run_linear(ctx, gate_up_proj, ctx.h, ctx.gate_buf, M);
    if (ce == cudaSuccess) {
      ce = ctx.use_geglu
          ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream)
          : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream);
    }
  } else {
    ce = run_linear(ctx, gate_proj, ctx.h, ctx.gate_buf, M);
    if (ce == cudaSuccess) ce = run_linear(ctx, up_proj, ctx.h, ctx.up_buf, M);
    if (ce == cudaSuccess) {
      ce = ctx.use_geglu
          ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream)
          : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, M, ctx.mc.ffn_dim, ctx.stream);
    }
  }
  if (ce == cudaSuccess) ce = run_linear(ctx, down_proj, ctx.mid_buf, ctx.mlp_out, M);
  return ce;
}

void RoutedMoeMlp::free_all() {
  moe.free_all();
}

cudaError_t RoutedMoeMlp::run(RuntimeContext& ctx, int li, int M) const {
  int E = moe.E;
  int tk = moe.top_k;
  int n_assign = M * tk;
  cudaError_t ce = cuda::generic_bf16_linear(
      ctx.h, moe.router_w, ctx.router_logits_bf16, M, E, ctx.mc.hidden_size, ctx.stream);
  if (ce == cudaSuccess) {
    ce = cuda::generic_moe_router_topk_bf16(
        ctx.router_logits_bf16, ctx.d_topk_ids, ctx.d_topk_weights, M, E, tk, ctx.mc.norm_topk_prob, ctx.stream);
  }
  if (M == 1 && moe.is_nvfp4 && !moe.offloaded && ce == cudaSuccess) {
    if (moe.fused_gate_up) {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.h,
          reinterpret_cast<const uint4*>(moe.gate_up_b),
          reinterpret_cast<const uint4*>(moe.gate_up_s),
          moe.gate_up_s2,
          ctx.d_topk_ids,
          tk,
          moe.gu_b_bytes / 16,
          moe.gu_s_bytes / 16,
          false,
          ctx.gate_buf,
          2 * moe.moe_ffn,
          moe.H,
          ctx.stream,
          moe.gu_s_base);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, tk, moe.moe_ffn, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, tk, moe.moe_ffn, ctx.stream);
      }
    } else {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.h,
          reinterpret_cast<const uint4*>(moe.gate_b),
          reinterpret_cast<const uint4*>(moe.gate_s),
          moe.gate_s2,
          ctx.d_topk_ids,
          tk,
          moe.gu_b_bytes / 16,
          moe.gu_s_bytes / 16,
          false,
          ctx.gate_buf,
          moe.moe_ffn,
          moe.H,
          ctx.stream,
          moe.g_s_base);
      if (ce == cudaSuccess) {
        ce = cuda::marlin_w4a16_moe_decode(
            ctx.h,
            reinterpret_cast<const uint4*>(moe.up_b),
            reinterpret_cast<const uint4*>(moe.up_s),
            moe.up_s2,
            ctx.d_topk_ids,
            tk,
            moe.gu_b_bytes / 16,
            moe.gu_s_bytes / 16,
            false,
            ctx.up_buf,
            moe.moe_ffn,
            moe.H,
            ctx.stream,
            moe.u_s_base);
      }
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, tk, moe.moe_ffn, ctx.stream)
            : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, tk, moe.moe_ffn, ctx.stream);
      }
    }
    if (ce == cudaSuccess) {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.mid_buf,
          reinterpret_cast<const uint4*>(moe.down_b),
          reinterpret_cast<const uint4*>(moe.down_s),
          moe.down_s2,
          ctx.d_topk_ids,
          tk,
          moe.dn_b_bytes / 16,
          moe.dn_s_bytes / 16,
          true,
          ctx.exp_out_buf,
          moe.H,
          moe.moe_ffn,
          ctx.stream,
          moe.dn_s_base);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_moe_reduce_weighted_bf16(
          ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream);
    }
    return ce;
  }

  if (ce == cudaSuccess) {
    ce = cudaMemcpyAsync(ctx.h_topk_ids_pin, ctx.d_topk_ids, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = cudaMemcpyAsync(ctx.h_topk_weights_pin, ctx.d_topk_weights, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
  }
  if (M == 1 && ce == cudaSuccess) {
    ce = cudaStreamSynchronize(ctx.stream);
    if (ce == cudaSuccess && moe.is_nvfp4 && moe.offloaded && !ctx.in_graph_capture &&
        ctx.cpu_offload_moe && ctx.cpu_pool != nullptr && !moe.h_raw_gate_b.empty() &&
        ctx.h_cpu_in != nullptr && ctx.h_cpu_out != nullptr) {
      const bool has_lru = (ctx.dma_stream != nullptr && moe.fused_gate_up &&
                            ctx.exp_cache_slots >= tk && !ctx.exp_dma_ev.empty());
      const int base_e = li * moe.E;
      int action[64];
      bool any_cpu = false;
      bool any_dma_warm = false;
      ctx.cpu_moe_descs.clear();
      for (int k = 0; k < tk; ++k) {
        int e_id = ctx.h_topk_ids_pin[k];
        if (has_lru) {
          int s = ctx.exp_to_slot[base_e + e_id];
          if (s >= 0) {
            ctx.slot_last_use[s] = ++ctx.lru_clock;
            ctx.lru_use_slot[k] = s;
            ctx.lru_slot_pin[s] = 1;
            action[k] = 0;
            ++ctx.lru_hits;
            continue;
          }
          int empty_s = -1;
          for (int sc = 0; sc < ctx.exp_cache_slots; ++sc) {
            if (ctx.slot_layer[sc] < 0 && !ctx.lru_slot_pin[sc]) { empty_s = sc; break; }
          }
          if (empty_s >= 0) {
            ctx.slot_layer[empty_s] = li;
            ctx.slot_exp[empty_s] = e_id;
            ctx.slot_last_use[empty_s] = ++ctx.lru_clock;
            ctx.exp_to_slot[base_e + e_id] = empty_s;
            ctx.lru_use_slot[k] = empty_s;
            ctx.lru_slot_pin[empty_s] = 1;
            action[k] = 1;
            any_dma_warm = true;
            ++ctx.lru_misses;
            continue;
          }
        }
        action[k] = 2;
        any_cpu = true;
        ++ctx.lru_misses;
        cpu::MoeCpuExpertDesc d;
        d.gate_b = moe.h_raw_gate_b[e_id];
        d.gate_s = moe.h_raw_gate_s[e_id];
        d.gate_pts = moe.h_raw_gate_pts[e_id];
        d.up_b = moe.h_raw_up_b[e_id];
        d.up_s = moe.h_raw_up_s[e_id];
        d.up_pts = moe.h_raw_up_pts[e_id];
        d.down_b = moe.h_raw_down_b[e_id];
        d.down_s = moe.h_raw_down_s[e_id];
        d.down_pts = moe.h_raw_down_pts[e_id];
        d.router_weight = ctx.h_topk_weights_pin[k];
        ctx.cpu_moe_descs.push_back(d);
      }
      if (any_cpu) {
        ce = cudaMemcpyAsync(ctx.h_cpu_in, ctx.h, static_cast<size_t>(ctx.mc.hidden_size) * 2,
                             cudaMemcpyDeviceToHost, ctx.stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
      }
      if (any_dma_warm && ce == cudaSuccess) {
        ce = cudaEventRecord(ctx.cache_evict_ev, ctx.stream);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.dma_stream, ctx.cache_evict_ev, 0);
        for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
          if (action[k] != 1) continue;
          size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
          uint8_t* dst = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_use_slot[k]) * ctx.exp_cache_stride;
          ce = cudaMemcpyAsync(
              dst,
              moe.h_exp_packed + es * moe.exp_packed_stride,
              moe.exp_packed_stride,
              cudaMemcpyHostToDevice,
              ctx.dma_stream);
          if (ce == cudaSuccess) ce = cudaEventRecord(ctx.exp_dma_ev[k], ctx.dma_stream);
        }
      }
      auto run_cached_exp = [&](int k, bool overwrite) -> cudaError_t {
        size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
        const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_use_slot[k]) * ctx.exp_cache_stride;
        cudaError_t re = cuda::marlin_w4a16_linear(
            ctx.h,
            reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
            reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
            moe.gate_up_s2 + es, false, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
        if (re == cudaSuccess) {
          re = ctx.use_geglu
              ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
        }
        if (re == cudaSuccess) {
          re = cuda::marlin_w4a16_linear(
              ctx.mid_buf,
              reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
              reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
              moe.down_s2 + es, false, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
        }
        if (re == cudaSuccess) {
          re = cuda::generic_weighted_add_bf16(
              ctx.exp_out_buf, ctx.h_topk_weights_pin[k], ctx.mlp_out, ctx.mc.hidden_size, overwrite, ctx.stream);
        }
        return re;
      };
      bool first_accum = true;
      for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
        if (action[k] != 0) continue;
        ce = run_cached_exp(k, first_accum);
        first_accum = false;
      }
      if (any_cpu && ce == cudaSuccess) {
        cpu::bf16_to_f32(ctx.h_cpu_in, ctx.cpu_x_f32.data(), ctx.mc.hidden_size);
        cpu::nvfp4_moe_misses_f32(
            *ctx.cpu_pool, ctx.cpu_x_f32.data(), static_cast<int>(ctx.cpu_moe_descs.size()),
            ctx.cpu_moe_descs.data(), ctx.cpu_mid_f32.data(), ctx.cpu_y_f32.data(),
            moe.H, moe.moe_ffn, ctx.use_geglu);
        cpu::f32_to_bf16(ctx.cpu_y_f32.data(), ctx.h_cpu_out, ctx.mc.hidden_size);
      }
      for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
        if (action[k] != 1) continue;
        ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[k], 0);
        if (ce == cudaSuccess) ce = run_cached_exp(k, first_accum);
        first_accum = false;
      }
      if (any_cpu && ce == cudaSuccess) {
        if (first_accum) {
          ce = cudaMemcpyAsync(ctx.mlp_out, ctx.h_cpu_out, static_cast<size_t>(ctx.mc.hidden_size) * 2,
                               cudaMemcpyHostToDevice, ctx.stream);
          first_accum = false;
        } else {
          ce = cudaMemcpyAsync(ctx.exp_out_buf, ctx.h_cpu_out, static_cast<size_t>(ctx.mc.hidden_size) * 2,
                               cudaMemcpyHostToDevice, ctx.stream);
          if (ce == cudaSuccess) {
            ce = cuda::generic_weighted_add_bf16(
                ctx.exp_out_buf, 1.0f, ctx.mlp_out, ctx.mc.hidden_size, false, ctx.stream);
          }
        }
      }
      if (has_lru) {
        for (int k = 0; k < tk; ++k) {
          if (action[k] == 0 || action[k] == 1) ctx.lru_slot_pin[ctx.lru_use_slot[k]] = 0;
        }
      }
      return ce;
    }

    if (ce == cudaSuccess && moe.is_nvfp4 && moe.offloaded && ctx.dma_stream != nullptr && moe.fused_gate_up) {
      if (ctx.exp_cache_slots >= tk && !ctx.exp_dma_ev.empty()) {
        const int base_e = li * moe.E;
        bool any_miss = false;
        for (int k = 0; k < tk; ++k) {
          int e_id = ctx.h_topk_ids_pin[k];
          int s = ctx.exp_to_slot[base_e + e_id];
          if (s >= 0) {
            ctx.slot_last_use[s] = ++ctx.lru_clock;
            ctx.lru_use_slot[k] = s;
            ctx.lru_need_dma[k] = 0;
            ctx.lru_slot_pin[s] = 1;
            ++ctx.lru_hits;
          } else {
            ctx.lru_use_slot[k] = -1;
            ctx.lru_need_dma[k] = 1;
            any_miss = true;
            ++ctx.lru_misses;
          }
        }
        if (any_miss) {
          for (int k = 0; k < tk; ++k) {
            if (!ctx.lru_need_dma[k]) continue;
            int victim = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int s = 0; s < ctx.exp_cache_slots; ++s) {
              if (ctx.lru_slot_pin[s]) continue;
              if (ctx.slot_last_use[s] < best_ts) {
                best_ts = ctx.slot_last_use[s];
                victim = s;
              }
            }
            int old_l = ctx.slot_layer[victim];
            int old_e = ctx.slot_exp[victim];
            if (old_l >= 0 && old_e >= 0) {
              ctx.exp_to_slot[old_l * moe.E + old_e] = -1;
            }
            int e_id = ctx.h_topk_ids_pin[k];
            ctx.slot_layer[victim] = li;
            ctx.slot_exp[victim] = e_id;
            ctx.slot_last_use[victim] = ++ctx.lru_clock;
            ctx.exp_to_slot[base_e + e_id] = victim;
            ctx.lru_use_slot[k] = victim;
            ctx.lru_slot_pin[victim] = 1;
          }
          ce = cudaEventRecord(ctx.cache_evict_ev, ctx.stream);
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.dma_stream, ctx.cache_evict_ev, 0);
          for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
            if (!ctx.lru_need_dma[k]) continue;
            size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
            uint8_t* dst = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_use_slot[k]) * ctx.exp_cache_stride;
            ce = cudaMemcpyAsync(
                dst,
                moe.h_exp_packed + es * moe.exp_packed_stride,
                moe.exp_packed_stride,
                cudaMemcpyHostToDevice,
                ctx.dma_stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(ctx.exp_dma_ev[k], ctx.dma_stream);
          }
        }
        auto run_cached_exp = [&](int k, bool overwrite) -> cudaError_t {
          size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
          const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_use_slot[k]) * ctx.exp_cache_stride;
          cudaError_t re = cuda::marlin_w4a16_linear(
              ctx.h,
              reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
              reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
              moe.gate_up_s2 + es, false, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
          if (re == cudaSuccess) {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::marlin_w4a16_linear(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                moe.down_s2 + es, false, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
          }
          if (re == cudaSuccess) {
            re = cuda::generic_weighted_add_bf16(
                ctx.exp_out_buf, ctx.h_topk_weights_pin[k], ctx.mlp_out, ctx.mc.hidden_size, overwrite, ctx.stream);
          }
          return re;
        };
        bool first_accum = true;
        for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
          if (ctx.lru_need_dma[k]) continue;
          ce = run_cached_exp(k, first_accum);
          first_accum = false;
        }
        for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
          if (!ctx.lru_need_dma[k]) continue;
          ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[k], 0);
          if (ce == cudaSuccess) ce = run_cached_exp(k, first_accum);
          first_accum = false;
        }
        for (int k = 0; k < tk; ++k) {
          ctx.lru_slot_pin[ctx.lru_use_slot[k]] = 0;
        }
        return ce;
      }

      auto prefetch_packed = [&](int e_id, int slot) -> cudaError_t {
        size_t es = static_cast<size_t>(e_id);
        cudaError_t pe = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
        if (pe == cudaSuccess) {
          pe = cudaMemcpyAsync(
              ctx.d_exp_packed[slot],
              moe.h_exp_packed + es * moe.exp_packed_stride,
              moe.exp_packed_stride,
              cudaMemcpyHostToDevice,
              ctx.dma_stream);
        }
        if (pe == cudaSuccess) pe = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
        return pe;
      };
      ce = prefetch_packed(ctx.h_topk_ids_pin[0], 0);
      for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
        int slot = k & 1;
        if (k + 1 < tk) {
          ce = prefetch_packed(ctx.h_topk_ids_pin[k + 1], (k + 1) & 1);
        }
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
        size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
        const uint8_t* rec = ctx.d_exp_packed[slot];
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a16_linear(
              ctx.h,
              reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
              reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
              moe.gate_up_s2 + es, false, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
        }
        if (ce == cudaSuccess) {
          ce = ctx.use_geglu
              ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a16_linear(
              ctx.mid_buf,
              reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
              reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
              moe.down_s2 + es, false, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_weighted_add_bf16(
              ctx.exp_out_buf, ctx.h_topk_weights_pin[k], ctx.mlp_out, ctx.mc.hidden_size, k == 0, ctx.stream);
        }
      }
      return ce;
    }

    if (ce == cudaSuccess && moe.is_nvfp4 && moe.offloaded && ctx.dma_stream != nullptr && ctx.d_exp_b[0][0] != nullptr) {
      auto prefetch_exp = [&](int e_id, int slot) -> cudaError_t {
        size_t es = static_cast<size_t>(e_id);
        cudaError_t pe = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_b[slot][0], moe.h_gate_b + es * moe.gu_b_bytes, moe.gu_b_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_s[slot][0], moe.h_gate_s + es * moe.gu_s_bytes, moe.gu_s_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_b[slot][1], moe.h_up_b + es * moe.gu_b_bytes, moe.gu_b_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_s[slot][1], moe.h_up_s + es * moe.gu_s_bytes, moe.gu_s_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_b[slot][2], moe.h_down_b + es * moe.dn_b_bytes, moe.dn_b_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaMemcpyAsync(ctx.d_exp_s[slot][2], moe.h_down_s + es * moe.dn_s_bytes, moe.dn_s_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
        if (pe == cudaSuccess) pe = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
        return pe;
      };
      ce = prefetch_exp(ctx.h_topk_ids_pin[0], 0);
      for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
        int slot = k & 1;
        if (k + 1 < tk) {
          ce = prefetch_exp(ctx.h_topk_ids_pin[k + 1], (k + 1) & 1);
        }
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
        size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a16_linear(
              ctx.h, reinterpret_cast<const uint4*>(ctx.d_exp_b[slot][0]), reinterpret_cast<const uint4*>(ctx.d_exp_s[slot][0]),
              moe.gate_s2 + es, false, ctx.gate_buf, 1, moe.moe_ffn, moe.H, ctx.stream, moe.g_s_base);
        }
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a16_linear(
              ctx.h, reinterpret_cast<const uint4*>(ctx.d_exp_b[slot][1]), reinterpret_cast<const uint4*>(ctx.d_exp_s[slot][1]),
              moe.up_s2 + es, false, ctx.up_buf, 1, moe.moe_ffn, moe.H, ctx.stream, moe.u_s_base);
        }
        if (ce == cudaSuccess) {
          ce = ctx.use_geglu
              ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a16_linear(
              ctx.mid_buf, reinterpret_cast<const uint4*>(ctx.d_exp_b[slot][2]), reinterpret_cast<const uint4*>(ctx.d_exp_s[slot][2]),
              moe.down_s2 + es, false, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_weighted_add_bf16(
              ctx.exp_out_buf, ctx.h_topk_weights_pin[k], ctx.mlp_out, ctx.mc.hidden_size, k == 0, ctx.stream);
        }
      }
      return ce;
    }

    if (ce == cudaSuccess) {
      for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
        int e = ctx.h_topk_ids_pin[k];
        if (moe.fused_gate_up) {
          ce = run_expert_proj(ctx, moe, e, 3, ctx.h, ctx.gate_buf, 1);
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
          }
        } else {
          ce = run_expert_proj(ctx, moe, e, 0, ctx.h, ctx.gate_buf, 1);
          if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 1, ctx.h, ctx.up_buf, 1);
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
          }
        }
        if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 2, ctx.mid_buf, ctx.exp_out_buf, 1);
        if (ce == cudaSuccess) {
          ce = cuda::generic_weighted_add_bf16(
              ctx.exp_out_buf, ctx.h_topk_weights_pin[k], ctx.mlp_out, ctx.mc.hidden_size, k == 0, ctx.stream);
        }
      }
    }
    return ce;
  }

  // Prefill / multi-token grouped MoE path.
  if (ce == cudaSuccess) {
    ce = cudaMemsetAsync(ctx.mlp_out, 0, size_t(M) * ctx.mc.hidden_size * sizeof(__nv_bfloat16), ctx.stream);
  }
  if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
  if (ce == cudaSuccess) {
    struct Assign { int32_t e; int32_t m; float w; };
    std::vector<Assign> assigns(n_assign);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < tk; ++k) {
        int idx = m * tk + k;
        assigns[idx] = {ctx.h_topk_ids_pin[idx], m, ctx.h_topk_weights_pin[idx]};
      }
    }
    std::sort(assigns.begin(), assigns.end(), [](const Assign& a, const Assign& b) {
      return (a.e != b.e) ? (a.e < b.e) : (a.m < b.m);
    });
    std::vector<int32_t> all_rids(n_assign);
    std::vector<float> all_ws(n_assign);
    for (int i = 0; i < n_assign; ++i) {
      all_rids[i] = assigns[i].m;
      all_ws[i] = assigns[i].w;
    }
    ce = cudaMemcpyAsync(ctx.d_exp_row_ids, all_rids.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(ctx.d_exp_weights, all_ws.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
    }

    int pos = 0;
    while (pos < n_assign && ce == cudaSuccess) {
      int e = assigns[pos].e;
      int end = pos + 1;
      while (end < n_assign && assigns[end].e == e) ++end;
      int n_tok = end - pos;
      const __nv_bfloat16* ein = ctx.h;
      if (!(M == 1 && n_tok == 1)) {
        ce = cuda::generic_gather_rows_bf16(
            ctx.h, ctx.d_exp_row_ids + pos, ctx.exp_in_buf, n_tok, ctx.mc.hidden_size, ctx.stream);
        ein = ctx.exp_in_buf;
      }
      if (moe.fused_gate_up) {
        if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 3, ein, ctx.gate_buf, n_tok);
        if (ce == cudaSuccess) {
          ce = ctx.use_geglu
              ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_tok, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_tok, moe.moe_ffn, ctx.stream);
        }
      } else {
        if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 0, ein, ctx.gate_buf, n_tok);
        if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 1, ein, ctx.up_buf, n_tok);
        if (ce == cudaSuccess) {
          ce = ctx.use_geglu
              ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_tok, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_tok, moe.moe_ffn, ctx.stream);
        }
      }
      if (ce == cudaSuccess) ce = run_expert_proj(ctx, moe, e, 2, ctx.mid_buf, ctx.exp_out_buf, n_tok);
      if (ce == cudaSuccess) {
        ce = cuda::generic_scatter_weighted_add_bf16(
            ctx.exp_out_buf, ctx.d_exp_row_ids + pos, ctx.d_exp_weights + pos,
            ctx.mlp_out, n_tok, ctx.mc.hidden_size, ctx.stream);
      }
      pos = end;
    }
  }
  return ce;
}

void ChannelMixer::free_all() {
  dense.free_all();
  moe.free_all();
}

bool ChannelMixer::has_offloaded_weights() const {
  return dense.has_offloaded_weights() || moe.has_offloaded_weights();
}

bool ChannelMixer::has_offloaded_dense_weights() const {
  return dense.has_offloaded_weights();
}

bool ChannelMixer::has_sync_moe() const {
  return moe.has_sync_moe();
}

const LinearProj* ChannelMixer::first_offloaded_dense_nvfp4() const {
  if (moe.enabled()) return nullptr;
  return dense.first_offloaded_nvfp4();
}

cudaError_t ChannelMixer::run(
    RuntimeContext& ctx,
    int li,
    int M,
    DensePrefetchState& pf,
    const LinearProj* next_layer_pf) const {
  if (moe.enabled()) {
    return moe.run(ctx, li, M);
  }
  return dense.run(ctx, M, pf, next_layer_pf);
}

}  // namespace smiddy::runtime
