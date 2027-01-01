#include "runtime/ffn.h"

#include "runtime/context.h"
#include "runtime/subop_prof.h"
#include "runtime/weights.h"
#include "smiddy/cpu_nvfp4.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"
#include "smiddy/ops_sm120.h"

#include <algorithm>
#include <atomic>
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
    const LinearProj* next_layer_pf,
    __nv_bfloat16* out_override) const {
  __nv_bfloat16* dst_out = out_override ? out_override : ctx.mlp_out;
  const int ffn_d = (ffn_dim_override > 0) ? ffn_dim_override : ctx.mc.ffn_dim;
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
      if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, gate_up_proj, gu_slot, ctx.h, ctx.gate_buf, M);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream);
      }
      if (dn_off) {
        if (ce == cudaSuccess && next_layer_pf != nullptr) {
          ce = prefetch_dense_nvfp4(ctx, *next_layer_pf, gu_slot);
          if (ce == cudaSuccess) { pf.pf_proj = next_layer_pf; pf.pf_slot = gu_slot; }
        }
        if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, down_proj, dn_slot, ctx.mid_buf, dst_out, M);
      } else if (ce == cudaSuccess) {
        ce = run_linear(ctx, down_proj, ctx.mid_buf, dst_out, M);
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
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream);
      }
      if (ce == cudaSuccess && next_layer_pf != nullptr) {
        ce = prefetch_dense_nvfp4(ctx, *next_layer_pf, next_slot);
        if (ce == cudaSuccess) { pf.pf_proj = next_layer_pf; pf.pf_slot = next_slot; }
      }
      if (ce == cudaSuccess) ce = run_prefetched_nvfp4(ctx, down_proj, dn_slot, ctx.mid_buf, dst_out, M);
      return ce;
    }
    ce = run_linear(ctx, gate_up_proj, ctx.h, ctx.gate_buf, M);
    if (ce == cudaSuccess) {
      ce = ctx.use_geglu
          ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream)
          : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, M, ffn_d, ctx.stream);
    }
    if (ce == cudaSuccess) ce = run_linear(ctx, down_proj, ctx.mid_buf, dst_out, M);
    return ce;
  }

  if (has_fused_gate_up) {
    static const bool fuse_shared_q =
        !(std::getenv("SMIDDY_FUSE_SHARED_QUANT") &&
          std::string(std::getenv("SMIDDY_FUSE_SHARED_QUANT")) == "0");
    const bool down_uses_splitk =
        (M >= 1 && M <= 16 && down_proj.N <= 512 && down_proj.K >= 2048 &&
         (down_proj.N % 64) == 0 && (down_proj.K % 64) == 0);
    const bool do_fused_fq =
        fuse_shared_q && !gate_up_proj.offloaded && !down_proj.offloaded &&
        can_w4a4_linear(ctx, down_proj, M) &&
        down_proj.K == ffn_d && (ffn_d & 15) == 0 && !down_uses_splitk;
    __nv_bfloat16* gate_dst =
        (out_override != nullptr && M <= RuntimeContext::kMaxVerifyM &&
         ctx.shared_gate_tmp != nullptr &&
         static_cast<size_t>(M) * 2ULL * ffn_d <= ctx.shared_gate_tmp_elems)
            ? ctx.shared_gate_tmp
            : ctx.gate_buf;
    __nv_bfloat16* mid_dst =
        (out_override != nullptr && M <= RuntimeContext::kMaxVerifyM &&
         ctx.shared_mid_tmp != nullptr &&
         static_cast<size_t>(M) * ffn_d <= ctx.shared_mid_tmp_elems)
            ? ctx.shared_mid_tmp
            : ctx.mid_buf;
    ce = run_linear(ctx, gate_up_proj, ctx.h, gate_dst, M);
    if (ce == cudaSuccess) {
      if (do_fused_fq) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_to_nvfp4(gate_dst, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, ffn_d, ctx.stream)
            : cuda::generic_swiglu_concat_to_nvfp4(gate_dst, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, ffn_d, ctx.stream);
        if (ce == cudaSuccess) {
          ce = run_linear_w4a4_prequant(ctx, down_proj, mid_dst, dst_out, M, /*input_is_quantized=*/true);
        }
        return ce;
      }
      ce = ctx.use_geglu
          ? cuda::generic_geglu_concat_bf16(gate_dst, mid_dst, M, ffn_d, ctx.stream)
          : cuda::generic_swiglu_concat_bf16(gate_dst, mid_dst, M, ffn_d, ctx.stream);
    }
    if (ce == cudaSuccess) {
      ce = run_linear(ctx, down_proj, mid_dst, dst_out, M);
    }
    return ce;
  } else {
    const bool use_fused_gu_act =
        (M >= 1 && M <= 16 &&
         gate_proj.is_nvfp4 && up_proj.is_nvfp4 &&
         !gate_proj.offloaded && !up_proj.offloaded &&
         gate_proj.bias == nullptr && up_proj.bias == nullptr &&
         gate_proj.N == up_proj.N && gate_proj.K == up_proj.K &&
         gate_proj.N == ffn_d &&
         (gate_proj.N % 64) == 0 && gate_proj.N <= 512 &&
         gate_proj.K >= 2048 && (gate_proj.K % 64) == 0);
    if (use_fused_gu_act) {
      static const bool fuse_shared_q =
          !(std::getenv("SMIDDY_FUSE_SHARED_QUANT") &&
            std::string(std::getenv("SMIDDY_FUSE_SHARED_QUANT")) == "0");
      static const bool shared_gu_w4a4 =
          !(std::getenv("SMIDDY_SHARED_GU_W4A4") &&
            std::string(std::getenv("SMIDDY_SHARED_GU_W4A4")) == "0");
      const bool down_uses_splitk =
          (M >= 1 && M <= 16 && down_proj.N <= 512 && down_proj.K >= 2048 &&
           (down_proj.N % 64) == 0 && (down_proj.K % 64) == 0);
      const bool do_fq =
          fuse_shared_q && can_w4a4_linear(ctx, down_proj, M) &&
          down_proj.K == ffn_d && (ffn_d & 15) == 0 && !down_uses_splitk;
      const bool try_gu_w4a4 =
          shared_gu_w4a4 && gate_proj.is_w4a4 && up_proj.is_w4a4;
      __nv_bfloat16* mid_dst =
          (out_override != nullptr && M <= RuntimeContext::kMaxVerifyM &&
           ctx.shared_mid_tmp != nullptr &&
           static_cast<size_t>(M) * ffn_d <= ctx.shared_mid_tmp_elems)
              ? ctx.shared_mid_tmp
              : ctx.mid_buf;
      if (try_gu_w4a4) {
        ce = cuda::generic_marlin_w4a4_gate_up_act_splitk_bf16(
            ctx.h,
            reinterpret_cast<const uint4*>(gate_proj.b),
            reinterpret_cast<const uint4*>(gate_proj.s),
            gate_proj.w_pts,
            reinterpret_cast<const uint4*>(up_proj.b),
            reinterpret_cast<const uint4*>(up_proj.s),
            up_proj.w_pts,
            do_fq ? nullptr : mid_dst,
            M, gate_proj.N, gate_proj.K,
            ctx.use_geglu, ctx.stream, gate_proj.s_base, up_proj.s_base,
            do_fq ? ctx.w4a4_a_fp4 : nullptr,
            do_fq ? ctx.w4a4_a_sc : nullptr);
      }
      if (!try_gu_w4a4 || ce == cudaErrorNotSupported) {
        ce = cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
            ctx.h,
            reinterpret_cast<const uint4*>(gate_proj.b),
            reinterpret_cast<const uint4*>(gate_proj.s),
            gate_proj.w_pts,
            reinterpret_cast<const uint4*>(up_proj.b),
            reinterpret_cast<const uint4*>(up_proj.s),
            up_proj.w_pts,
            do_fq ? nullptr : mid_dst,
            M, gate_proj.N, gate_proj.K,
            gate_proj.is_w4a4, up_proj.is_w4a4, ctx.use_geglu,
            ctx.stream, gate_proj.s_base, up_proj.s_base,
            do_fq ? ctx.w4a4_a_fp4 : nullptr,
            do_fq ? ctx.w4a4_a_sc : nullptr);
      }
      if (ce == cudaSuccess) {
        ce = do_fq
            ? run_linear_w4a4_prequant(ctx, down_proj, mid_dst, dst_out, M, /*input_is_quantized=*/true)
            : run_linear(ctx, down_proj, mid_dst, dst_out, M);
      }
      return ce;
    } else {
      bool gu_q = can_w4a4_linear(ctx, gate_proj, M) &&
                  can_w4a4_linear(ctx, up_proj, M) &&
                  (gate_proj.K == up_proj.K);
      if (gu_q) ce = quant_w4a4_input(ctx, ctx.h, M, gate_proj.K);
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, gate_proj, ctx.h, ctx.gate_buf, M, gu_q);
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, up_proj, ctx.h, ctx.up_buf, M, gu_q);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, M, ffn_d, ctx.stream)
            : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, M, ffn_d, ctx.stream);
      }
    }
  }
  if (ce == cudaSuccess) {
    ce = run_linear(ctx, down_proj, ctx.mid_buf, dst_out, M);
  }
  return ce;
}

void RoutedMoeMlp::free_all() {
  moe.free_all();
}

namespace {
inline bool can_fuse_router_sgate(const RuntimeContext& ctx, const LinearProj* sg, int M) {
  static const bool enabled =
      !(std::getenv("SMIDDY_FUSE_ROUTER_SGATE") &&
        std::string(std::getenv("SMIDDY_FUSE_ROUTER_SGATE")) == "0");
  return enabled && M >= 2 && M <= 9 && sg != nullptr && sg->N == 1 &&
         !sg->is_nvfp4 && !sg->offloaded && sg->bias == nullptr &&
         sg->w_bf16 != nullptr && sg->K == ctx.mc.hidden_size &&
         ctx.shared_gate_buf != nullptr;
}

inline bool moe_verify_f16acc_enabled() {
  static const bool on =
      (std::getenv("SMIDDY_MOE_VERIFY_F16ACC") &&
       std::string(std::getenv("SMIDDY_MOE_VERIFY_F16ACC")) == "1");
  return on;
}

inline bool router_zero_copy_enabled() {
  static const bool on =
      !(std::getenv("SMIDDY_ROUTER_ZERO_COPY") &&
        std::string(std::getenv("SMIDDY_ROUTER_ZERO_COPY")) == "0");
  return on;
}
}  // namespace

cudaError_t RoutedMoeMlp::run_router_d2h(
    RuntimeContext& ctx,
    int M,
    const LinearProj* shared_gate_opt) const {
  int E = moe.E;
  int tk = moe.top_k;
  int n_assign = M * tk;
  const bool fuse_sg = can_fuse_router_sgate(ctx, shared_gate_opt, M);
  const bool use_zc =
      router_zero_copy_enabled() && M <= 16 &&
      ctx.d_topk_ids_host != nullptr && ctx.d_topk_weights_host != nullptr;
  cudaError_t ce = cuda::generic_bf16_linear(
      ctx.h, moe.router_w, ctx.router_logits_bf16, M, E, ctx.mc.hidden_size, ctx.stream,
      fuse_sg ? shared_gate_opt->w_bf16 : nullptr,
      fuse_sg ? ctx.shared_gate_buf : nullptr);
  if (ce == cudaSuccess) {
    ce = cuda::generic_moe_router_topk_bf16(
        ctx.router_logits_bf16, ctx.d_topk_ids, ctx.d_topk_weights,
        M, E, tk, ctx.mc.norm_topk_prob, ctx.stream,
        use_zc ? ctx.d_topk_ids_host : nullptr,
        use_zc ? ctx.d_topk_weights_host : nullptr);
  }
  if (!use_zc) {
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(ctx.h_topk_ids_pin, ctx.d_topk_ids, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
    }
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(ctx.h_topk_weights_pin, ctx.d_topk_weights, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
    }
  }
  return ce;
}

cudaError_t start_prefill_cold_prefetch(
    RuntimeContext& ctx,
    int li,
    int slot) {
  static const bool enabled =
      !(std::getenv("SMIDDY_MOE_CROSS_LAYER_PF") &&
        std::string(std::getenv("SMIDDY_MOE_CROSS_LAYER_PF")) == "0");
  ctx.prefill_pf_active = false;
  ctx.prefill_pf_layer = -1;
  ctx.prefill_pf_slot = -1;
  if (!enabled || !ctx.expert_pool_mode || ctx.prefill_slab_slots < 2 ||
      ctx.dma_stream == nullptr || ctx.d_exp_cache == nullptr ||
      li < 0 || li >= static_cast<int>(ctx.layers.size())) {
    return cudaSuccess;
  }
  const auto& moe = ctx.layers[li].ffn.moe.moe;
  if (!moe.enabled || !moe.offloaded || !moe.fused_gate_up || !moe.h_exp_packed ||
      ctx.exp_cache_stride < moe.exp_packed_stride) {
    return cudaSuccess;
  }
  const int slab_B = std::max(1, std::min(moe.E, ctx.prefill_slab_slots / 2));
  const int base_e = li * moe.E;
  if (static_cast<int>(ctx.prefill_pf_eid_to_pos.size()) < moe.E) {
    ctx.prefill_pf_eid_to_pos.assign(moe.E, -1);
  } else {
    std::fill(ctx.prefill_pf_eid_to_pos.begin(), ctx.prefill_pf_eid_to_pos.begin() + moe.E, -1);
  }
  ctx.prefill_pf_eids.clear();
  ctx.prefill_pf_eids.reserve(slab_B);
  for (int e = 0; e < moe.E && static_cast<int>(ctx.prefill_pf_eids.size()) < slab_B; ++e) {
    int cs = ctx.exp_to_slot[base_e + e];
    if (cs < 0 || cs >= ctx.lru_cap) {
      ctx.prefill_pf_eid_to_pos[e] = static_cast<int>(ctx.prefill_pf_eids.size());
      ctx.prefill_pf_eids.push_back(e);
    }
  }
  if (ctx.prefill_pf_eids.empty()) return cudaSuccess;

  uint8_t* slab_base = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_cap) * ctx.exp_cache_stride;
  const size_t slab_bytes_cap = static_cast<size_t>(slab_B) * ctx.exp_cache_stride;
  uint8_t* dst_base = slab_base + static_cast<size_t>(slot) * slab_bytes_cap;
  const size_t stride_b = moe.exp_packed_stride;
  const bool coalesce = (ctx.exp_cache_stride == stride_b);

  cudaError_t pe = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
  const size_t n_e = ctx.prefill_pf_eids.size();
  for (size_t i = 0; i < n_e && pe == cudaSuccess; ) {
    size_t j = i;
    if (coalesce) {
      while (j + 1 < n_e && ctx.prefill_pf_eids[j + 1] == ctx.prefill_pf_eids[j] + 1) ++j;
    }
    const size_t cnt = j - i + 1;
    pe = cudaMemcpyAsync(
        dst_base + i * ctx.exp_cache_stride,
        moe.h_exp_packed + static_cast<size_t>(ctx.prefill_pf_eids[i]) * stride_b,
        cnt * stride_b,
        cudaMemcpyHostToDevice,
        ctx.dma_stream);
    i = j + 1;
  }
  if (pe == cudaSuccess) pe = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
  if (pe == cudaSuccess) {
    ctx.prefill_pf_active = true;
    ctx.prefill_pf_layer = li;
    ctx.prefill_pf_slot = slot;
  }
  return pe;
}

cudaError_t RoutedMoeMlp::run(
    RuntimeContext& ctx,
    int li,
    int M,
    const DenseMlp* shared_overlap,
    const LinearProj* shared_gate_overlap,
    bool* shared_ran_out,
    bool skip_router_d2h,
    int next_prefill_li,
    bool* shared_added_out,
    bool* shared_gate_done_inout) const {
  if (shared_ran_out) *shared_ran_out = false;
  if (shared_added_out) *shared_added_out = false;
  const bool verify_fp32acc = !moe_verify_f16acc_enabled();
  auto& sp = subop_prof();
  const bool do_sp = sp.enabled_subops() && !ctx.in_graph_capture;
  auto run_shared_now = [&]() -> cudaError_t {
    if (!shared_overlap || (shared_ran_out && *shared_ran_out)) return cudaSuccess;
    SubopScope _s(sp.moe_shared, ctx.stream, do_sp, ctx.device_id);
    DensePrefetchState no_pf;
    cudaError_t se = shared_overlap->run(ctx, M, no_pf, nullptr, ctx.shared_mlp_out);
    if (se == cudaSuccess && shared_gate_overlap && shared_gate_overlap->N > 0 &&
        !(shared_gate_done_inout && *shared_gate_done_inout)) {
      se = run_linear(ctx, *shared_gate_overlap, ctx.h, ctx.shared_gate_buf, M);
      if (se == cudaSuccess && shared_gate_done_inout) *shared_gate_done_inout = true;
    }
    if (se == cudaSuccess && shared_ran_out) *shared_ran_out = true;
    return se;
  };
  int E = moe.router_E();
  int tk = moe.top_k;
  int n_assign = M * tk;
  const int n_slots = M * tk;
  static const bool res_moe_grouped_en =
      !(std::getenv("SMIDDY_RES_MOE_GROUPED") &&
        std::string(std::getenv("SMIDDY_RES_MOE_GROUPED")) == "0");
  const bool can_res_moe_grouped =
      res_moe_grouped_en && M >= (moe.is_ep() ? 1 : 2) && M <= RuntimeContext::kMaxVerifyM &&
      n_slots <= ctx.chunk_m && n_slots <= 128 &&
      moe.is_nvfp4 && !moe.offloaded && (moe.fused_gate_up || moe.is_ep()) &&
      (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0 &&
      ctx.d_moe_n_tiles != nullptr && ctx.d_moe_tile_meta != nullptr &&
      ctx.d_moe_tile_exp_ids != nullptr && ctx.d_exp_row_ids != nullptr &&
      ctx.d_exp_slot_ids != nullptr;
  const bool use_fused_topk_pack =
      !skip_router_d2h && can_res_moe_grouped &&
      M <= 8 && E > 0 && E <= 256 && (E & 31) == 0 && tk > 0 && tk <= 16;
  cudaError_t ce = cudaSuccess;
  if (!skip_router_d2h) {
    SubopScope _s(sp.moe_router, ctx.stream, do_sp, ctx.device_id);
    const bool fuse_sg =
        shared_gate_done_inout != nullptr && !(*shared_gate_done_inout) &&
        can_fuse_router_sgate(ctx, shared_gate_overlap, M);
    const bool use_zc =
        router_zero_copy_enabled() && M <= 16 &&
        ctx.d_topk_ids_host != nullptr && ctx.d_topk_weights_host != nullptr;
    ce = cuda::generic_bf16_linear(
        ctx.h, moe.router_w, ctx.router_logits_bf16, M, E, ctx.mc.hidden_size, ctx.stream,
        fuse_sg ? shared_gate_overlap->w_bf16 : nullptr,
        fuse_sg ? ctx.shared_gate_buf : nullptr);
    if (ce == cudaSuccess && fuse_sg) *shared_gate_done_inout = true;
    if (ce == cudaSuccess && !use_fused_topk_pack) {
      ce = cuda::generic_moe_router_topk_bf16(
          ctx.router_logits_bf16, ctx.d_topk_ids, ctx.d_topk_weights,
          M, E, tk, ctx.mc.norm_topk_prob, ctx.stream,
          use_zc ? ctx.d_topk_ids_host : nullptr,
          use_zc ? ctx.d_topk_weights_host : nullptr);
    }
  }
  if (M >= 1 && M <= RuntimeContext::kMaxVerifyM && n_slots <= ctx.chunk_m &&
      moe.is_nvfp4 && !moe.offloaded && (!moe.is_ep() || can_res_moe_grouped) && ce == cudaSuccess) {
    if (can_res_moe_grouped) {
      static const bool res_shared_ov =
          !(std::getenv("SMIDDY_RES_SHARED_OVERLAP") &&
            std::string(std::getenv("SMIDDY_RES_SHARED_OVERLAP")) == "0");
      static const bool fuse_shared_q_res =
          !(std::getenv("SMIDDY_FUSE_SHARED_QUANT") &&
            std::string(std::getenv("SMIDDY_FUSE_SHARED_QUANT")) == "0");
      bool shared_disjoint_res = false;
      if (res_shared_ov && shared_overlap != nullptr && !(shared_ran_out && *shared_ran_out) &&
          !do_sp && ctx.aux_stream != nullptr &&
          ctx.router_done_ev != nullptr && ctx.shared_done_ev != nullptr) {
        const int s_ffn = (shared_overlap->ffn_dim_override > 0)
                              ? shared_overlap->ffn_dim_override
                              : ctx.mc.ffn_dim;
        const auto& sd = shared_overlap->down_proj;
        const bool sd_splitk =
            (sd.N <= 512 && sd.K >= 2048 && (sd.N % 64) == 0 && (sd.K % 64) == 0);
        const bool fq_ok =
            fuse_shared_q_res && can_w4a4_linear(ctx, sd, M) &&
            sd.K == s_ffn && (s_ffn & 15) == 0 && !sd_splitk;
        const bool mid_ok =
            ctx.shared_mid_tmp != nullptr &&
            static_cast<size_t>(M) * s_ffn <= ctx.shared_mid_tmp_elems;
        if (shared_overlap->has_fused_gate_up) {
          shared_disjoint_res =
              !shared_overlap->gate_up_proj.offloaded && !sd.offloaded &&
              ctx.shared_gate_tmp != nullptr &&
              static_cast<size_t>(M) * 2ULL * s_ffn <= ctx.shared_gate_tmp_elems &&
              (fq_ok || mid_ok);
        } else {
          const auto& sg = shared_overlap->gate_proj;
          const auto& su = shared_overlap->up_proj;
          const bool gu_ok =
              sg.is_nvfp4 && su.is_nvfp4 && !sg.offloaded && !su.offloaded && !sd.offloaded &&
              sg.bias == nullptr && su.bias == nullptr &&
              sg.N == su.N && sg.K == su.K && sg.N == s_ffn &&
              (sg.N % 64) == 0 && sg.N <= 512 && sg.K >= 2048 && (sg.K % 64) == 0;
          shared_disjoint_res = gu_ok && (fq_ok || mid_ok);
        }
      }
      bool res_shared_pending = false;
      if (shared_disjoint_res) {
        ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.aux_stream, ctx.router_done_ev, 0);
        if (ce == cudaSuccess) {
          cudaStream_t saved_stream = ctx.stream;
          ctx.stream = ctx.aux_stream;
          ce = run_shared_now();
          ctx.stream = saved_stream;
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.shared_done_ev, ctx.aux_stream);
        if (ce == cudaSuccess) res_shared_pending = true;
      }
      const size_t gu_b_u4 = moe.gu_b_bytes / 16ULL;
      const size_t gu_s_u4 = moe.gu_s_bytes / 16ULL;
      const size_t dn_b_u4 = moe.dn_b_bytes / 16ULL;
      const size_t dn_s_u4 = moe.dn_s_bytes / 16ULL;
      if (ce == cudaSuccess) {
        if (use_fused_topk_pack) {
          const bool use_zc =
              router_zero_copy_enabled() && M <= 16 &&
              ctx.d_topk_ids_host != nullptr && ctx.d_topk_weights_host != nullptr;
          ce = cuda::generic_moe_router_topk_pack_verify(
              ctx.router_logits_bf16, ctx.d_topk_ids, ctx.d_topk_weights,
              M, E, tk, ctx.mc.norm_topk_prob,
              ctx.d_exp_row_ids, ctx.d_exp_slot_ids,
              ctx.d_moe_tile_meta, ctx.d_moe_tile_exp_ids, ctx.d_moe_n_tiles,
              ctx.stream,
              use_zc ? ctx.d_topk_ids_host : nullptr,
              use_zc ? ctx.d_topk_weights_host : nullptr,
              moe.ep_begin, moe.ep_end);
        } else {
          ce = cuda::generic_moe_gpu_pack_verify(
              ctx.d_topk_ids, nullptr, n_slots, tk, li,
              ctx.d_exp_row_ids, ctx.d_exp_slot_ids,
              ctx.d_moe_tile_meta, ctx.d_moe_tile_exp_ids, ctx.d_moe_n_tiles,
              nullptr, nullptr, 0, ctx.stream,
              moe.ep_begin, moe.ep_end);
        }
      }
      if (ce == cudaSuccess) {
        if (moe.fused_gate_up) {
          if (moe.is_w4a4) {
            ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2, ctx.d_moe_tile_meta, n_slots, gu_b_u4, gu_s_u4,
                ctx.d_exp_row_ids, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                ctx.stream, moe.gu_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
                ctx.d_moe_n_tiles);
          } else {
            ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2, ctx.d_moe_tile_meta, n_slots, gu_b_u4, gu_s_u4,
                ctx.d_exp_row_ids, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                ctx.stream, moe.gu_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
                ctx.d_moe_n_tiles);
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream);
          }
        } else {
          ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
              ctx.h,
              reinterpret_cast<const uint4*>(moe.gate_b),
              reinterpret_cast<const uint4*>(moe.gate_s),
              moe.gate_s2, ctx.d_moe_tile_meta, n_slots, gu_b_u4, gu_s_u4,
              ctx.d_exp_row_ids, nullptr, ctx.gate_buf, moe.moe_ffn, moe.H,
              ctx.stream, moe.g_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
              ctx.d_moe_n_tiles);
          if (ce == cudaSuccess) {
            ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(moe.up_b),
                reinterpret_cast<const uint4*>(moe.up_s),
                moe.up_s2, ctx.d_moe_tile_meta, n_slots, gu_b_u4, gu_s_u4,
                ctx.d_exp_row_ids, nullptr, ctx.up_buf, moe.moe_ffn, moe.H,
                ctx.stream, moe.u_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
                ctx.d_moe_n_tiles);
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream);
          }
        }
      }
      if (ce == cudaSuccess) {
        if (moe.is_w4a4) {
          ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
              ctx.mid_buf,
              reinterpret_cast<const uint4*>(moe.down_b),
              reinterpret_cast<const uint4*>(moe.down_s),
              moe.down_s2, ctx.d_moe_tile_meta, n_slots, dn_b_u4, dn_s_u4,
              nullptr, ctx.d_exp_slot_ids, ctx.exp_out_buf, moe.H, moe.moe_ffn,
              ctx.stream, moe.dn_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
              ctx.d_moe_n_tiles);
        } else {
          ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
              ctx.mid_buf,
              reinterpret_cast<const uint4*>(moe.down_b),
              reinterpret_cast<const uint4*>(moe.down_s),
              moe.down_s2, ctx.d_moe_tile_meta, n_slots, dn_b_u4, dn_s_u4,
              nullptr, ctx.d_exp_slot_ids, ctx.exp_out_buf, moe.H, moe.moe_ffn,
              ctx.stream, moe.dn_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
              ctx.d_moe_n_tiles);
        }
      }
      if (res_shared_pending) {
        cudaError_t we = cudaStreamWaitEvent(ctx.stream, ctx.shared_done_ev, 0);
        if (ce == cudaSuccess) ce = we;
        res_shared_pending = false;
      }
      if (ce == cudaSuccess) {
        if (shared_overlap != nullptr && shared_added_out != nullptr) {
          ce = run_shared_now();
          if (ce == cudaSuccess) {
            const __nv_bfloat16* sg_ptr =
                (shared_gate_overlap && shared_gate_overlap->N > 0) ? ctx.shared_gate_buf : nullptr;
            ce = cuda::generic_moe_reduce_weighted_bf16(
                ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M,
                ctx.shared_mlp_out, sg_ptr,
                moe.is_ep() ? ctx.d_topk_ids : nullptr, moe.ep_begin, moe.ep_end);
            if (ce == cudaSuccess) *shared_added_out = true;
          }
        } else {
          ce = cuda::generic_moe_reduce_weighted_bf16(
              ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M,
              nullptr, nullptr,
              moe.is_ep() ? ctx.d_topk_ids : nullptr, moe.ep_begin, moe.ep_end);
        }
      }
      return ce;
    }
    const bool in_batched = (M > 1);
    const int in_div = in_batched ? tk : 1;
    const bool use_w4a4_moe = moe.is_w4a4 && moe.fused_gate_up;
    if (use_w4a4_moe) {
      ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
          ctx.h,
          reinterpret_cast<const uint4*>(moe.gate_up_b),
          reinterpret_cast<const uint4*>(moe.gate_up_s),
          moe.gate_up_s2, ctx.d_topk_ids, n_slots,
          moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
          in_batched, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
          ctx.stream, moe.gu_s_base, in_div);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
            ctx.mid_buf,
            reinterpret_cast<const uint4*>(moe.down_b),
            reinterpret_cast<const uint4*>(moe.down_s),
            moe.down_s2, ctx.d_topk_ids, n_slots,
            moe.dn_b_bytes / 16, moe.dn_s_bytes / 16,
            true, ctx.exp_out_buf, moe.H, moe.moe_ffn,
            ctx.stream, moe.dn_s_base, 1);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_moe_reduce_weighted_bf16(
            ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M);
      }
      return ce;
    }
    if (moe.fused_gate_up) {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.h,
          reinterpret_cast<const uint4*>(moe.gate_up_b),
          reinterpret_cast<const uint4*>(moe.gate_up_s),
          moe.gate_up_s2,
          ctx.d_topk_ids,
          n_slots,
          moe.gu_b_bytes / 16,
          moe.gu_s_bytes / 16,
          in_batched,
          ctx.gate_buf,
          2 * moe.moe_ffn,
          moe.H,
          ctx.stream,
          moe.gu_s_base,
          in_div);
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream)
            : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream);
      }
    } else {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.h,
          reinterpret_cast<const uint4*>(moe.gate_b),
          reinterpret_cast<const uint4*>(moe.gate_s),
          moe.gate_s2,
          ctx.d_topk_ids,
          n_slots,
          moe.gu_b_bytes / 16,
          moe.gu_s_bytes / 16,
          in_batched,
          ctx.gate_buf,
          moe.moe_ffn,
          moe.H,
          ctx.stream,
          moe.g_s_base,
          in_div);
      if (ce == cudaSuccess) {
        ce = cuda::marlin_w4a16_moe_decode(
            ctx.h,
            reinterpret_cast<const uint4*>(moe.up_b),
            reinterpret_cast<const uint4*>(moe.up_s),
            moe.up_s2,
            ctx.d_topk_ids,
            n_slots,
            moe.gu_b_bytes / 16,
            moe.gu_s_bytes / 16,
            in_batched,
            ctx.up_buf,
            moe.moe_ffn,
            moe.H,
            ctx.stream,
            moe.u_s_base,
            in_div);
      }
      if (ce == cudaSuccess) {
        ce = ctx.use_geglu
            ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream)
            : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_slots, moe.moe_ffn, ctx.stream);
      }
    }
    if (ce == cudaSuccess) {
      ce = cuda::marlin_w4a16_moe_decode(
          ctx.mid_buf,
          reinterpret_cast<const uint4*>(moe.down_b),
          reinterpret_cast<const uint4*>(moe.down_s),
          moe.down_s2,
          ctx.d_topk_ids,
          n_slots,
          moe.dn_b_bytes / 16,
          moe.dn_s_bytes / 16,
          true,
          ctx.exp_out_buf,
          moe.H,
          moe.moe_ffn,
          ctx.stream,
          moe.dn_s_base,
          1);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_moe_reduce_weighted_bf16(
          ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M);
    }
    return ce;
  }

  if (ctx.in_gpu_moe_verify && ce == cudaSuccess &&
      M >= 2 && M <= RuntimeContext::kMaxVerifyM &&
      n_assign <= 128 && moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up &&
      moe.d_exp_packed_host != nullptr && ctx.d_exp_cache != nullptr &&
      ctx.d_exp_to_slot != nullptr && ctx.d_moe_n_tiles != nullptr &&
      ctx.d_miss_log != nullptr && ctx.d_miss_log_cnt != nullptr) {
    const int32_t* d_e2s_layer = ctx.d_exp_to_slot + static_cast<size_t>(li) * moe.E;
    ce = cuda::generic_moe_gpu_pack_verify(
        ctx.d_topk_ids, d_e2s_layer, n_assign, tk, li,
        ctx.d_exp_row_ids, ctx.d_exp_slot_ids,
        ctx.d_moe_tile_meta, ctx.d_moe_tile_exp_ids, ctx.d_moe_n_tiles,
        ctx.d_miss_log, ctx.d_miss_log_cnt, RuntimeContext::kMissLogCap,
        ctx.stream);
    if (ce == cudaSuccess) ce = run_shared_now();
    const size_t stride_u4 = ctx.exp_cache_stride / 16;
    const size_t host_stride_u4 = moe.exp_packed_stride / 16;
    const bool use_w4a4b_g = moe.is_w4a4;
    if (ce == cudaSuccess) {
      if (use_w4a4b_g) {
        ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
            ctx.h,
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
            moe.gate_up_s2, ctx.d_moe_tile_meta, n_assign, stride_u4, stride_u4,
            ctx.d_exp_row_ids, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
            ctx.stream, moe.gu_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
            ctx.d_moe_n_tiles,
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_gu_b),
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_gu_s),
            host_stride_u4, host_stride_u4);
      } else {
        ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
            ctx.h,
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
            moe.gate_up_s2, ctx.d_moe_tile_meta, n_assign, stride_u4, stride_u4,
            ctx.d_exp_row_ids, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
            ctx.stream, moe.gu_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
            ctx.d_moe_n_tiles,
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_gu_b),
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_gu_s),
            host_stride_u4, host_stride_u4);
      }
    }
    if (ce == cudaSuccess) {
      ce = ctx.use_geglu
          ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_assign, moe.moe_ffn, ctx.stream)
          : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_assign, moe.moe_ffn, ctx.stream);
    }
    if (ce == cudaSuccess) {
      if (use_w4a4b_g) {
        ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
            ctx.mid_buf,
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
            moe.down_s2, ctx.d_moe_tile_meta, n_assign, stride_u4, stride_u4,
            nullptr, ctx.d_exp_slot_ids, ctx.exp_out_buf, moe.H, moe.moe_ffn,
            ctx.stream, moe.dn_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
            ctx.d_moe_n_tiles,
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_dn_b),
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_dn_s),
            host_stride_u4, host_stride_u4);
      } else {
        ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
            ctx.mid_buf,
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
            reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
            moe.down_s2, ctx.d_moe_tile_meta, n_assign, stride_u4, stride_u4,
            nullptr, ctx.d_exp_slot_ids, ctx.exp_out_buf, moe.H, moe.moe_ffn,
            ctx.stream, moe.dn_s_base, 16, ctx.d_moe_tile_exp_ids, verify_fp32acc,
            ctx.d_moe_n_tiles,
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_dn_b),
            reinterpret_cast<const uint4*>(moe.d_exp_packed_host + moe.off_dn_s),
            host_stride_u4, host_stride_u4);
      }
    }
    if (ce == cudaSuccess) {
      if (shared_overlap != nullptr && shared_added_out != nullptr) {
        ce = run_shared_now();
        if (ce == cudaSuccess) {
          const __nv_bfloat16* sg_ptr =
              (shared_gate_overlap && shared_gate_overlap->N > 0) ? ctx.shared_gate_buf : nullptr;
          ce = cuda::generic_moe_reduce_weighted_bf16(
              ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M,
              ctx.shared_mlp_out, sg_ptr);
          if (ce == cudaSuccess) *shared_added_out = true;
        }
      } else {
        ce = cuda::generic_moe_reduce_weighted_bf16(
            ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M);
      }
    }
    return ce;
  }

  static const bool use_gpu_wp_pack_env =
      !(std::getenv("SMIDDY_WP_GPU_PACK") && std::string(std::getenv("SMIDDY_WP_GPU_PACK")) == "0");
  const bool can_gpu_wp_pack =
      use_gpu_wp_pack_env && !skip_router_d2h &&
      M >= 128 && tk <= 16 &&
      moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up &&
      ctx.d_exp_cache != nullptr && ctx.prefill_slab_slots >= 2 && ctx.lru_cap >= 1 &&
      ctx.exp_cache_stride >= moe.exp_packed_stride &&
      ctx.dma_stream != nullptr &&
      ctx.d_wp_exp_cnt != nullptr && ctx.h_wp_exp_cnt_pin != nullptr &&
      ctx.d_wp_exp_off != nullptr && ctx.h_wp_exp_off_pin != nullptr &&
      ctx.d_exp_slot_ids != nullptr &&
      (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0;

  if (!skip_router_d2h) {
    SubopScope _s(sp.moe_router, ctx.stream, do_sp, ctx.device_id);
    if (can_gpu_wp_pack) {
      if (ce == cudaSuccess) {
        ce = cuda::generic_wp_count_experts(
            ctx.d_topk_ids, ctx.d_wp_exp_cnt, n_assign, E, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.h_wp_exp_cnt_pin, ctx.d_wp_exp_cnt,
                             size_t(E) * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream);
      }
    } else {
      const bool use_zc =
          router_zero_copy_enabled() && M <= 16 &&
          ctx.d_topk_ids_host != nullptr && ctx.d_topk_weights_host != nullptr;
      if (!use_zc) {
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(ctx.h_topk_ids_pin, ctx.d_topk_ids, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(ctx.h_topk_weights_pin, ctx.d_topk_weights, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
      }
    }
  }
  if (M == 1 && ce == cudaSuccess) {
    ce = cudaStreamSynchronize(ctx.stream);
    if (ce == cudaSuccess && moe.is_nvfp4 && moe.offloaded && !ctx.in_graph_capture &&
        ctx.cpu_offload_moe && ctx.cpu_pool != nullptr && !moe.h_raw_gate_b.empty() &&
        ctx.h_cpu_in != nullptr && ctx.h_cpu_out != nullptr) {
      const bool has_lru = (ctx.dma_stream != nullptr && moe.fused_gate_up &&
                            ctx.lru_cap >= tk && !ctx.exp_dma_ev.empty());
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
            ctx.lru_touch(s);
            ctx.lru_use_slot[k] = s;
            ctx.lru_slot_pin[s] = 1;
            action[k] = 0;
            ++ctx.lru_hits;
            continue;
          }
          int empty_s = -1;
          for (int sc = 0; sc < ctx.lru_cap; ++sc) {
            if (ctx.slot_layer[sc] < 0 && !ctx.lru_slot_pin[sc]) { empty_s = sc; break; }
          }
          if (empty_s >= 0) {
            ctx.slot_layer[empty_s] = li;
            ctx.slot_exp[empty_s] = e_id;
            ctx.slot_last_use[empty_s] = ++ctx.lru_clock;
            ctx.lru_touch(empty_s);
            ctx.exp_to_slot[base_e + e_id] = empty_s;
            ctx.d_exp_to_slot_dirty = true;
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
        cudaError_t re = cudaSuccess;
        if (moe.is_w4a4) {
          re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
              ctx.h,
              reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
              reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
              moe.gate_up_s2 + es, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
          if (re == cudaSuccess) {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                moe.down_s2 + es, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
          }
        } else {
          re = cuda::marlin_w4a16_linear(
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
      if (ctx.lru_cap >= tk && !ctx.exp_dma_ev.empty()) {
        const int base_e = li * moe.E;
        bool any_miss = false;
        for (int k = 0; k < tk; ++k) {
          int e_id = ctx.h_topk_ids_pin[k];
          int s = ctx.exp_to_slot[base_e + e_id];
          if (s >= 0) {
            ctx.slot_last_use[s] = ++ctx.lru_clock;
            ctx.lru_touch(s);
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
            int victim = ctx.lru_pop_victim();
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
            ctx.d_exp_to_slot_dirty = true;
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
        auto run_cached_exp = [&](int k) -> cudaError_t {
          size_t es = static_cast<size_t>(ctx.h_topk_ids_pin[k]);
          const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_use_slot[k]) * ctx.exp_cache_stride;
          __nv_bfloat16* out_slot = ctx.exp_out_buf + static_cast<size_t>(k) * moe.H;
          cudaError_t re = cudaSuccess;
          if (moe.is_w4a4) {
            re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
                reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
                moe.gate_up_s2 + es, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
            if (re == cudaSuccess) {
              re = ctx.use_geglu
                  ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                  : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
            }
            if (re == cudaSuccess) {
              re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                  ctx.mid_buf,
                  reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                  moe.down_s2 + es, out_slot, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
            }
          } else {
            re = cuda::marlin_w4a16_linear(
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
                  moe.down_s2 + es, false, out_slot, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
            }
          }
          return re;
        };
        for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
          if (ctx.lru_need_dma[k]) continue;
          ce = run_cached_exp(k);
        }
        for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
          if (!ctx.lru_need_dma[k]) continue;
          ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[k], 0);
          if (ce == cudaSuccess) ce = run_cached_exp(k);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_moe_reduce_weighted_bf16(
              ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, 1);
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
        if (moe.is_w4a4) {
          if (ce == cudaSuccess) {
            ce = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
                reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
                moe.gate_up_s2 + es, ctx.gate_buf, 1, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, 1, moe.moe_ffn, ctx.stream);
          }
          if (ce == cudaSuccess) {
            ce = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                moe.down_s2 + es, ctx.exp_out_buf, 1, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
          }
        } else {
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

  // Fast batched verify path for offloaded LRU-cached fused NVFP4 MoE layers (M = 2..9).
  if (M >= 2 && M <= RuntimeContext::kMaxVerifyM && n_assign <= ctx.moe_batch_meta_cap &&
      n_assign <= ctx.chunk_m && moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up &&
      ctx.dma_stream != nullptr && ctx.lru_cap >= 16 &&
      ctx.d_moe_batch_meta != nullptr && !ctx.exp_dma_ev.empty() && ce == cudaSuccess) {
    std::chrono::steady_clock::time_point _tp0;
    if (do_sp) _tp0 = std::chrono::steady_clock::now();
    static const bool moe_verify_w4a4 =
        (std::getenv("SMIDDY_MOE_VERIFY_W4A4") &&
         std::string(std::getenv("SMIDDY_MOE_VERIFY_W4A4")) == "1");
    static const bool async_shared_env =
        !(std::getenv("SMIDDY_MOE_ASYNC_SHARED") &&
          std::string(std::getenv("SMIDDY_MOE_ASYNC_SHARED")) == "0");
    static const bool fuse_shared_q_async =
        !(std::getenv("SMIDDY_FUSE_SHARED_QUANT") &&
          std::string(std::getenv("SMIDDY_FUSE_SHARED_QUANT")) == "0");
    bool shared_disjoint_async = false;
    if (shared_overlap != nullptr && !(shared_ran_out && *shared_ran_out)) {
      const int s_ffn = (shared_overlap->ffn_dim_override > 0)
                            ? shared_overlap->ffn_dim_override
                            : ctx.mc.ffn_dim;
      const auto& sd = shared_overlap->down_proj;
      const bool sd_splitk =
          (sd.N <= 512 && sd.K >= 2048 && (sd.N % 64) == 0 && (sd.K % 64) == 0);
      const bool fq_ok =
          fuse_shared_q_async && can_w4a4_linear(ctx, sd, M) &&
          sd.K == s_ffn && (s_ffn & 15) == 0 && !sd_splitk;
      if (shared_overlap->has_fused_gate_up) {
        shared_disjoint_async =
            !shared_overlap->gate_up_proj.offloaded && !sd.offloaded && fq_ok &&
            ctx.shared_gate_tmp != nullptr &&
            static_cast<size_t>(M) * 2ULL * s_ffn <= ctx.shared_gate_tmp_elems;
      } else {
        const auto& sg = shared_overlap->gate_proj;
        const auto& su = shared_overlap->up_proj;
        const bool gu_ok =
            sg.is_nvfp4 && su.is_nvfp4 && !sg.offloaded && !su.offloaded && !sd.offloaded &&
            sg.bias == nullptr && su.bias == nullptr &&
            sg.N == su.N && sg.K == su.K && sg.N == s_ffn &&
            (sg.N % 64) == 0 && sg.N <= 512 && sg.K >= 2048 && (sg.K % 64) == 0;
        shared_disjoint_async = gu_ok && fq_ok;
      }
    }
    const bool use_async_shared =
        async_shared_env && !do_sp && !ctx.in_graph_capture && !moe_verify_w4a4 &&
        shared_disjoint_async && ctx.aux_stream != nullptr &&
        ctx.router_done_ev != nullptr && ctx.shared_done_ev != nullptr;
    bool shared_async_pending = false;
    auto join_shared_async = [&]() -> cudaError_t {
      if (!shared_async_pending) return cudaSuccess;
      shared_async_pending = false;
      return cudaStreamWaitEvent(ctx.stream, ctx.shared_done_ev, 0);
    };
    struct SharedAsyncGuard {
      bool& pending;
      RuntimeContext& c;
      ~SharedAsyncGuard() {
        if (pending && c.shared_done_ev != nullptr) {
          cudaStreamWaitEvent(c.stream, c.shared_done_ev, 0);
          pending = false;
        }
      }
    } shared_guard{shared_async_pending, ctx};
    if (use_async_shared) {
      ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
      if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.aux_stream, ctx.router_done_ev, 0);
      if (ce == cudaSuccess) {
        cudaStream_t saved_stream = ctx.stream;
        ctx.stream = ctx.aux_stream;
        ce = run_shared_now();
        ctx.stream = saved_stream;
      }
      if (ce == cudaSuccess) ce = cudaEventRecord(ctx.shared_done_ev, ctx.aux_stream);
      if (ce == cudaSuccess) shared_async_pending = true;
      if (ce == cudaSuccess) ce = cudaEventSynchronize(ctx.router_done_ev);
    } else if (!do_sp && ctx.router_done_ev != nullptr) {
      ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
      if (ce == cudaSuccess) ce = run_shared_now();
      if (ce == cudaSuccess) ce = cudaEventSynchronize(ctx.router_done_ev);
    } else {
      ce = cudaStreamSynchronize(ctx.stream);
    }
    if (ce == cudaSuccess) {
      const int base_e = li * moe.E;
      struct SlotRec { int e; int cs; int row; int out; };
      int uniq_miss_e_buf[128];
      int uniq_miss_slot_buf[128];
      int pinned_slots_buf[128];
      SlotRec hits_buf[128];
      SlotRec misses_buf[128];
      std::vector<int> uniq_miss_e_v, uniq_miss_slot_v, pinned_slots_v;
      std::vector<SlotRec> hits_v, misses_v;
      const bool use_stack = (n_assign <= 128);
      int* uniq_miss_e = uniq_miss_e_buf;
      int* uniq_miss_slot = uniq_miss_slot_buf;
      int* pinned_slots = pinned_slots_buf;
      SlotRec* hits = hits_buf;
      SlotRec* misses = misses_buf;
      if (!use_stack) {
        uniq_miss_e_v.resize(n_assign);
        uniq_miss_slot_v.resize(n_assign);
        pinned_slots_v.resize(n_assign);
        hits_v.resize(n_assign);
        misses_v.resize(n_assign);
        uniq_miss_e = uniq_miss_e_v.data();
        uniq_miss_slot = uniq_miss_slot_v.data();
        pinned_slots = pinned_slots_v.data();
        hits = hits_v.data();
        misses = misses_v.data();
      }
      int n_pinned = 0;
      int n_umiss = 0;
      int n_hit = 0;
      int n_miss = 0;

      // Classify all M*tk assignments; deduplicate misses by expert id.
      for (int a = 0; a < n_assign; ++a) {
        int e = ctx.h_topk_ids_pin[a];
        int m = a / tk;
        int s = ctx.exp_to_slot[base_e + e];
        if (s >= 0) {
          if (!ctx.lru_slot_pin[s]) {
            ctx.lru_slot_pin[s] = 1;
            pinned_slots[n_pinned++] = s;
          }
          ctx.slot_last_use[s] = ++ctx.lru_clock;
          ctx.lru_touch(s);
          hits[n_hit++] = {e, s, m, a};
          ++ctx.lru_hits;
        } else {
          int found = -1;
          for (int ui = 0; ui < n_umiss; ++ui) {
            if (uniq_miss_e[ui] == e) { found = ui; break; }
          }
          if (found < 0) {
            uniq_miss_e[n_umiss] = e;
            uniq_miss_slot[n_umiss] = -1;
            ++n_umiss;
          }
          misses[n_miss++] = {e, -1, m, a};
          ++ctx.lru_misses;
        }
      }

      if (n_pinned + n_umiss <= ctx.lru_cap &&
          n_umiss <= static_cast<int>(ctx.exp_dma_ev.size())) {
        // Assign one LRU victim slot per unique missing expert.
        for (int ui = 0; ui < n_umiss; ++ui) {
          int victim = ctx.lru_pop_victim();
          int old_l = ctx.slot_layer[victim];
          int old_e = ctx.slot_exp[victim];
          if (old_l >= 0 && old_e >= 0) {
            ctx.exp_to_slot[old_l * moe.E + old_e] = -1;
          }
          int e_id = uniq_miss_e[ui];
          ctx.slot_layer[victim] = li;
          ctx.slot_exp[victim] = e_id;
          ctx.slot_last_use[victim] = ++ctx.lru_clock;
          ctx.exp_to_slot[base_e + e_id] = victim;
          ctx.d_exp_to_slot_dirty = true;
          ctx.lru_slot_pin[victim] = 1;
          pinned_slots[n_pinned++] = victim;
          uniq_miss_slot[ui] = victim;
        }
        for (int mi = 0; mi < n_miss; ++mi) {
          auto& mr = misses[mi];
          for (int ui = 0; ui < n_umiss; ++ui) {
            if (uniq_miss_e[ui] == mr.e) { mr.cs = uniq_miss_slot[ui]; break; }
          }
        }
        if (n_umiss > 0) {
          // ctx.stream is already synchronized above; dma_stream can start immediately.
          for (int ui = 0; ui < n_umiss && ce == cudaSuccess; ++ui) {
            size_t es = static_cast<size_t>(uniq_miss_e[ui]);
            uint8_t* dst = ctx.d_exp_cache + static_cast<size_t>(uniq_miss_slot[ui]) * ctx.exp_cache_stride;
            ce = cudaMemcpyAsync(
                dst,
                moe.h_exp_packed + es * moe.exp_packed_stride,
                moe.exp_packed_stride,
                cudaMemcpyHostToDevice,
                ctx.dma_stream);
          }
          if (ce == cudaSuccess) {
            ce = cudaEventRecord(ctx.exp_dma_ev[n_umiss - 1], ctx.dma_stream);
          }
        }

        static const bool use_grouped_verify =
            !(std::getenv("SMIDDY_MOE_GROUPED_VERIFY") && std::string(std::getenv("SMIDDY_MOE_GROUPED_VERIFY")) == "0");
        const size_t stride_u4 = ctx.exp_cache_stride / 16;
        if (use_grouped_verify && (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0 &&
            ctx.d_moe_tile_meta != nullptr && ctx.d_moe_tile_exp_ids != nullptr &&
            ctx.h_exp_row_ids_pin != nullptr && ctx.h_exp_slot_ids_pin != nullptr) {
          const bool use_single_pack =
              (n_assign <= 128 && ctx.h_verify_pack_pin != nullptr &&
               ctx.d_verify_pack != nullptr &&
               static_cast<size_t>(n_assign) * 6ULL <= ctx.verify_pack_ints);
          int32_t* d_rows_base = ctx.d_exp_row_ids;
          int32_t* d_slots_base = ctx.d_exp_slot_ids;
          int32_t* d_meta_base = ctx.d_moe_tile_meta;
          int32_t* d_teid_base = ctx.d_moe_tile_exp_ids;
          int n_hit_tiles = 0;
          int total_tiles = 0;

          if (use_single_pack) {
            static const bool verify_zc_pack_env =
                (std::getenv("SMIDDY_MOE_VERIFY_ZC_PACK") &&
                 std::string(std::getenv("SMIDDY_MOE_VERIFY_ZC_PACK")) == "1");
            const bool use_zc_pack = verify_zc_pack_env && ctx.d_verify_pack_host != nullptr;
            size_t vp_off = 0;
            if (use_zc_pack) {
              const int vp_slot = ctx.verify_pack_slot;
              ctx.verify_pack_slot = (vp_slot + 1) & (RuntimeContext::kVerifyPackSlots - 1);
              vp_off = static_cast<size_t>(vp_slot) * ctx.verify_pack_ints;
            }
            int32_t* h_rows = ctx.h_verify_pack_pin + vp_off;
            int32_t* h_slots = h_rows + n_assign;
            int32_t* h_meta = h_slots + n_assign;
            // Reserve worst-case 3*n_assign ints for tile_meta (actual count <= n_assign).
            int32_t* h_teid = h_meta + n_assign * 3;
            auto pack_grouped = [&](const SlotRec* recs, int r_n, int off, int& n_tiles_out) {
              int32_t g_cs[128], g_e[128], g_cnt[128], g_off[128], g_cur[128], r_grp[128];
              int ng = 0;
              for (int i = 0; i < r_n; ++i) {
                int cs = recs[i].cs;
                int g = -1;
                for (int gi = 0; gi < ng; ++gi) {
                  if (g_cs[gi] == cs) { g = gi; break; }
                }
                if (g < 0) {
                  g = ng++;
                  g_cs[g] = cs;
                  g_e[g] = recs[i].e;
                  g_cnt[g] = 0;
                }
                r_grp[i] = g;
                g_cnt[g] += 1;
              }
              int run = 0;
              for (int gi = 0; gi < ng; ++gi) {
                g_off[gi] = run;
                g_cur[gi] = run;
                run += g_cnt[gi];
              }
              for (int i = 0; i < r_n; ++i) {
                int pos = g_cur[r_grp[i]]++;
                h_rows[off + pos] = recs[i].row;
                h_slots[off + pos] = recs[i].out;
              }
              for (int gi = 0; gi < ng; ++gi) {
                int p = g_off[gi];
                int end = p + g_cnt[gi];
                for (int p0 = p; p0 < end; p0 += 16) {
                  int cnt = std::min(16, end - p0);
                  h_meta[n_tiles_out * 3 + 0] = g_cs[gi];
                  h_meta[n_tiles_out * 3 + 1] = p0;
                  h_meta[n_tiles_out * 3 + 2] = cnt;
                  h_teid[n_tiles_out] = g_e[gi];
                  ++n_tiles_out;
                }
              }
            };
            pack_grouped(hits, n_hit, 0, n_hit_tiles);
            total_tiles = n_hit_tiles;
            pack_grouped(misses, n_miss, n_hit, total_tiles);
            if (use_zc_pack) {
              std::atomic_thread_fence(std::memory_order_release);
              d_rows_base = ctx.d_verify_pack_host + vp_off;
            } else {
              // Copy contiguous [rows(n_assign), slots(n_assign), meta(3*n_assign), teid(total_tiles)].
              const size_t total_ints = static_cast<size_t>(n_assign) * 5ULL + static_cast<size_t>(total_tiles);
              if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(ctx.d_verify_pack, ctx.h_verify_pack_pin, total_ints * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, ctx.stream);
              }
              d_rows_base = ctx.d_verify_pack;
            }
            d_slots_base = d_rows_base + n_assign;
            d_meta_base = d_slots_base + n_assign;
            d_teid_base = d_meta_base + n_assign * 3;
          } else {
            std::sort(hits, hits + n_hit, [](const SlotRec& a, const SlotRec& b) {
              return (a.cs != b.cs) ? (a.cs < b.cs) : (a.out < b.out);
            });
            std::sort(misses, misses + n_miss, [](const SlotRec& a, const SlotRec& b) {
              return (a.cs != b.cs) ? (a.cs < b.cs) : (a.out < b.out);
            });
            auto pack_tiles = [&](const SlotRec* recs, int r_n, int off, int& n_tiles_out) {
              for (int i = 0; i < r_n; ++i) {
                ctx.h_exp_row_ids_pin[off + i] = recs[i].row;
                ctx.h_exp_slot_ids_pin[off + i] = recs[i].out;
              }
              int p = 0;
              while (p < r_n) {
                int cs = recs[p].cs;
                int e = recs[p].e;
                int end = p + 1;
                while (end < r_n && recs[end].cs == cs) ++end;
                for (int p0 = p; p0 < end; p0 += 16) {
                  int cnt = std::min(16, end - p0);
                  ctx.h_moe_tile_meta_pin[n_tiles_out * 3 + 0] = cs;
                  ctx.h_moe_tile_meta_pin[n_tiles_out * 3 + 1] = p0;
                  ctx.h_moe_tile_meta_pin[n_tiles_out * 3 + 2] = cnt;
                  ctx.h_moe_tile_exp_ids_pin[n_tiles_out] = e;
                  ++n_tiles_out;
                }
                p = end;
              }
            };
            pack_tiles(hits, n_hit, 0, n_hit_tiles);
            total_tiles = n_hit_tiles;
            pack_tiles(misses, n_miss, n_hit, total_tiles);

            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(ctx.d_exp_row_ids, ctx.h_exp_row_ids_pin, size_t(n_assign) * 4,
                                   cudaMemcpyHostToDevice, ctx.stream);
            }
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(ctx.d_exp_slot_ids, ctx.h_exp_slot_ids_pin, size_t(n_assign) * 4,
                                   cudaMemcpyHostToDevice, ctx.stream);
            }
            if (ce == cudaSuccess && total_tiles > 0) {
              ce = cudaMemcpyAsync(ctx.d_moe_tile_meta, ctx.h_moe_tile_meta_pin, size_t(total_tiles) * 3 * 4,
                                   cudaMemcpyHostToDevice, ctx.stream);
            }
            if (ce == cudaSuccess && total_tiles > 0) {
              ce = cudaMemcpyAsync(ctx.d_moe_tile_exp_ids, ctx.h_moe_tile_exp_ids_pin, size_t(total_tiles) * 4,
                                   cudaMemcpyHostToDevice, ctx.stream);
            }
          }
          int n_miss_tiles = total_tiles - n_hit_tiles;
          const bool use_w4a4b_v = moe.is_w4a4;
          const bool use_w4a4_verify_hits =
              moe_verify_w4a4 && moe.is_w4a4 && n_hit > 0 && n_hit_tiles >= 6 &&
              ctx.w4a4_a_fp4 != nullptr && ctx.w4a4_a_sc != nullptr &&
              ctx.w4a4_mid_fp4 != nullptr && ctx.w4a4_mid_sc != nullptr &&
              static_cast<size_t>(M) * moe.H <= ctx.w4a4_a_cap_elems &&
              static_cast<size_t>(n_hit) * moe.moe_ffn <= ctx.w4a4_mid_cap_elems &&
              (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0 && (moe.moe_ffn & 15) == 0;
          if (do_sp) {
            sp.moe_cpu_pack += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - _tp0).count();
            sp.moe_hits_cnt += n_hit;
            sp.moe_misses_cnt += n_miss;
            sp.moe_umiss_cnt += n_umiss;
          }
          if (n_hit > 0 && ce == cudaSuccess) {
            SubopScope _s(sp.moe_res, ctx.stream, do_sp, ctx.device_id);
            bool did_w4a4_hits = false;
            if (use_w4a4_verify_hits) {
              ce = cuda::quant_bf16_to_nvfp4(
                  ctx.h, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, moe.H, ctx.stream);
              if (ce == cudaSuccess) {
                cudaError_t ge = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                    ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                    moe.gate_up_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                    d_rows_base, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                    ctx.stream, moe.gu_s_base, 16, d_teid_base);
                if (ge == cudaSuccess) {
                  did_w4a4_hits = true;
                  ce = ctx.use_geglu
                      ? cuda::generic_geglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, n_hit, moe.moe_ffn, ctx.stream)
                      : cuda::generic_swiglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, n_hit, moe.moe_ffn, ctx.stream);
                  if (ce == cudaSuccess) {
                    ce = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                        ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc,
                        reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                        reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                        moe.down_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                        nullptr, d_slots_base, ctx.exp_out_buf, moe.H, moe.moe_ffn,
                        ctx.stream, moe.dn_s_base, 16, d_teid_base);
                  }
                } else if (ge != cudaErrorNotSupported) {
                  ce = ge;
                }
              }
            }
            if (!did_w4a4_hits && ce == cudaSuccess) {
              if (use_w4a4b_v) {
                ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                    ctx.h,
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                    moe.gate_up_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                    d_rows_base, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                    ctx.stream, moe.gu_s_base, 16, d_teid_base, verify_fp32acc);
              } else {
                ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                    ctx.h,
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                    moe.gate_up_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                    d_rows_base, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                    ctx.stream, moe.gu_s_base, 16, d_teid_base, verify_fp32acc);
              }
              static const int moe_flush_kick = []() {
                const char* e = std::getenv("SMIDDY_MOE_FLUSH_KICK");
                return e ? std::atoi(e) : 2;
              }();
              if (ce == cudaSuccess && !do_sp && !ctx.in_graph_capture) {
                if (moe_flush_kick == 1) {
                  (void)cudaStreamQuery(ctx.stream);
                } else if (moe_flush_kick == 2 && ctx.cache_evict_ev != nullptr) {
                  (void)cudaEventRecord(ctx.cache_evict_ev, ctx.stream);
                }
              }
              if (ce == cudaSuccess) {
                ce = ctx.use_geglu
                    ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_hit, moe.moe_ffn, ctx.stream)
                    : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_hit, moe.moe_ffn, ctx.stream);
              }
              if (ce == cudaSuccess) {
                if (use_w4a4b_v) {
                  ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                      ctx.mid_buf,
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                      moe.down_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                      nullptr, d_slots_base, ctx.exp_out_buf, moe.H, moe.moe_ffn,
                      ctx.stream, moe.dn_s_base, 16, d_teid_base, verify_fp32acc);
                } else {
                  ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                      ctx.mid_buf,
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                      moe.down_s2, d_meta_base, n_hit_tiles, stride_u4, stride_u4,
                      nullptr, d_slots_base, ctx.exp_out_buf, moe.H, moe.moe_ffn,
                      ctx.stream, moe.dn_s_base, 16, d_teid_base, verify_fp32acc);
                }
              }
            }
          }
          if (n_miss > 0 && ce == cudaSuccess) {
            ce = run_shared_now();
            if (ce == cudaSuccess) {
              SubopScope _s(sp.moe_miss_wait, ctx.stream, do_sp, ctx.device_id);
              ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[n_umiss - 1], 0);
            }
            if (ce == cudaSuccess) {
              SubopScope _s(sp.moe_miss_run, ctx.stream, do_sp, ctx.device_id);
              if (use_w4a4b_v) {
                ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                    ctx.h,
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                    moe.gate_up_s2, d_meta_base + n_hit_tiles * 3, n_miss_tiles, stride_u4, stride_u4,
                    d_rows_base + n_hit, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                    ctx.stream, moe.gu_s_base, 16, d_teid_base + n_hit_tiles, verify_fp32acc);
              } else {
                ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                    ctx.h,
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                    reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                    moe.gate_up_s2, d_meta_base + n_hit_tiles * 3, n_miss_tiles, stride_u4, stride_u4,
                    d_rows_base + n_hit, nullptr, ctx.gate_buf, 2 * moe.moe_ffn, moe.H,
                    ctx.stream, moe.gu_s_base, 16, d_teid_base + n_hit_tiles, verify_fp32acc);
              }
              if (ce == cudaSuccess) {
                ce = ctx.use_geglu
                    ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_miss, moe.moe_ffn, ctx.stream)
                    : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_miss, moe.moe_ffn, ctx.stream);
              }
              if (ce == cudaSuccess) {
                if (use_w4a4b_v) {
                  ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                      ctx.mid_buf,
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                      moe.down_s2, d_meta_base + n_hit_tiles * 3, n_miss_tiles, stride_u4, stride_u4,
                      nullptr, d_slots_base + n_hit, ctx.exp_out_buf, moe.H, moe.moe_ffn,
                      ctx.stream, moe.dn_s_base, 16, d_teid_base + n_hit_tiles, verify_fp32acc);
                } else {
                  ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                      ctx.mid_buf,
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                      moe.down_s2, d_meta_base + n_hit_tiles * 3, n_miss_tiles, stride_u4, stride_u4,
                      nullptr, d_slots_base + n_hit, ctx.exp_out_buf, moe.H, moe.moe_ffn,
                      ctx.stream, moe.dn_s_base, 16, d_teid_base + n_hit_tiles, verify_fp32acc);
                }
              }
            }
          }
          if (ce == cudaSuccess) {
            if (shared_overlap != nullptr && shared_added_out != nullptr) {
              ce = run_shared_now();
              if (ce == cudaSuccess) ce = join_shared_async();
              if (ce == cudaSuccess) {
                SubopScope _s(sp.moe_reduce, ctx.stream, do_sp, ctx.device_id);
                const __nv_bfloat16* sg_ptr =
                    (shared_gate_overlap && shared_gate_overlap->N > 0) ? ctx.shared_gate_buf : nullptr;
                ce = cuda::generic_moe_reduce_weighted_bf16(
                    ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M,
                    ctx.shared_mlp_out, sg_ptr);
                if (ce == cudaSuccess) *shared_added_out = true;
              }
            } else {
              ce = join_shared_async();
              if (ce == cudaSuccess) {
                SubopScope _s(sp.moe_reduce, ctx.stream, do_sp, ctx.device_id);
                ce = cuda::generic_moe_reduce_weighted_bf16(
                    ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M);
              }
            }
          }
          if (ce == cudaSuccess) ce = join_shared_async();
          for (int pi = 0; pi < n_pinned; ++pi) ctx.lru_slot_pin[pinned_slots[pi]] = 0;
          return ce;
        }

        const int cap = ctx.moe_batch_meta_cap;
        int32_t* h_e = ctx.h_moe_batch_meta_pin;
        int32_t* h_cs = h_e + cap;
        int32_t* h_row = h_cs + cap;
        int32_t* h_out = h_row + cap;
        for (int i = 0; i < n_hit; ++i) {
          h_e[i] = hits[i].e;
          h_cs[i] = hits[i].cs;
          h_row[i] = hits[i].row;
          h_out[i] = hits[i].out;
        }
        for (int i = 0; i < n_miss; ++i) {
          int idx = n_hit + i;
          h_e[idx] = misses[i].e;
          h_cs[idx] = misses[i].cs;
          h_row[idx] = misses[i].row;
          h_out[idx] = misses[i].out;
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(
              ctx.d_moe_batch_meta, ctx.h_moe_batch_meta_pin,
              static_cast<size_t>(cap) * 4ULL * sizeof(int32_t),
              cudaMemcpyHostToDevice, ctx.stream);
        }
        const int32_t* d_e = ctx.d_moe_batch_meta;
        const int32_t* d_cs = d_e + cap;
        const int32_t* d_row = d_cs + cap;
        const int32_t* d_out = d_row + cap;

        const bool use_w4a4b_nd = moe.is_w4a4;
        if (n_hit > 0 && ce == cudaSuccess) {
          if (use_w4a4b_nd) {
            ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
                ctx.h,
                reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                moe.gate_up_s2, d_e, n_hit, stride_u4, stride_u4, true,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base,
                1, d_cs, d_row, nullptr);
          } else {
            ce = cuda::marlin_w4a16_moe_decode(
                ctx.h,
                reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                moe.gate_up_s2, d_e, n_hit, stride_u4, stride_u4, true,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base,
                1, d_cs, d_row, nullptr);
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_hit, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_hit, moe.moe_ffn, ctx.stream);
          }
          if (ce == cudaSuccess) {
            if (use_w4a4b_nd) {
              ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
                  ctx.mid_buf,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                  moe.down_s2, d_e, n_hit, stride_u4, stride_u4, true,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base,
                  1, d_cs, nullptr, d_out);
            } else {
              ce = cuda::marlin_w4a16_moe_decode(
                  ctx.mid_buf,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                  moe.down_s2, d_e, n_hit, stride_u4, stride_u4, true,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base,
                  1, d_cs, nullptr, d_out);
            }
          }
        }
        if (n_miss > 0 && ce == cudaSuccess) {
          ce = run_shared_now();
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[n_umiss - 1], 0);
          if (ce == cudaSuccess) {
            if (use_w4a4b_nd) {
              ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
                  ctx.h,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                  moe.gate_up_s2, d_e + n_hit, n_miss, stride_u4, stride_u4, true,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base,
                  1, d_cs + n_hit, d_row + n_hit, nullptr);
            } else {
              ce = cuda::marlin_w4a16_moe_decode(
                  ctx.h,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_gu_s),
                  moe.gate_up_s2, d_e + n_hit, n_miss, stride_u4, stride_u4, true,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base,
                  1, d_cs + n_hit, d_row + n_hit, nullptr);
            }
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_miss, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_miss, moe.moe_ffn, ctx.stream);
          }
          if (ce == cudaSuccess) {
            if (use_w4a4b_nd) {
              ce = cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
                  ctx.mid_buf,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                  moe.down_s2, d_e + n_hit, n_miss, stride_u4, stride_u4, true,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base,
                  1, d_cs + n_hit, nullptr, d_out + n_hit);
            } else {
              ce = cuda::marlin_w4a16_moe_decode(
                  ctx.mid_buf,
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(ctx.d_exp_cache + moe.off_dn_s),
                  moe.down_s2, d_e + n_hit, n_miss, stride_u4, stride_u4, true,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base,
                  1, d_cs + n_hit, nullptr, d_out + n_hit);
            }
          }
        }
        if (ce == cudaSuccess) {
          ce = join_shared_async();
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_moe_reduce_weighted_bf16(
              ctx.exp_out_buf, ctx.d_topk_weights, ctx.mlp_out, tk, ctx.mc.hidden_size, ctx.stream, M);
        }
        for (int pi = 0; pi < n_pinned; ++pi) ctx.lru_slot_pin[pinned_slots[pi]] = 0;
        return ce;
      }
      for (int pi = 0; pi < n_pinned; ++pi) ctx.lru_slot_pin[pinned_slots[pi]] = 0;
    }
  }

  // Prefill / multi-token grouped MoE path (disjoint host/device slice offsets -> zero async race).
  if (ce == cudaSuccess &&
      M > RuntimeContext::kMaxVerifyM &&
      moe.is_nvfp4 && !moe.offloaded &&
      ctx.h_exp_row_ids_pin != nullptr && ctx.d_exp_slot_ids != nullptr &&
      ctx.d_moe_tile_meta != nullptr &&
      (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0) {
    ce = cudaStreamSynchronize(ctx.stream);
    if (ce == cudaSuccess) {
      struct SliceRec { int m0; int sub_m; int sub_off; int loc_off; int n_loc; int tile_off; int n_tiles; };
      struct AssignG { int32_t e; int32_t m; int32_t slot; };
      std::vector<SliceRec> slices;
      slices.reserve((M + RuntimeContext::kMoeGroupedSubM - 1) / RuntimeContext::kMoeGroupedSubM);
      std::vector<AssignG> assigns;
      assigns.reserve(RuntimeContext::kMoeGroupedSubM * tk);
      int total_tiles = 0;
      int total_loc = 0;

      for (int m0 = 0; m0 < M; m0 += RuntimeContext::kMoeGroupedSubM) {
        int sub_m = std::min(RuntimeContext::kMoeGroupedSubM, M - m0);
        int sub_off = m0 * tk;
        int n_sub = sub_m * tk;
        assigns.clear();
        const int32_t* ids_sub = ctx.h_topk_ids_pin + sub_off;
        for (int m = 0; m < sub_m; ++m) {
          for (int k = 0; k < tk; ++k) {
            int idx = m * tk + k;
            int32_t eid = ids_sub[idx];
            if (moe.is_ep() && (eid < moe.ep_begin || eid >= moe.ep_end)) continue;
            assigns.push_back({moe.is_ep() ? (eid - moe.ep_begin) : eid, m, idx});
          }
        }
        std::sort(assigns.begin(), assigns.end(), [](const AssignG& a, const AssignG& b) {
          return (a.e != b.e) ? (a.e < b.e) : (a.slot < b.slot);
        });
        int n_loc = static_cast<int>(assigns.size());
        int loc_off = total_loc;
        int32_t* r_dst = ctx.h_exp_row_ids_pin + loc_off;
        int32_t* s_dst = ctx.h_exp_slot_ids_pin + loc_off;
        for (int i = 0; i < n_loc; ++i) {
          r_dst[i] = assigns[i].m;
          s_dst[i] = assigns[i].slot;
        }
        total_loc += n_loc;
        int tile_off = total_tiles;
        int pos = 0;
        constexpr int kTileM = 32;
        while (pos < n_loc) {
          int e = assigns[pos].e;
          int end = pos + 1;
          while (end < n_loc && assigns[end].e == e) ++end;
          for (int p0 = pos; p0 < end; p0 += kTileM) {
            int cnt = std::min(kTileM, end - p0);
            ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = e;
            ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = p0;
            ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = cnt;
            ++total_tiles;
          }
          pos = end;
        }
        slices.push_back({m0, sub_m, sub_off, loc_off, n_loc, tile_off, total_tiles - tile_off});
      }

      if (total_loc > 0) {
        ce = cudaMemcpyAsync(ctx.d_exp_row_ids, ctx.h_exp_row_ids_pin, size_t(total_loc) * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(ctx.d_exp_slot_ids, ctx.h_exp_slot_ids_pin, size_t(total_loc) * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && total_tiles > 0) {
          ce = cudaMemcpyAsync(ctx.d_moe_tile_meta, ctx.h_moe_tile_meta_pin, size_t(total_tiles) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
      }
      const bool use_w4a4_res =
          (M > 128) && moe.is_w4a4 && moe.fused_gate_up &&
          ctx.w4a4_a_fp4 != nullptr && ctx.w4a4_mid_fp4 != nullptr &&
          static_cast<size_t>(M) * moe.H <= ctx.w4a4_a_cap_elems;
      const bool use_w4a8_res =
          !use_w4a4_res && ctx.use_w4a8 && !moe.is_w4a4 && moe.fused_gate_up &&
          M >= 32 && (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0 &&
          ctx.w4a8_a_fp8 != nullptr && ctx.w4a8_mid_fp8 != nullptr &&
          static_cast<size_t>(M) * moe.H <= ctx.w4a8_a_cap_elems;
      if (use_w4a4_res && total_tiles > 0 && ce == cudaSuccess) {
        ce = cuda::quant_bf16_to_nvfp4(
            ctx.h, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, moe.H, ctx.stream);
      } else if (use_w4a8_res && total_tiles > 0 && ce == cudaSuccess) {
        ce = cuda::generic_quant_bf16_to_fp8_e4m3(
            ctx.h, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, moe.H, ctx.stream);
      }
      for (const auto& sl : slices) {
        if (ce != cudaSuccess) break;
        const __nv_bfloat16* h_sub = ctx.h + static_cast<size_t>(sl.m0) * ctx.mc.hidden_size;
        const float* w_sub = ctx.d_topk_weights + sl.sub_off;
        __nv_bfloat16* out_sub = ctx.mlp_out + static_cast<size_t>(sl.m0) * ctx.mc.hidden_size;
        if (sl.n_tiles == 0 || sl.n_loc == 0) {
          ce = cudaMemsetAsync(out_sub, 0, size_t(sl.sub_m) * ctx.mc.hidden_size * sizeof(__nv_bfloat16), ctx.stream);
          continue;
        }
        int n_sub = sl.n_loc;
        const int32_t* d_r = ctx.d_exp_row_ids + sl.loc_off;
        const int32_t* d_s = ctx.d_exp_slot_ids + sl.loc_off;
        const int32_t* d_tm = ctx.d_moe_tile_meta + sl.tile_off * 3;
        const bool slice_w4a4 = use_w4a4_res &&
            static_cast<size_t>(n_sub) * moe.moe_ffn <= ctx.w4a4_mid_cap_elems;
        const bool slice_w4a8 = use_w4a8_res &&
            static_cast<size_t>(n_sub) * moe.moe_ffn <= ctx.w4a8_mid_cap_elems &&
            static_cast<size_t>(n_sub) <= ctx.w4a8_mid_sc_cap;
        bool mid_already_q = false;
        if (moe.fused_gate_up) {
          constexpr int kTileM = 32;
          if (slice_w4a4) {
            ce = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                ctx.w4a4_a_fp4 + static_cast<size_t>(sl.m0) * (moe.H >> 1),
                ctx.w4a4_a_sc + static_cast<size_t>(sl.m0) * (moe.H >> 4),
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2,
                d_tm, sl.n_tiles,
                moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
                d_r, nullptr,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
          } else if (slice_w4a8) {
            ce = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
                ctx.w4a8_a_fp8 + static_cast<size_t>(sl.m0) * moe.H,
                ctx.w4a8_a_sc + sl.m0,
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2,
                d_tm, sl.n_tiles,
                moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
                d_r, nullptr,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
          } else if (moe.is_w4a4) {
            ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                h_sub,
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2,
                d_tm, sl.n_tiles,
                moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
                d_r, nullptr,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
          } else {
            ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                h_sub,
                reinterpret_cast<const uint4*>(moe.gate_up_b),
                reinterpret_cast<const uint4*>(moe.gate_up_s),
                moe.gate_up_s2,
                d_tm, sl.n_tiles,
                moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
                d_r, nullptr,
                ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
          }
          if (ce == cudaSuccess) {
            if (slice_w4a4 && (moe.moe_ffn & 15) == 0) {
              ce = ctx.use_geglu
                  ? cuda::generic_geglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, n_sub, moe.moe_ffn, ctx.stream)
                  : cuda::generic_swiglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, n_sub, moe.moe_ffn, ctx.stream);
              mid_already_q = true;
            } else {
              ce = ctx.use_geglu
                  ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_sub, moe.moe_ffn, ctx.stream)
                  : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, n_sub, moe.moe_ffn, ctx.stream);
            }
          }
        } else {
          constexpr int kTileM = 32;
          ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
              h_sub,
              reinterpret_cast<const uint4*>(moe.gate_b),
              reinterpret_cast<const uint4*>(moe.gate_s),
              moe.gate_s2,
              d_tm, sl.n_tiles,
              moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
              d_r, nullptr,
              ctx.gate_buf, moe.moe_ffn, moe.H, ctx.stream, moe.g_s_base, kTileM);
          if (ce == cudaSuccess) {
            ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                h_sub,
                reinterpret_cast<const uint4*>(moe.up_b),
                reinterpret_cast<const uint4*>(moe.up_s),
                moe.up_s2,
                d_tm, sl.n_tiles,
                moe.gu_b_bytes / 16, moe.gu_s_bytes / 16,
                d_r, nullptr,
                ctx.up_buf, moe.moe_ffn, moe.H, ctx.stream, moe.u_s_base, kTileM);
          }
          if (ce == cudaSuccess) {
            ce = ctx.use_geglu
                ? cuda::generic_geglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_sub, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_bf16(ctx.gate_buf, ctx.up_buf, ctx.mid_buf, n_sub, moe.moe_ffn, ctx.stream);
          }
        }
        if (ce == cudaSuccess) {
          constexpr int kTileM = 32;
          if (slice_w4a4) {
            if (!mid_already_q) {
              ce = cuda::quant_bf16_to_nvfp4(
                  ctx.mid_buf, nullptr, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, n_sub, moe.moe_ffn, ctx.stream);
            }
            if (ce == cudaSuccess) {
              ce = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                  ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc,
                  reinterpret_cast<const uint4*>(moe.down_b),
                  reinterpret_cast<const uint4*>(moe.down_s),
                  moe.down_s2,
                  d_tm, sl.n_tiles,
                  moe.dn_b_bytes / 16, moe.dn_s_bytes / 16,
                  nullptr, d_s,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
            }
          } else if (slice_w4a8) {
            ce = cuda::generic_quant_bf16_to_fp8_e4m3(
                ctx.mid_buf, ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc, n_sub, moe.moe_ffn, ctx.stream);
            if (ce == cudaSuccess) {
              ce = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
                  ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc,
                  reinterpret_cast<const uint4*>(moe.down_b),
                  reinterpret_cast<const uint4*>(moe.down_s),
                  moe.down_s2,
                  d_tm, sl.n_tiles,
                  moe.dn_b_bytes / 16, moe.dn_s_bytes / 16,
                  nullptr, d_s,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
            }
          } else if (moe.is_w4a4) {
            ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(moe.down_b),
                reinterpret_cast<const uint4*>(moe.down_s),
                moe.down_s2,
                d_tm, sl.n_tiles,
                moe.dn_b_bytes / 16, moe.dn_s_bytes / 16,
                nullptr, d_s,
                ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
          } else {
            ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(moe.down_b),
                reinterpret_cast<const uint4*>(moe.down_s),
                moe.down_s2,
                d_tm, sl.n_tiles,
                moe.dn_b_bytes / 16, moe.dn_s_bytes / 16,
                nullptr, d_s,
                ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
          }
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_moe_reduce_weighted_bf16(
              ctx.exp_out_buf, w_sub, out_sub, tk, ctx.mc.hidden_size, ctx.stream, sl.sub_m,
              nullptr, nullptr,
              moe.is_ep() ? (ctx.d_topk_ids + sl.sub_off) : nullptr, moe.ep_begin, moe.ep_end);
        }
      }
      return ce;
    }
  }

  // Warm Pool Prefill path: execute persistent LRU-resident experts directly from
  // d_exp_cache [0, lru_cap) while overlapping compact cold-expert DMA in reserved
  // ping-pong slab slots [lru_cap, exp_cache_slots). Zero LRU eviction during prefill!
  if (ce == cudaSuccess &&
      M > RuntimeContext::kMaxVerifyM &&
      moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up &&
      ctx.d_exp_cache != nullptr && ctx.prefill_slab_slots >= 2 && ctx.lru_cap >= 1 &&
      ctx.exp_cache_stride >= moe.exp_packed_stride &&
      ctx.dma_stream != nullptr &&
      ctx.h_exp_row_ids_pin != nullptr && ctx.d_exp_slot_ids != nullptr &&
      ctx.h_exp_weights_pin != nullptr &&
      ctx.d_moe_tile_meta != nullptr && ctx.d_moe_tile_exp_ids != nullptr &&
      ctx.d_red_meta != nullptr &&
      (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0) {
    const int max_sub_rows = std::max<int>(ctx.moe_max_sub_rows, std::max<int>(ctx.chunk_m, RuntimeContext::kMoeGroupedSubM * tk));
    const bool use_w4a4_wp =
        (M > 128) && moe.is_w4a4 && ctx.w4a4_a_fp4 != nullptr && ctx.w4a4_mid_fp4 != nullptr &&
        static_cast<size_t>(M) * moe.H <= ctx.w4a4_a_cap_elems &&
        static_cast<size_t>(max_sub_rows) * moe.moe_ffn <= ctx.w4a4_mid_cap_elems;
    const bool use_w4a8_wp =
        !use_w4a4_wp && ctx.use_w4a8 && !moe.is_w4a4 && M >= 32 &&
        ctx.w4a8_a_fp8 != nullptr && ctx.w4a8_mid_fp8 != nullptr &&
        static_cast<size_t>(M) * moe.H <= ctx.w4a8_a_cap_elems &&
        static_cast<size_t>(max_sub_rows) * moe.moe_ffn <= ctx.w4a8_mid_cap_elems &&
        static_cast<size_t>(max_sub_rows) <= ctx.w4a8_mid_sc_cap;
    std::chrono::steady_clock::time_point _twp0;
    const bool overlapped_router_wp = (!do_sp && ctx.router_done_ev != nullptr);
    const bool use_f64_wp_acc = (ctx.mlp_out_f64 != nullptr);
    const bool use_f32_wp_acc = (!use_f64_wp_acc && ctx.mlp_out_f32 != nullptr);
    if (overlapped_router_wp) {
      ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
      if (ce == cudaSuccess) ce = run_shared_now();
      if (ce == cudaSuccess) {
        ce = use_f64_wp_acc
            ? cudaMemsetAsync(ctx.mlp_out_f64, 0, size_t(M) * ctx.mc.hidden_size * sizeof(double), ctx.stream)
            : (use_f32_wp_acc
                ? cudaMemsetAsync(ctx.mlp_out_f32, 0, size_t(M) * ctx.mc.hidden_size * sizeof(float), ctx.stream)
                : cudaMemsetAsync(ctx.mlp_out, 0, size_t(M) * ctx.mc.hidden_size * sizeof(__nv_bfloat16), ctx.stream));
      }
      if (use_w4a4_wp && ce == cudaSuccess) {
        ce = cuda::quant_bf16_to_nvfp4(
            ctx.h, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, moe.H, ctx.stream);
      } else if (use_w4a8_wp && ce == cudaSuccess) {
        ce = cuda::generic_quant_bf16_to_fp8_e4m3(
            ctx.h, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, moe.H, ctx.stream);
      }
      if (ce == cudaSuccess) ce = cudaEventSynchronize(ctx.router_done_ev);
    } else {
      ce = use_f64_wp_acc
          ? cudaMemsetAsync(ctx.mlp_out_f64, 0, size_t(M) * ctx.mc.hidden_size * sizeof(double), ctx.stream)
          : (use_f32_wp_acc
              ? cudaMemsetAsync(ctx.mlp_out_f32, 0, size_t(M) * ctx.mc.hidden_size * sizeof(float), ctx.stream)
              : cudaMemsetAsync(ctx.mlp_out, 0, size_t(M) * ctx.mc.hidden_size * sizeof(__nv_bfloat16), ctx.stream));
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
    }
    if (do_sp) _twp0 = std::chrono::steady_clock::now();
    if (ce == cudaSuccess) {
      const int base_e = li * moe.E;
      const bool use_pf =
          (ctx.prefill_pf_active && ctx.prefill_pf_layer == li && ctx.prefill_pf_slot >= 0);
      const int pf_slot = use_pf ? ctx.prefill_pf_slot : -1;
      if (use_pf) {
        ctx.prefill_pf_active = false;
        ctx.prefill_pf_layer = -1;
        ctx.prefill_pf_slot = -1;
      }
      const bool use_gpu_wp = can_gpu_wp_pack;
      const int slab_B = std::max(1, std::min(moe.E, ctx.prefill_slab_slots / 2));
      const int kTileM =
          (use_w4a4_wp && (moe.H % 128) == 0 && ((2 * moe.moe_ffn) % 128) == 0) ? 64 : 32;

      struct SubBatchW {
        int b_begin;
        int batch_n;
        int tile_off;
        int n_tiles;
        int red_meta_off;
        int n_red_groups;
      };
      struct ColdSlabW {
        std::vector<int32_t> eids;
        int sb_begin;
        int sb_end;
      };
      std::vector<SubBatchW> res_sbs;
      std::vector<SubBatchW> pf_sbs;
      std::vector<SubBatchW> cold_sbs;
      std::vector<ColdSlabW> slabs;
      res_sbs.reserve(8);
      pf_sbs.reserve(4);
      cold_sbs.reserve(4);
      slabs.reserve(4);

      int n_res = 0;
      int n_pf_cold = 0;
      int n_ovf_cold = 0;
      int total_tiles = 0;
      int total_red_groups = 0;

      if (use_gpu_wp) {
        struct ExpItem { int32_t local_id; int32_t e_abs; int32_t off; int32_t cnt; };
        std::vector<ExpItem> res_e, pf_e, ovf_e;
        res_e.reserve(moe.E);
        pf_e.reserve(slab_B);
        ovf_e.reserve(moe.E);
        for (int e = 0; e < moe.E; ++e) {
          int cnt = ctx.h_wp_exp_cnt_pin[e];
          ctx.h_wp_exp_off_pin[e] = 0;
          if (cnt <= 0) continue;
          int cs = ctx.exp_to_slot[base_e + e];
          if (cs >= 0 && cs < ctx.lru_cap) {
            ctx.slot_last_use[cs] = ++ctx.lru_clock;
            ctx.lru_touch(cs);
            res_e.push_back({cs, e, 0, cnt});
          } else if (use_pf && e < static_cast<int>(ctx.prefill_pf_eid_to_pos.size()) &&
                     ctx.prefill_pf_eid_to_pos[e] >= 0) {
            pf_e.push_back({ctx.prefill_pf_eid_to_pos[e], e, 0, cnt});
          } else {
            ovf_e.push_back({0, e, 0, cnt});
          }
        }
        int cursor = 0;
        for (auto& it : res_e) { it.off = cursor; ctx.h_wp_exp_off_pin[it.e_abs] = cursor; cursor += it.cnt; }
        n_res = cursor;
        for (auto& it : pf_e) { it.off = cursor; ctx.h_wp_exp_off_pin[it.e_abs] = cursor; cursor += it.cnt; }
        n_pf_cold = cursor - n_res;
        for (auto& it : ovf_e) { it.off = cursor; ctx.h_wp_exp_off_pin[it.e_abs] = cursor; cursor += it.cnt; }
        n_ovf_cold = cursor - n_res - n_pf_cold;
        ctx.lru_hits += static_cast<uint64_t>(n_res);
        ctx.lru_misses += static_cast<uint64_t>(n_pf_cold + n_ovf_cold);

        auto pack_exp_range = [&](const std::vector<ExpItem>& items, int idx0, int idx1,
                                  std::vector<SubBatchW>& out_sbs) {
          if (idx0 >= idx1) return;
          int sb_begin_off = items[idx0].off;
          int sb_rows = 0;
          int sb_tile_off = total_tiles;
          auto flush_sb = [&]() {
            if (sb_rows <= 0) return;
            out_sbs.push_back({sb_begin_off, sb_rows, sb_tile_off, total_tiles - sb_tile_off, 0, 0});
            sb_begin_off += sb_rows;
            sb_rows = 0;
            sb_tile_off = total_tiles;
          };
          for (int i = idx0; i < idx1; ++i) {
            int rem = items[i].cnt;
            while (rem > 0) {
              if (sb_rows > 0 && sb_rows + rem > max_sub_rows && rem <= max_sub_rows) flush_sb();
              int take = std::min(rem, max_sub_rows - sb_rows);
              if (take <= 0) { flush_sb(); continue; }
              for (int p0 = 0; p0 < take; p0 += kTileM) {
                int tc = std::min(kTileM, take - p0);
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = items[i].local_id;
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = sb_rows + p0;
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = tc;
                ctx.h_moe_tile_exp_ids_pin[total_tiles] = items[i].e_abs;
                ++total_tiles;
              }
              sb_rows += take;
              rem -= take;
              if (sb_rows == max_sub_rows) flush_sb();
            }
          }
          flush_sb();
        };

        pack_exp_range(res_e, 0, static_cast<int>(res_e.size()), res_sbs);
        pack_exp_range(pf_e, 0, static_cast<int>(pf_e.size()), pf_sbs);
        for (int s0 = 0; s0 < static_cast<int>(ovf_e.size()); s0 += slab_B) {
          int s1 = std::min<int>(static_cast<int>(ovf_e.size()), s0 + slab_B);
          ColdSlabW sl;
          sl.eids.reserve(s1 - s0);
          for (int i = s0; i < s1; ++i) {
            sl.eids.push_back(ovf_e[i].e_abs);
            ovf_e[i].local_id = i - s0;
          }
          sl.sb_begin = static_cast<int>(cold_sbs.size());
          pack_exp_range(ovf_e, s0, s1, cold_sbs);
          sl.sb_end = static_cast<int>(cold_sbs.size());
          slabs.push_back(std::move(sl));
        }

        ce = cudaMemcpyAsync(ctx.d_wp_exp_off, ctx.h_wp_exp_off_pin,
                             size_t(moe.E) * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream);
        if (ce == cudaSuccess && total_tiles > 0) {
          ce = cudaMemcpyAsync(ctx.d_moe_tile_meta, ctx.h_moe_tile_meta_pin,
                               size_t(total_tiles) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && total_tiles > 0) {
          ce = cudaMemcpyAsync(ctx.d_moe_tile_exp_ids, ctx.h_moe_tile_exp_ids_pin,
                               size_t(total_tiles) * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && ctx.router_done_ev != nullptr) {
          ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_wp_scatter_assigns_inv(
              ctx.d_topk_ids, ctx.d_wp_exp_off,
              ctx.d_exp_row_ids, ctx.d_exp_slot_ids, n_assign, tk, ctx.stream);
        }
      } else {
        // O(N + E) counting sort using pre-allocated RuntimeContext buffers (zero heap allocs after layer 0).
        auto& exp_slot_map = ctx.wp_exp_slot_map;
        auto& exp_pf_pos = ctx.wp_exp_pf_pos;
        auto& exp_cnt = ctx.wp_exp_cnt;
        auto& exp_off = ctx.wp_exp_off;
        exp_slot_map.assign(moe.E, -1);
        exp_pf_pos.assign(moe.E, -1);
        exp_cnt.assign(moe.E, 0);
        for (int e = 0; e < moe.E; ++e) {
          int cs = ctx.exp_to_slot[base_e + e];
          if (cs >= 0 && cs < ctx.lru_cap) {
            exp_slot_map[e] = cs;
          } else if (use_pf && e < static_cast<int>(ctx.prefill_pf_eid_to_pos.size())) {
            exp_pf_pos[e] = ctx.prefill_pf_eid_to_pos[e];
          }
        }
        for (int idx = 0; idx < n_assign; ++idx) {
          ++exp_cnt[ctx.h_topk_ids_pin[idx]];
        }
        exp_off.assign(moe.E, 0);
        for (int e = 0; e < moe.E; ++e) {
          if (exp_cnt[e] == 0) continue;
          int cs = exp_slot_map[e];
          if (cs >= 0) {
            ctx.slot_last_use[cs] = ++ctx.lru_clock;
            ctx.lru_touch(cs);
            exp_off[e] = n_res;
            n_res += exp_cnt[e];
          } else if (exp_pf_pos[e] >= 0) {
            exp_off[e] = n_pf_cold;
            n_pf_cold += exp_cnt[e];
          } else {
            exp_off[e] = n_ovf_cold;
            n_ovf_cold += exp_cnt[e];
          }
        }
        ctx.lru_hits += static_cast<uint64_t>(n_res);
        ctx.lru_misses += static_cast<uint64_t>(n_pf_cold + n_ovf_cold);
        auto& res_a = ctx.wp_res_a;
        auto& pf_cold_a = ctx.wp_pf_a;
        auto& cold_a = ctx.wp_cold_a;
        res_a.resize(n_res);
        pf_cold_a.resize(n_pf_cold);
        cold_a.resize(n_ovf_cold);
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < tk; ++k) {
            int idx = m * tk + k;
            int e = ctx.h_topk_ids_pin[idx];
            float w = ctx.h_topk_weights_pin[idx];
            int cs = exp_slot_map[e];
            if (cs >= 0) {
              res_a[exp_off[e]++] = {cs, e, m, w};
            } else if (exp_pf_pos[e] >= 0) {
              pf_cold_a[exp_off[e]++] = {e, m, w};
            } else {
              cold_a[exp_off[e]++] = {e, m, w};
            }
          }
        }

        auto& bucket_head = ctx.wp_bucket_head;
        auto& bucket_next = ctx.wp_bucket_next;
        auto& touched_m = ctx.wp_touched_m;
        if (static_cast<int>(bucket_head.size()) < M) bucket_head.assign(M, -1);
        else std::fill(bucket_head.begin(), bucket_head.begin() + M, -1);
        const int bn_cap = std::min(n_assign, max_sub_rows);
        if (static_cast<int>(bucket_next.size()) < bn_cap) bucket_next.assign(bn_cap, -1);
        touched_m.clear();
        if (static_cast<int>(touched_m.capacity()) < std::min(M, max_sub_rows)) {
          touched_m.reserve(std::min(M, max_sub_rows));
        }

        // Pack resident batches into [0, n_res).
        int rb = 0;
        while (rb < n_res) {
          int r_end = std::min(n_res, rb + max_sub_rows);
          if (r_end < n_res) {
            int clean = r_end;
            while (clean > rb && res_a[clean].cs == res_a[clean - 1].cs) --clean;
            if (clean > rb) r_end = clean;
          }
          int batch_n = r_end - rb;
          int tile_off = total_tiles;
          int red_meta_off = total_red_groups;
          touched_m.clear();
          for (int r = 0; r < batch_n; ++r) {
            int m = res_a[rb + r].m;
            ctx.h_exp_row_ids_pin[rb + r] = m;
            if (bucket_head[m] < 0) touched_m.push_back(m);
            bucket_next[r] = bucket_head[m];
            bucket_head[m] = r;
          }
          int rp = 0;
          while (rp < batch_n) {
            int cs = res_a[rb + rp].cs;
            int e_abs = res_a[rb + rp].e;
            int rend = rp + 1;
            while (rend < batch_n && res_a[rb + rend].cs == cs) ++rend;
            for (int p0 = rp; p0 < rend; p0 += kTileM) {
              int tc = std::min(kTileM, rend - p0);
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = cs;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = p0;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = tc;
              ctx.h_moe_tile_exp_ids_pin[total_tiles] = e_abs;
              ++total_tiles;
            }
            rp = rend;
          }
          int rel_off = 0;
          for (int m : touched_m) {
            int r = bucket_head[m];
            bucket_head[m] = -1;
            int m_start = rel_off;
            while (r >= 0) {
              ctx.h_exp_slot_ids_pin[rb + rel_off] = r;
              ctx.h_exp_weights_pin[rb + rel_off] = res_a[rb + r].w;
              ++rel_off;
              r = bucket_next[r];
            }
            ctx.h_red_meta_pin[total_red_groups * 3 + 0] = m;
            ctx.h_red_meta_pin[total_red_groups * 3 + 1] = m_start;
            ctx.h_red_meta_pin[total_red_groups * 3 + 2] = rel_off - m_start;
            ++total_red_groups;
          }
          res_sbs.push_back({rb, batch_n, tile_off, total_tiles - tile_off,
                             red_meta_off, total_red_groups - red_meta_off});
          rb = r_end;
        }

        // Pack cross-layer prefetched cold experts into [n_res, n_res + n_pf_cold).
        int pb = 0;
        while (pb < n_pf_cold) {
          int p_end = std::min(n_pf_cold, pb + max_sub_rows);
          if (p_end < n_pf_cold) {
            int clean = p_end;
            while (clean > pb && pf_cold_a[clean].e == pf_cold_a[clean - 1].e) --clean;
            if (clean > pb) p_end = clean;
          }
          int batch_n = p_end - pb;
          int base_off = n_res + pb;
          int tile_off = total_tiles;
          int red_meta_off = total_red_groups;
          touched_m.clear();
          for (int r = 0; r < batch_n; ++r) {
            int m = pf_cold_a[pb + r].m;
            ctx.h_exp_row_ids_pin[base_off + r] = m;
            if (bucket_head[m] < 0) touched_m.push_back(m);
            bucket_next[r] = bucket_head[m];
            bucket_head[m] = r;
          }
          int rp = 0;
          while (rp < batch_n) {
            int e_abs = pf_cold_a[pb + rp].e;
            int local_idx = exp_pf_pos[e_abs];
            int rend = rp + 1;
            while (rend < batch_n && pf_cold_a[pb + rend].e == e_abs) ++rend;
            for (int p0 = rp; p0 < rend; p0 += kTileM) {
              int tc = std::min(kTileM, rend - p0);
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = local_idx;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = p0;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = tc;
              ctx.h_moe_tile_exp_ids_pin[total_tiles] = e_abs;
              ++total_tiles;
            }
            rp = rend;
          }
          int rel_off = 0;
          for (int m : touched_m) {
            int r = bucket_head[m];
            bucket_head[m] = -1;
            int m_start = rel_off;
            while (r >= 0) {
              ctx.h_exp_slot_ids_pin[base_off + rel_off] = r;
              ctx.h_exp_weights_pin[base_off + rel_off] = pf_cold_a[pb + r].w;
              ++rel_off;
              r = bucket_next[r];
            }
            ctx.h_red_meta_pin[total_red_groups * 3 + 0] = m;
            ctx.h_red_meta_pin[total_red_groups * 3 + 1] = m_start;
            ctx.h_red_meta_pin[total_red_groups * 3 + 2] = rel_off - m_start;
            ++total_red_groups;
          }
          pf_sbs.push_back({base_off, batch_n, tile_off, total_tiles - tile_off,
                            red_meta_off, total_red_groups - red_meta_off});
          pb = p_end;
        }

        // Pack compact overflow cold slabs (unique cold experts only) into [n_res + n_pf_cold, n_assign).
        const int ovf_base = n_res + n_pf_cold;
        int cp = 0;
        while (cp < n_ovf_cold) {
          ColdSlabW sl;
          sl.eids.reserve(slab_B);
          int s_end = cp;
          while (s_end < n_ovf_cold) {
            int e = cold_a[s_end].e;
            if (sl.eids.empty() || sl.eids.back() != e) {
              if (static_cast<int>(sl.eids.size()) >= slab_B) break;
              sl.eids.push_back(e);
            }
            ++s_end;
          }
          sl.sb_begin = static_cast<int>(cold_sbs.size());
          int b_begin = cp;
          int eid_cursor = 0;
          while (b_begin < s_end) {
            int b_end = std::min(s_end, b_begin + max_sub_rows);
            if (b_end < s_end) {
              int clean = b_end;
              while (clean > b_begin && cold_a[clean].e == cold_a[clean - 1].e) --clean;
              if (clean > b_begin) b_end = clean;
            }
            int batch_n = b_end - b_begin;
            int base_off = ovf_base + b_begin;
            int tile_off = total_tiles;
            int red_meta_off = total_red_groups;
            touched_m.clear();
            for (int r = 0; r < batch_n; ++r) {
              int m = cold_a[b_begin + r].m;
              ctx.h_exp_row_ids_pin[base_off + r] = m;
              if (bucket_head[m] < 0) touched_m.push_back(m);
              bucket_next[r] = bucket_head[m];
              bucket_head[m] = r;
            }
            int rp = 0;
            while (rp < batch_n) {
              int e_abs = cold_a[b_begin + rp].e;
              while (eid_cursor < static_cast<int>(sl.eids.size()) && sl.eids[eid_cursor] < e_abs) ++eid_cursor;
              int local_idx = eid_cursor;
              int rend = rp + 1;
              while (rend < batch_n && cold_a[b_begin + rend].e == e_abs) ++rend;
              for (int p0 = rp; p0 < rend; p0 += kTileM) {
                int tc = std::min(kTileM, rend - p0);
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = local_idx;
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = p0;
                ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = tc;
                ctx.h_moe_tile_exp_ids_pin[total_tiles] = e_abs;
                ++total_tiles;
              }
              rp = rend;
            }
            int rel_off = 0;
            for (int m : touched_m) {
              int r = bucket_head[m];
              bucket_head[m] = -1;
              int m_start = rel_off;
              while (r >= 0) {
                ctx.h_exp_slot_ids_pin[base_off + rel_off] = r;
                ctx.h_exp_weights_pin[base_off + rel_off] = cold_a[b_begin + r].w;
                ++rel_off;
                r = bucket_next[r];
              }
              ctx.h_red_meta_pin[total_red_groups * 3 + 0] = m;
              ctx.h_red_meta_pin[total_red_groups * 3 + 1] = m_start;
              ctx.h_red_meta_pin[total_red_groups * 3 + 2] = rel_off - m_start;
              ++total_red_groups;
            }
            cold_sbs.push_back({base_off, batch_n, tile_off, total_tiles - tile_off,
                                red_meta_off, total_red_groups - red_meta_off});
            b_begin = b_end;
          }
          sl.sb_end = static_cast<int>(cold_sbs.size());
          slabs.push_back(std::move(sl));
          cp = s_end;
        }

        ce = cudaMemcpyAsync(ctx.d_exp_row_ids, ctx.h_exp_row_ids_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(ctx.d_exp_slot_ids, ctx.h_exp_slot_ids_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(ctx.d_exp_weights, ctx.h_exp_weights_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && total_tiles > 0) {
          ce = cudaMemcpyAsync(ctx.d_moe_tile_meta, ctx.h_moe_tile_meta_pin, size_t(total_tiles) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && total_tiles > 0) {
          ce = cudaMemcpyAsync(ctx.d_moe_tile_exp_ids, ctx.h_moe_tile_exp_ids_pin, size_t(total_tiles) * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && total_red_groups > 0) {
          ce = cudaMemcpyAsync(ctx.d_red_meta, ctx.h_red_meta_pin, size_t(total_red_groups) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && ctx.router_done_ev != nullptr) {
          ce = cudaEventRecord(ctx.router_done_ev, ctx.stream);
        }
      }

      const size_t stride_b = moe.exp_packed_stride;
      const size_t cache_stride_u4 = ctx.exp_cache_stride / 16;
      uint8_t* slab_base = ctx.d_exp_cache + static_cast<size_t>(ctx.lru_cap) * ctx.exp_cache_stride;
      const size_t slab_bytes_cap = static_cast<size_t>(slab_B) * ctx.exp_cache_stride;

      auto prefetch_cold = [&](int si, int slot) -> cudaError_t {
        const auto& sl = slabs[si];
        uint8_t* dst_base = slab_base + static_cast<size_t>(slot) * slab_bytes_cap;
        const bool coalesce = (ctx.exp_cache_stride == stride_b);
        cudaError_t pe = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
        for (size_t i = 0; i < sl.eids.size() && pe == cudaSuccess; ) {
          size_t j = i;
          if (coalesce) {
            while (j + 1 < sl.eids.size() && sl.eids[j + 1] == sl.eids[j] + 1) ++j;
          }
          const size_t cnt = j - i + 1;
          pe = cudaMemcpyAsync(
              dst_base + i * ctx.exp_cache_stride,
              moe.h_exp_packed + static_cast<size_t>(sl.eids[i]) * stride_b,
              cnt * stride_b,
              cudaMemcpyHostToDevice,
              ctx.dma_stream);
          i = j + 1;
        }
        if (pe == cudaSuccess) pe = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
        return pe;
      };

      auto run_sb = [&](const SubBatchW& sb, const uint8_t* w_base) -> cudaError_t {
        cudaError_t re = cudaSuccess;
        if (use_w4a4_wp) {
          re = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_b),
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_s),
              moe.gate_up_s2,
              ctx.d_moe_tile_meta + sb.tile_off * 3,
              sb.n_tiles, cache_stride_u4, cache_stride_u4,
              ctx.d_exp_row_ids + sb.b_begin, nullptr,
              ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM,
              ctx.d_moe_tile_exp_ids + sb.tile_off);
        } else if (use_w4a8_wp) {
          re = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
              ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_b),
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_s),
              moe.gate_up_s2,
              ctx.d_moe_tile_meta + sb.tile_off * 3,
              sb.n_tiles, cache_stride_u4, cache_stride_u4,
              ctx.d_exp_row_ids + sb.b_begin, nullptr,
              ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM,
              ctx.d_moe_tile_exp_ids + sb.tile_off);
        } else if (moe.is_w4a4) {
          re = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
              ctx.h,
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_b),
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_s),
              moe.gate_up_s2,
              ctx.d_moe_tile_meta + sb.tile_off * 3,
              sb.n_tiles, cache_stride_u4, cache_stride_u4,
              ctx.d_exp_row_ids + sb.b_begin, nullptr,
              ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM,
              ctx.d_moe_tile_exp_ids + sb.tile_off);
        } else {
          re = cuda::generic_marlin_w4a16_moe_grouped_bf16(
              ctx.h,
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_b),
              reinterpret_cast<const uint4*>(w_base + moe.off_gu_s),
              moe.gate_up_s2,
              ctx.d_moe_tile_meta + sb.tile_off * 3,
              sb.n_tiles, cache_stride_u4, cache_stride_u4,
              ctx.d_exp_row_ids + sb.b_begin, nullptr,
              ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM,
              ctx.d_moe_tile_exp_ids + sb.tile_off);
        }
        if (re == cudaSuccess) {
          if (use_w4a4_wp && (moe.moe_ffn & 15) == 0) {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
          } else {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, sb.batch_n, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, sb.batch_n, moe.moe_ffn, ctx.stream);
          }
        }
        if (re == cudaSuccess) {
          if (use_w4a4_wp) {
            if ((moe.moe_ffn & 15) != 0) {
              re = cuda::quant_bf16_to_nvfp4(
                  ctx.mid_buf, nullptr, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
            }
            if (re == cudaSuccess) {
              re = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                  ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc,
                  reinterpret_cast<const uint4*>(w_base + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(w_base + moe.off_dn_s),
                  moe.down_s2,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles, cache_stride_u4, cache_stride_u4,
                  nullptr, nullptr,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM,
                  ctx.d_moe_tile_exp_ids + sb.tile_off);
            }
          } else if (use_w4a8_wp) {
            re = cuda::generic_quant_bf16_to_fp8_e4m3(
                ctx.mid_buf, ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
            if (re == cudaSuccess) {
              re = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
                  ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc,
                  reinterpret_cast<const uint4*>(w_base + moe.off_dn_b),
                  reinterpret_cast<const uint4*>(w_base + moe.off_dn_s),
                  moe.down_s2,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles, cache_stride_u4, cache_stride_u4,
                  nullptr, nullptr,
                  ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM,
                  ctx.d_moe_tile_exp_ids + sb.tile_off);
            }
          } else if (moe.is_w4a4) {
            re = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(w_base + moe.off_dn_b),
                reinterpret_cast<const uint4*>(w_base + moe.off_dn_s),
                moe.down_s2,
                ctx.d_moe_tile_meta + sb.tile_off * 3,
                sb.n_tiles, cache_stride_u4, cache_stride_u4,
                nullptr, nullptr,
                ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM,
                ctx.d_moe_tile_exp_ids + sb.tile_off);
          } else {
            re = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(w_base + moe.off_dn_b),
                reinterpret_cast<const uint4*>(w_base + moe.off_dn_s),
                moe.down_s2,
                ctx.d_moe_tile_meta + sb.tile_off * 3,
                sb.n_tiles, cache_stride_u4, cache_stride_u4,
                nullptr, nullptr,
                ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM,
                ctx.d_moe_tile_exp_ids + sb.tile_off);
          }
        }
        if (re == cudaSuccess) {
          if (use_gpu_wp) {
            re = use_f64_wp_acc
                ? cuda::generic_moe_range_gather_add_f64(
                      ctx.exp_out_buf,
                      ctx.d_exp_slot_ids,
                      ctx.d_topk_weights,
                      ctx.mlp_out_f64,
                      M, tk, moe.H,
                      sb.b_begin, sb.batch_n,
                      ctx.stream)
                : (use_f32_wp_acc
                    ? cuda::generic_moe_range_gather_add_f32(
                          ctx.exp_out_buf,
                          ctx.d_exp_slot_ids,
                          ctx.d_topk_weights,
                          ctx.mlp_out_f32,
                          M, tk, moe.H,
                          sb.b_begin, sb.batch_n,
                          ctx.stream)
                    : cuda::generic_moe_range_gather_add_bf16(
                          ctx.exp_out_buf,
                          ctx.d_exp_slot_ids,
                          ctx.d_topk_weights,
                          ctx.mlp_out,
                          M, tk, moe.H,
                          sb.b_begin, sb.batch_n,
                          ctx.stream));
          } else {
            re = use_f64_wp_acc
                ? cuda::generic_moe_segmented_add_f64(
                      ctx.exp_out_buf,
                      ctx.d_red_meta + sb.red_meta_off * 3,
                      ctx.d_exp_slot_ids + sb.b_begin,
                      ctx.d_exp_weights + sb.b_begin,
                      ctx.mlp_out_f64,
                      sb.n_red_groups,
                      moe.H,
                      ctx.stream)
                : (use_f32_wp_acc
                    ? cuda::generic_moe_segmented_add_f32(
                          ctx.exp_out_buf,
                          ctx.d_red_meta + sb.red_meta_off * 3,
                          ctx.d_exp_slot_ids + sb.b_begin,
                          ctx.d_exp_weights + sb.b_begin,
                          ctx.mlp_out_f32,
                          sb.n_red_groups,
                          moe.H,
                          ctx.stream)
                    : cuda::generic_moe_segmented_add_bf16(
                          ctx.exp_out_buf,
                          ctx.d_red_meta + sb.red_meta_off * 3,
                          ctx.d_exp_slot_ids + sb.b_begin,
                          ctx.d_exp_weights + sb.b_begin,
                          ctx.mlp_out,
                          sb.n_red_groups,
                          moe.H,
                          ctx.stream));
          }
        }
        return re;
      };

      if (ce == cudaSuccess && ctx.router_done_ev != nullptr) {
        ce = cudaStreamWaitEvent(ctx.dma_stream, ctx.router_done_ev, 0);
      }
      if (!use_pf) {
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[0], ctx.stream);
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[1], ctx.stream);
        if (ce == cudaSuccess && !slabs.empty()) {
          ce = prefetch_cold(0, 0);
        }
      } else if (ce == cudaSuccess) {
        if (!slabs.empty()) {
          // Metadata H2D burst is already queued; overlap overflow slab 0 DMA with res_sbs + pf_sbs!
          ce = prefetch_cold(0, pf_slot ^ 1);
        } else if (next_prefill_li >= 0) {
          // 100% of this layer's cold experts fit in pf_slot -> immediately prefetch layer li+1 into pf_slot^1!
          ce = start_prefill_cold_prefetch(ctx, next_prefill_li, pf_slot ^ 1);
        }
      }

      if (do_sp) {
        sp.moe_cpu_pack += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - _twp0).count();
        sp.moe_hits_cnt += n_res;
        sp.moe_misses_cnt += n_pf_cold + n_ovf_cold;
        int cold_eids = 0;
        for (const auto& sl : slabs) cold_eids += static_cast<int>(sl.eids.size());
        sp.moe_umiss_cnt += cold_eids;
      }
      if (use_w4a4_wp && !overlapped_router_wp && ce == cudaSuccess) {
        SubopScope _s(sp.moe_quant, ctx.stream, do_sp, ctx.device_id);
        ce = cuda::quant_bf16_to_nvfp4(
            ctx.h, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, moe.H, ctx.stream);
      } else if (use_w4a8_wp && !overlapped_router_wp && ce == cudaSuccess) {
        SubopScope _s(sp.moe_quant, ctx.stream, do_sp, ctx.device_id);
        ce = cuda::generic_quant_bf16_to_fp8_e4m3(
            ctx.h, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, moe.H, ctx.stream);
      }
      // Run all persistent LRU-resident batches directly from d_exp_cache [0, lru_cap).
      if (!res_sbs.empty() && ce == cudaSuccess) {
        SubopScope _s(sp.moe_res, ctx.stream, do_sp, ctx.device_id);
        for (const auto& sb : res_sbs) {
          if (ce != cudaSuccess) break;
          ce = run_sb(sb, ctx.d_exp_cache);
        }
      }

      // Run cross-layer prefetched cold experts from slab_base[pf_slot].
      if (use_pf && ce == cudaSuccess) {
        if (!pf_sbs.empty()) {
          SubopScope _s(sp.moe_pf, ctx.stream, do_sp, ctx.device_id);
          ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[pf_slot], 0);
          const uint8_t* pf_ptr = slab_base + static_cast<size_t>(pf_slot) * slab_bytes_cap;
          for (const auto& sb : pf_sbs) {
            if (ce != cudaSuccess) break;
            ce = run_sb(sb, pf_ptr);
          }
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[pf_slot], ctx.stream);
      }

      // Run any remaining overflow cold slabs ping-ponging inside [lru_cap, exp_cache_slots).
      if (!slabs.empty() && ce == cudaSuccess) {
        SubopScope _s(sp.moe_ovf, ctx.stream, do_sp, ctx.device_id);
        const int base_slot = use_pf ? (pf_slot ^ 1) : 0;
        for (size_t si = 0; si < slabs.size() && ce == cudaSuccess; ++si) {
          int slot = base_slot ^ static_cast<int>(si & 1);
          if (si + 1 < slabs.size()) {
            ce = prefetch_cold(static_cast<int>(si + 1), base_slot ^ static_cast<int>((si + 1) & 1));
          }
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
          const auto& sl = slabs[si];
          const uint8_t* slab_ptr = slab_base + static_cast<size_t>(slot) * slab_bytes_cap;
          for (int sbi = sl.sb_begin; sbi < sl.sb_end && ce == cudaSuccess; ++sbi) {
            ce = run_sb(cold_sbs[sbi], slab_ptr);
          }
          if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
        }
        if (ce == cudaSuccess && next_prefill_li >= 0 && M >= 512) {
          ce = start_prefill_cold_prefetch(ctx, next_prefill_li, base_slot);
        }
      } else if (!use_pf && ce == cudaSuccess && next_prefill_li >= 0 && M >= 512) {
        ce = start_prefill_cold_prefetch(ctx, next_prefill_li, 0);
      }
      if (ce == cudaSuccess && use_f64_wp_acc) {
        ce = cuda::generic_f64_to_bf16(
            ctx.mlp_out_f64, ctx.mlp_out, static_cast<size_t>(M) * static_cast<size_t>(moe.H), ctx.stream);
      } else if (ce == cudaSuccess && use_f32_wp_acc) {
        ce = cuda::generic_f32_to_bf16(
            ctx.mlp_out_f32, ctx.mlp_out, static_cast<size_t>(M) * static_cast<size_t>(moe.H), ctx.stream);
      }
      return ce;
    }
  }

  // Prefill offloaded MoE path: double-buffered ping-pong expert slabs inside d_exp_cache
  // + grouped Marlin W4A16 (tile_m=32, f16acc) + deterministic segmented reduction.
  if (ce == cudaSuccess &&
      M > RuntimeContext::kMaxVerifyM &&
      moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up &&
      ctx.d_exp_cache != nullptr && ctx.exp_cache_slots >= 2 &&
      ctx.exp_cache_stride >= moe.exp_packed_stride &&
      ctx.dma_stream != nullptr &&
      ctx.h_exp_row_ids_pin != nullptr && ctx.d_exp_slot_ids != nullptr &&
      ctx.h_exp_weights_pin != nullptr &&
      ctx.d_moe_tile_meta != nullptr && ctx.d_red_meta != nullptr &&
      (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0) {
    ce = cudaMemsetAsync(ctx.mlp_out, 0, size_t(M) * ctx.mc.hidden_size * sizeof(__nv_bfloat16), ctx.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
    if (ce == cudaSuccess) {
      std::fill(ctx.exp_to_slot.begin(), ctx.exp_to_slot.end(), -1);
      ctx.d_exp_to_slot_dirty = true;
      std::fill(ctx.slot_layer.begin(), ctx.slot_layer.end(), -1);
      std::fill(ctx.slot_exp.begin(), ctx.slot_exp.end(), -1);
      std::fill(ctx.slot_last_use.begin(), ctx.slot_last_use.end(), 0ULL);
      ctx.lru_init(ctx.lru_cap);

      struct AssignS { int32_t e; int32_t m; float w; };
      std::vector<AssignS> assigns(n_assign);
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < tk; ++k) {
          int idx = m * tk + k;
          assigns[idx] = {ctx.h_topk_ids_pin[idx], m, ctx.h_topk_weights_pin[idx]};
        }
      }
      std::sort(assigns.begin(), assigns.end(), [](const AssignS& a, const AssignS& b) {
        return (a.e != b.e) ? (a.e < b.e) : (a.m < b.m);
      });

      int max_slab_B = std::min(moe.E, ctx.exp_cache_slots / 2);
      int target_slab_B = (moe.E >= 64) ? 128 : std::max(1, moe.E / 2);
      if (const char* sb_env = std::getenv("SMIDDY_MOE_SLAB_B")) {
        int v = std::atoi(sb_env);
        if (v > 0) target_slab_B = std::clamp(v, 1, max_slab_B);
      }
      const int slab_B = std::max(1, std::min(max_slab_B, target_slab_B));
      const int max_sub_rows = std::max<int>(ctx.chunk_m, RuntimeContext::kMoeGroupedSubM * tk);
      constexpr int kTileM = 32;

      struct SubBatch {
        int b_begin;
        int batch_n;
        int tile_off;
        int n_tiles;
        int red_meta_off;
        int n_red_groups;
      };
      struct SlabRec {
        int e0;
        int cnt;
        int sb_begin;
        int sb_end;
      };
      std::vector<SlabRec> slabs;
      std::vector<SubBatch> sub_batches;
      std::vector<int32_t> bucket_head(M, -1);
      std::vector<int32_t> bucket_next(std::min(n_assign, max_sub_rows), -1);
      std::vector<int32_t> touched_m;
      touched_m.reserve(std::min(M, max_sub_rows));

      int total_tiles = 0;
      int total_red_groups = 0;
      int pos = 0;
      while (pos < n_assign) {
        int e0 = assigns[pos].e;
        int s_end = pos + 1;
        while (s_end < n_assign && (assigns[s_end].e - e0) < slab_B) ++s_end;
        int cnt = assigns[s_end - 1].e - e0 + 1;
        int sb_begin = static_cast<int>(sub_batches.size());

        int b_begin = pos;
        while (b_begin < s_end) {
          int b_end = std::min(s_end, b_begin + max_sub_rows);
          if (b_end < s_end) {
            // Prefer splitting cleanly on an expert boundary when one exists in this window.
            int clean = b_end;
            while (clean > b_begin && assigns[clean].e == assigns[clean - 1].e) --clean;
            if (clean > b_begin) b_end = clean;
          }
          int batch_n = b_end - b_begin;
          int tile_off = total_tiles;
          int red_meta_off = total_red_groups;

          touched_m.clear();
          for (int r = 0; r < batch_n; ++r) {
            int m = assigns[b_begin + r].m;
            ctx.h_exp_row_ids_pin[b_begin + r] = m;
            if (bucket_head[m] < 0) touched_m.push_back(m);
            bucket_next[r] = bucket_head[m];
            bucket_head[m] = r;
          }

          int rp = 0;
          while (rp < batch_n) {
            int e_abs = assigns[b_begin + rp].e;
            int rend = rp + 1;
            while (rend < batch_n && assigns[b_begin + rend].e == e_abs) ++rend;
            for (int p0 = rp; p0 < rend; p0 += kTileM) {
              int tc = std::min(kTileM, rend - p0);
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 0] = e_abs - e0;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 1] = p0;
              ctx.h_moe_tile_meta_pin[total_tiles * 3 + 2] = tc;
              ++total_tiles;
            }
            rp = rend;
          }

          int rel_off = 0;
          for (int m : touched_m) {
            int r = bucket_head[m];
            bucket_head[m] = -1;
            int m_start = rel_off;
            while (r >= 0) {
              ctx.h_exp_slot_ids_pin[b_begin + rel_off] = r;
              ctx.h_exp_weights_pin[b_begin + rel_off] = assigns[b_begin + r].w;
              ++rel_off;
              r = bucket_next[r];
            }
            ctx.h_red_meta_pin[total_red_groups * 3 + 0] = m;
            ctx.h_red_meta_pin[total_red_groups * 3 + 1] = m_start;
            ctx.h_red_meta_pin[total_red_groups * 3 + 2] = rel_off - m_start;
            ++total_red_groups;
          }

          sub_batches.push_back({b_begin, batch_n, tile_off, total_tiles - tile_off,
                                 red_meta_off, total_red_groups - red_meta_off});
          b_begin = b_end;
        }

        slabs.push_back({e0, cnt, sb_begin, static_cast<int>(sub_batches.size())});
        pos = s_end;
      }

      ce = cudaMemcpyAsync(ctx.d_exp_row_ids, ctx.h_exp_row_ids_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.d_exp_slot_ids, ctx.h_exp_slot_ids_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.d_exp_weights, ctx.h_exp_weights_pin, size_t(n_assign) * 4, cudaMemcpyHostToDevice, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.d_moe_tile_meta, ctx.h_moe_tile_meta_pin, size_t(total_tiles) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.d_red_meta, ctx.h_red_meta_pin, size_t(total_red_groups) * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
      }
      if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[0], ctx.stream);
      if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[1], ctx.stream);

      const size_t stride_b = moe.exp_packed_stride;
      const size_t stride_u4 = stride_b / 16;
      const size_t slab_bytes_cap = static_cast<size_t>(slab_B) * stride_b;
      auto prefetch_slab = [&](int si, int slot) -> cudaError_t {
        const auto& sl = slabs[si];
        uint8_t* dst = ctx.d_exp_cache + static_cast<size_t>(slot) * slab_bytes_cap;
        cudaError_t pe = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
        if (pe == cudaSuccess) {
          pe = cudaMemcpyAsync(
              dst,
              moe.h_exp_packed + static_cast<size_t>(sl.e0) * stride_b,
              static_cast<size_t>(sl.cnt) * stride_b,
              cudaMemcpyHostToDevice,
              ctx.dma_stream);
        }
        if (pe == cudaSuccess) pe = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
        return pe;
      };

      if (ce == cudaSuccess && !slabs.empty()) {
        const bool use_w4a4_lp =
            (M > 128) && moe.is_w4a4 && ctx.w4a4_a_fp4 != nullptr && ctx.w4a4_mid_fp4 != nullptr &&
            static_cast<size_t>(M) * moe.H <= ctx.w4a4_a_cap_elems;
        const bool use_w4a8_lp =
            !use_w4a4_lp && ctx.use_w4a8 && !moe.is_w4a4 && M >= 32 &&
            (moe.H % 64) == 0 && (moe.moe_ffn % 64) == 0 &&
            ctx.w4a8_a_fp8 != nullptr && ctx.w4a8_mid_fp8 != nullptr &&
            static_cast<size_t>(M) * moe.H <= ctx.w4a8_a_cap_elems;
        if (use_w4a4_lp) {
          ce = cuda::quant_bf16_to_nvfp4(
              ctx.h, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, moe.H, ctx.stream);
        } else if (use_w4a8_lp) {
          ce = cuda::generic_quant_bf16_to_fp8_e4m3(
              ctx.h, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, moe.H, ctx.stream);
        }
        if (ce == cudaSuccess) ce = prefetch_slab(0, 0);
        for (size_t si = 0; si < slabs.size() && ce == cudaSuccess; ++si) {
          int slot = static_cast<int>(si & 1);
          if (si + 1 < slabs.size()) {
            ce = prefetch_slab(static_cast<int>(si + 1), static_cast<int>((si + 1) & 1));
          }
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
          const auto& sl = slabs[si];
          const uint8_t* slab_ptr = ctx.d_exp_cache + static_cast<size_t>(slot) * slab_bytes_cap;
          for (int sbi = sl.sb_begin; sbi < sl.sb_end && ce == cudaSuccess; ++sbi) {
            const auto& sb = sub_batches[sbi];
            const bool sb_w4a8 = use_w4a8_lp &&
                static_cast<size_t>(sb.batch_n) * moe.moe_ffn <= ctx.w4a8_mid_cap_elems &&
                static_cast<size_t>(sb.batch_n) <= ctx.w4a8_mid_sc_cap;
            if (use_w4a4_lp) {
              ce = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                  ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_s),
                  moe.gate_up_s2 + sl.e0,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles,
                  stride_u4, stride_u4,
                  ctx.d_exp_row_ids + sb.b_begin, nullptr,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
            } else if (sb_w4a8) {
              ce = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
                  ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_s),
                  moe.gate_up_s2 + sl.e0,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles,
                  stride_u4, stride_u4,
                  ctx.d_exp_row_ids + sb.b_begin, nullptr,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
            } else if (moe.is_w4a4) {
              ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                  ctx.h,
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_s),
                  moe.gate_up_s2 + sl.e0,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles,
                  stride_u4, stride_u4,
                  ctx.d_exp_row_ids + sb.b_begin, nullptr,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
            } else {
              ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                  ctx.h,
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_b),
                  reinterpret_cast<const uint4*>(slab_ptr + moe.off_gu_s),
                  moe.gate_up_s2 + sl.e0,
                  ctx.d_moe_tile_meta + sb.tile_off * 3,
                  sb.n_tiles,
                  stride_u4, stride_u4,
                  ctx.d_exp_row_ids + sb.b_begin, nullptr,
                  ctx.gate_buf, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base, kTileM);
            }
            if (ce == cudaSuccess) {
              if (use_w4a4_lp && (moe.moe_ffn & 15) == 0) {
                ce = ctx.use_geglu
                    ? cuda::generic_geglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream)
                    : cuda::generic_swiglu_concat_to_nvfp4(ctx.gate_buf, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
              } else {
                ce = ctx.use_geglu
                    ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, sb.batch_n, moe.moe_ffn, ctx.stream)
                    : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, sb.batch_n, moe.moe_ffn, ctx.stream);
              }
            }
            if (ce == cudaSuccess) {
              if (use_w4a4_lp) {
                if ((moe.moe_ffn & 15) != 0) {
                  ce = cuda::quant_bf16_to_nvfp4(
                      ctx.mid_buf, nullptr, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
                      ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc,
                      reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_s),
                      moe.down_s2 + sl.e0,
                      ctx.d_moe_tile_meta + sb.tile_off * 3,
                      sb.n_tiles,
                      stride_u4, stride_u4,
                      nullptr, nullptr,
                      ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
                }
              } else if (sb_w4a8) {
                ce = cuda::generic_quant_bf16_to_fp8_e4m3(
                    ctx.mid_buf, ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc, sb.batch_n, moe.moe_ffn, ctx.stream);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
                      ctx.w4a8_mid_fp8, ctx.w4a8_mid_sc,
                      reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_b),
                      reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_s),
                      moe.down_s2 + sl.e0,
                      ctx.d_moe_tile_meta + sb.tile_off * 3,
                      sb.n_tiles,
                      stride_u4, stride_u4,
                      nullptr, nullptr,
                      ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
                }
              } else if (moe.is_w4a4) {
                ce = cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
                    ctx.mid_buf,
                    reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_b),
                    reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_s),
                    moe.down_s2 + sl.e0,
                    ctx.d_moe_tile_meta + sb.tile_off * 3,
                    sb.n_tiles,
                    stride_u4, stride_u4,
                    nullptr, nullptr,
                    ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
              } else {
                ce = cuda::generic_marlin_w4a16_moe_grouped_bf16(
                    ctx.mid_buf,
                    reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_b),
                    reinterpret_cast<const uint4*>(slab_ptr + moe.off_dn_s),
                    moe.down_s2 + sl.e0,
                    ctx.d_moe_tile_meta + sb.tile_off * 3,
                    sb.n_tiles,
                    stride_u4, stride_u4,
                    nullptr, nullptr,
                    ctx.exp_out_buf, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base, kTileM);
              }
            }
            if (ce == cudaSuccess) {
              ce = cuda::generic_moe_segmented_add_bf16(
                  ctx.exp_out_buf,
                  ctx.d_red_meta + sb.red_meta_off * 3,
                  ctx.d_exp_slot_ids + sb.b_begin,
                  ctx.d_exp_weights + sb.b_begin,
                  ctx.mlp_out,
                  sb.n_red_groups,
                  moe.H,
                  ctx.stream);
            }
          }
          if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
        }
      }
      return ce;
    }
  }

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

    struct ExpGroup { int e; int pos; int n_tok; };
    std::vector<ExpGroup> groups;
    int pos = 0;
    while (pos < n_assign) {
      int e = assigns[pos].e;
      int end = pos + 1;
      while (end < n_assign && assigns[end].e == e) ++end;
      groups.push_back({e, pos, end - pos});
      pos = end;
    }

    auto run_packed_group = [&](const uint8_t* rec, const ExpGroup& g) -> cudaError_t {
      const __nv_bfloat16* ein = ctx.h;
      cudaError_t re = cudaSuccess;
      if (!(M == 1 && g.n_tok == 1)) {
        re = cuda::generic_gather_rows_bf16(
            ctx.h, ctx.d_exp_row_ids + g.pos, ctx.exp_in_buf, g.n_tok, ctx.mc.hidden_size, ctx.stream);
        ein = ctx.exp_in_buf;
      }
      const size_t es = static_cast<size_t>(g.e);
      if (moe.is_w4a4) {
        if (g.n_tok <= RuntimeContext::kMaxVerifyM) {
          if (re == cudaSuccess) {
            re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ein,
                reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
                reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
                moe.gate_up_s2 + es, ctx.gate_buf, g.n_tok, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
          }
          if (re == cudaSuccess) {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
                ctx.mid_buf,
                reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                moe.down_s2 + es, ctx.exp_out_buf, g.n_tok, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
          }
        } else {
          if (re == cudaSuccess) {
            re = cuda::quant_bf16_to_nvfp4(ein, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, g.n_tok, moe.H, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::marlin_w4a4_linear(
                ctx.w4a4_a_fp4, ctx.w4a4_a_sc, nullptr,
                reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
                reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
                moe.gate_up_s2 + es, false, ctx.gate_buf, g.n_tok, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
          }
          if (re == cudaSuccess) {
            re = ctx.use_geglu
                ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream)
                : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::quant_bf16_to_nvfp4(ctx.mid_buf, nullptr, ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, g.n_tok, moe.moe_ffn, ctx.stream);
          }
          if (re == cudaSuccess) {
            re = cuda::marlin_w4a4_linear(
                ctx.w4a4_mid_fp4, ctx.w4a4_mid_sc, nullptr,
                reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
                reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
                moe.down_s2 + es, false, ctx.exp_out_buf, g.n_tok, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
          }
        }
      } else {
        if (re == cudaSuccess) {
          re = cuda::marlin_w4a16_linear(
              ein,
              reinterpret_cast<const uint4*>(rec + moe.off_gu_b),
              reinterpret_cast<const uint4*>(rec + moe.off_gu_s),
              moe.gate_up_s2 + es, false, ctx.gate_buf, g.n_tok, 2 * moe.moe_ffn, moe.H, ctx.stream, moe.gu_s_base);
        }
        if (re == cudaSuccess) {
          re = ctx.use_geglu
              ? cuda::generic_geglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream)
              : cuda::generic_swiglu_concat_bf16(ctx.gate_buf, ctx.mid_buf, g.n_tok, moe.moe_ffn, ctx.stream);
        }
        if (re == cudaSuccess) {
          re = cuda::marlin_w4a16_linear(
              ctx.mid_buf,
              reinterpret_cast<const uint4*>(rec + moe.off_dn_b),
              reinterpret_cast<const uint4*>(rec + moe.off_dn_s),
              moe.down_s2 + es, false, ctx.exp_out_buf, g.n_tok, moe.H, moe.moe_ffn, ctx.stream, moe.dn_s_base);
        }
      }
      if (re == cudaSuccess) {
        re = cuda::generic_scatter_weighted_add_bf16(
            ctx.exp_out_buf, ctx.d_exp_row_ids + g.pos, ctx.d_exp_weights + g.pos,
            ctx.mlp_out, g.n_tok, ctx.mc.hidden_size, ctx.stream);
      }
      return re;
    };

    if (moe.is_nvfp4 && moe.offloaded && moe.fused_gate_up && ctx.dma_stream != nullptr && !groups.empty()) {
      const int base_e = li * moe.E;
      if (ctx.lru_cap >= 16 && !ctx.exp_dma_ev.empty()) {
        std::vector<int> hit_idx;
        std::vector<int> miss_idx;
        std::vector<int> group_slot(groups.size(), -1);
        hit_idx.reserve(groups.size());
        miss_idx.reserve(groups.size());
        for (size_t gi = 0; gi < groups.size(); ++gi) {
          int s = ctx.exp_to_slot[base_e + groups[gi].e];
          if (s >= 0) {
            ctx.slot_last_use[s] = ++ctx.lru_clock;
            ctx.lru_touch(s);
            ctx.lru_slot_pin[s] = 1;
            group_slot[gi] = s;
            hit_idx.push_back(static_cast<int>(gi));
            ++ctx.lru_hits;
          } else {
            miss_idx.push_back(static_cast<int>(gi));
            ++ctx.lru_misses;
          }
        }
        if (M <= RuntimeContext::kMaxVerifyM &&
            static_cast<int>(groups.size()) <= ctx.lru_cap &&
            miss_idx.size() <= ctx.exp_dma_ev.size()) {
          if (!miss_idx.empty()) {
            for (int gi : miss_idx) {
              int victim = ctx.lru_pop_victim();
              int old_l = ctx.slot_layer[victim];
              int old_e = ctx.slot_exp[victim];
              if (old_l >= 0 && old_e >= 0) {
                ctx.exp_to_slot[old_l * moe.E + old_e] = -1;
              }
              int e_id = groups[gi].e;
              ctx.slot_layer[victim] = li;
              ctx.slot_exp[victim] = e_id;
              ctx.slot_last_use[victim] = ++ctx.lru_clock;
              ctx.exp_to_slot[base_e + e_id] = victim;
              ctx.d_exp_to_slot_dirty = true;
              ctx.lru_slot_pin[victim] = 1;
              group_slot[gi] = victim;
            }
            ce = cudaEventRecord(ctx.cache_evict_ev, ctx.stream);
            if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.dma_stream, ctx.cache_evict_ev, 0);
            for (size_t mi = 0; mi < miss_idx.size() && ce == cudaSuccess; ++mi) {
              int gi = miss_idx[mi];
              size_t es = static_cast<size_t>(groups[gi].e);
              uint8_t* dst = ctx.d_exp_cache + static_cast<size_t>(group_slot[gi]) * ctx.exp_cache_stride;
              ce = cudaMemcpyAsync(
                  dst,
                  moe.h_exp_packed + es * moe.exp_packed_stride,
                  moe.exp_packed_stride,
                  cudaMemcpyHostToDevice,
                  ctx.dma_stream);
              if (ce == cudaSuccess) ce = cudaEventRecord(ctx.exp_dma_ev[mi], ctx.dma_stream);
            }
          }
          for (int gi : hit_idx) {
            if (ce != cudaSuccess) break;
            const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(group_slot[gi]) * ctx.exp_cache_stride;
            ce = run_packed_group(rec, groups[gi]);
          }
          for (size_t mi = 0; mi < miss_idx.size() && ce == cudaSuccess; ++mi) {
            int gi = miss_idx[mi];
            ce = cudaStreamWaitEvent(ctx.stream, ctx.exp_dma_ev[mi], 0);
            if (ce == cudaSuccess) {
              const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(group_slot[gi]) * ctx.exp_cache_stride;
              ce = run_packed_group(rec, groups[gi]);
            }
          }
          for (int s : group_slot) {
            if (s >= 0) ctx.lru_slot_pin[s] = 0;
          }
        } else {
          // Large prefill chunk: read-only LRU hits + double-buffered DMA streaming for misses.
          for (int gi : hit_idx) {
            if (ce != cudaSuccess) break;
            const uint8_t* rec = ctx.d_exp_cache + static_cast<size_t>(group_slot[gi]) * ctx.exp_cache_stride;
            ce = run_packed_group(rec, groups[gi]);
          }
          for (int gi : hit_idx) {
            ctx.lru_slot_pin[group_slot[gi]] = 0;
          }
          if (!miss_idx.empty() && ce == cudaSuccess && ctx.d_exp_packed[0] != nullptr) {
            auto prefetch_miss = [&](int gi, int slot) -> cudaError_t {
              size_t es = static_cast<size_t>(groups[gi].e);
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
            ce = prefetch_miss(miss_idx[0], 0);
            for (size_t mi = 0; mi < miss_idx.size() && ce == cudaSuccess; ++mi) {
              int slot = static_cast<int>(mi & 1);
              if (mi + 1 < miss_idx.size()) {
                ce = prefetch_miss(miss_idx[mi + 1], static_cast<int>((mi + 1) & 1));
              }
              if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
              if (ce == cudaSuccess) ce = run_packed_group(ctx.d_exp_packed[slot], groups[miss_idx[mi]]);
              if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
            }
          }
        }
        return ce;
      }
      if (ctx.d_exp_packed[0] != nullptr) {
        auto prefetch_g = [&](int gi, int slot) -> cudaError_t {
          size_t es = static_cast<size_t>(groups[gi].e);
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
        ce = prefetch_g(0, 0);
        for (size_t gi = 0; gi < groups.size() && ce == cudaSuccess; ++gi) {
          int slot = static_cast<int>(gi & 1);
          if (gi + 1 < groups.size()) {
            ce = prefetch_g(static_cast<int>(gi + 1), static_cast<int>((gi + 1) & 1));
          }
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
          if (ce == cudaSuccess) ce = run_packed_group(ctx.d_exp_packed[slot], groups[gi]);
          if (ce == cudaSuccess) ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
        }
        return ce;
      }
    }

    for (const auto& g : groups) {
      if (ce != cudaSuccess) break;
      int e = g.e;
      int n_tok = g.n_tok;
      const __nv_bfloat16* ein = ctx.h;
      if (!(M == 1 && n_tok == 1)) {
        ce = cuda::generic_gather_rows_bf16(
            ctx.h, ctx.d_exp_row_ids + g.pos, ctx.exp_in_buf, n_tok, ctx.mc.hidden_size, ctx.stream);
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
            ctx.exp_out_buf, ctx.d_exp_row_ids + g.pos, ctx.d_exp_weights + g.pos,
            ctx.mlp_out, n_tok, ctx.mc.hidden_size, ctx.stream);
      }
    }
  }
  return ce;
}

void ChannelMixer::free_all() {
  dense.free_all();
  moe.free_all();
  shared_expert.free_all();
  shared_expert_gate.free_all();
}

bool ChannelMixer::has_offloaded_weights() const {
  return dense.has_offloaded_weights() || moe.has_offloaded_weights() ||
         shared_expert.has_offloaded_weights() || shared_expert_gate.offloaded;
}

bool ChannelMixer::has_offloaded_dense_weights() const {
  return dense.has_offloaded_weights() || shared_expert.has_offloaded_weights() ||
         shared_expert_gate.offloaded;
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
    const LinearProj* next_layer_pf,
    bool skip_router_d2h,
    int next_prefill_li,
    bool shared_gate_done) const {
  if (moe.enabled()) {
    const bool overlap_shared = shared_expert.enabled && (M >= 2);
    bool shared_ran = false;
    bool shared_added = false;
    bool sg_done = shared_gate_done;
    const LinearProj* sg_ptr =
        (shared_expert.enabled && shared_expert_gate.N > 0) ? &shared_expert_gate : nullptr;
    cudaError_t ce = moe.run(
        ctx, li, M,
        overlap_shared ? &shared_expert : nullptr,
        sg_ptr,
        overlap_shared ? &shared_ran : nullptr,
        skip_router_d2h,
        next_prefill_li,
        overlap_shared ? &shared_added : nullptr,
        &sg_done);
    if (ce == cudaSuccess && shared_expert.enabled && !shared_added) {
      auto& sp = subop_prof();
      const bool do_sp = sp.enabled_subops() && !ctx.in_graph_capture;
      SubopScope _s(sp.moe_shared, ctx.stream, do_sp, ctx.device_id);
      if (!shared_ran) {
        DensePrefetchState no_pf;
        ce = shared_expert.run(ctx, M, no_pf, nullptr, ctx.shared_mlp_out);
        if (ce == cudaSuccess && shared_expert_gate.N > 0 && !sg_done) {
          ce = run_linear(ctx, shared_expert_gate, ctx.h, ctx.shared_gate_buf, M);
          sg_done = true;
        }
      }
      if (ce == cudaSuccess && shared_expert_gate.N > 0) {
        ce = cuda::generic_sigmoid_scalar_gate_add_bf16(
            ctx.shared_mlp_out, ctx.shared_gate_buf, ctx.mlp_out, M, ctx.mc.hidden_size, ctx.stream);
      } else if (ce == cudaSuccess) {
        ce = cuda::generic_residual_add_scale_bf16(
            ctx.mlp_out, ctx.shared_mlp_out, ctx.mlp_out,
            int64_t(M) * ctx.mc.hidden_size, 1.0f, nullptr, ctx.stream);
      }
    }
    return ce;
  }
  return dense.run(ctx, M, pf, next_layer_pf);
}

}  // namespace smiddy::runtime
