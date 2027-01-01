#include "runtime/mixers.h"

#include "runtime/context.h"
#include "runtime/subop_prof.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace smiddy::runtime {

void QsaIndexer::free_all() {
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  index_qk_proj.free_all();
  f(q_layernorm);
  f(k_layernorm);
  f(inv_freq);
  f(idx_k_tail);
  f(idx_k_cache);
  f(idx_k_tail_saved);
  f(verify_k_buf);
  enabled = false;
}

void QsaIndexer::reset_state(cudaStream_t st) {
  if (!enabled) return;
  if (idx_k_tail) {
    cudaMemsetAsync(idx_k_tail, 0, size_t(compress_ratio) * head_dim * sizeof(__nv_bfloat16), st);
  }
}

size_t QsaIndexer::state_bytes() const {
  if (!enabled || !idx_k_tail || compress_ratio <= 0 || head_dim <= 0) return 0;
  return size_t(compress_ratio) * head_dim * sizeof(__nv_bfloat16);
}

cudaError_t QsaIndexer::save_state_to_host(void* dst, cudaStream_t st) const {
  size_t nb = state_bytes();
  if (nb == 0 || !dst) return cudaSuccess;
  return cudaMemcpyAsync(dst, idx_k_tail, nb, cudaMemcpyDeviceToHost, st);
}

cudaError_t QsaIndexer::load_state_from_host(const void* src, cudaStream_t st) {
  size_t nb = state_bytes();
  if (nb == 0 || !src) return cudaSuccess;
  return cudaMemcpyAsync(idx_k_tail, src, nb, cudaMemcpyHostToDevice, st);
}

cudaError_t QsaIndexer::commit_verify(RuntimeContext& ctx, int n_commit, int start_pos, const int32_t* d_pos_opt) const {
  if (!enabled || n_commit <= 0) return cudaSuccess;
  if (!idx_k_tail_saved || !verify_k_buf) return cudaErrorInvalidDevicePointer;
  cudaError_t ce = cudaMemcpyAsync(
      idx_k_tail, idx_k_tail_saved,
      size_t(compress_ratio) * head_dim * sizeof(__nv_bfloat16),
      cudaMemcpyDeviceToDevice, ctx.stream);
  if (ce == cudaSuccess) {
    ce = cuda::generic_qsa_update_keys_bf16(
        verify_k_buf, k_layernorm, inv_freq, idx_k_tail, idx_k_cache,
        n_commit, start_pos, head_dim, rotary_dim, compress_ratio, max_groups,
        ctx.mc.norm_eps, ctx.stream, d_pos_opt);
  }
  return ce;
}

void AttentionMixer::free_all() {
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  f(q_norm);
  f(k_norm);
  f(inv_freq);
  qkv_proj.free_all();
  kv_proj.free_all();
  q_proj.free_all();
  k_proj.free_all();
  v_proj.free_all();
  o_proj.free_all();
  kv.free_all();
  has_draft_kv = false;
  draft_k_proj.free_all();
  draft_v_proj.free_all();
  draft_kv.free_all();
  qsa.free_all();
}

void AttentionMixer::reset_state(cudaStream_t st) {
  qsa.reset_state(st);
}

bool AttentionMixer::has_offloaded_weights() const {
  return q_proj.offloaded || k_proj.offloaded || v_proj.offloaded ||
         qkv_proj.offloaded || kv_proj.offloaded || o_proj.offloaded ||
         draft_k_proj.offloaded || draft_v_proj.offloaded ||
         qsa.index_qk_proj.offloaded;
}

bool AttentionMixer::has_offloaded_dense_weights() const {
  return has_offloaded_weights();
}

cudaError_t AttentionMixer::run(
    RuntimeContext& ctx,
    int M,
    int start_pos,
    const int32_t* d_pos_opt) const {
  int q_dim = ctx.mc.num_heads * kv.head_dim;
  float scale = (ctx.mc.attn_scale > 0.0f)
      ? ctx.mc.attn_scale
      : (1.0f / std::sqrt(static_cast<float>(kv.head_dim)));

  cudaError_t ce = cudaSuccess;
  auto& sp = subop_prof();
  const bool do_sp = sp.enabled_subops() && !ctx.in_graph_capture;
  const __nv_bfloat16* q_in_ptr = ctx.q_buf;
  const __nv_bfloat16* k_in_ptr = ctx.k_buf;
  const __nv_bfloat16* v_in_ptr = kv.k_eq_v ? nullptr : ctx.v_buf;
  bool qsa_idx_proj_done = false;
  {
    SubopScope _s(sp.attn_qkv, ctx.stream, do_sp, ctx.device_id);
    static const bool use_attn_multi =
        !(std::getenv("SMIDDY_ATTN_MULTI_QKV") &&
          std::string(std::getenv("SMIDDY_ATTN_MULTI_QKV")) == "0");
    auto multi_ok = [&](const LinearProj& p, int K) {
      return p.is_nvfp4 && !p.offloaded && p.is_w4a4 && p.bias == nullptr &&
             p.K == K && (p.N % 64) == 0 && (p.K % 64) == 0;
    };
  if (has_output_gate) {
    int kv_dim = kv.kv_heads * kv.head_dim;
    bool h_quant = can_w4a4_linear(ctx, q_proj, M) &&
                   (has_fused_kv ? (q_proj.K == kv_proj.K)
                                 : ((q_proj.K == k_proj.K) && (kv.k_eq_v || q_proj.K == v_proj.K)));
    if (h_quant) ce = quant_w4a4_input(ctx, ctx.h, M, q_proj.K);
    bool did_multi = false;
    if (ce == cudaSuccess && use_attn_multi && h_quant && M >= 1 && M <= 16 &&
        multi_ok(q_proj, q_proj.K) &&
        (has_fused_kv ? multi_ok(kv_proj, q_proj.K)
                      : (multi_ok(k_proj, q_proj.K) && (kv.k_eq_v || multi_ok(v_proj, q_proj.K))))) {
      cuda::W4A4MultiProjDesc ds[4];
      int nd = 0;
      int n_sum = 0;
      auto push_p = [&](const LinearProj& p, __nv_bfloat16* dst) {
        ds[nd++] = {reinterpret_cast<const uint4*>(p.b), reinterpret_cast<const uint4*>(p.s),
                    p.w_pts, dst, p.N, p.s_base};
        n_sum += p.N;
      };
      push_p(q_proj, ctx.q_gate_buf);
      if (has_fused_kv) {
        push_p(kv_proj, ctx.qkv_buf);
      } else {
        push_p(k_proj, ctx.k_buf);
        if (!kv.k_eq_v) push_p(v_proj, ctx.v_buf);
      }
      bool want_qsa_m = qsa.enabled && can_w4a4_linear(ctx, qsa.index_qk_proj, M) &&
                        multi_ok(qsa.index_qk_proj, q_proj.K) && nd < 4;
      if (want_qsa_m) push_p(qsa.index_qk_proj, ctx.qsa_qk_buf);
      if (n_sum >= 4096) {
        cudaError_t me = cuda::generic_marlin_w4a4_decode_multi_bf16(
            ctx.w4a4_a_fp4, ctx.w4a4_a_sc, ds, nd, M, q_proj.K, ctx.stream);
        if (me == cudaSuccess) {
          did_multi = true;
          qsa_idx_proj_done = want_qsa_m;
          ce = cuda::generic_split_q_gate_bf16(
              ctx.q_gate_buf, ctx.q_buf, ctx.q_gate_out, M, ctx.mc.num_heads, kv.head_dim, ctx.stream);
          if (ce == cudaSuccess && has_fused_kv) {
            if (M == 1) {
              k_in_ptr = ctx.qkv_buf;
              v_in_ptr = ctx.qkv_buf + kv_dim;
            } else {
              ce = cuda::generic_split_2d_bf16(
                  ctx.qkv_buf, ctx.k_buf, ctx.v_buf, M, kv_dim, kv_dim, ctx.stream);
            }
          }
        } else if (me != cudaErrorNotSupported) {
          ce = me;
        }
      }
    }
    if (!did_multi) {
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, q_proj, ctx.h, ctx.q_gate_buf, M, h_quant);
      if (ce == cudaSuccess) {
        ce = cuda::generic_split_q_gate_bf16(
            ctx.q_gate_buf, ctx.q_buf, ctx.q_gate_out, M, ctx.mc.num_heads, kv.head_dim, ctx.stream);
      }
      if (has_fused_kv) {
        if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, kv_proj, ctx.h, ctx.qkv_buf, M, h_quant);
        if (ce == cudaSuccess) {
          if (M == 1) {
            k_in_ptr = ctx.qkv_buf;
            v_in_ptr = ctx.qkv_buf + kv_dim;
          } else {
            ce = cuda::generic_split_2d_bf16(
                ctx.qkv_buf, ctx.k_buf, ctx.v_buf, M, kv_dim, kv_dim, ctx.stream);
          }
        }
      } else {
        if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, k_proj, ctx.h, ctx.k_buf, M, h_quant);
        if (ce == cudaSuccess && !kv.k_eq_v) ce = run_linear_w4a4_prequant(ctx, v_proj, ctx.h, ctx.v_buf, M, h_quant);
      }
    }
    if (ce == cudaSuccess && qsa.enabled && can_w4a4_linear(ctx, qsa.index_qk_proj, M) &&
        h_quant && qsa.index_qk_proj.K == q_proj.K) {
      // ctx.w4a4_a_fp4/sc are untouched by split_q_gate and write_and_rope.
      // Signal below by reusing prequantized input.
    }
  } else if (has_fused_qkv) {
    int kv_dim = kv.kv_heads * kv.head_dim;
    ce = run_linear(ctx, qkv_proj, ctx.h, ctx.qkv_buf, M);
    if (ce == cudaSuccess) {
      if (M == 1) {
        q_in_ptr = ctx.qkv_buf;
        k_in_ptr = ctx.qkv_buf + q_dim;
        v_in_ptr = ctx.qkv_buf + q_dim + kv_dim;
      } else {
        ce = cuda::generic_split_qkv_bf16(
            ctx.qkv_buf, ctx.q_buf, ctx.k_buf, ctx.v_buf, M, q_dim, kv_dim, ctx.stream);
      }
    }
  } else {
    int kv_dim = kv.kv_heads * kv.head_dim;
    bool h_quant = can_w4a4_linear(ctx, q_proj, M) &&
                   (has_fused_kv ? (q_proj.K == kv_proj.K)
                                 : ((q_proj.K == k_proj.K) && (kv.k_eq_v || q_proj.K == v_proj.K)));
    if (h_quant) ce = quant_w4a4_input(ctx, ctx.h, M, q_proj.K);
    bool did_multi = false;
    if (ce == cudaSuccess && use_attn_multi && h_quant && M >= 1 && M <= 16 &&
        multi_ok(q_proj, q_proj.K) &&
        (has_fused_kv ? multi_ok(kv_proj, q_proj.K)
                      : (multi_ok(k_proj, q_proj.K) && (kv.k_eq_v || multi_ok(v_proj, q_proj.K))))) {
      cuda::W4A4MultiProjDesc ds[4];
      int nd = 0;
      int n_sum = 0;
      auto push_p = [&](const LinearProj& p, __nv_bfloat16* dst) {
        ds[nd++] = {reinterpret_cast<const uint4*>(p.b), reinterpret_cast<const uint4*>(p.s),
                    p.w_pts, dst, p.N, p.s_base};
        n_sum += p.N;
      };
      push_p(q_proj, ctx.q_buf);
      if (has_fused_kv) {
        push_p(kv_proj, ctx.qkv_buf);
      } else {
        push_p(k_proj, ctx.k_buf);
        if (!kv.k_eq_v) push_p(v_proj, ctx.v_buf);
      }
      bool want_qsa_m = qsa.enabled && can_w4a4_linear(ctx, qsa.index_qk_proj, M) &&
                        multi_ok(qsa.index_qk_proj, q_proj.K) && nd < 4;
      if (want_qsa_m) push_p(qsa.index_qk_proj, ctx.qsa_qk_buf);
      if (n_sum >= 4096) {
        cudaError_t me = cuda::generic_marlin_w4a4_decode_multi_bf16(
            ctx.w4a4_a_fp4, ctx.w4a4_a_sc, ds, nd, M, q_proj.K, ctx.stream);
        if (me == cudaSuccess) {
          did_multi = true;
          qsa_idx_proj_done = want_qsa_m;
          if (has_fused_kv) {
            if (M == 1) {
              k_in_ptr = ctx.qkv_buf;
              v_in_ptr = ctx.qkv_buf + kv_dim;
            } else {
              ce = cuda::generic_split_2d_bf16(
                  ctx.qkv_buf, ctx.k_buf, ctx.v_buf, M, kv_dim, kv_dim, ctx.stream);
            }
          }
        } else if (me != cudaErrorNotSupported) {
          ce = me;
        }
      }
    }
    if (!did_multi) {
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, q_proj, ctx.h, ctx.q_buf, M, h_quant);
      if (has_fused_kv) {
        if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, kv_proj, ctx.h, ctx.qkv_buf, M, h_quant);
        if (ce == cudaSuccess) {
          if (M == 1) {
            k_in_ptr = ctx.qkv_buf;
            v_in_ptr = ctx.qkv_buf + kv_dim;
          } else {
            ce = cuda::generic_split_2d_bf16(
                ctx.qkv_buf, ctx.k_buf, ctx.v_buf, M, kv_dim, kv_dim, ctx.stream);
          }
        }
      } else {
        if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, k_proj, ctx.h, ctx.k_buf, M, h_quant);
        if (ce == cudaSuccess && !kv.k_eq_v) ce = run_linear_w4a4_prequant(ctx, v_proj, ctx.h, ctx.v_buf, M, h_quant);
      }
    }
  }
  }
  const bool qsa_reuse_h =
      qsa.enabled && !has_fused_qkv && can_w4a4_linear(ctx, q_proj, M) &&
      can_w4a4_linear(ctx, qsa.index_qk_proj, M) && qsa.index_qk_proj.K == q_proj.K &&
      (has_fused_kv ? (q_proj.K == kv_proj.K)
                    : (q_proj.K == k_proj.K && (kv.k_eq_v || q_proj.K == v_proj.K)));
  if (ce == cudaSuccess) {
    SubopScope _s(sp.attn_kv_rope, ctx.stream, do_sp, ctx.device_id);
    ce = kv.write_and_rope(
        q_in_ptr, k_in_ptr, v_in_ptr,
        q_norm, k_norm, inv_freq, ctx.q_rope,
        M, ctx.mc.num_heads, start_pos,
        ctx.mc.use_v_norm, ctx.mc.norm_eps,
        ctx.stream, d_pos_opt, norm_1plus, rotary_dim);
  }
  const bool use_sparse = qsa.enabled && (start_pos + M > qsa.budget);
  const bool split_dense_sparse =
      use_sparse && start_pos < qsa.budget && d_pos_opt == nullptr;
  const int m_dense = split_dense_sparse ? (qsa.budget - start_pos) : 0;
  const int m_sparse = split_dense_sparse ? (M - m_dense) : M;
  if (ce == cudaSuccess && qsa.enabled) {
    int qi_dim = qsa.n_q_heads * qsa.head_dim;
    int ki_dim = qsa.head_dim;
    {
      SubopScope _s(sp.attn_qsa_idx, ctx.stream, do_sp, ctx.device_id);
      const bool direct_qsa_k = (ctx.in_spec_verify && qsa.verify_k_buf != nullptr);
      __nv_bfloat16* qsa_k_dst = direct_qsa_k ? qsa.verify_k_buf : ctx.qsa_k_buf;
      if (!qsa_idx_proj_done) {
        ce = run_linear_w4a4_prequant(ctx, qsa.index_qk_proj, ctx.h, ctx.qsa_qk_buf, M, qsa_reuse_h);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_split_2d_bf16(
            ctx.qsa_qk_buf, ctx.qsa_q_buf, qsa_k_dst, M, qi_dim, ki_dim, ctx.stream);
      }
      if (ce == cudaSuccess && ctx.in_spec_verify && qsa.idx_k_tail_saved) {
        ce = cudaMemcpyAsync(
            qsa.idx_k_tail_saved, qsa.idx_k_tail,
            size_t(qsa.compress_ratio) * qsa.head_dim * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_qsa_update_keys_bf16(
            qsa_k_dst, qsa.k_layernorm, qsa.inv_freq,
            qsa.idx_k_tail, qsa.idx_k_cache,
            M, start_pos, qsa.head_dim, qsa.rotary_dim, qsa.compress_ratio,
            qsa.max_groups, ctx.mc.norm_eps, ctx.stream, d_pos_opt);
      }
    }
    if (ce == cudaSuccess && use_sparse) {
      SubopScope _s(sp.attn_qsa_topk, ctx.stream, do_sp, ctx.device_id);
      const int qb_step = std::max(1, ctx.qsa_batch);
      const int sp_off = split_dense_sparse ? m_dense : 0;
      for (int r = 0; r < m_sparse && ce == cudaSuccess; r += qb_step) {
        int b = std::min(qb_step, m_sparse - r);
        ce = cuda::generic_qsa_score_and_topk_bf16(
            ctx.qsa_q_buf + static_cast<size_t>(sp_off + r) * qi_dim,
            qsa.q_layernorm, qsa.idx_k_cache, qsa.inv_freq,
            ctx.qsa_scores_buf,
            ctx.qsa_sel_groups + static_cast<size_t>(sp_off + r) * qsa.group_budget,
            b, start_pos + sp_off + r, qsa.n_q_heads, qsa.head_dim, qsa.rotary_dim,
            qsa.compress_ratio, qsa.group_budget, qsa.max_groups,
            ctx.mc.norm_eps, ctx.stream, d_pos_opt);
      }
    }
  }
  if (ce == cudaSuccess) {
    if (use_sparse) {
      if (split_dense_sparse && m_dense > 0) {
        SubopScope _s(sp.attn_sdpa_dense, ctx.stream, do_sp, ctx.device_id);
        ce = kv.attend(
            ctx.q_rope, ctx.attn_out,
            m_dense, ctx.mc.num_heads, start_pos, scale,
            ctx.stream, nullptr);
      }
      const __nv_bfloat16* qr_sp = ctx.q_rope + static_cast<size_t>(m_dense) * q_dim;
      __nv_bfloat16* ao_sp = ctx.attn_out + static_cast<size_t>(m_dense) * q_dim;
      const int32_t* sg_sp = ctx.qsa_sel_groups + static_cast<size_t>(m_dense) * qsa.group_budget;
      const int sp_pos = start_pos + m_dense;
      if (ce == cudaSuccess && m_sparse > 0) {
        SubopScope _s(sp.attn_sdpa_sparse, ctx.stream, do_sp, ctx.device_id);
        if (kv.kv_mode == 2) {
          ce = cuda::generic_sdpa_sparse_q4(
              qr_sp, kv.k_cache_q4, kv.v_cache_q4, kv.k_scale_q4, kv.v_scale_q4,
              sg_sp, ao_sp,
              m_sparse, ctx.mc.num_heads, kv.kv_heads, kv.head_dim,
              sp_pos, kv.cache_cap, qsa.compress_ratio, qsa.group_budget,
              scale, ctx.stream, d_pos_opt);
        } else if (kv.kv_mode == 1) {
          ce = cuda::generic_sdpa_sparse_i8(
              qr_sp, kv.k_cache_i8, kv.v_cache_i8, kv.k_scale, kv.v_scale,
              sg_sp, ao_sp,
              m_sparse, ctx.mc.num_heads, kv.kv_heads, kv.head_dim,
              sp_pos, kv.cache_cap, qsa.compress_ratio, qsa.group_budget,
              scale, ctx.stream, d_pos_opt);
        } else {
          ce = cuda::generic_sdpa_sparse_bf16(
              qr_sp, kv.k_cache, kv.v_cache,
              sg_sp, ao_sp,
              m_sparse, ctx.mc.num_heads, kv.kv_heads, kv.head_dim,
              sp_pos, kv.cache_cap, qsa.compress_ratio, qsa.group_budget,
              scale, ctx.stream, d_pos_opt);
        }
      }
    } else {
      SubopScope _s(sp.attn_sdpa_dense, ctx.stream, do_sp, ctx.device_id);
      const int max_seq_hint = (qsa.enabled && qsa.budget > 0) ? qsa.budget : 0;
      ce = kv.attend(
          ctx.q_rope, ctx.attn_out,
          M, ctx.mc.num_heads, start_pos, scale,
          ctx.stream, d_pos_opt, max_seq_hint);
    }
  }
  if (ce == cudaSuccess && has_draft_kv) {
    ce = run_linear(ctx, draft_k_proj, ctx.h, ctx.k_buf, M);
    if (ce == cudaSuccess && !draft_kv.k_eq_v) {
      ce = run_linear(ctx, draft_v_proj, ctx.h, ctx.v_buf, M);
    }
    if (ce == cudaSuccess) {
      ce = draft_kv.write_and_rope(
          ctx.q_buf, ctx.k_buf, draft_kv.k_eq_v ? nullptr : ctx.v_buf,
          q_norm, k_norm, inv_freq, ctx.q_rope,
          M, ctx.mc.num_heads, start_pos,
          ctx.mc.use_v_norm, ctx.mc.norm_eps,
          ctx.stream, d_pos_opt, norm_1plus, rotary_dim);
    }
  }
  if (ce == cudaSuccess) {
    SubopScope _s(sp.attn_out_proj, ctx.stream, do_sp, ctx.device_id);
    static const bool fuse_mixer_quant =
        !(std::getenv("SMIDDY_FUSE_MIXER_QUANT") &&
          std::string(std::getenv("SMIDDY_FUSE_MIXER_QUANT")) == "0");
    const bool o_uses_splitk =
        (M >= 1 && M <= 16 && o_proj.N <= 512 && o_proj.K >= 2048 &&
         (o_proj.N % 64) == 0 && (o_proj.K % 64) == 0);
    const bool fuse_o_q =
        has_output_gate && fuse_mixer_quant && can_w4a4_linear(ctx, o_proj, M) &&
        o_proj.K == q_dim && (q_dim & 15) == 0 && !o_uses_splitk;
    if (fuse_o_q) {
      ce = cuda::generic_apply_sigmoid_gate_to_nvfp4(
          ctx.attn_out, ctx.q_gate_out, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, q_dim, ctx.stream);
      if (ce == cudaSuccess) {
        ce = run_linear_w4a4_prequant(ctx, o_proj, ctx.attn_out, ctx.o_out, M, /*input_is_quantized=*/true);
      }
    } else {
      if (has_output_gate) {
        ce = cuda::generic_apply_sigmoid_gate_bf16(
            ctx.attn_out, ctx.q_gate_out, ctx.attn_out, int64_t(M) * q_dim, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = run_linear(ctx, o_proj, ctx.attn_out, ctx.o_out, M);
      }
    }
  }
  return ce;
}

void GatedDeltaNetMixer::free_all() {
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  in_proj_qkv.free_all();
  in_proj_z.free_all();
  in_proj_a.free_all();
  in_proj_b.free_all();
  in_proj_ab.free_all();
  out_proj.free_all();
  f(conv1d_w);
  f(norm_w);
  f(A_log);
  f(dt_bias);
  f(conv_state);
  f(S_state);
  f(verify_qkv);
  if (verify_ab_interleaved) {
    verify_b = nullptr;
    verify_ab_interleaved = false;
  }
  f(verify_a);
  f(verify_b);
}

void GatedDeltaNetMixer::reset_state(cudaStream_t st) {
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  if (conv_state && conv_k > 1 && qkv_dim > 0) {
    cudaMemsetAsync(conv_state, 0, size_t(conv_k - 1) * qkv_dim * sizeof(__nv_bfloat16), st);
  }
  if (S_state && n_v_heads > 0 && dk > 0 && dv > 0) {
    cudaMemsetAsync(S_state, 0, size_t(n_v_heads) * dk * dv * sizeof(float), st);
  }
}

size_t GatedDeltaNetMixer::state_bytes() const {
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  size_t cb = (conv_state && conv_k > 1 && qkv_dim > 0)
      ? size_t(conv_k - 1) * qkv_dim * sizeof(__nv_bfloat16) : 0;
  size_t sb = (S_state && n_v_heads > 0 && dk > 0 && dv > 0)
      ? size_t(n_v_heads) * dk * dv * sizeof(float) : 0;
  return cb + sb;
}

cudaError_t GatedDeltaNetMixer::save_state_to_host(void* dst, cudaStream_t st) const {
  if (!dst) return cudaSuccess;
  uint8_t* p = static_cast<uint8_t*>(dst);
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  if (conv_state && conv_k > 1 && qkv_dim > 0) {
    size_t cb = size_t(conv_k - 1) * qkv_dim * sizeof(__nv_bfloat16);
    cudaError_t ce = cudaMemcpyAsync(p, conv_state, cb, cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) return ce;
    p += cb;
  }
  if (S_state && n_v_heads > 0 && dk > 0 && dv > 0) {
    size_t sb = size_t(n_v_heads) * dk * dv * sizeof(float);
    return cudaMemcpyAsync(p, S_state, sb, cudaMemcpyDeviceToHost, st);
  }
  return cudaSuccess;
}

cudaError_t GatedDeltaNetMixer::load_state_from_host(const void* src, cudaStream_t st) {
  if (!src) return cudaSuccess;
  const uint8_t* p = static_cast<const uint8_t*>(src);
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  if (conv_state && conv_k > 1 && qkv_dim > 0) {
    size_t cb = size_t(conv_k - 1) * qkv_dim * sizeof(__nv_bfloat16);
    cudaError_t ce = cudaMemcpyAsync(conv_state, p, cb, cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return ce;
    p += cb;
  }
  if (S_state && n_v_heads > 0 && dk > 0 && dv > 0) {
    size_t sb = size_t(n_v_heads) * dk * dv * sizeof(float);
    return cudaMemcpyAsync(S_state, p, sb, cudaMemcpyHostToDevice, st);
  }
  return cudaSuccess;
}

bool GatedDeltaNetMixer::has_offloaded_weights() const {
  return in_proj_qkv.offloaded || in_proj_z.offloaded || in_proj_a.offloaded ||
         in_proj_b.offloaded || in_proj_ab.offloaded || out_proj.offloaded;
}

bool GatedDeltaNetMixer::has_offloaded_dense_weights() const {
  return has_offloaded_weights();
}

cudaError_t GatedDeltaNetMixer::run(RuntimeContext& ctx, int M) const {
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  int val_dim = n_v_heads * dv;
  auto& sp = subop_prof();
  const bool do_sp = sp.enabled_subops() && !ctx.in_graph_capture;
  cudaError_t ce = cudaSuccess;
  const bool direct_verify = (ctx.in_spec_verify && verify_qkv && verify_a && verify_b);
  __nv_bfloat16* qkv_dst = direct_verify ? verify_qkv : ctx.gdn_qkv_buf;
  __nv_bfloat16* a_ptr = direct_verify ? verify_a : ctx.gdn_a_buf;
  __nv_bfloat16* b_ptr = direct_verify ? verify_b : ctx.gdn_b_buf;
  int ab_stride = n_v_heads;
  {
    SubopScope _s(sp.gdn_in_proj, ctx.stream, do_sp, ctx.device_id);
    bool gdn_q = can_w4a4_linear(ctx, in_proj_qkv, M) &&
                 can_w4a4_linear(ctx, in_proj_z, M) &&
                 (in_proj_qkv.K == in_proj_z.K);
    ce = gdn_q ? quant_w4a4_input(ctx, ctx.h, M, in_proj_qkv.K) : cudaSuccess;
    static const bool use_gdn_dual =
        !(std::getenv("SMIDDY_GDN_DUAL_INPROJ") &&
          std::string(std::getenv("SMIDDY_GDN_DUAL_INPROJ")) == "0");
    bool did_dual = false;
    if (ce == cudaSuccess && gdn_q && use_gdn_dual && M >= 1 && M <= 16 &&
        in_proj_qkv.bias == nullptr && in_proj_z.bias == nullptr &&
        (in_proj_qkv.N % 64) == 0 && (in_proj_z.N % 64) == 0 &&
        (in_proj_qkv.K % 64) == 0) {
      cudaError_t de = cuda::generic_marlin_w4a4_decode_dual_bf16(
          ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
          reinterpret_cast<const uint4*>(in_proj_qkv.b),
          reinterpret_cast<const uint4*>(in_proj_qkv.s),
          in_proj_qkv.w_pts, qkv_dst, in_proj_qkv.N, in_proj_qkv.s_base,
          reinterpret_cast<const uint4*>(in_proj_z.b),
          reinterpret_cast<const uint4*>(in_proj_z.s),
          in_proj_z.w_pts, ctx.gdn_z_buf, in_proj_z.N, in_proj_z.s_base,
          M, in_proj_qkv.K, ctx.stream);
      if (de == cudaSuccess) {
        did_dual = true;
      } else if (de != cudaErrorNotSupported) {
        ce = de;
      }
    }
    if (!did_dual) {
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, in_proj_qkv, ctx.h, qkv_dst, M, gdn_q);
      if (ce == cudaSuccess) ce = run_linear_w4a4_prequant(ctx, in_proj_z, ctx.h, ctx.gdn_z_buf, M, gdn_q);
    }
    if (ce == cudaSuccess) {
      if (in_proj_ab.w_bf16 != nullptr && !in_proj_ab.offloaded && ctx.gdn_ab_buf != nullptr) {
        __nv_bfloat16* ab_dst = (direct_verify && verify_ab_interleaved) ? verify_a : ctx.gdn_ab_buf;
        ce = run_linear(ctx, in_proj_ab, ctx.h, ab_dst, M);
        a_ptr = ab_dst;
        b_ptr = ab_dst + n_v_heads;
        ab_stride = 2 * n_v_heads;
      } else {
        ce = run_linear(ctx, in_proj_a, ctx.h, a_ptr, M);
        if (ce == cudaSuccess) ce = run_linear(ctx, in_proj_b, ctx.h, b_ptr, M);
      }
    }
  }
  const bool update_state = !ctx.in_spec_verify;
  if (ce == cudaSuccess) {
    SubopScope _s(sp.gdn_conv1d, ctx.stream, do_sp, ctx.device_id);
    ce = cuda::generic_causal_conv1d_bf16(
        qkv_dst, conv1d_w, conv_state, ctx.gdn_conv_out,
        M, qkv_dim, conv_k, /*dilation=*/1, /*apply_silu=*/true, ctx.stream, update_state);
  }
  if (ce == cudaSuccess) {
    SubopScope _s(sp.gdn_delta, ctx.stream, do_sp, ctx.device_id);
    ce = cuda::generic_gated_delta_rule_bf16(
        ctx.gdn_conv_out, a_ptr, b_ptr, A_log, dt_bias,
        S_state, ctx.gdn_y_buf, M, n_k_heads, n_v_heads, dk, dv, ctx.stream,
        ctx.gdn_chunk_scratch, update_state, ab_stride);
  }
  static const bool fuse_mixer_quant =
      !(std::getenv("SMIDDY_FUSE_MIXER_QUANT") &&
        std::string(std::getenv("SMIDDY_FUSE_MIXER_QUANT")) == "0");
  const bool out_uses_splitk =
      (M >= 1 && M <= 16 && out_proj.N <= 512 && out_proj.K >= 2048 &&
       (out_proj.N % 64) == 0 && (out_proj.K % 64) == 0);
  const bool fuse_gdn_q =
      fuse_mixer_quant && dv == 128 && can_w4a4_linear(ctx, out_proj, M) &&
      out_proj.K == val_dim && !out_uses_splitk &&
      (((reinterpret_cast<uintptr_t>(ctx.gdn_y_buf) |
         reinterpret_cast<uintptr_t>(ctx.gdn_z_buf) |
         reinterpret_cast<uintptr_t>(norm_w)) & 7u) == 0);
  if (ce == cudaSuccess) {
    SubopScope _s(sp.gdn_norm_gate, ctx.stream, do_sp, ctx.device_id);
    if (fuse_gdn_q) {
      ce = cuda::generic_rmsnorm_gated_to_nvfp4(
          ctx.gdn_y_buf, ctx.gdn_z_buf, norm_w, ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
          M * n_v_heads, dv, ctx.mc.norm_eps, use_sigmoid_gate, ctx.stream);
    } else {
      ce = cuda::generic_rmsnorm_gated_bf16(
          ctx.gdn_y_buf, ctx.gdn_z_buf, norm_w, ctx.gdn_y_buf,
          M * n_v_heads, dv, ctx.mc.norm_eps, use_sigmoid_gate, ctx.stream);
    }
  }
  if (ce == cudaSuccess) {
    SubopScope _s(sp.gdn_out_proj, ctx.stream, do_sp, ctx.device_id);
    if (fuse_gdn_q) {
      ce = run_linear_w4a4_prequant(ctx, out_proj, ctx.gdn_y_buf, ctx.o_out, M, /*input_is_quantized=*/true);
    } else {
      ce = run_linear(ctx, out_proj, ctx.gdn_y_buf, ctx.o_out, M);
    }
  }
  (void)val_dim;
  return ce;
}

cudaError_t GatedDeltaNetMixer::commit_verify(RuntimeContext& ctx, int n_commit) const {
  if (n_commit <= 0) return cudaSuccess;
  if (!verify_qkv || !verify_a || !verify_b) return cudaErrorInvalidDevicePointer;
  int qkv_dim = 2 * n_k_heads * dk + n_v_heads * dv;
  cudaError_t ce = cuda::generic_causal_conv1d_bf16(
      verify_qkv, conv1d_w, conv_state, ctx.gdn_conv_out,
      n_commit, qkv_dim, conv_k, /*dilation=*/1, /*apply_silu=*/true, ctx.stream, /*update_state=*/true);
  if (ce == cudaSuccess) {
    const int ab_stride = verify_ab_interleaved ? (2 * n_v_heads) : n_v_heads;
    ce = cuda::generic_gated_delta_rule_bf16(
        ctx.gdn_conv_out, verify_a, verify_b, A_log, dt_bias,
        S_state, /*out=*/nullptr, n_commit, n_k_heads, n_v_heads, dk, dv,
        ctx.stream, /*chunk_scratch=*/nullptr, /*update_state=*/true, ab_stride);
  }
  return ce;
}

void SequenceMixer::free_all() {
  attn.free_all();
  gdn.free_all();
}

void SequenceMixer::reset_state(cudaStream_t st) {
  if (kind == Kind::GatedDeltaNet) gdn.reset_state(st);
  else attn.reset_state(st);
}

bool SequenceMixer::has_offloaded_weights() const {
  return (kind == Kind::GatedDeltaNet) ? gdn.has_offloaded_weights() : attn.has_offloaded_weights();
}

bool SequenceMixer::has_offloaded_dense_weights() const {
  return (kind == Kind::GatedDeltaNet) ? gdn.has_offloaded_dense_weights() : attn.has_offloaded_dense_weights();
}

cudaError_t SequenceMixer::run(
    RuntimeContext& ctx,
    int M,
    int start_pos,
    const int32_t* d_pos_opt) const {
  if (kind == Kind::GatedDeltaNet) return gdn.run(ctx, M);
  return attn.run(ctx, M, start_pos, d_pos_opt);
}

cudaError_t SequenceMixer::commit_verify(
    RuntimeContext& ctx,
    int n_commit,
    int start_pos,
    const int32_t* d_pos_opt) const {
  if (kind == Kind::GatedDeltaNet) return gdn.commit_verify(ctx, n_commit);
  return attn.qsa.commit_verify(ctx, n_commit, start_pos, d_pos_opt);
}

}  // namespace smiddy::runtime
