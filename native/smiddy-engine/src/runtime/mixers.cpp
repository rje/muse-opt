#include "runtime/mixers.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <cmath>

namespace smiddy::runtime {

void AttentionMixer::free_all() {
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  f(q_norm);
  f(k_norm);
  f(inv_freq);
  qkv_proj.free_all();
  q_proj.free_all();
  k_proj.free_all();
  v_proj.free_all();
  o_proj.free_all();
  kv.free_all();
}

bool AttentionMixer::has_offloaded_weights() const {
  return q_proj.offloaded || k_proj.offloaded || v_proj.offloaded ||
         qkv_proj.offloaded || o_proj.offloaded;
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
  const __nv_bfloat16* q_in_ptr = ctx.q_buf;
  const __nv_bfloat16* k_in_ptr = ctx.k_buf;
  const __nv_bfloat16* v_in_ptr = kv.k_eq_v ? nullptr : ctx.v_buf;
  if (has_fused_qkv) {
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
    ce = run_linear(ctx, q_proj, ctx.h, ctx.q_buf, M);
    if (ce == cudaSuccess) ce = run_linear(ctx, k_proj, ctx.h, ctx.k_buf, M);
    if (ce == cudaSuccess && !kv.k_eq_v) ce = run_linear(ctx, v_proj, ctx.h, ctx.v_buf, M);
  }
  if (ce == cudaSuccess) {
    ce = kv.write_and_rope(
        q_in_ptr, k_in_ptr, v_in_ptr,
        q_norm, k_norm, inv_freq, ctx.q_rope,
        M, ctx.mc.num_heads, start_pos,
        ctx.mc.use_v_norm, ctx.mc.norm_eps,
        ctx.stream, d_pos_opt);
  }
  if (ce == cudaSuccess) {
    ce = kv.attend(
        ctx.q_rope, ctx.attn_out,
        M, ctx.mc.num_heads, start_pos, scale,
        ctx.stream, d_pos_opt);
  }
  if (ce == cudaSuccess) {
    ce = run_linear(ctx, o_proj, ctx.attn_out, ctx.o_out, M);
  }
  return ce;
}

void SequenceMixer::free_all() {
  attn.free_all();
}

bool SequenceMixer::has_offloaded_weights() const {
  return attn.has_offloaded_weights();
}

bool SequenceMixer::has_offloaded_dense_weights() const {
  return attn.has_offloaded_dense_weights();
}

cudaError_t SequenceMixer::run(
    RuntimeContext& ctx,
    int M,
    int start_pos,
    const int32_t* d_pos_opt) const {
  return attn.run(ctx, M, start_pos, d_pos_opt);
}

}  // namespace smiddy::runtime
