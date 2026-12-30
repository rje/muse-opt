#include "runtime/hyper_conn.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

namespace smiddy::runtime {

bool GatedResidual::load(
    const WeightArchive& ar,
    const std::string& prefix,
    int hc_count_in,
    int hidden_size,
    int hc_lowrank,
    bool use_combine_in,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  hc_count = hc_count_in;
  H = hidden_size;
  lowrank = hc_lowrank;
  use_combine = use_combine_in;
  const int hcH = hc_count * H;

  hc_norm = load_bf16_tensor(ar, prefix + ".hc_norm.weight", hcH, st, err_buf, err_cap);
  if (!hc_norm) return false;
  if (resident_bytes) *resident_bytes += uint64_t(hcH) * sizeof(__nv_bfloat16);

  if (!load_linear_proj(
          ar, prefix + ".input_mix_weight_down", lowrank, hcH,
          false, reserve_bytes, resident_bytes, offloaded_bytes,
          max_stage_b, max_stage_s, max_stage_bf16, st, mix_down, err_buf, err_cap)) {
    return false;
  }
  if (!load_linear_proj(
          ar, prefix + ".input_mix_weight_up", hcH, lowrank,
          false, reserve_bytes, resident_bytes, offloaded_bytes,
          max_stage_b, max_stage_s, max_stage_bf16, st, mix_up, err_buf, err_cap)) {
    return false;
  }
  if (use_combine) {
    if (!load_linear_proj(
            ar, prefix + ".block_inject_weight", hc_count, hcH,
            false, reserve_bytes, resident_bytes, offloaded_bytes,
            max_stage_b, max_stage_s, max_stage_bf16, st, block_inject, err_buf, err_cap)) {
      return false;
    }
  }
  enabled = true;
  return true;
}

void GatedResidual::free_all() {
  if (hc_norm) {
    cudaFree(hc_norm);
    hc_norm = nullptr;
  }
  mix_down.free_all();
  mix_up.free_all();
  block_inject.free_all();
  enabled = false;
}

bool GatedResidual::has_offloaded_weights() const {
  return enabled && (mix_down.offloaded || mix_up.offloaded || block_inject.offloaded);
}

cudaError_t GatedResidual::mix_in(
    RuntimeContext& ctx,
    const __nv_bfloat16* x_hc,
    __nv_bfloat16* out_h,
    __nv_bfloat16* inj_out_opt,
    int M) const {
  const int hcH = hc_count * H;
  cudaError_t ce = cuda::generic_group_rmsnorm_bf16(
      x_hc, hc_norm, ctx.hc_norm_buf, M, hcH, H, ctx.mc.norm_eps, true, ctx.stream);
  if (ce == cudaSuccess) {
    ce = run_linear(ctx, mix_down, ctx.hc_norm_buf, ctx.hc_down_buf, M);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_hc_silu_div_bf16(
        ctx.hc_down_buf, ctx.hc_down_buf, int64_t(M) * lowrank,
        static_cast<float>(hc_count), ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = run_linear(ctx, mix_up, ctx.hc_down_buf, ctx.hc_up_buf, M);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_hc_mix_reduce_bf16(
        ctx.hc_up_buf, ctx.hc_norm_buf, out_h, M, hc_count, H, ctx.stream);
  }
  if (ce == cudaSuccess && use_combine && inj_out_opt != nullptr) {
    ce = run_linear(ctx, block_inject, ctx.hc_norm_buf, inj_out_opt, M);
  }
  return ce;
}

cudaError_t GatedResidual::inject(
    RuntimeContext& ctx,
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int M) const {
  return cuda::generic_hc_inject_bf16(
      x_hc, sub_out, inj_logits, M, hc_count, H, ctx.stream);
}

}  // namespace smiddy::runtime
