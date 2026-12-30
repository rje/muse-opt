#include "runtime/hyper_conn.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <cstdlib>
#include <string>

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

  bool want_hc_nvfp4 = true;
  if (const char* hq = std::getenv("SMIDDY_HC_QUANT")) {
    if (std::string(hq) == "bf16" || std::string(hq) == "0") want_hc_nvfp4 = false;
  }
  auto load_hc_proj = [&](const std::string& pfx, int N, int K, LinearProj& dst) -> bool {
    if (want_hc_nvfp4 && (N % 64) == 0 && (K % 64) == 0 &&
        ar.find(pfx + ".weight_scale_2") == nullptr) {
      const TensorInfo* ti = ar.find(pfx + ".weight");
      const uint8_t* raw = ti ? ar.data_ptr(*ti) : nullptr;
      const size_t elems = static_cast<size_t>(N) * K;
      const bool is_b = (ti && ti->dtype == "BF16" && ti->nbytes == elems * 2);
      const bool is_f = (ti && ti->dtype == "F32" && ti->nbytes == elems * 4);
      if (raw && (is_b || is_f)) {
        return load_quantized_nvfp4_proj_raw(
            raw, is_f, N, K, st, dst, resident_bytes, err_buf, err_cap);
      }
    }
    return load_linear_proj(
        ar, pfx, N, K, false, reserve_bytes, resident_bytes, offloaded_bytes,
        max_stage_b, max_stage_s, max_stage_bf16, st, dst, err_buf, err_cap);
  };
  if (!load_hc_proj(prefix + ".input_mix_weight_down", lowrank, hcH, mix_down)) {
    return false;
  }
  if (!load_hc_proj(prefix + ".input_mix_weight_up", hcH, lowrank, mix_up)) {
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
  const bool use_fused = (hc_count == 4 && (H % 64) == 0 && H <= 4096);
  const bool fuse_inj =
      use_fused && use_combine && inj_out_opt != nullptr &&
      !block_inject.offloaded && !block_inject.is_nvfp4 &&
      block_inject.bias == nullptr && block_inject.N <= 8;
  const bool down_w4a4 = use_fused && can_w4a4_linear(ctx, mix_down, M);
  cudaError_t ce = cudaSuccess;
  if (use_fused) {
    ce = cuda::generic_hc_norm_quant_inject_bf16(
        x_hc, hc_norm,
        fuse_inj ? block_inject.w_bf16 : nullptr,
        ctx.hc_norm_buf,
        down_w4a4 ? ctx.w4a4_a_fp4 : nullptr,
        down_w4a4 ? ctx.w4a4_a_sc : nullptr,
        fuse_inj ? inj_out_opt : nullptr,
        M, hc_count, H, fuse_inj ? block_inject.N : 0,
        ctx.mc.norm_eps, ctx.stream);
  } else {
    ce = cuda::generic_group_rmsnorm_bf16(
        x_hc, hc_norm, ctx.hc_norm_buf, M, hcH, H, ctx.mc.norm_eps, true, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = run_linear_w4a4_prequant(ctx, mix_down, ctx.hc_norm_buf, ctx.hc_down_buf, M, down_w4a4);
  }
  const bool up_w4a4 = can_w4a4_linear(ctx, mix_up, M) && (lowrank % 16) == 0;
  if (ce == cudaSuccess) {
    if (up_w4a4) {
      ce = cuda::generic_hc_silu_div_to_nvfp4(
          ctx.hc_down_buf, ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
          M, lowrank, static_cast<float>(hc_count), ctx.stream);
    } else {
      ce = cuda::generic_hc_silu_div_bf16(
          ctx.hc_down_buf, ctx.hc_down_buf, int64_t(M) * lowrank,
          static_cast<float>(hc_count), ctx.stream);
    }
  }
  if (ce == cudaSuccess) {
    ce = run_linear_w4a4_prequant(ctx, mix_up, ctx.hc_down_buf, ctx.hc_up_buf, M, up_w4a4);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_hc_mix_reduce_bf16(
        ctx.hc_up_buf, ctx.hc_norm_buf, out_h, M, hc_count, H, ctx.stream);
  }
  if (ce == cudaSuccess && use_combine && inj_out_opt != nullptr && !fuse_inj) {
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
