#pragma once

#include "runtime/types.h"

namespace smiddy::runtime {

struct RuntimeContext;

// Qwen4 GatedResidual (Hyper-Connection) module:
//   mix_in: h_norm = group_rmsnorm_1plus(x_hc, hc_norm, group=H)
//           mix_up = input_mix_weight_up(silu(input_mix_weight_down(h_norm) / hc_count))
//           out_h  = mean_c(sigmoid(mix_up) * h_norm)
//           inj    = block_inject_weight(h_norm)   [if use_combine]
//   inject: x_hc[m, c, h] += sub_out[m, h] * (2 * sigmoid(inj[m, c] / hc_count))
struct GatedResidual {
  bool enabled = false;
  bool use_combine = true;
  int hc_count = 4;
  int H = 0;
  int lowrank = 0;

  __nv_bfloat16* hc_norm = nullptr;
  LinearProj mix_down;
  LinearProj mix_up;
  LinearProj block_inject;

  bool load(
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
      size_t err_cap);

  void free_all();
  bool has_offloaded_weights() const;

  cudaError_t mix_in(
      RuntimeContext& ctx,
      const __nv_bfloat16* x_hc,
      __nv_bfloat16* out_h,
      __nv_bfloat16* inj_out_opt,
      int M) const;

  cudaError_t inject_and_mix_in(
      RuntimeContext& ctx,
      __nv_bfloat16* x_hc,
      const __nv_bfloat16* prev_sub_out,
      const __nv_bfloat16* prev_inj_logits,
      __nv_bfloat16* out_h,
      __nv_bfloat16* inj_out_opt,
      int M) const;

  cudaError_t inject(
      RuntimeContext& ctx,
      __nv_bfloat16* x_hc,
      const __nv_bfloat16* sub_out,
      const __nv_bfloat16* inj_logits,
      int M) const;
};

}  // namespace smiddy::runtime
