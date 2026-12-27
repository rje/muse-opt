/*
 * Marlin-Sm120 Pro AOTI CUDA C shims for Blackwell (sm_120a).
 *
 * All six functions follow AOTInductor's void-mutating custom-op C ABI over
 * ExecuTorch's SlimTensor handles:
 *   - optional `Tensor?` arguments are passed as `Tensor**` (nullptr or ptr to handle)
 *   - void (`-> ()`) custom ops receive a trailing `Tensor**` (`ret_unused`)
 *
 * Kernels use unified `[k_tiles, N_chunks, 32]` weight layout so a single packed
 * weight buffer serves M = 1..4096 with zero duplication, and persistent
 * per-device Split-K scratch + padded self-resetting locks are initialized
 * during pre-capture warmup (CUDA-graph-safe).
 */

#pragma once

#include <executorch/backends/aoti/common_shims_slim.h>
#include <executorch/backends/aoti/export.h>
#include <executorch/extension/cuda/runtime_api.h>

namespace executorch::backends::cuda {

using executorch::backends::aoti::AOTITorchError;
using executorch::backends::aoti::Tensor;

#ifdef __cplusplus
extern "C" {
#endif

// Fused optional residual add + RMSNorm (BF16 or FP32 weight) + block-16 NVFP4 quant.
// residual_opt and out_residual_opt may be nullptr (or point to nullptr).
AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4(
    Tensor* x,
    Tensor** residual_opt,
    Tensor* weight,
    double eps,
    Tensor* act_gs,
    Tensor** out_residual_opt,
    Tensor* out_fp4,
    Tensor* out_sc,
    Tensor** ret_unused);

// Fused optional residual add + RMSNorm (BF16 or FP32 weight) + row-wise FP8 (e4m3fn) quant.
// residual_opt and out_residual_opt may be nullptr (or point to nullptr).
AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8(
    Tensor* x,
    Tensor** residual_opt,
    Tensor* weight,
    double eps,
    Tensor** out_residual_opt,
    Tensor* out_fp8,
    Tensor* out_sc,
    Tensor** ret_unused);

// Native sm_120a W4A4 GEMM (mxf4nvf4 block_scale scale_vec::4X m16n8k64).
// Supports M=1..4096 via blockIdx.z + GROUP_M=8 L2 swizzle for M>=512.
// w_pts may be scalar [1] or per-row [N].
AOTI_SHIM_EXPORT AOTITorchError aoti_torch_cuda_marlin_sm120_w4a4_linear(
    Tensor* a_fp4,
    Tensor* a_sc,
    Tensor* a_gs,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** ret_unused);

// Bit-exact fused W4A4 gate_up + SwiGLU -> NVFP4 activation output.
// Weights must be interleaved (nr=0 gate, nr=1 up) per 16-col chunk in [k_tiles, 2*(N_OUT/16), 32].
// w_pts may be scalar [1] or per-row [2*N_OUT] ([gate_pts, up_pts]).
AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4(
    Tensor* a_fp4,
    Tensor* a_sc,
    Tensor* a_gs,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* act_gs,
    Tensor* out_fp4,
    Tensor* out_sc,
    Tensor** ret_unused);

// Exact-scale W4A8 GEMM (FP8 e4m3 x NVFP4 dequantized in registers to e4m3).
// w_pts may be scalar [1] or per-row [N] (no redundant w_gs division).
AOTI_SHIM_EXPORT AOTITorchError aoti_torch_cuda_marlin_sm120_w4a8_linear(
    Tensor* a_fp8,
    Tensor* a_sc,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** ret_unused);

// Lossless W4A16 GEMM (BF16 activations -> clamped FP16 in smem, zero external quant).
// w_pts may be scalar [1] or per-row [N] (no redundant w_gs division).
AOTI_SHIM_EXPORT AOTITorchError aoti_torch_cuda_marlin_sm120_w4a16_linear(
    Tensor* a_bf16,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** ret_unused);

#ifdef __cplusplus
}
#endif

} // namespace executorch::backends::cuda
