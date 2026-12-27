#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace glimmer::cuda {

// DFlash2 5-layer drafter architecture constants (Glimmer 1.5).
constexpr int kDraftDim = 6656;
constexpr int kDraftFfnDim = 19968;
constexpr int kDraftLayers = 5;
constexpr int kDraftHeads = 32;
constexpr int kDraftKvHeads = 8;
constexpr int kDraftHeadDim = 128;
constexpr int kDraftQDim = kDraftHeads * kDraftHeadDim;     // 4096
constexpr int kDraftKvDim = kDraftKvHeads * kDraftHeadDim;  // 1024
constexpr int kDraftBlockSize = 16;
constexpr int kDraftMaskTokenId = 201818;
constexpr int kDraftWindow = 2048;
constexpr int kDraftConvTaps = 2;
constexpr int kDraftConvGroupSize = 16;
constexpr int kDraftConvGroups = kDraftDim / kDraftConvGroupSize;  // 416
constexpr int kDraftConvProjOut = 2 * kDraftConvTaps * kDraftConvGroups;  // 1664
constexpr int kDraftSelectorRank = 256;
constexpr int kDraftSelectorTopK = 16;
constexpr float kDraftNormEps = 1e-5f;
constexpr float kDraftAttnScale = 1.0f / 11.313708498984761f;  // 1 / sqrt(128)
constexpr int kDraftTargetLayerIds[5] = {2, 14, 26, 38, 50};

// Weighted BF16 RMSNorm (for DFlash hidden_norm, input_layernorm, post_attention_layernorm, norm).
cudaError_t rmsnorm_bf16w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight_bf16,
    __nv_bfloat16* out,
    int M,
    int K,
    float eps,
    cudaStream_t stream);

// Single-rounding FP32 SwiGLU: out = bf16(silu(fp32(gate)) * fp32(up)).
cudaError_t swiglu_fp32_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int64_t numel,
    cudaStream_t stream);

// 2-D split SwiGLU on interleaved [M, 2*F] -> [M, F] (replaces M per-row launches).
cudaError_t swiglu_split_2d_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream);

// Fused 2-D split SwiGLU [M, 2*F] -> row-wise FP8 (e4m3fn) + scale [M].
// Eliminates intermediate BF16 [M, F] buffer and second read pass.
cudaError_t swiglu_split_2d_quant_fp8(
    const __nv_bfloat16* gate_up,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int F,
    cudaStream_t stream);

// Interleaved-16 SwiGLU (`[16 gate, 16 up]` chunks from Marlin `interleave_gate_up=true` layout)
// for Ada `sm_89` (FP8 output -> W4A8) and Ampere `sm_86` (BF16 or clamped FP16 output -> W4A16).
cudaError_t swiglu_interleaved16_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream,
    bool out_f16 = false);

cudaError_t swiglu_interleaved16_quant_fp8(
    const __nv_bfloat16* gate_up,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int F,
    cudaStream_t stream);

// Optional residual add + FP32-weight post-norm + FP32-weight RMSNorm -> BF16 (or clamped FP16 for sm_86 W4A16 f16acc).
cudaError_t post_norm_res_add_rmsnorm_bf16_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_opt,
    const float* post_norm_w_opt,
    const float* norm_w,
    __nv_bfloat16* out_residual_opt,
    __nv_bfloat16* out_norm,
    __nv_bfloat16* tap_dst_opt,
    int tap_stride,
    int M,
    int K,
    float post_eps,
    float eps,
    cudaStream_t stream,
    bool out_f16 = false);

// Fused DFlashGroupedConv (side 0 or 1, K=6656) + row-wise FP8 (e4m3fn) quant.
cudaError_t dflash_conv_apply_quant_fp8_k6656(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* coeff,
    int side,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    cudaStream_t stream);

// Fused DFlashGroupedConv (side 0 or 1, K=6656) + residual add + weighted BF16 RMSNorm.
// `resid_inout` is updated in place; `out_norm` may safely alias `resid_inout`.
cudaError_t dflash_conv_apply_add_rmsnorm_bf16w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* coeff,
    int side,
    __nv_bfloat16* resid_inout,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_norm,
    int M,
    float eps,
    cudaStream_t stream);

// BF16 residual add: dst[i] += src[i].
cudaError_t add_inplace_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    int64_t numel,
    cudaStream_t stream);

// INT8 W8A16 matrix multiply for DFlashGroupedConv.kernel_projection:
//   out[M, N] = x[M, K] @ (q[N, K] * scale[N, 1])^T
// Optimized for M=1..64, N=1664, K=6656 (4-way cooperative warp dot products).
cudaError_t int8_w8a16_conv_mm(
    const __nv_bfloat16* x,      // [M, K]
    const int8_t* q,             // [N, K] row-major INT8
    const __nv_bfloat16* scale,  // [N] per-row BF16 scale
    __nv_bfloat16* out,          // [M, N]
    int M,
    int N,
    int K,
    cudaStream_t stream);

// Applies DFlashGroupedConv (`taps=2, group_size=16, num_groups=416`):
//   side = 0 (prepare): reads coeff[M, 0, taps, num_groups]
//   side = 1 (finish):  reads coeff[M, 1, taps, num_groups]
// `coeff_layout` is [M, 2, taps, num_groups] directly from `int8_w8a16_conv_mm`.
cudaError_t dflash_grouped_conv_apply(
    const __nv_bfloat16* x,            // [M, 6656]
    const __nv_bfloat16* base_kernel,  // [2, 2, 6656]
    const __nv_bfloat16* coeff,        // [M, 1664] (2 * 2 * 416)
    int side,                          // 0 or 1
    __nv_bfloat16* out,                // [M, 6656] (may alias x? NO, reads shifted t-1!)
    int M,
    cudaStream_t stream);

// Weighted Q/K RMSNorm (BF16 weight [128]) + Neox half-split RoPE (`rotate_half`) +
// optional ring-buffer KV write (for context tokens `n_new` at positions `ctx_start..`).
cudaError_t dflash_k_norm_rope_write_bf16(
    const __nv_bfloat16* k_in,        // [n_new, Hkv=8, D=128]
    const __nv_bfloat16* v_in,        // [n_new, Hkv=8, D=128]
    const __nv_bfloat16* k_norm_w,    // [128]
    const float* inv_freq,            // [64]
    int ctx_start,
    int cache_cap,
    __nv_bfloat16* k_cache,           // [Hkv, cache_cap, D]
    __nv_bfloat16* v_cache,           // [Hkv, cache_cap, D]
    int n_new,
    cudaStream_t stream);

// Same Neox half-split RoPE + weighted RMSNorm for draft block Q [T, 32, 128] and K [T, 8, 128].
cudaError_t dflash_blk_qk_norm_rope_bf16(
    const __nv_bfloat16* q_in,        // [T, 32, 128]
    const __nv_bfloat16* k_in,        // [T, 8, 128]
    const __nv_bfloat16* q_norm_w,    // [128]
    const __nv_bfloat16* k_norm_w,    // [128]
    const float* inv_freq,            // [64]
    int total_ctx,
    __nv_bfloat16* q_out,             // [T, 32, 128]
    __nv_bfloat16* k_out,             // [T, 8, 128]
    int T,
    cudaStream_t stream);

// Non-causal sliding-window cross-attention over `(ring_ctx + block_T)`:
//   Hq=32, Hkv=8 (GQA 4:1), D=128, window=2048.
cudaError_t dflash_sdpa_noncausal_bf16(
    const __nv_bfloat16* q_blk,       // [T, Hq, D]
    const __nv_bfloat16* k_cache,     // [Hkv, cache_cap, D]
    const __nv_bfloat16* v_cache,     // [Hkv, cache_cap, D]
    const __nv_bfloat16* k_blk,       // [T, Hkv, D]
    const __nv_bfloat16* v_blk,       // [T, Hkv, D]
    int total_ctx,
    int cache_cap,
    int window_size,
    __nv_bfloat16* out,               // [T, Hq*D]
    int T,
    cudaStream_t stream);

// Row-wise FP8 (e4m3fn) quantization of BF16 [M, K] (scale = row_amax / 240.0).
// Matches `marlin_res_rmsnorm_to_fp8` scaling without RMSNorm.
cudaError_t quant_fp8_rowwise_bf16(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// Small BF16 GEMM (out[M, N] = x[M, K] @ w[N, K]^T) for DFlash2 hidden_projection [15, 256].
cudaError_t bf16_linear_nt_small(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* out_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream);

// Pre-allocates persistent Split-KV scratch (4 MB) before CUDA graph capture.
cudaError_t init_dflash_scratch();

// Weighted Q/K RMSNorm (BF16 weight [128]) + Neox half-split RoPE (`rotate_half`) +
// optional ring-buffer KV write (device-pointer `d_ctx_start` enables persistent CUDA graphs).
cudaError_t dflash_k_norm_rope_write_bf16_dptr(
    const __nv_bfloat16* k_in,        // [n_new, kv_row_stride]
    const __nv_bfloat16* v_in,        // [n_new, kv_row_stride]
    const __nv_bfloat16* k_norm_w,    // [128]
    const float* inv_freq,            // [64]
    const int32_t* d_ctx_start,       // [1] on device
    int cache_cap,
    __nv_bfloat16* k_cache,           // [Hkv, cache_cap, D]
    __nv_bfloat16* v_cache,           // [Hkv, cache_cap, D]
    int n_new,
    cudaStream_t stream,
    int kv_row_stride = kDraftKvDim);

cudaError_t dflash_blk_qk_norm_rope_bf16_dptr(
    const __nv_bfloat16* q_in,        // [T, 32, 128]
    const __nv_bfloat16* k_in,        // [T, k_row_stride]
    const __nv_bfloat16* q_norm_w,    // [128]
    const __nv_bfloat16* k_norm_w,    // [128]
    const float* inv_freq,            // [64]
    const int32_t* d_total_ctx,       // [1] on device
    __nv_bfloat16* q_out,             // [T, 32, 128]
    __nv_bfloat16* k_out,             // [T, 8, 128]
    int T,
    cudaStream_t stream,
    int k_row_stride = kDraftKvDim);

cudaError_t dflash_sdpa_noncausal_bf16_dptr(
    const __nv_bfloat16* q_blk,       // [T, Hq, D]
    const __nv_bfloat16* k_cache,     // [Hkv, cache_cap, D]
    const __nv_bfloat16* v_cache,     // [Hkv, cache_cap, D]
    const __nv_bfloat16* k_blk,       // [T, Hkv, D]
    const __nv_bfloat16* v_blk,       // [T, v_row_stride]
    const int32_t* d_total_ctx,       // [1] on device
    int cache_cap,
    int window_size,
    __nv_bfloat16* out,               // [T, Hq*D]
    int T,
    cudaStream_t stream,
    int v_row_stride = kDraftKvDim);

// Per-row top-k=16 over BF16 logits [M, V] (writes values [M, 16] float32 and indices [M, 16] int32).
// Eliminates copying [15, 202048] BF16 (6 MB) to CPU every draft step.
cudaError_t topk16_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    int stride_v,
    float* out_vals,
    int32_t* out_ids,
    cudaStream_t stream);

// Exact per-row top-k=64 over BF16 logits [M, V] (writes [M, 64] float32 values and int32 indices)
// for lossless speculative sampling (temperature / top_p / top_k).
cudaError_t topk64_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    int stride_v,
    float* out_vals,
    int32_t* out_ids,
    cudaStream_t stream);

}  // namespace glimmer::cuda
