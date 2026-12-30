#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace smiddy::cuda {

// General, runtime-parameterized BF16 / NVFP4 CUDA kernels for multi-architecture
// models (Gemma 4 31B, Qwen 3.8 27B, etc.) across sm_86, sm_89, and sm_120a.
// Glimmer 1.5's specialized ops_sm120.cu fast paths remain untouched.

// Computes y = x * rsqrt(mean(x^2) + eps) * w (or unscaled if both w_bf16 and w_f32 are null).
// Shape: x, y = [M, K] BF16. Works for any K >= 1.
cudaError_t generic_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_bf16,
    const float* w_f32,
    __nv_bfloat16* y,
    int M,
    int K,
    float eps,
    cudaStream_t stream);

// Embedding lookup from a BF16 table [vocab_size, hidden_size] with optional scale factor
// (e.g. sqrt(hidden_size) for Gemma 4, 1.0f otherwise). Out-of-range token ids clamp to 0.
cudaError_t generic_embed_bf16(
    const __nv_bfloat16* table,
    const int32_t* toks,
    __nv_bfloat16* out,
    int M,
    int vocab_size,
    int hidden_size,
    float embed_scale,
    cudaStream_t stream);

// Row-major BF16 linear via cuBLAS with FP32 accumulation:
//   y[M, N] = x[M, K] @ w[N, K]^T
// (Supports tied BF16 lm_head and BF16 attention projections on sm_86 / sm_89 / sm_120a.)
cudaError_t generic_bf16_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream);

// Exact GeGLU (gelu_pytorch_tanh(gate) * up) on [M, F] BF16 inputs -> [M, F] BF16 output.
cudaError_t generic_geglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream);

// Fused GeGLU directly quantized to raw ModelOpt NVFP4 activation layout (block-16 FP8 E4M3 + FP4 E2M1).
// `d_a_gs` holds `1.0f / input_scale` (matching marlin_w4a4_linear convention).
// Output: a_fp4 [M, F/2] U8, a_fp4_sc [M, F/16] U8 (E4M3). F must be divisible by 16.
cudaError_t generic_geglu_to_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const float* d_a_gs,
    uint8_t* a_fp4,
    uint8_t* a_fp4_sc,
    int M,
    int F,
    cudaStream_t stream);

// Applies optional Q/K RMSNorm (BF16 or FP32 weight), HF rotate_half RoPE using precomputed
// inv_freq[D/2] (tail zeros give proportional/partial RoPE with exact (j, j+D/2) pairing),
// optional unscaled RMSNorm on V (Gemma 4 v_norm), and optional k_eq_v (when k_eq_v is true
// and v_in is null, raw K prior to k_norm/RoPE is used as V).
// Writes q_out[M, Hq*D] and appends K/V into cache[cache_cap, Hkv*D].
// If ring_mode is true and window_size > 0, cache slot = (start_pos + m) % window_size.
cudaError_t generic_qk_norm_rope_kv_write(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_bf16,
    const float* q_norm_f32,
    const __nv_bfloat16* k_norm_bf16,
    const float* k_norm_f32,
    const float* inv_freq,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool apply_v_norm,
    bool k_eq_v,
    float eps,
    cudaStream_t stream);

// Online-softmax causal GQA SDPA for runtime D in {64, 128, 256, 512}, arbitrary scale
// (1.0f for Gemma 4, 1/sqrt(D) for standard/Qwen), and optional sliding window.
// Works for both M == 1 decode and M > 1 prefill.
cudaError_t generic_sdpa_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    cudaStream_t stream);

// Computes dst[i] = (residual[i] + sublayer[i]) * scale (where scale comes from host_scale
// unless d_scale != nullptr, which supports Gemma 4 per-layer learned layer_scalar).
cudaError_t generic_residual_add_scale_bf16(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* sublayer,
    __nv_bfloat16* dst,
    int64_t numel,
    float host_scale,
    const float* d_scale,
    cudaStream_t stream);

// In-place logit softcapping: logits[i] = softcap * tanhf(logits[i] / softcap).
cudaError_t generic_logit_softcap_f32(
    float* logits,
    int64_t numel,
    float softcap,
    cudaStream_t stream);

// Converts BF16 vector [numel] to FP32 vector [numel].
cudaError_t generic_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int64_t numel,
    cudaStream_t stream);

// Single-row argmax over FP32 logits [vocab_size] -> device int32 *out_id (lowest index on tie).
cudaError_t generic_argmax_f32(
    const float* logits,
    int vocab_size,
    int32_t* out_id,
    cudaStream_t stream);

}  // namespace smiddy::cuda
