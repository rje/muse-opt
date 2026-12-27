#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace glimmer::cuda {

// Target model architecture constants (Glimmer 1.5 30B).
constexpr int kTargetDim = 6656;
constexpr int kTargetFfnDim = 19968;
constexpr int kTargetLayers = 52;
constexpr int kTargetHeads = 32;
constexpr int kTargetKvHeads = 2;
constexpr int kTargetHeadDim = 128;
constexpr int kTargetQDim = kTargetHeads * kTargetHeadDim;       // 4096
constexpr int kTargetKvDim = kTargetKvHeads * kTargetHeadDim;    // 256
constexpr int kTargetQkvOut = kTargetQDim + 2 * kTargetKvDim + kTargetQDim;  // 8704
constexpr int kTargetVocab = 202048;
constexpr int kTargetVocabPadded = 202112;  // rounded up to multiple of 128 for Marlin W4A8
constexpr int kTargetWindow = 2048;
constexpr float kTargetNormEps = 1e-5f;
constexpr float kTargetPostNormEps = 1e-8f;
constexpr float kTargetRopeTheta = 500000.0f;
constexpr float kTargetQScale = 43.7840518911f / 11.313708498984761f;  // 43.7840518911 / sqrt(128)
constexpr float kTargetAttnScale = 1.0f / 11.313708498984761f;         // 1 / sqrt(128)
constexpr float kTargetOutputMult = 0.19611613513f;
constexpr float kTargetSoftcap = 20.0f;

// True for global NoPE layers (3, 7, 11, ..., 51), false for SWA+RoPE layers.
inline constexpr bool is_global_layer(int layer_idx) {
  return ((kTargetLayers - layer_idx - 1) % 4) == 0;
}

// Lookup token rows from raw torchao NVFP4 embed_tokens (qdata [V, K/2], scale [V, K/16], w_pts [1]),
// apply scaleless RMSNorm(eps=1e-5), output BF16 [M, K].
cudaError_t embed_nvfp4_gather_rmsnorm(
    const int32_t* token_ids,
    const uint8_t* embed_qdata,
    const uint8_t* embed_scale,
    const float* embed_w_pts_opt,
    __nv_bfloat16* out_bf16,
    int M,
    int K,
    float eps,
    cudaStream_t stream);

// Fused post_norm(x, fp32_weight, eps) + residual -> residual (BF16 in-place or out).
cudaError_t post_norm_res_add_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* weight_fp32,
    __nv_bfloat16* residual_out,
    int M,
    int K,
    float eps,
    cudaStream_t stream);

// Processes fused QKV+OG [M, 8704]:
//   - Q [M, Hq=32, D=128]: scaleless RMSNorm -> q_scale (FP32) -> BF16 -> optional interleaved RoPE -> q_out [M, Hq, D]
//   - K [M, Hkv=2, D=128]: scaleless RMSNorm -> optional interleaved RoPE -> written to k_cache [Hkv, cap, D]
//   - V [M, Hkv=2, D=128]: copied directly to v_cache [Hkv, cap, D]
// When `is_ring` is true, cache index is `pos % cache_cap`.
cudaError_t qk_norm_rope_kv_write_bf16(
    const __nv_bfloat16* qkv_out,     // [M, 8704] (Q|K|V|OG)
    const int32_t* positions,         // [M]
    const float* inv_freq_opt,        // [D/2] (required if use_rope)
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* q_out,             // [M, Hq, D]
    __nv_bfloat16* k_cache,           // [Hkv, cache_cap, D]
    __nv_bfloat16* v_cache,           // [Hkv, cache_cap, D]
    int M,
    cudaStream_t stream);

// Phase 0 dense causal GQA SDPA (BF16 KV cache, ring or flat, Hq=32, Hkv=2, D=128)
// fused with sigmoid(OG) * attn_out -> out [M, 4096].
cudaError_t sdpa_dense_og_bf16(
    const __nv_bfloat16* q,           // [M, Hq, D]
    const __nv_bfloat16* qkv_out,     // [M, 8704] (OG starts at offset 4608)
    const __nv_bfloat16* k_cache,     // [Hkv, cache_cap, D]
    const __nv_bfloat16* v_cache,     // [Hkv, cache_cap, D]
    const int32_t* positions,         // [M]
    bool is_ring,
    int cache_cap,
    int window_size,                  // 0 = global causal, >0 = sliding window
    __nv_bfloat16* out,               // [M, 4096]
    int M,
    cudaStream_t stream);

// Softcap + greedy argmax over logits [1, V] (writes argmax token id to device int32).
cudaError_t softcap_argmax_bf16(
    const __nv_bfloat16* logits,      // [1, V]
    int V,
    float mult,
    float cap,
    int32_t* out_token_id,
    cudaStream_t stream);

}  // namespace glimmer::cuda
