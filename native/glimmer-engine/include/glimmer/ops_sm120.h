#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

// Block-16 NVFP4 KV cache (144 B/tok-head: K+V 64 B e2m1x2 + 8 B ue4m3 scale each).
// Pass `k_s_cache == nullptr` for K8V4 mode (200 B/tok-head: K is [Hkv, cache_cap, 128]
// unscaled 16x FP8 e4m3fn; V stays NVFP4).
// Writes Q [M, Hq, D] (BF16, RMSNorm + q_scale + optional RoPE), K/V into caches.
cudaError_t qk_norm_rope_kv_write_nvfp4(
    const __nv_bfloat16* qkv_out,     // [M, 8704]
    const int32_t* positions,         // [M]
    const float* inv_freq_opt,        // [D/2] (required if use_rope)
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* q_out,             // [M, Hq, D]
    uint8_t* k_q_cache,               // [Hkv, cache_cap, 64] (NVFP4) or [Hkv, cache_cap, 128] (K8V4)
    uint8_t* k_s_cache,               // [Hkv, cache_cap, 8] (NVFP4) or nullptr (K8V4)
    uint8_t* v_q_cache,               // [Hkv, cache_cap, 64]
    uint8_t* v_s_cache,               // [Hkv, cache_cap, 8]
    int M,
    cudaStream_t stream,
    int kv_slot_base = -1,
    const int32_t* d_kv_slot_base = nullptr);

// Split-KV FlashDecoding GQA SDPA over NVFP4 KV cache fused with sigmoid(OG).
// Automatically uses single-pass kernel for span <= 1024 and Split-KV (M_TILE=8 reuse)
// for long contexts (up to 256K+). Caller provides workspace for max_splits=32:
//   tmp_acc: float [M, Hq, max_splits, D] (for M=16: 32 * 16 * 32 * 128 * 4 = 8 MB)
//   tmp_ml:  float [M, Hq, max_splits, 2] (m_i, l_i per split)
cudaError_t sdpa_og_nvfp4(
    const __nv_bfloat16* q,           // [M, Hq, D]
    const __nv_bfloat16* qkv_out,     // [M, 8704]
    const uint8_t* k_q_cache,         // [Hkv, cache_cap, 64] (NVFP4) or [Hkv, cache_cap, 128] (K8V4)
    const uint8_t* k_s_cache,         // [Hkv, cache_cap, 8] (NVFP4) or nullptr (K8V4)
    const uint8_t* v_q_cache,         // [Hkv, cache_cap, 64]
    const uint8_t* v_s_cache,         // [Hkv, cache_cap, 8]
    const int32_t* positions,         // [M]
    bool is_ring,
    int cache_cap,
    int window_size,                  // 0 = global causal, >0 = sliding window
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,                   // scratch when span > 1024
    float* tmp_ml,                    // scratch when span > 1024
    __nv_bfloat16* out,               // [M, 4096]
    int M,
    cudaStream_t stream,
    bool out_f16 = false);

// Fused post_norm(x, post_w, post_eps) + residual_in -> residual_out (+ optional strided tap copy),
// followed by RMSNorm(residual_out, next_w, next_eps) + rowwise FP8 quant.
// Specialized fast path for K=6656 keeps the entire row in registers (zero dynamic smem).
cudaError_t post_norm_res_add_rmsnorm_to_fp8_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* post_weight_fp32,
    const float* next_weight_fp32,
    __nv_bfloat16* residual_out,
    __nv_bfloat16* tap_out_opt,
    int tap_stride_elems,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    float post_eps,
    float next_eps,
    cudaStream_t stream);

// Fused post_norm(x, post_w, post_eps) + residual_in -> residual_out,
// followed by RMSNorm(residual_out, next_w, next_eps) + block-16 NVFP4 quant.
cudaError_t post_norm_res_add_rmsnorm_to_nvfp4_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* post_weight_fp32,
    const float* next_weight_fp32,
    __nv_bfloat16* residual_out,
    const float* act_gs_ptr,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    float post_eps,
    float next_eps,
    cudaStream_t stream);

// Block-16 NVFP4 activation quantization (BF16 [M, K] -> E2M1 [M, K/2] + UE4M3 [M, K/16]).
cudaError_t quant_bf16_to_nvfp4(
    const __nv_bfloat16* x,
    const float* act_gs_ptr,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// TidalDecode-3L sparse global attention support (block_size = 64 tokens).
// Anchor layers ({3, 19, 35}) run dense Split-KV while recording max block scores
// into `block_scores` [Hkv=2, max_blocks]. `tidal_select_blocks` picks sink + local + top-K
// blocks per KV head. Follower global layers attend ONLY to the selected blocks!
inline constexpr bool is_tidal_anchor_layer(int layer_idx) {
  return layer_idx == 3 || layer_idx == 19 || layer_idx == 35;
}

cudaError_t tidal_clear_scores(
    float* block_scores,
    int total_entries,
    cudaStream_t stream);

cudaError_t tidal_select_blocks(
    const float* block_scores,    // [Hkv=2, max_blocks]
    int n_blocks,
    int max_blocks,
    int sink_blocks,
    int local_blocks,
    int topk_blocks,
    int32_t* sel_blocks,          // [Hkv=2, max_sel]
    int32_t* sel_counts,          // [Hkv=2]
    int max_sel,
    cudaStream_t stream,
    const int32_t* d_n_blocks = nullptr);

cudaError_t sdpa_og_nvfp4_tidal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    int cache_cap,
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,
    float* tmp_ml,
    // Anchor mode: block_scores_out != nullptr, sel_blocks == nullptr
    // Follower mode: block_scores_out == nullptr, sel_blocks != nullptr
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    bool out_f16 = false);

// Fast K-only stride-4 BF16 Tensor-Core pre-scorer for M >= 128 global prefill anchors (pos > 32K).
// Reads K only once per 4 blocks (zero V loads, zero exp2f, zero atomics) into `block_scores_out`.
cudaError_t tidal_prescore_nvfp4_stride4(
    const __nv_bfloat16* q,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    int cache_cap,
    int n_score_blks,
    float* block_scores_out,
    int max_blocks,
    int M,
    cudaStream_t stream);

// Tensor-Core TidalPrefill-3L for M > 16 global layers: anchor layers attend densely
// while recording per-block-64 max scores; follower layers attend only to `sel_blocks`.
cudaError_t sdpa_prefill_og_nvfp4_tidal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    int cache_cap,
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    bool out_f16 = false);

// Tree-verify (M <= 64) Split-KV FlashDecoding GQA SDPA over NVFP4 KV cache.
// Prefix keys [st_pos, tree_base_pos - 1] attend normally; tree keys [tree_base_pos, tree_base_pos + M - 1]
// obey `tree_mask[row]` (bit j set iff node j is an ancestor of row, inclusive).
// Works seamlessly for both dense and TidalDecode-3L anchor/follower layers.
cudaError_t sdpa_og_nvfp4_tree(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    const uint64_t* tree_mask,
    int tree_base_pos,
    bool is_ring,
    int cache_cap,
    int window_size,
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,
    float* tmp_ml,
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    const int32_t* d_tree_base_pos = nullptr,
    bool out_f16 = false);

struct KvCompactLayerDesc {
  uint8_t* kq;   // [Hkv, cache_cap, 64] (NVFP4) or [Hkv, cache_cap, 128] (K8V4)
  uint8_t* ks;   // [Hkv, cache_cap, 8] (NVFP4) or nullptr (K8V4)
  uint8_t* vq;
  uint8_t* vs;
  int32_t cache_cap;
  int32_t is_ring;
};

// Compacts winning tree path KV rows in-place across all 52 target layers in a single launch.
// Caller guarantees `win_nodes[k] >= k` for all k in [0, n_win).
cudaError_t compact_kv_nvfp4_all_layers(
    const KvCompactLayerDesc* d_layers,
    int n_layers,
    int dst_base,
    const int32_t* d_win_nodes,
    int n_win,
    cudaStream_t stream);

// Compacts winning tree path rows in `tapped` [M, 5*kTargetDim] in-place.
cudaError_t compact_rows_bf16_inplace(
    __nv_bfloat16* buf,
    int row_elems,
    const int32_t* d_win_nodes,
    int n_win,
    cudaStream_t stream);

// Fast vectorized greedy argmax over logits [M, V] (row stride stride_v).
cudaError_t argmax_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    int stride_v,
    int32_t* out_ids,
    cudaStream_t stream);

// Single-launch exact greedy argmax across split (hi, lo) logits mapped back via `d_perm`.
cudaError_t argmax_bf16_pair_mapped(
    const __nv_bfloat16* logits_hi,
    int V_hi,
    int stride_hi,
    const __nv_bfloat16* logits_lo,
    int V_lo,
    int stride_lo,
    const int32_t* d_perm,
    int M,
    int32_t* out_ids,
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
