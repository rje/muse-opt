#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

// Sprint 9: Fused x_inout += res; y_norm = rmsnorm(x_inout, w, eps).
// Writes BF16-rounded sum back to x_inout before normalizing so output matches sequential ops.
cudaError_t generic_residual_add_rmsnorm_bf16(
    __nv_bfloat16* x_inout,
    const __nv_bfloat16* res,
    const __nv_bfloat16* w_bf16,
    const float* w_f32,
    __nv_bfloat16* y_norm,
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

// Row-major BF16 linear with FP32 accumulation (zero libcublas dependency):
//   y[M, N] = x[M, K] @ w[N, K]^T
// (Supports tied BF16 lm_head and BF16 attention projections on sm_86 / sm_89 / sm_120a.)
cudaError_t generic_bf16_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const __nv_bfloat16* extra_w = nullptr,
    __nv_bfloat16* extra_y = nullptr);

// Lightweight Q-only RMSNorm + RoPE (no K/V or KV write) for KV-sharing assistant layers.
// Computes max_i |x[i]| and updates *d_amax via atomicMax (caller zeros d_amax once before stripes).
cudaError_t generic_absmax_bf16(
    const __nv_bfloat16* x,
    int64_t numel,
    float* d_amax,
    cudaStream_t stream);

// Quantizes BF16 [rows, K] into ModelOpt raw NVFP4 (q [rows, K/2], UE4M3 scale [rows, K/16])
// using a shared per-tensor scale w_pts = amax / (6.0f * 448.0f). Requires (K % 16) == 0.
cudaError_t generic_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* w_bf16,
    float w_pts,
    uint8_t* out_q,
    uint8_t* out_s,
    int rows,
    int K,
    cudaStream_t stream);

cudaError_t generic_q_norm_rope_bf16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* q_norm_bf16,
    const float* inv_freq,
    __nv_bfloat16* q_out,
    int M,
    int Hq,
    int D,
    int start_pos,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// K-only RMSNorm + HF rotate_half RoPE + V copy into BF16 ring/linear KV cache (DFlash context ingest).
cudaError_t generic_kv_norm_rope_write_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* k_norm_bf16,
    const float* inv_freq,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int M,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    bool ring_mode,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// DFlash dual-source SDPA: attends over committed context KV [0..ctx_len-1] (sliding/ring optional)
// concatenated with current block noise KV [0..M-1] (causal or bidirectional within block).
cudaError_t generic_dflash_sdpa_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_ctx,
    const __nv_bfloat16* v_ctx,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int ctx_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Symmetric per-row INT8 linear (for compact tied lm_head and INT8 assistant projections):
//   y[m, n] = (sum_k x[m, k] * float(w[n, k])) * row_scale[n]
// Supports vectorized M=1..9 multi-row/batch paths and scalar fallback for larger M.
cudaError_t generic_i8_gemv_bf16(
    const __nv_bfloat16* x,
    const int8_t* w,
    const float* row_scale,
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

// Exact SwiGLU (silu(gate) * up) on [M, F] BF16 inputs -> [M, F] BF16 output.
cudaError_t generic_swiglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream);

// Exact SwiGLU on concatenated [M, 2*F] BF16 input (gate=[0..F), up=[F..2*F)) -> [M, F].
cudaError_t generic_swiglu_concat_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream);

// Fused SwiGLU on concatenated [M, 2*F] BF16 input -> raw ModelOpt NVFP4 (block-16 E4M3 + E2M1).
// Bit-exact with generic_swiglu_concat_bf16 followed by quant_bf16_to_nvfp4 (rounds through BF16).
// Requires (F % 16) == 0 and 16B-aligned gate_up.
cudaError_t generic_swiglu_concat_to_nvfp4(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int F,
    cudaStream_t stream);

// Fused GeGLU on concatenated [M, 2*F] BF16 input -> raw ModelOpt NVFP4 (block-16 E4M3 + E2M1).
// Requires (F % 16) == 0 and 16B-aligned gate_up.
cudaError_t generic_geglu_concat_to_nvfp4(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int F,
    cudaStream_t stream);

// Exact GeGLU on concatenated [M, 2*F] BF16 input (gate=[0..F), up=[F..2*F)) -> [M, F].
cudaError_t generic_geglu_concat_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream);

// Reduce top_k expert outputs: out[m, h] = sum_{k=0..top_k-1} topk_weights[m, k] * exp_out[(m*top_k + k) * H + h]
// + (shared_out ? (shared_gate ? sigmoid(shared_gate[m]) : 1.0f) * shared_out[m, h] : 0.0f).
cudaError_t generic_moe_reduce_weighted_bf16(
    const __nv_bfloat16* exp_out,
    const float* topk_weights,
    __nv_bfloat16* out,
    int top_k,
    int H,
    cudaStream_t stream,
    int M = 1,
    const __nv_bfloat16* shared_out = nullptr,
    const __nv_bfloat16* shared_gate = nullptr,
    const int32_t* topk_ids = nullptr,
    int ep_begin = 0,
    int ep_end = -1);

// Split concatenated [M, q_dim + 2*kv_dim] BF16 QKV buffer into contiguous q, k, v buffers.
cudaError_t generic_split_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    int M,
    int q_dim,
    int kv_dim,
    cudaStream_t stream);

// In-place row-broadcast BF16 bias add: y[m, n] += bias[n].
cudaError_t generic_add_bias_bf16(
    __nv_bfloat16* y,
    const __nv_bfloat16* bias,
    int M,
    int N,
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
// Writes ring slot modulo cache_cap so cache_cap = window_size + slack enables lossless rollback.
// If norm_1plus is true, Q/K RMSNorm multiplies by (1.0f + w) instead of w.
// If 0 < rotary_dim < D, applies HF rotate_half RoPE on [:rotary_dim] pairing (j, j + rotary_dim/2).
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    bool norm_1plus = false,
    int rotary_dim = 0);

// Pre-allocates persistent Split-KV scratch buffers on the current device so
// subsequent CUDA graph captures never invoke cudaMalloc.
cudaError_t init_generic_sdpa_scratch(
    int max_m,
    int max_hq,
    int max_head_dim,
    cudaStream_t stream);

// Online-softmax causal GQA SDPA for runtime D in {64, 128, 256, 512}, arbitrary scale
// (1.0f for Gemma 4, 1/sqrt(D) for standard/Qwen), and optional sliding window.
// Uses BF16-MMA FlashAttention for prefill (M >= 16) and GQA-shared Split-KV
// FlashDecoding for long-context decode (M <= 9).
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    int max_seq_hint = 0);

// Symmetric per-(token, head) INT8 KV cache write (50% VRAM & bandwidth vs BF16 KV).
// Scale layout: [cache_cap, Hkv] float32. Q remains BF16.
cudaError_t generic_qk_norm_rope_kv_write_i8(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_bf16,
    const float* q_norm_f32,
    const __nv_bfloat16* k_norm_bf16,
    const float* k_norm_f32,
    const float* inv_freq,
    __nv_bfloat16* q_out,
    int8_t* k_cache,
    int8_t* v_cache,
    float* k_scale,
    float* v_scale,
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    bool norm_1plus = false,
    int rotary_dim = 0);

// Online-softmax causal GQA SDPA reading symmetric per-(token, head) INT8 KV caches.
cudaError_t generic_sdpa_i8(
    const __nv_bfloat16* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scale,
    const float* v_scale,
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    int max_seq_hint = 0);

// Symmetric group-32 offset-8 INT4 [-7,+7] KV cache write with FP16 scales (raw uint16_t bits).
// k_cache/v_cache: [cache_cap, Hkv, D/2] U8; k_scale/v_scale: [cache_cap, Hkv, D/32] U16 (half).
cudaError_t generic_qk_norm_rope_kv_write_q4(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_bf16,
    const float* q_norm_f32,
    const __nv_bfloat16* k_norm_bf16,
    const float* k_norm_f32,
    const float* inv_freq,
    __nv_bfloat16* q_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint16_t* k_scale,
    uint16_t* v_scale,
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    bool norm_1plus = false,
    int rotary_dim = 0,
    const float* k_key_mean = nullptr,
    float* k_mu_accum = nullptr);

// Online-softmax causal GQA SDPA reading symmetric group-32 INT4 KV caches.
cudaError_t generic_sdpa_q4(
    const __nv_bfloat16* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint16_t* k_scale,
    const uint16_t* v_scale,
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
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr,
    int max_seq_hint = 0,
    const float* k_key_mean = nullptr,
    const float* inv_freq = nullptr,
    int rotary_dim = 0);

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

// Single-row argmax directly over BF16 logits [vocab_size] -> device int32 *out_id (lowest index on tie).
cudaError_t generic_argmax_bf16(
    const __nv_bfloat16* logits,
    int vocab_size,
    int32_t* out_id,
    cudaStream_t stream);

// Batched multi-block vectorized argmax over BF16 logits [M, vocab_size] -> out_ids [M] (lowest index on tie).
cudaError_t generic_argmax_rows_bf16(
    const __nv_bfloat16* logits,
    int M,
    int vocab_size,
    int32_t* out_ids,
    cudaStream_t stream);

// MoE router softmax + exact top-k selection (supports E <= 1024, deterministic lower-id tie-break).
// router_logits: [M, E] BF16 -> topk_ids: [M, top_k] I32, topk_weights: [M, top_k] F32.
// Optional host_topk_ids / host_topk_weights are mapped-host device aliases for zero-copy D2H.
cudaError_t generic_moe_router_topk_bf16(
    const __nv_bfloat16* router_logits,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    cudaStream_t stream,
    int32_t* host_topk_ids = nullptr,
    float* host_topk_weights = nullptr);

// Gather rows dst[r, :] = src[row_ids[r], :] for r in [0, n_rows).
cudaError_t generic_gather_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* row_ids,
    __nv_bfloat16* dst,
    int n_rows,
    int K,
    cudaStream_t stream);

// Scatter-add weighted rows dst[row_ids[r], k] += weights[r] * src[r, k] (distinct row_ids per call).
cudaError_t generic_scatter_weighted_add_bf16(
    const __nv_bfloat16* src,
    const int32_t* row_ids,
    const float* weights,
    __nv_bfloat16* dst,
    int n_rows,
    int K,
    cudaStream_t stream);

// Single-row weighted accumulate for MoE M=1 decode fast path:
// if overwrite: dst[k] = weight * src[k]; else: dst[k] += weight * src[k].
cudaError_t generic_weighted_add_bf16(
    const __nv_bfloat16* src,
    float weight,
    __nv_bfloat16* dst,
    int K,
    bool overwrite,
    cudaStream_t stream);

// ==================== Qwen4 Hybrid MoE Primitives ====================

// Grouped RMSNorm with optional (1 + w) scaling:
//   x, y: [M, total_dim] BF16, w: [total_dim] BF16 (may be nullptr), group_size divides total_dim.
cudaError_t generic_group_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y,
    int M,
    int total_dim,
    int group_size,
    float eps,
    bool norm_1plus,
    cudaStream_t stream);

// Hyper-connection init: repeats each row of x [M, H] hc_count times into x_hc [M, hc_count * H].
cudaError_t generic_hc_init_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* x_hc,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream);

// Elementwise y[i] = silu(x[i] / div_val).
cudaError_t generic_hc_silu_div_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int64_t numel,
    float div_val,
    cudaStream_t stream);

// Hyper-connection input mix reduction:
//   out[m, h] = mean_{c=0..hc_count-1}(sigmoid(mix_up[m, c, h]) * h_norm[m, c, h]).
cudaError_t generic_hc_mix_reduce_bf16(
    const __nv_bfloat16* mix_up,
    const __nv_bfloat16* h_norm,
    __nv_bfloat16* out,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream);

// Hyper-connection residual injection (in-place on x_hc):
//   w_c = 2.0f * sigmoid(inj_logits[m, c] / hc_count);
//   x_hc[m, c, h] += sub_out[m, h] * w_c.
cudaError_t generic_hc_inject_bf16(
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream);

// Causal depthwise Conv1D with optional dilation & SiLU activation (shared by GatedDeltaNet & PLE).
// x, y: [M, C] BF16; w: [C, K_conv] BF16; conv_state: [(K_conv-1)*dilation, C] BF16 (updated in-place when update_state=true).
cudaError_t generic_causal_conv1d_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* y,
    int M,
    int C,
    int K_conv,
    int dilation,
    bool apply_silu,
    cudaStream_t stream,
    bool update_state = true);

// Advances causal Conv1D state with the last state_len rows of [conv_state; x] without recomputing output.
cudaError_t generic_causal_conv1d_state_update_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* conv_state,
    int M,
    int C,
    int state_len,
    cudaStream_t stream);

// GatedDeltaNet exact FP32 recurrent rule (L2-norm Q/K + scaling + decay + delta update).
// qkv: [M, 2*n_k*dk + n_v*dv] BF16, a/b: [M, n_v] BF16, A_log/dt_bias: [n_v] F32,
// S_state: [n_v, dk, dv] F32 (updated in-place when update_state=true), out: [M, n_v * dv] BF16 (may be nullptr).
cudaError_t generic_gated_delta_rule_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const float* A_log,
    const float* dt_bias,
    float* S_state,
    __nv_bfloat16* out,
    int M,
    int n_k_heads,
    int n_v_heads,
    int dk,
    int dv,
    cudaStream_t stream,
    float* chunk_scratch = nullptr,
    bool update_state = true,
    int ab_stride = 0);

// DFlash2 grouped dynamic 2-tap depthwise convolution across a draft block (runtime H & group_size).
// out must NOT alias x because row m reads x[m - 1].
cudaError_t generic_dflash_grouped_conv_apply_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* coeff,
    int side,
    __nv_bfloat16* out,
    int M,
    int H,
    int group_size,
    cudaStream_t stream);

// Fused DFlash Q RMSNorm+RoPE, K RMSNorm+RoPE (from concatenated [M, 2*Hkv*D] KV), and V copy.
cudaError_t generic_dflash_qkv_norm_rope_bf16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* kv_cat,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    const float* inv_freq,
    __nv_bfloat16* q_rope_out,
    __nv_bfloat16* k_rope_out,
    __nv_bfloat16* v_out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Fused DFlash2 post-conv(side=1) + residual add into x_inout + optional RMSNorm into norm_out_opt.
cudaError_t generic_dflash_conv_res_norm_bf16(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* coeff,
    __nv_bfloat16* x_inout,
    const __nv_bfloat16* norm_w_opt,
    __nv_bfloat16* norm_out_opt,
    int M,
    int H,
    int group_size,
    float eps,
    cudaStream_t stream);

// Exact single-pass per-row top-K selection over BF16 logits [M, V] (1 <= K <= 32, descending,
// deterministic lower-index tie-break). Multiplies returned FP32 values by `scale`.
cudaError_t generic_topk_rows_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    int K,
    float* out_vals,
    int32_t* out_ids,
    float scale,
    cudaStream_t stream);

// Gated RMSNorm (plain w, NOT 1+w): y = rmsnorm(x) * w * (use_sigmoid ? sigmoid(z) : silu(z)).
cudaError_t generic_rmsnorm_gated_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* z,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int rows,
    int D,
    float eps,
    bool use_sigmoid,
    cudaStream_t stream);

// Split interleaved [M, Hq, 2*D] into q_out [M, Hq, D] and gate_out [M, Hq, D].
cudaError_t generic_split_q_gate_bf16(
    const __nv_bfloat16* qg,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    int M,
    int Hq,
    int D,
    cudaStream_t stream);

// Elementwise out[i] = x[i] * sigmoid(gate[i]).
cudaError_t generic_apply_sigmoid_gate_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int64_t numel,
    cudaStream_t stream);

// Shared expert scalar gate add: mlp_out[m, h] += sigmoid(gate_logit[m]) * shared_out[m, h].
cudaError_t generic_sigmoid_scalar_gate_add_bf16(
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* gate_logit,
    __nv_bfloat16* mlp_out,
    int M,
    int H,
    cudaStream_t stream);

// PLE gating:
//   g[m, c] = sum_h(key_normed[m, c, h] * query_normed[m, c, h]) / sqrt(H)
//   gs = copysign(sqrt(max(|g|, 1e-6)), g)
//   out[m, c, h] = sigmoid(gs) * value[m, h]
cudaError_t generic_ple_gate_bf16(
    const __nv_bfloat16* key_normed,
    const __nv_bfloat16* query_normed,
    const __nv_bfloat16* value,
    __nv_bfloat16* gated_val_out,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream);

// QSA Indexer key compression: appends raw k_idx [M, D_idx] into tail [compress_ratio, D_idx],
// flushes complete groups via mean -> RMSNorm(1+w) -> partial RoPE (at group start pos = g * ratio)
// into idx_k_cache [max_groups, D_idx].
cudaError_t generic_qsa_update_keys_bf16(
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* k_norm_w,
    const float* inv_freq,
    __nv_bfloat16* idx_k_tail,
    __nv_bfloat16* idx_k_cache,
    int M,
    int start_pos,
    int D_idx,
    int rotary_dim,
    int compress_ratio,
    int max_groups,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// QSA Indexer scoring + exact top-k group selection per token.
// q_idx: [M, n_q_heads, D_idx] BF16 (raw, before q_layernorm & partial RoPE).
// d_scores: [M, max_groups] FP32 scratch; d_sel_groups: [M, group_budget] int32 output (-1 padded).
cudaError_t generic_qsa_score_and_topk_bf16(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* idx_k_cache,
    const float* inv_freq,
    float* d_scores,
    int32_t* d_sel_groups,
    int M,
    int start_pos,
    int n_q_heads,
    int D_idx,
    int rotary_dim,
    int compress_ratio,
    int group_budget,
    int max_groups,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Sparse GQA SDPA attending over selected compressed groups + unfinished tail tokens (BF16 KV).
cudaError_t generic_sdpa_sparse_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Sparse GQA SDPA attending over selected compressed groups + unfinished tail tokens (INT8 KV).
cudaError_t generic_sdpa_sparse_i8(
    const __nv_bfloat16* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scale,
    const float* v_scale,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Sparse GQA SDPA attending over selected compressed groups + unfinished tail tokens (Q4 KV).
cudaError_t generic_sdpa_sparse_q4(
    const __nv_bfloat16* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint16_t* k_scale,
    const uint16_t* v_scale,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// Deterministic segmented weighted accumulation for grouped MoE prefill:
// Each group g reads {dst_m, src_off, cnt} from d_red_meta[g*3..+2] and adds
// sum_{j=0..cnt-1} d_red_w[src_off + j] * src_exp_out[d_red_src[src_off + j]]
// into dst_mlp_out[dst_m] in FP32 (zero atomics).
cudaError_t generic_moe_segmented_add_bf16(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    __nv_bfloat16* dst_mlp_out,
    int n_groups,
    int H,
    cudaStream_t stream);

// Sprint 6M: Zero-atomic GPU Warm Pool expert counting, inverse scatter & range gather-add.
cudaError_t generic_wp_count_experts(
    const int32_t* d_topk_ids,
    int32_t* d_exp_cnt,
    int n_assign,
    int E,
    cudaStream_t stream);

cudaError_t generic_wp_scatter_assigns_inv(
    const int32_t* d_topk_ids,
    int32_t* d_exp_off,
    int32_t* d_exp_row_ids,
    int32_t* d_tok_slots,
    int n_assign,
    int tk,
    cudaStream_t stream);

cudaError_t generic_moe_range_gather_add_bf16(
    const __nv_bfloat16* exp_out,
    const int32_t* d_tok_slots,
    const float* d_topk_weights,
    __nv_bfloat16* mlp_out,
    int M,
    int tk,
    int H,
    int b_begin,
    int batch_n,
    cudaStream_t stream);

cudaError_t generic_moe_segmented_add_f32(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    float* dst_mlp_out_f32,
    int n_groups,
    int H,
    cudaStream_t stream);

cudaError_t generic_moe_range_gather_add_f32(
    const __nv_bfloat16* exp_out,
    const int32_t* d_tok_slots,
    const float* d_topk_weights,
    float* mlp_out_f32,
    int M,
    int tk,
    int H,
    int b_begin,
    int batch_n,
    cudaStream_t stream);

cudaError_t generic_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    size_t n_elems,
    cudaStream_t stream);

cudaError_t generic_moe_segmented_add_f64(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    double* dst_mlp_out_f64,
    int n_groups,
    int H,
    cudaStream_t stream);

cudaError_t generic_moe_range_gather_add_f64(
    const __nv_bfloat16* exp_out,
    const int32_t* d_tok_slots,
    const float* d_topk_weights,
    double* mlp_out_f64,
    int M,
    int tk,
    int H,
    int b_begin,
    int batch_n,
    cudaStream_t stream);

cudaError_t generic_f64_to_bf16(
    const double* src,
    __nv_bfloat16* dst,
    size_t n_elems,
    cudaStream_t stream);

// Fused grouped resident NVFP4 MoE projection (M_MAX=16 or 32 tiles, 1 launch for all experts).
// Each tile z in [0, n_tiles) reads {e, pos_start, row_count} from d_tile_meta[z*3..+2].
// If d_in_rows != nullptr, input rows are gathered via d_in_rows[pos_start + r].
// If d_out_rows != nullptr, output rows are scattered directly to d_out_rows[pos_start + r].
// Works on sm_86, sm_89, and sm_120a. Requires (N % 64) == 0 && (K % 64) == 0.
cudaError_t generic_marlin_w4a16_moe_grouped_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_tile_meta,
    int n_tiles,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows,
    __nv_bfloat16* c_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int tile_m = 16,
    const int32_t* d_tile_exp_ids = nullptr,
    bool force_fp32acc = false,
    const int32_t* d_n_tiles_opt = nullptr,
    const uint4* b_host_all = nullptr,
    const uint4* s_host_all = nullptr,
    size_t host_b_stride_u4 = 0,
    size_t host_s_stride_u4 = 0);

// Native sm_120a W4A4 (mxf4nvf4 m16n8k64) grouped MoE projection.
// Requires cc == 120 (returns cudaErrorNotSupported on earlier arches),
// (N % 64) == 0, (K % 64) == 0, tile_m in {16, 32, 64} ((N % 128) == 0 for tile_m == 64).
cudaError_t generic_marlin_w4a4_moe_grouped_nvfp4(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_tile_meta,
    int n_tiles,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows,
    __nv_bfloat16* c_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int tile_m = 32,
    const int32_t* d_tile_exp_ids = nullptr);

// Native sm_120a W4A4 (mxf4nvf4 m16n8k64) per-slot MoE decode projection (blockIdx.z = slot).
// Requires cc == 120 (returns cudaErrorNotSupported on earlier arches), (N % 64) == 0, (K % 64) == 0.
cudaError_t generic_marlin_w4a4_moe_decode_nvfp4(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_exp_ids,
    int n_slots,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    __nv_bfloat16* c_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int in_div = 1,
    const int32_t* d_cache_slots = nullptr,
    const int32_t* d_in_rows = nullptr,
    const int32_t* d_out_rows = nullptr);

// Dual-mode W4A16 BF16 compute reading MarlinMode::W4A4-packed B_pack/S_pack directly
// (zero repacking, zero extra VRAM/RAM, exact BF16 activations for decode/verify).
// Works on sm_86, sm_89, and sm_120a. Requires (N % 64) == 0 && (K % 64) == 0.
cudaError_t generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_tile_meta,
    int n_tiles,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows,
    __nv_bfloat16* c_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int tile_m = 16,
    const int32_t* d_tile_exp_ids = nullptr,
    bool force_fp32acc = false,
    const int32_t* d_n_tiles_opt = nullptr,
    const uint4* b_host_all = nullptr,
    const uint4* s_host_all = nullptr,
    size_t host_b_stride_u4 = 0,
    size_t host_s_stride_u4 = 0);

cudaError_t generic_marlin_w4a4b_w4a16_moe_decode_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_exp_ids,
    int n_slots,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    __nv_bfloat16* c_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int in_div = 1,
    const int32_t* d_cache_slots = nullptr,
    const int32_t* d_in_rows = nullptr,
    const int32_t* d_out_rows = nullptr);

cudaError_t generic_marlin_w4a4b_w4a16_linear_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    __nv_bfloat16* c_out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// Single-pass row-wise split: src [M, dim_a + dim_b] -> dst_a [M, dim_a], dst_b [M, dim_b].
cudaError_t generic_split_2d_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst_a,
    __nv_bfloat16* dst_b,
    int M,
    int dim_a,
    int dim_b,
    cudaStream_t stream);

// Fused HyperConnection Group RMSNorm(1+w) + optional NVFP4 activation quant + optional small-N block_inject.
// Fast path specialized for hc_count == 4 && (H % 64) == 0 && H <= 4096 && inject_n <= 8.
cudaError_t generic_hc_norm_quant_inject_bf16(
    const __nv_bfloat16* x_hc,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* inject_w_opt,
    __nv_bfloat16* norm_out,
    uint8_t* out_fp4_opt,
    uint8_t* out_sc_opt,
    __nv_bfloat16* inject_out_opt,
    int M,
    int hc_count,
    int H,
    int inject_n,
    float eps,
    cudaStream_t stream,
    float* inv_rms_out_opt = nullptr);

// Fused previous-sublayer HC inject (in-place on x_hc) + Group RMSNorm(1+w) +
// optional NVFP4 activation quant + optional small-N block_inject.
// Safe to alias prev_inj_logits == inject_out_opt (prev_inj_logits is read before barrier).
cudaError_t generic_hc_inject_norm_quant_bf16(
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* prev_sub_out,
    const __nv_bfloat16* prev_inj_logits,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* inject_w_opt,
    __nv_bfloat16* norm_out,
    uint8_t* out_fp4_opt,
    uint8_t* out_sc_opt,
    __nv_bfloat16* inject_out_opt,
    int M,
    int hc_count,
    int H,
    int inject_n,
    float eps,
    cudaStream_t stream,
    float* inv_rms_out_opt = nullptr);

// Fused SiLU(x / div_val) -> NVFP4 activation quant (block-16 ue4m3 scale, e2m1 codes).
cudaError_t generic_hc_silu_div_to_nvfp4(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    float div_val,
    cudaStream_t stream);

// Fused per-head RMSNorm(x) * w * {sigmoid,silu}(z) -> NVFP4 activation quant (D == 128).
cudaError_t generic_rmsnorm_gated_to_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* z,
    const __nv_bfloat16* w,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int rows,
    int D,
    float eps,
    bool use_sigmoid,
    cudaStream_t stream);

// Fused x * sigmoid(gate) -> NVFP4 activation quant (block-16 ue4m3 scale, e2m1 codes).
cudaError_t generic_apply_sigmoid_gate_to_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// Fused HC SiLU(hc_down / 4) -> mix_up (Marlin NVFP4 W4A16/W4A4-layout) -> mean_c(sigmoid(up) * hc_norm).
// Requires hc_count == 4, (H % 64) == 0, (K % 64) == 0, K <= 512.
cudaError_t generic_hc_mix_up_reduce_nvfp4_bf16(
    const __nv_bfloat16* hc_down,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    const __nv_bfloat16* hc_norm,
    __nv_bfloat16* out_h,
    int M,
    int H,
    int K,
    bool is_w4a4,
    cudaStream_t stream,
    int s_base = -1,
    const __nv_bfloat16* hc_norm_w_opt = nullptr,
    const float* hc_inv_rms_opt = nullptr);

// Pre-allocate small-M Split-K scratch (safe for CUDA graph capture).
cudaError_t init_generic_smalln_scratch(int device_id, cudaStream_t stream);

// Small-M (M <= 16), narrow-N (N <= 512, N % 64 == 0), deep-K (K >= 2048, K % 64 == 0)
// Split-K=16 BF16-MMA Marlin NVFP4 GEMM supporting both W4A16 and W4A4 weight layouts.
cudaError_t generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    __nv_bfloat16* c_out,
    int M,
    int N,
    int K,
    bool is_w4a4,
    cudaStream_t stream,
    int s_base = -1);

// Native sm_120a W4A4 (mxf4nvf4 m16n8k64) Split-K=16 small-M narrow-N GEMM taking prequantized NVFP4 A.
// Requires cc == 120, M <= 16, N <= 512, (N % 64) == 0, K >= 2048, (K % 64) == 0.
cudaError_t generic_marlin_w4a4_smalln_splitk_bf16(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    __nv_bfloat16* c_out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// Native sm_120a zero-SplitK, zero-lock W4A4 decode GEMM (M <= 16, N % 64 == 0, K % 64 == 0).
cudaError_t generic_marlin_w4a4_decode_nosplit_bf16(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    __nv_bfloat16* c_out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// Native sm_120a dual-output zero-SplitK W4A4 decode GEMM sharing one prequantized input A.
cudaError_t generic_marlin_w4a4_decode_dual_bf16(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const uint4* b1_pack,
    const uint4* s1_pack,
    const float* w1_pts,
    __nv_bfloat16* c1_out,
    int N1,
    int s1_base,
    const uint4* b2_pack,
    const uint4* s2_pack,
    const float* w2_pts,
    __nv_bfloat16* c2_out,
    int N2,
    int s2_base,
    int M,
    int K,
    cudaStream_t stream);

struct W4A4MultiProjDesc {
  const uint4* b_pack;
  const uint4* s_pack;
  const float* w_pts;
  __nv_bfloat16* c_out;
  int N;
  int s_base;
};

// Native sm_120a multi-output (1..4) zero-SplitK W4A4 decode GEMM sharing one prequantized input A.
cudaError_t generic_marlin_w4a4_decode_multi_bf16(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const W4A4MultiProjDesc* projs,
    int n_projs,
    int M,
    int K,
    cudaStream_t stream);

// Fused Split-K=16 gate+up Marlin NVFP4 GEMM + reduce + SwiGLU/GeGLU (loads A once, writes mid_out directly,
// or fused NVFP4 out_fp4/out_sc when provided). Requires M <= 16, N <= 512, (N % 64) == 0, K >= 2048, (K % 64) == 0.
cudaError_t generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* g_b_pack,
    const uint4* g_s_pack,
    const float* g_w_pts,
    const uint4* u_b_pack,
    const uint4* u_s_pack,
    const float* u_w_pts,
    __nv_bfloat16* mid_out,
    int M,
    int N,
    int K,
    bool g_is_w4a4,
    bool u_is_w4a4,
    bool use_geglu,
    cudaStream_t stream,
    int g_s_base = -1,
    int u_s_base = -1,
    uint8_t* out_fp4 = nullptr,
    uint8_t* out_sc = nullptr);

// Sprint 6W: Native sm_120a W4A4 (mxf4nvf4 m16n8k64) fused Split-K gate+up GEMM + SwiGLU/GeGLU
// with on-the-fly NVFP4 A quantization and optional fused NVFP4 output pack.
// Requires cc == 120, M <= 16, N <= 512, (N % 64) == 0, K >= 2048, (K % 64) == 0.
cudaError_t generic_marlin_w4a4_gate_up_act_splitk_bf16(
    const __nv_bfloat16* a_bf16,
    const uint4* g_b_pack,
    const uint4* g_s_pack,
    const float* g_w_pts,
    const uint4* u_b_pack,
    const uint4* u_s_pack,
    const float* u_w_pts,
    __nv_bfloat16* mid_out,
    int M,
    int N,
    int K,
    bool use_geglu,
    cudaStream_t stream,
    int g_s_base = -1,
    int u_s_base = -1,
    uint8_t* out_fp4 = nullptr,
    uint8_t* out_sc = nullptr);

// Sprint 6P: Zero-sync GPU MoE verify packer (groups n_assign <= 128 on device).
// Writes cache slot >= 0 for VRAM hits or (-1 - e) for mapped-host misses in d_tile_meta[t*3+0],
// logs unique missed (layer_idx << 16) | (e & 0xFFFF) into d_miss_log up to miss_log_cap.
cudaError_t generic_moe_gpu_pack_verify(
    const int32_t* d_topk_ids,
    const int32_t* d_exp_to_slot_layer,
    int n_assign,
    int top_k,
    int layer_idx,
    int32_t* d_exp_row_ids,
    int32_t* d_exp_slot_ids,
    int32_t* d_tile_meta,
    int32_t* d_tile_exp_ids,
    int32_t* d_n_tiles,
    int32_t* d_miss_log,
    int32_t* d_miss_log_cnt,
    int miss_log_cap,
    cudaStream_t stream,
    int ep_begin = 0,
    int ep_end = -1);

// Sprint 9: Fused router softmax + top-K + resident MoE verify bitonic pack (single <<<1, 128>>>).
// Supports M in [2, 8] (or [1, 8] when EP filtering is enabled), E <= 256 (multiple of 32), top_k <= 16, M * top_k <= 128.
cudaError_t generic_moe_router_topk_pack_verify(
    const __nv_bfloat16* router_logits,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    int32_t* d_exp_row_ids,
    int32_t* d_exp_slot_ids,
    int32_t* d_tile_meta,
    int32_t* d_tile_exp_ids,
    int32_t* d_n_tiles,
    cudaStream_t stream,
    int32_t* host_topk_ids = nullptr,
    float* host_topk_weights = nullptr,
    int ep_begin = 0,
    int ep_end = -1);

// TP=2 zero-dependency ping-pong BF16 AllReduce (CUDA-graph safe, P2P or mapped pinned host buffers).
struct Tp2AllReduceDesc {
  __nv_bfloat16* my_buf[2] = {nullptr, nullptr};
  __nv_bfloat16* peer_buf[2] = {nullptr, nullptr};
  uint32_t* my_ready_flag = nullptr;
  uint32_t* peer_ready_flag = nullptr;
  uint32_t* my_done_flag = nullptr;
  uint32_t* peer_done_flag = nullptr;
  uint32_t* d_seq = nullptr;
  size_t max_elems = 0;
  int n_ctas = 1;  // 1..32 independent CTAs (flag offset b*32, d_seq[b], disjoint slice b*per_cta_cap)
};

cudaError_t generic_tp2_allreduce_bf16(
    __nv_bfloat16* in_out,
    int64_t n_elems,
    const Tp2AllReduceDesc& desc,
    cudaStream_t stream);

// Sprint 8A: Row-wise BF16 -> FP8 (E4M3FN) activation quantizer for Ada (sm_89) W4A8 Marlin GEMM.
cudaError_t generic_quant_bf16_to_fp8_e4m3(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// v3.3: GPU fused logit softcap (tanh) + repetition/presence penalty + top-64 extraction.
// Eliminates multi-MB BF16 logits D2H copies and single-threaded CPU tanh/partial_sort over 152K-262K vocab.
cudaError_t generic_logits_topk64_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    float logit_softcap,
    const uint32_t* d_rep_bits,
    const uint32_t* d_pres_bits,
    float rep_penalty,
    float pres_penalty,
    float* d_out_vals,
    int32_t* d_out_ids,
    cudaStream_t stream);

// v3.3: INT8 per-head-token KV RMSNorm + RoPE + quant write for DFlash drafter.
cudaError_t generic_kv_norm_rope_write_i8(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* k_norm_bf16,
    const float* inv_freq,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    float* k_scale,
    float* v_scale,
    int M,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    bool ring_mode,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_opt = nullptr);

// v3.3: INT8 per-head-token DFlash SDPA (halves full-attention DFlash drafter KV VRAM on 16-24 GB cards).
cudaError_t generic_dflash_sdpa_i8(
    const __nv_bfloat16* q,
    const int8_t* k_cache_i8,
    const int8_t* v_cache_i8,
    const float* k_scale,
    const float* v_scale,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int blk,
    int Hq,
    int Hkv,
    int D,
    int kv_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    cudaStream_t stream,
    const int32_t* d_kv_len_opt = nullptr);

// v3.3 (W567): Ada sm_89 W4A8 dense prefill GEMM reading standard MarlinMode::W4A16 weights.
// Transposes W4A16->W4A8 weight lane layout in registers (2 shfl + 1 byte_perm) so M<32 decode
// runs unmodified W4A16 with zero overhead while M>=32 prefill uses FP8 Tensor Cores (sm_89+).
cudaError_t generic_marlin_w4a16b_w4a8_linear_bf16(
    const __nv_fp8_e4m3* A_fp8,
    const float* A_sc,
    const uint4* B_pack,
    const uint4* S_pack,
    const float* w_pts,
    __nv_bfloat16* C_out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// v3.3 (W567): Ada sm_89 W4A8 grouped MoE prefill GEMM reading standard MarlinMode::W4A16
// expert weights (resident or host-zero-copy slabs) with per-row FP8 E4M3 activations.
cudaError_t generic_marlin_w4a16b_w4a8_moe_grouped_bf16(
    const __nv_fp8_e4m3* A_fp8,
    const float* A_sc,
    const uint4* B_pack_all,
    const uint4* S_pack_all,
    const float* w_pts_all,
    const int32_t* d_tile_meta,
    int n_tiles,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows,
    __nv_bfloat16* C_out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int tile_m = 32,
    const int32_t* d_tile_exp_ids = nullptr,
    const int32_t* d_n_tiles_opt = nullptr,
    const uint4* b_host_all = nullptr,
    const uint4* s_host_all = nullptr,
    size_t host_b_stride_u4 = 0,
    size_t host_s_stride_u4 = 0);

}  // namespace smiddy::cuda
