#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace smiddy::cuda {

enum class MarlinMode : int {
  W4A4 = 0,
  W4A8 = 1,
  W4A16 = 2,
};

// Allocates persistent per-device Split-K scratch (20 MB) + locks (256 KB).
// Must be called before CUDA graph capture.
cudaError_t init_marlin_scratch(int device, cudaStream_t stream);

// Returns the persistent Split-K workspace buffer for `device` (nullptr if not initialized).
float* get_marlin_workspace(int device, size_t* out_bytes);

// Enables or disables Blackwell/Hopper Programmatic Dependent Launch (PDL)
// for all subsequent kernel launches on the current process (default: false
// until opted in, or toggled dynamically for A/B benchmarking).
void set_marlin_pdl_enabled(bool enabled);
bool get_marlin_pdl_enabled();

// Enables/disables FP16-accumulation MMA (flushed to FP32) for M>=128 prefill W4A8/W4A16/SDPA.
// Unlocks 2x Tensor Core throughput on GeForce RTX 30/40/50 GPUs with lossless accuracy.
void set_marlin_prefill_f16acc_enabled(bool enabled);
bool get_marlin_prefill_f16acc_enabled();

// Repacks raw torchao NVFP4 `(qdata [N, K/2] uint8, scale [N, K/16] uint8)`
// directly on GPU into unified Marlin-Sm120 layout:
//   - b_pack: uint8 [K/64, N/16, 32, 16] (== N*K/2 bytes)
//   - s_pack: uint8 [K/64, N/16, 64]     (== N*K/16 bytes)
// If `interleave_gate_up` is true, expects stacked `[gate; up]` along dim 0
// with `N = 2 * N_OUT` and `N_OUT % 64 == 0`.
cudaError_t marlin_repack_nvfp4(
    const uint8_t* qdata_n_khalf,
    const uint8_t* scale_n_k16,
    uint8_t* b_pack_out,
    uint8_t* s_pack_out,
    int N,
    int K,
    MarlinMode mode,
    bool interleave_gate_up,
    cudaStream_t stream);

// Permutes rows of a pre-packed Marlin W4A8 matrix (`N_src_total` rows -> `N_dst` rows
// starting at `dst_row_offset` inside `d_perm`). Used to split `lm_head` into zero-VRAM
// `lm_head_hi` (ASCII+special) + `lm_head_lo` (remainder) slices at load time.
cudaError_t marlin_w4a8_permute_rows(
    const uint8_t* src_b_pack,
    const uint8_t* src_s_pack,
    const int32_t* d_perm,
    uint8_t* dst_b_pack,
    uint8_t* dst_s_pack,
    int dst_row_offset,
    int N_dst,
    int N_src_total,
    int K,
    cudaStream_t stream);

// Converts a pre-packed Marlin `b_pack` from `src_mode` to `dst_mode` (e.g. f7 W4A4 -> W4A8
// on Ada sm_89, or W4A4/W4A8 -> W4A16 on Ampere sm_86). `s_pack` layout is identical across modes.
cudaError_t marlin_repack_b_between_modes(
    const uint8_t* src_b_pack,
    uint8_t* dst_b_pack,
    int N,
    int K,
    MarlinMode src_mode,
    MarlinMode dst_mode,
    cudaStream_t stream);

// Losslessly packs Marlin `s_pack` (`src_bytes`, multiple of 64) into 6-bit packed format
// (48 B per 64-byte chunk = 3/4 size) when all bytes lie in `[s_base, s_base + 63]`.
// If `src_b_pack` is provided and `min == 0, max >= 64`, chunks whose scale bytes are all 0
// AND whose corresponding 512 weight bytes are all 0 are mapped to `s_base` (since 0 * s == 0).
// `dst_s6b` must hold at least `(src_bytes / 4) * 3` bytes.
// Returns true and writes `*out_s_base` (0..192) on success; false if span > 64.
bool marlin_try_pack_s6b_host(
    const uint8_t* src_s_pack,
    size_t src_bytes,
    uint8_t* dst_s6b,
    int* out_s_base,
    const uint8_t* src_b_pack = nullptr);

// Scans a raw scale tensor on host to check if all bytes fit in `[s_base, s_base + 63]`.
// If `ignore_zeros` is true, zero bytes (padding rows) are ignored when computing `min_u`.
bool marlin_can_pack_s6b_raw(
    const uint8_t* raw_s,
    size_t n_bytes,
    int* out_s_base,
    bool ignore_zeros = false);

// GPU-packs Marlin `s_pack` (`src_bytes`, multiple of 64) into 6-bit `dst_s6b` (`src_bytes * 3 / 4`).
cudaError_t marlin_pack_s6b_device(
    const uint8_t* src_s_pack,
    size_t src_bytes,
    uint8_t* dst_s6b,
    int s_base,
    bool map_zero_to_base,
    cudaStream_t stream);

// In-place 2-bit Lloyd-Max group-16 quantization of raw NVFP4 `(qdata [N, K/2], scale [N, K/16])`.
// Maps every nibble into `{+2, +6, -2, -6}` (`{0x4, 0x7, 0xC, 0xF}`) so `marlin_compress_b4_to_b2_device`
// can losslessly pack `b_pack` to half size (`b4_bytes / 2`).
cudaError_t marlin_quant_nvfp4_to_lm2b_device(
    uint8_t* qdata_n_khalf,
    uint8_t* scale_n_k16,
    int N,
    int K,
    cudaStream_t stream);

// Packs a Marlin `b_pack` containing only `{0x4, 0x7, 0xC, 0xF}` nibbles to half size (`b4_bytes / 2`).
cudaError_t marlin_compress_b4_to_b2_device(
    const uint8_t* b4_pack,
    uint8_t* b2_pack_out,
    size_t b4_bytes,
    cudaStream_t stream);

// 1. Optional residual add + RMSNorm (BF16 or FP32 weight) + block-16 NVFP4 quant.
cudaError_t marlin_res_rmsnorm_to_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_opt,
    const void* weight,
    bool weight_is_fp32,
    float eps,
    const float* act_gs_ptr,
    __nv_bfloat16* out_residual_opt,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// 2. Optional residual add + RMSNorm (BF16 or FP32 weight) + row-wise FP8 (e4m3fn) quant.
cudaError_t marlin_res_rmsnorm_to_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_opt,
    const void* weight,
    bool weight_is_fp32,
    float eps,
    __nv_bfloat16* out_residual_opt,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// 3. Native sm_120a W4A4 GEMM (`mxf4nvf4 block_scale scale_vec::4X m16n8k64`).
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
cudaError_t marlin_w4a4_linear(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const float* a_gs,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// 4. Bit-exact fused W4A4 gate_up + SwiGLU -> NVFP4 activation output.
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
cudaError_t marlin_w4a4_gate_up_swiglu_nvfp4(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const float* a_gs,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    const float* act_gs,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int N_out,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// 5. Exact-scale W4A8 GEMM (FP8 e4m3 x NVFP4 dequantized in registers to e4m3).
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
// `is_b2 == true` selects 2-bit Lloyd-Max packed `b_pack` (`b4_bytes / 2`, M <= 16).
cudaError_t marlin_w4a8_linear(
    const __nv_fp8_e4m3* a_fp8,
    const float* a_sc,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    bool is_b2 = false);

// 6. Lossless W4A16 GEMM (BF16 activations -> clamped FP16 in smem).
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
// `is_b2 == true` selects 2-bit Lloyd-Max packed `b_pack` (`b4_bytes / 2`, M <= 16).
cudaError_t marlin_w4a16_linear(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    bool is_b2 = false);

// 6b. Lossless W4A16 GEMM with pre-clamped FP16 activations (cp.async + ldmatrix + f16acc for M>=128).
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
cudaError_t marlin_w4a16_linear_f16(
    const __half* a_f16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1);

// 6c. Zero-sync batched MoE W4A16 decode kernel: reads expert id from `d_expert_ids[blockIdx.z]`.
// Eliminates host-device synchronization for GPU-resident & LRU-cached MoE layers across sm_86/sm_89/sm_120a.
// Output layout: `out[out_row, N]`. If `d_row_ids` is set, reads `a_bf16[d_row_ids[slot], K]`,
// else if `in_batched`, reads `a_bf16[slot / input_div, K]`, else broadcasts `a_bf16[0, K]`.
// If `d_cache_slots` is set, indexes B/S slabs by `d_cache_slots[slot]` while keeping `w_pts_all[e]`.
// `s_base >= 0` selects lossless 6-bit packed `s_pack` (`u = q6 + s_base`).
cudaError_t marlin_w4a16_moe_decode(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_expert_ids,
    int top_k,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    __nv_bfloat16* out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base = -1,
    int input_div = 1,
    const int32_t* d_cache_slots = nullptr,
    const int32_t* d_row_ids = nullptr,
    const int32_t* d_out_slots = nullptr);

}  // namespace smiddy::cuda
