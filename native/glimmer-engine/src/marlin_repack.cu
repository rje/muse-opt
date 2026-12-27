#include "glimmer/marlin_sm120.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace glimmer::cuda {

namespace {

__device__ __forceinline__ uint8_t read_nibble(const uint8_t* qdata_row, int k) {
  uint8_t byte = qdata_row[k >> 1];
  return (k & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
}

// One thread computes 1 output byte (2 nibbles) of `b_pack[kt, nc, lane, i]`
// or 1 byte of `s_pack[kt, nc, pos]`.
// Exact bit-for-bit match to `scripts/marlin_sm120_ops.py:pack_marlin_sm120_codes`.
template <int MODE, bool INTERLEAVE_GATE_UP>
__global__ void marlin_repack_b_kernel(
    const uint8_t* __restrict__ qdata,
    uint8_t* __restrict__ b_pack,
    int n_chunks,
    int k_tiles,
    int K) {
  // Grid: x = n_chunks, y = k_tiles; blockDim.x = 256 (32 lanes * 8 -> 2 bytes/thread).
  int nc = blockIdx.x;
  int kt = blockIdx.y;
  int half_k = K >> 1;
  int n_out_chunks = n_chunks >> 1;

  // Each (kt, nc) tile has 32 lanes * 16 bytes = 512 bytes.
  uint8_t* dst_tile = b_pack + (static_cast<size_t>(kt) * n_chunks + nc) * 512ULL;

  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    int lane = idx >> 4;   // 0..31
    int p = idx & 15;      // 0..15 byte index inside lane
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3

    int nt = p >> 3;       // 0 or 1 (matches all 3 modes: 8 bytes per nt)
    int q = p & 7;         // 0..7 within nt
    int k_lo = 0;

    if constexpr (MODE == static_cast<int>(MarlinMode::W4A16)) {
      int ks = q >> 1;         // 0..3
      int sub = q & 1;         // 0 -> k0, 1 -> k0+8
      k_lo = 16 * ks + t * 2 + sub * 8;
    } else if constexpr (MODE == static_cast<int>(MarlinMode::W4A8)) {
      int ks = q >> 2;         // 0..1
      int r = q & 3;           // 0..3 -> (0, 2, 16, 18)
      int off = (r >> 1) * 16 + (r & 1) * 2;
      k_lo = 32 * ks + t * 4 + off;
    } else {  // W4A4
      int base = (q >> 2) * 32 + t * 8;
      int j = (q & 3) * 2;
      k_lo = base + j;
    }

    int src_chunk = nc;
    if constexpr (INTERLEAVE_GATE_UP) {
      int half_idx = nc >> 1;
      int is_up = nc & 1;
      src_chunk = is_up ? (n_out_chunks + half_idx) : half_idx;
    }
    int src_row = src_chunk * 16 + nt * 8 + g;
    int k_abs = kt * 64 + k_lo;
    const uint8_t* row_ptr = qdata + static_cast<size_t>(src_row) * half_k;
    // All 3 modes always pair (k_lo, k_lo + 1) with k_lo even -> 1 byte read!
    dst_tile[idx] = row_ptr[k_abs >> 1];
    (void)&read_nibble;
  }
}

template <bool INTERLEAVE_GATE_UP>
__global__ void marlin_repack_s_kernel(
    const uint8_t* __restrict__ scale,
    uint8_t* __restrict__ s_pack,
    int n_chunks,
    int k_tiles,
    int k16) {
  int nc = blockIdx.x;
  int kt = blockIdx.y;
  int n_out_chunks = n_chunks >> 1;
  uint8_t* dst_tile = s_pack + (static_cast<size_t>(kt) * n_chunks + nc) * 64ULL;

  // 64 bytes per (kt, nc): [nt=2, g=8, ks=4].
  int idx = threadIdx.x;
  if (idx < 64) {
    int ks = idx & 3;
    int g = (idx >> 2) & 7;
    int nt = (idx >> 5) & 1;
    int src_chunk = nc;
    if constexpr (INTERLEAVE_GATE_UP) {
      int half_idx = nc >> 1;
      int is_up = nc & 1;
      src_chunk = is_up ? (n_out_chunks + half_idx) : half_idx;
    }
    int src_row = src_chunk * 16 + nt * 8 + g;
    int k_sc = kt * 4 + ks;
    dst_tile[idx] = scale[static_cast<size_t>(src_row) * k16 + k_sc];
  }
}

}  // namespace

cudaError_t marlin_repack_nvfp4(
    const uint8_t* qdata_n_khalf,
    const uint8_t* scale_n_k16,
    uint8_t* b_pack_out,
    uint8_t* s_pack_out,
    int N,
    int K,
    MarlinMode mode,
    bool interleave_gate_up,
    cudaStream_t stream) {
  if (!qdata_n_khalf || !scale_n_k16 || !b_pack_out || !s_pack_out) {
    return cudaErrorInvalidValue;
  }
  if ((K % 64) != 0 || (N % 64) != 0 || (interleave_gate_up && (N % 128) != 0)) {
    return cudaErrorInvalidValue;
  }
  int n_chunks = N / 16;
  int k_tiles = K / 64;
  int k16 = K / 16;
  dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(k_tiles));

  if (interleave_gate_up) {
    if (mode == MarlinMode::W4A4) {
      marlin_repack_b_kernel<0, true><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    } else if (mode == MarlinMode::W4A8) {
      marlin_repack_b_kernel<1, true><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    } else {
      marlin_repack_b_kernel<2, true><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    }
    marlin_repack_s_kernel<true><<<grid, 64, 0, stream>>>(scale_n_k16, s_pack_out, n_chunks, k_tiles, k16);
  } else {
    if (mode == MarlinMode::W4A4) {
      marlin_repack_b_kernel<0, false><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    } else if (mode == MarlinMode::W4A8) {
      marlin_repack_b_kernel<1, false><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    } else {
      marlin_repack_b_kernel<2, false><<<grid, 256, 0, stream>>>(qdata_n_khalf, b_pack_out, n_chunks, k_tiles, K);
    }
    marlin_repack_s_kernel<false><<<grid, 64, 0, stream>>>(scale_n_k16, s_pack_out, n_chunks, k_tiles, k16);
  }
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
