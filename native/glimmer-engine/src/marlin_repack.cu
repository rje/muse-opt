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

__global__ void marlin_w4a8_permute_b_kernel(
    const uint8_t* __restrict__ src_b,
    const int32_t* __restrict__ d_perm,
    uint8_t* __restrict__ dst_b,
    int dst_row_offset,
    int dst_n_chunks,
    int src_n_chunks,
    int k_tiles) {
  int nc = blockIdx.x;
  int kt = blockIdx.y;
  if (nc >= dst_n_chunks || kt >= k_tiles) return;
  uint8_t* dst_tile = dst_b + (static_cast<size_t>(kt) * dst_n_chunks + nc) * 512ULL;
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    int lane = idx >> 4;
    int p = idx & 15;
    int g = lane >> 2;
    int t = lane & 3;
    int nt = p >> 3;
    int q = p & 7;
    int dst_row = dst_row_offset + nc * 16 + nt * 8 + g;
    int src_row = d_perm[dst_row];
    int src_nc = src_row >> 4;
    int src_nt = (src_row >> 3) & 1;
    int src_g = src_row & 7;
    int src_lane = (src_g << 2) | t;
    int src_p = (src_nt << 3) | q;
    const uint8_t* src_tile = src_b + (static_cast<size_t>(kt) * src_n_chunks + src_nc) * 512ULL;
    dst_tile[idx] = src_tile[(src_lane << 4) | src_p];
  }
}

__global__ void marlin_w4a8_permute_s_kernel(
    const uint8_t* __restrict__ src_s,
    const int32_t* __restrict__ d_perm,
    uint8_t* __restrict__ dst_s,
    int dst_row_offset,
    int dst_n_chunks,
    int src_n_chunks,
    int k_tiles) {
  int nc = blockIdx.x;
  int kt = blockIdx.y;
  int idx = threadIdx.x;
  if (nc >= dst_n_chunks || kt >= k_tiles || idx >= 64) return;
  int ks = idx & 3;
  int g = (idx >> 2) & 7;
  int nt = (idx >> 5) & 1;
  int dst_row = dst_row_offset + nc * 16 + nt * 8 + g;
  int src_row = d_perm[dst_row];
  int src_nc = src_row >> 4;
  int src_nt = (src_row >> 3) & 1;
  int src_g = src_row & 7;
  int src_idx = (src_nt << 5) | (src_g << 2) | ks;
  const uint8_t* src_tile = src_s + (static_cast<size_t>(kt) * src_n_chunks + src_nc) * 64ULL;
  uint8_t* dst_tile = dst_s + (static_cast<size_t>(kt) * dst_n_chunks + nc) * 64ULL;
  dst_tile[idx] = src_tile[src_idx];
}

__device__ __forceinline__ int mode_k_lo(int mode, int q, int t) {
  if (mode == static_cast<int>(MarlinMode::W4A16)) {
    int ks = q >> 1;
    int sub = q & 1;
    return 16 * ks + t * 2 + sub * 8;
  } else if (mode == static_cast<int>(MarlinMode::W4A8)) {
    int ks = q >> 2;
    int r = q & 3;
    int off = (r >> 1) * 16 + (r & 1) * 2;
    return 32 * ks + t * 4 + off;
  }
  return (q >> 2) * 32 + t * 8 + (q & 3) * 2;
}

__device__ __forceinline__ int mode_q_from_k_lo(int mode, int k_lo) {
  if (mode == static_cast<int>(MarlinMode::W4A16)) {
    int ks = k_lo >> 4;
    int rem = k_lo & 15;
    int sub = rem >> 3;
    int t = (rem & 7) >> 1;
    return (t << 3) | (ks << 1) | sub;
  } else if (mode == static_cast<int>(MarlinMode::W4A8)) {
    int ks = k_lo >> 5;
    int rem = k_lo & 31;
    int r_hi = rem >> 4;
    int sub = rem & 15;
    int t = sub >> 2;
    int r_lo = (sub & 3) >> 1;
    return (t << 3) | (ks << 2) | (r_hi << 1) | r_lo;
  }
  int hi = k_lo >> 5;
  int rem = k_lo & 31;
  int t = rem >> 3;
  int j = (rem & 7) >> 1;
  return (t << 3) | (hi << 2) | j;
}

__global__ void marlin_repack_b_convert_kernel(
    const uint8_t* __restrict__ src_b,
    uint8_t* __restrict__ dst_b,
    int n_chunks,
    int k_tiles,
    int src_mode,
    int dst_mode) {
  int nc = blockIdx.x;
  int kt = blockIdx.y;
  if (nc >= n_chunks || kt >= k_tiles) return;
  size_t off = (static_cast<size_t>(kt) * n_chunks + nc) * 512ULL;
  const uint8_t* st = src_b + off;
  uint8_t* dt = dst_b + off;
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    int lane = idx >> 4;
    int p = idx & 15;
    int g = lane >> 2;
    int t = lane & 3;
    int nt = p >> 3;
    int q = p & 7;
    int k_lo = mode_k_lo(dst_mode, q, t);
    int tq = mode_q_from_k_lo(src_mode, k_lo);
    int src_t = tq >> 3;
    int src_q = tq & 7;
    int src_lane = (g << 2) | src_t;
    int src_p = (nt << 3) | src_q;
    dt[idx] = st[(src_lane << 4) | src_p];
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
    cudaStream_t stream) {
  if (!src_b_pack || !src_s_pack || !d_perm || !dst_b_pack || !dst_s_pack ||
      (K % 64) != 0 || (N_dst % 16) != 0 || (N_src_total % 16) != 0 ||
      (dst_row_offset % 16) != 0 || N_dst <= 0) {
    return cudaErrorInvalidValue;
  }
  int dst_nc = N_dst / 16;
  int src_nc = N_src_total / 16;
  int kt = K / 64;
  dim3 grid(static_cast<unsigned>(dst_nc), static_cast<unsigned>(kt));
  marlin_w4a8_permute_b_kernel<<<grid, 256, 0, stream>>>(
      src_b_pack, d_perm, dst_b_pack, dst_row_offset, dst_nc, src_nc, kt);
  marlin_w4a8_permute_s_kernel<<<grid, 64, 0, stream>>>(
      src_s_pack, d_perm, dst_s_pack, dst_row_offset, dst_nc, src_nc, kt);
  return cudaGetLastError();
}

cudaError_t marlin_repack_b_between_modes(
    const uint8_t* src_b_pack,
    uint8_t* dst_b_pack,
    int N,
    int K,
    MarlinMode src_mode,
    MarlinMode dst_mode,
    cudaStream_t stream) {
  if (!src_b_pack || !dst_b_pack || (K % 64) != 0 || (N % 64) != 0 || src_b_pack == dst_b_pack) {
    return cudaErrorInvalidValue;
  }
  int nc = N / 16;
  int kt = K / 64;
  dim3 grid(static_cast<unsigned>(nc), static_cast<unsigned>(kt));
  marlin_repack_b_convert_kernel<<<grid, 256, 0, stream>>>(
      src_b_pack, dst_b_pack, nc, kt, static_cast<int>(src_mode), static_cast<int>(dst_mode));
  return cudaGetLastError();
}

bool marlin_try_pack_s6b_host(
    const uint8_t* src_s_pack,
    size_t src_bytes,
    uint8_t* dst_s6b,
    int* out_s_base,
    const uint8_t* src_b_pack) {
  if (!src_s_pack || !dst_s6b || !out_s_base || src_bytes == 0 || (src_bytes % 64) != 0) {
    return false;
  }
  uint8_t min_u = 255;
  uint8_t max_u = 0;
  for (size_t i = 0; i < src_bytes; ++i) {
    uint8_t v = src_s_pack[i];
    if (v < min_u) min_u = v;
    if (v > max_u) max_u = v;
  }
  bool map_zero = false;
  if (static_cast<int>(max_u) - static_cast<int>(min_u) >= 64) {
    if (min_u != 0 || !src_b_pack) return false;
    // Check if every zero-scale 64B chunk is completely zeroed in both s_pack and b_pack (0 * s == 0).
    uint8_t min_nz = 255;
    size_t n_chunks = src_bytes >> 6;
    for (size_t c = 0; c < n_chunks; ++c) {
      bool any_zero = false;
      bool all_zero = true;
      for (int i = 0; i < 64; ++i) {
        uint8_t v = src_s_pack[(c << 6) + i];
        if (v == 0) any_zero = true;
        else { all_zero = false; if (v < min_nz) min_nz = v; }
      }
      if (any_zero) {
        if (!all_zero) return false;
        const uint64_t* bp64 = reinterpret_cast<const uint64_t*>(src_b_pack + (c << 9));
        for (int j = 0; j < 64; ++j) {
          if (bp64[j] != 0ULL) return false;
        }
      }
    }
    if (min_nz > max_u || static_cast<int>(max_u) - static_cast<int>(min_nz) >= 64) {
      return false;
    }
    min_u = min_nz;
    map_zero = true;
  }
  const uint32_t base = static_cast<uint32_t>(min_u);
  const size_t n_groups = src_bytes >> 4;  // 16 bytes -> 12 bytes (4 u32 -> 3 u32)
  uint32_t* out32 = reinterpret_cast<uint32_t*>(dst_s6b);
  for (size_t g = 0; g < n_groups; ++g) {
    const uint8_t* s = src_s_pack + (g << 4);
    uint32_t q[4];
    for (int j = 0; j < 4; ++j) {
      const uint8_t* b = s + (j << 2);
      auto enc = [&](uint8_t v) -> uint32_t {
        return (map_zero && v == 0) ? 0u : (static_cast<uint32_t>(v) - base);
      };
      q[j] = enc(b[0]) | (enc(b[1]) << 6) | (enc(b[2]) << 12) | (enc(b[3]) << 18);
    }
    uint32_t* d = out32 + g * 3;
    d[0] = q[0] | (q[1] << 24);
    d[1] = (q[1] >> 8) | (q[2] << 16);
    d[2] = (q[2] >> 16) | (q[3] << 8);
  }
  *out_s_base = static_cast<int>(base);
  return true;
}

bool marlin_can_pack_s6b_raw(
    const uint8_t* raw_s,
    size_t n_bytes,
    int* out_s_base,
    bool ignore_zeros) {
  if (!raw_s || !out_s_base || n_bytes == 0) return false;
  uint8_t min_u = 255;
  uint8_t max_u = 0;
  for (size_t i = 0; i < n_bytes; ++i) {
    uint8_t v = raw_s[i];
    if (ignore_zeros && v == 0) continue;
    if (v < min_u) min_u = v;
    if (v > max_u) max_u = v;
  }
  if (min_u > max_u || static_cast<int>(max_u) - static_cast<int>(min_u) >= 64) {
    return false;
  }
  *out_s_base = static_cast<int>(min_u);
  return true;
}

namespace {
__global__ void marlin_pack_s6b_kernel(
    const uint32_t* __restrict__ src_u32,
    size_t n_groups,
    uint32_t* __restrict__ dst_u32,
    uint32_t base,
    bool map_zero_to_base) {
  size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= n_groups) return;
  const uint32_t* s = src_u32 + (g << 2);
  uint32_t q[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t w = s[j];
    uint32_t b0 = w & 0xFFu;
    uint32_t b1 = (w >> 8) & 0xFFu;
    uint32_t b2 = (w >> 16) & 0xFFu;
    uint32_t b3 = (w >> 24) & 0xFFu;
    b0 = (map_zero_to_base && b0 == 0u) ? 0u : (b0 - base);
    b1 = (map_zero_to_base && b1 == 0u) ? 0u : (b1 - base);
    b2 = (map_zero_to_base && b2 == 0u) ? 0u : (b2 - base);
    b3 = (map_zero_to_base && b3 == 0u) ? 0u : (b3 - base);
    q[j] = b0 | (b1 << 6) | (b2 << 12) | (b3 << 18);
  }
  uint32_t* d = dst_u32 + g * 3;
  d[0] = q[0] | (q[1] << 24);
  d[1] = (q[1] >> 8) | (q[2] << 16);
  d[2] = (q[2] >> 16) | (q[3] << 8);
}
}  // namespace

cudaError_t marlin_pack_s6b_device(
    const uint8_t* src_s_pack,
    size_t src_bytes,
    uint8_t* dst_s6b,
    int s_base,
    bool map_zero_to_base,
    cudaStream_t stream) {
  if (!src_s_pack || !dst_s6b || src_bytes == 0 || (src_bytes % 64) != 0 || s_base < 0 || s_base > 192) {
    return cudaErrorInvalidValue;
  }
  size_t n_groups = src_bytes >> 4;
  int threads = 256;
  int blocks = static_cast<int>((n_groups + threads - 1) / threads);
  marlin_pack_s6b_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(src_s_pack),
      n_groups,
      reinterpret_cast<uint32_t*>(dst_s6b),
      static_cast<uint32_t>(s_base),
      map_zero_to_base);
  return cudaGetLastError();
}

namespace {
__device__ __forceinline__ float lm2b_e2m1_val(uint8_t nib) {
  static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = kTab[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float lm2b_ue4m3_to_f32(uint8_t b) {
  int e = (b >> 3) & 0xFu;
  int m = b & 0x7u;
  if (e == 15 && m == 7) return 0.0f;
  return (e == 0) ? ldexpf(float(m), -9) : ldexpf(1.0f + float(m) * 0.125f, e - 7);
}

__device__ __forceinline__ uint8_t lm2b_f32_to_ue4m3(float x) {
  if (x <= 0.0f) return 0u;
  if (x >= 448.0f) return 126u;
  uint8_t best = 0u;
  float bd = 1e30f;
  #pragma unroll 4
  for (int i = 0; i < 127; ++i) {
    float v = lm2b_ue4m3_to_f32(static_cast<uint8_t>(i));
    float d = fabsf(v - x);
    if (d < bd) { bd = d; best = static_cast<uint8_t>(i); }
  }
  return best;
}

__global__ void marlin_quant_nvfp4_to_lm2b_kernel(
    uint8_t* __restrict__ qdata,
    uint8_t* __restrict__ scale,
    size_t n_groups) {
  size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= n_groups) return;
  uint8_t* qp = qdata + (g << 3);
  uint2 raw = *reinterpret_cast<const uint2*>(qp);
  uint8_t bytes[8];
  *reinterpret_cast<uint2*>(bytes) = raw;
  float s0 = lm2b_ue4m3_to_f32(scale[g]);
  float v[16];
  float sum2 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = lm2b_e2m1_val(bytes[i] & 0xFu) * s0;
    float b = lm2b_e2m1_val(bytes[i] >> 4) * s0;
    v[i * 2 + 0] = a;
    v[i * 2 + 1] = b;
    sum2 += a * a + b * b;
  }
  if (sum2 <= 0.0f) {
    scale[g] = 0u;
    *reinterpret_cast<uint2*>(qp) = make_uint2(0x44444444u, 0x44444444u);
    return;
  }
  float rms = sqrtf(sum2 * (1.0f / 16.0f));
  uint8_t ns = lm2b_f32_to_ue4m3((1.5104f * rms) * (1.0f / 6.0f));
  float thr = 0.9816f * rms;
  uint8_t out_b[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = v[i * 2 + 0], b = v[i * 2 + 1];
    uint8_t na = ((a < 0.0f) ? 8u : 0u) | 4u | ((fabsf(a) >= thr) ? 3u : 0u);
    uint8_t nb = ((b < 0.0f) ? 8u : 0u) | 4u | ((fabsf(b) >= thr) ? 3u : 0u);
    out_b[i] = static_cast<uint8_t>(na | (nb << 4));
  }
  scale[g] = ns;
  *reinterpret_cast<uint2*>(qp) = *reinterpret_cast<const uint2*>(out_b);
}

__global__ void marlin_compress_b4_to_b2_kernel(
    const uint4* __restrict__ b4,
    uint2* __restrict__ b2,
    size_t n_vec) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) return;
  uint4 bv = b4[idx];
  auto pack2 = [](uint32_t a, uint32_t b) -> uint32_t {
    uint32_t pa = ((a >> 2) & 0x22222222u) | (a & 0x11111111u);
    uint32_t pb = ((b >> 2) & 0x22222222u) | (b & 0x11111111u);
    return pa | (pb << 2);
  };
  b2[idx] = make_uint2(pack2(bv.x, bv.y), pack2(bv.z, bv.w));
}
}  // namespace

cudaError_t marlin_quant_nvfp4_to_lm2b_device(
    uint8_t* qdata_n_khalf,
    uint8_t* scale_n_k16,
    int N,
    int K,
    cudaStream_t stream) {
  if (!qdata_n_khalf || !scale_n_k16 || N <= 0 || K <= 0 || (K % 16) != 0) {
    return cudaErrorInvalidValue;
  }
  size_t n_groups = static_cast<size_t>(N) * static_cast<size_t>(K / 16);
  int threads = 256;
  int blocks = static_cast<int>((n_groups + threads - 1) / threads);
  marlin_quant_nvfp4_to_lm2b_kernel<<<blocks, threads, 0, stream>>>(
      qdata_n_khalf, scale_n_k16, n_groups);
  return cudaGetLastError();
}

cudaError_t marlin_compress_b4_to_b2_device(
    const uint8_t* b4_pack,
    uint8_t* b2_pack_out,
    size_t b4_bytes,
    cudaStream_t stream) {
  if (!b4_pack || !b2_pack_out || b4_bytes == 0 || (b4_bytes % 16) != 0) {
    return cudaErrorInvalidValue;
  }
  size_t n_vec = b4_bytes >> 4;
  int threads = 256;
  int blocks = static_cast<int>((n_vec + threads - 1) / threads);
  marlin_compress_b4_to_b2_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(b4_pack),
      reinterpret_cast<uint2*>(b2_pack_out),
      n_vec);
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
