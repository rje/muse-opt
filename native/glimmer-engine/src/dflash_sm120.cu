#include "glimmer/dflash_sm120.h"
#include "glimmer/marlin_sm120.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace glimmer::cuda {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem8) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem8[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? smem8[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    if (lane == 0) smem8[0] = x;
  }
  __syncthreads();
  return smem8[0];
}

__device__ __forceinline__ float block_sum_512_d(float v, float* smem16) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem16[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 16) ? smem16[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    if (lane == 0) smem16[0] = x;
  }
  __syncthreads();
  return smem16[0];
}

__global__ void rmsnorm_bf16w_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  constexpr int K = kDraftDim;
  constexpr int n_blocks16 = K >> 4;  // 416 <= 512
  __shared__ float red[16];
  float vals[16];
  float sq = 0.0f;
  int col = b << 4;
  if (b < n_blocks16) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K + col;
    uint4 xv0 = *reinterpret_cast<const uint4*>(xr);
    uint4 xv1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f0 = __bfloat1622float2(xb0[j]);
      vals[j * 2 + 0] = f0.x; vals[j * 2 + 1] = f0.y;
      sq += f0.x * f0.x + f0.y * f0.y;
      float2 f1 = __bfloat1622float2(xb1[j]);
      vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
      sq += f1.x * f1.x + f1.y * f1.y;
    }
  }
  float inv_rms = rsqrtf(block_sum_512_d(sq, red) / static_cast<float>(K) + eps);
  if (b < n_blocks16) {
    uint4 wv0 = *reinterpret_cast<const uint4*>(w + col);
    uint4 wv1 = *reinterpret_cast<const uint4*>(w + col + 8);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 w0 = __bfloat1622float2(wb0[j]);
      ob0[j] = __floats2bfloat162_rn(vals[j * 2 + 0] * inv_rms * w0.x,
                                      vals[j * 2 + 1] * inv_rms * w0.y);
      float2 w1 = __bfloat1622float2(wb1[j]);
      ob1[j] = __floats2bfloat162_rn(vals[8 + j * 2 + 0] * inv_rms * w1.x,
                                      vals[8 + j * 2 + 1] * inv_rms * w1.y);
    }
    __nv_bfloat16* orow = out + static_cast<size_t>(m) * K + col;
    *reinterpret_cast<uint4*>(orow) = *reinterpret_cast<const uint4*>(ob0);
    *reinterpret_cast<uint4*>(orow + 8) = *reinterpret_cast<const uint4*>(ob1);
  }
}

__global__ void rmsnorm_bf16w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int K, float eps) {
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  __nv_bfloat16* orow = out + static_cast<size_t>(m) * K;
  __shared__ float red[8];
  float sq = 0.0f;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
  float inv_rms = rsqrtf(block_sum_256(sq, red) / static_cast<float>(K) + eps);
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv_rms * __bfloat162float(w[c]));
  }
}

__global__ void swiglu_fp32_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float g = __bfloat162float(gate[idx]);
  float u = __bfloat162float(up[idx]);
  float silu = g / (1.0f + expf(-g));
  out[idx] = __float2bfloat16_rn(silu * u);
}

__global__ void swiglu_split_2d_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M, int F) {
  int c8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
  int m = blockIdx.y;
  if (c8 >= F || m >= M) return;
  const __nv_bfloat16* gr = gate_up + static_cast<size_t>(m) * (2 * F) + c8;
  const __nv_bfloat16* ur = gr + F;
  uint4 gv = *reinterpret_cast<const uint4*>(gr);
  uint4 uv = *reinterpret_cast<const uint4*>(ur);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
  __nv_bfloat162 ob[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 g = __bfloat1622float2(gb[j]);
    float2 u = __bfloat1622float2(ub[j]);
    float ox = (g.x / (1.0f + expf(-g.x))) * u.x;
    float oy = (g.y / (1.0f + expf(-g.y))) * u.y;
    ob[j] = __floats2bfloat162_rn(ox, oy);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * F + c8) =
      *reinterpret_cast<const uint4*>(ob);
}

__global__ void add_inplace_vec8_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n_vec) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec) return;
  int64_t off = i << 3;
  uint4 dv = *reinterpret_cast<const uint4*>(dst + off);
  uint4 sv = *reinterpret_cast<const uint4*>(src + off);
  __nv_bfloat162* db = reinterpret_cast<__nv_bfloat162*>(&dv);
  const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 df = __bfloat1622float2(db[j]);
    float2 sf = __bfloat1622float2(sb[j]);
    db[j] = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
  }
  *reinterpret_cast<uint4*>(dst + off) = dv;
}

__global__ void add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__device__ __forceinline__ void df_cp_async_16B(void* smem_dst, const void* gmem_src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void df_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void df_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void df_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_i8x2_to_bf16x2(int8_t a, int8_t b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(static_cast<float>(a), static_cast<float>(b));
  return *reinterpret_cast<const uint32_t*>(&v);
}

static float* g_df_conv_ws = nullptr;
static int* g_df_conv_locks = nullptr;
constexpr int kConvMaxBlocksN = 128;  // supports N up to 4096 (1664 uses 52 blocks)
constexpr int kConvSplitK = 4;        // SK=4 halves ws traffic/atomics (157 us vs 162 us for 10x conv_mm)
constexpr int kHprojSplitK = 16;      // BF16-MMA hproj (N=256 -> 8x16=128 CTAs, 4.6 us warm vs 28.9 us!)
constexpr int kDraftWsMaxSplits = 16; // max splits sharing g_df_conv_ws (4 MB)

// Tuned Split-K BN=16 K_TILE=128 STAGES=2 BF16-MMA INT8 W8A16 GEMM (SK=4):
//   2 warps/CTA -> 104 * 4 = 416 CTAs (2x CTA occupancy, 0 tail imbalance since 6656/128=52 divides by 4).
//   Cold-L2 on RTX 5080 (M=16, N=1664, K=6656): 17.6 us -> 15.3 us (+15.0% faster, 724 GB/s!).
__global__ void int8_w8a16_conv_mm_bn32_sk8_s2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __nv_bfloat16* __restrict__ scale,
    float* __restrict__ ws,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int WARPS = 2;
  constexpr int BN = WARPS * 8;  // 16
  constexpr int K_TILE = 128;
  constexpr int STAGES = 2;
  constexpr int THREADS = WARPS * 32;  // 64
  __shared__ int8_t sQ[STAGES][BN][K_TILE];
  __shared__ __nv_bfloat16 sX[STAGES][16][K_TILE + 8];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int bx = blockIdx.x;
  int sp = blockIdx.y;
  int n_base = bx * BN;
  int n_tiles_tot = K / K_TILE;
  int per = (n_tiles_tot + kConvSplitK - 1) / kConvSplitK;
  int kt0 = sp * per;
  int kt1 = min(n_tiles_tot, kt0 + per);
  auto issue = [&](int kt, int st) {
    if (kt >= kt1) return;
    int k0 = kt * K_TILE;
    constexpr int q_u4 = K_TILE / 16;
    for (int idx = threadIdx.x; idx < BN * q_u4; idx += THREADS) {
      int r = idx / q_u4;
      int c16 = idx % q_u4;
      int c = c16 << 4;
      int dc = (c16 ^ (r & 7)) << 4;
      df_cp_async_16B(&sQ[st][r][dc], q + static_cast<size_t>(n_base + r) * K + k0 + c);
    }
    constexpr int x_u4 = K_TILE / 8;
    for (int idx = threadIdx.x; idx < 16 * x_u4; idx += THREADS) {
      int r = idx / x_u4;
      int c = (idx % x_u4) << 3;
      if (r < M) {
        df_cp_async_16B(&sX[st][r][c], x + static_cast<size_t>(r) * K + k0 + c);
      } else {
        *reinterpret_cast<uint4*>(&sX[st][r][c]) = make_uint4(0, 0, 0, 0);
      }
    }
  };
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  int cnt = kt1 - kt0;
  if (cnt > 0) {
    issue(kt0, 0);
  }
  df_cp_async_commit();
  for (int it = 0; it < cnt; ++it) {
    int cur = it & 1;
    if (it + 1 < cnt) {
      issue(kt0 + it + 1, (it + 1) & 1);
    }
    df_cp_async_commit();
    df_cp_async_wait<1>();
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < K_TILE / 16; ++ks) {
      int kc = ks * 16 + tid * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][group][kc]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][group + 8][kc]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][group][kc + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][group + 8][kc + 8]);
      int qr = wid * 8 + group;
      int swz_q = (qr & 7) << 4;
      uint16_t qr0 = *reinterpret_cast<const uint16_t*>(&sQ[cur][qr][kc ^ swz_q]);
      uint16_t qr1 = *reinterpret_cast<const uint16_t*>(&sQ[cur][qr][(kc + 8) ^ swz_q]);
      uint32_t b0 = pack_i8x2_to_bf16x2(static_cast<int8_t>(qr0 & 0xFF), static_cast<int8_t>(qr0 >> 8));
      uint32_t b1 = pack_i8x2_to_bf16x2(static_cast<int8_t>(qr1 & 0xFF), static_cast<int8_t>(qr1 >> 8));
      df_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }
  df_cp_async_wait<0>();
  float* dst = ws + (static_cast<size_t>(bx) * kConvSplitK + sp) * (16 * BN) + (wid * 32 + lane) * 4;
  dst[0] = d0; dst[1] = d1; dst[2] = d2; dst[3] = d3;
  __threadfence();
  __syncthreads();
  __shared__ bool is_last;
  if (threadIdx.x == 0) {
    int prev = atomicAdd(&locks[bx], 1);
    is_last = (prev == kConvSplitK - 1);
    if (is_last) locks[bx] = 0;
  }
  __syncthreads();
  if (is_last) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kConvSplitK; ++s) {
      const float* src = ws + (static_cast<size_t>(bx) * kConvSplitK + s) * (16 * BN) + (wid * 32 + lane) * 4;
      s0 += __ldcg(&src[0]); s1 += __ldcg(&src[1]); s2 += __ldcg(&src[2]); s3 += __ldcg(&src[3]);
    }
    int c0 = n_base + wid * 8 + tid * 2;
    float sc0 = __bfloat162float(scale[c0]);
    float sc1 = __bfloat162float(scale[c0 + 1]);
    if (group < M) {
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(group) * N + c0) =
          __floats2bfloat162_rn(s0 * sc0, s1 * sc1);
    }
    if (group + 8 < M) {
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(group + 8) * N + c0) =
          __floats2bfloat162_rn(s2 * sc0, s3 * sc1);
    }
  }
}

// Ultra-fast lossless INT8 W8A16 GEMM via BF16 Tensor Cores (M <= 16, N % 8 == 0, K % 256 == 0):
//   Every int8 in [-128, 127] converts BIT-FOR-BIT EXACTLY to BF16!
//   BN=8 -> 208 CTAs for N=1664 (2.5x 84 SMs), 4 warps splitting K_TILE=256 (each warp handles 64 cols),
//   double-buffered 128B coalesced cp.async (20 KB smem -> 4 CTAs/SM = 16 warps/SM!), smem warp reduction.
__global__ void int8_w8a16_conv_mm_bf16mma_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int K_TILE = 256;
  constexpr int STAGES = 2;
  constexpr int BN = 8;
  __shared__ __nv_bfloat16 sX[STAGES][16][K_TILE];
  __shared__ int8_t sQ[STAGES][BN][K_TILE];

  int wid = threadIdx.x >> 5;   // 0..3 (each warp handles 64 cols of K_TILE)
  int lane = threadIdx.x & 31;
  int group = lane >> 2;        // 0..7
  int tid = lane & 3;           // 0..3
  int n_base = blockIdx.x * BN;
  int n_tiles = K / K_TILE;

  auto issue = [&](int kt, int st) {
    if (kt >= n_tiles) return;
    int k0 = kt * K_TILE;
    // sQ: 8 rows * 256B = 128 uint4s -> 1 cp.async per thread (16 threads per 256B row!).
    int q_row = threadIdx.x >> 4;
    int q_c16 = (threadIdx.x & 15) << 4;
    df_cp_async_16B(&sQ[st][q_row][q_c16], q + static_cast<size_t>(n_base + q_row) * K + k0 + q_c16);
    // sX: 16 rows * 512B = 512 uint4s -> 4 cp.async per thread (32 threads per 512B row!).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = threadIdx.x + i * 128;
      int row = idx >> 5;
      int c8 = (idx & 31) << 3;
      if (row < M) {
        df_cp_async_16B(&sX[st][row][c8], x + static_cast<size_t>(row) * K + k0 + c8);
      } else {
        *reinterpret_cast<uint4*>(&sX[st][row][c8]) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  issue(0, 0);
  df_cp_async_commit();

  for (int it = 0; it < n_tiles; ++it) {
    int cur = it & 1;
    issue(it + 1, (it + 1) & 1);
    df_cp_async_commit();
    df_cp_async_wait<1>();
    __syncthreads();

    int k_off = wid * 64;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int kc = k_off + ks * 16 + tid * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][group][kc]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][group + 8][kc]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][group][kc + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][group + 8][kc + 8]);
      uint16_t qr0 = *reinterpret_cast<const uint16_t*>(&sQ[cur][group][kc]);
      uint16_t qr1 = *reinterpret_cast<const uint16_t*>(&sQ[cur][group][kc + 8]);
      uint32_t b0 = pack_i8x2_to_bf16x2(static_cast<int8_t>(qr0 & 0xFF), static_cast<int8_t>(qr0 >> 8));
      uint32_t b1 = pack_i8x2_to_bf16x2(static_cast<int8_t>(qr1 & 0xFF), static_cast<int8_t>(qr1 >> 8));
      df_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }
  df_cp_async_wait<0>();

  // Reduce 4 warps in shared memory (reuse sX[0] as float[4][32][4] = 2048 B).
  float* red = reinterpret_cast<float*>(&sX[0][0][0]);
  red[(wid * 32 + lane) * 4 + 0] = d0;
  red[(wid * 32 + lane) * 4 + 1] = d1;
  red[(wid * 32 + lane) * 4 + 2] = d2;
  red[(wid * 32 + lane) * 4 + 3] = d3;
  __syncthreads();

  if (wid == 0) {
    float s0 = d0 + red[(1 * 32 + lane) * 4 + 0] + red[(2 * 32 + lane) * 4 + 0] + red[(3 * 32 + lane) * 4 + 0];
    float s1 = d1 + red[(1 * 32 + lane) * 4 + 1] + red[(2 * 32 + lane) * 4 + 1] + red[(3 * 32 + lane) * 4 + 1];
    float s2 = d2 + red[(1 * 32 + lane) * 4 + 2] + red[(2 * 32 + lane) * 4 + 2] + red[(3 * 32 + lane) * 4 + 2];
    float s3 = d3 + red[(1 * 32 + lane) * 4 + 3] + red[(2 * 32 + lane) * 4 + 3] + red[(3 * 32 + lane) * 4 + 3];
    int c0 = n_base + tid * 2;
    float sc0 = __bfloat162float(scale[c0]);
    float sc1 = __bfloat162float(scale[c0 + 1]);
    int r0 = group;
    int r1 = group + 8;
    if (r0 < M) {
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * N + c0) =
          __floats2bfloat162_rn(s0 * sc0, s1 * sc1);
    }
    if (r1 < M) {
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * N + c0) =
          __floats2bfloat162_rn(s2 * sc0, s3 * sc1);
    }
  }
}

// Fallback multi-row INT8 W8A16 GEMM (M <= 16, K % 256 == 0).
__global__ void int8_w8a16_conv_mm_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int K_TILE = 256;
  __shared__ __nv_bfloat16 sX[16][K_TILE];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + wid;
  bool active = (n < N);
  const int8_t* qr = active ? (q + static_cast<size_t>(n) * K) : nullptr;

  float acc[16];
  #pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  int total_vec8 = M * (K_TILE >> 3);  // M * 32
  for (int k0 = 0; k0 < K; k0 += K_TILE) {
    // Cooperative uint4 loads of x[0..M-1, k0..k0+255].
    for (int idx = threadIdx.x; idx < total_vec8; idx += 128) {
      int m = idx >> 5;
      int c8 = (idx & 31) << 3;
      *reinterpret_cast<uint4*>(&sX[m][c8]) =
          *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0 + c8);
    }
    __syncthreads();

    if (active) {
      // Each lane reads 8 int8 weights (uint2 = 8B -> 256B coalesced warp transaction).
      uint2 qv = *reinterpret_cast<const uint2*>(qr + k0 + (lane << 3));
      const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
      float qf[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) qf[j] = static_cast<float>(qb[j]);

      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m < M) {
          uint4 xv = *reinterpret_cast<const uint4*>(&sX[m][lane << 3]);
          const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
          float s = acc[m];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            s += xf.x * qf[j * 2 + 0] + xf.y * qf[j * 2 + 1];
          }
          acc[m] = s;
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    float sc = __bfloat162float(scale[n]);
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      if (m < M) {
        float v = warp_sum(acc[m]);
        if (lane == 0) out[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(v * sc);
      }
    }
  }
}

__global__ void int8_w8a16_conv_mm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + wid;
  int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  const int8_t* qr = q + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  int k_vec = K >> 3;
  for (int i = lane; i < k_vec; i += 32) {
    int col = i << 3;
    uint4 xv = *reinterpret_cast<const uint4*>(xr + col);
    uint2 qv = *reinterpret_cast<const uint2*>(qr + col);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xb[j]);
      acc += xf.x * static_cast<float>(qb[j * 2 + 0]) +
             xf.y * static_cast<float>(qb[j * 2 + 1]);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    out[static_cast<size_t>(m) * N + n] =
        __float2bfloat16_rn(acc * __bfloat162float(scale[n]));
  }
}

__global__ void dflash_grouped_conv_apply_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ coeff,
    int side,
    __nv_bfloat16* __restrict__ out,
    int M) {
  // 1 thread per group of 16 elements (exact group size!): 416 threads/row -> grid = (2, M), block = 256.
  int group = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (group >= kDraftConvGroups || m >= M) return;
  int col = group * kDraftConvGroupSize;

  const __nv_bfloat16* bk0 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 0) * kDraftDim + col;
  const __nv_bfloat16* bk1 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 1) * kDraftDim + col;
  const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * kDraftConvProjOut;
  float cm0 = __bfloat162float(cm[(side * kDraftConvTaps + 0) * kDraftConvGroups + group]);
  float cm1 = __bfloat162float(cm[(side * kDraftConvTaps + 1) * kDraftConvGroups + group]);

  const __nv_bfloat16* xcur = x + static_cast<size_t>(m) * kDraftDim + col;
  const __nv_bfloat16* xprv = (m > 0) ? (x + static_cast<size_t>(m - 1) * kDraftDim + col) : nullptr;
  __nv_bfloat16* dst = out + static_cast<size_t>(m) * kDraftDim + col;

  #pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    int off = chunk << 3;
    uint4 bkv0 = *reinterpret_cast<const uint4*>(bk0 + off);
    uint4 bkv1 = *reinterpret_cast<const uint4*>(bk1 + off);
    uint4 cv = *reinterpret_cast<const uint4*>(xcur + off);
    uint4 pv = xprv ? *reinterpret_cast<const uint4*>(xprv + off) : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* bk0b = reinterpret_cast<const __nv_bfloat162*>(&bkv0);
    const __nv_bfloat162* bk1b = reinterpret_cast<const __nv_bfloat162*>(&bkv1);
    const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
    __nv_bfloat162 ob[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 k0f = __bfloat1622float2(bk0b[j]);
      float2 k1f = __bfloat1622float2(bk1b[j]);
      float2 cf = __bfloat1622float2(cb[j]);
      float2 pf = xprv ? __bfloat1622float2(pb[j]) : make_float2(0.0f, 0.0f);
      ob[j] = __floats2bfloat162_rn(
          (k0f.x + cm0) * cf.x + (k1f.x + cm1) * pf.x,
          (k0f.y + cm0) * cf.y + (k1f.y + cm1) * pf.y);
    }
    *reinterpret_cast<uint4*>(dst + off) = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void dflash_k_norm_rope_write_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_ctx_start,
    int ctx_start_val,
    int cache_cap,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int n_new,
    int kv_row_stride = kDraftKvDim) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int h = blockIdx.x * 4 + wid;
  int t = blockIdx.y;
  if (h >= kDraftKvHeads || t >= n_new) return;

  int pos = (d_ctx_start ? d_ctx_start[0] : ctx_start_val) + t;
  int slot = pos % cache_cap;
  int d0 = lane * 2;
  const __nv_bfloat16* kin_h = k_in + static_cast<size_t>(t) * kv_row_stride + h * kDraftHeadDim;
  const __nv_bfloat16* vin_h = v_in + static_cast<size_t>(t) * kv_row_stride + h * kDraftHeadDim;

  float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin_h + d0));
  float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin_h + d0 + 64));
  float sq = warp_sum(x1.x * x1.x + x1.y * x1.y + x2.x * x2.x + x2.y * x2.y);
  float inv_rms = rsqrtf(sq / static_cast<float>(kDraftHeadDim) + kDraftNormEps);

  float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d0));
  float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d0 + 64));
  x1.x *= inv_rms * w1.x; x1.y *= inv_rms * w1.y;
  x2.x *= inv_rms * w2.x; x2.y *= inv_rms * w2.y;

  float sn0, cs0, sn1, cs1;
  __sincosf(static_cast<float>(pos) * inv_freq[d0 + 0], &sn0, &cs0);
  __sincosf(static_cast<float>(pos) * inv_freq[d0 + 1], &sn1, &cs1);
  __nv_bfloat16* kc = k_cache + (static_cast<size_t>(h) * cache_cap + slot) * kDraftHeadDim;
  *reinterpret_cast<__nv_bfloat162*>(kc + d0) =
      __floats2bfloat162_rn(x1.x * cs0 - x2.x * sn0, x1.y * cs1 - x2.y * sn1);
  *reinterpret_cast<__nv_bfloat162*>(kc + d0 + 64) =
      __floats2bfloat162_rn(x1.x * sn0 + x2.x * cs0, x1.y * sn1 + x2.y * cs1);

  __nv_bfloat16* vc = v_cache + (static_cast<size_t>(h) * cache_cap + slot) * kDraftHeadDim;
  *reinterpret_cast<__nv_bfloat162*>(vc + d0) = *reinterpret_cast<const __nv_bfloat162*>(vin_h + d0);
  *reinterpret_cast<__nv_bfloat162*>(vc + d0 + 64) = *reinterpret_cast<const __nv_bfloat162*>(vin_h + d0 + 64);
}

__global__ void dflash_blk_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_total_ctx,
    int total_ctx_val,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int T,
    int k_row_stride = kDraftKvDim) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int h_idx = blockIdx.x * 4 + wid;
  int t = blockIdx.y;
  if (h_idx >= kDraftHeads + kDraftKvHeads || t >= T) return;

  int pos = (d_total_ctx ? d_total_ctx[0] : total_ctx_val) + t;
  int d0 = lane * 2;
  bool is_q = (h_idx < kDraftHeads);
  const __nv_bfloat16* src = is_q
      ? (q_in + (static_cast<size_t>(t) * kDraftHeads + h_idx) * kDraftHeadDim)
      : (k_in + static_cast<size_t>(t) * k_row_stride + (h_idx - kDraftHeads) * kDraftHeadDim);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  __nv_bfloat16* dst = is_q
      ? (q_out + (static_cast<size_t>(t) * kDraftHeads + h_idx) * kDraftHeadDim)
      : (k_out + (static_cast<size_t>(t) * kDraftKvHeads + (h_idx - kDraftHeads)) * kDraftHeadDim);

  float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
  float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0 + 64));
  float sq = warp_sum(x1.x * x1.x + x1.y * x1.y + x2.x * x2.x + x2.y * x2.y);
  float inv_rms = rsqrtf(sq / static_cast<float>(kDraftHeadDim) + kDraftNormEps);

  float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
  float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0 + 64));
  x1.x *= inv_rms * w1.x; x1.y *= inv_rms * w1.y;
  x2.x *= inv_rms * w2.x; x2.y *= inv_rms * w2.y;

  float sn0, cs0, sn1, cs1;
  __sincosf(static_cast<float>(pos) * inv_freq[d0 + 0], &sn0, &cs0);
  __sincosf(static_cast<float>(pos) * inv_freq[d0 + 1], &sn1, &cs1);
  *reinterpret_cast<__nv_bfloat162*>(dst + d0) =
      __floats2bfloat162_rn(x1.x * cs0 - x2.x * sn0, x1.y * cs1 - x2.y * sn1);
  *reinterpret_cast<__nv_bfloat162*>(dst + d0 + 64) =
      __floats2bfloat162_rn(x1.x * sn0 + x2.x * cs0, x1.y * sn1 + x2.y * cs1);
}

// Tensor-Core Split-KV non-causal BF16 DFlash2 SWA (mma.bf16.m16n8k16):
//   Grid: x = 8 (Hkv=8), y = kDraftSplits (16 -> 128 CTAs saturating all 84 SMs on RTX 5080!).
//   Note: split 0 also processes the non-causal block [0, T); splits 0..n_splits-1 partition context window.
constexpr int kDraftSdpaSplits = 16;

__global__ void dflash_sdpa_splitkv_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const int32_t* __restrict__ d_total_ctx,
    int total_ctx_val,
    int cache_cap,
    int window_size,
    float* __restrict__ tmp_acc,
    float* __restrict__ tmp_ml,
    int T,
    int v_row_stride = kDraftKvDim) {
  constexpr int TILE_K = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  int total_ctx = d_total_ctx ? d_total_ctx[0] : total_ctx_val;
  int kvh = blockIdx.x;
  int sp = blockIdx.y;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int h = kvh * 4 + wid;

  int block_ctx_start = (window_size > 0) ? max(0, total_ctx - (window_size - 1)) : 0;
  int total_span = max(0, total_ctx - block_ctx_start);
  int per_split = ((total_span + kDraftSdpaSplits - 1) / kDraftSdpaSplits + TILE_K - 1) & ~(TILE_K - 1);
  if (per_split < TILE_K) per_split = TILE_K;
  int sp_start = block_ctx_start + sp * per_split;
  int sp_end = min(total_ctx, sp_start + per_split);
  bool do_ctx = (sp_start < sp_end);
  bool do_blk = (sp == 0);

  int r0 = group;
  int r1 = group + 8;
  if (!do_ctx && !do_blk) {
    if (tid == 0) {
      if (r0 < T) {
        size_t off = ((static_cast<size_t>(r0) * kDraftHeads + h) * kDraftSdpaSplits + sp) * 2;
        tmp_ml[off + 0] = -1e30f; tmp_ml[off + 1] = 0.0f;
      }
      if (r1 < T) {
        size_t off = ((static_cast<size_t>(r1) * kDraftHeads + h) * kDraftSdpaSplits + sp) * 2;
        tmp_ml[off + 0] = -1e30f; tmp_ml[off + 1] = 0.0f;
      }
    }
    return;
  }

  __shared__ __nv_bfloat16 sQ[4][16][kDraftHeadDim + 8];
  __shared__ __nv_bfloat16 sK[TILE_K][kDraftHeadDim + 8];
  __shared__ __nv_bfloat16 sV[TILE_K][kDraftHeadDim + 8];

  constexpr float qs = kDraftAttnScale * kLog2E;
  for (int idx = lane; idx < 16 * 32; idx += 32) {
    int r = idx >> 5;
    int c4 = (idx & 31) << 2;
    if (r < T) {
      uint2 qr = *reinterpret_cast<const uint2*>(
          q_blk + (static_cast<size_t>(r) * kDraftHeads + h) * kDraftHeadDim + c4);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
      float2 f0 = __bfloat1622float2(qb[0]);
      float2 f1 = __bfloat1622float2(qb[1]);
      __nv_bfloat162 o2[2] = {
          __floats2bfloat162_rn(f0.x * qs, f0.y * qs),
          __floats2bfloat162_rn(f1.x * qs, f1.y * qs),
      };
      *reinterpret_cast<uint2*>(&sQ[wid][r][c4]) = *reinterpret_cast<const uint2*>(o2);
    } else {
      *reinterpret_cast<uint2*>(&sQ[wid][r][c4]) = make_uint2(0, 0);
    }
  }
  __syncwarp();

  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  int qp0 = total_ctx + r0, qp1 = total_ctx + r1;
  int st0 = (window_size > 0) ? max(0, qp0 - (window_size - 1)) : 0;
  int st1 = (window_size > 0) ? max(0, qp1 - (window_size - 1)) : 0;

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  auto process_tile = [&](int tile_len, int base_pos, bool need_mask) {
    float s_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int col = ks * 16 + tid * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r0][col]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r1][col]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r0][col + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r1][col + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int key = nt * 8 + group;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[key][col]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[key][col + 8]);
        df_mma_bf16_m16n8k16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    if (need_mask) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int k0 = nt * 8 + tid * 2;
        int k1 = k0 + 1;
        int p0 = base_pos + k0, p1 = base_pos + k1;
        if (k0 >= tile_len || (window_size > 0 && abs(qp0 - p0) >= window_size) || p0 < st0) s_acc[nt][0] = -1e30f;
        if (k1 >= tile_len || (window_size > 0 && abs(qp0 - p1) >= window_size) || p1 < st0) s_acc[nt][1] = -1e30f;
        if (k0 >= tile_len || (window_size > 0 && abs(qp1 - p0) >= window_size) || p0 < st1) s_acc[nt][2] = -1e30f;
        if (k1 >= tile_len || (window_size > 0 && abs(qp1 - p1) >= window_size) || p1 < st1) s_acc[nt][3] = -1e30f;
      }
    }
    float tm0 = -1e30f, tm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      tm0 = fmaxf(tm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    float m0_new = fmaxf(m0, tm0);
    float m1_new = fmaxf(m1, tm1);
    float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
    float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;
    float tl0 = 0.0f, tl1 = 0.0f;
    uint32_t pa[2][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m0_new) : 0.0f;
      float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m0_new) : 0.0f;
      float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m1_new) : 0.0f;
      float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m1_new) : 0.0f;
      tl0 += p00 + p01; tl1 += p10 + p11;
      __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
      int kp = nt >> 1;
      if ((nt & 1) == 0) {
        pa[kp][0] = *reinterpret_cast<const uint32_t*>(&b0);
        pa[kp][1] = *reinterpret_cast<const uint32_t*>(&b1);
      } else {
        pa[kp][2] = *reinterpret_cast<const uint32_t*>(&b0);
        pa[kp][3] = *reinterpret_cast<const uint32_t*>(&b1);
      }
    }
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = m0_new; m1 = m1_new;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
    }
    #pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      int k0 = kp * 16 + tid * 2;
      int k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + group;
        __nv_bfloat162 vb0 = __halves2bfloat162(sV[k0][d], sV[k1][d]);
        __nv_bfloat162 vb1 = __halves2bfloat162(sV[k2][d], sV[k3][d]);
        df_mma_bf16_m16n8k16(
            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
            pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3],
            *reinterpret_cast<const uint32_t*>(&vb0),
            *reinterpret_cast<const uint32_t*>(&vb1));
      }
    }
  };

  if (do_ctx) {
    for (int tile_start = sp_start; tile_start < sp_end; tile_start += TILE_K) {
      int tile_len = min(TILE_K, sp_end - tile_start);
      for (int idx = threadIdx.x; idx < TILE_K * 16; idx += 128) {
        int tk = idx >> 4;
        int c8 = (idx & 15) << 3;
        if (tk < tile_len) {
          int slot = (tile_start + tk) % cache_cap;
          *reinterpret_cast<uint4*>(&sK[tk][c8]) =
              *reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
          *reinterpret_cast<uint4*>(&sV[tk][c8]) =
              *reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
        } else {
          *reinterpret_cast<uint4*>(&sK[tk][c8]) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sV[tk][c8]) = make_uint4(0, 0, 0, 0);
        }
      }
      __syncthreads();
      bool need_mask = (tile_len < TILE_K) || (tile_start < st0) || (tile_start < st1);
      process_tile(tile_len, tile_start, need_mask);
      __syncthreads();
    }
  }
  if (do_blk) {
    for (int idx = threadIdx.x; idx < TILE_K * 16; idx += 128) {
      int bt = idx >> 4;
      int c8 = (idx & 15) << 3;
      if (bt < T) {
        *reinterpret_cast<uint4*>(&sK[bt][c8]) =
            *reinterpret_cast<const uint4*>(k_blk + (static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + c8);
        *reinterpret_cast<uint4*>(&sV[bt][c8]) =
            *reinterpret_cast<const uint4*>(v_blk + static_cast<size_t>(bt) * v_row_stride + kvh * kDraftHeadDim + c8);
      } else {
        *reinterpret_cast<uint4*>(&sK[bt][c8]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[bt][c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    process_tile(T, total_ctx, true);
  }

  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    int c = dt * 8 + tid * 2;
    if (r0 < T) {
      size_t off = (static_cast<size_t>(r0) * kDraftHeads + h) * kDraftSdpaSplits + sp;
      *reinterpret_cast<float2*>(tmp_acc + off * kDraftHeadDim + c) = make_float2(o_acc[dt][0], o_acc[dt][1]);
    }
    if (r1 < T) {
      size_t off = (static_cast<size_t>(r1) * kDraftHeads + h) * kDraftSdpaSplits + sp;
      *reinterpret_cast<float2*>(tmp_acc + off * kDraftHeadDim + c) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
  }
  if (tid == 0) {
    if (r0 < T) {
      size_t off = ((static_cast<size_t>(r0) * kDraftHeads + h) * kDraftSdpaSplits + sp) * 2;
      tmp_ml[off + 0] = m0; tmp_ml[off + 1] = l0;
    }
    if (r1 < T) {
      size_t off = ((static_cast<size_t>(r1) * kDraftHeads + h) * kDraftSdpaSplits + sp) * 2;
      tmp_ml[off + 0] = m1; tmp_ml[off + 1] = l1;
    }
  }
}

__global__ void dflash_sdpa_splitkv_combine_kernel(
    const float* __restrict__ tmp_acc,
    const float* __restrict__ tmp_ml,
    __nv_bfloat16* __restrict__ out,
    int T) {
  int h = blockIdx.x;
  int t = blockIdx.y;
  int lane = threadIdx.x;
  if (h >= kDraftHeads || t >= T) return;
  int d0 = lane * 4;
  size_t base = (static_cast<size_t>(t) * kDraftHeads + h) * kDraftSdpaSplits;
  float m_max = -1e30f;
  for (int sp = 0; sp < kDraftSdpaSplits; ++sp) {
    float l = tmp_ml[(base + sp) * 2 + 1];
    if (l > 0.0f) m_max = fmaxf(m_max, tmp_ml[(base + sp) * 2 + 0]);
  }
  float l_tot = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int sp = 0; sp < kDraftSdpaSplits; ++sp) {
    float l = tmp_ml[(base + sp) * 2 + 1];
    if (l > 0.0f) {
      float w = exp2f(tmp_ml[(base + sp) * 2 + 0] - m_max);
      l_tot += l * w;
      float4 p = *reinterpret_cast<const float4*>(tmp_acc + (base + sp) * kDraftHeadDim + d0);
      acc.x += p.x * w; acc.y += p.y * w; acc.z += p.z * w; acc.w += p.w * w;
    }
  }
  float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  __nv_bfloat162 o2[2] = {
      __floats2bfloat162_rn(acc.x * inv_l, acc.y * inv_l),
      __floats2bfloat162_rn(acc.z * inv_l, acc.w * inv_l),
  };
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(t) * kDraftQDim + h * kDraftHeadDim + d0) =
      *reinterpret_cast<const uint2*>(o2);
}

static float* g_df_sdpa_acc = nullptr;
static float* g_df_sdpa_ml = nullptr;

// Tensor-Core non-causal BF16 DFlash2 SWA (mma.bf16.m16n8k16):
//   Grid: x = 8 (Hkv=8). Block: 128 threads (4 warps = all 4 Q heads sharing the exact same KV tile!).
//   Each warp handles ALL T <= 16 draft tokens in a single m16 MMA tile -> 64x KV reuse per layer!
__global__ void dflash_sdpa_noncausal_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const int32_t* __restrict__ d_total_ctx,
    int total_ctx_val,
    int cache_cap,
    int window_size,
    __nv_bfloat16* __restrict__ out,
    int T,
    int v_row_stride = kDraftKvDim) {
  constexpr int TILE_K = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  int total_ctx = d_total_ctx ? d_total_ctx[0] : total_ctx_val;
  int kvh = blockIdx.x;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int h = kvh * 4 + wid;

  __shared__ __nv_bfloat16 sQ[4][16][kDraftHeadDim + 8];
  __shared__ __nv_bfloat16 sK[TILE_K][kDraftHeadDim + 8];
  __shared__ __nv_bfloat16 sV[TILE_K][kDraftHeadDim + 8];

  constexpr float qs = kDraftAttnScale * kLog2E;
  for (int idx = lane; idx < 16 * 32; idx += 32) {
    int r = idx >> 5;
    int c4 = (idx & 31) << 2;
    if (r < T) {
      uint2 qr = *reinterpret_cast<const uint2*>(
          q_blk + (static_cast<size_t>(r) * kDraftHeads + h) * kDraftHeadDim + c4);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
      float2 f0 = __bfloat1622float2(qb[0]);
      float2 f1 = __bfloat1622float2(qb[1]);
      __nv_bfloat162 o2[2] = {
          __floats2bfloat162_rn(f0.x * qs, f0.y * qs),
          __floats2bfloat162_rn(f1.x * qs, f1.y * qs),
      };
      *reinterpret_cast<uint2*>(&sQ[wid][r][c4]) = *reinterpret_cast<const uint2*>(o2);
    } else {
      *reinterpret_cast<uint2*>(&sQ[wid][r][c4]) = make_uint2(0, 0);
    }
  }
  __syncwarp();

  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  int block_ctx_start = (window_size > 0) ? max(0, total_ctx - (window_size - 1)) : 0;

  int r0 = group;
  int r1 = group + 8;
  int qp0 = total_ctx + r0, qp1 = total_ctx + r1;
  int st0 = (window_size > 0) ? max(0, qp0 - (window_size - 1)) : 0;
  int st1 = (window_size > 0) ? max(0, qp1 - (window_size - 1)) : 0;

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  auto process_tile = [&](int tile_len, int base_pos, bool need_mask) {
    float s_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int col = ks * 16 + tid * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r0][col]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r1][col]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r0][col + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[wid][r1][col + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int key = nt * 8 + group;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[key][col]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[key][col + 8]);
        df_mma_bf16_m16n8k16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    if (need_mask) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int k0 = nt * 8 + tid * 2;
        int k1 = k0 + 1;
        int p0 = base_pos + k0, p1 = base_pos + k1;
        if (k0 >= tile_len || (window_size > 0 && abs(qp0 - p0) >= window_size) || p0 < st0) s_acc[nt][0] = -1e30f;
        if (k1 >= tile_len || (window_size > 0 && abs(qp0 - p1) >= window_size) || p1 < st0) s_acc[nt][1] = -1e30f;
        if (k0 >= tile_len || (window_size > 0 && abs(qp1 - p0) >= window_size) || p0 < st1) s_acc[nt][2] = -1e30f;
        if (k1 >= tile_len || (window_size > 0 && abs(qp1 - p1) >= window_size) || p1 < st1) s_acc[nt][3] = -1e30f;
      }
    }
    float tm0 = -1e30f, tm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      tm0 = fmaxf(tm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    float m0_new = fmaxf(m0, tm0);
    float m1_new = fmaxf(m1, tm1);
    float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
    float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;
    float tl0 = 0.0f, tl1 = 0.0f;
    uint32_t pa[2][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m0_new) : 0.0f;
      float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m0_new) : 0.0f;
      float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m1_new) : 0.0f;
      float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m1_new) : 0.0f;
      tl0 += p00 + p01;
      tl1 += p10 + p11;
      __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
      int kp = nt >> 1;
      if ((nt & 1) == 0) {
        pa[kp][0] = *reinterpret_cast<const uint32_t*>(&b0);
        pa[kp][1] = *reinterpret_cast<const uint32_t*>(&b1);
      } else {
        pa[kp][2] = *reinterpret_cast<const uint32_t*>(&b0);
        pa[kp][3] = *reinterpret_cast<const uint32_t*>(&b1);
      }
    }
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = m0_new; m1 = m1_new;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
    }
    #pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      int k0 = kp * 16 + tid * 2;
      int k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + group;
        __nv_bfloat162 vb0 = __halves2bfloat162(
            (k0 < tile_len) ? sV[k0][d] : __float2bfloat16(0.0f),
            (k1 < tile_len) ? sV[k1][d] : __float2bfloat16(0.0f));
        __nv_bfloat162 vb1 = __halves2bfloat162(
            (k2 < tile_len) ? sV[k2][d] : __float2bfloat16(0.0f),
            (k3 < tile_len) ? sV[k3][d] : __float2bfloat16(0.0f));
        df_mma_bf16_m16n8k16(
            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
            pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3],
            *reinterpret_cast<const uint32_t*>(&vb0),
            *reinterpret_cast<const uint32_t*>(&vb1));
      }
    }
  };

  for (int tile_start = block_ctx_start; tile_start < total_ctx; tile_start += TILE_K) {
    int tile_len = min(TILE_K, total_ctx - tile_start);
    for (int idx = threadIdx.x; idx < tile_len * 16; idx += 128) {
      int tk = idx >> 4;
      int c8 = (idx & 15) << 3;
      int slot = (tile_start + tk) % cache_cap;
      *reinterpret_cast<uint4*>(&sK[tk][c8]) =
          *reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
      *reinterpret_cast<uint4*>(&sV[tk][c8]) =
          *reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
    }
    __syncthreads();
    bool need_mask = (tile_len < TILE_K) || (tile_start < st0) || (tile_start < st1);
    process_tile(tile_len, tile_start, need_mask);
    __syncthreads();
  }

  for (int idx = threadIdx.x; idx < T * 16; idx += 128) {
    int bt = idx >> 4;
    int c8 = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&sK[bt][c8]) =
        *reinterpret_cast<const uint4*>(k_blk + (static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + c8);
    *reinterpret_cast<uint4*>(&sV[bt][c8]) =
        *reinterpret_cast<const uint4*>(v_blk + static_cast<size_t>(bt) * v_row_stride + kvh * kDraftHeadDim + c8);
  }
  __syncthreads();
  process_tile(T, total_ctx, true);

  float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    int c = dt * 8 + tid * 2;
    if (r0 < T) {
      *reinterpret_cast<__nv_bfloat162*>(
          out + static_cast<size_t>(r0) * kDraftQDim + h * kDraftHeadDim + c) =
          __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
    }
    if (r1 < T) {
      *reinterpret_cast<__nv_bfloat162*>(
          out + static_cast<size_t>(r1) * kDraftQDim + h * kDraftHeadDim + c) =
          __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }
  }
}

__global__ void dflash_sdpa_noncausal_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const int32_t* __restrict__ d_total_ctx,
    int total_ctx_val,
    int cache_cap,
    int window_size,
    __nv_bfloat16* __restrict__ out,
    int T) {
  // Grid: x = 8 (kvh), y = ceil(T/2) (=8 at T=16 -> 64 blocks, 1 wave on RTX 5080!).
  // Block: 256 threads (8 warps = 4 Q heads * 2 block tokens sharing exact same KV tile!).
  constexpr int TILE_K = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  int total_ctx = d_total_ctx ? d_total_ctx[0] : total_ctx_val;
  int kvh = blockIdx.x;
  int t_base = blockIdx.y * 2;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int local_t = wid >> 2;  // 0 or 1
  int q_sub = wid & 3;     // 0..3
  int t = t_base + local_t;
  int h = kvh * 4 + q_sub;
  int d0 = lane * 4;
  bool valid_t = (t < T);

  int q_pos = total_ctx + t;
  int block_ctx_start = (window_size > 0) ? max(0, (total_ctx + t_base) - (window_size - 1)) : 0;
  int my_ctx_start = (window_size > 0) ? max(0, q_pos - (window_size - 1)) : 0;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (valid_t) {
    uint2 qr = *reinterpret_cast<const uint2*>(
        q_blk + (static_cast<size_t>(t) * kDraftHeads + h) * kDraftHeadDim + d0);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
    float2 qf0 = __bfloat1622float2(qb[0]);
    float2 qf1 = __bfloat1622float2(qb[1]);
    constexpr float qs = kDraftAttnScale * kLog2E;
    q0 = qf0.x * qs; q1 = qf0.y * qs; q2 = qf1.x * qs; q3 = qf1.y * qs;
  }

  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;

  __shared__ __nv_bfloat16 sK[TILE_K][kDraftHeadDim];
  __shared__ __nv_bfloat16 sV[TILE_K][kDraftHeadDim];

  float m_i = -1e30f, l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  // 1. Cached context tokens [block_ctx_start, total_ctx).
  for (int tile_start = block_ctx_start; tile_start < total_ctx; tile_start += TILE_K) {
    int tile_len = min(TILE_K, total_ctx - tile_start);
    for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
      int tk = idx >> 4;
      int c8 = (idx & 15) << 3;
      int p = tile_start + tk;
      int slot = p % cache_cap;
      *reinterpret_cast<uint4*>(&sK[tk][c8]) =
          *reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
      *reinterpret_cast<uint4*>(&sV[tk][c8]) =
          *reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(slot) * kDraftHeadDim + c8);
    }
    __syncthreads();

    if (valid_t) {
      int tk_begin = (my_ctx_start > tile_start) ? (my_ctx_start - tile_start) : 0;
      for (int tk = tk_begin; tk < tile_len; ++tk) {
        uint2 kv = *reinterpret_cast<const uint2*>(&sK[tk][d0]);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 kf0 = __bfloat1622float2(kb[0]);
        float2 kf1 = __bfloat1622float2(kb[1]);
        float score = warp_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
        float m_new = fmaxf(m_i, score);
        float alpha = exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        uint2 vv = *reinterpret_cast<const uint2*>(&sV[tk][d0]);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float2 vf0 = __bfloat1622float2(vb[0]);
        float2 vf1 = __bfloat1622float2(vb[1]);
        acc0 = acc0 * alpha + beta * vf0.x;
        acc1 = acc1 * alpha + beta * vf0.y;
        acc2 = acc2 * alpha + beta * vf1.x;
        acc3 = acc3 * alpha + beta * vf1.y;
        l_i = l_i * alpha + beta;
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  // 2. Non-causal block tokens [0, T) (T <= 16 <= TILE_K).
  for (int idx = threadIdx.x; idx < T * 16; idx += 256) {
    int bt = idx >> 4;
    int c8 = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&sK[bt][c8]) =
        *reinterpret_cast<const uint4*>(k_blk + (static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + c8);
    *reinterpret_cast<uint4*>(&sV[bt][c8]) =
        *reinterpret_cast<const uint4*>(v_blk + (static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + c8);
  }
  __syncthreads();

  if (valid_t) {
    for (int bt = 0; bt < T; ++bt) {
      int kp = total_ctx + bt;
      if (window_size > 0 && abs(q_pos - kp) >= window_size) continue;
      uint2 kv = *reinterpret_cast<const uint2*>(&sK[bt][d0]);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      float2 kf0 = __bfloat1622float2(kb[0]);
      float2 kf1 = __bfloat1622float2(kb[1]);
      float score = warp_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
      float m_new = fmaxf(m_i, score);
      float alpha = exp2f(m_i - m_new);
      float beta = exp2f(score - m_new);
      uint2 vv = *reinterpret_cast<const uint2*>(&sV[bt][d0]);
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
      float2 vf0 = __bfloat1622float2(vb[0]);
      float2 vf1 = __bfloat1622float2(vb[1]);
      acc0 = acc0 * alpha + beta * vf0.x;
      acc1 = acc1 * alpha + beta * vf0.y;
      acc2 = acc2 * alpha + beta * vf1.x;
      acc3 = acc3 * alpha + beta * vf1.y;
      l_i = l_i * alpha + beta;
      m_i = m_new;
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat162 out2[2] = {
        __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l),
        __floats2bfloat162_rn(acc2 * inv_l, acc3 * inv_l),
    };
    *reinterpret_cast<uint2*>(
        out + static_cast<size_t>(t) * kDraftQDim + h * kDraftHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  }
}

template <bool OUT_F16>
__global__ void swiglu_interleaved16_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M, int F) {
  int c8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
  int m = blockIdx.y;
  if (c8 >= F || m >= M) return;
  int chunk = c8 >> 4;
  int off = c8 & 15;
  const __nv_bfloat16* row = gate_up + static_cast<size_t>(m) * (2 * F) + chunk * 32 + off;
  uint4 gv = *reinterpret_cast<const uint4*>(row);
  uint4 uv = *reinterpret_cast<const uint4*>(row + 16);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
  if constexpr (OUT_F16) {
    __half2 oh[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g = __bfloat1622float2(gb[j]);
      float2 u = __bfloat1622float2(ub[j]);
      float ox = (g.x / (1.0f + expf(-g.x))) * u.x;
      float oy = (g.y / (1.0f + expf(-g.y))) * u.y;
      oh[j] = __floats2half2_rn(
          fminf(fmaxf(ox, -65504.0f), 65504.0f),
          fminf(fmaxf(oy, -65504.0f), 65504.0f));
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * F + c8) = *reinterpret_cast<const uint4*>(oh);
  } else {
    __nv_bfloat162 ob[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g = __bfloat1622float2(gb[j]);
      float2 u = __bfloat1622float2(ub[j]);
      ob[j] = __floats2bfloat162_rn(
          (g.x / (1.0f + expf(-g.x))) * u.x,
          (g.y / (1.0f + expf(-g.y))) * u.y);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * F + c8) = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void swiglu_interleaved16_quant_fp8_f19968_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    float fp8_max) {
  constexpr int F = kDraftFfnDim;
  constexpr int n_vec = F >> 3;  // 2496
  int m = blockIdx.x;
  int tid = threadIdx.x;
  const __nv_bfloat16* row_base = gate_up + static_cast<size_t>(m) * (2 * F);
  __shared__ float red[16];
  float vals[5][8];
  float amax = 0.0f;
  #pragma unroll
  for (int it = 0; it < 5; ++it) {
    int iv = tid + it * 512;
    if (iv < n_vec) {
      int c8 = iv << 3;
      const __nv_bfloat16* gr = row_base + (c8 >> 4) * 32 + (c8 & 15);
      uint4 gv = *reinterpret_cast<const uint4*>(gr);
      uint4 uv = *reinterpret_cast<const uint4*>(gr + 16);
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 g = __bfloat1622float2(gb[j]);
        float2 u = __bfloat1622float2(ub[j]);
        float ox = (g.x / (1.0f + expf(-g.x))) * u.x;
        float oy = (g.y / (1.0f + expf(-g.y))) * u.y;
        vals[it][j * 2 + 0] = ox;
        vals[it][j * 2 + 1] = oy;
        amax = fmaxf(amax, fmaxf(fabsf(ox), fabsf(oy)));
      }
    }
  }
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float inv_sc = fp8_max / red[0];
  if (tid == 0) out_sc[m] = red[0] / fp8_max;
  __nv_fp8_e4m3* dst_row = out_fp8 + static_cast<size_t>(m) * F;
  #pragma unroll
  for (int it = 0; it < 5; ++it) {
    int iv = tid + it * 512;
    if (iv < n_vec) {
      int col = iv << 3;
      uint16_t p4[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        __nv_fp8x2_e4m3 q(make_float2(vals[it][j * 2 + 0] * inv_sc, vals[it][j * 2 + 1] * inv_sc));
        p4[j] = q.__x;
      }
      *reinterpret_cast<uint2*>(dst_row + col) = *reinterpret_cast<const uint2*>(p4);
    }
  }
}

template <bool OUT_F16>
__global__ void post_norm_res_add_rmsnorm_bf16_fp32w_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual_opt,
    const float* __restrict__ post_norm_w_opt,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_residual_opt,
    __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ tap_dst_opt,
    int tap_stride,
    float post_eps,
    float eps) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  constexpr int K = kDraftDim;
  constexpr int n_blocks16 = K >> 4;  // 416
  __shared__ float red[16];
  float vals[16];
  float sq = 0.0f;
  int col = b << 4;
  if (b < n_blocks16) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K + col;
    uint4 xv0 = *reinterpret_cast<const uint4*>(xr);
    uint4 xv1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f0 = __bfloat1622float2(xb0[j]);
      float2 f1 = __bfloat1622float2(xb1[j]);
      vals[j * 2 + 0] = f0.x; vals[j * 2 + 1] = f0.y;
      vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
      sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
  }
  if (post_norm_w_opt && residual_opt) {
    float inv_p = rsqrtf(block_sum_512_d(sq, red) / static_cast<float>(K) + post_eps);
    sq = 0.0f;
    if (b < n_blocks16) {
      const __nv_bfloat16* rr = residual_opt + static_cast<size_t>(m) * K + col;
      uint4 rv0 = *reinterpret_cast<const uint4*>(rr);
      uint4 rv1 = *reinterpret_cast<const uint4*>(rr + 8);
      const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
      const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
      __nv_bfloat162 ob0[4], ob1[4];
      #pragma unroll
      for (int chunk = 0; chunk < 2; ++chunk) {
        int off = chunk << 3;
        const __nv_bfloat162* rb = (chunk == 0) ? rb0 : rb1;
        __nv_bfloat162* ob = (chunk == 0) ? ob0 : ob1;
        float4 w0 = *reinterpret_cast<const float4*>(post_norm_w_opt + col + off);
        float4 w1 = *reinterpret_cast<const float4*>(post_norm_w_opt + col + off + 4);
        float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 rf = __bfloat1622float2(rb[j]);
          float nx = __bfloat162float(__float2bfloat16_rn(vals[off + j * 2 + 0] * inv_p * ws[j * 2 + 0]));
          float ny = __bfloat162float(__float2bfloat16_rn(vals[off + j * 2 + 1] * inv_p * ws[j * 2 + 1]));
          float rx = __bfloat162float(__float2bfloat16_rn(rf.x + nx));
          float ry = __bfloat162float(__float2bfloat16_rn(rf.y + ny));
          vals[off + j * 2 + 0] = rx;
          vals[off + j * 2 + 1] = ry;
          ob[j] = __floats2bfloat162_rn(rx, ry);
          sq += rx * rx + ry * ry;
        }
      }
      if (out_residual_opt) {
        *reinterpret_cast<uint4*>(out_residual_opt + static_cast<size_t>(m) * K + col) = *reinterpret_cast<const uint4*>(ob0);
        *reinterpret_cast<uint4*>(out_residual_opt + static_cast<size_t>(m) * K + col + 8) = *reinterpret_cast<const uint4*>(ob1);
      }
      if (tap_dst_opt) {
        *reinterpret_cast<uint4*>(tap_dst_opt + static_cast<size_t>(m) * tap_stride + col) = *reinterpret_cast<const uint4*>(ob0);
        *reinterpret_cast<uint4*>(tap_dst_opt + static_cast<size_t>(m) * tap_stride + col + 8) = *reinterpret_cast<const uint4*>(ob1);
      }
    }
  }
  float inv_rms = rsqrtf(block_sum_512_d(sq, red) / static_cast<float>(K) + eps);
  if (b < n_blocks16) {
    if constexpr (OUT_F16) {
      __half2 oh0[4], oh1[4];
      #pragma unroll
      for (int chunk = 0; chunk < 2; ++chunk) {
        int off = chunk << 3;
        __half2* oh = (chunk == 0) ? oh0 : oh1;
        float4 w0 = *reinterpret_cast<const float4*>(norm_w + col + off);
        float4 w1 = *reinterpret_cast<const float4*>(norm_w + col + off + 4);
        float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float vx = vals[off + j * 2 + 0] * inv_rms * ws[j * 2 + 0];
          float vy = vals[off + j * 2 + 1] * inv_rms * ws[j * 2 + 1];
          oh[j] = __floats2half2_rn(
              fminf(fmaxf(vx, -65504.0f), 65504.0f),
              fminf(fmaxf(vy, -65504.0f), 65504.0f));
        }
      }
      *reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(m) * K + col) = *reinterpret_cast<const uint4*>(oh0);
      *reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(m) * K + col + 8) = *reinterpret_cast<const uint4*>(oh1);
    } else {
      __nv_bfloat162 ob0[4], ob1[4];
      #pragma unroll
      for (int chunk = 0; chunk < 2; ++chunk) {
        int off = chunk << 3;
        __nv_bfloat162* ob = (chunk == 0) ? ob0 : ob1;
        float4 w0 = *reinterpret_cast<const float4*>(norm_w + col + off);
        float4 w1 = *reinterpret_cast<const float4*>(norm_w + col + off + 4);
        float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          ob[j] = __floats2bfloat162_rn(
              vals[off + j * 2 + 0] * inv_rms * ws[j * 2 + 0],
              vals[off + j * 2 + 1] * inv_rms * ws[j * 2 + 1]);
        }
      }
      *reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(m) * K + col) = *reinterpret_cast<const uint4*>(ob0);
      *reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(m) * K + col + 8) = *reinterpret_cast<const uint4*>(ob1);
    }
  }
}

__global__ void swiglu_split_2d_quant_fp8_f19968_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    float fp8_max) {
  // F = 19968 -> 2496 uint4s (8 BF16s each). 512 threads * 5 iters = 2560 slots (single-pass read).
  constexpr int F = kDraftFfnDim;
  constexpr int n_vec = F >> 3;  // 2496
  int m = blockIdx.x;
  int tid = threadIdx.x;
  const __nv_bfloat16* gr_base = gate_up + static_cast<size_t>(m) * (2 * F);
  const __nv_bfloat16* ur_base = gr_base + F;

  __shared__ float red[16];
  float vals[5][8];
  float amax = 0.0f;
  #pragma unroll
  for (int it = 0; it < 5; ++it) {
    int iv = tid + it * 512;
    if (iv < n_vec) {
      int col = iv << 3;
      uint4 gv = *reinterpret_cast<const uint4*>(gr_base + col);
      uint4 uv = *reinterpret_cast<const uint4*>(ur_base + col);
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 g = __bfloat1622float2(gb[j]);
        float2 u = __bfloat1622float2(ub[j]);
        float ox = (g.x / (1.0f + expf(-g.x))) * u.x;
        float oy = (g.y / (1.0f + expf(-g.y))) * u.y;
        vals[it][j * 2 + 0] = ox;
        vals[it][j * 2 + 1] = oy;
        amax = fmaxf(amax, fmaxf(fabsf(ox), fabsf(oy)));
      }
    }
  }
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float inv_sc = fp8_max / red[0];
  if (tid == 0) out_sc[m] = red[0] / fp8_max;
  __nv_fp8_e4m3* dst_row = out_fp8 + static_cast<size_t>(m) * F;
  #pragma unroll
  for (int it = 0; it < 5; ++it) {
    int iv = tid + it * 512;
    if (iv < n_vec) {
      int col = iv << 3;
      uint16_t p4[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        __nv_fp8x2_e4m3 q(make_float2(vals[it][j * 2 + 0] * inv_sc, vals[it][j * 2 + 1] * inv_sc));
        p4[j] = q.__x;
      }
      *reinterpret_cast<uint2*>(dst_row + col) = *reinterpret_cast<const uint2*>(p4);
    }
  }
}

__global__ void dflash_conv_apply_quant_fp8_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ coeff,
    int side,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc) {
  int m = blockIdx.x;
  int group = threadIdx.x;  // 0..415 active out of 512
  __shared__ float red[16];
  float vals[16];
  float amax = 0.0f;
  int col = group * kDraftConvGroupSize;
  if (group < kDraftConvGroups) {
    const __nv_bfloat16* bk0 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 0) * kDraftDim + col;
    const __nv_bfloat16* bk1 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 1) * kDraftDim + col;
    const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * kDraftConvProjOut;
    float cm0 = __bfloat162float(cm[(side * kDraftConvTaps + 0) * kDraftConvGroups + group]);
    float cm1 = __bfloat162float(cm[(side * kDraftConvTaps + 1) * kDraftConvGroups + group]);
    const __nv_bfloat16* xcur = x + static_cast<size_t>(m) * kDraftDim + col;
    const __nv_bfloat16* xprv = (m > 0) ? (x + static_cast<size_t>(m - 1) * kDraftDim + col) : nullptr;
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
      int off = chunk << 3;
      uint4 bkv0 = *reinterpret_cast<const uint4*>(bk0 + off);
      uint4 bkv1 = *reinterpret_cast<const uint4*>(bk1 + off);
      uint4 cv = *reinterpret_cast<const uint4*>(xcur + off);
      uint4 pv = xprv ? *reinterpret_cast<const uint4*>(xprv + off) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* bk0b = reinterpret_cast<const __nv_bfloat162*>(&bkv0);
      const __nv_bfloat162* bk1b = reinterpret_cast<const __nv_bfloat162*>(&bkv1);
      const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
      const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 k0f = __bfloat1622float2(bk0b[j]);
        float2 k1f = __bfloat1622float2(bk1b[j]);
        float2 cf = __bfloat1622float2(cb[j]);
        float2 pf = xprv ? __bfloat1622float2(pb[j]) : make_float2(0.0f, 0.0f);
        float vx = (k0f.x + cm0) * cf.x + (k1f.x + cm1) * pf.x;
        float vy = (k0f.y + cm0) * cf.y + (k1f.y + cm1) * pf.y;
        vals[off + j * 2 + 0] = vx;
        vals[off + j * 2 + 1] = vy;
        amax = fmaxf(amax, fmaxf(fabsf(vx), fabsf(vy)));
      }
    }
  }
  int lane = group & 31, wid = group >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float inv_sc = 240.0f / red[0];
  if (group == 0) out_sc[m] = red[0] / 240.0f;
  if (group < kDraftConvGroups) {
    uint16_t p8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      __nv_fp8x2_e4m3 q(make_float2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc));
      p8[j] = q.__x;
    }
    *reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(m) * kDraftDim + col) =
        *reinterpret_cast<const uint4*>(p8);
  }
}

__global__ void dflash_conv_apply_add_rmsnorm_bf16w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ coeff,
    int side,
    __nv_bfloat16* __restrict__ resid_inout,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_norm,
    float eps) {
  int m = blockIdx.x;
  int group = threadIdx.x;  // 0..415 active out of 512
  __shared__ float red[16];
  float vals[16];
  float sq = 0.0f;
  int col = group * kDraftConvGroupSize;
  if (group < kDraftConvGroups) {
    const __nv_bfloat16* bk0 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 0) * kDraftDim + col;
    const __nv_bfloat16* bk1 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 1) * kDraftDim + col;
    const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * kDraftConvProjOut;
    float cm0 = __bfloat162float(cm[(side * kDraftConvTaps + 0) * kDraftConvGroups + group]);
    float cm1 = __bfloat162float(cm[(side * kDraftConvTaps + 1) * kDraftConvGroups + group]);
    const __nv_bfloat16* xcur = x + static_cast<size_t>(m) * kDraftDim + col;
    const __nv_bfloat16* xprv = (m > 0) ? (x + static_cast<size_t>(m - 1) * kDraftDim + col) : nullptr;
    __nv_bfloat16* res_ptr = resid_inout + static_cast<size_t>(m) * kDraftDim + col;
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
      int off = chunk << 3;
      uint4 bkv0 = *reinterpret_cast<const uint4*>(bk0 + off);
      uint4 bkv1 = *reinterpret_cast<const uint4*>(bk1 + off);
      uint4 cv = *reinterpret_cast<const uint4*>(xcur + off);
      uint4 pv = xprv ? *reinterpret_cast<const uint4*>(xprv + off) : make_uint4(0, 0, 0, 0);
      uint4 rv = *reinterpret_cast<const uint4*>(res_ptr + off);
      const __nv_bfloat162* bk0b = reinterpret_cast<const __nv_bfloat162*>(&bkv0);
      const __nv_bfloat162* bk1b = reinterpret_cast<const __nv_bfloat162*>(&bkv1);
      const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
      const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
      const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
      __nv_bfloat162 ob[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 k0f = __bfloat1622float2(bk0b[j]);
        float2 k1f = __bfloat1622float2(bk1b[j]);
        float2 cf = __bfloat1622float2(cb[j]);
        float2 pf = xprv ? __bfloat1622float2(pb[j]) : make_float2(0.0f, 0.0f);
        float2 rf = __bfloat1622float2(rb[j]);
        float ox = rf.x + (k0f.x + cm0) * cf.x + (k1f.x + cm1) * pf.x;
        float oy = rf.y + (k0f.y + cm0) * cf.y + (k1f.y + cm1) * pf.y;
        ob[j] = __floats2bfloat162_rn(ox, oy);
        vals[off + j * 2 + 0] = ox;
        vals[off + j * 2 + 1] = oy;
        sq += ox * ox + oy * oy;
      }
      if (out_norm != resid_inout) {
        *reinterpret_cast<uint4*>(res_ptr + off) = *reinterpret_cast<const uint4*>(ob);
      }
    }
  }
  float inv_rms = rsqrtf(block_sum_512_d(sq, red) / static_cast<float>(kDraftDim) + eps);
  if (group < kDraftConvGroups) {
    __nv_bfloat16* dst = out_norm + static_cast<size_t>(m) * kDraftDim + col;
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
      int off = chunk << 3;
      uint4 wv = *reinterpret_cast<const uint4*>(norm_w + col + off);
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
      __nv_bfloat162 ob[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        ob[j] = __floats2bfloat162_rn(
            vals[off + j * 2 + 0] * inv_rms * wf.x,
            vals[off + j * 2 + 1] * inv_rms * wf.y);
      }
      *reinterpret_cast<uint4*>(dst + off) = *reinterpret_cast<const uint4*>(ob);
    }
  }
}

__global__ void quant_fp8_rowwise_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    float fp8_max) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  constexpr int K = kDraftDim;
  constexpr int n_blocks16 = K >> 4;  // 416 <= 512
  __shared__ float red[16];
  float vals[16];
  float amax = 0.0f;
  int col = b << 4;
  if (b < n_blocks16) {
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K + col;
    uint4 xv0 = *reinterpret_cast<const uint4*>(xr);
    uint4 xv1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f0 = __bfloat1622float2(xb0[j]);
      vals[j * 2 + 0] = f0.x; vals[j * 2 + 1] = f0.y;
      amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      float2 f1 = __bfloat1622float2(xb1[j]);
      vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
      amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
  }
  int lane = b & 31, wid = b >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 16) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float inv_sc = fp8_max / red[0];
  if (b == 0) out_sc[m] = red[0] / fp8_max;
  if (b < n_blocks16) {
    uint8_t p16[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      __nv_fp8x2_e4m3 q(make_float2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc));
      uint16_t raw = q.__x;
      p16[j * 2 + 0] = static_cast<uint8_t>(raw & 0xFFu);
      p16[j * 2 + 1] = static_cast<uint8_t>(raw >> 8);
    }
    *reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(m) * K + col) =
        *reinterpret_cast<const uint4*>(p16);
  }
}

__global__ void quant_fp8_rowwise_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int M, int K, float fp8_max) {
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  __nv_fp8_e4m3* out_r = out_fp8 + static_cast<size_t>(m) * K;
  __shared__ float red[8];
  float amax = 0.0f;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(xr[c])));
  }
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float sc = red[0] / fp8_max;
  float inv_sc = fp8_max / red[0];
  if (threadIdx.x == 0) out_sc[m] = sc;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    out_r[c] = __nv_fp8_e4m3(__bfloat162float(xr[c]) * inv_sc);
  }
}

__global__ void bf16_linear_nt_small_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    int M, int N, int K) {
  constexpr int K_TILE = 256;
  __shared__ __nv_bfloat16 sX[16][K_TILE];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + wid;
  bool active = (n < N);
  const __nv_bfloat16* wr = active ? (w + static_cast<size_t>(n) * K) : nullptr;
  float acc[16];
  #pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
  int total_vec8 = M * (K_TILE >> 3);
  for (int k0 = 0; k0 < K; k0 += K_TILE) {
    for (int idx = threadIdx.x; idx < total_vec8; idx += 128) {
      int m = idx >> 5;
      int c8 = (idx & 31) << 3;
      *reinterpret_cast<uint4*>(&sX[m][c8]) =
          *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0 + c8);
    }
    __syncthreads();
    if (active) {
      uint4 wv = *reinterpret_cast<const uint4*>(wr + k0 + (lane << 3));
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float wf[8];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(wb[j]);
        wf[j * 2 + 0] = f.x; wf[j * 2 + 1] = f.y;
      }
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m < M) {
          uint4 xv = *reinterpret_cast<const uint4*>(&sX[m][lane << 3]);
          const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
          float s = acc[m];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            s += xf.x * wf[j * 2 + 0] + xf.y * wf[j * 2 + 1];
          }
          acc[m] = s;
        }
      }
    }
    __syncthreads();
  }
  if (active) {
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      if (m < M) {
        float v = warp_sum(acc[m]);
        if (lane == 0) out_f32[static_cast<size_t>(m) * N + n] = v;
      }
    }
  }
}

__global__ void bf16_linear_nt_small_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    int M, int N, int K) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + wid;
  int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  const __nv_bfloat16* wr = w + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  int k_vec = K >> 3;
  for (int i = lane; i < k_vec; i += 32) {
    int col = i << 3;
    uint4 xv = *reinterpret_cast<const uint4*>(xr + col);
    uint4 wv = *reinterpret_cast<const uint4*>(wr + col);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xb[j]);
      float2 wf = __bfloat1622float2(wb[j]);
      acc += xf.x * wf.x + xf.y * wf.y;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) out_f32[static_cast<size_t>(m) * N + n] = acc;
}

}  // namespace

static float* g_topk_tmp_vals = nullptr;
static int32_t* g_topk_tmp_ids = nullptr;
static size_t g_topk_tmp_cap = 0;

cudaError_t init_dflash_scratch() {
  if (g_df_sdpa_acc && g_df_sdpa_ml && g_df_conv_ws && g_df_conv_locks && g_topk_tmp_vals && g_topk_tmp_ids) {
    return cudaSuccess;
  }
  if (!g_df_sdpa_acc || !g_df_sdpa_ml) {
    size_t n_acc = size_t(16) * kDraftHeads * kDraftSdpaSplits * kDraftHeadDim;
    size_t n_ml = size_t(16) * kDraftHeads * kDraftSdpaSplits * 2;
    cudaError_t e1 = cudaMalloc(&g_df_sdpa_acc, n_acc * sizeof(float));
    cudaError_t e2 = cudaMalloc(&g_df_sdpa_ml, n_ml * sizeof(float));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      if (g_df_sdpa_acc) cudaFree(g_df_sdpa_acc);
      if (g_df_sdpa_ml) cudaFree(g_df_sdpa_ml);
      g_df_sdpa_acc = nullptr;
      g_df_sdpa_ml = nullptr;
      return cudaErrorMemoryAllocation;
    }
  }
  if (!g_df_conv_ws || !g_df_conv_locks) {
    size_t ws_bytes = size_t(kConvMaxBlocksN) * kDraftWsMaxSplits * 16 * 32 * sizeof(float);
    size_t lk_bytes = size_t(kConvMaxBlocksN) * sizeof(int);
    cudaError_t e1 = cudaMalloc(&g_df_conv_ws, ws_bytes);
    cudaError_t e2 = cudaMalloc(&g_df_conv_locks, lk_bytes);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      if (g_df_conv_ws) cudaFree(g_df_conv_ws);
      if (g_df_conv_locks) cudaFree(g_df_conv_locks);
      g_df_conv_ws = nullptr;
      g_df_conv_locks = nullptr;
      return cudaErrorMemoryAllocation;
    }
    cudaMemset(g_df_conv_locks, 0, lk_bytes);
  }
  if (!g_topk_tmp_vals || !g_topk_tmp_ids) {
    size_t cap = size_t(64) * 512;  // covers topk16 (32 chunks) & topk64 up to M=64 without graph-capture malloc
    cudaError_t e1 = cudaMalloc(&g_topk_tmp_vals, cap * sizeof(float));
    cudaError_t e2 = cudaMalloc(&g_topk_tmp_ids, cap * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      if (g_topk_tmp_vals) cudaFree(g_topk_tmp_vals);
      if (g_topk_tmp_ids) cudaFree(g_topk_tmp_ids);
      g_topk_tmp_vals = nullptr;
      g_topk_tmp_ids = nullptr;
      return cudaErrorMemoryAllocation;
    }
    g_topk_tmp_cap = cap;
  }
  return cudaSuccess;
}

cudaError_t rmsnorm_bf16w(
    const __nv_bfloat16* x, const __nv_bfloat16* weight_bf16, __nv_bfloat16* out,
    int M, int K, float eps, cudaStream_t stream) {
  if (!x || !weight_bf16 || !out || M <= 0) return cudaErrorInvalidValue;
  if (K == kDraftDim) {
    rmsnorm_bf16w_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
        x, weight_bf16, out, eps);
    return cudaGetLastError();
  }
  rmsnorm_bf16w_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(x, weight_bf16, out, M, K, eps);
  return cudaGetLastError();
}

cudaError_t swiglu_fp32_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int64_t numel, cudaStream_t stream) {
  if (!gate || !up || !out || numel <= 0) return cudaErrorInvalidValue;
  int blocks = static_cast<int>((numel + 255) / 256);
  swiglu_fp32_bf16_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, numel);
  return cudaGetLastError();
}

cudaError_t swiglu_split_2d_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int M, int F, cudaStream_t stream) {
  if (!gate_up || !out || M <= 0 || F <= 0 || (F % 8) != 0) return cudaErrorInvalidValue;
  dim3 grid(static_cast<unsigned>(((F >> 3) + 255) / 256), static_cast<unsigned>(M));
  swiglu_split_2d_vec8_bf16_kernel<<<grid, 256, 0, stream>>>(gate_up, out, M, F);
  return cudaGetLastError();
}

cudaError_t swiglu_split_2d_quant_fp8(
    const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_sc,
    int M, int F, cudaStream_t stream) {
  if (!gate_up || !out_fp8 || !out_sc || M <= 0 || F != kDraftFfnDim) return cudaErrorInvalidValue;
  float fp8_max = (M >= 128 && get_marlin_prefill_f16acc_enabled()) ? 16.0f : 240.0f;
  swiglu_split_2d_quant_fp8_f19968_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      gate_up, out_fp8, out_sc, fp8_max);
  return cudaGetLastError();
}

cudaError_t swiglu_interleaved16_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int M, int F, cudaStream_t stream, bool out_f16) {
  if (!gate_up || !out || M <= 0 || F <= 0 || (F % 16) != 0) return cudaErrorInvalidValue;
  dim3 grid(static_cast<unsigned>(((F >> 3) + 255) / 256), static_cast<unsigned>(M));
  if (out_f16) {
    swiglu_interleaved16_bf16_kernel<true><<<grid, 256, 0, stream>>>(gate_up, out, M, F);
  } else {
    swiglu_interleaved16_bf16_kernel<false><<<grid, 256, 0, stream>>>(gate_up, out, M, F);
  }
  return cudaGetLastError();
}

cudaError_t swiglu_interleaved16_quant_fp8(
    const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_sc,
    int M, int F, cudaStream_t stream) {
  if (!gate_up || !out_fp8 || !out_sc || M <= 0 || F != kDraftFfnDim) return cudaErrorInvalidValue;
  float fp8_max = (M >= 128 && get_marlin_prefill_f16acc_enabled()) ? 16.0f : 240.0f;
  swiglu_interleaved16_quant_fp8_f19968_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      gate_up, out_fp8, out_sc, fp8_max);
  return cudaGetLastError();
}

cudaError_t post_norm_res_add_rmsnorm_bf16_fp32w(
    const __nv_bfloat16* x, const __nv_bfloat16* residual_opt,
    const float* post_norm_w_opt, const float* norm_w,
    __nv_bfloat16* out_residual_opt, __nv_bfloat16* out_norm,
    __nv_bfloat16* tap_dst_opt, int tap_stride,
    int M, int K, float post_eps, float eps, cudaStream_t stream, bool out_f16) {
  if (!x || !norm_w || !out_norm || M <= 0 || K != kDraftDim) return cudaErrorInvalidValue;
  if (out_f16) {
    post_norm_res_add_rmsnorm_bf16_fp32w_k6656_kernel<true><<<static_cast<unsigned>(M), 512, 0, stream>>>(
        x, residual_opt, post_norm_w_opt, norm_w, out_residual_opt, out_norm, tap_dst_opt, tap_stride, post_eps, eps);
  } else {
    post_norm_res_add_rmsnorm_bf16_fp32w_k6656_kernel<false><<<static_cast<unsigned>(M), 512, 0, stream>>>(
        x, residual_opt, post_norm_w_opt, norm_w, out_residual_opt, out_norm, tap_dst_opt, tap_stride, post_eps, eps);
  }
  return cudaGetLastError();
}

cudaError_t dflash_conv_apply_quant_fp8_k6656(
    const __nv_bfloat16* x, const __nv_bfloat16* base_kernel, const __nv_bfloat16* coeff,
    int side, __nv_fp8_e4m3* out_fp8, float* out_sc, int M, cudaStream_t stream) {
  if (!x || !base_kernel || !coeff || !out_fp8 || !out_sc || M <= 0 || (side != 0 && side != 1)) {
    return cudaErrorInvalidValue;
  }
  dflash_conv_apply_quant_fp8_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, base_kernel, coeff, side, out_fp8, out_sc);
  return cudaGetLastError();
}

cudaError_t dflash_conv_apply_add_rmsnorm_bf16w(
    const __nv_bfloat16* x, const __nv_bfloat16* base_kernel, const __nv_bfloat16* coeff,
    int side, __nv_bfloat16* resid_inout, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_norm, int M, float eps, cudaStream_t stream) {
  if (!x || !base_kernel || !coeff || !resid_inout || !norm_w || !out_norm || M <= 0 ||
      (side != 0 && side != 1)) {
    return cudaErrorInvalidValue;
  }
  dflash_conv_apply_add_rmsnorm_bf16w_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, base_kernel, coeff, side, resid_inout, norm_w, out_norm, eps);
  return cudaGetLastError();
}

cudaError_t add_inplace_bf16(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
  if (!dst || !src || numel <= 0) return cudaErrorInvalidValue;
  if ((numel & 7) == 0) {
    int64_t n_vec = numel >> 3;
    int blocks = static_cast<int>((n_vec + 255) / 256);
    add_inplace_vec8_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, n_vec);
    return cudaGetLastError();
  }
  int blocks = static_cast<int>((numel + 255) / 256);
  add_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, numel);
  return cudaGetLastError();
}

cudaError_t int8_w8a16_conv_mm(
    const __nv_bfloat16* x, const int8_t* q, const __nv_bfloat16* scale, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t stream) {
  if (!x || !q || !scale || !out || M <= 0 || (N % 4) != 0 || (K % 8) != 0) {
    return cudaErrorInvalidValue;
  }
  if (M <= 16 && (N % 16) == 0 && (N / 16) <= kConvMaxBlocksN && (K % 128) == 0 &&
      g_df_conv_ws && g_df_conv_locks) {
    dim3 grid(static_cast<unsigned>(N / 16), kConvSplitK);
    int8_w8a16_conv_mm_bn32_sk8_s2_kernel<<<grid, 64, 0, stream>>>(
        x, q, scale, g_df_conv_ws, g_df_conv_locks, out, M, N, K);
    return cudaGetLastError();
  }
  if (M <= 16 && (N % 8) == 0 && (K % 256) == 0) {
    int8_w8a16_conv_mm_bf16mma_m16_kernel<<<static_cast<unsigned>(N / 8), 128, 0, stream>>>(
        x, q, scale, out, M, N, K);
    return cudaGetLastError();
  }
  if (M <= 16 && (K % 256) == 0) {
    int8_w8a16_conv_mm_m16_kernel<<<static_cast<unsigned>(N / 4), 128, 0, stream>>>(
        x, q, scale, out, M, N, K);
    return cudaGetLastError();
  }
  dim3 grid(static_cast<unsigned>(N / 4), static_cast<unsigned>(M));
  int8_w8a16_conv_mm_kernel<<<grid, 128, 0, stream>>>(x, q, scale, out, M, N, K);
  return cudaGetLastError();
}

cudaError_t dflash_grouped_conv_apply(
    const __nv_bfloat16* x, const __nv_bfloat16* base_kernel, const __nv_bfloat16* coeff,
    int side, __nv_bfloat16* out, int M, cudaStream_t stream) {
  if (!x || !base_kernel || !coeff || !out || M <= 0 || (side != 0 && side != 1)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid((kDraftConvGroups + 255) / 256, static_cast<unsigned>(M));
  dflash_grouped_conv_apply_kernel<<<grid, 256, 0, stream>>>(x, base_kernel, coeff, side, out, M);
  return cudaGetLastError();
}

cudaError_t dflash_k_norm_rope_write_bf16(
    const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, const __nv_bfloat16* k_norm_w,
    const float* inv_freq, int ctx_start, int cache_cap,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int n_new, cudaStream_t stream) {
  if (!k_in || !v_in || !k_norm_w || !inv_freq || !k_cache || !v_cache || n_new <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid((kDraftKvHeads + 3) / 4, static_cast<unsigned>(n_new));
  dflash_k_norm_rope_write_kernel<<<grid, 128, 0, stream>>>(
      k_in, v_in, k_norm_w, inv_freq, nullptr, ctx_start, cache_cap, k_cache, v_cache, n_new);
  return cudaGetLastError();
}

cudaError_t dflash_k_norm_rope_write_bf16_dptr(
    const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, const __nv_bfloat16* k_norm_w,
    const float* inv_freq, const int32_t* d_ctx_start, int cache_cap,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int n_new, cudaStream_t stream,
    int kv_row_stride) {
  if (!k_in || !v_in || !k_norm_w || !inv_freq || !d_ctx_start || !k_cache || !v_cache || n_new <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid((kDraftKvHeads + 3) / 4, static_cast<unsigned>(n_new));
  dflash_k_norm_rope_write_kernel<<<grid, 128, 0, stream>>>(
      k_in, v_in, k_norm_w, inv_freq, d_ctx_start, 0, cache_cap, k_cache, v_cache, n_new, kv_row_stride);
  return cudaGetLastError();
}

cudaError_t dflash_blk_qk_norm_rope_bf16(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* inv_freq, int total_ctx,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, int T, cudaStream_t stream) {
  if (!q_in || !k_in || !q_norm_w || !k_norm_w || !inv_freq || !q_out || !k_out || T <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid((kDraftHeads + kDraftKvHeads + 3) / 4, static_cast<unsigned>(T));
  dflash_blk_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(
      q_in, k_in, q_norm_w, k_norm_w, inv_freq, nullptr, total_ctx, q_out, k_out, T);
  return cudaGetLastError();
}

cudaError_t dflash_blk_qk_norm_rope_bf16_dptr(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* inv_freq, const int32_t* d_total_ctx,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, int T, cudaStream_t stream,
    int k_row_stride) {
  if (!q_in || !k_in || !q_norm_w || !k_norm_w || !inv_freq || !d_total_ctx || !q_out || !k_out || T <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid((kDraftHeads + kDraftKvHeads + 3) / 4, static_cast<unsigned>(T));
  dflash_blk_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(
      q_in, k_in, q_norm_w, k_norm_w, inv_freq, d_total_ctx, 0, q_out, k_out, T, k_row_stride);
  return cudaGetLastError();
}

cudaError_t dflash_sdpa_noncausal_bf16(
    const __nv_bfloat16* q_blk, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    int total_ctx, int cache_cap, int window_size,
    __nv_bfloat16* out, int T, cudaStream_t stream) {
  if (!q_blk || !k_cache || !v_cache || !k_blk || !v_blk || !out || T <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(kDraftKvHeads, static_cast<unsigned>((T + 1) / 2));
  dflash_sdpa_noncausal_bf16_kernel<<<grid, 256, 0, stream>>>(
      q_blk, k_cache, v_cache, k_blk, v_blk, nullptr, total_ctx, cache_cap, window_size, out, T);
  return cudaGetLastError();
}

cudaError_t dflash_sdpa_noncausal_bf16_dptr(
    const __nv_bfloat16* q_blk, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const int32_t* d_total_ctx, int cache_cap, int window_size,
    __nv_bfloat16* out, int T, cudaStream_t stream,
    int v_row_stride) {
  if (!q_blk || !k_cache || !v_cache || !k_blk || !v_blk || !d_total_ctx || !out || T <= 0) {
    return cudaErrorInvalidValue;
  }
  if (T <= 16) {
    // Lazily allocate persistent Split-KV scratch (4 MB) only outside graph capture.
    if (!g_df_sdpa_acc) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
        size_t n_acc = size_t(16) * kDraftHeads * kDraftSdpaSplits * kDraftHeadDim;
        size_t n_ml = size_t(16) * kDraftHeads * kDraftSdpaSplits * 2;
        if (cudaMalloc(&g_df_sdpa_acc, n_acc * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&g_df_sdpa_ml, n_ml * sizeof(float)) != cudaSuccess) {
          g_df_sdpa_acc = nullptr; g_df_sdpa_ml = nullptr;
        }
      }
    }
    if (g_df_sdpa_acc && g_df_sdpa_ml) {
      dim3 grid(kDraftKvHeads, kDraftSdpaSplits);
      dflash_sdpa_splitkv_bf16_mma_kernel<<<grid, 128, 0, stream>>>(
          q_blk, k_cache, v_cache, k_blk, v_blk, d_total_ctx, 0, cache_cap, window_size,
          g_df_sdpa_acc, g_df_sdpa_ml, T, v_row_stride);
      dim3 grid_c(kDraftHeads, static_cast<unsigned>(T));
      dflash_sdpa_splitkv_combine_kernel<<<grid_c, 32, 0, stream>>>(
          g_df_sdpa_acc, g_df_sdpa_ml, out, T);
      return cudaGetLastError();
    }
    dflash_sdpa_noncausal_bf16_mma_kernel<<<kDraftKvHeads, 128, 0, stream>>>(
        q_blk, k_cache, v_cache, k_blk, v_blk, d_total_ctx, 0, cache_cap, window_size, out, T, v_row_stride);
    return cudaGetLastError();
  }
  dim3 grid(kDraftKvHeads, static_cast<unsigned>((T + 1) / 2));
  dflash_sdpa_noncausal_bf16_kernel<<<grid, 256, 0, stream>>>(
      q_blk, k_cache, v_cache, k_blk, v_blk, d_total_ctx, 0, cache_cap, window_size, out, T);
  return cudaGetLastError();
}

cudaError_t quant_fp8_rowwise_bf16(
    const __nv_bfloat16* x, __nv_fp8_e4m3* out_fp8, float* out_sc,
    int M, int K, cudaStream_t stream) {
  if (!x || !out_fp8 || !out_sc || M <= 0 || K <= 0) return cudaErrorInvalidValue;
  float fp8_max = (M >= 128 && get_marlin_prefill_f16acc_enabled()) ? 16.0f : 240.0f;
  if (K == kDraftDim) {
    quant_fp8_rowwise_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(x, out_fp8, out_sc, fp8_max);
    return cudaGetLastError();
  }
  quant_fp8_rowwise_bf16_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(x, out_fp8, out_sc, M, K, fp8_max);
  return cudaGetLastError();
}

// Fast BF16-MMA Split-K GEMM for small-N candidate selector hproj (M <= 16, N % 32 == 0, K % 64 == 0).
template <int WARPS, int K_TILE, int STAGES, int SK>
__global__ void bf16_linear_nt_bf16mma_sk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ ws,
    int* __restrict__ lk,
    float* __restrict__ out_f32,
    int M, int N, int K) {
  constexpr int BN = WARPS * 8;
  constexpr int TH = WARPS * 32;
  constexpr int LD = K_TILE + 8;
  extern __shared__ __nv_bfloat16 sm[];
  __nv_bfloat16* sX = sm;
  __nv_bfloat16* sW = sm + STAGES * 16 * LD;
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tid = lane & 3;
  int bx = blockIdx.x, sp = blockIdx.y, n_base = bx * BN;
  int n_tiles = K / K_TILE, per = (n_tiles + SK - 1) / SK;
  int kt0 = sp * per, kt1 = min(n_tiles, kt0 + per);
  auto issue = [&](int kt, int st) {
    if (kt >= kt1) return;
    int k0 = kt * K_TILE;
    constexpr int u4 = K_TILE / 8;
    for (int idx = threadIdx.x; idx < 16 * u4; idx += TH) {
      int r = idx / u4, c = (idx % u4) << 3;
      if (r < M) {
        df_cp_async_16B(sX + st * 16 * LD + r * LD + c, x + static_cast<size_t>(r) * K + k0 + c);
      } else {
        *reinterpret_cast<uint4*>(sX + st * 16 * LD + r * LD + c) = make_uint4(0, 0, 0, 0);
      }
    }
    for (int idx = threadIdx.x; idx < BN * u4; idx += TH) {
      int r = idx / u4, c = (idx % u4) << 3;
      df_cp_async_16B(sW + st * BN * LD + r * LD + c, w + static_cast<size_t>(n_base + r) * K + k0 + c);
    }
  };
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue(kt0 + s, s);
    df_cp_async_commit();
  }
  int cnt = max(0, kt1 - kt0);
  for (int it = 0; it < cnt; ++it) {
    int cur = it % STAGES;
    issue(kt0 + it + STAGES - 1, (it + STAGES - 1) % STAGES);
    df_cp_async_commit();
    df_cp_async_wait<STAGES - 1>();
    __syncthreads();
    const __nv_bfloat16* cx = sX + cur * 16 * LD;
    const __nv_bfloat16* cw = sW + cur * BN * LD;
    #pragma unroll
    for (int ks = 0; ks < K_TILE / 16; ++ks) {
      int kc = ks * 16 + tid * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(cx + grp * LD + kc);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(cx + (grp + 8) * LD + kc);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(cx + grp * LD + kc + 8);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(cx + (grp + 8) * LD + kc + 8);
      int wr = wid * 8 + grp;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(cw + wr * LD + kc);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(cw + wr * LD + kc + 8);
      df_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }
  df_cp_async_wait<0>();
  float* dst = ws + (static_cast<size_t>(bx) * SK + sp) * (16 * BN) + (wid * 32 + lane) * 4;
  dst[0] = d0; dst[1] = d1; dst[2] = d2; dst[3] = d3;
  __threadfence();
  __syncthreads();
  __shared__ bool last;
  if (threadIdx.x == 0) {
    last = (atomicAdd(&lk[bx], 1) == SK - 1);
    if (last) lk[bx] = 0;
  }
  __syncthreads();
  if (last) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SK; ++s) {
      const float* src = ws + (static_cast<size_t>(bx) * SK + s) * (16 * BN) + (wid * 32 + lane) * 4;
      s0 += __ldcg(&src[0]); s1 += __ldcg(&src[1]); s2 += __ldcg(&src[2]); s3 += __ldcg(&src[3]);
    }
    int c0 = n_base + wid * 8 + tid * 2;
    if (grp < M) {
      out_f32[static_cast<size_t>(grp) * N + c0] = s0;
      out_f32[static_cast<size_t>(grp) * N + c0 + 1] = s1;
    }
    if (grp + 8 < M) {
      out_f32[static_cast<size_t>(grp + 8) * N + c0] = s2;
      out_f32[static_cast<size_t>(grp + 8) * N + c0 + 1] = s3;
    }
  }
}

cudaError_t bf16_linear_nt_small(
    const __nv_bfloat16* x, const __nv_bfloat16* w, float* out_f32,
    int M, int N, int K, cudaStream_t stream) {
  if (!x || !w || !out_f32 || M <= 0 || (N % 4) != 0 || (K % 8) != 0) return cudaErrorInvalidValue;
  if (M <= 16 && (N % 32) == 0 && (N / 32) <= kConvMaxBlocksN && (K % 64) == 0 &&
      (K / 64) >= kHprojSplitK && g_df_conv_ws && g_df_conv_locks) {
    size_t smem = 2ULL * (16 * 72 + 32 * 72) * sizeof(__nv_bfloat16);
    dim3 grid(static_cast<unsigned>(N / 32), kHprojSplitK);
    bf16_linear_nt_bf16mma_sk_kernel<4, 64, 2, kHprojSplitK><<<grid, 128, smem, stream>>>(
        x, w, g_df_conv_ws, g_df_conv_locks, out_f32, M, N, K);
    return cudaGetLastError();
  }
  if (M <= 16 && (K % 256) == 0) {
    bf16_linear_nt_small_m16_kernel<<<static_cast<unsigned>(N / 4), 128, 0, stream>>>(
        x, w, out_f32, M, N, K);
    return cudaGetLastError();
  }
  dim3 grid(static_cast<unsigned>(N / 4), static_cast<unsigned>(M));
  bf16_linear_nt_small_kernel<<<grid, 128, 0, stream>>>(x, w, out_f32, M, N, K);
  return cudaGetLastError();
}

// Exact zero-stack-frame 2-stage vectorized topk=16:
//   Stage 1: grid=(8, M) -> 120 blocks at M=15 saturating RTX 5080! Each thread scans 1/8th
//            of V with uint4 loads (L1-resident), runs 16 rounds of fast block_argmax where
//            ONLY the 1 winning thread rescans its tiny ~99-elem stripe.
//   Stage 2: grid=(M) -> exact block_argmax over the 8*16 = 128 candidates.
__device__ __forceinline__ void block_argmax_256(
    float val, int32_t idx, float* bv, int32_t* bi, float& out_v, int32_t& out_i) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
  }
  if (lane == 0) { bv[wid] = val; bi[wid] = idx; }
  __syncthreads();
  if (wid == 0) {
    float fv = (lane < 8) ? bv[lane] : -INFINITY;
    int32_t fi = (lane < 8) ? bi[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
      int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) { bv[0] = fv; bi[0] = fi; }
  }
  __syncthreads();
  out_v = bv[0];
  out_i = bi[0];
}

__device__ __forceinline__ void scan_stripe_next_best(
    const __nv_bfloat16* row, int c_start, int c_end, int V,
    bool has_cap, float cap_v, int32_t cap_i,
    float& best_v, int32_t& best_i) {
  best_v = -INFINITY;
  best_i = 0;
  int v_start = c_start >> 3;
  int v_end = min(c_end, V) >> 3;
  for (int iv = v_start + threadIdx.x; iv < v_end; iv += blockDim.x) {
    int col = iv << 3;
    uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b2[j]);
      int32_t i0 = col + j * 2;
      int32_t i1 = i0 + 1;
      if ((!has_cap || f.x < cap_v || (f.x == cap_v && i0 > cap_i)) &&
          (f.x > best_v || (f.x == best_v && i0 < best_i))) {
        best_v = f.x; best_i = i0;
      }
      if ((!has_cap || f.y < cap_v || (f.y == cap_v && i1 > cap_i)) &&
          (f.y > best_v || (f.y == best_v && i1 < best_i))) {
        best_v = f.y; best_i = i1;
      }
    }
  }
  int tail0 = (v_end << 3);
  if (tail0 < min(c_end, V)) {
    for (int col = tail0 + threadIdx.x; col < min(c_end, V); col += blockDim.x) {
      float f = __bfloat162float(row[col]);
      if ((!has_cap || f < cap_v || (f == cap_v && col > cap_i)) &&
          (f > best_v || (f == best_v && col < best_i))) {
        best_v = f; best_i = col;
      }
    }
  }
}

__global__ void topk16_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int M, int V, int stride_v, int chunk_elems, int n_chunks,
    float* __restrict__ tmp_vals,
    int32_t* __restrict__ tmp_ids) {
  int ch = blockIdx.x;
  int m = blockIdx.y;
  if (m >= M) return;
  int c_start = ch * chunk_elems;
  int c_end = c_start + chunk_elems;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * stride_v;

  __shared__ float bv[8];
  __shared__ int32_t bi[8];

  float my_v = -INFINITY;
  int32_t my_i = 0;
  scan_stripe_next_best(row, c_start, c_end, V, false, 0.0f, 0, my_v, my_i);

  size_t out_off = (static_cast<size_t>(m) * n_chunks + ch) * 16;
  for (int k = 0; k < 16; ++k) {
    float gv = -INFINITY;
    int32_t gi = 0;
    block_argmax_256(my_v, my_i, bv, bi, gv, gi);
    if (threadIdx.x == 0) {
      tmp_vals[out_off + k] = gv;
      tmp_ids[out_off + k] = gi;
    }
    if (k < 15 && my_i == gi && my_v == gv) {
      scan_stripe_next_best(row, c_start, c_end, V, true, gv, gi, my_v, my_i);
    }
  }
}

__global__ void topk16_bf16_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const int32_t* __restrict__ tmp_ids,
    int M, int n_cand,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  if (m >= M) return;
  const float* rv = tmp_vals + static_cast<size_t>(m) * n_cand;
  const int32_t* ri = tmp_ids + static_cast<size_t>(m) * n_cand;
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int tid = threadIdx.x;
  float my_v = (tid < n_cand) ? rv[tid] : -INFINITY;
  int32_t my_i = (tid < n_cand) ? ri[tid] : 0;
  for (int k = 0; k < 16; ++k) {
    float gv = -INFINITY;
    int32_t gi = 0;
    block_argmax_256(my_v, my_i, bv, bi, gv, gi);
    if (tid == 0) {
      out_vals[static_cast<size_t>(m) * 16 + k] = gv;
      out_ids[static_cast<size_t>(m) * 16 + k] = gi;
    }
    if (tid < n_cand && my_i == gi && my_v == gv) {
      my_v = -INFINITY;
    }
  }
}

__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t h) {
  uint16_t mask = (h & 0x8000u) ? 0xFFFFu : 0x8000u;
  return h ^ mask;
}

__device__ __forceinline__ float ord_to_f32(uint16_t o) {
  uint16_t h = (o & 0x8000u) ? (o ^ 0x8000u) : (o ^ 0xFFFFu);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}

__device__ __forceinline__ void block_argmax_128_ord(
    uint32_t val, int32_t idx, uint32_t* bv, int32_t* bi, uint32_t& out_v, int32_t& out_i) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
  }
  if (lane == 0) { bv[wid] = val; bi[wid] = idx; }
  __syncthreads();
  if (wid == 0) {
    uint32_t fv = (lane < 4) ? bv[lane] : 0u;
    int32_t fi = (lane < 4) ? bi[lane] : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
      uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
      int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) { bv[0] = fv; bi[0] = fi; }
  }
  __syncthreads();
  out_v = bv[0];
  out_i = bi[0];
}

// 1-pass exact register topk16 stage 1 (32 chunks x 128 threads x <=32 elems -> covers V <= 131072).
__global__ void topk16_bf16_reg_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int M, int V, int stride_v, int chunk_elems, int n_chunks,
    float* __restrict__ tmp_vals,
    int32_t* __restrict__ tmp_ids) {
  int ch = blockIdx.x, m = blockIdx.y;
  if (m >= M) return;
  int c0 = ch * chunk_elems;
  int c1 = min(V, c0 + chunk_elems);
  const uint16_t* row = reinterpret_cast<const uint16_t*>(logits + static_cast<size_t>(m) * stride_v);
  uint16_t vals[32];
  int v0 = c0 >> 3;
  int v1 = c1 >> 3;
  uint32_t my_v = 0u;
  int32_t my_i = 0x7FFFFFFF;
  int my_slot = -1;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    int iv = v0 + threadIdx.x + it * 128;
    if (iv < v1) {
      uint4 v = *reinterpret_cast<const uint4*>(row + (iv << 3));
      const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint16_t o = bf16_to_ord(h[j]);
        vals[it * 8 + j] = o;
        int32_t oi = (iv << 3) + j;
        if (o > my_v || (o == my_v && oi < my_i)) { my_v = o; my_i = oi; my_slot = it * 8 + j; }
      }
    }
  }
  int tail0 = v1 << 3;
  int tail_n = c1 - tail0;
  int32_t tail_i = -1;
  uint16_t tail_v = 0u;
  if (tail_n > 0 && threadIdx.x < tail_n) {
    tail_i = tail0 + threadIdx.x;
    tail_v = bf16_to_ord(row[tail_i]);
    if (tail_v > my_v || (tail_v == my_v && tail_i < my_i)) { my_v = tail_v; my_i = tail_i; my_slot = 32; }
  }
  __shared__ uint32_t bv[4];
  __shared__ int32_t bi[4];
  size_t out_off = (static_cast<size_t>(m) * n_chunks + ch) * 16;
  for (int k = 0; k < 16; ++k) {
    uint32_t gv = 0u;
    int32_t gi = 0x7FFFFFFF;
    block_argmax_128_ord(my_v, my_i, bv, bi, gv, gi);
    if (threadIdx.x == 0) {
      tmp_vals[out_off + k] = ord_to_f32(static_cast<uint16_t>(gv));
      tmp_ids[out_off + k] = gi;
    }
    if (k < 15 && my_i == gi) {
      if (my_slot == 32) {
        tail_i = -1;
      } else if (my_slot >= 0) {
        vals[my_slot] = 0u;
      }
      my_v = 0u;
      my_i = 0x7FFFFFFF;
      my_slot = -1;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int iv = v0 + threadIdx.x + it * 128;
        if (iv < v1) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t ov = vals[it * 8 + j];
            int32_t oi = (iv << 3) + j;
            if (ov > my_v || (ov == my_v && oi < my_i)) { my_v = ov; my_i = oi; my_slot = it * 8 + j; }
          }
        }
      }
      if (tail_i >= 0 && (tail_v > my_v || (tail_v == my_v && tail_i < my_i))) {
        my_v = tail_v; my_i = tail_i; my_slot = 32;
      }
    }
  }
}

__global__ void topk16_bf16_stage2_256_512_kernel(
    const float* __restrict__ tmp_vals,
    const int32_t* __restrict__ tmp_ids,
    int M, int n_cand,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  if (m >= M) return;
  const float* rv = tmp_vals + static_cast<size_t>(m) * n_cand;
  const int32_t* ri = tmp_ids + static_cast<size_t>(m) * n_cand;
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int tid = threadIdx.x;
  float v0 = (tid < n_cand) ? rv[tid] : -INFINITY;
  int32_t i0 = (tid < n_cand) ? ri[tid] : 0;
  float v1 = (tid + 256 < n_cand) ? rv[tid + 256] : -INFINITY;
  int32_t i1 = (tid + 256 < n_cand) ? ri[tid + 256] : 0;
  for (int k = 0; k < 16; ++k) {
    float my_v = v0;
    int32_t my_i = i0;
    if (v1 > my_v || (v1 == my_v && i1 < my_i)) { my_v = v1; my_i = i1; }
    float gv = -INFINITY;
    int32_t gi = 0;
    block_argmax_256(my_v, my_i, bv, bi, gv, gi);
    if (tid == 0) {
      out_vals[static_cast<size_t>(m) * 16 + k] = gv;
      out_ids[static_cast<size_t>(m) * 16 + k] = gi;
    }
    if (i0 == gi && v0 == gv) v0 = -INFINITY;
    if (i1 == gi && v1 == gv) v1 = -INFINITY;
  }
}

cudaError_t topk16_bf16(
    const __nv_bfloat16* logits, int M, int V, int stride_v,
    float* out_vals, int32_t* out_ids, cudaStream_t stream) {
  if (!logits || !out_vals || !out_ids || M <= 0 || V < 16) return cudaErrorInvalidValue;
  if (V <= 131072 && (V % 8) == 0) {
    constexpr int kChunks = 32;
    size_t need = static_cast<size_t>(M) * kChunks * 16;
    if (need > g_topk_tmp_cap) {
      if (g_topk_tmp_vals) cudaFree(g_topk_tmp_vals);
      if (g_topk_tmp_ids) cudaFree(g_topk_tmp_ids);
      cudaError_t e1 = cudaMalloc(&g_topk_tmp_vals, need * sizeof(float));
      cudaError_t e2 = cudaMalloc(&g_topk_tmp_ids, need * sizeof(int32_t));
      if (e1 != cudaSuccess || e2 != cudaSuccess) return cudaErrorMemoryAllocation;
      g_topk_tmp_cap = need;
    }
    int chunk_elems = (((V + kChunks - 1) / kChunks) + 7) & ~7;
    dim3 grid(kChunks, static_cast<unsigned>(M));
    topk16_bf16_reg_stage1_kernel<<<grid, 128, 0, stream>>>(
        logits, M, V, stride_v, chunk_elems, kChunks, g_topk_tmp_vals, g_topk_tmp_ids);
    topk16_bf16_stage2_256_512_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        g_topk_tmp_vals, g_topk_tmp_ids, M, kChunks * 16, out_vals, out_ids);
    return cudaGetLastError();
  }
  constexpr int kChunks = 8;
  size_t need = static_cast<size_t>(M) * kChunks * 16;
  if (need > g_topk_tmp_cap) {
    if (g_topk_tmp_vals) cudaFree(g_topk_tmp_vals);
    if (g_topk_tmp_ids) cudaFree(g_topk_tmp_ids);
    cudaError_t e1 = cudaMalloc(&g_topk_tmp_vals, need * sizeof(float));
    cudaError_t e2 = cudaMalloc(&g_topk_tmp_ids, need * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) return cudaErrorMemoryAllocation;
    g_topk_tmp_cap = need;
  }
  int chunk_elems = (((V + kChunks - 1) / kChunks) + 7) & ~7;
  dim3 grid(kChunks, static_cast<unsigned>(M));
  topk16_bf16_stage1_kernel<<<grid, 256, 0, stream>>>(
      logits, M, V, stride_v, chunk_elems, kChunks, g_topk_tmp_vals, g_topk_tmp_ids);
  topk16_bf16_stage2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      g_topk_tmp_vals, g_topk_tmp_ids, M, kChunks * 16, out_vals, out_ids);
  return cudaGetLastError();
}

// Per-row top-k=64 via 8 shards x 32 candidates -> exact stage-2 top-64 (zero stack frames).
__global__ void topk64_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int M, int V, int stride_v, int chunk_elems, int n_chunks,
    float* __restrict__ tmp_vals,
    int32_t* __restrict__ tmp_ids) {
  int ch = blockIdx.x;
  int m = blockIdx.y;
  if (m >= M) return;
  int c_start = ch * chunk_elems;
  int c_end = c_start + chunk_elems;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * stride_v;
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  float my_v = -INFINITY;
  int32_t my_i = 0;
  scan_stripe_next_best(row, c_start, c_end, V, false, 0.0f, 0, my_v, my_i);
  size_t out_off = (static_cast<size_t>(m) * n_chunks + ch) * 32;
  for (int k = 0; k < 32; ++k) {
    float gv = -INFINITY;
    int32_t gi = 0;
    block_argmax_256(my_v, my_i, bv, bi, gv, gi);
    if (threadIdx.x == 0) {
      tmp_vals[out_off + k] = gv;
      tmp_ids[out_off + k] = gi;
    }
    if (k < 31 && my_i == gi && my_v == gv) {
      scan_stripe_next_best(row, c_start, c_end, V, true, gv, gi, my_v, my_i);
    }
  }
}

__global__ void topk64_bf16_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const int32_t* __restrict__ tmp_ids,
    int M, int n_cand,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  if (m >= M) return;
  const float* rv = tmp_vals + static_cast<size_t>(m) * n_cand;
  const int32_t* ri = tmp_ids + static_cast<size_t>(m) * n_cand;
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int tid = threadIdx.x;
  float my_v = (tid < n_cand) ? rv[tid] : -INFINITY;
  int32_t my_i = (tid < n_cand) ? ri[tid] : 0;
  for (int k = 0; k < 64; ++k) {
    float gv = -INFINITY;
    int32_t gi = 0;
    block_argmax_256(my_v, my_i, bv, bi, gv, gi);
    if (tid == 0) {
      out_vals[static_cast<size_t>(m) * 64 + k] = gv;
      out_ids[static_cast<size_t>(m) * 64 + k] = gi;
    }
    if (tid < n_cand && my_i == gi && my_v == gv) {
      my_v = -INFINITY;
    }
  }
}

cudaError_t topk64_bf16(
    const __nv_bfloat16* logits, int M, int V, int stride_v,
    float* out_vals, int32_t* out_ids, cudaStream_t stream) {
  if (!logits || !out_vals || !out_ids || M <= 0 || V < 64) return cudaErrorInvalidValue;
  constexpr int kChunks = 8;
  size_t need = static_cast<size_t>(M) * kChunks * 32;  // 256 candidates/row
  if (need > g_topk_tmp_cap) {
    if (g_topk_tmp_vals) cudaFree(g_topk_tmp_vals);
    if (g_topk_tmp_ids) cudaFree(g_topk_tmp_ids);
    cudaError_t e1 = cudaMalloc(&g_topk_tmp_vals, need * sizeof(float));
    cudaError_t e2 = cudaMalloc(&g_topk_tmp_ids, need * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) return cudaErrorMemoryAllocation;
    g_topk_tmp_cap = need;
  }
  int chunk_elems = (((V + kChunks - 1) / kChunks) + 7) & ~7;
  dim3 grid(kChunks, static_cast<unsigned>(M));
  topk64_bf16_stage1_kernel<<<grid, 256, 0, stream>>>(
      logits, M, V, stride_v, chunk_elems, kChunks, g_topk_tmp_vals, g_topk_tmp_ids);
  topk64_bf16_stage2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      g_topk_tmp_vals, g_topk_tmp_ids, M, kChunks * 32, out_vals, out_ids);
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
