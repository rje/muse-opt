#include "glimmer/vision_encoder.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace glimmer::cuda {

namespace {

constexpr size_t kQ4_1BlockElems = 32;
constexpr size_t kQ4_1BlockBytes = 20;
constexpr size_t kQ8_0BlockElems = 32;
constexpr size_t kQ8_0BlockBytes = 34;

inline size_t q4_1_bytes(int N, int K) {
  return (static_cast<size_t>(N) * static_cast<size_t>(K) / kQ4_1BlockElems) * kQ4_1BlockBytes;
}

inline size_t q8_0_bytes(int N, int K) {
  return (static_cast<size_t>(N) * static_cast<size_t>(K) / kQ8_0BlockElems) * kQ8_0BlockBytes;
}

inline void set_verr(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}

__device__ __forceinline__ float half_bytes_to_float(const uint8_t* p) {
  uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  __half h = *reinterpret_cast<const __half*>(&bits);
  return __half2float(h);
}

// Each thread dequantizes one ggml Q4_1 block (32 elements, 20 bytes: fp16 d, fp16 m, 16B nibbles).
__global__ void dequant_q4_1_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n_blocks) {
  int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= n_blocks) return;
  const uint8_t* blk = src + bi * 20;
  float d = half_bytes_to_float(blk);
  float m = half_bytes_to_float(blk + 2);
  const uint8_t* qs = blk + 4;
  __nv_bfloat16* out = dst + bi * 32;
  __nv_bfloat162 lo[8], hi[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint8_t b0 = qs[j * 2 + 0];
    uint8_t b1 = qs[j * 2 + 1];
    lo[j] = __floats2bfloat162_rn(
        static_cast<float>(b0 & 0x0F) * d + m,
        static_cast<float>(b1 & 0x0F) * d + m);
    hi[j] = __floats2bfloat162_rn(
        static_cast<float>(b0 >> 4) * d + m,
        static_cast<float>(b1 >> 4) * d + m);
  }
  uint4* out4 = reinterpret_cast<uint4*>(out);
  out4[0] = *reinterpret_cast<const uint4*>(&lo[0]);
  out4[1] = *reinterpret_cast<const uint4*>(&lo[4]);
  out4[2] = *reinterpret_cast<const uint4*>(&hi[0]);
  out4[3] = *reinterpret_cast<const uint4*>(&hi[4]);
}

// Each thread dequantizes one ggml Q8_0 block (32 elements, 34 bytes: fp16 d, 32 int8s).
__global__ void dequant_q8_0_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n_blocks) {
  int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= n_blocks) return;
  const uint8_t* blk = src + bi * 34;
  float d = half_bytes_to_float(blk);
  const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
  __nv_bfloat16* out = dst + bi * 32;
  __nv_bfloat162 o[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j] = __floats2bfloat162_rn(
        static_cast<float>(qs[j * 2 + 0]) * d,
        static_cast<float>(qs[j * 2 + 1]) * d);
  }
  uint4* out4 = reinterpret_cast<uint4*>(out);
  out4[0] = *reinterpret_cast<const uint4*>(&o[0]);
  out4[1] = *reinterpret_cast<const uint4*>(&o[4]);
  out4[2] = *reinterpret_cast<const uint4*>(&o[8]);
  out4[3] = *reinterpret_cast<const uint4*>(&o[12]);
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void add_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ add, int64_t n) {
  int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) << 3;
  if (i + 7 < n) {
    uint4 dv = *reinterpret_cast<const uint4*>(dst + i);
    uint4 av = *reinterpret_cast<const uint4*>(add + i);
    const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    __nv_bfloat162 ob[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 df = __bfloat1622float2(db[j]);
      float2 af = __bfloat1622float2(ab[j]);
      ob[j] = __floats2bfloat162_rn(df.x + af.x, df.y + af.y);
    }
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(ob);
  } else {
    for (int64_t k = i; k < n && k < i + 8; ++k) {
      dst[k] = __float2bfloat16_rn(__bfloat162float(dst[k]) + __bfloat162float(add[k]));
    }
  }
}

__device__ __forceinline__ float vis_block_sum_256(float v, float* smem8) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  if (lane == 0) smem8[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? smem8[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    if (lane == 0) smem8[0] = x;
  }
  __syncthreads();
  float out = smem8[0];
  __syncthreads();
  return out;
}

// LayerNorm for K=1536 BF16 (256 threads * 6 elements = 1536, exact FP32 mean/var).
__global__ void layernorm_bf16_k1536_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  constexpr int K = kVisDim;
  int row = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ float red[8];
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
  __nv_bfloat16* orow = out + static_cast<size_t>(row) * K;
  float sum = 0.0f;
  float vals[6];
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    int c = tid + i * 256;
    float v = __bfloat162float(xr[c]);
    vals[i] = v;
    sum += v;
  }
  float mean = vis_block_sum_256(sum, red) / static_cast<float>(K);
  float var = 0.0f;
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    float d = vals[i] - mean;
    vals[i] = d;
    var += d * d;
  }
  float inv = rsqrtf(vis_block_sum_256(var, red) / static_cast<float>(K) + eps);
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    int c = tid + i * 256;
    float y = vals[i] * inv * __bfloat162float(w[c]) + __bfloat162float(b[c]);
    orow[c] = __float2bfloat16_rn(y);
  }
}

__global__ void rmsnorm_noweight_bf16_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  constexpr int K = kVisTextDim;
  int row = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ float red[8];
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
  __nv_bfloat16* orow = out + static_cast<size_t>(row) * K;
  float sq = 0.0f;
  for (int c = tid; c < K; c += 256) {
    float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
  float inv = rsqrtf(vis_block_sum_256(sq, red) / static_cast<float>(K) + eps);
  for (int c = tid; c < K; c += 256) {
    orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv);
  }
}

__global__ void perm_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ dst,
    int P,
    int D) {
  int t = blockIdx.y;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P) return;
  int src_row = perm[t];
  int c8 = idx << 3;
  if (c8 + 7 < D) {
    *reinterpret_cast<uint4*>(dst + static_cast<size_t>(t) * D + c8) =
        *reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_row) * D + c8);
  } else {
    for (int c = c8; c < D && c < c8 + 8; ++c) {
      dst[static_cast<size_t>(t) * D + c] = src[static_cast<size_t>(src_row) * D + c];
    }
  }
}

__global__ void perm_gather_f32_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ perm,
    float* __restrict__ dst,
    int P,
    int D) {
  int t = blockIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P || c >= D) return;
  dst[static_cast<size_t>(t) * D + c] = src[static_cast<size_t>(perm[t]) * D + c];
}

// Channel-major 2x2 pixel shuffle mirroring vision_tower.py:
// x_flat.view(N, 4, D).permute(0, 2, 1).reshape(N, 4*D)
__global__ void pixel_shuffle_2x2_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ pix_perm,
    __nv_bfloat16* __restrict__ dst,
    int N,
    int D) {
  int n = blockIdx.y;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || d >= D) return;
  __nv_bfloat16* out = dst + static_cast<size_t>(n) * (4 * D) + d * 4;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    int sr = pix_perm[n * 4 + s];
    out[s] = src[static_cast<size_t>(sr) * D + d];
  }
}

// Adjacent-pair 2D RoPE on [P, 16, 96] BF16 with FP32 trig compute.
__global__ void rope_2d_interleaved_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_p,
    const float* __restrict__ sin_p,
    int P) {
  int t = blockIdx.x;
  int hd = threadIdx.x;  // 0..47
  int h = threadIdx.y;   // 0..15
  if (t >= P) return;
  float cv = cos_p[t * 48 + hd];
  float sv = sin_p[t * 48 + hd];
  size_t off = (static_cast<size_t>(t) * kVisHeads + h) * kVisHeadDim + hd * 2;
  {
    float2 qv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + off));
    float rx1 = qv.x * cv - qv.y * sv;
    float rx2 = qv.x * sv + qv.y * cv;
    *reinterpret_cast<__nv_bfloat162*>(q + off) = __floats2bfloat162_rn(rx1, rx2);
  }
  {
    float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k + off));
    float rx1 = kv.x * cv - kv.y * sv;
    float rx2 = kv.x * sv + kv.y * cv;
    *reinterpret_cast<__nv_bfloat162*>(k + off) = __floats2bfloat162_rn(rx1, rx2);
  }
}

// Universal mma.sync.aligned.m16n8k16 BF16 NT GEMM (A[M,K] @ B[N,K]^T + bias_opt -> C[M,N]),
// with optional exact GELU activation. Runs natively on sm_86 / sm_89 / sm_120a with zero cuBLAS.
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ float exact_gelu(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

template <bool HAS_BIAS, bool APPLY_GELU, bool ADD_RESIDUAL>
__global__ void __launch_bounds__(128)
bf16_mma_gemm_nt_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K) {
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int STRIDE = BK + 8;  // 40 bf16 = 80 B (16B aligned)

  __shared__ __align__(16) __nv_bfloat16 sA[2][BM * STRIDE];
  __shared__ __align__(16) __nv_bfloat16 sB[2][BN * STRIDE];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;  // 0..31
  const int gid = lane >> 2;  // 0..7
  const int l4 = lane & 3;    // 0..3
  const int wm = wid >> 1;    // 0..1 (32 rows each)
  const int wn = wid & 1;     // 0..1 (64 cols each)

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const bool fast_k = (K & 7) == 0;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto load_tile = [&](int stg, int k0) {
    const bool full_k = fast_k && (k0 + BK <= K);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = tid + it * 128;
      int r = idx >> 2;         // 0..63
      int c8 = (idx & 3) << 3;  // 0, 8, 16, 24
      int gm = m0 + r;
      if (gm < M && full_k) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(sA[stg] + r * STRIDE + c8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(sp), "l"(A + static_cast<size_t>(gm) * K + k0 + c8));
      } else {
        uint4 va = make_uint4(0, 0, 0, 0);
        if (gm < M) {
          __nv_bfloat16 tmp[8] = {};
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            if (k0 + c8 + e < K) tmp[e] = A[static_cast<size_t>(gm) * K + k0 + c8 + e];
          }
          va = *reinterpret_cast<const uint4*>(tmp);
        }
        *reinterpret_cast<uint4*>(sA[stg] + r * STRIDE + c8) = va;
      }
    }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 128;
      int r = idx >> 2;         // 0..127
      int c8 = (idx & 3) << 3;  // 0, 8, 16, 24
      int gn = n0 + r;
      if (gn < N && full_k) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(sB[stg] + r * STRIDE + c8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(sp), "l"(B + static_cast<size_t>(gn) * K + k0 + c8));
      } else {
        uint4 vb = make_uint4(0, 0, 0, 0);
        if (gn < N) {
          __nv_bfloat16 tmp[8] = {};
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            if (k0 + c8 + e < K) tmp[e] = B[static_cast<size_t>(gn) * K + k0 + c8 + e];
          }
          vb = *reinterpret_cast<const uint4*>(tmp);
        }
        *reinterpret_cast<uint4*>(sB[stg] + r * STRIDE + c8) = vb;
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int num_k = (K + BK - 1) / BK;
  int stg = 0;
  if (num_k > 0) load_tile(0, 0);

  for (int kt = 0; kt < num_k; ++kt) {
    int nxt = stg ^ 1;
    if (kt + 1 < num_k) {
      load_tile(nxt, (kt + 1) * BK);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int kk = ks * 16;
      uint32_t af[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm * 32 + mi * 16 + gid;
        int r1 = r0 + 8;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(sA[stg] + r0 * STRIDE + kk + l4 * 2);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(sA[stg] + r1 * STRIDE + kk + l4 * 2);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(sA[stg] + r0 * STRIDE + kk + l4 * 2 + 8);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(sA[stg] + r1 * STRIDE + kk + l4 * 2 + 8);
      }
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        int nb = wn * 64 + ni * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sB[stg] + nb * STRIDE + kk + l4 * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sB[stg] + nb * STRIDE + kk + l4 * 2 + 8);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_bf16_m16n8k16(acc[mi][ni], af[mi], bf, acc[mi][ni]);
        }
      }
    }
    __syncthreads();
    stg = nxt;
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = m0 + wm * 32 + mi * 16 + gid;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int c0 = n0 + wn * 64 + ni * 8 + l4 * 2;
      if (c0 >= N) continue;
      float bv0 = 0.0f, bv1 = 0.0f;
      if constexpr (HAS_BIAS) {
        bv0 = __bfloat162float(bias[c0]);
        bv1 = (c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
      }
      auto store_pair = [&](int r, float v0, float v1) {
        if (r >= M) return;
        v0 += bv0;
        v1 += bv1;
        if constexpr (APPLY_GELU) {
          v0 = exact_gelu(v0);
          v1 = exact_gelu(v1);
        }
        size_t off = static_cast<size_t>(r) * N + c0;
        if constexpr (ADD_RESIDUAL) {
          if (c0 + 1 < N) {
            float2 prev = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C + off));
            *reinterpret_cast<__nv_bfloat162*>(C + off) = __floats2bfloat162_rn(prev.x + v0, prev.y + v1);
          } else {
            C[off] = __float2bfloat16_rn(__bfloat162float(C[off]) + v0);
          }
        } else {
          if (c0 + 1 < N) {
            *reinterpret_cast<__nv_bfloat162*>(C + off) = __floats2bfloat162_rn(v0, v1);
          } else {
            C[off] = __float2bfloat16_rn(v0);
          }
        }
      };
      store_pair(r0, acc[mi][ni][0], acc[mi][ni][1]);
      store_pair(r1, acc[mi][ni][2], acc[mi][ni][3]);
    }
  }
}

void launch_bf16_gemm(
    const __nv_bfloat16* A, const __nv_bfloat16* B, const __nv_bfloat16* bias,
    __nv_bfloat16* C, int M, int N, int K, bool gelu, bool add_res, cudaStream_t st) {
  dim3 grid((N + 127) / 128, (M + 63) / 64);
  if (bias && gelu && !add_res) {
    bf16_mma_gemm_nt_kernel<true, true, false><<<grid, 128, 0, st>>>(A, B, bias, C, M, N, K);
  } else if (bias && !gelu && add_res) {
    bf16_mma_gemm_nt_kernel<true, false, true><<<grid, 128, 0, st>>>(A, B, bias, C, M, N, K);
  } else if (bias && !gelu && !add_res) {
    bf16_mma_gemm_nt_kernel<true, false, false><<<grid, 128, 0, st>>>(A, B, bias, C, M, N, K);
  } else if (!bias && gelu && !add_res) {
    bf16_mma_gemm_nt_kernel<false, true, false><<<grid, 128, 0, st>>>(A, B, nullptr, C, M, N, K);
  } else if (!bias && !gelu && add_res) {
    bf16_mma_gemm_nt_kernel<false, false, true><<<grid, 128, 0, st>>>(A, B, nullptr, C, M, N, K);
  } else {
    bf16_mma_gemm_nt_kernel<false, false, false><<<grid, 128, 0, st>>>(A, B, nullptr, C, M, N, K);
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  uint32_t a = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo));
  uint32_t b = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi));
  return a | (b << 16);
}

__device__ __forceinline__ uint32_t pack_f2_bf16_u32(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Universal mma.sync.aligned.m16n8k16 FlashAttention-2 bidirectional SDPA for head_dim=96 BF16.
// Zero O(P^2) VRAM. Each block processes 64 queries (4 warps x 16) for 1 head in [seg_start, seg_end).
__global__ void __launch_bounds__(128)
vis_sdpa_bf16_hd96_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int seg_start,
    int seg_end,
    float scale) {
  constexpr int HD = kVisHeadDim;       // 96
  constexpr int HD_ST = HD + 8;         // 104 bf16 = 208 B (16B aligned)
  constexpr int TK = 32;
  constexpr int BQ = 64;

  __shared__ __align__(16) __nv_bfloat16 sQ[BQ][HD_ST];
  __shared__ __align__(16) __nv_bfloat16 sK[TK][HD_ST];
  __shared__ __align__(16) __nv_bfloat16 sV[TK][HD_ST];

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;             // 0..3
  const int lane = tid & 31;            // 0..31
  const int gid = lane >> 2;            // 0..7
  const int l4 = lane & 3;              // 0..3
  const int q_block_start = seg_start + blockIdx.y * BQ;
  const int wq_start = q_block_start + wid * 16;
  const float scale_log2e = scale * 1.44269504088896340736f;

  // Cooperatively load Q [64, 96] into sQ.
  for (int idx = tid; idx < BQ * (HD / 8); idx += 128) {
    int r = idx / (HD / 8);
    int c8 = (idx % (HD / 8)) * 8;
    int qr = q_block_start + r;
    uint4 qv = (qr < seg_end)
        ? *reinterpret_cast<const uint4*>(q + (static_cast<size_t>(qr) * kVisHeads + h) * HD + c8)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sQ[r][c8]) = qv;
  }

  float m_i[2] = {-1e30f, -1e30f};
  float l_i[2] = {0.0f, 0.0f};
  float o_acc[12][4];
  #pragma unroll
  for (int di = 0; di < 12; ++di) {
    o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f;
    o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
  }

  for (int j0 = seg_start; j0 < seg_end; j0 += TK) {
    int n_valid = min(TK, seg_end - j0);
    for (int idx = tid; idx < TK * (HD / 8); idx += 128) {
      int r = idx / (HD / 8);
      int c8 = (idx % (HD / 8)) * 8;
      if (r < n_valid) {
        size_t off = (static_cast<size_t>(j0 + r) * kVisHeads + h) * HD + c8;
        *reinterpret_cast<uint4*>(&sK[r][c8]) = *reinterpret_cast<const uint4*>(k + off);
        *reinterpret_cast<uint4*>(&sV[r][c8]) = *reinterpret_cast<const uint4*>(v + off);
      } else {
        *reinterpret_cast<uint4*>(&sK[r][c8]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[r][c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    if (wq_start < seg_end) {
      // Phase 1: S = Q[16, 96] @ K[32, 96]^T -> [16, 32] (4 m16n8 tiles).
      float s_acc[4][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 6; ++ks) {
        int kk = ks * 16;
        uint32_t af[4];
        int r0 = wid * 16 + gid;
        int r1 = r0 + 8;
        af[0] = *reinterpret_cast<const uint32_t*>(&sQ[r0][kk + l4 * 2]);
        af[1] = *reinterpret_cast<const uint32_t*>(&sQ[r1][kk + l4 * 2]);
        af[2] = *reinterpret_cast<const uint32_t*>(&sQ[r0][kk + l4 * 2 + 8]);
        af[3] = *reinterpret_cast<const uint32_t*>(&sQ[r1][kk + l4 * 2 + 8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          int kn = ni * 8 + gid;
          uint32_t bf[2];
          bf[0] = *reinterpret_cast<const uint32_t*>(&sK[kn][kk + l4 * 2]);
          bf[1] = *reinterpret_cast<const uint32_t*>(&sK[kn][kk + l4 * 2 + 8]);
          mma_bf16_m16n8k16(s_acc[ni], af, bf, s_acc[ni]);
        }
      }

      // Phase 2: Online softmax (each row spans 4 lanes l4=0..3).
      float mt0 = -1e30f, mt1 = -1e30f;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c0 = ni * 8 + l4 * 2;
        s_acc[ni][0] = (c0 < n_valid) ? (s_acc[ni][0] * scale_log2e) : -1e30f;
        s_acc[ni][1] = (c0 + 1 < n_valid) ? (s_acc[ni][1] * scale_log2e) : -1e30f;
        s_acc[ni][2] = (c0 < n_valid) ? (s_acc[ni][2] * scale_log2e) : -1e30f;
        s_acc[ni][3] = (c0 + 1 < n_valid) ? (s_acc[ni][3] * scale_log2e) : -1e30f;
        mt0 = fmaxf(mt0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
        mt1 = fmaxf(mt1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
      }
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      float mn0 = fmaxf(m_i[0], mt0);
      float mn1 = fmaxf(m_i[1], mt1);
      float a0 = exp2f(m_i[0] - mn0);
      float a1 = exp2f(m_i[1] - mn1);
      l_i[0] *= a0;
      l_i[1] *= a1;
      #pragma unroll
      for (int di = 0; di < 12; ++di) {
        o_acc[di][0] *= a0; o_acc[di][1] *= a0;
        o_acc[di][2] *= a1; o_acc[di][3] *= a1;
      }

      float lt0 = 0.0f, lt1 = 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        s_acc[ni][0] = exp2f(s_acc[ni][0] - mn0);
        s_acc[ni][1] = exp2f(s_acc[ni][1] - mn0);
        s_acc[ni][2] = exp2f(s_acc[ni][2] - mn1);
        s_acc[ni][3] = exp2f(s_acc[ni][3] - mn1);
        lt0 += s_acc[ni][0] + s_acc[ni][1];
        lt1 += s_acc[ni][2] + s_acc[ni][3];
      }
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      m_i[0] = mn0; m_i[1] = mn1;
      l_i[0] += lt0; l_i[1] += lt1;

      // Exact D -> A fragment packing (zero smem, zero shuffle!).
      uint32_t pf[2][4];
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        pf[ks][0] = pack_f2_bf16_u32(s_acc[ks * 2 + 0][0], s_acc[ks * 2 + 0][1]);
        pf[ks][1] = pack_f2_bf16_u32(s_acc[ks * 2 + 0][2], s_acc[ks * 2 + 0][3]);
        pf[ks][2] = pack_f2_bf16_u32(s_acc[ks * 2 + 1][0], s_acc[ks * 2 + 1][1]);
        pf[ks][3] = pack_f2_bf16_u32(s_acc[ks * 2 + 1][2], s_acc[ks * 2 + 1][3]);
      }

      // Phase 3: O[16, 96] += P[16, 32] @ V[32, 96].
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        int kk = ks * 16 + l4 * 2;
        #pragma unroll
        for (int di = 0; di < 12; ++di) {
          int dn = di * 8 + gid;
          uint32_t bf[2];
          bf[0] = pack_bf16x2_u32(sV[kk][dn], sV[kk + 1][dn]);
          bf[1] = pack_bf16x2_u32(sV[kk + 8][dn], sV[kk + 9][dn]);
          mma_bf16_m16n8k16(o_acc[di], pf[ks], bf, o_acc[di]);
        }
      }
    }
    __syncthreads();
  }

  if (wq_start < seg_end) {
    float inv0 = 1.0f / fmaxf(l_i[0], 1e-12f);
    float inv1 = 1.0f / fmaxf(l_i[1], 1e-12f);
    int r0 = wq_start + gid;
    int r1 = r0 + 8;
    #pragma unroll
    for (int di = 0; di < 12; ++di) {
      int c0 = di * 8 + l4 * 2;
      if (r0 < seg_end) {
        *reinterpret_cast<__nv_bfloat162*>(
            out + (static_cast<size_t>(r0) * kVisHeads + h) * HD + c0) =
            __floats2bfloat162_rn(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
      }
      if (r1 < seg_end) {
        *reinterpret_cast<__nv_bfloat162*>(
            out + (static_cast<size_t>(r1) * kVisHeads + h) * HD + c0) =
            __floats2bfloat162_rn(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
      }
    }
  }
}

void build_2d_rope_host(int gh, int gw, std::vector<float>& cos_out, std::vector<float>& sin_out) {
  constexpr int half_dim = kVisHeadDim / 2;  // 48
  constexpr int quarter = half_dim / 2;      // 24
  int P = gh * gw;
  cos_out.resize(static_cast<size_t>(P) * half_dim);
  sin_out.resize(static_cast<size_t>(P) * half_dim);
  float inv_freq[quarter];
  for (int q = 0; q < quarter; ++q) {
    inv_freq[q] = 1.0f / std::pow(kVisRopeTheta, static_cast<float>(2 * q) / static_cast<float>(half_dim));
  }
  for (int r = 0; r < gh; ++r) {
    float ih = static_cast<float>(r + 1);
    for (int c = 0; c < gw; ++c) {
      float iw = static_cast<float>(c + 1);
      int t = r * gw + c;
      float* cp = cos_out.data() + static_cast<size_t>(t) * half_dim;
      float* sp = sin_out.data() + static_cast<size_t>(t) * half_dim;
      for (int q = 0; q < quarter; ++q) {
        float fw = iw * inv_freq[q];
        float fh = ih * inv_freq[q];
        cp[q] = std::cos(fw);
        sp[q] = std::sin(fw);
        cp[quarter + q] = std::cos(fh);
        sp[quarter + q] = std::sin(fh);
      }
    }
  }
}

// Mirrors F.grid_sample(pos_emb[1, D, 32, 32], pos_xy, mode="bilinear", align_corners=False).
void interpolate_pos_emb_host(
    const std::vector<float>& table, int gh, int gw, bool pos_emb_ij,
    std::vector<__nv_bfloat16>& out) {
  int P = gh * gw;
  out.resize(static_cast<size_t>(P) * kVisDim);
  const float inv_h = 1.0f / static_cast<float>(gh);
  const float inv_w = 1.0f / static_cast<float>(gw);
  for (int r = 0; r < gh; ++r) {
    float y_norm = (gh == 1) ? 0.0f : (-1.0f + inv_h + static_cast<float>(r) * (2.0f - 2.0f * inv_h) / static_cast<float>(gh - 1));
    float fy = ((y_norm + 1.0f) * static_cast<float>(kVisPosGridH) - 1.0f) * 0.5f;
    for (int c = 0; c < gw; ++c) {
      float x_norm = (gw == 1) ? 0.0f : (-1.0f + inv_w + static_cast<float>(c) * (2.0f - 2.0f * inv_w) / static_cast<float>(gw - 1));
      float fx = ((x_norm + 1.0f) * static_cast<float>(kVisPosGridW) - 1.0f) * 0.5f;
      // Note: both indexing="ij" with [1,0] swap and indexing="xy" produce (x_norm, y_norm) for [r, c]!
      // When pos_emb_ij is true, precompute.py swaps yx -> xy so col=x, row=y; when false, xy gives the same grid.
      // Keep flag explicit for parity check against precompute.py.
      (void)pos_emb_ij;
      int x0 = static_cast<int>(std::floor(fx));
      int y0 = static_cast<int>(std::floor(fy));
      float wx1 = fx - static_cast<float>(x0);
      float wy1 = fy - static_cast<float>(y0);
      float wx0 = 1.0f - wx1;
      float wy0 = 1.0f - wy1;
      int t = r * gw + c;
      __nv_bfloat16* dst = out.data() + static_cast<size_t>(t) * kVisDim;
      auto sample = [&](int yy, int xx, int d) -> float {
        if (yy < 0 || yy >= kVisPosGridH || xx < 0 || xx >= kVisPosGridW) return 0.0f;
        return table[static_cast<size_t>(yy * kVisPosGridW + xx) * kVisDim + d];
      };
      for (int d = 0; d < kVisDim; ++d) {
        float v = wy0 * (wx0 * sample(y0, x0, d) + wx1 * sample(y0, x0 + 1, d))
                + wy1 * (wx0 * sample(y0 + 1, x0, d) + wx1 * sample(y0 + 1, x0 + 1, d));
        dst[d] = __float2bfloat16_rn(v);
      }
    }
  }
}

void build_perms_host(
    int gh, int gw,
    std::vector<int32_t>& sp_perm,
    std::vector<int32_t>& inv_perm,
    std::vector<int>& slens,
    std::vector<int32_t>& pix_perm) {
  int bh = (gh + kVisPosGridH - 1) / kVisPosGridH;
  int bw = (gw + kVisPosGridW - 1) / kVisPosGridW;
  int P = gh * gw;
  sp_perm.clear();
  sp_perm.reserve(P);
  slens.clear();
  for (int bi = 0; bi < bh; ++bi) {
    for (int bj = 0; bj < bw; ++bj) {
      int cnt = 0;
      for (int r = 0; r < kVisPosGridH; ++r) {
        int gr = bi * kVisPosGridH + r;
        if (gr >= gh) continue;
        for (int c = 0; c < kVisPosGridW; ++c) {
          int gc = bj * kVisPosGridW + c;
          if (gc >= gw) continue;
          sp_perm.push_back(gr * gw + gc);
          ++cnt;
        }
      }
      if (cnt > 0) slens.push_back(cnt);
    }
  }
  inv_perm.assign(P, 0);
  for (int i = 0; i < P; ++i) inv_perm[sp_perm[i]] = i;

  pix_perm.clear();
  pix_perm.reserve(P);
  int nh = gh / kVisDownsample;
  int nw = gw / kVisDownsample;
  for (int r = 0; r < nh; ++r) {
    for (int c = 0; c < nw; ++c) {
      for (int dr = 0; dr < kVisDownsample; ++dr) {
        for (int dc = 0; dc < kVisDownsample; ++dc) {
          pix_perm.push_back((r * kVisDownsample + dr) * gw + (c * kVisDownsample + dc));
        }
      }
    }
  }
}

}  // namespace

bool archive_has_vision(const WeightArchive& ar) noexcept {
  return ar.find("conv1_linear.weight") != nullptr &&
         ar.find_any({"blocks.0.attn.q_proj.q4_1",
                      "blocks.0.attn.q_proj.parametrizations.weight.original0"}) != nullptr &&
         ar.find("vision_proj.weight") != nullptr;
}

bool vision_preprocess_rgb_u8(
    const uint8_t* rgb,
    int height,
    int width,
    int max_patches,
    std::vector<float>* patches_out,
    int* grid_h_out,
    int* grid_w_out,
    std::string* err) {
  if (!rgb || height <= 0 || width <= 0 || max_patches < 4 || !patches_out || !grid_h_out || !grid_w_out) {
    set_verr(err, "invalid arguments to vision_preprocess_rgb_u8");
    return false;
  }
  const int align = kVisPatchSize * kVisDownsample;  // 28
  double scale = 1.0;
  int target_h = std::max(align, (height + align / 2) / align * align);
  int target_w = std::max(align, (width + align / 2) / align * align);
  while ((target_h / kVisPatchSize) * (target_w / kVisPatchSize) > max_patches) {
    scale *= 0.9;
    target_h = std::max(align, static_cast<int>(std::floor(height * scale / align)) * align);
    target_w = std::max(align, static_cast<int>(std::floor(width * scale / align)) * align);
  }
  const int gh = target_h / kVisPatchSize;
  const int gw = target_w / kVisPatchSize;
  const int P = gh * gw;

  // Bilinear resize to [3, target_h, target_w] normalized to [-1, 1].
  std::vector<float> img(static_cast<size_t>(3) * target_h * target_w);
  for (int y = 0; y < target_h; ++y) {
    float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(height) / static_cast<float>(target_h) - 0.5f;
    sy = std::max(0.0f, std::min(sy, static_cast<float>(height - 1)));
    int y0 = static_cast<int>(std::floor(sy));
    int y1 = std::min(y0 + 1, height - 1);
    float wy = sy - static_cast<float>(y0);
    for (int x = 0; x < target_w; ++x) {
      float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(width) / static_cast<float>(target_w) - 0.5f;
      sx = std::max(0.0f, std::min(sx, static_cast<float>(width - 1)));
      int x0 = static_cast<int>(std::floor(sx));
      int x1 = std::min(x0 + 1, width - 1);
      float wx = sx - static_cast<float>(x0);
      for (int c = 0; c < 3; ++c) {
        float v00 = rgb[(y0 * width + x0) * 3 + c];
        float v01 = rgb[(y0 * width + x1) * 3 + c];
        float v10 = rgb[(y1 * width + x0) * 3 + c];
        float v11 = rgb[(y1 * width + x1) * 3 + c];
        float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
        img[(static_cast<size_t>(c) * target_h + y) * target_w + x] = v * (2.0f / 255.0f) - 1.0f;
      }
    }
  }

  // Unfold to [P, pt=2, c=3, ps=14, ps=14] matching precompute.py:patchify_image.
  patches_out->assign(static_cast<size_t>(P) * kVisPatchDim, 0.0f);
  constexpr int ps = kVisPatchSize;
  constexpr int plane = ps * ps;
  for (int r = 0; r < gh; ++r) {
    for (int c = 0; c < gw; ++c) {
      float* dst = patches_out->data() + static_cast<size_t>(r * gw + c) * kVisPatchDim;
      for (int ch = 0; ch < 3; ++ch) {
        for (int py = 0; py < ps; ++py) {
          for (int px = 0; px < ps; ++px) {
            float v = img[(static_cast<size_t>(ch) * target_h + (r * ps + py)) * target_w + (c * ps + px)];
            int off_in_ch = py * ps + px;
            // Layout: [pt=2, c=3, ps=14, ps=14] matching preprocess.h (t=0: RGB, t=1: RGB).
            dst[ch * plane + off_in_ch] = v;
            dst[(3 + ch) * plane + off_in_ch] = v;
          }
        }
      }
    }
  }
  *grid_h_out = gh;
  *grid_w_out = gw;
  return true;
}

VisionEncoder::~VisionEncoder() { destroy(); }

void VisionEncoder::destroy() noexcept {
  auto ff = [](auto*& p) {
    if (p) { cudaFree(p); p = nullptr; }
  };
  for (auto& B : blocks_) {
    ff(B.ln1_w); ff(B.ln1_b);
    ff(B.q_w); ff(B.q_b); ff(B.k_w); ff(B.k_b);
    ff(B.v_w); ff(B.v_b); ff(B.o_w); ff(B.o_b);
    ff(B.ln2_w); ff(B.ln2_b);
    ff(B.cfc_w); ff(B.cfc_b); ff(B.cproj_w); ff(B.cproj_b);
  }
  ff(conv1_w_); ff(ln_pre_w_); ff(ln_pre_b_); ff(ln_post_w_); ff(ln_post_b_);
  ff(adapter_fc_w_); ff(adapter_proj_w_); ff(vision_proj_w_);
  ff(stage_q_); ff(stage_q4_); ff(stage_b_); ff(stage_ln_w_); ff(stage_ln_b_);
  ff(w_bf16_);
  ff(patches_dev_); ff(patches_bf16_); ff(pos_dev_);
  ff(x_); ff(x_tmp_); ff(h_); ff(q_); ff(k_); ff(v_); ff(attn_); ff(mlp_);
  ff(x_ds_); ff(ad_a_); ff(ad_b_);
  ff(cos_dev_); ff(sin_dev_); ff(perm_dev_); ff(inv_perm_dev_); ff(pix_perm_dev_); ff(seg_dev_);
  pos_embed_host_.clear();
  max_p_ = 0;
  vram_bytes_ = 0;
  scratch_bytes_ = 0;
  loaded_ = false;
}

bool VisionEncoder::load(
    const WeightArchive& ar,
    const std::string& pos_embed_bin_path,
    int pos_emb_ij_override,
    bool keep_on_host,
    cudaStream_t stream,
    std::string* err) {
  destroy();
  if (!VisionConfig::from_archive(ar, &cfg_, err)) {
    return false;
  }
  keep_on_host_ = keep_on_host;
  pos_emb_ij_ = (pos_emb_ij_override < 0) ? cfg_.pos_emb_ij : (pos_emb_ij_override != 0);

  // Read pos_embed from embedded safetensors tensor if present, else fall back to pos_embed.bin.
  const size_t pos_elems =
      static_cast<size_t>(cfg_.pos_grid_h) * cfg_.pos_grid_w * cfg_.hidden_size;
  const size_t pos_bytes = pos_elems * sizeof(float);
  if (ar.find("pos_embed") != nullptr) {
    const uint8_t* ptr = ar.require_tensor("pos_embed", pos_bytes, err);
    if (!ptr) return false;
    pos_embed_host_.resize(pos_elems);
    std::memcpy(pos_embed_host_.data(), ptr, pos_bytes);
  } else {
    if (pos_embed_bin_path.empty()) {
      set_verr(err, "vision archive has no embedded pos_embed and no pos_embed.bin path provided");
      return false;
    }
    std::ifstream pf(pos_embed_bin_path, std::ios::binary | std::ios::ate);
    if (!pf) {
      set_verr(err, "failed to open pos_embed.bin: " + pos_embed_bin_path);
      return false;
    }
    size_t psz = static_cast<size_t>(pf.tellg());
    if (psz != pos_bytes) {
      set_verr(err, "unexpected pos_embed.bin size: " + std::to_string(psz));
      return false;
    }
    pf.seekg(0);
    pos_embed_host_.resize(pos_elems);
    pf.read(reinterpret_cast<char*>(pos_embed_host_.data()), static_cast<std::streamsize>(psz));
  }

  auto upload_ptr = [&](const uint8_t* ptr, size_t bytes, auto** dst) -> bool {
    if (!ptr) return false;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(dst), bytes);
    if (e != cudaSuccess) {
      set_verr(err, std::string("vision cudaMalloc failed: ") + cudaGetErrorString(e));
      return false;
    }
    e = cudaMemcpyAsync(*dst, ptr, bytes, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
      set_verr(err, std::string("vision cudaMemcpyAsync failed: ") + cudaGetErrorString(e));
      return false;
    }
    vram_bytes_ += bytes;
    return true;
  };
  auto upload = [&](const std::string& fqn, size_t bytes, auto** dst) -> bool {
    const uint8_t* ptr = ar.require_tensor(fqn, bytes, err);
    return upload_ptr(ptr, bytes, dst);
  };
  auto upload_any = [&](std::initializer_list<std::string_view> names, size_t bytes, auto** dst) -> bool {
    const uint8_t* ptr = ar.require_tensor_any(names, bytes, err);
    return upload_ptr(ptr, bytes, dst);
  };
  auto ma = [&](auto** dst, size_t bytes) -> bool {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(dst), bytes);
    if (e != cudaSuccess) {
      set_verr(err, std::string("vision scratch cudaMalloc failed: ") + cudaGetErrorString(e));
      return false;
    }
    vram_bytes_ += bytes;
    return true;
  };

  if (!upload("conv1_linear.weight", size_t(kVisDim) * kVisPatchDim * 2, &conv1_w_) ||
      !upload("ln_pre.weight", size_t(kVisDim) * 2, &ln_pre_w_) ||
      !upload("ln_pre.bias", size_t(kVisDim) * 2, &ln_pre_b_) ||
      !upload("ln_post.weight", size_t(kVisDim) * 2, &ln_post_w_) ||
      !upload("ln_post.bias", size_t(kVisDim) * 2, &ln_post_b_) ||
      !upload("adapter_fc.weight", size_t(kVisAdapterDim) * kVisEncOutDim * 2, &adapter_fc_w_) ||
      !upload("adapter_proj.weight", size_t(kVisAdapterDim) * kVisAdapterDim * 2, &adapter_proj_w_) ||
      !upload("vision_proj.weight", size_t(kVisTextDim) * kVisAdapterDim * 2, &vision_proj_w_)) {
    destroy();
    return false;
  }

  // Reusable BF16 dequant buffer (largest matrix: c_fc/c_proj = 1536 * 8960 * 2 B).
  if (!ma(&w_bf16_, size_t(kVisDim) * kVisMlpHidden * 2)) {
    destroy();
    return false;
  }

  if (keep_on_host_) {
    if (!ma(&stage_q_, q8_0_bytes(kVisDim, kVisMlpHidden)) ||
        !ma(&stage_q4_, q4_1_bytes(kVisMlpHidden, kVisDim)) ||
        !ma(&stage_b_, size_t(kVisMlpHidden) * 2) ||
        !ma(&stage_ln_w_, size_t(kVisDim) * 2) ||
        !ma(&stage_ln_b_, size_t(kVisDim) * 2)) {
      destroy();
      return false;
    }
  }

  for (int i = 0; i < cfg_.num_layers; ++i) {
    std::string p = "blocks." + std::to_string(i);
    BlockWeights& B = blocks_[i];
    B.is_global = (i == cfg_.num_layers - 1) || ((i + 1) % cfg_.sparse_factor == 0);
    std::string q_s = p + ".attn.q_proj.q4_1", q_l = p + ".attn.q_proj.parametrizations.weight.original0";
    std::string k_s = p + ".attn.k_proj.q4_1", k_l = p + ".attn.k_proj.parametrizations.weight.original0";
    std::string v_s = p + ".attn.v_proj.q8_0", v_l = p + ".attn.v_proj.parametrizations.weight.original0";
    std::string o_s = p + ".attn.o_proj.q4_1", o_l = p + ".attn.o_proj.parametrizations.weight.original0";
    std::string cfc_s = p + ".mlp.c_fc.q4_1", cfc_l = p + ".mlp.c_fc.parametrizations.weight.original0";
    std::string cp_s = p + ".mlp.c_proj.q8_0", cp_l = p + ".mlp.c_proj.parametrizations.weight.original0";
    if (keep_on_host_) {
      auto req = [&](const std::string& fqn, size_t bytes, const uint8_t** dst) -> bool {
        *dst = ar.require_tensor(fqn, bytes, err);
        return *dst != nullptr;
      };
      auto req_any = [&](std::initializer_list<std::string_view> names, size_t bytes, const uint8_t** dst) -> bool {
        *dst = ar.require_tensor_any(names, bytes, err);
        return *dst != nullptr;
      };
      if (!req(p + ".ln_1.weight", size_t(kVisDim) * 2, &B.ln1_w_host) ||
          !req(p + ".ln_1.bias", size_t(kVisDim) * 2, &B.ln1_b_host) ||
          !req_any({q_s, q_l}, q4_1_bytes(kVisDim, kVisDim), &B.q_w_host) ||
          !req(p + ".attn.q_proj.bias", size_t(kVisDim) * 2, &B.q_b_host) ||
          !req_any({k_s, k_l}, q4_1_bytes(kVisDim, kVisDim), &B.k_w_host) ||
          !req(p + ".attn.k_proj.bias", size_t(kVisDim) * 2, &B.k_b_host) ||
          !req_any({v_s, v_l}, q8_0_bytes(kVisDim, kVisDim), &B.v_w_host) ||
          !req(p + ".attn.v_proj.bias", size_t(kVisDim) * 2, &B.v_b_host) ||
          !req_any({o_s, o_l}, q4_1_bytes(kVisDim, kVisDim), &B.o_w_host) ||
          !req(p + ".attn.o_proj.bias", size_t(kVisDim) * 2, &B.o_b_host) ||
          !req(p + ".ln_2.weight", size_t(kVisDim) * 2, &B.ln2_w_host) ||
          !req(p + ".ln_2.bias", size_t(kVisDim) * 2, &B.ln2_b_host) ||
          !req_any({cfc_s, cfc_l}, q4_1_bytes(kVisMlpHidden, kVisDim), &B.cfc_w_host) ||
          !req(p + ".mlp.c_fc.bias", size_t(kVisMlpHidden) * 2, &B.cfc_b_host) ||
          !req_any({cp_s, cp_l}, q8_0_bytes(kVisDim, kVisMlpHidden), &B.cproj_w_host) ||
          !req(p + ".mlp.c_proj.bias", size_t(kVisDim) * 2, &B.cproj_b_host)) {
        destroy();
        return false;
      }
    } else {
      if (!upload(p + ".ln_1.weight", size_t(kVisDim) * 2, &B.ln1_w) ||
          !upload(p + ".ln_1.bias", size_t(kVisDim) * 2, &B.ln1_b) ||
          !upload_any({q_s, q_l}, q4_1_bytes(kVisDim, kVisDim), &B.q_w) ||
          !upload(p + ".attn.q_proj.bias", size_t(kVisDim) * 2, &B.q_b) ||
          !upload_any({k_s, k_l}, q4_1_bytes(kVisDim, kVisDim), &B.k_w) ||
          !upload(p + ".attn.k_proj.bias", size_t(kVisDim) * 2, &B.k_b) ||
          !upload_any({v_s, v_l}, q8_0_bytes(kVisDim, kVisDim), &B.v_w) ||
          !upload(p + ".attn.v_proj.bias", size_t(kVisDim) * 2, &B.v_b) ||
          !upload_any({o_s, o_l}, q4_1_bytes(kVisDim, kVisDim), &B.o_w) ||
          !upload(p + ".attn.o_proj.bias", size_t(kVisDim) * 2, &B.o_b) ||
          !upload(p + ".ln_2.weight", size_t(kVisDim) * 2, &B.ln2_w) ||
          !upload(p + ".ln_2.bias", size_t(kVisDim) * 2, &B.ln2_b) ||
          !upload_any({cfc_s, cfc_l}, q4_1_bytes(kVisMlpHidden, kVisDim), &B.cfc_w) ||
          !upload(p + ".mlp.c_fc.bias", size_t(kVisMlpHidden) * 2, &B.cfc_b) ||
          !upload_any({cp_s, cp_l}, q8_0_bytes(kVisDim, kVisMlpHidden), &B.cproj_w) ||
          !upload(p + ".mlp.c_proj.bias", size_t(kVisDim) * 2, &B.cproj_b)) {
        destroy();
        return false;
      }
    }
  }
  cudaStreamSynchronize(stream);
  loaded_ = true;
  return true;
}

bool VisionEncoder::ensure_scratch(int P, std::string* err) {
  if (P <= max_p_) return true;
  auto ff = [](auto*& p) {
    if (p) { cudaFree(p); p = nullptr; }
  };
  vram_bytes_ -= scratch_bytes_;
  scratch_bytes_ = 0;
  ff(patches_dev_); ff(patches_bf16_); ff(pos_dev_);
  ff(x_); ff(x_tmp_); ff(h_); ff(q_); ff(k_); ff(v_); ff(attn_); ff(mlp_);
  ff(x_ds_); ff(ad_a_); ff(ad_b_);
  ff(cos_dev_); ff(sin_dev_); ff(perm_dev_); ff(inv_perm_dev_); ff(pix_perm_dev_);
  int N = P / 4;
  auto ma = [&](auto** dst, size_t bytes) -> bool {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(dst), bytes);
    if (e != cudaSuccess) {
      set_verr(err, std::string("vision scratch alloc failed: ") + cudaGetErrorString(e));
      return false;
    }
    scratch_bytes_ += bytes;
    return true;
  };
  if (!ma(&patches_dev_, size_t(P) * kVisPatchDim * 4) ||
      !ma(&patches_bf16_, size_t(P) * kVisPatchDim * 2) ||
      !ma(&pos_dev_, size_t(P) * kVisDim * 2) ||
      !ma(&x_, size_t(P) * kVisDim * 2) ||
      !ma(&x_tmp_, size_t(P) * kVisDim * 2) ||
      !ma(&h_, size_t(P) * kVisDim * 2) ||
      !ma(&q_, size_t(P) * kVisDim * 2) ||
      !ma(&k_, size_t(P) * kVisDim * 2) ||
      !ma(&v_, size_t(P) * kVisDim * 2) ||
      !ma(&attn_, size_t(P) * kVisDim * 2) ||
      !ma(&mlp_, size_t(P) * kVisMlpHidden * 2) ||
      !ma(&x_ds_, size_t(N) * kVisEncOutDim * 2) ||
      !ma(&ad_a_, size_t(N) * kVisAdapterDim * 2) ||
      !ma(&ad_b_, size_t(N) * kVisAdapterDim * 2) ||
      !ma(&cos_dev_, size_t(P) * (kVisHeadDim / 2) * 4) ||
      !ma(&sin_dev_, size_t(P) * (kVisHeadDim / 2) * 4) ||
      !ma(&perm_dev_, size_t(P) * 4) ||
      !ma(&inv_perm_dev_, size_t(P) * 4) ||
      !ma(&pix_perm_dev_, size_t(P) * 4)) {
    return false;
  }
  vram_bytes_ += scratch_bytes_;
  max_p_ = P;
  return true;
}

cudaError_t VisionEncoder::encode_patches(
    const float* patches_host,
    int grid_h,
    int grid_w,
    __nv_bfloat16* out_embeds_dev,
    int max_out_tokens,
    int* out_n_tokens,
    cudaStream_t stream) {
  if (!loaded_ || !patches_host || !out_embeds_dev || !out_n_tokens ||
      grid_h <= 0 || grid_w <= 0 || (grid_h % kVisDownsample) != 0 || (grid_w % kVisDownsample) != 0) {
    return cudaErrorInvalidValue;
  }
  const int P = grid_h * grid_w;
  const int N = P / (kVisDownsample * kVisDownsample);
  if (N > max_out_tokens) return cudaErrorInvalidValue;
  std::string err;
  if (!ensure_scratch(P, &err)) return cudaErrorMemoryAllocation;

  // Host preprocessing: 2D RoPE, interpolated pos_embed, sparse/pixel permutations.
  std::vector<float> cos_h, sin_h;
  std::vector<__nv_bfloat16> pos_h;
  std::vector<int32_t> sp_perm, inv_perm, pix_perm;
  std::vector<int> slens;
  build_2d_rope_host(grid_h, grid_w, cos_h, sin_h);
  interpolate_pos_emb_host(pos_embed_host_, grid_h, grid_w, pos_emb_ij_, pos_h);
  build_perms_host(grid_h, grid_w, sp_perm, inv_perm, slens, pix_perm);

  cudaMemcpyAsync(patches_dev_, patches_host, size_t(P) * kVisPatchDim * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(pos_dev_, pos_h.data(), size_t(P) * kVisDim * 2, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(cos_dev_, cos_h.data(), size_t(P) * (kVisHeadDim / 2) * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(sin_dev_, sin_h.data(), size_t(P) * (kVisHeadDim / 2) * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(perm_dev_, sp_perm.data(), size_t(P) * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(inv_perm_dev_, inv_perm.data(), size_t(P) * 4, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(pix_perm_dev_, pix_perm.data(), size_t(P) * 4, cudaMemcpyHostToDevice, stream);

  // Patch embed + pos_embed + ln_pre.
  int64_t np = static_cast<int64_t>(P) * kVisPatchDim;
  f32_to_bf16_kernel<<<static_cast<unsigned>((np + 255) / 256), 256, 0, stream>>>(patches_dev_, patches_bf16_, np);
  launch_bf16_gemm(patches_bf16_, conv1_w_, nullptr, x_tmp_, P, kVisDim, kVisPatchDim, false, false, stream);
  int64_t nd = static_cast<int64_t>(P) * kVisDim;
  add_bf16_inplace_kernel<<<static_cast<unsigned>(((nd + 7) / 8 + 255) / 256), 256, 0, stream>>>(x_tmp_, pos_dev_, nd);
  layernorm_bf16_k1536_kernel<<<static_cast<unsigned>(P), 256, 0, stream>>>(x_tmp_, ln_pre_w_, ln_pre_b_, x_, kVisEps);

  // Reorder tokens and RoPE by sparse_perm.
  perm_gather_bf16_kernel<<<dim3((kVisDim / 8 + 255) / 256, P), 256, 0, stream>>>(x_, perm_dev_, x_tmp_, P, kVisDim);
  std::swap(x_, x_tmp_);
  // Use patches_dev_ as temporary buffer for gathered cos/sin.
  float* cos_p = patches_dev_;
  float* sin_p = patches_dev_ + size_t(P) * (kVisHeadDim / 2);
  perm_gather_f32_kernel<<<dim3(1, P), kVisHeadDim / 2, 0, stream>>>(cos_dev_, perm_dev_, cos_p, P, kVisHeadDim / 2);
  perm_gather_f32_kernel<<<dim3(1, P), kVisHeadDim / 2, 0, stream>>>(sin_dev_, perm_dev_, sin_p, P, kVisHeadDim / 2);

  auto run_q4_1 = [&](const uint8_t* w_host, const uint8_t* w_dev,
                      const uint8_t* b_host, const __nv_bfloat16* b_dev,
                      const __nv_bfloat16* in, __nv_bfloat16* out,
                      int N_out, int K_in, bool gelu, bool add_res) {
    const uint8_t* wp = w_dev;
    const __nv_bfloat16* bp = b_dev;
    if (keep_on_host_) {
      cudaMemcpyAsync(stage_q4_, w_host, q4_1_bytes(N_out, K_in), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(stage_b_, b_host, size_t(N_out) * 2, cudaMemcpyHostToDevice, stream);
      wp = stage_q4_;
      bp = stage_b_;
    }
    int64_t nb = static_cast<int64_t>(N_out) * K_in / 32;
    dequant_q4_1_to_bf16_kernel<<<static_cast<unsigned>((nb + 255) / 256), 256, 0, stream>>>(wp, w_bf16_, nb);
    launch_bf16_gemm(in, w_bf16_, bp, out, P, N_out, K_in, gelu, add_res, stream);
  };
  auto run_q8_0 = [&](const uint8_t* w_host, const uint8_t* w_dev,
                      const uint8_t* b_host, const __nv_bfloat16* b_dev,
                      const __nv_bfloat16* in, __nv_bfloat16* out,
                      int N_out, int K_in, bool add_res) {
    const uint8_t* wp = w_dev;
    const __nv_bfloat16* bp = b_dev;
    if (keep_on_host_) {
      cudaMemcpyAsync(stage_q_, w_host, q8_0_bytes(N_out, K_in), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(stage_b_, b_host, size_t(N_out) * 2, cudaMemcpyHostToDevice, stream);
      wp = stage_q_;
      bp = stage_b_;
    }
    int64_t nb = static_cast<int64_t>(N_out) * K_in / 32;
    dequant_q8_0_to_bf16_kernel<<<static_cast<unsigned>((nb + 255) / 256), 256, 0, stream>>>(wp, w_bf16_, nb);
    launch_bf16_gemm(in, w_bf16_, bp, out, P, N_out, K_in, false, add_res, stream);
  };

  const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(kVisHeadDim));
  for (int i = 0; i < kVisLayers; ++i) {
    const BlockWeights& B = blocks_[i];
    const __nv_bfloat16* ln1w = B.ln1_w;
    const __nv_bfloat16* ln1b = B.ln1_b;
    if (keep_on_host_) {
      cudaMemcpyAsync(stage_ln_w_, B.ln1_w_host, size_t(kVisDim) * 2, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(stage_ln_b_, B.ln1_b_host, size_t(kVisDim) * 2, cudaMemcpyHostToDevice, stream);
      ln1w = stage_ln_w_; ln1b = stage_ln_b_;
    }
    layernorm_bf16_k1536_kernel<<<static_cast<unsigned>(P), 256, 0, stream>>>(x_, ln1w, ln1b, h_, kVisEps);
    run_q4_1(B.q_w_host, B.q_w, B.q_b_host, B.q_b, h_, q_, kVisDim, kVisDim, false, false);
    run_q4_1(B.k_w_host, B.k_w, B.k_b_host, B.k_b, h_, k_, kVisDim, kVisDim, false, false);
    run_q8_0(B.v_w_host, B.v_w, B.v_b_host, B.v_b, h_, v_, kVisDim, kVisDim, false);
    rope_2d_interleaved_kernel<<<dim3(P), dim3(kVisHeadDim / 2, kVisHeads), 0, stream>>>(q_, k_, cos_p, sin_p, P);
    if (B.is_global) {
      vis_sdpa_bf16_hd96_kernel<<<dim3(kVisHeads, (P + 63) / 64), 128, 0, stream>>>(q_, k_, v_, attn_, 0, P, sdpa_scale);
    } else {
      int seg_start = 0;
      for (int sl : slens) {
        int seg_end = seg_start + sl;
        vis_sdpa_bf16_hd96_kernel<<<dim3(kVisHeads, (sl + 63) / 64), 128, 0, stream>>>(q_, k_, v_, attn_, seg_start, seg_end, sdpa_scale);
        seg_start = seg_end;
      }
    }
    run_q4_1(B.o_w_host, B.o_w, B.o_b_host, B.o_b, attn_, x_, kVisDim, kVisDim, false, true);

    const __nv_bfloat16* ln2w = B.ln2_w;
    const __nv_bfloat16* ln2b = B.ln2_b;
    if (keep_on_host_) {
      cudaMemcpyAsync(stage_ln_w_, B.ln2_w_host, size_t(kVisDim) * 2, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(stage_ln_b_, B.ln2_b_host, size_t(kVisDim) * 2, cudaMemcpyHostToDevice, stream);
      ln2w = stage_ln_w_; ln2b = stage_ln_b_;
    }
    layernorm_bf16_k1536_kernel<<<static_cast<unsigned>(P), 256, 0, stream>>>(x_, ln2w, ln2b, h_, kVisEps);
    run_q4_1(B.cfc_w_host, B.cfc_w, B.cfc_b_host, B.cfc_b, h_, mlp_, kVisMlpHidden, kVisDim, true, false);
    run_q8_0(B.cproj_w_host, B.cproj_w, B.cproj_b_host, B.cproj_b, mlp_, x_, kVisDim, kVisMlpHidden, true);
  }

  // Undo sparse_perm + ln_post + 2x2 channel-major pixel shuffle.
  perm_gather_bf16_kernel<<<dim3((kVisDim / 8 + 255) / 256, P), 256, 0, stream>>>(x_, inv_perm_dev_, x_tmp_, P, kVisDim);
  layernorm_bf16_k1536_kernel<<<static_cast<unsigned>(P), 256, 0, stream>>>(x_tmp_, ln_post_w_, ln_post_b_, x_, kVisEps);
  pixel_shuffle_2x2_bf16_kernel<<<dim3((kVisDim + 255) / 256, N), 256, 0, stream>>>(x_, pix_perm_dev_, x_ds_, N, kVisDim);

  // adapter_fc (GELU) -> adapter_proj (GELU) -> vision_proj -> RMSNormNoWeight.
  launch_bf16_gemm(x_ds_, adapter_fc_w_, nullptr, ad_a_, N, kVisAdapterDim, kVisEncOutDim, true, false, stream);
  launch_bf16_gemm(ad_a_, adapter_proj_w_, nullptr, ad_b_, N, kVisAdapterDim, kVisAdapterDim, true, false, stream);
  // Reuse mlp_ [P, 8960] (>= N * 6656 since P = 4*N) as temporary target-dim buffer before rmsnorm_noweight.
  launch_bf16_gemm(ad_b_, vision_proj_w_, nullptr, mlp_, N, kVisTextDim, kVisAdapterDim, false, false, stream);
  rmsnorm_noweight_bf16_k6656_kernel<<<static_cast<unsigned>(N), 256, 0, stream>>>(mlp_, out_embeds_dev, kVisEps);

  *out_n_tokens = N;
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
