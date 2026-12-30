#include "smiddy/generic_ops.h"

#include <cuda_fp8.h>

#include <cmath>

namespace smiddy::cuda {

namespace {

constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoeff = 0.044715f;
constexpr float kFp4Max = 6.0f;
constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kGeluCoeff * x * x * x)));
}

// Exact FP4 E2M1 round-to-nearest-even quantization (works on sm_86, sm_89, sm_120a).
__device__ __forceinline__ uint8_t fp32_to_fp4_e2m1_rn(float x) {
  float mag = fabsf(x);
  uint8_t code =
      uint8_t(mag > 0.25f) +
      uint8_t(mag >= 0.75f) +
      uint8_t(mag > 1.25f) +
      uint8_t(mag >= 1.75f) +
      uint8_t(mag > 2.5f) +
      uint8_t(mag >= 3.5f) +
      uint8_t(mag > 5.0f);
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  return sign | code;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float smem[32];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  val = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
  if (wid == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) smem[0] = val;
  }
  __syncthreads();
  return smem[0];
}

__global__ void generic_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ y,
    int K,
    float eps) {
  int row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
  __nv_bfloat16* yr = y + static_cast<size_t>(row) * K;

  float sq = 0.0f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq += v * v;
  }
  float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(K) + eps);
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    if (w_bf16 != nullptr) {
      v *= __bfloat162float(w_bf16[i]);
    } else if (w_f32 != nullptr) {
      v *= w_f32[i];
    }
    yr[i] = __float2bfloat16_rn(v);
  }
}

__global__ void generic_embed_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ toks,
    __nv_bfloat16* __restrict__ out,
    int vocab_size,
    int hidden_size,
    float embed_scale) {
  int row = blockIdx.x;
  int32_t tok = toks[row];
  if (tok < 0 || tok >= vocab_size) tok = 0;
  const __nv_bfloat16* src = table + static_cast<size_t>(tok) * hidden_size;
  __nv_bfloat16* dst = out + static_cast<size_t>(row) * hidden_size;
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    float v = __bfloat162float(src[i]) * embed_scale;
    dst[i] = __float2bfloat16_rn(v);
  }
}

__global__ void generic_geglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn(gelu_tanh_f32(g) * u);
  }
}

// One warp (or 16 threads) handles one block-16 group. Using 16 threads per group
// keeps coalescing clean and lets butterfly reductions stay register-only.
__global__ void generic_geglu_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ d_a_gs,
    uint8_t* __restrict__ a_fp4,
    uint8_t* __restrict__ a_fp4_sc,
    int M,
    int F) {
  int n_groups = F >> 4;
  int64_t group_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
  int lane = threadIdx.x & 15;
  int64_t total_groups = static_cast<int64_t>(M) * n_groups;
  if (group_id >= total_groups) return;

  int64_t row = group_id / n_groups;
  int grp = static_cast<int>(group_id - row * n_groups);
  int64_t base = row * F + (grp << 4);

  float g = __bfloat162float(gate[base + lane]);
  float u = __bfloat162float(up[base + lane]);
  float val = gelu_tanh_f32(g) * u;

  float amax = fabsf(val);
  unsigned mask = __activemask();
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

  // d_a_gs stores 1.0f / input_scale (matching marlin_w4a4_linear convention).
  float a_gs = *d_a_gs;
  float raw_sc = fminf((amax * a_gs) / kFp4Max, kFp8E4M3Max);
  __nv_fp8_storage_t sc_byte = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  float sc_f = __half2float(__half_raw{__nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3)});
  float eff = sc_f / a_gs;

  float scaled = (eff > 0.0f) ? (val / eff) : 0.0f;
  uint8_t code = fp32_to_fp4_e2m1_rn(scaled);
  uint8_t partner = static_cast<uint8_t>(__shfl_down_sync(mask, code, 1));

  if ((lane & 1) == 0) {
    a_fp4[row * (F >> 1) + (grp << 3) + (lane >> 1)] = (code & 0x0Fu) | ((partner & 0x0Fu) << 4);
  }
  if (lane == 0) {
    a_fp4_sc[row * n_groups + grp] = static_cast<uint8_t>(sc_byte);
  }
}

__global__ void generic_qk_norm_rope_kv_write_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_bf16,
    const float* __restrict__ q_norm_f32,
    const __nv_bfloat16* __restrict__ k_norm_bf16,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool apply_v_norm,
    bool k_eq_v,
    float eps) {
  // Grid: (Hq + Hkv, M). One block per (head, token).
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = start_pos + m;
  int half_d = D >> 1;

  extern __shared__ float smem_head[];  // D floats

  if (h_idx < Hq) {
    const __nv_bfloat16* src = q_in + (static_cast<size_t>(m) * Hq + h_idx) * D;
    __nv_bfloat16* dst = q_out + (static_cast<size_t>(m) * Hq + h_idx) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float v = __bfloat162float(src[d]);
      smem_head[d] = v;
      sq += v * v;
    }
    bool has_qn = (q_norm_bf16 != nullptr || q_norm_f32 != nullptr);
    float inv_rms = has_qn ? rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps) : 1.0f;
    if (has_qn) {
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float w = (q_norm_bf16 != nullptr) ? __bfloat162float(q_norm_bf16[d]) : q_norm_f32[d];
        smem_head[d] = smem_head[d] * inv_rms * w;
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    for (int j = threadIdx.x; j < half_d; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_d];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      dst[j + half_d] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
  } else {
    int kv_h = h_idx - Hq;
    int slot = (ring_mode && window_size > 0) ? (pos % window_size) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* k_src = k_in + (static_cast<size_t>(m) * Hkv + kv_h) * D;
    __nv_bfloat16* k_dst = k_cache + (static_cast<size_t>(slot) * Hkv + kv_h) * D;
    __nv_bfloat16* v_dst = v_cache + (static_cast<size_t>(slot) * Hkv + kv_h) * D;

    // 1. Write V first (when k_eq_v, V is derived from raw K BEFORE k_norm and RoPE).
    const __nv_bfloat16* v_src = k_eq_v ? k_src : (v_in + (static_cast<size_t>(m) * Hkv + kv_h) * D);
    if (v_src != nullptr) {
      if (apply_v_norm) {
        float sq_v = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          float vv = __bfloat162float(v_src[d]);
          smem_head[d] = vv;
          sq_v += vv * vv;
        }
        float inv_v = rsqrtf(block_reduce_sum(sq_v) / static_cast<float>(D) + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          v_dst[d] = __float2bfloat16_rn(smem_head[d] * inv_v);
        }
        __syncthreads();
      } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          v_dst[d] = v_src[d];
        }
      }
    }

    // 2. Load K, apply optional k_norm and HF rotate_half RoPE, store to k_cache.
    float sq_k = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float kv = __bfloat162float(k_src[d]);
      smem_head[d] = kv;
      sq_k += kv * kv;
    }
    bool has_kn = (k_norm_bf16 != nullptr || k_norm_f32 != nullptr);
    float inv_k = has_kn ? rsqrtf(block_reduce_sum(sq_k) / static_cast<float>(D) + eps) : 1.0f;
    if (has_kn) {
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float w = (k_norm_bf16 != nullptr) ? __bfloat162float(k_norm_bf16[d]) : k_norm_f32[d];
        smem_head[d] = smem_head[d] * inv_k * w;
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_d; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_d];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      k_dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      k_dst[j + half_d] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
  }
}

// One block of 128 threads handles one (query_head, query_row) with up to D=512 (4 elements/thread).
template <int MAX_ELEMS>
__global__ void generic_sdpa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale) {
  int hq = blockIdx.x;
  int m = blockIdx.y;
  int q_pos = start_pos + m;
  int gqa = Hq / Hkv;
  int hkv = hq / gqa;

  int kv_start = 0;
  if (window_size > 0 && q_pos - window_size + 1 > 0) {
    kv_start = q_pos - window_size + 1;
  }
  int kv_end = q_pos + 1;
  if (!ring_mode && kv_end > cache_cap) {
    kv_end = cache_cap;
  }

  const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(m) * Hq + hq) * D;
  float q_reg[MAX_ELEMS];
  float acc[MAX_ELEMS];
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    int d = threadIdx.x + e * blockDim.x;
    q_reg[e] = (d < D) ? (__bfloat162float(q_ptr[d]) * scale) : 0.0f;
    acc[e] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int p = kv_start; p < kv_end; ++p) {
    int slot = (ring_mode && window_size > 0) ? (p % window_size) : p;
    const __nv_bfloat16* k_ptr = k_cache + (static_cast<size_t>(slot) * Hkv + hkv) * D;
    const __nv_bfloat16* v_ptr = v_cache + (static_cast<size_t>(slot) * Hkv + hkv) * D;

    float partial = 0.0f;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      int d = threadIdx.x + e * blockDim.x;
      if (d < D) {
        partial += q_reg[e] * __bfloat162float(k_ptr[d]);
      }
    }
    float score = block_reduce_sum(partial);

    float m_new = fmaxf(m_i, score);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(score - m_new);
    l_i = l_i * alpha + beta;
    m_i = m_new;

    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      int d = threadIdx.x + e * blockDim.x;
      if (d < D) {
        acc[e] = acc[e] * alpha + beta * __bfloat162float(v_ptr[d]);
      }
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    int d = threadIdx.x + e * blockDim.x;
    if (d < D) {
      o_ptr[d] = __float2bfloat16_rn(acc[e] * inv_l);
    }
  }
}

__global__ void generic_residual_add_scale_bf16_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sublayer,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel,
    float host_scale,
    const float* __restrict__ d_scale) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    float s = (d_scale != nullptr) ? *d_scale : host_scale;
    float v = (__bfloat162float(residual[idx]) + __bfloat162float(sublayer[idx])) * s;
    dst[idx] = __float2bfloat16_rn(v);
  }
}

__global__ void generic_logit_softcap_f32_kernel(
    float* __restrict__ logits,
    int64_t numel,
    float softcap,
    float inv_softcap) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    logits[idx] = softcap * tanhf(logits[idx] * inv_softcap);
  }
}

__global__ void generic_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    out[idx] = __bfloat162float(in[idx]);
  }
}

__global__ void generic_argmax_f32_kernel(
    const float* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_id) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      if (s_val[threadIdx.x + stride] > s_val[threadIdx.x] ||
          (s_val[threadIdx.x + stride] == s_val[threadIdx.x] &&
           s_idx[threadIdx.x + stride] < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = s_val[threadIdx.x + stride];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out_id = s_idx[0];
}

// Zero-dependency row-major BF16 linear kernels (no libcublas shared-lib dependency!):
//   y[M, N] = x[M, K] @ w[N, K]^T   (FP32 accumulation)
// Decode path (M <= 4): one warp per output row, coalesced BF16x2 reads along K.
__global__ void generic_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  if (n >= N) return;
  const __nv_bfloat16* w_row = w + static_cast<size_t>(n) * K;
  for (int m = 0; m < M; ++m) {
    const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
      acc += __bfloat162float(x_row[k]) * __bfloat162float(w_row[k]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc);
    }
  }
}

// Prefill path (M > 4): shared-memory 16x16x16 tiled GEMM with FP32 accumulation.
__global__ void generic_bf16_gemm_tiled_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  constexpr int TILE = 16;
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int tx = threadIdx.x;  // 0..15 (col in N)
  int ty = threadIdx.y;  // 0..15 (row in M)
  int m = blockIdx.y * TILE + ty;
  int n = blockIdx.x * TILE + tx;
  float acc = 0.0f;

  for (int k0 = 0; k0 < K; k0 += TILE) {
    int kx = k0 + tx;
    int kw = k0 + ty;
    As[ty][tx] = (m < M && kx < K) ? __bfloat162float(x[static_cast<size_t>(m) * K + kx]) : 0.0f;
    int n_load = blockIdx.x * TILE + tx;
    Bs[ty][tx] = (n_load < N && kw < K) ? __bfloat162float(w[static_cast<size_t>(n_load) * K + kw]) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < TILE; ++kk) {
      acc += As[ty][kk] * Bs[kk][tx];
    }
    __syncthreads();
  }
  if (m < M && n < N) {
    y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc);
  }
}

}  // namespace

cudaError_t generic_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_bf16,
    const float* w_f32,
    __nv_bfloat16* y,
    int M,
    int K,
    float eps,
    cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaErrorInvalidValue;
  int threads = (K >= 1024) ? 256 : 128;
  generic_rmsnorm_bf16_kernel<<<M, threads, 0, stream>>>(x, w_bf16, w_f32, y, K, eps);
  return cudaGetLastError();
}

cudaError_t generic_embed_bf16(
    const __nv_bfloat16* table,
    const int32_t* toks,
    __nv_bfloat16* out,
    int M,
    int vocab_size,
    int hidden_size,
    float embed_scale,
    cudaStream_t stream) {
  if (M <= 0 || vocab_size <= 0 || hidden_size <= 0) return cudaErrorInvalidValue;
  generic_embed_bf16_kernel<<<M, 256, 0, stream>>>(table, toks, out, vocab_size, hidden_size, embed_scale);
  return cudaGetLastError();
}

cudaError_t generic_bf16_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
  if (M <= 4) {
    constexpr int kWarpsPerBlock = 8;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    generic_bf16_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, M, N, K);
  } else {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    generic_bf16_gemm_tiled_kernel<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
  }
  return cudaGetLastError();
}

cudaError_t generic_geglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream) {
  if (M <= 0 || F <= 0) return cudaErrorInvalidValue;
  int64_t numel = static_cast<int64_t>(M) * F;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_geglu_bf16_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, numel);
  return cudaGetLastError();
}

cudaError_t generic_geglu_to_nvfp4(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const float* d_a_gs,
    uint8_t* a_fp4,
    uint8_t* a_fp4_sc,
    int M,
    int F,
    cudaStream_t stream) {
  if (M <= 0 || F <= 0 || (F % 16) != 0) return cudaErrorInvalidValue;
  int64_t total_threads = static_cast<int64_t>(M) * F;
  int threads = 256;
  int blocks = static_cast<int>((total_threads + threads - 1) / threads);
  generic_geglu_to_nvfp4_kernel<<<blocks, threads, 0, stream>>>(gate, up, d_a_gs, a_fp4, a_fp4_sc, M, F);
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_qk_norm_rope_kv_write_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps);
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return cudaErrorInvalidValue;
  dim3 grid(Hq, M);
  if (D == 64 || D == 128) {
    generic_sdpa_bf16_kernel<1><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale);
  } else if (D == 256) {
    generic_sdpa_bf16_kernel<2><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale);
  } else if (D == 512) {
    generic_sdpa_bf16_kernel<4><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t generic_residual_add_scale_bf16(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* sublayer,
    __nv_bfloat16* dst,
    int64_t numel,
    float host_scale,
    const float* d_scale,
    cudaStream_t stream) {
  if (numel <= 0) return cudaErrorInvalidValue;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_residual_add_scale_bf16_kernel<<<blocks, threads, 0, stream>>>(
      residual, sublayer, dst, numel, host_scale, d_scale);
  return cudaGetLastError();
}

cudaError_t generic_logit_softcap_f32(
    float* logits,
    int64_t numel,
    float softcap,
    cudaStream_t stream) {
  if (numel <= 0 || softcap <= 0.0f) return cudaSuccess;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_logit_softcap_f32_kernel<<<blocks, threads, 0, stream>>>(
      logits, numel, softcap, 1.0f / softcap);
  return cudaGetLastError();
}

cudaError_t generic_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int64_t numel,
    cudaStream_t stream) {
  if (numel <= 0) return cudaErrorInvalidValue;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(in, out, numel);
  return cudaGetLastError();
}

cudaError_t generic_argmax_f32(
    const float* logits,
    int vocab_size,
    int32_t* out_id,
    cudaStream_t stream) {
  if (vocab_size <= 0) return cudaErrorInvalidValue;
  generic_argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, vocab_size, out_id);
  return cudaGetLastError();
}

}  // namespace smiddy::cuda
