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

__device__ __forceinline__ float block_reduce_max(float val) {
  __shared__ float smem[32];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  val = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
  if (wid == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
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

__global__ void generic_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
  }
}

__global__ void generic_swiglu_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    int F) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    int64_t m = idx / F;
    int col = static_cast<int>(idx - m * F);
    const __nv_bfloat16* row = gate_up + m * (2LL * F);
    float g = __bfloat162float(row[col]);
    float u = __bfloat162float(row[col + F]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
  }
}

__global__ void generic_geglu_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    int F) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    int64_t m = idx / F;
    int col = static_cast<int>(idx - m * F);
    const __nv_bfloat16* row = gate_up + m * (2LL * F);
    float g = __bfloat162float(row[col]);
    float u = __bfloat162float(row[col + F]);
    out[idx] = __float2bfloat16_rn(gelu_tanh_f32(g) * u);
  }
}

__global__ void generic_moe_reduce_weighted_bf16_kernel(
    const __nv_bfloat16* __restrict__ exp_out,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int top_k,
    int H) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h < H) {
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      acc += topk_weights[k] * __bfloat162float(exp_out[static_cast<size_t>(k) * H + h]);
    }
    out[h] = __float2bfloat16_rn(acc);
  }
}

__global__ void generic_split_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    int M,
    int q_dim,
    int kv_dim) {
  int stride = q_dim + 2 * kv_dim;
  int m = blockIdx.y;
  if (m >= M) return;
  const __nv_bfloat16* src = qkv + static_cast<size_t>(m) * stride;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += gridDim.x * blockDim.x) {
    if (i < q_dim) {
      q[static_cast<size_t>(m) * q_dim + i] = src[i];
    } else if (i < q_dim + kv_dim) {
      k[static_cast<size_t>(m) * kv_dim + (i - q_dim)] = src[i];
    } else {
      v[static_cast<size_t>(m) * kv_dim + (i - q_dim - kv_dim)] = src[i];
    }
  }
}

__global__ void generic_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int64_t numel,
    int N) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
    y[idx] = __float2bfloat16_rn(v);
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

// Q-only RMSNorm + RoPE (for KV-sharing assistant layers).
__global__ void generic_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ q_norm_bf16,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    int Hq,
    int D,
    int start_pos,
    float eps) {
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = start_pos + m;
  int half_d = D >> 1;
  extern __shared__ float smem_head[];
  const __nv_bfloat16* src = q_in + (static_cast<size_t>(m) * Hq + h_idx) * D;
  __nv_bfloat16* dst = q_out + (static_cast<size_t>(m) * Hq + h_idx) * D;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(src[d]);
    smem_head[d] = v;
    sq += v * v;
  }
  if (q_norm_bf16 != nullptr) {
    float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      smem_head[d] = smem_head[d] * inv_rms * __bfloat162float(q_norm_bf16[d]);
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
    dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
    dst[j + half_d] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
}

// Writes ring slot modulo cache_cap so cache_cap = window_size + slack enables lossless rollback.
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
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  // Grid: (Hq + Hkv, M). One block per (head, token).
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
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
    int slot = (ring_mode && cache_cap > 0) ? (pos % cache_cap) : pos;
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

// Coalesced warp-per-head online-softmax causal GQA SDPA (ZERO __syncthreads(), ZERO smem).
// One warp (32 lanes) handles one (query_head, query_row):
//   VEC_PAIRS = 1 (D=64)  : 1 x __nv_bfloat162 / lane (128B coalesced txn)
//   VEC_PAIRS = 2 (D=128) : 1 x uint2          / lane (256B coalesced txn)
//   VEC_PAIRS = 4 (D=256) : 1 x uint4          / lane (512B coalesced txn)
//   VEC_PAIRS = 8 (D=512) : 2 x uint4          / lane (2 x 512B coalesced txns)
template <int VEC_PAIRS>
__device__ __forceinline__ void load_bf16_vec_as_f32(
    const __nv_bfloat16* __restrict__ ptr,
    int lane,
    float out[2 * VEC_PAIRS]) {
  if constexpr (VEC_PAIRS == 1) {
    __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(ptr)[lane];
    float2 f = __bfloat1622float2(v);
    out[0] = f.x;
    out[1] = f.y;
  } else if constexpr (VEC_PAIRS == 2) {
    uint2 u = reinterpret_cast<const uint2*>(ptr)[lane];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b[0]);
    float2 f1 = __bfloat1622float2(b[1]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
  } else if constexpr (VEC_PAIRS == 4) {
    uint4 u = reinterpret_cast<const uint4*>(ptr)[lane];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(b[p]);
      out[2 * p] = f.x;
      out[2 * p + 1] = f.y;
    }
  } else {
    static_assert(VEC_PAIRS == 8, "unsupported VEC_PAIRS");
    const uint4* u4 = reinterpret_cast<const uint4*>(ptr);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint4 u = u4[lane + c * 32];
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(b[p]);
        out[c * 8 + 2 * p] = f.x;
        out[c * 8 + 2 * p + 1] = f.y;
      }
    }
  }
}

template <int VEC_PAIRS>
__device__ __forceinline__ void store_f32_vec_as_bf16(
    __nv_bfloat16* __restrict__ ptr,
    int lane,
    const float vals[2 * VEC_PAIRS],
    float inv_l) {
  if constexpr (VEC_PAIRS == 1) {
    reinterpret_cast<__nv_bfloat162*>(ptr)[lane] =
        __floats2bfloat162_rn(vals[0] * inv_l, vals[1] * inv_l);
  } else if constexpr (VEC_PAIRS == 2) {
    __nv_bfloat162 b[2];
    b[0] = __floats2bfloat162_rn(vals[0] * inv_l, vals[1] * inv_l);
    b[1] = __floats2bfloat162_rn(vals[2] * inv_l, vals[3] * inv_l);
    reinterpret_cast<uint2*>(ptr)[lane] = *reinterpret_cast<const uint2*>(b);
  } else if constexpr (VEC_PAIRS == 4) {
    __nv_bfloat162 b[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      b[p] = __floats2bfloat162_rn(vals[2 * p] * inv_l, vals[2 * p + 1] * inv_l);
    }
    reinterpret_cast<uint4*>(ptr)[lane] = *reinterpret_cast<const uint4*>(b);
  } else {
    static_assert(VEC_PAIRS == 8, "unsupported VEC_PAIRS");
    uint4* u4 = reinterpret_cast<uint4*>(ptr);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      __nv_bfloat162 b[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        b[p] = __floats2bfloat162_rn(vals[c * 8 + 2 * p] * inv_l, vals[c * 8 + 2 * p + 1] * inv_l);
      }
      u4[lane + c * 32] = *reinterpret_cast<const uint4*>(b);
    }
  }
}

template <int VEC_PAIRS>
__global__ void generic_sdpa_bf16_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  int lane = threadIdx.x;
  int hq = blockIdx.x;
  int m = blockIdx.y;
  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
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
  float q_reg[E];
  float acc[E];
  load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
  #pragma unroll
  for (int i = 0; i < E; ++i) {
    q_reg[i] *= scale;
    acc[i] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int p = kv_start; p < kv_end; ++p) {
    int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
    const __nv_bfloat16* k_ptr = k_cache + (static_cast<size_t>(slot) * Hkv + hkv) * D;
    const __nv_bfloat16* v_ptr = v_cache + (static_cast<size_t>(slot) * Hkv + hkv) * D;

    float k_reg[E];
    load_bf16_vec_as_f32<VEC_PAIRS>(k_ptr, lane, k_reg);
    float partial = 0.0f;
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      partial = fmaf(q_reg[i], k_reg[i], partial);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_xor_sync(0xffffffffu, partial, off);
    }

    float m_new = fmaxf(m_i, partial);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(partial - m_new);
    l_i = l_i * alpha + beta;
    m_i = m_new;

    float v_reg[E];
    load_bf16_vec_as_f32<VEC_PAIRS>(v_ptr, lane, v_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      acc[i] = fmaf(beta, v_reg[i], acc[i] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
  store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
}

__global__ void generic_qk_norm_rope_kv_write_i8_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_bf16,
    const float* __restrict__ q_norm_f32,
    const __nv_bfloat16* __restrict__ k_norm_bf16,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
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
    const int32_t* __restrict__ d_pos_opt) {
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int half_d = D >> 1;

  extern __shared__ float smem_all[];  // 2 * D floats: smem_head[0..D-1], smem_rot[D..2D-1]
  float* smem_head = smem_all;
  float* smem_rot = smem_all + D;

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
      dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      dst[j + half_d] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
  } else {
    int kv_h = h_idx - Hq;
    int slot = (ring_mode && cache_cap > 0) ? (pos % cache_cap) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* k_src = k_in + (static_cast<size_t>(m) * Hkv + kv_h) * D;
    int8_t* k_dst = k_cache + (static_cast<size_t>(slot) * Hkv + kv_h) * D;
    int8_t* v_dst = v_cache + (static_cast<size_t>(slot) * Hkv + kv_h) * D;
    size_t sc_idx = static_cast<size_t>(slot) * Hkv + kv_h;

    // 1. Write V first (when k_eq_v, V uses raw K BEFORE k_norm and RoPE).
    const __nv_bfloat16* v_src = k_eq_v ? k_src : (v_in + (static_cast<size_t>(m) * Hkv + kv_h) * D);
    if (v_src != nullptr) {
      float sq_v = 0.0f;
      float amax_v = 0.0f;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vv = __bfloat162float(v_src[d]);
        smem_head[d] = vv;
        sq_v += vv * vv;
      }
      if (apply_v_norm) {
        float inv_v = rsqrtf(block_reduce_sum(sq_v) / static_cast<float>(D) + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          float nv = smem_head[d] * inv_v;
          smem_head[d] = nv;
          amax_v = fmaxf(amax_v, fabsf(nv));
        }
      } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          amax_v = fmaxf(amax_v, fabsf(smem_head[d]));
        }
      }
      float v_sc = fmaxf(block_reduce_max(amax_v) / 127.0f, 1e-8f);
      float v_inv = 1.0f / v_sc;
      if (threadIdx.x == 0) v_scale[sc_idx] = v_sc;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qv = rintf(fminf(fmaxf(smem_head[d] * v_inv, -127.0f), 127.0f));
        v_dst[d] = static_cast<int8_t>(static_cast<int>(qv));
      }
      __syncthreads();
    }

    // 2. Load K, apply optional k_norm and HF rotate_half RoPE, quantize to symmetric INT8.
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
    float amax_k = 0.0f;
    for (int j = threadIdx.x; j < half_d; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_d];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      float r0 = x0 * c - x1 * s;
      float r1 = x1 * c + x0 * s;
      smem_rot[j] = r0;
      smem_rot[j + half_d] = r1;
      amax_k = fmaxf(amax_k, fmaxf(fabsf(r0), fabsf(r1)));
    }
    float k_sc = fmaxf(block_reduce_max(amax_k) / 127.0f, 1e-8f);
    float k_inv = 1.0f / k_sc;
    if (threadIdx.x == 0) k_scale[sc_idx] = k_sc;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float qk = rintf(fminf(fmaxf(smem_rot[d] * k_inv, -127.0f), 127.0f));
      k_dst[d] = static_cast<int8_t>(static_cast<int>(qk));
    }
  }
}

// Element layout matches load_bf16_vec_as_f32<VEC_PAIRS> 1-for-1 for every D in {64, 128, 256, 512}.
template <int VEC_PAIRS>
__device__ __forceinline__ void load_i8_vec_as_f32(
    const int8_t* __restrict__ ptr,
    int lane,
    float out[2 * VEC_PAIRS]) {
  if constexpr (VEC_PAIRS == 1) {
    char2 v = reinterpret_cast<const char2*>(ptr)[lane];
    out[0] = static_cast<float>(v.x);
    out[1] = static_cast<float>(v.y);
  } else if constexpr (VEC_PAIRS == 2) {
    char4 v = reinterpret_cast<const char4*>(ptr)[lane];
    out[0] = static_cast<float>(v.x);
    out[1] = static_cast<float>(v.y);
    out[2] = static_cast<float>(v.z);
    out[3] = static_cast<float>(v.w);
  } else if constexpr (VEC_PAIRS == 4) {
    uint2 u = reinterpret_cast<const uint2*>(ptr)[lane];
    const int8_t* b = reinterpret_cast<const int8_t*>(&u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = static_cast<float>(b[i]);
    }
  } else {
    static_assert(VEC_PAIRS == 8, "unsupported VEC_PAIRS");
    const uint2* u2 = reinterpret_cast<const uint2*>(ptr);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint2 u = u2[lane + c * 32];
      const int8_t* b = reinterpret_cast<const int8_t*>(&u);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        out[c * 8 + i] = static_cast<float>(b[i]);
      }
    }
  }
}

template <int VEC_PAIRS>
__global__ void generic_sdpa_i8_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  int lane = threadIdx.x;
  int hq = blockIdx.x;
  int m = blockIdx.y;
  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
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
  float q_reg[E];
  float acc[E];
  load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
  #pragma unroll
  for (int i = 0; i < E; ++i) {
    q_reg[i] *= scale;
    acc[i] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int p = kv_start; p < kv_end; ++p) {
    int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
    size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
    const int8_t* k_ptr = k_cache + sc_idx * D;
    const int8_t* v_ptr = v_cache + sc_idx * D;
    float ks = k_scale[sc_idx];
    float vs = v_scale[sc_idx];

    float k_reg[E];
    load_i8_vec_as_f32<VEC_PAIRS>(k_ptr, lane, k_reg);
    float partial = 0.0f;
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      partial = fmaf(q_reg[i], k_reg[i], partial);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_xor_sync(0xffffffffu, partial, off);
    }
    partial *= ks;

    float m_new = fmaxf(m_i, partial);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(partial - m_new);
    l_i = l_i * alpha + beta;
    m_i = m_new;

    float pv = beta * vs;
    float v_reg[E];
    load_i8_vec_as_f32<VEC_PAIRS>(v_ptr, lane, v_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      acc[i] = fmaf(pv, v_reg[i], acc[i] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
  store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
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

__global__ void generic_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_id) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = __bfloat162float(logits[i]);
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

__global__ void generic_moe_router_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E,
    int top_k,
    bool norm_topk_prob) {
  int m = blockIdx.x;
  const __nv_bfloat16* row = router_logits + static_cast<size_t>(m) * E;
  __shared__ float s_probs[1024];
  __shared__ float s_max[32];

  // 1. Block max reduction
  float local_max = -INFINITY;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float v = __bfloat162float(row[e]);
    s_probs[e] = v;
    if (v > local_max) local_max = v;
  }
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_max[wid] = local_max;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  float rmax = (threadIdx.x < nwarps) ? s_max[lane] : -INFINITY;
  if (wid == 0) {
    for (int off = 16; off > 0; off >>= 1) {
      rmax = fmaxf(rmax, __shfl_down_sync(0xffffffffu, rmax, off));
    }
    if (lane == 0) s_max[0] = rmax;
  }
  __syncthreads();
  rmax = s_max[0];

  // 2. Softmax numerator + block sum
  float local_sum = 0.0f;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float p = expf(s_probs[e] - rmax);
    s_probs[e] = p;
    local_sum += p;
  }
  float total_sum = block_reduce_sum(local_sum);
  float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    s_probs[e] *= inv_sum;
  }
  __syncthreads();

  // 3. Deterministic exact top-k selection on thread 0 (lower expert id wins ties)
  if (threadIdx.x == 0) {
    int32_t* out_id = topk_ids + static_cast<size_t>(m) * top_k;
    float* out_w = topk_weights + static_cast<size_t>(m) * top_k;
    float k_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float best_p = -1.0f;
      int best_e = 0;
      for (int e = 0; e < E; ++e) {
        float p = s_probs[e];
        if (p > best_p) {
          best_p = p;
          best_e = e;
        }
      }
      out_id[k] = best_e;
      out_w[k] = (best_p >= 0.0f) ? best_p : 0.0f;
      k_sum += out_w[k];
      s_probs[best_e] = -1.0f;
    }
    if (norm_topk_prob && k_sum > 0.0f) {
      float inv_k = 1.0f / k_sum;
      for (int k = 0; k < top_k; ++k) {
        out_w[k] *= inv_k;
      }
    }
  }
}

__global__ void generic_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int K) {
  int r = blockIdx.x;
  const __nv_bfloat16* s_row = src + static_cast<size_t>(row_ids[r]) * K;
  __nv_bfloat16* d_row = dst + static_cast<size_t>(r) * K;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    d_row[k] = s_row[k];
  }
}

__global__ void generic_scatter_weighted_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ dst,
    int K) {
  int r = blockIdx.x;
  int dst_r = row_ids[r];
  float w = weights[r];
  const __nv_bfloat16* s_row = src + static_cast<size_t>(r) * K;
  __nv_bfloat16* d_row = dst + static_cast<size_t>(dst_r) * K;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    float v = __bfloat162float(d_row[k]) + w * __bfloat162float(s_row[k]);
    d_row[k] = __float2bfloat16_rn(v);
  }
}

__global__ void generic_weighted_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    float weight,
    __nv_bfloat16* __restrict__ dst,
    int K,
    bool overwrite) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < K) {
    float s = weight * __bfloat162float(src[idx]);
    dst[idx] = __float2bfloat16_rn(overwrite ? s : (__bfloat162float(dst[idx]) + s));
  }
}

// Zero-dependency row-major BF16 linear kernels (no libcublas shared-lib dependency!):
//   y[M, N] = x[M, K] @ w[N, K]^T   (FP32 accumulation)
// Vectorized decode path (M <= 4, K % 8 == 0, 16B-aligned x & w): 16-byte uint4 (8x BF16) loads.
__global__ void generic_bf16_gemv_vec8_kernel(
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
  int k8 = K >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  for (int m = 0; m < M; ++m) {
    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
      uint4 x4 = xv[i];
      uint4 w4 = wv[i];
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 xf = __bfloat1622float2(xb[p]);
        float2 wf = __bfloat1622float2(wb[p]);
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc);
    }
  }
}

// Multi-row vectorized M=1 BF16 GEMV: loads each uint4 of x ONCE and reuses across ROWS rows.
// Requires K % 8 == 0 and 16B-aligned x, w.
template <int ROWS>
__global__ void generic_bf16_gemv_m1_multi_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n0 = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * ROWS;
  if (n0 >= N) return;
  int k8 = K >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv[ROWS];
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
    wv[r] = reinterpret_cast<const uint4*>(w + static_cast<size_t>(nr) * K);
  }
  float acc[ROWS];
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    uint4 x4 = xv[i];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) xf[p] = __bfloat1622float2(xb[p]);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (n0 + r < N) {
        uint4 w4 = wv[r][i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 wf = __bfloat1622float2(wb[p]);
          acc[r] = fmaf(xf[p].x, wf.x, acc[r]);
          acc[r] = fmaf(xf[p].y, wf.y, acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (n0 + r < N) {
      for (int off = 16; off > 0; off >>= 1) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
      }
      if (lane == 0) y[n0 + r] = __float2bfloat16_rn(acc[r]);
    }
  }
}

// Multi-row vectorized M=1 symmetric per-row INT8 GEMV:
//   y[n] = (sum_k x[k] * float(w[n, k])) * row_scale[n]
// Requires K % 16 == 0 and 16B-aligned x, w.
template <int ROWS>
__global__ void generic_i8_gemv_m1_multi_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n0 = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * ROWS;
  if (n0 >= N) return;
  int k16 = K >> 4;
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  const uint4* wv[ROWS];
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
    wv[r] = reinterpret_cast<const uint4*>(w + static_cast<size_t>(nr) * K);
  }
  float acc[ROWS];
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
  for (int i = lane; i < k16; i += 32) {
    uint4 xa = xv[2 * i];
    uint4 xb = xv[2 * i + 1];
    const __nv_bfloat162* xap = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* xbp = reinterpret_cast<const __nv_bfloat162*>(&xb);
    float2 xf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      xf[p] = __bfloat1622float2(xap[p]);
      xf[4 + p] = __bfloat1622float2(xbp[p]);
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (n0 + r < N) {
        uint4 w4 = wv[r][i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&w4);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          acc[r] = fmaf(xf[p].x, static_cast<float>(wb[2 * p]), acc[r]);
          acc[r] = fmaf(xf[p].y, static_cast<float>(wb[2 * p + 1]), acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (n0 + r < N) {
      for (int off = 16; off > 0; off >>= 1) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
      }
      if (lane == 0) y[n0 + r] = __float2bfloat16_rn(acc[r] * row_scale[n0 + r]);
    }
  }
}

// Vectorized small-batch INT8 GEMV (M = 2..9): loads each uint4 of w ONCE, reuses across M rows.
// Requires K % 16 == 0 and 16B-aligned x, w.
template <int MAX_M>
__global__ void generic_i8_gemv_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  if (n >= N) return;
  int k16 = K >> 4;
  const uint4* wv = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
  for (int i = lane; i < k16; i += 32) {
    uint4 w4 = wv[i];
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w4);
    float wf[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) wf[j] = static_cast<float>(wb[j]);
    for (int m = 0; m < M; ++m) {
      const uint4* xm = xv + static_cast<size_t>(m) * (k16 * 2);
      uint4 xa = xm[2 * i];
      uint4 xb = xm[2 * i + 1];
      const __nv_bfloat162* xap = reinterpret_cast<const __nv_bfloat162*>(&xa);
      const __nv_bfloat162* xbp = reinterpret_cast<const __nv_bfloat162*>(&xb);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fa = __bfloat1622float2(xap[p]);
        acc[m] = fmaf(fa.x, wf[2 * p], acc[m]);
        acc[m] = fmaf(fa.y, wf[2 * p + 1], acc[m]);
        float2 fb = __bfloat1622float2(xbp[p]);
        acc[m] = fmaf(fb.x, wf[8 + 2 * p], acc[m]);
        acc[m] = fmaf(fb.y, wf[8 + 2 * p + 1], acc[m]);
      }
    }
  }
  float sc = row_scale[n];
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
    for (int off = 16; off > 0; off >>= 1) {
      a += __shfl_down_sync(0xffffffffu, a, off);
    }
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(a * sc);
  }
}

// Scalar fallback for INT8 GEMV (M > 9, unaligned, or K % 16 != 0).
__global__ void generic_i8_gemv_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  if (n >= N) return;
  const int8_t* w_row = w + static_cast<size_t>(n) * K;
  float sc = row_scale[n];
  for (int m = 0; m < M; ++m) {
    const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
      acc = fmaf(__bfloat162float(x_row[k]), static_cast<float>(w_row[k]), acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc * sc);
  }
}

// Scalar decode fallback (M <= 4, unaligned or K % 8 != 0).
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

// Zero-dependency BF16 Tensor-Core GEMM (sm_86 / sm_89 / sm_120a):
//   y[M, N] = x[M, K] @ w[N, K]^T   (FP32 accumulation, 64x64x32 tile, 4 warps = 128 threads)
__global__ void __launch_bounds__(128)
generic_bf16_gemm_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  __shared__ alignas(16) __nv_bfloat16 sA[BM][BK];
  __shared__ alignas(16) __nv_bfloat16 sB[BN][BK];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int warp_m = (wid >> 1) * 32;
  int warp_n = (wid & 1) * 32;
  int m_base = blockIdx.y * BM;
  int n_base = blockIdx.x * BN;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int k0 = 0; k0 < K; k0 += BK) {
    // 256 uint4s per matrix across 128 threads -> 2 uint4 loads each.
    #pragma unroll
    for (int idx = threadIdx.x; idx < (BM * BK) / 8; idx += 128) {
      int r = idx >> 2;
      int c8 = (idx & 3) << 3;
      int gm = m_base + r;
      int gk = k0 + c8;
      uint4 v = (gm < M && gk < K)
                    ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K + gk)
                    : zero4;
      *reinterpret_cast<uint4*>(&sA[r][c8]) = v;
    }
    #pragma unroll
    for (int idx = threadIdx.x; idx < (BN * BK) / 8; idx += 128) {
      int r = idx >> 2;
      int c8 = (idx & 3) << 3;
      int gn = n_base + r;
      int gk = k0 + c8;
      uint4 v = (gn < N && gk < K)
                    ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn) * K + gk)
                    : zero4;
      *reinterpret_cast<uint4*>(&sB[r][c8]) = v;
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int kc = ks * 16 + tid * 2;
      uint32_t a_reg[2][4];
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        int r0 = warp_m + mt * 16 + group;
        a_reg[mt][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][kc]);
        a_reg[mt][1] = *reinterpret_cast<const uint32_t*>(&sA[r0 + 8][kc]);
        a_reg[mt][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][kc + 8]);
        a_reg[mt][3] = *reinterpret_cast<const uint32_t*>(&sA[r0 + 8][kc + 8]);
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int rn = warp_n + nt * 8 + group;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][kc]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][kc + 8]);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]),
                "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
              : "r"(a_reg[mt][0]), "r"(a_reg[mt][1]),
                "r"(a_reg[mt][2]), "r"(a_reg[mt][3]),
                "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  const bool vec_store = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0);
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    int r0 = m_base + warp_m + mt * 16 + group;
    int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = n_base + warp_n + nt * 8 + tid * 2;
      if (r0 < M) {
        if (vec_store && c0 + 1 < N) {
          *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0) * N + c0) =
              __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
        } else {
          if (c0 < N) y[static_cast<size_t>(r0) * N + c0] = __float2bfloat16_rn(acc[mt][nt][0]);
          if (c0 + 1 < N) y[static_cast<size_t>(r0) * N + c0 + 1] = __float2bfloat16_rn(acc[mt][nt][1]);
        }
      }
      if (r1 < M) {
        if (vec_store && c0 + 1 < N) {
          *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r1) * N + c0) =
              __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
        } else {
          if (c0 < N) y[static_cast<size_t>(r1) * N + c0] = __float2bfloat16_rn(acc[mt][nt][2]);
          if (c0 + 1 < N) y[static_cast<size_t>(r1) * N + c0 + 1] = __float2bfloat16_rn(acc[mt][nt][3]);
        }
      }
    }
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
    bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0;
    if (M == 1 && (K & 7) == 0 && aligned16) {
      constexpr int kWarpsPerBlock = 4;
      if (N > 4096) {
        int rows_per_block = kWarpsPerBlock * 4;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        generic_bf16_gemv_m1_multi_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, N, K);
      } else {
        int rows_per_block = kWarpsPerBlock * 2;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        generic_bf16_gemv_m1_multi_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, N, K);
      }
    } else if ((K & 7) == 0 && aligned16) {
      constexpr int kWarpsPerBlock = 8;
      int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
      generic_bf16_gemv_vec8_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, M, N, K);
    } else {
      constexpr int kWarpsPerBlock = 8;
      int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
      generic_bf16_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, M, N, K);
    }
  } else {
    bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0;
    if ((K & 15) == 0 && aligned16) {
      dim3 block(128);
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      generic_bf16_gemm_mma_kernel<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
    } else {
      dim3 block(16, 16);
      dim3 grid((N + 15) / 16, (M + 15) / 16);
      generic_bf16_gemm_tiled_kernel<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
    }
  }
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (M <= 0 || Hq <= 0 || D <= 0) return cudaErrorInvalidValue;
  dim3 grid(Hq, M);
  int threads = (D >= 256) ? 256 : 128;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_q_norm_rope_kernel<<<grid, threads, smem, stream>>>(
      q_in, q_norm_bf16, inv_freq, q_out, Hq, D, start_pos, eps);
  return cudaGetLastError();
}

cudaError_t generic_i8_gemv_bf16(
    const __nv_bfloat16* x,
    const int8_t* w,
    const float* row_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0;
  if (M == 1 && (K & 15) == 0 && aligned16) {
    constexpr int kWarpsPerBlock = 4;
    int rows_per_block = kWarpsPerBlock * 4;
    int blocks = (N + rows_per_block - 1) / rows_per_block;
    generic_i8_gemv_m1_multi_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, row_scale, y, N, K);
  } else if (M <= 4 && (K & 15) == 0 && aligned16) {
    constexpr int kWarpsPerBlock = 8;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    generic_i8_gemv_smallm_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, row_scale, y, M, N, K);
  } else if (M <= 9 && (K & 15) == 0 && aligned16) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    generic_i8_gemv_smallm_kernel<9><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, row_scale, y, M, N, K);
  } else {
    constexpr int kWarpsPerBlock = 8;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    generic_i8_gemv_scalar_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, row_scale, y, M, N, K);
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

cudaError_t generic_swiglu_bf16(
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
  generic_swiglu_bf16_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, numel);
  return cudaGetLastError();
}

cudaError_t generic_swiglu_concat_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream) {
  if (M <= 0 || F <= 0) return cudaErrorInvalidValue;
  int64_t numel = static_cast<int64_t>(M) * F;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_swiglu_concat_bf16_kernel<<<blocks, threads, 0, stream>>>(gate_up, out, numel, F);
  return cudaGetLastError();
}

cudaError_t generic_geglu_concat_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream) {
  if (M <= 0 || F <= 0) return cudaErrorInvalidValue;
  int64_t numel = static_cast<int64_t>(M) * F;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_geglu_concat_bf16_kernel<<<blocks, threads, 0, stream>>>(gate_up, out, numel, F);
  return cudaGetLastError();
}

cudaError_t generic_moe_reduce_weighted_bf16(
    const __nv_bfloat16* exp_out,
    const float* topk_weights,
    __nv_bfloat16* out,
    int top_k,
    int H,
    cudaStream_t stream) {
  if (top_k <= 0 || H <= 0) return cudaErrorInvalidValue;
  int threads = 256;
  int blocks = (H + threads - 1) / threads;
  generic_moe_reduce_weighted_bf16_kernel<<<blocks, threads, 0, stream>>>(exp_out, topk_weights, out, top_k, H);
  return cudaGetLastError();
}

cudaError_t generic_split_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    int M,
    int q_dim,
    int kv_dim,
    cudaStream_t stream) {
  if (M <= 0 || q_dim <= 0 || kv_dim <= 0) return cudaErrorInvalidValue;
  int stride = q_dim + 2 * kv_dim;
  int threads = 256;
  int bx = (stride + threads - 1) / threads;
  dim3 grid(bx, M);
  generic_split_qkv_bf16_kernel<<<grid, threads, 0, stream>>>(qkv, q, k, v, M, q_dim, kv_dim);
  return cudaGetLastError();
}

cudaError_t generic_add_bias_bf16(
    __nv_bfloat16* y,
    const __nv_bfloat16* bias,
    int M,
    int N,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0) return cudaErrorInvalidValue;
  int64_t numel = static_cast<int64_t>(M) * N;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(y, bias, numel, N);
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
    cudaStream_t stream,
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_qk_norm_rope_kv_write_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps, d_pos_opt);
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
    cudaStream_t stream,
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return cudaErrorInvalidValue;
  dim3 grid(Hq, M);
  if (D == 64) {
    generic_sdpa_bf16_warp_kernel<1><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 128) {
    generic_sdpa_bf16_warp_kernel<2><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 256) {
    generic_sdpa_bf16_warp_kernel<4><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 512) {
    generic_sdpa_bf16_warp_kernel<8><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(2 * D) * sizeof(float);
  generic_qk_norm_rope_kv_write_i8_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, k_scale, v_scale, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps, d_pos_opt);
  return cudaGetLastError();
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return cudaErrorInvalidValue;
  dim3 grid(Hq, M);
  if (D == 64) {
    generic_sdpa_i8_warp_kernel<1><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 128) {
    generic_sdpa_i8_warp_kernel<2><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 256) {
    generic_sdpa_i8_warp_kernel<4><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
  } else if (D == 512) {
    generic_sdpa_i8_warp_kernel<8><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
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

cudaError_t generic_argmax_bf16(
    const __nv_bfloat16* logits,
    int vocab_size,
    int32_t* out_id,
    cudaStream_t stream) {
  if (vocab_size <= 0) return cudaErrorInvalidValue;
  generic_argmax_bf16_kernel<<<1, 256, 0, stream>>>(logits, vocab_size, out_id);
  return cudaGetLastError();
}

cudaError_t generic_moe_router_topk_bf16(
    const __nv_bfloat16* router_logits,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    cudaStream_t stream) {
  if (M <= 0 || E <= 0 || E > 1024 || top_k <= 0 || top_k > E) return cudaErrorInvalidValue;
  generic_moe_router_topk_bf16_kernel<<<M, 256, 0, stream>>>(
      router_logits, topk_ids, topk_weights, E, top_k, norm_topk_prob);
  return cudaGetLastError();
}

cudaError_t generic_gather_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* row_ids,
    __nv_bfloat16* dst,
    int n_rows,
    int K,
    cudaStream_t stream) {
  if (n_rows <= 0 || K <= 0) return cudaErrorInvalidValue;
  int threads = (K >= 1024) ? 256 : 128;
  generic_gather_rows_bf16_kernel<<<n_rows, threads, 0, stream>>>(src, row_ids, dst, K);
  return cudaGetLastError();
}

cudaError_t generic_scatter_weighted_add_bf16(
    const __nv_bfloat16* src,
    const int32_t* row_ids,
    const float* weights,
    __nv_bfloat16* dst,
    int n_rows,
    int K,
    cudaStream_t stream) {
  if (n_rows <= 0 || K <= 0) return cudaErrorInvalidValue;
  int threads = (K >= 1024) ? 256 : 128;
  generic_scatter_weighted_add_bf16_kernel<<<n_rows, threads, 0, stream>>>(src, row_ids, weights, dst, K);
  return cudaGetLastError();
}

cudaError_t generic_weighted_add_bf16(
    const __nv_bfloat16* src,
    float weight,
    __nv_bfloat16* dst,
    int K,
    bool overwrite,
    cudaStream_t stream) {
  if (K <= 0) return cudaErrorInvalidValue;
  int threads = 256;
  int blocks = (K + threads - 1) / threads;
  generic_weighted_add_bf16_kernel<<<blocks, threads, 0, stream>>>(src, weight, dst, K, overwrite);
  return cudaGetLastError();
}

}  // namespace smiddy::cuda
