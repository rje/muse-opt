#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <type_traits>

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

template <int MAX_SLOTS>
__global__ void generic_rmsnorm_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ y,
    int K,
    float eps) {
  const int row = blockIdx.x;
  const int K8 = K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * K);
  uint4* yr = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * K);
  const uint4* w8 = w_bf16 ? reinterpret_cast<const uint4*>(w_bf16) : nullptr;

  float v_reg[MAX_SLOTS][8];
  float sq = 0.0f;
  #pragma unroll
  for (int s = 0; s < MAX_SLOTS; ++s) {
    int idx = threadIdx.x + s * blockDim.x;
    if (idx < K8) {
      uint4 raw = xr[idx];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        v_reg[s][2 * j + 0] = f.x;
        v_reg[s][2 * j + 1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
      }
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(K) + eps);
  #pragma unroll
  for (int s = 0; s < MAX_SLOTS; ++s) {
    int idx = threadIdx.x + s * blockDim.x;
    if (idx < K8) {
      __nv_bfloat162 out2[4];
      if (w8 != nullptr) {
        uint4 wr = w8[idx];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __bfloat1622float2(wb[j]);
          out2[j] = __floats2bfloat162_rn(
              v_reg[s][2 * j + 0] * inv_rms * wf.x,
              v_reg[s][2 * j + 1] * inv_rms * wf.y);
        }
      } else if (w_f32 != nullptr) {
        float4 wf0 = *reinterpret_cast<const float4*>(w_f32 + idx * 8);
        float4 wf1 = *reinterpret_cast<const float4*>(w_f32 + idx * 8 + 4);
        out2[0] = __floats2bfloat162_rn(v_reg[s][0] * inv_rms * wf0.x, v_reg[s][1] * inv_rms * wf0.y);
        out2[1] = __floats2bfloat162_rn(v_reg[s][2] * inv_rms * wf0.z, v_reg[s][3] * inv_rms * wf0.w);
        out2[2] = __floats2bfloat162_rn(v_reg[s][4] * inv_rms * wf1.x, v_reg[s][5] * inv_rms * wf1.y);
        out2[3] = __floats2bfloat162_rn(v_reg[s][6] * inv_rms * wf1.z, v_reg[s][7] * inv_rms * wf1.w);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          out2[j] = __floats2bfloat162_rn(
              v_reg[s][2 * j + 0] * inv_rms,
              v_reg[s][2 * j + 1] * inv_rms);
        }
      }
      yr[idx] = *reinterpret_cast<const uint4*>(out2);
    }
  }
}

__global__ void generic_residual_add_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ x_inout,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ y_norm,
    int K,
    float eps) {
  int row = blockIdx.x;
  __nv_bfloat16* xr = x_inout + static_cast<size_t>(row) * K;
  const __nv_bfloat16* rr = res + static_cast<size_t>(row) * K;
  __nv_bfloat16* yr = y_norm + static_cast<size_t>(row) * K;

  float sq = 0.0f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    __nv_bfloat16 sb = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(rr[i]));
    xr[i] = sb;
    float v = __bfloat162float(sb);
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

template <int MAX_SLOTS>
__global__ void generic_residual_add_rmsnorm_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ x_inout,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ y_norm,
    int K,
    float eps) {
  const int row = blockIdx.x;
  const int K8 = K >> 3;
  uint4* xr = reinterpret_cast<uint4*>(x_inout + static_cast<size_t>(row) * K);
  const uint4* rr = reinterpret_cast<const uint4*>(res + static_cast<size_t>(row) * K);
  uint4* yr = reinterpret_cast<uint4*>(y_norm + static_cast<size_t>(row) * K);
  const uint4* w8 = w_bf16 ? reinterpret_cast<const uint4*>(w_bf16) : nullptr;

  float v_reg[MAX_SLOTS][8];
  float sq = 0.0f;
  #pragma unroll
  for (int s = 0; s < MAX_SLOTS; ++s) {
    int idx = threadIdx.x + s * blockDim.x;
    if (idx < K8) {
      uint4 rx = xr[idx];
      uint4 rres = rr[idx];
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
      const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&rres);
      __nv_bfloat162 out_x[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(bx[j]);
        float2 fr = __bfloat1622float2(br[j]);
        __nv_bfloat162 sb = __floats2bfloat162_rn(fx.x + fr.x, fx.y + fr.y);
        out_x[j] = sb;
        float2 fv = __bfloat1622float2(sb);
        v_reg[s][2 * j + 0] = fv.x;
        v_reg[s][2 * j + 1] = fv.y;
        sq = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sq));
      }
      xr[idx] = *reinterpret_cast<const uint4*>(out_x);
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(K) + eps);
  #pragma unroll
  for (int s = 0; s < MAX_SLOTS; ++s) {
    int idx = threadIdx.x + s * blockDim.x;
    if (idx < K8) {
      __nv_bfloat162 out2[4];
      if (w8 != nullptr) {
        uint4 wr = w8[idx];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __bfloat1622float2(wb[j]);
          out2[j] = __floats2bfloat162_rn(
              v_reg[s][2 * j + 0] * inv_rms * wf.x,
              v_reg[s][2 * j + 1] * inv_rms * wf.y);
        }
      } else if (w_f32 != nullptr) {
        float4 wf0 = *reinterpret_cast<const float4*>(w_f32 + idx * 8);
        float4 wf1 = *reinterpret_cast<const float4*>(w_f32 + idx * 8 + 4);
        out2[0] = __floats2bfloat162_rn(v_reg[s][0] * inv_rms * wf0.x, v_reg[s][1] * inv_rms * wf0.y);
        out2[1] = __floats2bfloat162_rn(v_reg[s][2] * inv_rms * wf0.z, v_reg[s][3] * inv_rms * wf0.w);
        out2[2] = __floats2bfloat162_rn(v_reg[s][4] * inv_rms * wf1.x, v_reg[s][5] * inv_rms * wf1.y);
        out2[3] = __floats2bfloat162_rn(v_reg[s][6] * inv_rms * wf1.z, v_reg[s][7] * inv_rms * wf1.w);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          out2[j] = __floats2bfloat162_rn(
              v_reg[s][2 * j + 0] * inv_rms,
              v_reg[s][2 * j + 1] * inv_rms);
        }
      }
      yr[idx] = *reinterpret_cast<const uint4*>(out2);
    }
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
    int H,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate,
    const int32_t* __restrict__ topk_ids,
    int ep_begin,
    int ep_end) {
  int m = blockIdx.y;
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h < H) {
    const float* wm = topk_weights + static_cast<size_t>(m) * top_k;
    const int32_t* idm = topk_ids ? (topk_ids + static_cast<size_t>(m) * top_k) : nullptr;
    const __nv_bfloat16* em = exp_out + static_cast<size_t>(m) * top_k * H + h;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      if (idm != nullptr) {
        int eid = idm[k];
        if (eid < ep_begin || eid >= ep_end) continue;
      }
      acc += wm[k] * __bfloat162float(em[static_cast<size_t>(k) * H]);
    }
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate != nullptr) {
        float g = __bfloat162float(shared_gate[m]);
        sg = 1.0f / (1.0f + expf(-g));
      }
      acc += sg * __bfloat162float(shared_out[static_cast<size_t>(m) * H + h]);
    }
    out[static_cast<size_t>(m) * H + h] = __float2bfloat16_rn(acc);
  }
}

__global__ void generic_moe_reduce_weighted_bf16_u4_kernel(
    const uint4* __restrict__ exp_out,
    const float* __restrict__ topk_weights,
    uint4* __restrict__ out,
    int top_k,
    int H8,
    const uint4* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate,
    const int32_t* __restrict__ topk_ids,
    int ep_begin,
    int ep_end) {
  const int m = blockIdx.y;
  const int h8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (h8 >= H8) return;
  const float* wm = topk_weights + static_cast<size_t>(m) * top_k;
  const int32_t* idm = topk_ids ? (topk_ids + static_cast<size_t>(m) * top_k) : nullptr;
  const uint4* em = exp_out + static_cast<size_t>(m) * top_k * H8 + h8;
  float acc[8] = {};
  for (int k = 0; k < top_k; ++k) {
    if (idm != nullptr) {
      int eid = idm[k];
      if (eid < ep_begin || eid >= ep_end) continue;
    }
    const float w = wm[k];
    uint4 v = em[static_cast<size_t>(k) * H8];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f2 = __bfloat1622float2(b2[j]);
      acc[2 * j + 0] = fmaf(w, f2.x, acc[2 * j + 0]);
      acc[2 * j + 1] = fmaf(w, f2.y, acc[2 * j + 1]);
    }
  }
  if (shared_out != nullptr) {
    float sg = 1.0f;
    if (shared_gate != nullptr) {
      float g = __bfloat162float(shared_gate[m]);
      sg = 1.0f / (1.0f + expf(-g));
    }
    uint4 sv = shared_out[static_cast<size_t>(m) * H8 + h8];
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f2 = __bfloat1622float2(sb2[j]);
      acc[2 * j + 0] = fmaf(sg, f2.x, acc[2 * j + 0]);
      acc[2 * j + 1] = fmaf(sg, f2.y, acc[2 * j + 1]);
    }
  }
  uint4 ov;
  __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    ob2[j] = __float22bfloat162_rn(make_float2(acc[2 * j + 0], acc[2 * j + 1]));
  }
  out[static_cast<size_t>(m) * H8 + h8] = ov;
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

__global__ void generic_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t numel,
    float* __restrict__ d_amax) {
  float local_max = 0.0f;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < numel; i += stride) {
    float v = fabsf(__bfloat162float(x[i]));
    if (v > local_max) local_max = v;
  }
  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0 && bmax > 0.0f) {
    atomicMax(reinterpret_cast<int*>(d_amax), __float_as_int(bmax));
  }
}

__global__ void generic_quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    float w_pts,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int rows,
    int K) {
  int n_groups = K >> 4;
  int64_t group_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
  int lane = threadIdx.x & 15;
  int64_t total_groups = static_cast<int64_t>(rows) * n_groups;
  if (group_id >= total_groups) return;

  int64_t row = group_id / n_groups;
  int grp = static_cast<int>(group_id - row * n_groups);
  float val = __bfloat162float(w_bf16[row * K + (grp << 4) + lane]);

  float amax = fabsf(val);
  unsigned mask = __activemask();
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

  float raw_sc = (w_pts > 0.0f) ? fminf(amax / (kFp4Max * w_pts), kFp8E4M3Max) : 0.0f;
  __nv_fp8_storage_t sc_byte = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  float sc_f = __half2float(__half_raw{__nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3)});
  float eff = sc_f * w_pts;

  float scaled = (eff > 0.0f) ? (val / eff) : 0.0f;
  uint8_t code = fp32_to_fp4_e2m1_rn(scaled);
  uint8_t partner = static_cast<uint8_t>(__shfl_down_sync(mask, code, 1));

  if ((lane & 1) == 0) {
    out_q[row * (K >> 1) + (grp << 3) + (lane >> 1)] = (code & 0x0Fu) | ((partner & 0x0Fu) << 4);
  }
  if (lane == 0) {
    out_s[row * n_groups + grp] = static_cast<uint8_t>(sc_byte);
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
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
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
    const int32_t* __restrict__ d_pos_opt,
    bool norm_1plus,
    int rotary_dim,
    const float* __restrict__ k_key_mean = nullptr,
    float* __restrict__ k_mu_accum = nullptr) {
  // Grid: (Hq + Hkv, M). One block per (head, token).
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int eff_rot = (rotary_dim > 0 && rotary_dim < D) ? rotary_dim : D;
  int half_r = eff_rot >> 1;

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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_rms * w;
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2bfloat16_rn(smem_head[d]);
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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_k * w;
      }
    }
    if (k_mu_accum != nullptr) {
      float* acc_row = k_mu_accum + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&acc_row[d], smem_head[d]);
      }
    }
    if (k_key_mean != nullptr) {
      const float* mu_row = k_key_mean + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        smem_head[d] -= mu_row[d];
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      k_dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      k_dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      k_dst[d] = __float2bfloat16_rn(smem_head[d]);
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
    const int32_t* __restrict__ d_pos_opt,
    bool norm_1plus,
    int rotary_dim,
    const float* __restrict__ k_key_mean = nullptr,
    float* __restrict__ k_mu_accum = nullptr) {
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int eff_rot = (rotary_dim > 0 && rotary_dim < D) ? rotary_dim : D;
  int half_r = eff_rot >> 1;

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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_rms * w;
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2bfloat16_rn(smem_head[d]);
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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_k * w;
      }
    }
    if (k_mu_accum != nullptr) {
      float* acc_row = k_mu_accum + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&acc_row[d], smem_head[d]);
      }
    }
    if (k_key_mean != nullptr) {
      const float* mu_row = k_key_mean + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        smem_head[d] -= mu_row[d];
      }
    }
    __syncthreads();
    float amax_k = 0.0f;
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      float r0 = x0 * c - x1 * s;
      float r1 = x1 * c + x0 * s;
      smem_rot[j] = r0;
      smem_rot[j + half_r] = r1;
      amax_k = fmaxf(amax_k, fmaxf(fabsf(r0), fabsf(r1)));
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      float v = smem_head[d];
      smem_rot[d] = v;
      amax_k = fmaxf(amax_k, fabsf(v));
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

// ============================================================================
// Sprint 5D: Group-32 Offset-8 Symmetric INT4 (Q4) KV Cache Helpers & Kernels
// ============================================================================

__global__ void generic_qk_norm_rope_kv_write_q4_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_bf16,
    const float* __restrict__ q_norm_f32,
    const __nv_bfloat16* __restrict__ k_norm_bf16,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale,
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
    const int32_t* __restrict__ d_pos_opt,
    bool norm_1plus,
    int rotary_dim,
    const float* __restrict__ k_key_mean = nullptr,
    float* __restrict__ k_mu_accum = nullptr) {
  int m = blockIdx.y;
  int h_idx = blockIdx.x;
  int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int eff_rot = (rotary_dim > 0 && rotary_dim < D) ? rotary_dim : D;
  int half_r = eff_rot >> 1;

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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_rms * w;
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
      dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2bfloat16_rn(smem_head[d]);
    }
  } else {
    int kv_h = h_idx - Hq;
    int slot = (ring_mode && cache_cap > 0) ? (pos % cache_cap) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    int n_groups = D >> 5;
    size_t row_idx = static_cast<size_t>(slot) * Hkv + kv_h;

    const __nv_bfloat16* k_src = k_in + (static_cast<size_t>(m) * Hkv + kv_h) * D;
    uint8_t* k_dst = k_cache + row_idx * (D >> 1);
    uint8_t* v_dst = v_cache + row_idx * (D >> 1);
    uint16_t* k_sc_dst = k_scale + row_idx * n_groups;
    uint16_t* v_sc_dst = v_scale + row_idx * n_groups;

    // 1. Write V first (when k_eq_v, V uses raw K BEFORE k_norm and RoPE).
    const __nv_bfloat16* v_src = k_eq_v ? k_src : (v_in + (static_cast<size_t>(m) * Hkv + kv_h) * D);
    if (v_src != nullptr) {
      float sq_v = 0.0f;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vv = __bfloat162float(v_src[d]);
        smem_head[d] = vv;
        sq_v += vv * vv;
      }
      if (apply_v_norm) {
        float inv_v = rsqrtf(block_reduce_sum(sq_v) / static_cast<float>(D) + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
          smem_head[d] = smem_head[d] * inv_v;
        }
      }
      __syncthreads();
      for (int g = wid; g < n_groups; g += nwarps) {
        float val = smem_head[g * 32 + lane];
        float am = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        }
        __half h_sc = __float2half(fmaxf(am / 7.0f, 1e-7f));
        float sc = __half2float(h_sc);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = static_cast<int>(rintf(fminf(fmaxf(val * inv, -7.0f), 7.0f))) + 8;
        int q_odd = __shfl_down_sync(0xffffffffu, q, 1);
        if ((lane & 1) == 0) {
          v_dst[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q & 0x0F) | ((q_odd & 0x0F) << 4));
        }
        if (lane == 0) {
          v_sc_dst[g] = *reinterpret_cast<const uint16_t*>(&h_sc);
        }
      }
      __syncthreads();
    }

    // 2. Load K, apply optional k_norm and HF rotate_half RoPE, quantize to group-32 Q4.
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
        if (norm_1plus) w += 1.0f;
        smem_head[d] = smem_head[d] * inv_k * w;
      }
    }
    if (k_mu_accum != nullptr) {
      float* acc_row = k_mu_accum + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&acc_row[d], smem_head[d]);
      }
    }
    if (k_key_mean != nullptr) {
      const float* mu_row = k_key_mean + static_cast<size_t>(kv_h) * D;
      for (int d = threadIdx.x; d < D; d += blockDim.x) {
        smem_head[d] -= mu_row[d];
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = smem_head[j];
      float x1 = smem_head[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      smem_rot[j] = x0 * c - x1 * s;
      smem_rot[j + half_r] = x1 * c + x0 * s;
    }
    for (int d = eff_rot + threadIdx.x; d < D; d += blockDim.x) {
      smem_rot[d] = smem_head[d];
    }
    __syncthreads();
    for (int g = wid; g < n_groups; g += nwarps) {
      float val = smem_rot[g * 32 + lane];
      float am = fabsf(val);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
      }
      __half h_sc = __float2half(fmaxf(am / 7.0f, 1e-7f));
      float sc = __half2float(h_sc);
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      int q = static_cast<int>(rintf(fminf(fmaxf(val * inv, -7.0f), 7.0f))) + 8;
      int q_odd = __shfl_down_sync(0xffffffffu, q, 1);
      if ((lane & 1) == 0) {
        k_dst[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q & 0x0F) | ((q_odd & 0x0F) << 4));
      }
      if (lane == 0) {
        k_sc_dst[g] = *reinterpret_cast<const uint16_t*>(&h_sc);
      }
    }
  }
}

// Element layout matches load_bf16_vec_as_f32<VEC_PAIRS> 1-for-1 for every D in {64, 128, 256, 512}.
// Applies the group-32 FP16 scale inline.
template <int VEC_PAIRS>
__device__ __forceinline__ void load_q4_vec_as_f32(
    const uint8_t* __restrict__ ptr,
    const uint16_t* __restrict__ sc_ptr,
    int lane,
    float out[2 * VEC_PAIRS]) {
  if constexpr (VEC_PAIRS == 1) {
    uint8_t b = ptr[lane];
    float sc = __half2float(*reinterpret_cast<const __half*>(&sc_ptr[lane >> 4]));
    out[0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
    out[1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
  } else if constexpr (VEC_PAIRS == 2) {
    uint16_t u = reinterpret_cast<const uint16_t*>(ptr)[lane];
    float sc = __half2float(*reinterpret_cast<const __half*>(&sc_ptr[lane >> 3]));
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t b = (u >> (j * 8)) & 0xFFu;
      out[2 * j + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
      out[2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
    }
  } else if constexpr (VEC_PAIRS == 4) {
    uint32_t u = reinterpret_cast<const uint32_t*>(ptr)[lane];
    float sc = __half2float(*reinterpret_cast<const __half*>(&sc_ptr[lane >> 2]));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t b = (u >> (j * 8)) & 0xFFu;
      out[2 * j + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
      out[2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
    }
  } else {
    static_assert(VEC_PAIRS == 8, "unsupported VEC_PAIRS");
    const uint32_t* u4 = reinterpret_cast<const uint32_t*>(ptr);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint32_t u = u4[lane + c * 32];
      float sc = __half2float(*reinterpret_cast<const __half*>(&sc_ptr[c * 8 + (lane >> 2)]));
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b = (u >> (j * 8)) & 0xFFu;
        out[c * 8 + 2 * j + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
        out[c * 8 + 2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
      }
    }
  }
}

// Add rotated pre-RoPE key mean R_p(mu_{l,h}) back to a lane's FP32 key register vector
// (matches load_q4_vec_as_f32<VEC_PAIRS> lane-to-dimension mapping).
template <int VEC_PAIRS>
__device__ __forceinline__ void sdpa_add_rope_mu_reg(
    float k_reg[2 * VEC_PAIRS],
    int lane,
    int p,
    const float* __restrict__ mu_row,
    const float* __restrict__ inv_freq,
    int rotary_dim) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  const int eff_rot = (rotary_dim > 0 && rotary_dim < D) ? rotary_dim : D;
  const int half_r = eff_rot >> 1;
  #pragma unroll
  for (int i = 0; i < E; ++i) {
    int d;
    if constexpr (VEC_PAIRS == 1) {
      d = lane * 2 + i;
    } else if constexpr (VEC_PAIRS == 2) {
      d = lane * 4 + i;
    } else if constexpr (VEC_PAIRS == 4) {
      d = lane * 8 + i;
    } else {
      d = (i < 8) ? (lane * 8 + i) : (256 + lane * 8 + (i - 8));
    }
    if (d < half_r) {
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) __sincosf(static_cast<float>(p) * inv_freq[d], &s, &c);
      k_reg[i] += mu_row[d] * c - mu_row[d + half_r] * s;
    } else if (d < eff_rot) {
      int j = d - half_r;
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) __sincosf(static_cast<float>(p) * inv_freq[j], &s, &c);
      k_reg[i] += mu_row[d] * c + mu_row[j] * s;
    } else {
      k_reg[i] += mu_row[d];
    }
  }
}

// Shared-memory table + 5-register per-lane vectorized BF16x2 RoPE-mu state for D=128 full-RoPE tiles.
// Keeps constant mu/dc/ds/dcs/dss in 1.75 KB smem instead of live registers across MMA loops.
template <bool HAS_MU>
struct RopeMuD128Smem {
  float mu[HAS_MU ? 128 : 1];
  float invf[HAS_MU ? 64 : 1];
  float dc[HAS_MU ? 64 : 1];
  float ds[HAS_MU ? 64 : 1];
  float dcs[HAS_MU ? 64 : 1];
  float dss[HAS_MU ? 64 : 1];

  __device__ __forceinline__ void init_cta(
      const float* __restrict__ mu_row,
      const float* __restrict__ inv_freq,
      int tile_stride,
      int tid,
      int nthreads) {
    if constexpr (HAS_MU) {
      for (int d = tid; d < 128; d += nthreads) {
        mu[d] = mu_row[d];
      }
      for (int j = tid; j < 64; j += nthreads) {
        const float w = inv_freq ? inv_freq[j] : 0.0f;
        invf[j] = w;
        __sincosf(w, &ds[j], &dc[j]);
        __sincosf(static_cast<float>(tile_stride) * w, &dss[j], &dcs[j]);
      }
    }
  }
};

struct RopeMuD128LanePhase {
  float c0 = 1.0f, s0 = 0.0f, c1 = 1.0f, s1 = 0.0f;
  int step_ctr = 0;

  template <bool HAS_MU>
  __device__ __forceinline__ void init(
      const RopeMuD128Smem<HAS_MU>& sm, int lane, int first_pos) {
    if constexpr (HAS_MU) {
      const int j0 = lane * 2;
      __sincosf(static_cast<float>(first_pos) * sm.invf[j0], &s0, &c0);
      __sincosf(static_cast<float>(first_pos) * sm.invf[j0 + 1], &s1, &c1);
      step_ctr = 0;
    }
  }

  template <int N_ROWS, bool HAS_MU>
  __device__ __forceinline__ void apply_and_advance(
      const RopeMuD128Smem<HAS_MU>& sm,
      __nv_bfloat16* sK_base,
      int stride,
      int lane,
      int row_off,
      int tile_start,
      int tile_len) {
    if constexpr (HAS_MU) {
      const int j0 = lane * 2;
      if ((step_ctr & 7) == 0 && step_ctr > 0) {
        const float fp = static_cast<float>(tile_start + row_off);
        __sincosf(fp * sm.invf[j0], &s0, &c0);
        __sincosf(fp * sm.invf[j0 + 1], &s1, &c1);
      }
      const float ma0 = sm.mu[j0], ma1 = sm.mu[j0 + 1];
      const float mb0 = sm.mu[j0 + 64], mb1 = sm.mu[j0 + 65];
      const float dc0 = sm.dc[j0], ds0 = sm.ds[j0];
      const float dc1 = sm.dc[j0 + 1], ds1 = sm.ds[j0 + 1];
      float tc0 = c0, ts0 = s0, tc1 = c1, ts1 = s1;
      #pragma unroll
      for (int tk = 0; tk < N_ROWS; ++tk) {
        const int r = row_off + tk;
        if (r < tile_len) {
          __nv_bfloat16* row = sK_base + r * stride;
          const __nv_bfloat162 add_lo = __floats2bfloat162_rn(
              fmaf(ma0, tc0, -mb0 * ts0), fmaf(ma1, tc1, -mb1 * ts1));
          const __nv_bfloat162 add_hi = __floats2bfloat162_rn(
              fmaf(mb0, tc0, ma0 * ts0), fmaf(mb1, tc1, ma1 * ts1));
          __nv_bfloat162* p_lo = reinterpret_cast<__nv_bfloat162*>(row + j0);
          __nv_bfloat162* p_hi = reinterpret_cast<__nv_bfloat162*>(row + j0 + 64);
          *p_lo = __hadd2(*p_lo, add_lo);
          *p_hi = __hadd2(*p_hi, add_hi);
        }
        const float n0 = fmaf(tc0, dc0, -ts0 * ds0);
        ts0 = fmaf(ts0, dc0, tc0 * ds0);
        tc0 = n0;
        const float n1 = fmaf(tc1, dc1, -ts1 * ds1);
        ts1 = fmaf(ts1, dc1, tc1 * ds1);
        tc1 = n1;
      }
      const float dcs0 = sm.dcs[j0], dss0 = sm.dss[j0];
      const float dcs1 = sm.dcs[j0 + 1], dss1 = sm.dss[j0 + 1];
      const float nc0 = fmaf(c0, dcs0, -s0 * dss0);
      s0 = fmaf(s0, dcs0, c0 * dss0);
      c0 = nc0;
      const float nc1 = fmaf(c1, dcs1, -s1 * dss1);
      s1 = fmaf(s1, dcs1, c1 * dss1);
      c1 = nc1;
      ++step_ctr;
    }
  }
};

// Add rotated pre-RoPE key mean R_p(mu_{l,h}) back to a shared-memory BF16 K tile
// using trigonometric angle-addition recurrence (1 __sincosf per frequency per tile).
template <int D, int STRIDE>
__device__ __forceinline__ void sdpa_add_rope_mu_tile(
    __nv_bfloat16* sK_base,
    int tile_start,
    int tile_len,
    const float* __restrict__ mu_row,
    const float* __restrict__ inv_freq,
    int rotary_dim,
    int tid,
    int nthreads) {
  const int eff_rot = (rotary_dim > 0 && rotary_dim < D) ? rotary_dim : D;
  const int half_r = eff_rot >> 1;
  for (int j = tid; j < half_r; j += nthreads) {
    const float ma = mu_row[j];
    const float mb = mu_row[j + half_r];
    float dc = 1.0f, ds = 0.0f, c = 1.0f, s = 0.0f;
    if (inv_freq != nullptr) {
      const float w = inv_freq[j];
      __sincosf(w, &ds, &dc);
      __sincosf(static_cast<float>(tile_start) * w, &s, &c);
    }
    for (int tk = 0; tk < tile_len; ++tk) {
      __nv_bfloat16* row = sK_base + tk * STRIDE;
      const float r0 = ma * c - mb * s;
      const float r1 = mb * c + ma * s;
      row[j] = __float2bfloat16_rn(__bfloat162float(row[j]) + r0);
      row[j + half_r] = __float2bfloat16_rn(__bfloat162float(row[j + half_r]) + r1);
      const float cn = c * dc - s * ds;
      s = s * dc + c * ds;
      c = cn;
    }
  }
  for (int d = eff_rot + tid; d < D; d += nthreads) {
    const float md = mu_row[d];
    for (int tk = 0; tk < tile_len; ++tk) {
      __nv_bfloat16* row = sK_base + tk * STRIDE;
      row[d] = __float2bfloat16_rn(__bfloat162float(row[d]) + md);
    }
  }
}

template <int VEC_PAIRS>
__global__ void generic_sdpa_q4_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  constexpr int N_SC = D >> 5;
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
  if (!ring_mode && kv_end > cache_cap) kv_end = cache_cap;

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
    size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
    const uint8_t* k_ptr = k_cache + row_idx * (D >> 1);
    const uint8_t* v_ptr = v_cache + row_idx * (D >> 1);
    const uint16_t* ks_ptr = k_scale + row_idx * N_SC;
    const uint16_t* vs_ptr = v_scale + row_idx * N_SC;

    float k_reg[E];
    load_q4_vec_as_f32<VEC_PAIRS>(k_ptr, ks_ptr, lane, k_reg);
    if (k_key_mean != nullptr) {
      sdpa_add_rope_mu_reg<VEC_PAIRS>(
          k_reg, lane, p, k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim);
    }
    float partial = 0.0f;
    #pragma unroll
    for (int i = 0; i < E; ++i) partial = fmaf(q_reg[i], k_reg[i], partial);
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
    load_q4_vec_as_f32<VEC_PAIRS>(v_ptr, vs_ptr, lane, v_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      acc[i] = fmaf(beta, v_reg[i], acc[i] * alpha);
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
  store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
}

// ============================================================================
// Sprint 4A/5D: GQA-Shared Split-KV FlashDecoding + BF16-MMA FlashAttention Prefill
// ============================================================================

constexpr int kSdpaMaxSplits = 32;
constexpr int kSdpaMaxDevices = 16;
constexpr float kLog2e = 1.44269504088896340736f;

struct SdpaScratchState {
  float* part_o = nullptr;
  float2* part_ml = nullptr;
  size_t cap_o = 0;   // in float elements
  size_t cap_ml = 0;  // in float2 elements
};

static SdpaScratchState g_sdpa_scratch[kSdpaMaxDevices];

static cudaError_t ensure_sdpa_scratch(int M, int Hq, int S, int D, bool allow_alloc) {
  int dev = 0;
  cudaError_t ce = cudaGetDevice(&dev);
  if (ce != cudaSuccess) return ce;
  if (dev < 0 || dev >= kSdpaMaxDevices) return cudaErrorInvalidDevice;
  auto& st = g_sdpa_scratch[dev];
  size_t need_ml = static_cast<size_t>(M) * Hq * S;
  size_t need_o = need_ml * D;
  if (st.part_o != nullptr && st.part_ml != nullptr && st.cap_o >= need_o && st.cap_ml >= need_ml) {
    return cudaSuccess;
  }
  if (!allow_alloc) return cudaErrorNotReady;
  size_t new_ml = (need_ml > st.cap_ml) ? need_ml : st.cap_ml;
  size_t new_o = (need_o > st.cap_o) ? need_o : st.cap_o;
  if (st.part_o) { cudaFree(st.part_o); st.part_o = nullptr; st.cap_o = 0; }
  if (st.part_ml) { cudaFree(st.part_ml); st.part_ml = nullptr; st.cap_ml = 0; }
  ce = cudaMalloc(&st.part_o, new_o * sizeof(float));
  if (ce != cudaSuccess) return ce;
  ce = cudaMalloc(&st.part_ml, new_ml * sizeof(float2));
  if (ce != cudaSuccess) {
    cudaFree(st.part_o);
    st.part_o = nullptr;
    return ce;
  }
  st.cap_o = new_o;
  st.cap_ml = new_ml;
  return cudaSuccess;
}

template <int VEC_PAIRS, int KV_MODE>
__global__ void generic_sdpa_splitkv_gqa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const void* __restrict__ k_scale_v,
    const void* __restrict__ v_scale_v,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  constexpr int BK = (D <= 128) ? 16 : ((D == 256) ? 8 : 4);
  constexpr int ROW_ELEMS = (KV_MODE == 2) ? (D / 2) : D;
  constexpr int N_SC = D >> 5;
  using KVT = typename std::conditional<KV_MODE == 0, __nv_bfloat16,
              typename std::conditional<KV_MODE == 1, int8_t, uint8_t>::type>::type;
  constexpr int BYTES_PER_ROW = ROW_ELEMS * static_cast<int>(sizeof(KVT));
  constexpr int VEC16_PER_ROW = BYTES_PER_ROW / 16;
  constexpr int VEC16_PER_TILE = BK * VEC16_PER_ROW;

  __shared__ __align__(16) KVT sK[BK][ROW_ELEMS];
  __shared__ __align__(16) KVT sV[BK][ROW_ELEMS];
  __shared__ float sKs_i8[KV_MODE == 1 ? BK : 1];
  __shared__ float sVs_i8[KV_MODE == 1 ? BK : 1];
  __shared__ uint16_t sKs_q4[KV_MODE == 2 ? BK : 1][KV_MODE == 2 ? N_SC : 1];
  __shared__ uint16_t sVs_q4[KV_MODE == 2 ? BK : 1][KV_MODE == 2 ? N_SC : 1];

  int gqa = Hq / Hkv;
  int groups_per_kvh = (gqa + 7) / 8;
  int hkv = blockIdx.x / groups_per_kvh;
  int grp = blockIdx.x % groups_per_kvh;
  int split = blockIdx.y;
  int m = blockIdx.z;

  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int hq_local = grp * 8 + warp;
  int hq = hkv * gqa + hq_local;
  bool valid_head = (hq_local < gqa && hq < Hq);

  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int kv_start = 0;
  if (window_size > 0 && q_pos - window_size + 1 > 0) {
    kv_start = q_pos - window_size + 1;
  }
  int kv_end = q_pos + 1;
  if (!ring_mode && kv_end > cache_cap) kv_end = cache_cap;
  int kv_len = kv_end - kv_start;
  int chunk = (kv_len > 0) ? ((kv_len + num_splits - 1) / num_splits) : 0;
  int p_begin = kv_start + split * chunk;
  int p_end = min(kv_end, p_begin + chunk);

  size_t ml_idx = (static_cast<size_t>(m) * Hq + hq) * num_splits + split;
  if (p_begin >= p_end) {
    if (valid_head && lane == 0) part_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
    return;
  }

  float q_reg[E];
  float acc[E];
  if (valid_head) {
    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(m) * Hq + hq) * D;
    load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      q_reg[i] *= scale;
      acc[i] = 0.0f;
    }
  }

  const KVT* k_base = reinterpret_cast<const KVT*>(k_cache_v);
  const KVT* v_base = reinterpret_cast<const KVT*>(v_cache_v);
  const float* k_sc_f = reinterpret_cast<const float*>(k_scale_v);
  const float* v_sc_f = reinterpret_cast<const float*>(v_scale_v);
  const uint16_t* k_sc_u16 = reinterpret_cast<const uint16_t*>(k_scale_v);
  const uint16_t* v_sc_u16 = reinterpret_cast<const uint16_t*>(v_scale_v);

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int tile_p = p_begin; tile_p < p_end; tile_p += BK) {
    int tile_len = min(BK, p_end - tile_p);
    // Cooperative 128-bit load of K and V rows shared across all warps in the GQA group.
    uint4* sK_u4 = reinterpret_cast<uint4*>(&sK[0][0]);
    uint4* sV_u4 = reinterpret_cast<uint4*>(&sV[0][0]);
    for (int vi = threadIdx.x; vi < VEC16_PER_TILE; vi += blockDim.x) {
      int r = vi / VEC16_PER_ROW;
      int c = vi % VEC16_PER_ROW;
      if (r < tile_len) {
        int p = tile_p + r;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_off = (static_cast<size_t>(slot) * Hkv + hkv) * VEC16_PER_ROW + c;
        sK_u4[vi] = reinterpret_cast<const uint4*>(k_base)[row_off];
        sV_u4[vi] = reinterpret_cast<const uint4*>(v_base)[row_off];
      }
    }
    if constexpr (KV_MODE == 1) {
      if (threadIdx.x < tile_len) {
        int p = tile_p + threadIdx.x;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
        sKs_i8[threadIdx.x] = k_sc_f[sc_idx];
        sVs_i8[threadIdx.x] = v_sc_f[sc_idx];
      }
    } else if constexpr (KV_MODE == 2) {
      int total_sc = tile_len * N_SC;
      for (int si = threadIdx.x; si < total_sc; si += blockDim.x) {
        int r = si / N_SC;
        int g = si - r * N_SC;
        int p = tile_p + r;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t sc_idx = (static_cast<size_t>(slot) * Hkv + hkv) * N_SC + g;
        sKs_q4[r][g] = k_sc_u16[sc_idx];
        sVs_q4[r][g] = v_sc_u16[sc_idx];
      }
    }
    __syncthreads();

    if (valid_head) {
      for (int bk = 0; bk < tile_len; ++bk) {
        float k_reg[E];
        float v_reg[E];
        if constexpr (KV_MODE == 2) {
          load_q4_vec_as_f32<VEC_PAIRS>(&sK[bk][0], &sKs_q4[bk][0], lane, k_reg);
          if (k_key_mean != nullptr) {
            sdpa_add_rope_mu_reg<VEC_PAIRS>(
                k_reg, lane, tile_p + bk, k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim);
          }
        } else if constexpr (KV_MODE == 1) {
          load_i8_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        } else {
          load_bf16_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        }
        float partial = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) {
          partial = fmaf(q_reg[i], k_reg[i], partial);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          partial += __shfl_xor_sync(0xffffffffu, partial, off);
        }
        if constexpr (KV_MODE == 1) partial *= sKs_i8[bk];

        float m_new = fmaxf(m_i, partial);
        float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        float beta = expf(partial - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        float pv = (KV_MODE == 1) ? (beta * sVs_i8[bk]) : beta;
        if constexpr (KV_MODE == 2) {
          load_q4_vec_as_f32<VEC_PAIRS>(&sV[bk][0], &sVs_q4[bk][0], lane, v_reg);
        } else if constexpr (KV_MODE == 1) {
          load_i8_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        } else {
          load_bf16_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        }
        #pragma unroll
        for (int i = 0; i < E; ++i) {
          acc[i] = fmaf(pv, v_reg[i], acc[i] * alpha);
        }
      }
    }
    __syncthreads();
  }

  if (valid_head) {
    if (lane == 0) part_ml[ml_idx] = make_float2(m_i, l_i);
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* po = part_o + ml_idx * D;
    #pragma unroll
    for (int p = 0; p < VEC_PAIRS; ++p) {
      int base = p * 64 + lane * 2;
      po[base + 0] = acc[2 * p + 0] * inv_l;
      po[base + 1] = acc[2 * p + 1] * inv_l;
    }
  }
}

template <int VEC_PAIRS>
__global__ void generic_sdpa_splitkv_combine_kernel(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int num_splits) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  int hq = blockIdx.x;
  int m = blockIdx.y;
  int lane = threadIdx.x;

  size_t base_ml = (static_cast<size_t>(m) * Hq + hq) * num_splits;
  float m_g = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    float2 ml = part_ml[base_ml + s];
    if (ml.y > 0.0f && ml.x > m_g) m_g = ml.x;
  }

  float l_g = 0.0f;
  float acc[E];
  #pragma unroll
  for (int i = 0; i < E; ++i) acc[i] = 0.0f;

  if (m_g > -INFINITY) {
    for (int s = 0; s < num_splits; ++s) {
      float2 ml = part_ml[base_ml + s];
      if (ml.y <= 0.0f || ml.x == -INFINITY) continue;
      float w = ml.y * expf(ml.x - m_g);
      l_g += w;
      const float* po = part_o + (base_ml + s) * D;
      #pragma unroll
      for (int p = 0; p < VEC_PAIRS; ++p) {
        int col = p * 64 + lane * 2;
        acc[2 * p + 0] = fmaf(w, po[col + 0], acc[2 * p + 0]);
        acc[2 * p + 1] = fmaf(w, po[col + 1], acc[2 * p + 1]);
      }
    }
  }
  float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
  __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
  store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
}

// ---------- BF16-MMA PTX helpers (sm_80+: sm_86 / sm_89 / sm_120a) ----------

__device__ __forceinline__ void g_ldm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void g_ldm_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void g_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t g_pack_bf16x2_f(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void sdpa_q4_dequant_row_u4(
    __nv_bfloat16* dst,
    const uint4& qv,
    uint16_t sc_u16,
    const __nv_bfloat162 k136) {
  float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
  __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
  const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t u = words[w];
    uint32_t p0 = ((u & 0x0000000Fu) | ((u & 0x000000F0u) << 12)) | 0x43004300u;
    uint32_t p1 = (((u >> 8) & 0x0000000Fu) | (((u >> 8) & 0x000000F0u) << 12)) | 0x43004300u;
    uint32_t p2 = (((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x000000F0u) << 12)) | 0x43004300u;
    uint32_t p3 = (((u >> 24) & 0x0000000Fu) | (((u >> 24) & 0x000000F0u) << 12)) | 0x43004300u;
    __nv_bfloat162 out2[4] = {
        __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p0), k136), sc2),
        __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p1), k136), sc2),
        __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p2), k136), sc2),
        __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p3), k136), sc2),
    };
    *reinterpret_cast<uint4*>(dst + w * 8) = *reinterpret_cast<const uint4*>(out2);
  }
}

template <int D, int TILE_K, int KV_MODE>
__device__ __forceinline__ void g_load_kv_tile(
    __nv_bfloat16 (&dst)[TILE_K][D + 8],
    const void* cache_v,
    const void* scale_v,
    int hkv,
    int Hkv,
    int tile_start,
    int tile_len,
    int cache_cap,
    bool ring_mode) {
  constexpr int VEC8_PER_ROW = D / 8;
  constexpr int TOTAL_VEC8 = TILE_K * VEC8_PER_ROW;
  const uint4 z = make_uint4(0, 0, 0, 0);
  if constexpr (KV_MODE == 2) {
    const uint8_t* c_q4 = reinterpret_cast<const uint8_t*>(cache_v);
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(scale_v);
    constexpr int N_SC = D >> 5;
    constexpr int TOTAL_BLK32 = TILE_K * N_SC;
    const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
    for (int idx = threadIdx.x; idx < TOTAL_BLK32; idx += blockDim.x) {
      int tk = idx / N_SC;
      int blk = idx - tk * N_SC;
      int d0 = blk << 5;
      if (tk < tile_len) {
        int p = tile_start + tk;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        uint16_t sc = sc_u16[row_idx * N_SC + blk];
        uint4 qv = *reinterpret_cast<const uint4*>(c_q4 + row_idx * (D >> 1) + (blk << 4));
        sdpa_q4_dequant_row_u4(&dst[tk][d0], qv, sc, k136);
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 0]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 8]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 16]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 24]) = z;
      }
    }
  } else if constexpr (KV_MODE == 1) {
    const int8_t* c_i8 = reinterpret_cast<const int8_t*>(cache_v);
    const float* scale_opt = reinterpret_cast<const float*>(scale_v);
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d0 = (idx % VEC8_PER_ROW) * 8;
      if (tk < tile_len) {
        int p = tile_start + tk;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        float sc = scale_opt[row_idx];
        uint2 u = *reinterpret_cast<const uint2*>(c_i8 + row_idx * D + d0);
        const int8_t* sp = reinterpret_cast<const int8_t*>(&u);
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          out2[j] = __floats2bfloat162_rn(static_cast<float>(sp[2 * j + 0]) * sc,
                                          static_cast<float>(sp[2 * j + 1]) * sc);
        }
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = *reinterpret_cast<const uint4*>(out2);
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = z;
      }
    }
  } else {
    const __nv_bfloat16* c_bf = reinterpret_cast<const __nv_bfloat16*>(cache_v);
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d0 = (idx % VEC8_PER_ROW) * 8;
      if (tk < tile_len) {
        int p = tile_start + tk;
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        *reinterpret_cast<uint4*>(&dst[tk][d0]) =
            *reinterpret_cast<const uint4*>(c_bf + row_idx * D + d0);
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = z;
      }
    }
  }
}

// Kernel A: FlashAttention prefill for D in {64, 128} (4 warps, BQ=64, TILE_K=32, high occupancy).
template <int D, int KV_MODE, bool HAS_MU = false>
__global__ void generic_sdpa_prefill_mma_smalld_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const void* __restrict__ k_scale_v,
    const void* __restrict__ v_scale_v,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int TILE_K = 32;
  constexpr int N_TILES_K = TILE_K / 8;     // 4
  constexpr int D_STEPS = D / 16;           // 4 or 8
  constexpr int D_TILES_O = D / 8;          // 8 or 16
  constexpr int K_STEPS_PV = TILE_K / 16;   // 2
  constexpr bool USE_FAST_MU = (HAS_MU && KV_MODE == 2 && D == 128);

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[TILE_K][D + 8];
  __shared__ RopeMuD128Smem<USE_FAST_MU> s_rmu;

  int hq = blockIdx.x;
  int hkv = hq / (Hq / Hkv);
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int rn = lane & 7;
  int tile_id = lane >> 3;

  int blk_m_base = blockIdx.y * 64;
  int blk_m_end = min(M, blk_m_base + 64);
  if (blk_m_base >= blk_m_end) return;

  int p_min = start_pos + blk_m_base;
  int p_max = start_pos + blk_m_end - 1;
  int blk_min = (window_size > 0) ? max(0, p_min - window_size + 1) : 0;
  int blk_max = ring_mode ? p_max : min(p_max, cache_cap - 1);
  if (blk_min > blk_max) return;

  int m_base = blk_m_base + warp * 16;
  int r0 = m_base + group;
  int r1 = r0 + 8;
  int qp0 = (r0 < M) ? (start_pos + r0) : -1;
  int qp1 = (r1 < M) ? (start_pos + r1) : -1;
  int st0 = (window_size > 0 && qp0 >= 0) ? max(0, qp0 - window_size + 1) : 0;
  int st1 = (window_size > 0 && qp1 >= 0) ? max(0, qp1 - window_size + 1) : 0;

  float qs = scale * kLog2e;
  auto ld_q2 = [&](int m, int col) -> uint32_t {
    if (m >= M) return 0u;
    return *reinterpret_cast<const uint32_t*>(
        q + (static_cast<size_t>(m) * Hq + hq) * D + col);
  };

  uint32_t a_reg[D_STEPS][4];
  #pragma unroll
  for (int ks = 0; ks < D_STEPS; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = ld_q2(r0, col);
    a_reg[ks][1] = ld_q2(r1, col);
    a_reg[ks][2] = ld_q2(r0, col + 8);
    a_reg[ks][3] = ld_q2(r1, col + 8);
  }

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  int vk0 = (tile_id & 1) * 8 + rn;
  int vc0 = (tile_id >> 1) * 8;

  RopeMuD128LanePhase rmu_phase;
  const bool fast_mu_ok = USE_FAST_MU && (k_key_mean != nullptr) && (rotary_dim <= 0 || rotary_dim == 128);
  if constexpr (USE_FAST_MU) {
    if (fast_mu_ok) {
      s_rmu.init_cta(k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, TILE_K, threadIdx.x, blockDim.x);
      __syncthreads();
      rmu_phase.init(s_rmu, lane, blk_min + warp * 8);
    }
  }

  for (int tile_start = blk_min; tile_start <= blk_max; tile_start += TILE_K) {
    int tile_len = min(TILE_K, blk_max - tile_start + 1);
    if constexpr (USE_FAST_MU) {
      if (fast_mu_ok) {
        g_load_kv_tile<D, TILE_K, KV_MODE>(sK, k_cache_v, k_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
        const int v_tk = threadIdx.x >> 2;
        const int v_blk = threadIdx.x & 3;
        const int v_d0 = v_blk << 5;
        uint4 vq = make_uint4(0u, 0u, 0u, 0u);
        uint16_t vs = 0u;
        if (v_tk < tile_len) {
          const int p = tile_start + v_tk;
          const int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
          const size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
          vs = reinterpret_cast<const uint16_t*>(v_scale_v)[row_idx * 4 + v_blk];
          vq = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const uint8_t*>(v_cache_v) + row_idx * 64 + (v_blk << 4));
        }
        __syncthreads();
        rmu_phase.apply_and_advance<8>(s_rmu, &sK[0][0], D + 8, lane, warp * 8, tile_start, tile_len);
        if (v_tk < tile_len) {
          sdpa_q4_dequant_row_u4(&sV[v_tk][v_d0], vq, vs, __float2bfloat162_rn(136.0f));
        } else {
          const uint4 z = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sV[v_tk][v_d0 + 0]) = z;
          *reinterpret_cast<uint4*>(&sV[v_tk][v_d0 + 8]) = z;
          *reinterpret_cast<uint4*>(&sV[v_tk][v_d0 + 16]) = z;
          *reinterpret_cast<uint4*>(&sV[v_tk][v_d0 + 24]) = z;
        }
        __syncthreads();
      } else {
        g_load_kv_tile<D, TILE_K, KV_MODE>(sK, k_cache_v, k_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
        g_load_kv_tile<D, TILE_K, KV_MODE>(sV, v_cache_v, v_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
        __syncthreads();
        if (k_key_mean != nullptr) {
          sdpa_add_rope_mu_tile<D, D + 8>(
              &sK[0][0], tile_start, tile_len,
              k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim,
              threadIdx.x, blockDim.x);
          __syncthreads();
        }
      }
    } else {
      g_load_kv_tile<D, TILE_K, KV_MODE>(sK, k_cache_v, k_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
      g_load_kv_tile<D, TILE_K, KV_MODE>(sV, v_cache_v, v_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
      __syncthreads();
      if constexpr (HAS_MU && KV_MODE == 2) {
        if (k_key_mean != nullptr) {
          sdpa_add_rope_mu_tile<D, D + 8>(
              &sK[0][0], tile_start, tile_len,
              k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim,
              threadIdx.x, blockDim.x);
          __syncthreads();
        }
      }
    }

    float s_acc[N_TILES_K][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < D_STEPS; ++ks) {
      uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
      g_ldm_x4(b00, b01, b02, b03, &sK[kr0][ks * 16 + kc0]);
      g_ldm_x4(b10, b11, b12, b13, &sK[16 + kr0][ks * 16 + kc0]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
      g_mma_bf16_m16n8k16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b10, b11);
      g_mma_bf16_m16n8k16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b12, b13);
    }

    bool need_mask = (tile_len < TILE_K) || (tile_start + TILE_K - 1 > qp0) ||
                     (tile_start + TILE_K - 1 > qp1) || (tile_start < st0) || (tile_start < st1);
    float rmax0 = -1e30f, rmax1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      s_acc[nt][0] *= qs;
      s_acc[nt][1] *= qs;
      s_acc[nt][2] *= qs;
      s_acc[nt][3] *= qs;
      if (need_mask) {
        int k0 = nt * 8 + tid * 2, k1 = k0 + 1;
        int kp0 = tile_start + k0, kp1 = tile_start + k1;
        if (k0 >= tile_len || kp0 > qp0 || kp0 < st0) s_acc[nt][0] = -1e30f;
        if (k1 >= tile_len || kp1 > qp0 || kp1 < st0) s_acc[nt][1] = -1e30f;
        if (k0 >= tile_len || kp0 > qp1 || kp0 < st1) s_acc[nt][2] = -1e30f;
        if (k1 >= tile_len || kp1 > qp1 || kp1 < st1) s_acc[nt][3] = -1e30f;
      }
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    float mn0 = fmaxf(m0, rmax0), mn1 = fmaxf(m1, rmax1);
    float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
    float al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }

    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t p_reg[K_STEPS_PV][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
      float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
      float p2 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - mn1) : 0.0f;
      float p3 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - mn1) : 0.0f;
      psum0 += p0 + p1;
      psum1 += p2 + p3;
      int kt = nt >> 1, hi = nt & 1;
      p_reg[kt][hi * 2 + 0] = g_pack_bf16x2_f(p0, p1);
      p_reg[kt][hi * 2 + 1] = g_pack_bf16x2_f(p2, p3);
    }
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l0 = l0 * al0 + psum0; m0 = mn0;
    l1 = l1 * al1 + psum1; m1 = mn1;

    #pragma unroll
    for (int kt = 0; kt < K_STEPS_PV; ++kt) {
      int kb = kt * 16 + vk0;
      #pragma unroll
      for (int dh = 0; dh < D / 16; ++dh) {
        uint32_t v0, v1, v2, v3;
        g_ldm_x4_trans(v0, v1, v2, v3, &sV[kb][dh * 16 + vc0]);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v2, v3);
      }
    }
    __syncthreads();
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (r0 < M) {
    __nv_bfloat16* op = out + (static_cast<size_t>(r0) * Hq + hq) * D;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
  if (r1 < M) {
    __nv_bfloat16* op = out + (static_cast<size_t>(r1) * Hq + hq) * D;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
    }
  }
}

// Kernel B: FlashAttention prefill for D in {256, 512} — multi-Q-group (256 threads).
// D=256: 4 Q-groups x 2 D-warps = 256 threads, BQ=64, TILE_K=32, 33.3 KB static smem.
// D=512: 2 Q-groups x 4 D-warps = 256 threads, BQ=32, TILE_K=16, 24.8 KB static smem.
template <int D, int KV_MODE>
__global__ void generic_sdpa_prefill_mma_splitd_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const void* __restrict__ k_scale_v,
    const void* __restrict__ v_scale_v,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int Q_GROUPS = (D == 256) ? 4 : 2;
  constexpr int D_WARPS = (D == 256) ? 2 : 4;
  constexpr int TILE_K = (D == 256) ? 32 : 16;
  constexpr int N_TILES_K = TILE_K / 8;    // 4 or 2
  constexpr int D_W = D / D_WARPS;         // 128 per warp for both D=256 and D=512
  constexpr int D_STEPS_K = D_W / 16;      // 8
  constexpr int D_TILES_O = D_W / 8;       // 16
  constexpr int K_STEPS_PV = TILE_K / 16;  // 2 or 1

  __shared__ __align__(16) __nv_bfloat16 sKV[TILE_K][D + 8];
  __shared__ float sS[Q_GROUPS][D_WARPS][16][TILE_K];

  int hq = blockIdx.x;
  int hkv = hq / (Hq / Hkv);
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int qg = warp / D_WARPS;
  int dw = warp % D_WARPS;
  int group = lane >> 2;
  int tid = lane & 3;
  int rn = lane & 7;
  int tile_id = lane >> 3;

  int blk_m_base = blockIdx.y * (Q_GROUPS * 16);
  int blk_m_end = min(M, blk_m_base + Q_GROUPS * 16);
  if (blk_m_base >= blk_m_end) return;

  int p_min = start_pos + blk_m_base;
  int p_max = start_pos + blk_m_end - 1;
  int blk_min = (window_size > 0) ? max(0, p_min - window_size + 1) : 0;
  int blk_max = ring_mode ? p_max : min(p_max, cache_cap - 1);
  if (blk_min > blk_max) return;

  int m_base = blk_m_base + qg * 16;
  int r0 = m_base + group;
  int r1 = r0 + 8;
  int srow0 = group;
  int srow1 = group + 8;
  int d_warp_base = dw * D_W;

  int qp0 = (r0 < M) ? (start_pos + r0) : -1;
  int qp1 = (r1 < M) ? (start_pos + r1) : -1;
  int st0 = (window_size > 0 && qp0 >= 0) ? max(0, qp0 - window_size + 1) : 0;
  int st1 = (window_size > 0 && qp1 >= 0) ? max(0, qp1 - window_size + 1) : 0;

  float qs = scale * kLog2e;
  auto ld_q2 = [&](int m, int col) -> uint32_t {
    if (m >= M) return 0u;
    return *reinterpret_cast<const uint32_t*>(
        q + (static_cast<size_t>(m) * Hq + hq) * D + col);
  };

  uint32_t a_reg[D_STEPS_K][4];
  #pragma unroll
  for (int ks = 0; ks < D_STEPS_K; ++ks) {
    int col = d_warp_base + ks * 16 + tid * 2;
    a_reg[ks][0] = ld_q2(r0, col);
    a_reg[ks][1] = ld_q2(r1, col);
    a_reg[ks][2] = ld_q2(r0, col + 8);
    a_reg[ks][3] = ld_q2(r1, col + 8);
  }

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  int vk0 = (tile_id & 1) * 8 + rn;
  int vc0 = (tile_id >> 1) * 8;

  for (int tile_start = blk_min; tile_start <= blk_max; tile_start += TILE_K) {
    int tile_len = min(TILE_K, blk_max - tile_start + 1);
    g_load_kv_tile<D, TILE_K, KV_MODE>(sKV, k_cache_v, k_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
    __syncthreads();
    if constexpr (KV_MODE == 2) {
      if (k_key_mean != nullptr) {
        sdpa_add_rope_mu_tile<D, D + 8>(
            &sKV[0][0], tile_start, tile_len,
            k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim,
            threadIdx.x, blockDim.x);
        __syncthreads();
      }
    }

    float s_acc[N_TILES_K][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < D_STEPS_K; ++ks) {
      int kcol = d_warp_base + ks * 16 + kc0;
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sKV[kr0][kcol]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
      if constexpr (TILE_K == 32) {
        uint32_t b10, b11, b12, b13;
        g_ldm_x4(b10, b11, b12, b13, &sKV[16 + kr0][kcol]);
        g_mma_bf16_m16n8k16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b10, b11);
        g_mma_bf16_m16n8k16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b12, b13);
      }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      sS[qg][dw][srow0][col + 0] = s_acc[nt][0];
      sS[qg][dw][srow0][col + 1] = s_acc[nt][1];
      sS[qg][dw][srow1][col + 0] = s_acc[nt][2];
      sS[qg][dw][srow1][col + 1] = s_acc[nt][3];
    }
    __syncthreads();

    bool need_mask = (tile_len < TILE_K) || (tile_start + TILE_K - 1 > qp0) ||
                     (tile_start + TILE_K - 1 > qp1) || (tile_start < st0) || (tile_start < st1);
    float rmax0 = -1e30f, rmax1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      #pragma unroll
      for (int w = 0; w < D_WARPS; ++w) {
        v0 += sS[qg][w][srow0][col + 0];
        v1 += sS[qg][w][srow0][col + 1];
        v2 += sS[qg][w][srow1][col + 0];
        v3 += sS[qg][w][srow1][col + 1];
      }
      s_acc[nt][0] = v0 * qs;
      s_acc[nt][1] = v1 * qs;
      s_acc[nt][2] = v2 * qs;
      s_acc[nt][3] = v3 * qs;
      if (need_mask) {
        int k0 = col, k1 = col + 1;
        int kp0 = tile_start + k0, kp1 = tile_start + k1;
        if (k0 >= tile_len || kp0 > qp0 || kp0 < st0) s_acc[nt][0] = -1e30f;
        if (k1 >= tile_len || kp1 > qp0 || kp1 < st0) s_acc[nt][1] = -1e30f;
        if (k0 >= tile_len || kp0 > qp1 || kp0 < st1) s_acc[nt][2] = -1e30f;
        if (k1 >= tile_len || kp1 > qp1 || kp1 < st1) s_acc[nt][3] = -1e30f;
      }
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    float mn0 = fmaxf(m0, rmax0), mn1 = fmaxf(m1, rmax1);
    float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
    float al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }

    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t p_reg[K_STEPS_PV][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
      float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
      float p2 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - mn1) : 0.0f;
      float p3 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - mn1) : 0.0f;
      psum0 += p0 + p1;
      psum1 += p2 + p3;
      int kt = nt >> 1, hi = nt & 1;
      p_reg[kt][hi * 2 + 0] = g_pack_bf16x2_f(p0, p1);
      p_reg[kt][hi * 2 + 1] = g_pack_bf16x2_f(p2, p3);
    }
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l0 = l0 * al0 + psum0; m0 = mn0;
    l1 = l1 * al1 + psum1; m1 = mn1;

    __syncthreads();
    g_load_kv_tile<D, TILE_K, KV_MODE>(sKV, v_cache_v, v_scale_v, hkv, Hkv, tile_start, tile_len, cache_cap, ring_mode);
    __syncthreads();

    #pragma unroll
    for (int kt = 0; kt < K_STEPS_PV; ++kt) {
      int kb = kt * 16 + vk0;
      #pragma unroll
      for (int dh = 0; dh < D_STEPS_K; ++dh) {
        uint32_t v0, v1, v2, v3;
        g_ldm_x4_trans(v0, v1, v2, v3, &sKV[kb][d_warp_base + dh * 16 + vc0]);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v2, v3);
      }
    }
    __syncthreads();
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (r0 < M) {
    __nv_bfloat16* op = out + (static_cast<size_t>(r0) * Hq + hq) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
  if (r1 < M) {
    __nv_bfloat16* op = out + (static_cast<size_t>(r1) * Hq + hq) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
    }
  }
}

// Dense Q4 D=128 Decode MMA Split-KV kernel: 1 warp per CTA, 2-token KV sharing (rows 0..7 = m0, 8..15 = m1).
template <bool HAS_MU = false>
__global__ void __launch_bounds__(32)
generic_sdpa_dense_q4_d128_decode_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int D = 128;
  constexpr int N_SC = 4;
  __shared__ __align__(16) __nv_bfloat16 sKV[16][D + 8];
  __shared__ RopeMuD128Smem<HAS_MU> s_rmu;

  const int hkv = blockIdx.x;
  const int split_id = blockIdx.y;
  const int m0 = blockIdx.z * 2;
  const int m1 = m0 + 1;
  const bool has_m1 = (m1 < M);
  const int gqa = Hq / Hkv;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int grp = lane >> 2;   // 0..7
  const int blk = lane & 3;    // 0..3
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  const int hq0 = hkv * gqa + group;
  const bool valid0 = (group < gqa && hq0 < Hq);

  const int sp = d_pos_opt ? d_pos_opt[0] : start_pos;
  const int q_pos0 = sp + m0;
  const int q_pos1 = has_m1 ? (sp + m1) : q_pos0;
  const int st0 = (window_size > 0) ? max(0, q_pos0 - window_size + 1) : 0;
  const int st1 = (window_size > 0) ? max(0, q_pos1 - window_size + 1) : 0;
  const int t_min = st0;
  const int t_max = ring_mode ? q_pos1 : min(q_pos1, cache_cap - 1);
  const int total_k = max(0, t_max - t_min + 1);

  const int k_per_split = (total_k + num_splits - 1) / max(1, num_splits);
  const int k_begin = t_min + split_id * k_per_split;
  const int k_end = min(t_max + 1, k_begin + k_per_split);

  const size_t ml_idx0 = (static_cast<size_t>(m0) * Hq + hq0) * num_splits + split_id;
  const size_t ml_idx1 = (static_cast<size_t>(m1) * Hq + hq0) * num_splits + split_id;
  if (k_begin >= k_end) {
    if (valid0) {
      if (tid == 0) {
        part_ml[ml_idx0] = make_float2(-INFINITY, 0.0f);
        if (has_m1) part_ml[ml_idx1] = make_float2(-INFINITY, 0.0f);
      }
      float* po0 = part_o + ml_idx0 * D;
      float* po1 = has_m1 ? (part_o + ml_idx1 * D) : nullptr;
      const int po_off = (tid & 1) * 64 + (tid & 2);
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        po0[po_off + dt * 4 + 0] = 0.0f;
        po0[po_off + dt * 4 + 1] = 0.0f;
        if (has_m1) {
          po1[po_off + dt * 4 + 0] = 0.0f;
          po1[po_off + dt * 4 + 1] = 0.0f;
        }
      }
    }
    return;
  }

  uint32_t q_reg[8][4];
  const __nv_bfloat16* qp0 = valid0 ? (q + (static_cast<size_t>(m0) * Hq + hq0) * D) : nullptr;
  const __nv_bfloat16* qp1 = (valid0 && has_m1) ? (q + (static_cast<size_t>(m1) * Hq + hq0) * D) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int col = ks * 16 + tid * 2;
    q_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col) : 0u;
    q_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col) : 0u;
    q_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col + 8) : 0u;
    q_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col + 8) : 0u;
  }

  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }
  float m_i0 = -1e30f, l_i0 = 0.0f;
  float m_i1 = -1e30f, l_i1 = 0.0f;
  const float qs = scale * kLog2e;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int k0 = tid * 2, k1 = k0 + 1, k2 = 8 + k0, k3 = 8 + k1;
  RopeMuD128LanePhase rmu_phase;
  const bool fast_mu_ok = HAS_MU && (k_key_mean != nullptr) && (rotary_dim <= 0 || rotary_dim == 128);
  if constexpr (HAS_MU) {
    if (fast_mu_ok) {
      s_rmu.init_cta(k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, 16, lane, 32);
      __syncwarp();
      rmu_phase.init(s_rmu, lane, k_begin);
    }
  }

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += 16) {
    int p_row[2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      int p = tile_idx + tk;
      bool valid_p = (p >= 0 && p < k_end && (ring_mode || p < cache_cap));
      p_row[pi] = valid_p ? p : -1;
      if (valid_p) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        uint16_t sk = k_sc_u16[row_idx * N_SC + blk];
        uint4 qk = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], qk, sk, k136);
      } else {
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    // Prefetch V Q4 blocks into registers so HBM latency overlaps RoPE-mu update and Q@K^T MMA + softmax.
    uint4 vq[2];
    uint16_t vs[2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int p = p_row[pi];
      if (p >= 0) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        vs[pi] = v_sc_u16[row_idx * N_SC + blk];
        vq[pi] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
      } else {
        vs[pi] = 0u;
        vq[pi] = z4;
      }
    }
    if constexpr (HAS_MU) {
      int t_hi = ring_mode ? k_end : min(k_end, cache_cap);
      int t_len = min(16, max(0, t_hi - tile_idx));
      if (fast_mu_ok) {
        rmu_phase.apply_and_advance<16>(s_rmu, &sKV[0][0], D + 8, lane, 0, tile_idx, t_len);
      } else if (k_key_mean != nullptr && t_len > 0) {
        sdpa_add_rope_mu_tile<D, D + 8>(
            &sKV[0][0], tile_idx, t_len,
            k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim, lane, 32);
      }
      __syncwarp();
    }

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sKV[kr0][ks * 16 + kc0]);
      uint32_t a0 = q_reg[ks][0], a1 = q_reg[ks][1], a2 = q_reg[ks][2], a3 = q_reg[ks][3];
      g_mma_bf16_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s10, s11, s12, s13, a0, a1, a2, a3, b02, b03);
    }

    const int kp0 = tile_idx + k0, kp1 = tile_idx + k1, kp2 = tile_idx + k2, kp3 = tile_idx + k3;
    s00 = (kp0 < k_end && kp0 >= st0 && kp0 <= q_pos0) ? (s00 * qs) : -1e30f;
    s01 = (kp1 < k_end && kp1 >= st0 && kp1 <= q_pos0) ? (s01 * qs) : -1e30f;
    s10 = (kp2 < k_end && kp2 >= st0 && kp2 <= q_pos0) ? (s10 * qs) : -1e30f;
    s11 = (kp3 < k_end && kp3 >= st0 && kp3 <= q_pos0) ? (s11 * qs) : -1e30f;

    s02 = (has_m1 && kp0 < k_end && kp0 >= st1 && kp0 <= q_pos1) ? (s02 * qs) : -1e30f;
    s03 = (has_m1 && kp1 < k_end && kp1 >= st1 && kp1 <= q_pos1) ? (s03 * qs) : -1e30f;
    s12 = (has_m1 && kp2 < k_end && kp2 >= st1 && kp2 <= q_pos1) ? (s12 * qs) : -1e30f;
    s13 = (has_m1 && kp3 < k_end && kp3 >= st1 && kp3 <= q_pos1) ? (s13 * qs) : -1e30f;

    float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    float rmax1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    float mn0 = fmaxf(m_i0, rmax0);
    float mn1 = fmaxf(m_i1, rmax1);
    float al0 = (m_i0 > -1e29f) ? exp2f(m_i0 - mn0) : 0.0f;
    float al1 = (m_i1 > -1e29f) ? exp2f(m_i1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }

    float p00 = (s00 > -1e29f) ? exp2f(s00 - mn0) : 0.0f;
    float p01 = (s01 > -1e29f) ? exp2f(s01 - mn0) : 0.0f;
    float p10 = (s10 > -1e29f) ? exp2f(s10 - mn0) : 0.0f;
    float p11 = (s11 > -1e29f) ? exp2f(s11 - mn0) : 0.0f;
    float psum0 = (p00 + p01) + (p10 + p11);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    l_i0 = l_i0 * al0 + psum0; m_i0 = mn0;

    float p02 = (s02 > -1e29f) ? exp2f(s02 - mn1) : 0.0f;
    float p03 = (s03 > -1e29f) ? exp2f(s03 - mn1) : 0.0f;
    float p12 = (s12 > -1e29f) ? exp2f(s12 - mn1) : 0.0f;
    float p13 = (s13 > -1e29f) ? exp2f(s13 - mn1) : 0.0f;
    float psum1 = (p02 + p03) + (p12 + p13);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l_i1 = l_i1 * al1 + psum1; m_i1 = mn1;

    uint32_t pr0 = g_pack_bf16x2_f(p00, p01);
    uint32_t pr1 = g_pack_bf16x2_f(p02, p03);
    uint32_t pr2 = g_pack_bf16x2_f(p10, p11);
    uint32_t pr3 = g_pack_bf16x2_f(p12, p13);

    __syncwarp();
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      if (p_row[pi] >= 0) {
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], vq[pi], vs[pi], k136);
      } else {
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &sKV[vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                          o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                          pr0, pr1, pr2, pr3, v0, v1);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                          o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                          pr0, pr1, pr2, pr3, v2, v3);
    }
    __syncwarp();
  }

  if (valid0) {
    constexpr float kLn2 = 0.6931471805599453f;
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    if (tid == 0) {
      part_ml[ml_idx0] = (l_i0 > 0.0f && m_i0 > -1e29f)
          ? make_float2(m_i0 * kLn2, l_i0)
          : make_float2(-INFINITY, 0.0f);
      if (has_m1) {
        part_ml[ml_idx1] = (l_i1 > 0.0f && m_i1 > -1e29f)
            ? make_float2(m_i1 * kLn2, l_i1)
            : make_float2(-INFINITY, 0.0f);
      }
    }
    const int po_off = (tid & 1) * 64 + (tid & 2);
    float* po0 = part_o + ml_idx0 * D;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      po0[po_off + dt * 4 + 0] = o_acc[dt][0] * inv_l0;
      po0[po_off + dt * 4 + 1] = o_acc[dt][1] * inv_l0;
    }
    if (has_m1) {
      float* po1 = part_o + ml_idx1 * D;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        po1[po_off + dt * 4 + 0] = o_acc[dt][2] * inv_l1;
        po1[po_off + dt * 4 + 1] = o_acc[dt][3] * inv_l1;
      }
    }
  }
}

// 4-warp cooperative Dense Q4 D=128 Decode MMA Split-KV kernel (128 threads, 17.7 KB smem).
// Fixes the 2-warp/SM occupancy bottleneck of the 1-warp variant by splitting each chunk across 4 warps.
template <bool HAS_MU = false>
__global__ void __launch_bounds__(128)
generic_sdpa_dense_q4_d128_decode_mma_4w_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int D = 128;
  constexpr int N_SC = 4;
  constexpr float kLn2 = 0.6931471805599453f;
  __shared__ __align__(16) union {
    __nv_bfloat16 sKV[4][16][D + 8];  // 17,408 B
    float s_o[4][8][D];               // 16,384 B (reused for 4-warp merge)
  } u;
  __shared__ float2 s_ml[4][8];       //    256 B
  __shared__ RopeMuD128Smem<HAS_MU> s_rmu;

  const int hkv = blockIdx.x;
  const int split_id = blockIdx.y;
  const int m0 = blockIdx.z * 2;
  const int m1 = m0 + 1;
  const bool has_m1 = (m1 < M);
  const int gqa = Hq / Hkv;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int grp = lane >> 2;   // 0..7
  const int blk = lane & 3;    // 0..3
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  const int hq0 = hkv * gqa + group;
  const bool valid0 = (group < gqa && hq0 < Hq);

  const int sp = d_pos_opt ? d_pos_opt[0] : start_pos;
  const int q_pos0 = sp + m0;
  const int q_pos1 = has_m1 ? (sp + m1) : q_pos0;
  const int st0 = (window_size > 0) ? max(0, q_pos0 - window_size + 1) : 0;
  const int st1 = (window_size > 0) ? max(0, q_pos1 - window_size + 1) : 0;
  const int t_min = st0;
  const int t_max = ring_mode ? q_pos1 : min(q_pos1, cache_cap - 1);
  const int total_k = max(0, t_max - t_min + 1);

  const int k_per_split = (total_k + num_splits - 1) / max(1, num_splits);
  const int k_begin = t_min + split_id * k_per_split;
  const int k_end = min(t_max + 1, k_begin + k_per_split);

  if (k_begin >= k_end) {
    if (wid == 0 && valid0) {
      const size_t ml_idx0 = (static_cast<size_t>(m0) * Hq + hq0) * num_splits + split_id;
      const size_t ml_idx1 = (static_cast<size_t>(m1) * Hq + hq0) * num_splits + split_id;
      if (tid == 0) {
        part_ml[ml_idx0] = make_float2(-INFINITY, 0.0f);
        if (has_m1) part_ml[ml_idx1] = make_float2(-INFINITY, 0.0f);
      }
      float* po0 = part_o + ml_idx0 * D;
      float* po1 = has_m1 ? (part_o + ml_idx1 * D) : nullptr;
      const int po_off = (tid & 1) * 64 + (tid & 2);
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        po0[po_off + dt * 4 + 0] = 0.0f;
        po0[po_off + dt * 4 + 1] = 0.0f;
        if (has_m1) {
          po1[po_off + dt * 4 + 0] = 0.0f;
          po1[po_off + dt * 4 + 1] = 0.0f;
        }
      }
    }
    return;
  }

  uint32_t q_reg[8][4];
  const __nv_bfloat16* qp0 = valid0 ? (q + (static_cast<size_t>(m0) * Hq + hq0) * D) : nullptr;
  const __nv_bfloat16* qp1 = (valid0 && has_m1) ? (q + (static_cast<size_t>(m1) * Hq + hq0) * D) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int col = ks * 16 + tid * 2;
    q_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col) : 0u;
    q_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col) : 0u;
    q_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col + 8) : 0u;
    q_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col + 8) : 0u;
  }

  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }
  float m_i0 = -1e30f, l_i0 = 0.0f;
  float m_i1 = -1e30f, l_i1 = 0.0f;
  const float qs = scale * kLog2e;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int k0 = tid * 2, k1 = k0 + 1, k2 = 8 + k0, k3 = 8 + k1;
  RopeMuD128LanePhase rmu_phase;
  const bool fast_mu_ok = HAS_MU && (k_key_mean != nullptr) && (rotary_dim <= 0 || rotary_dim == 128);
  if constexpr (HAS_MU) {
    if (fast_mu_ok) {
      s_rmu.init_cta(k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, 64, threadIdx.x, 128);
      __syncthreads();
      rmu_phase.init(s_rmu, lane, k_begin + wid * 16);
    }
  }

  for (int tile_idx = k_begin + wid * 16; tile_idx < k_end; tile_idx += 64) {
    int p_row[2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      int p = tile_idx + tk;
      bool valid_p = (p >= 0 && p < k_end && (ring_mode || p < cache_cap));
      p_row[pi] = valid_p ? p : -1;
      if (valid_p) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        uint16_t sk = k_sc_u16[row_idx * N_SC + blk];
        uint4 qk = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
        sdpa_q4_dequant_row_u4(&u.sKV[wid][tk][d0], qk, sk, k136);
      } else {
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    uint4 vq[2];
    uint16_t vs[2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int p = p_row[pi];
      if (p >= 0) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        vs[pi] = v_sc_u16[row_idx * N_SC + blk];
        vq[pi] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
      } else {
        vs[pi] = 0u;
        vq[pi] = z4;
      }
    }
    if constexpr (HAS_MU) {
      int t_hi = ring_mode ? k_end : min(k_end, cache_cap);
      int t_len = min(16, max(0, t_hi - tile_idx));
      if (fast_mu_ok) {
        rmu_phase.apply_and_advance<16>(s_rmu, &u.sKV[wid][0][0], D + 8, lane, 0, tile_idx, t_len);
      } else if (k_key_mean != nullptr && t_len > 0) {
        sdpa_add_rope_mu_tile<D, D + 8>(
            &u.sKV[wid][0][0], tile_idx, t_len,
            k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim, lane, 32);
      }
      __syncwarp();
    }

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &u.sKV[wid][kr0][ks * 16 + kc0]);
      uint32_t a0 = q_reg[ks][0], a1 = q_reg[ks][1], a2 = q_reg[ks][2], a3 = q_reg[ks][3];
      g_mma_bf16_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s10, s11, s12, s13, a0, a1, a2, a3, b02, b03);
    }

    const int kp0 = tile_idx + k0, kp1 = tile_idx + k1, kp2 = tile_idx + k2, kp3 = tile_idx + k3;
    s00 = (kp0 < k_end && kp0 >= st0 && kp0 <= q_pos0) ? (s00 * qs) : -1e30f;
    s01 = (kp1 < k_end && kp1 >= st0 && kp1 <= q_pos0) ? (s01 * qs) : -1e30f;
    s10 = (kp2 < k_end && kp2 >= st0 && kp2 <= q_pos0) ? (s10 * qs) : -1e30f;
    s11 = (kp3 < k_end && kp3 >= st0 && kp3 <= q_pos0) ? (s11 * qs) : -1e30f;

    s02 = (has_m1 && kp0 < k_end && kp0 >= st1 && kp0 <= q_pos1) ? (s02 * qs) : -1e30f;
    s03 = (has_m1 && kp1 < k_end && kp1 >= st1 && kp1 <= q_pos1) ? (s03 * qs) : -1e30f;
    s12 = (has_m1 && kp2 < k_end && kp2 >= st1 && kp2 <= q_pos1) ? (s12 * qs) : -1e30f;
    s13 = (has_m1 && kp3 < k_end && kp3 >= st1 && kp3 <= q_pos1) ? (s13 * qs) : -1e30f;

    float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    float rmax1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    float mn0 = fmaxf(m_i0, rmax0);
    float mn1 = fmaxf(m_i1, rmax1);
    float al0 = (m_i0 > -1e29f) ? exp2f(m_i0 - mn0) : 0.0f;
    float al1 = (m_i1 > -1e29f) ? exp2f(m_i1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }

    float p00 = (s00 > -1e29f) ? exp2f(s00 - mn0) : 0.0f;
    float p01 = (s01 > -1e29f) ? exp2f(s01 - mn0) : 0.0f;
    float p10 = (s10 > -1e29f) ? exp2f(s10 - mn0) : 0.0f;
    float p11 = (s11 > -1e29f) ? exp2f(s11 - mn0) : 0.0f;
    float psum0 = (p00 + p01) + (p10 + p11);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    l_i0 = l_i0 * al0 + psum0; m_i0 = mn0;

    float p02 = (s02 > -1e29f) ? exp2f(s02 - mn1) : 0.0f;
    float p03 = (s03 > -1e29f) ? exp2f(s03 - mn1) : 0.0f;
    float p12 = (s12 > -1e29f) ? exp2f(s12 - mn1) : 0.0f;
    float p13 = (s13 > -1e29f) ? exp2f(s13 - mn1) : 0.0f;
    float psum1 = (p02 + p03) + (p12 + p13);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l_i1 = l_i1 * al1 + psum1; m_i1 = mn1;

    uint32_t pr0 = g_pack_bf16x2_f(p00, p01);
    uint32_t pr1 = g_pack_bf16x2_f(p02, p03);
    uint32_t pr2 = g_pack_bf16x2_f(p10, p11);
    uint32_t pr3 = g_pack_bf16x2_f(p12, p13);

    __syncwarp();
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      if (p_row[pi] >= 0) {
        sdpa_q4_dequant_row_u4(&u.sKV[wid][tk][d0], vq[pi], vs[pi], k136);
      } else {
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&u.sKV[wid][tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &u.sKV[wid][vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                          o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                          pr0, pr1, pr2, pr3, v0, v1);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                          o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                          pr0, pr1, pr2, pr3, v2, v3);
    }
    __syncwarp();
  }

  // Merge 4 warps cooperatively inside reused u.s_o + s_ml (token m0, then m1).
  const int po_off = (tid & 1) * 64 + (tid & 2);
  auto merge_tok = [&](int m_tok, int acc_off, float m_i, float l_i) {
    __syncthreads();
    if (valid0) {
      if (tid == 0) {
        s_ml[wid][group] = (l_i > 0.0f && m_i > -1e29f)
            ? make_float2(m_i, l_i)
            : make_float2(-1e30f, 0.0f);
      }
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        u.s_o[wid][group][po_off + dt * 4 + 0] = o_acc[dt][acc_off + 0];
        u.s_o[wid][group][po_off + dt * 4 + 1] = o_acc[dt][acc_off + 1];
      }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < gqa * D; idx += 128) {
      int h = idx >> 7;
      int d = idx & 127;
      float m_max = -1e30f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 ml = s_ml[w][h];
        if (ml.y > 0.0f && ml.x > m_max) m_max = ml.x;
      }
      float l_tot = 0.0f;
      float o_tot = 0.0f;
      if (m_max > -1e29f) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          float2 ml = s_ml[w][h];
          if (ml.y > 0.0f) {
            float sc = exp2f(ml.x - m_max);
            l_tot += ml.y * sc;
            o_tot += u.s_o[w][h][d] * sc;
          }
        }
      }
      size_t ml_idx = (static_cast<size_t>(m_tok) * Hq + (hkv * gqa + h)) * num_splits + split_id;
      part_o[ml_idx * D + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
      if (d == 0) {
        part_ml[ml_idx] = (l_tot > 0.0f && m_max > -1e29f)
            ? make_float2(m_max * kLn2, l_tot)
            : make_float2(-INFINITY, 0.0f);
      }
    }
  };
  merge_tok(m0, 0, m_i0, l_i0);
  if (has_m1) merge_tok(m1, 2, m_i1, l_i1);
}

// Dense Q4 D=256 Decode MMA Split-KV kernel: 1 warp per CTA, 2-token KV sharing (rows 0..7 = m0, 8..15 = m1).
__global__ void __launch_bounds__(32)
generic_sdpa_dense_q4_d256_decode_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int window_size,
    bool ring_mode,
    float scale,
    const int32_t* __restrict__ d_pos_opt,
    const float* __restrict__ k_key_mean = nullptr,
    const float* __restrict__ inv_freq = nullptr,
    int rotary_dim = 0) {
  constexpr int D = 256;
  constexpr int N_SC = 8;
  __shared__ __align__(16) __nv_bfloat16 sKV[16][D + 8];

  const int hkv = blockIdx.x;
  const int split_id = blockIdx.y;
  const int m0 = blockIdx.z * 2;
  const int m1 = m0 + 1;
  const bool has_m1 = (m1 < M);
  const int gqa = Hq / Hkv;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int grp = lane >> 2;   // 0..7
  const int blk = lane & 3;    // 0..3
  const int d0 = blk << 5;
  const int d1 = (blk + 4) << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  const int hq0 = hkv * gqa + group;
  const bool valid0 = (group < gqa && hq0 < Hq);

  const int sp = d_pos_opt ? d_pos_opt[0] : start_pos;
  const int q_pos0 = sp + m0;
  const int q_pos1 = has_m1 ? (sp + m1) : q_pos0;
  const int st0 = (window_size > 0) ? max(0, q_pos0 - window_size + 1) : 0;
  const int st1 = (window_size > 0) ? max(0, q_pos1 - window_size + 1) : 0;
  const int t_min = st0;
  const int t_max = ring_mode ? q_pos1 : min(q_pos1, cache_cap - 1);
  const int total_k = max(0, t_max - t_min + 1);

  const int k_per_split = (total_k + num_splits - 1) / max(1, num_splits);
  const int k_begin = t_min + split_id * k_per_split;
  const int k_end = min(t_max + 1, k_begin + k_per_split);

  const size_t ml_idx0 = (static_cast<size_t>(m0) * Hq + hq0) * num_splits + split_id;
  const size_t ml_idx1 = (static_cast<size_t>(m1) * Hq + hq0) * num_splits + split_id;
  if (k_begin >= k_end) {
    if (valid0) {
      if (tid == 0) {
        part_ml[ml_idx0] = make_float2(-INFINITY, 0.0f);
        if (has_m1) part_ml[ml_idx1] = make_float2(-INFINITY, 0.0f);
      }
      float* po0 = part_o + ml_idx0 * D;
      float* po1 = has_m1 ? (part_o + ml_idx1 * D) : nullptr;
      #pragma unroll
      for (int dt = 0; dt < 32; ++dt) {
        po0[tid * 64 + dt * 2 + 0] = 0.0f;
        po0[tid * 64 + dt * 2 + 1] = 0.0f;
        if (has_m1) {
          po1[tid * 64 + dt * 2 + 0] = 0.0f;
          po1[tid * 64 + dt * 2 + 1] = 0.0f;
        }
      }
    }
    return;
  }

  uint32_t q_reg[16][4];
  const __nv_bfloat16* qp0 = valid0 ? (q + (static_cast<size_t>(m0) * Hq + hq0) * D) : nullptr;
  const __nv_bfloat16* qp1 = (valid0 && has_m1) ? (q + (static_cast<size_t>(m1) * Hq + hq0) * D) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < 16; ++ks) {
    int col = ks * 16 + tid * 2;
    q_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col) : 0u;
    q_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col) : 0u;
    q_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col + 8) : 0u;
    q_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col + 8) : 0u;
  }

  float o_acc[32][4];
  #pragma unroll
  for (int dt = 0; dt < 32; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }
  float m_i0 = -1e30f, l_i0 = 0.0f;
  float m_i1 = -1e30f, l_i1 = 0.0f;
  const float qs = scale * kLog2e;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int k0 = tid * 2, k1 = k0 + 1, k2 = 8 + k0, k3 = 8 + k1;

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += 16) {
    int p_row[2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      int p = tile_idx + tk;
      bool valid_p = (p >= 0 && p < k_end && (ring_mode || p < cache_cap));
      p_row[pi] = valid_p ? p : -1;
      if (valid_p) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        uint16_t sk0 = k_sc_u16[row_idx * N_SC + blk];
        uint16_t sk1 = k_sc_u16[row_idx * N_SC + blk + 4];
        uint4 qk0 = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
        uint4 qk1 = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + ((blk + 4) << 4));
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], qk0, sk0, k136);
        sdpa_q4_dequant_row_u4(&sKV[tk][d1], qk1, sk1, k136);
      } else {
        #pragma unroll
        for (int z = 0; z < 32; z += 8) {
          *reinterpret_cast<uint4*>(&sKV[tk][d0 + z]) = z4;
          *reinterpret_cast<uint4*>(&sKV[tk][d1 + z]) = z4;
        }
      }
    }
    __syncwarp();
    if (k_key_mean != nullptr) {
      int t_hi = ring_mode ? k_end : min(k_end, cache_cap);
      int t_len = min(16, max(0, t_hi - tile_idx));
      if (t_len > 0) {
        sdpa_add_rope_mu_tile<D, D + 8>(
            &sKV[0][0], tile_idx, t_len,
            k_key_mean + static_cast<size_t>(hkv) * D, inv_freq, rotary_dim, lane, 32);
      }
      __syncwarp();
    }

    uint4 vq[2][2];
    uint16_t vs[2][2];
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int p = p_row[pi];
      if (p >= 0) {
        int slot = (ring_mode && cache_cap > 0) ? (p % cache_cap) : p;
        size_t row_idx = static_cast<size_t>(slot) * Hkv + hkv;
        vs[pi][0] = v_sc_u16[row_idx * N_SC + blk];
        vs[pi][1] = v_sc_u16[row_idx * N_SC + blk + 4];
        vq[pi][0] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
        vq[pi][1] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + ((blk + 4) << 4));
      } else {
        vs[pi][0] = vs[pi][1] = 0u;
        vq[pi][0] = vq[pi][1] = z4;
      }
    }

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sKV[kr0][ks * 16 + kc0]);
      uint32_t a0 = q_reg[ks][0], a1 = q_reg[ks][1], a2 = q_reg[ks][2], a3 = q_reg[ks][3];
      g_mma_bf16_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s10, s11, s12, s13, a0, a1, a2, a3, b02, b03);
    }

    const int kp0 = tile_idx + k0, kp1 = tile_idx + k1, kp2 = tile_idx + k2, kp3 = tile_idx + k3;
    s00 = (kp0 < k_end && kp0 >= st0 && kp0 <= q_pos0) ? (s00 * qs) : -1e30f;
    s01 = (kp1 < k_end && kp1 >= st0 && kp1 <= q_pos0) ? (s01 * qs) : -1e30f;
    s10 = (kp2 < k_end && kp2 >= st0 && kp2 <= q_pos0) ? (s10 * qs) : -1e30f;
    s11 = (kp3 < k_end && kp3 >= st0 && kp3 <= q_pos0) ? (s11 * qs) : -1e30f;

    s02 = (has_m1 && kp0 < k_end && kp0 >= st1 && kp0 <= q_pos1) ? (s02 * qs) : -1e30f;
    s03 = (has_m1 && kp1 < k_end && kp1 >= st1 && kp1 <= q_pos1) ? (s03 * qs) : -1e30f;
    s12 = (has_m1 && kp2 < k_end && kp2 >= st1 && kp2 <= q_pos1) ? (s12 * qs) : -1e30f;
    s13 = (has_m1 && kp3 < k_end && kp3 >= st1 && kp3 <= q_pos1) ? (s13 * qs) : -1e30f;

    float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    float rmax1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    float mn0 = fmaxf(m_i0, rmax0);
    float mn1 = fmaxf(m_i1, rmax1);
    float al0 = (m_i0 > -1e29f) ? exp2f(m_i0 - mn0) : 0.0f;
    float al1 = (m_i1 > -1e29f) ? exp2f(m_i1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }

    float p00 = (s00 > -1e29f) ? exp2f(s00 - mn0) : 0.0f;
    float p01 = (s01 > -1e29f) ? exp2f(s01 - mn0) : 0.0f;
    float p10 = (s10 > -1e29f) ? exp2f(s10 - mn0) : 0.0f;
    float p11 = (s11 > -1e29f) ? exp2f(s11 - mn0) : 0.0f;
    float psum0 = (p00 + p01) + (p10 + p11);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    l_i0 = l_i0 * al0 + psum0; m_i0 = mn0;

    float p02 = (s02 > -1e29f) ? exp2f(s02 - mn1) : 0.0f;
    float p03 = (s03 > -1e29f) ? exp2f(s03 - mn1) : 0.0f;
    float p12 = (s12 > -1e29f) ? exp2f(s12 - mn1) : 0.0f;
    float p13 = (s13 > -1e29f) ? exp2f(s13 - mn1) : 0.0f;
    float psum1 = (p02 + p03) + (p12 + p13);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l_i1 = l_i1 * al1 + psum1; m_i1 = mn1;

    uint32_t pr0 = g_pack_bf16x2_f(p00, p01);
    uint32_t pr1 = g_pack_bf16x2_f(p02, p03);
    uint32_t pr2 = g_pack_bf16x2_f(p10, p11);
    uint32_t pr3 = g_pack_bf16x2_f(p12, p13);

    __syncwarp();
    #pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      int tk = pi * 8 + grp;
      if (p_row[pi] >= 0) {
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], vq[pi][0], vs[pi][0], k136);
        sdpa_q4_dequant_row_u4(&sKV[tk][d1], vq[pi][1], vs[pi][1], k136);
      } else {
        #pragma unroll
        for (int z = 0; z < 32; z += 8) {
          *reinterpret_cast<uint4*>(&sKV[tk][d0 + z]) = z4;
          *reinterpret_cast<uint4*>(&sKV[tk][d1 + z]) = z4;
        }
      }
    }
    __syncwarp();

    #pragma unroll
    for (int dh = 0; dh < 16; ++dh) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &sKV[vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                          o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                          pr0, pr1, pr2, pr3, v0, v1);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                          o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                          pr0, pr1, pr2, pr3, v2, v3);
    }
    __syncwarp();
  }

  if (valid0) {
    constexpr float kLn2 = 0.6931471805599453f;
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    if (tid == 0) {
      part_ml[ml_idx0] = (l_i0 > 0.0f && m_i0 > -1e29f)
          ? make_float2(m_i0 * kLn2, l_i0)
          : make_float2(-INFINITY, 0.0f);
      if (has_m1) {
        part_ml[ml_idx1] = (l_i1 > 0.0f && m_i1 > -1e29f)
            ? make_float2(m_i1 * kLn2, l_i1)
            : make_float2(-INFINITY, 0.0f);
      }
    }
    float* po0 = part_o + ml_idx0 * D;
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
      po0[tid * 64 + dt * 2 + 0] = o_acc[dt][0] * inv_l0;
      po0[tid * 64 + dt * 2 + 1] = o_acc[dt][1] * inv_l0;
    }
    if (has_m1) {
      float* po1 = part_o + ml_idx1 * D;
      #pragma unroll
      for (int dt = 0; dt < 32; ++dt) {
        po1[tid * 64 + dt * 2 + 0] = o_acc[dt][2] * inv_l1;
        po1[tid * 64 + dt * 2 + 1] = o_acc[dt][3] * inv_l1;
      }
    }
  }
}

static inline int sdpa_target_ctas_2x_sm() {
  static int cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 168;
  if (cached[dev] == 0) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      cached[dev] = std::max(32, 2 * sms);
    } else {
      cached[dev] = 168;
    }
  }
  return cached[dev];
}

template <int KV_MODE>
static cudaError_t dispatch_generic_sdpa(
    const __nv_bfloat16* q,
    const void* k_cache_v,
    const void* v_cache_v,
    const void* k_scale_v,
    const void* v_scale_v,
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
    const int32_t* d_pos_opt,
    int max_seq_hint = 0,
    const float* k_key_mean = nullptr,
    const float* inv_freq = nullptr,
    int rotary_dim = 0) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return cudaErrorInvalidValue;
  if (D != 64 && D != 128 && D != 256 && D != 512) return cudaErrorInvalidValue;

  // Path 1: BF16-MMA FlashAttention prefill (M >= 16, static start_pos).
  if (M >= 16 && d_pos_opt == nullptr) {
    if (D == 64) {
      dim3 g(Hq, (M + 63) / 64);
      if (k_key_mean != nullptr && KV_MODE == 2) {
        generic_sdpa_prefill_mma_smalld_kernel<64, KV_MODE, true><<<g, 128, 0, stream>>>(
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
            M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale,
            k_key_mean, inv_freq, rotary_dim);
      } else {
        generic_sdpa_prefill_mma_smalld_kernel<64, KV_MODE, false><<<g, 128, 0, stream>>>(
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
            M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale);
      }
      return cudaGetLastError();
    } else if (D == 128) {
      dim3 g(Hq, (M + 63) / 64);
      if (k_key_mean != nullptr && KV_MODE == 2) {
        generic_sdpa_prefill_mma_smalld_kernel<128, KV_MODE, true><<<g, 128, 0, stream>>>(
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
            M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale,
            k_key_mean, inv_freq, rotary_dim);
      } else {
        generic_sdpa_prefill_mma_smalld_kernel<128, KV_MODE, false><<<g, 128, 0, stream>>>(
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
            M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale);
      }
      return cudaGetLastError();
    } else if (D == 256) {
      dim3 g(Hq, (M + 63) / 64);
      generic_sdpa_prefill_mma_splitd_kernel<256, KV_MODE><<<g, 256, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
          M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale,
          k_key_mean, inv_freq, rotary_dim);
      return cudaGetLastError();
    } else {
      dim3 g(Hq, (M + 31) / 32);
      generic_sdpa_prefill_mma_splitd_kernel<512, KV_MODE><<<g, 256, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, out,
          M, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale,
          k_key_mean, inv_freq, rotary_dim);
      return cudaGetLastError();
    }
  }

  // Path 2: GQA-shared Split-KV FlashDecoding (M <= 9, long context).
  if (M <= 9) {
    int eff_len = (d_pos_opt != nullptr)
        ? ((window_size > 0) ? window_size : cache_cap)
        : ((window_size > 0) ? std::min(start_pos + M, window_size) : (start_pos + M));
    if (d_pos_opt != nullptr && max_seq_hint > 0) {
      eff_len = std::min(eff_len, max_seq_hint);
    }
    if (eff_len >= 128) {
      if constexpr (KV_MODE == 2) {
        static const bool use_dense_q4_mma =
            !(std::getenv("SMIDDY_SDPA_DENSE_Q4_MMA") &&
              std::string(std::getenv("SMIDDY_SDPA_DENSE_Q4_MMA")) == "0");
        const int gqa = Hq / Hkv;
        if (use_dense_q4_mma && (D == 128 || D == 256) && gqa <= 8) {
          const int m_pairs = (M + 1) / 2;
          const int target_ctas = sdpa_target_ctas_2x_sm();
          const int target_splits = (d_pos_opt != nullptr)
              ? std::min(kSdpaMaxSplits, std::max(4, (target_ctas + Hkv * m_pairs - 1) / std::max(1, Hkv * m_pairs)))
              : std::min(kSdpaMaxSplits,
                         std::max(2, std::min(eff_len / 64,
                                              std::max(2, (target_ctas + Hkv * m_pairs - 1) / std::max(1, Hkv * m_pairs)))));
          const int num_splits = std::max(2, std::min(kSdpaMaxSplits, target_splits));
          if (ensure_sdpa_scratch(M, Hq, num_splits, D, /*allow_alloc=*/(d_pos_opt == nullptr)) == cudaSuccess) {
            int dev = 0;
            cudaGetDevice(&dev);
            auto& st = g_sdpa_scratch[dev];
            dim3 g1(Hkv, num_splits, m_pairs);
            dim3 g2(Hq, M);
            if (D == 128) {
              const char* d128_4w_env = std::getenv("SMIDDY_SDPA_DENSE_Q4_4W");
              const bool use_4w =
                  (eff_len >= 256) && !(d128_4w_env && d128_4w_env[0] == '0' && d128_4w_env[1] == '\0');
              if (use_4w) {
                if (k_key_mean != nullptr) {
                  generic_sdpa_dense_q4_d128_decode_mma_4w_kernel<true><<<g1, 128, 0, stream>>>(
                      q,
                      reinterpret_cast<const uint8_t*>(k_cache_v),
                      reinterpret_cast<const uint8_t*>(v_cache_v),
                      reinterpret_cast<const uint16_t*>(k_scale_v),
                      reinterpret_cast<const uint16_t*>(v_scale_v),
                      st.part_o, st.part_ml,
                      M, Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
                      k_key_mean, inv_freq, rotary_dim);
                } else {
                  generic_sdpa_dense_q4_d128_decode_mma_4w_kernel<false><<<g1, 128, 0, stream>>>(
                      q,
                      reinterpret_cast<const uint8_t*>(k_cache_v),
                      reinterpret_cast<const uint8_t*>(v_cache_v),
                      reinterpret_cast<const uint16_t*>(k_scale_v),
                      reinterpret_cast<const uint16_t*>(v_scale_v),
                      st.part_o, st.part_ml,
                      M, Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
                }
              } else {
                if (k_key_mean != nullptr) {
                  generic_sdpa_dense_q4_d128_decode_mma_kernel<true><<<g1, 32, 0, stream>>>(
                      q,
                      reinterpret_cast<const uint8_t*>(k_cache_v),
                      reinterpret_cast<const uint8_t*>(v_cache_v),
                      reinterpret_cast<const uint16_t*>(k_scale_v),
                      reinterpret_cast<const uint16_t*>(v_scale_v),
                      st.part_o, st.part_ml,
                      M, Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
                      k_key_mean, inv_freq, rotary_dim);
                } else {
                  generic_sdpa_dense_q4_d128_decode_mma_kernel<false><<<g1, 32, 0, stream>>>(
                      q,
                      reinterpret_cast<const uint8_t*>(k_cache_v),
                      reinterpret_cast<const uint8_t*>(v_cache_v),
                      reinterpret_cast<const uint16_t*>(k_scale_v),
                      reinterpret_cast<const uint16_t*>(v_scale_v),
                      st.part_o, st.part_ml,
                      M, Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
                }
              }
              generic_sdpa_splitkv_combine_kernel<2><<<g2, 32, 0, stream>>>(
                  st.part_o, st.part_ml, out, Hq, num_splits);
            } else {
              generic_sdpa_dense_q4_d256_decode_mma_kernel<<<g1, 32, 0, stream>>>(
                  q,
                  reinterpret_cast<const uint8_t*>(k_cache_v),
                  reinterpret_cast<const uint8_t*>(v_cache_v),
                  reinterpret_cast<const uint16_t*>(k_scale_v),
                  reinterpret_cast<const uint16_t*>(v_scale_v),
                  st.part_o, st.part_ml,
                  M, Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
                  k_key_mean, inv_freq, rotary_dim);
              generic_sdpa_splitkv_combine_kernel<4><<<g2, 32, 0, stream>>>(
                  st.part_o, st.part_ml, out, Hq, num_splits);
            }
            return cudaGetLastError();
          }
          cudaGetLastError();
        }
      }
      const int target_ctas_fb = sdpa_target_ctas_2x_sm();
      int target_splits = (d_pos_opt != nullptr)
          ? std::min(kSdpaMaxSplits, std::max(2, eff_len / 128))
          : std::min(kSdpaMaxSplits,
                     std::max(2, std::min(eff_len / 64,
                                          std::max(2, (target_ctas_fb + Hkv * M - 1) / std::max(1, Hkv * M)))));
      int num_splits = std::max(2, std::min(kSdpaMaxSplits, target_splits));
      if (ensure_sdpa_scratch(M, Hq, num_splits, D, /*allow_alloc=*/(d_pos_opt == nullptr)) == cudaSuccess) {
        int dev = 0;
        cudaGetDevice(&dev);
        auto& st = g_sdpa_scratch[dev];
        int gqa = Hq / Hkv;
        int warps_per_cta = std::min(gqa, 8);
        int groups_per_kvh = (gqa + 7) / 8;
        dim3 g1(Hkv * groups_per_kvh, num_splits, M);
        int threads1 = warps_per_cta * 32;
        dim3 g2(Hq, M);
        if (D == 64) {
          generic_sdpa_splitkv_gqa_kernel<1, KV_MODE><<<g1, threads1, 0, stream>>>(
              q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, st.part_o, st.part_ml,
              Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
              k_key_mean, inv_freq, rotary_dim);
          generic_sdpa_splitkv_combine_kernel<1><<<g2, 32, 0, stream>>>(st.part_o, st.part_ml, out, Hq, num_splits);
        } else if (D == 128) {
          generic_sdpa_splitkv_gqa_kernel<2, KV_MODE><<<g1, threads1, 0, stream>>>(
              q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, st.part_o, st.part_ml,
              Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
              k_key_mean, inv_freq, rotary_dim);
          generic_sdpa_splitkv_combine_kernel<2><<<g2, 32, 0, stream>>>(st.part_o, st.part_ml, out, Hq, num_splits);
        } else if (D == 256) {
          generic_sdpa_splitkv_gqa_kernel<4, KV_MODE><<<g1, threads1, 0, stream>>>(
              q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, st.part_o, st.part_ml,
              Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
              k_key_mean, inv_freq, rotary_dim);
          generic_sdpa_splitkv_combine_kernel<4><<<g2, 32, 0, stream>>>(st.part_o, st.part_ml, out, Hq, num_splits);
        } else {
          generic_sdpa_splitkv_gqa_kernel<8, KV_MODE><<<g1, threads1, 0, stream>>>(
              q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, st.part_o, st.part_ml,
              Hq, Hkv, num_splits, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
              k_key_mean, inv_freq, rotary_dim);
          generic_sdpa_splitkv_combine_kernel<8><<<g2, 32, 0, stream>>>(st.part_o, st.part_ml, out, Hq, num_splits);
        }
        return cudaGetLastError();
      }
      cudaGetLastError();
    }
  }

  // Path 3: Warp-per-head fallback (short context or M in [10..15] or unallocated graph capture).
  dim3 grid(Hq, M);
  if constexpr (KV_MODE == 2) {
    const uint8_t* kc = reinterpret_cast<const uint8_t*>(k_cache_v);
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(v_cache_v);
    const uint16_t* ks = reinterpret_cast<const uint16_t*>(k_scale_v);
    const uint16_t* vs = reinterpret_cast<const uint16_t*>(v_scale_v);
    if (D == 64) {
      generic_sdpa_q4_warp_kernel<1><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
          k_key_mean, inv_freq, rotary_dim);
    } else if (D == 128) {
      generic_sdpa_q4_warp_kernel<2><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
          k_key_mean, inv_freq, rotary_dim);
    } else if (D == 256) {
      generic_sdpa_q4_warp_kernel<4><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
          k_key_mean, inv_freq, rotary_dim);
    } else {
      generic_sdpa_q4_warp_kernel<8><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt,
          k_key_mean, inv_freq, rotary_dim);
    }
  } else if constexpr (KV_MODE == 1) {
    const int8_t* kc = reinterpret_cast<const int8_t*>(k_cache_v);
    const int8_t* vc = reinterpret_cast<const int8_t*>(v_cache_v);
    const float* ks = reinterpret_cast<const float*>(k_scale_v);
    const float* vs = reinterpret_cast<const float*>(v_scale_v);
    if (D == 64) {
      generic_sdpa_i8_warp_kernel<1><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else if (D == 128) {
      generic_sdpa_i8_warp_kernel<2><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else if (D == 256) {
      generic_sdpa_i8_warp_kernel<4><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else {
      generic_sdpa_i8_warp_kernel<8><<<grid, 32, 0, stream>>>(
          q, kc, vc, ks, vs, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    }
  } else {
    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(k_cache_v);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(v_cache_v);
    if (D == 64) {
      generic_sdpa_bf16_warp_kernel<1><<<grid, 32, 0, stream>>>(
          q, kc, vc, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else if (D == 128) {
      generic_sdpa_bf16_warp_kernel<2><<<grid, 32, 0, stream>>>(
          q, kc, vc, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else if (D == 256) {
      generic_sdpa_bf16_warp_kernel<4><<<grid, 32, 0, stream>>>(
          q, kc, vc, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    } else {
      generic_sdpa_bf16_warp_kernel<8><<<grid, 32, 0, stream>>>(
          q, kc, vc, out, Hq, Hkv, start_pos, cache_cap, window_size, ring_mode, scale, d_pos_opt);
    }
  }
  return cudaGetLastError();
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

inline bool g_generic_pdl_enabled() {
  static int cached = -1;
  if (cached < 0) {
    bool on = (std::getenv("SMIDDY_GENERIC_PDL") &&
               std::string(std::getenv("SMIDDY_GENERIC_PDL")) == "1");
    if (on) {
      int dev = 0, maj = 0, min = 0;
      if (cudaGetDevice(&dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
          (maj * 10 + min) != 120) {
        on = false;
      }
    }
    cached = on ? 1 : 0;
  }
  return cached == 1;
}

__device__ __forceinline__ void g_pdl_wait() {
#if defined(SMIDDY_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void g_pdl_trigger() {
#if defined(SMIDDY_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_generic_pdl(
    KernelFn fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#if defined(SMIDDY_ENABLE_PDL)
  if (g_generic_pdl_enabled()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, fn, args...);
  }
#endif
  fn<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
}

static cudaError_t launch_bf16_router_mma_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* extra_w,
    __nv_bfloat16* extra_y);

__global__ void generic_moe_router_topk_warp_bf16_kernel(
    const __nv_bfloat16* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    int32_t* __restrict__ host_topk_ids = nullptr,
    float* __restrict__ host_topk_weights = nullptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m = blockIdx.x * 4 + wid;
  if (m >= M) return;

  const __nv_bfloat16* row = router_logits + static_cast<size_t>(m) * E;
  const int n_per_lane = E >> 5;  // 1..8 (E <= 256, E % 32 == 0)
  const int base_e = lane * n_per_lane;

  float vals[8];
  float local_max = -INFINITY;
  if (n_per_lane == 8) {
    uint4 u = *reinterpret_cast<const uint4*>(row + base_e);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b2[j]);
      vals[2 * j + 0] = f.x;
      vals[2 * j + 1] = f.y;
      local_max = fmaxf(local_max, fmaxf(f.x, f.y));
    }
  } else {
    for (int i = 0; i < n_per_lane; ++i) {
      float v = __bfloat162float(row[base_e + i]);
      vals[i] = v;
      local_max = fmaxf(local_max, v);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }

  float local_sum = 0.0f;
  for (int i = 0; i < n_per_lane; ++i) {
    float p = expf(vals[i] - local_max);
    vals[i] = p;
    local_sum += p;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
  }
  float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
  for (int i = 0; i < n_per_lane; ++i) vals[i] *= inv_sum;

  int p_ids[16];
  float p_ws[16];
  float k_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float best_v = -2.0f;
    int best_i = E;
    for (int i = 0; i < n_per_lane; ++i) {
      float v = vals[i];
      int e = base_e + i;
      if (v > best_v || (v == best_v && e < best_i)) {
        best_v = v;
        best_i = e;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
      int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (best_i >= base_e && best_i < base_e + n_per_lane) {
      vals[best_i - base_e] = -1.0f;
    }
    if (lane == 0) {
      int picked = (best_v >= 0.0f) ? best_i : 0;
      float picked_w = (best_v >= 0.0f) ? best_v : 0.0f;
      p_ids[k] = picked;
      p_ws[k] = picked_w;
      k_sum += picked_w;
    }
  }
  if (lane == 0) {
    int32_t* out_id = topk_ids + static_cast<size_t>(m) * top_k;
    float* out_w = topk_weights + static_cast<size_t>(m) * top_k;
    int32_t* hout_id = host_topk_ids ? (host_topk_ids + static_cast<size_t>(m) * top_k) : nullptr;
    float* hout_w = host_topk_weights ? (host_topk_weights + static_cast<size_t>(m) * top_k) : nullptr;
    float inv_k = (norm_topk_prob && k_sum > 0.0f) ? (1.0f / k_sum) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      int32_t id = p_ids[k];
      float ww = p_ws[k] * inv_k;
      out_id[k] = id;
      out_w[k] = ww;
      if (hout_id) hout_id[k] = id;
      if (hout_w) hout_w[k] = ww;
    }
  }
}

__global__ void generic_moe_router_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E,
    int top_k,
    bool norm_topk_prob,
    int32_t* __restrict__ host_topk_ids = nullptr,
    float* __restrict__ host_topk_weights = nullptr) {
  int m = blockIdx.x;
  const __nv_bfloat16* row = router_logits + static_cast<size_t>(m) * E;
  __shared__ float s_probs[1024];
  __shared__ float s_max[32];
  __shared__ float s_rv[8];
  __shared__ int s_ri[8];
  __shared__ int s_best_e;

  // 1. Block max reduction
  float local_max = -INFINITY;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float v = __bfloat162float(row[e]);
    s_probs[e] = v;
    if (v > local_max) local_max = v;
  }
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_max[wid] = local_max;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  float rmax = (threadIdx.x < nwarps) ? s_max[lane] : -INFINITY;
  if (wid == 0) {
    #pragma unroll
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

  // 3. Block-parallel deterministic exact top-k selection (lower expert id wins ties)
  int32_t* out_id = topk_ids + static_cast<size_t>(m) * top_k;
  float* out_w = topk_weights + static_cast<size_t>(m) * top_k;
  float k_sum = 0.0f;
  const bool reg_fast = (E <= 256);
  float reg_v = (reg_fast && threadIdx.x < E) ? s_probs[threadIdx.x] : -2.0f;
  int reg_i = (reg_fast && threadIdx.x < E) ? static_cast<int>(threadIdx.x) : E;

  for (int k = 0; k < top_k; ++k) {
    float best_v;
    int best_i;
    if (reg_fast) {
      best_v = reg_v;
      best_i = reg_i;
    } else {
      best_v = -2.0f;
      best_i = E;
      for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float p = s_probs[e];
        if (p > best_v || (p == best_v && e < best_i)) {
          best_v = p;
          best_i = e;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      int oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_rv[wid] = best_v;
      s_ri[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < 8) ? s_rv[lane] : -2.0f;
      int wi = (lane < 8) ? s_ri[lane] : E;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, wv, off);
        int oi = __shfl_down_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        int picked = (wv >= 0.0f) ? wi : 0;
        float picked_w = (wv >= 0.0f) ? wv : 0.0f;
        out_id[k] = picked;
        out_w[k] = picked_w;
        if (host_topk_ids) host_topk_ids[static_cast<size_t>(m) * top_k + k] = picked;
        if (host_topk_weights && !norm_topk_prob) host_topk_weights[static_cast<size_t>(m) * top_k + k] = picked_w;
        k_sum += picked_w;
        s_best_e = picked;
        if (!reg_fast) s_probs[picked] = -1.0f;
      }
    }
    __syncthreads();
    if (reg_fast && static_cast<int>(threadIdx.x) == s_best_e) {
      reg_v = -1.0f;
    }
  }
  if (threadIdx.x == 0 && norm_topk_prob && k_sum > 0.0f) {
    float inv_k = 1.0f / k_sum;
    float* hout_w = host_topk_weights ? (host_topk_weights + static_cast<size_t>(m) * top_k) : nullptr;
    for (int k = 0; k < top_k; ++k) {
      float ww = out_w[k] * inv_k;
      out_w[k] = ww;
      if (hout_w) hout_w[k] = ww;
    }
  } else if (threadIdx.x == 0 && norm_topk_prob && host_topk_weights) {
    float* hout_w = host_topk_weights + static_cast<size_t>(m) * top_k;
    for (int k = 0; k < top_k; ++k) hout_w[k] = out_w[k];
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

// Vectorized small-batch BF16 GEMV (M = 2..9): loads each uint4 of w ONCE and reuses across all M rows.
// Requires K % 8 == 0 and 16B-aligned x, w. Same per-row FMA order as M=1.
template <int MAX_M>
__global__ void generic_bf16_gemv_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K,
    const __nv_bfloat16* __restrict__ extra_w = nullptr,
    __nv_bfloat16* __restrict__ extra_y = nullptr) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  const int total_n = (extra_w != nullptr && extra_y != nullptr) ? (N + 1) : N;
  if (n >= total_n) return;
  int k8 = K >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>((n < N) ? (w + static_cast<size_t>(n) * K) : extra_w);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    uint4 w4 = wv[i];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) wf[p] = __bfloat1622float2(wb[p]);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        uint4 x4 = xv[static_cast<size_t>(m) * k8 + i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 xf = __bfloat1622float2(xb[p]);
          acc[m] = fmaf(xf.x, wf[p].x, acc[m]);
          acc[m] = fmaf(xf.y, wf[p].y, acc[m]);
        }
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float a = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
      }
      if (lane == 0) {
        if (n < N) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(a);
        else extra_y[m] = __float2bfloat16_rn(a);
      }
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
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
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
  }
  float sc = row_scale[n];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float a = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
      }
      if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(a * sc);
    }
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
  if ((K & 7) == 0 && K <= 8192) {
    const int threads = (K >= 4096) ? 512 : 256;
    const int slots = ((K >> 3) + threads - 1) / threads;
    if (slots <= 1) {
      generic_rmsnorm_bf16_vec8_kernel<1><<<M, threads, 0, stream>>>(x, w_bf16, w_f32, y, K, eps);
    } else {
      generic_rmsnorm_bf16_vec8_kernel<2><<<M, threads, 0, stream>>>(x, w_bf16, w_f32, y, K, eps);
    }
    return cudaGetLastError();
  }
  int threads = (K >= 1024) ? 256 : 128;
  generic_rmsnorm_bf16_kernel<<<M, threads, 0, stream>>>(x, w_bf16, w_f32, y, K, eps);
  return cudaGetLastError();
}

cudaError_t generic_residual_add_rmsnorm_bf16(
    __nv_bfloat16* x_inout,
    const __nv_bfloat16* res,
    const __nv_bfloat16* w_bf16,
    const float* w_f32,
    __nv_bfloat16* y_norm,
    int M,
    int K,
    float eps,
    cudaStream_t stream) {
  if (!x_inout || !res || !y_norm || M <= 0 || K <= 0) return cudaErrorInvalidValue;
  if ((K & 7) == 0 && K <= 8192) {
    const int threads = (K >= 4096) ? 512 : 256;
    const int slots = ((K >> 3) + threads - 1) / threads;
    if (slots <= 1) {
      generic_residual_add_rmsnorm_bf16_vec8_kernel<1><<<M, threads, 0, stream>>>(
          x_inout, res, w_bf16, w_f32, y_norm, K, eps);
    } else {
      generic_residual_add_rmsnorm_bf16_vec8_kernel<2><<<M, threads, 0, stream>>>(
          x_inout, res, w_bf16, w_f32, y_norm, K, eps);
    }
    return cudaGetLastError();
  }
  int threads = (K >= 1024) ? 256 : 128;
  generic_residual_add_rmsnorm_bf16_kernel<<<M, threads, 0, stream>>>(
      x_inout, res, w_bf16, w_f32, y_norm, K, eps);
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

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  float s = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __bfloat1622float2(a2[i]);
    float2 fb = __bfloat1622float2(b2[i]);
    s += fa.x * fb.x + fa.y * fb.y;
  }
  return s;
}

__global__ void generic_bf16_smalln_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
  int idx = blockIdx.x;
  int m = idx / N;
  int n = idx - m * N;
  int k8 = K >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
  const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  float acc = 0.0f;
  for (int k = threadIdx.x; k < k8; k += blockDim.x) {
    acc += dot8_bf16_u4(x8[k], w8[k]);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  __shared__ float smem[8];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  if (lane == 0) smem[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(v);
  }
}

template <int MAX_M>
__global__ void generic_bf16_smalln_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  const int n = blockIdx.x;
  const int k8 = K >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  float acc[MAX_M];
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
  for (int k = threadIdx.x; k < k8; k += 256) {
    uint4 wv = w8[k];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        acc[m] += dot8_bf16_u4(x8[static_cast<size_t>(m) * k8 + k], wv);
      }
    }
  }
  __shared__ float smem[MAX_M][8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) smem[m][wid] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < M) {
    const int m = threadIdx.x;
    float s = smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
              smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7];
    y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(s);
  }
}

template <int N_MAX>
__global__ void generic_bf16_smalln_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
  int m = blockIdx.x;
  int k8 = K >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
  const uint4* w8 = reinterpret_cast<const uint4*>(w);
  float acc[N_MAX];
  #pragma unroll
  for (int n = 0; n < N_MAX; ++n) acc[n] = 0.0f;
  for (int k = threadIdx.x; k < k8; k += blockDim.x) {
    uint4 xv = x8[k];
    #pragma unroll
    for (int n = 0; n < N_MAX; ++n) {
      if (n < N) {
        acc[n] += dot8_bf16_u4(xv, w8[static_cast<size_t>(n) * k8 + k]);
      }
    }
  }
  __shared__ float smem[N_MAX][8];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int n = 0; n < N_MAX; ++n) {
    if (n < N) {
      float v = acc[n];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) smem[n][wid] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < N) {
    int n = threadIdx.x;
    float s = smem[n][0] + smem[n][1] + smem[n][2] + smem[n][3] +
              smem[n][4] + smem[n][5] + smem[n][6] + smem[n][7];
    y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(s);
  }
}

cudaError_t generic_bf16_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    const __nv_bfloat16* extra_w,
    __nv_bfloat16* extra_y) {
  if (M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
  const bool fuse_extra = (extra_w != nullptr && extra_y != nullptr);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0;
  const bool extra_al16 = !fuse_extra || ((reinterpret_cast<uintptr_t>(extra_w) & 15u) == 0);
  if (M >= 2 && M <= 9 && N > 64 && (K & 7) == 0 && aligned16 && extra_al16) {
    static const bool use_router_mma =
        !(std::getenv("SMIDDY_ROUTER_MMA") &&
          std::string(std::getenv("SMIDDY_ROUTER_MMA")) == "0");
    if (use_router_mma && N >= 128 && N <= 512 && (N & 15) == 0 &&
        K >= 1024 && (K & 63) == 0) {
      cudaError_t me = launch_bf16_router_mma_splitk(
          x, w, y, M, N, K, stream, fuse_extra ? extra_w : nullptr, fuse_extra ? extra_y : nullptr);
      if (me == cudaSuccess) return cudaSuccess;
      if (me != cudaErrorNotSupported) return me;
    }
    const int warps = (N <= 512) ? 2 : 4;
    const int total_n = fuse_extra ? (N + 1) : N;
    const int blocks = (total_n + warps - 1) / warps;
    if (M <= 4) {
      generic_bf16_gemv_smallm_kernel<4><<<blocks, warps * 32, 0, stream>>>(
          x, w, y, M, N, K, fuse_extra ? extra_w : nullptr, fuse_extra ? extra_y : nullptr);
    } else if (M <= 6) {
      generic_bf16_gemv_smallm_kernel<6><<<blocks, warps * 32, 0, stream>>>(
          x, w, y, M, N, K, fuse_extra ? extra_w : nullptr, fuse_extra ? extra_y : nullptr);
    } else {
      generic_bf16_gemv_smallm_kernel<9><<<blocks, warps * 32, 0, stream>>>(
          x, w, y, M, N, K, fuse_extra ? extra_w : nullptr, fuse_extra ? extra_y : nullptr);
    }
    return cudaGetLastError();
  }
  cudaError_t ce = cudaSuccess;
  if (N <= 64 && M >= 2 && M <= 16 && (K & 7) == 0 && aligned16) {
    if (M <= 8) {
      generic_bf16_smalln_multi_m_kernel<8><<<N, 256, 0, stream>>>(x, w, y, M, N, K);
    } else {
      generic_bf16_smalln_multi_m_kernel<16><<<N, 256, 0, stream>>>(x, w, y, M, N, K);
    }
    ce = cudaGetLastError();
  } else if (N <= 64 && M <= 32 && (K & 7) == 0 && aligned16) {
    generic_bf16_smalln_decode_kernel<<<M * N, 256, 0, stream>>>(x, w, y, N, K);
    ce = cudaGetLastError();
  } else if (N <= 16 && (K & 7) == 0 && aligned16) {
    if (N <= 4) {
      generic_bf16_smalln_prefill_kernel<4><<<M, 256, 0, stream>>>(x, w, y, N, K);
    } else {
      generic_bf16_smalln_prefill_kernel<16><<<M, 256, 0, stream>>>(x, w, y, N, K);
    }
    ce = cudaGetLastError();
  } else if (M == 1 && (K & 7) == 0 && aligned16) {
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
    ce = cudaGetLastError();
  } else if (M >= 2 && M <= 4 && (K & 7) == 0 && aligned16) {
    int warps = (N <= 512) ? 2 : 4;
    int blocks = (N + warps - 1) / warps;
    generic_bf16_gemv_smallm_kernel<4><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
    ce = cudaGetLastError();
  } else if (M >= 5 && M <= 6 && (K & 7) == 0 && aligned16) {
    int warps = (N <= 512) ? 2 : 4;
    int blocks = (N + warps - 1) / warps;
    generic_bf16_gemv_smallm_kernel<6><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
    ce = cudaGetLastError();
  } else if (M >= 7 && M <= 9 && (K & 7) == 0 && aligned16) {
    int warps = (N <= 512) ? 2 : 4;
    int blocks = (N + warps - 1) / warps;
    generic_bf16_gemv_smallm_kernel<9><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
    ce = cudaGetLastError();
  } else if (M <= 4) {
    constexpr int kWarpsPerBlock = 8;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    generic_bf16_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, y, M, N, K);
    ce = cudaGetLastError();
  } else {
    if ((K & 15) == 0 && aligned16) {
      dim3 block(128);
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      generic_bf16_gemm_mma_kernel<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
    } else {
      dim3 block(16, 16);
      dim3 grid((N + 15) / 16, (M + 15) / 16);
      generic_bf16_gemm_tiled_kernel<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
    }
    ce = cudaGetLastError();
  }
  if (ce == cudaSuccess && fuse_extra) {
    ce = generic_bf16_linear(x, extra_w, extra_y, M, 1, K, stream);
  }
  return ce;
}

cudaError_t generic_absmax_bf16(
    const __nv_bfloat16* x,
    int64_t numel,
    float* d_amax,
    cudaStream_t stream) {
  if (!x || !d_amax || numel <= 0) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  int blocks = static_cast<int>(std::min<int64_t>(1024, (numel + threads - 1) / threads));
  generic_absmax_bf16_kernel<<<blocks, threads, 0, stream>>>(x, numel, d_amax);
  return cudaGetLastError();
}

cudaError_t generic_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* w_bf16,
    float w_pts,
    uint8_t* out_q,
    uint8_t* out_s,
    int rows,
    int K,
    cudaStream_t stream) {
  if (!w_bf16 || !out_q || !out_s || rows <= 0 || K <= 0 || (K & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  int64_t total_groups = static_cast<int64_t>(rows) * (K >> 4);
  constexpr int groups_per_block = 16;
  int blocks = static_cast<int>((total_groups + groups_per_block - 1) / groups_per_block);
  generic_quantize_bf16_to_nvfp4_kernel<<<blocks, groups_per_block * 16, 0, stream>>>(
      w_bf16, w_pts, out_q, out_s, rows, K);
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
    cudaStream_t stream,
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || D <= 0) return cudaErrorInvalidValue;
  dim3 grid(Hq, M);
  int threads = (D >= 256) ? 256 : 128;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_q_norm_rope_kernel<<<grid, threads, smem, stream>>>(
      q_in, q_norm_bf16, inv_freq, q_out, Hq, D, start_pos, eps, d_pos_opt);
  return cudaGetLastError();
}

// K-only RMSNorm + HF rotate_half RoPE + V copy into BF16 ring/linear KV cache.
__global__ void generic_kv_norm_rope_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_bf16,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    bool ring_mode,
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  int m = blockIdx.y;
  int h = blockIdx.x;
  int sp = d_pos_opt ? d_pos_opt[0] : start_pos;
  int pos = sp + m;
  int slot = ring_mode ? (pos % cache_cap) : pos;
  int half_d = D >> 1;
  extern __shared__ float smem_head[];
  const __nv_bfloat16* ks = k_in + (static_cast<size_t>(m) * Hkv + h) * D;
  const __nv_bfloat16* vs = v_in + (static_cast<size_t>(m) * Hkv + h) * D;
  __nv_bfloat16* kd = k_cache + (static_cast<size_t>(slot) * Hkv + h) * D;
  __nv_bfloat16* vd = v_cache + (static_cast<size_t>(slot) * Hkv + h) * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(ks[d]);
    smem_head[d] = v;
    sq += v * v;
    vd[d] = vs[d];
  }
  if (k_norm_bf16 != nullptr) {
    float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      smem_head[d] = smem_head[d] * inv_rms * __bfloat162float(k_norm_bf16[d]);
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
    kd[j] = __float2bfloat16_rn(x0 * c - x1 * s);
    kd[j + half_d] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hkv <= 0 || D <= 0 || cache_cap <= 0) return cudaErrorInvalidValue;
  dim3 grid(Hkv, M);
  int threads = (D >= 256) ? 256 : 128;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_kv_norm_rope_write_bf16_kernel<<<grid, threads, smem, stream>>>(
      k_in, v_in, k_norm_bf16, inv_freq, k_cache, v_cache,
      Hkv, D, start_pos, cache_cap, ring_mode, eps, d_pos_opt);
  return cudaGetLastError();
}

// DFlash dual-source SDPA: 8 warps (256 threads) per (head, query_row) block with vectorized contiguous loads.
template <int VEC>
__device__ __forceinline__ void load_bf16_vec_f32(const __nv_bfloat16* p, float out[VEC]) {
  if constexpr (VEC == 2) {
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
    out[0] = f.x; out[1] = f.y;
  } else if constexpr (VEC == 4) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b[0]);
    float2 f1 = __bfloat1622float2(b[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  } else {
    constexpr int kChunks = VEC / 8;
    #pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      uint4 u = *reinterpret_cast<const uint4*>(p + c * 8);
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b[j]);
        out[c * 8 + j * 2 + 0] = f.x;
        out[c * 8 + j * 2 + 1] = f.y;
      }
    }
  }
}

template <int VEC>
__device__ __forceinline__ void store_f32_vec_bf16(__nv_bfloat16* p, const float in[VEC]) {
  if constexpr (VEC == 2) {
    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(in[0], in[1]);
  } else if constexpr (VEC == 4) {
    uint2 u;
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
    b[0] = __floats2bfloat162_rn(in[0], in[1]);
    b[1] = __floats2bfloat162_rn(in[2], in[3]);
    *reinterpret_cast<uint2*>(p) = u;
  } else {
    constexpr int kChunks = VEC / 8;
    #pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      uint4 u;
      __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        b[j] = __floats2bfloat162_rn(in[c * 8 + j * 2 + 0], in[c * 8 + j * 2 + 1]);
      }
      *reinterpret_cast<uint4*>(p + c * 8) = u;
    }
  }
}

template <int VEC>
__global__ void generic_dflash_sdpa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int ctx_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC * 32;
  constexpr int kWarps = 8;
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int kv_h = h / (Hq / Hkv);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane * VEC;

  const int eff_ctx = d_pos_opt ? *d_pos_opt : ctx_len;
  const int q_pos = eff_ctx + m;
  const int t_start = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;
  const int ctx_n = max(0, eff_ctx - t_start);
  const int noise_n = block_causal ? (m + 1) : M;
  const int total_k = ctx_n + noise_n;

  __nv_bfloat16* o_dst = out + (static_cast<size_t>(m) * Hq + h) * D;
  if (total_k <= 0) {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      o_dst[d] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  const __nv_bfloat16* q_src = q + (static_cast<size_t>(m) * Hq + h) * D;
  float q_reg[VEC];
  load_bf16_vec_f32<VEC>(q_src + d0, q_reg);

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_w[VEC];
  #pragma unroll
  for (int i = 0; i < VEC; ++i) o_w[i] = 0.0f;

  for (int idx = wid; idx < total_k; idx += kWarps) {
    const __nv_bfloat16* k_row;
    const __nv_bfloat16* v_row;
    if (idx < ctx_n) {
      int t = t_start + idx;
      int slot = ring_mode ? (t % cache_cap) : t;
      size_t off = (static_cast<size_t>(slot) * Hkv + kv_h) * D;
      k_row = k_ctx + off;
      v_row = v_ctx + off;
    } else {
      int j = idx - ctx_n;
      size_t off = (static_cast<size_t>(j) * Hkv + kv_h) * D;
      k_row = k_noise + off;
      v_row = v_noise + off;
    }
    float k_reg[VEC];
    float v_reg[VEC];
    load_bf16_vec_f32<VEC>(k_row + d0, k_reg);
    load_bf16_vec_f32<VEC>(v_row + d0, v_reg);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      dot = fmaf(q_reg[i], k_reg[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    float score = dot * scale;
    float m_new = fmaxf(m_w, score);
    float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    float beta = expf(score - m_new);
    l_w = l_w * alpha + beta;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      o_w[i] = fmaf(beta, v_reg[i], o_w[i] * alpha);
    }
    m_w = m_new;
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][D];
  if (lane == 0) {
    s_m[wid] = m_w;
    s_l[wid] = l_w;
  }
  #pragma unroll
  for (int i = 0; i < VEC; ++i) {
    s_o[wid][d0 + i] = o_w[i];
  }
  __syncthreads();

  if (wid == 0) {
    float m_all = -INFINITY;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float ws[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
      l_all += s_l[w] * ws[w];
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float acc_vec[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float acc = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        acc += s_o[w][d0 + i] * ws[w];
      }
      acc_vec[i] = acc * inv_l;
    }
    store_f32_vec_bf16<VEC>(o_dst + d0, acc_vec);
  }
}

template <int VEC_PAIRS>
__global__ void generic_dflash_sdpa_gqa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int ctx_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  constexpr int TILE_K = 16;
  constexpr int VEC8_PER_ROW = D / 8;
  constexpr int TOTAL_VEC8 = TILE_K * VEC8_PER_ROW;

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[TILE_K][D + 8];

  int gqa = Hq / Hkv;
  int groups_per_kvh = (gqa + 7) / 8;
  int hkv = blockIdx.x / groups_per_kvh;
  int h_grp = blockIdx.x - hkv * groups_per_kvh;
  int split = blockIdx.y;
  int m = blockIdx.z;

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int local_h = h_grp * 8 + wid;
  bool valid_head = (local_h < gqa) && (hkv * gqa + local_h < Hq);
  int hq = valid_head ? (hkv * gqa + local_h) : 0;
  size_t ml_idx = (static_cast<size_t>(m) * Hq + hq) * num_splits + split;

  const int eff_ctx = d_pos_opt ? *d_pos_opt : ctx_len;
  const int q_pos = eff_ctx + m;
  const int t_start = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;
  const int ctx_n = max(0, eff_ctx - t_start);
  const int noise_n = block_causal ? (m + 1) : M;
  const int total_k = ctx_n + noise_n;

  int chunk = (total_k + num_splits - 1) / max(1, num_splits);
  int k_begin = split * chunk;
  int k_end = min(total_k, k_begin + chunk);

  if (k_begin >= k_end) {
    if (valid_head) {
      if (num_splits > 1) {
        if (lane == 0) part_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
      } else {
        __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
        float z[E] = {};
        store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, z, 0.0f);
      }
    }
    return;
  }

  float q_reg[E];
  if (valid_head) {
    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(m) * Hq + hq) * D;
    load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) q_reg[i] *= scale;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc[E];
  #pragma unroll
  for (int i = 0; i < E; ++i) acc[i] = 0.0f;

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += TILE_K) {
    int tile_len = min(TILE_K, k_end - tile_idx);
    int load_cnt = tile_len * VEC8_PER_ROW;
    for (int idx = threadIdx.x; idx < load_cnt; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d8 = idx - tk * VEC8_PER_ROW;
      int k_idx = tile_idx + tk;
      if (k_idx < ctx_n) {
        int t = t_start + k_idx;
        int slot = ring_mode ? (t % cache_cap) : t;
        size_t off = (static_cast<size_t>(slot) * Hkv + hkv) * D + (d8 << 3);
        *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(k_ctx + off);
        *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(v_ctx + off);
      } else {
        int j = k_idx - ctx_n;
        size_t off = (static_cast<size_t>(j) * Hkv + hkv) * D + (d8 << 3);
        *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(k_noise + off);
        *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(v_noise + off);
      }
    }
    __syncthreads();

    if (valid_head) {
      for (int bk = 0; bk < tile_len; ++bk) {
        float k_reg[E], v_reg[E];
        load_bf16_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        load_bf16_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        #pragma unroll
        for (int i = 0; i < E; ++i) acc[i] = fmaf(beta, v_reg[i], acc[i] * alpha);
      }
    }
    __syncthreads();
  }
  (void)TOTAL_VEC8;

  if (valid_head) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (num_splits > 1) {
      if (lane == 0) part_ml[ml_idx] = make_float2(m_i, l_i);
      float* po = part_o + ml_idx * D;
      #pragma unroll
      for (int p = 0; p < VEC_PAIRS; ++p) {
        int base = p * 64 + lane * 2;
        po[base + 0] = acc[2 * p + 0] * inv_l;
        po[base + 1] = acc[2 * p + 1] * inv_l;
      }
    } else {
      __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
      store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
    }
  }
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || (ctx_len < 0 && !d_pos_opt) || cache_cap <= 0) {
    return cudaErrorInvalidValue;
  }
  const int gqa = Hq / Hkv;
  if (M <= 9 && gqa >= 2 && (D == 64 || D == 128 || D == 256 || D == 512)) {
    int warps_per_cta = std::min(gqa, 8);
    int groups_per_kvh = (gqa + 7) / 8;
    int threads = warps_per_cta * 32;
    int num_splits = 1;
    float* part_o = nullptr;
    float2* part_ml = nullptr;
    int want_splits = std::min(kSdpaMaxSplits, std::max(2, (sdpa_target_ctas_2x_sm() + Hkv * M - 1) / std::max(1, Hkv * M)));
    if (ensure_sdpa_scratch(M, Hq, want_splits, D, /*allow_alloc=*/(d_pos_opt == nullptr)) == cudaSuccess) {
      int dev = 0;
      cudaGetDevice(&dev);
      part_o = g_sdpa_scratch[dev].part_o;
      part_ml = g_sdpa_scratch[dev].part_ml;
      num_splits = want_splits;
    } else {
      cudaGetLastError();
    }
    dim3 g1(Hkv * groups_per_kvh, num_splits, M);
    dim3 g2(Hq, M);
    #define LAUNCH_DF_GQA(VP) do { \
      generic_dflash_sdpa_gqa_bf16_kernel<VP><<<g1, threads, 0, stream>>>( \
          q, k_ctx, v_ctx, k_noise, v_noise, part_o, part_ml, out, \
          M, Hq, Hkv, num_splits, ctx_len, cache_cap, window_size, ring_mode, block_causal, scale, d_pos_opt); \
      if (num_splits > 1) { \
        generic_sdpa_splitkv_combine_kernel<VP><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits); \
      } \
    } while (0)
    switch (D) {
      case 64: LAUNCH_DF_GQA(1); break;
      case 128: LAUNCH_DF_GQA(2); break;
      case 256: LAUNCH_DF_GQA(4); break;
      case 512: LAUNCH_DF_GQA(8); break;
      default: return cudaErrorInvalidValue;
    }
    #undef LAUNCH_DF_GQA
    return cudaGetLastError();
  }
  dim3 grid(Hq, M);
  constexpr int threads = 256;
  switch (D) {
    case 64:
      generic_dflash_sdpa_bf16_kernel<2><<<grid, threads, 0, stream>>>(
          q, k_ctx, v_ctx, k_noise, v_noise, out, M, Hq, Hkv,
          ctx_len, cache_cap, window_size, ring_mode, block_causal, scale, d_pos_opt);
      break;
    case 128:
      generic_dflash_sdpa_bf16_kernel<4><<<grid, threads, 0, stream>>>(
          q, k_ctx, v_ctx, k_noise, v_noise, out, M, Hq, Hkv,
          ctx_len, cache_cap, window_size, ring_mode, block_causal, scale, d_pos_opt);
      break;
    case 256:
      generic_dflash_sdpa_bf16_kernel<8><<<grid, threads, 0, stream>>>(
          q, k_ctx, v_ctx, k_noise, v_noise, out, M, Hq, Hkv,
          ctx_len, cache_cap, window_size, ring_mode, block_causal, scale, d_pos_opt);
      break;
    case 512:
      generic_dflash_sdpa_bf16_kernel<16><<<grid, threads, 0, stream>>>(
          q, k_ctx, v_ctx, k_noise, v_noise, out, M, Hq, Hkv,
          ctx_len, cache_cap, window_size, ring_mode, block_causal, scale, d_pos_opt);
      break;
    default:
      return cudaErrorInvalidValue;
  }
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

template <bool USE_GEGLU>
__global__ void generic_act_concat_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int64_t num_vec,
    int f8) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec) return;
  int64_t m = idx / f8;
  int c8 = static_cast<int>(idx - m * f8);
  const uint4* row = reinterpret_cast<const uint4*>(gate_up) + m * (2LL * f8);
  uint4 gu = row[c8];
  uint4 up = row[c8 + f8];
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
  const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&up);
  __nv_bfloat162 o2[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 gf = __bfloat1622float2(g2[j]);
    float2 uf = __bfloat1622float2(u2[j]);
    float y0, y1;
    if constexpr (USE_GEGLU) {
      y0 = gelu_tanh_f32(gf.x) * uf.x;
      y1 = gelu_tanh_f32(gf.y) * uf.y;
    } else {
      y0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
      y1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
    }
    o2[j] = __floats2bfloat162_rn(y0, y1);
  }
  reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(o2);
}

cudaError_t generic_swiglu_concat_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int M,
    int F,
    cudaStream_t stream) {
  if (M <= 0 || F <= 0) return cudaErrorInvalidValue;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(gate_up) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
  if ((F & 7) == 0 && aligned16) {
    int64_t num_vec = static_cast<int64_t>(M) * (F >> 3);
    int blocks = static_cast<int>((num_vec + 255) / 256);
    generic_act_concat_bf16_vec8_kernel<false><<<blocks, 256, 0, stream>>>(gate_up, out, num_vec, F >> 3);
    return cudaGetLastError();
  }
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
  bool aligned16 = ((reinterpret_cast<uintptr_t>(gate_up) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
  if ((F & 7) == 0 && aligned16) {
    int64_t num_vec = static_cast<int64_t>(M) * (F >> 3);
    int blocks = static_cast<int>((num_vec + 255) / 256);
    generic_act_concat_bf16_vec8_kernel<true><<<blocks, 256, 0, stream>>>(gate_up, out, num_vec, F >> 3);
    return cudaGetLastError();
  }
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
    cudaStream_t stream,
    int M,
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate,
    const int32_t* topk_ids,
    int ep_begin,
    int ep_end) {
  if (top_k <= 0 || H <= 0 || M <= 0) return cudaErrorInvalidValue;
  const bool al16 = ((reinterpret_cast<uintptr_t>(exp_out) |
                      reinterpret_cast<uintptr_t>(out) |
                      reinterpret_cast<uintptr_t>(shared_out)) & 15u) == 0;
  int threads = 256;
  if ((H & 7) == 0 && al16) {
    int H8 = H >> 3;
    dim3 blocks((H8 + threads - 1) / threads, M);
    generic_moe_reduce_weighted_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(exp_out),
        topk_weights,
        reinterpret_cast<uint4*>(out),
        top_k, H8,
        reinterpret_cast<const uint4*>(shared_out),
        shared_gate,
        topk_ids, ep_begin, ep_end);
    return cudaGetLastError();
  }
  dim3 blocks((H + threads - 1) / threads, M);
  generic_moe_reduce_weighted_bf16_kernel<<<blocks, threads, 0, stream>>>(
      exp_out, topk_weights, out, top_k, H, shared_out, shared_gate,
      topk_ids, ep_begin, ep_end);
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
    const int32_t* d_pos_opt,
    bool norm_1plus,
    int rotary_dim) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_qk_norm_rope_kv_write_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps, d_pos_opt, norm_1plus, rotary_dim);
  return cudaGetLastError();
}

cudaError_t init_generic_sdpa_scratch(
    int max_m,
    int max_hq,
    int max_head_dim,
    cudaStream_t /*stream*/) {
  if (max_m <= 0 || max_hq <= 0 || max_head_dim <= 0) return cudaErrorInvalidValue;
  return ensure_sdpa_scratch(max_m, max_hq, kSdpaMaxSplits, max_head_dim, /*allow_alloc=*/true);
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
    const int32_t* d_pos_opt,
    int max_seq_hint) {
  return dispatch_generic_sdpa<0>(
      q, k_cache, v_cache, nullptr, nullptr, out,
      M, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale, stream, d_pos_opt, max_seq_hint);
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
    const int32_t* d_pos_opt,
    bool norm_1plus,
    int rotary_dim) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(2 * D) * sizeof(float);
  generic_qk_norm_rope_kv_write_i8_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, k_scale, v_scale, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps, d_pos_opt, norm_1plus, rotary_dim);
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
    const int32_t* d_pos_opt,
    int max_seq_hint) {
  return dispatch_generic_sdpa<1>(
      q, k_cache, v_cache, k_scale, v_scale, out,
      M, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale, stream, d_pos_opt, max_seq_hint);
}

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
    const int32_t* d_pos_opt,
    bool norm_1plus,
    int rotary_dim,
    const float* k_key_mean,
    float* k_mu_accum) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (D != 64 && D != 128 && D != 256 && D != 512)) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 128 : 64;
  size_t smem = static_cast<size_t>(2 * D) * sizeof(float);
  generic_qk_norm_rope_kv_write_q4_kernel<<<grid, threads, smem, stream>>>(
      q_in, k_in, v_in, q_norm_bf16, q_norm_f32, k_norm_bf16, k_norm_f32, inv_freq,
      q_out, k_cache, v_cache, k_scale, v_scale, Hq, Hkv, D, start_pos, cache_cap, window_size,
      ring_mode, apply_v_norm, k_eq_v, eps, d_pos_opt, norm_1plus, rotary_dim,
      k_key_mean, k_mu_accum);
  return cudaGetLastError();
}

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
    const int32_t* d_pos_opt,
    int max_seq_hint,
    const float* k_key_mean,
    const float* inv_freq,
    int rotary_dim) {
  return dispatch_generic_sdpa<2>(
      q, k_cache, v_cache, k_scale, v_scale, out,
      M, Hq, Hkv, D, start_pos, cache_cap, window_size, ring_mode, scale, stream, d_pos_opt,
      max_seq_hint, k_key_mean, inv_freq, rotary_dim);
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

__global__ void generic_argmax_rows_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;
  const int chunk = ((V + 63) / 64 + 7) & ~7;
  const int start = b * chunk;
  const int end = min(V, start + chunk);

  float best_v = -INFINITY;
  int32_t best_i = 0;
  bool has_val = false;
  auto upd = [&](float v, int32_t idx) {
    if (!has_val || v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
      has_val = true;
    }
  };
  if (start < end) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
    const int aligned_end = aligned16 ? (end & ~7) : start;
    if (aligned16) {
      for (int i = start + tid * 8; i < aligned_end; i += 256 * 8) {
        uint4 u = *reinterpret_cast<const uint4*>(row + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f2 = __bfloat1622float2(b2[j]);
          upd(f2.x, i + 2 * j + 0);
          upd(f2.y, i + 2 * j + 1);
        }
      }
    }
    for (int i = aligned_end + tid; i < end; i += 256) {
      upd(__bfloat162float(row[i]), i);
    }
  }
  if (!has_val) { best_v = -INFINITY; best_i = 0x7fffffff; }

  const int lane = tid & 31;
  const int wid = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov; best_i = oi;
    }
  }
  __shared__ float w_val[8];
  __shared__ int32_t w_idx[8];
  if (lane == 0) {
    w_val[wid] = best_v;
    w_idx[wid] = best_i;
  }
  __syncthreads();
  if (wid == 0) {
    float gv = (lane < 8) ? w_val[lane] : -INFINITY;
    int32_t gi = (lane < 8) ? w_idx[lane] : 0x7fffffff;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, gv, off);
      int32_t oi = __shfl_down_sync(0xffffffffu, gi, off);
      if (ov > gv || (ov == gv && oi < gi)) {
        gv = ov; gi = oi;
      }
    }
    if (lane == 0) {
      part_val[static_cast<size_t>(m) * 64 + b] = gv;
      part_idx[static_cast<size_t>(m) * 64 + b] = gi;
    }
  }
}

__global__ void generic_argmax_rows_stage2_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_ids) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float bv = part_val[static_cast<size_t>(m) * 64 + tid];
  int32_t bi = part_idx[static_cast<size_t>(m) * 64 + tid];
  const int lane = tid & 31;
  const int wid = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov; bi = oi;
    }
  }
  __shared__ float w_val[2];
  __shared__ int32_t w_idx[2];
  if (lane == 0) {
    w_val[wid] = bv;
    w_idx[wid] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float gv = w_val[0];
    int32_t gi = w_idx[0];
    if (w_val[1] > gv || (w_val[1] == gv && w_idx[1] < gi)) {
      gi = w_idx[1];
    }
    out_ids[m] = (gi == 0x7fffffff) ? 0 : gi;
  }
}

namespace {
constexpr int kArgmaxMaxM = 16;
constexpr int kArgmaxBlocks = 64;
static float* g_argmax_val[16] = {};
static int32_t* g_argmax_idx[16] = {};

constexpr int kTopkMaxM = 16;
constexpr int kTopkBlocks = 32;
constexpr int kTopkMaxK = 32;
static float* g_topk_val[16] = {};
static int32_t* g_topk_idx[16] = {};
}  // namespace

cudaError_t generic_argmax_rows_bf16(
    const __nv_bfloat16* logits,
    int M,
    int vocab_size,
    int32_t* out_ids,
    cudaStream_t stream) {
  if (!logits || !out_ids || M <= 0 || vocab_size <= 0) return cudaErrorInvalidValue;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
  if (g_argmax_val[dev] == nullptr || g_argmax_idx[dev] == nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
      init_generic_smalln_scratch(dev, stream);
    }
  }
  if (M <= 16 && vocab_size >= 2048 && g_argmax_val[dev] != nullptr && g_argmax_idx[dev] != nullptr) {
    generic_argmax_rows_stage1_bf16_kernel<<<dim3(64, M), 256, 0, stream>>>(
        logits, vocab_size, g_argmax_val[dev], g_argmax_idx[dev]);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
    generic_argmax_rows_stage2_kernel<<<M, 64, 0, stream>>>(
        g_argmax_val[dev], g_argmax_idx[dev], out_ids);
    return cudaGetLastError();
  }
  for (int m = 0; m < M; ++m) {
    generic_argmax_bf16_kernel<<<1, 256, 0, stream>>>(
        logits + static_cast<size_t>(m) * vocab_size, vocab_size, out_ids + m);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
  }
  return cudaSuccess;
}

cudaError_t generic_argmax_bf16(
    const __nv_bfloat16* logits,
    int vocab_size,
    int32_t* out_id,
    cudaStream_t stream) {
  return generic_argmax_rows_bf16(logits, 1, vocab_size, out_id, stream);
}

cudaError_t generic_moe_router_topk_bf16(
    const __nv_bfloat16* router_logits,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    cudaStream_t stream,
    int32_t* host_topk_ids,
    float* host_topk_weights) {
  if (M <= 0 || E <= 0 || E > 1024 || top_k <= 0 || top_k > E) return cudaErrorInvalidValue;
  if (E <= 256 && (E & 31) == 0 && top_k <= 16 &&
      (reinterpret_cast<uintptr_t>(router_logits) & 15u) == 0) {
    int blocks = (M + 3) >> 2;
    generic_moe_router_topk_warp_bf16_kernel<<<blocks, 128, 0, stream>>>(
        router_logits, topk_ids, topk_weights, M, E, top_k, norm_topk_prob,
        host_topk_ids, host_topk_weights);
    return cudaGetLastError();
  }
  generic_moe_router_topk_bf16_kernel<<<M, 256, 0, stream>>>(
      router_logits, topk_ids, topk_weights, E, top_k, norm_topk_prob,
      host_topk_ids, host_topk_weights);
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

// ==================== Qwen4 Hybrid MoE Kernels ====================

__device__ __forceinline__ float qwen4_sigmoidf(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_siluf(float x) {
  return x * qwen4_sigmoidf(x);
}

__device__ __forceinline__ float qwen4_softplusf(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ void generic_group_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y,
    int total_dim,
    int group_size,
    int groups,
    float eps,
    bool norm_1plus) {
  int g = blockIdx.x;
  int m = blockIdx.y;
  if (g >= groups) return;
  size_t row_off = static_cast<size_t>(m) * total_dim + static_cast<size_t>(g) * group_size;
  int w_off = g * group_size;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < group_size; d += blockDim.x) {
    float v = __bfloat162float(x[row_off + d]);
    sq += v * v;
  }
  float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(group_size) + eps);
  for (int d = threadIdx.x; d < group_size; d += blockDim.x) {
    float v = __bfloat162float(x[row_off + d]) * inv_rms;
    if (w_bf16 != nullptr) {
      float w = __bfloat162float(w_bf16[w_off + d]);
      if (norm_1plus) w += 1.0f;
      v *= w;
    }
    y[row_off + d] = __float2bfloat16_rn(v);
  }
}

cudaError_t generic_group_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y,
    int M,
    int total_dim,
    int group_size,
    float eps,
    bool norm_1plus,
    cudaStream_t stream) {
  if (M <= 0 || total_dim <= 0 || group_size <= 0 || (total_dim % group_size) != 0) {
    return cudaErrorInvalidValue;
  }
  int groups = total_dim / group_size;
  dim3 grid(groups, M);
  int threads = (group_size >= 512) ? 256 : 128;
  generic_group_rmsnorm_bf16_kernel<<<grid, threads, 0, stream>>>(
      x, w_bf16, y, total_dim, group_size, groups, eps, norm_1plus);
  return cudaGetLastError();
}

__global__ void generic_hc_init_bf16_u4_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ x_hc,
    int64_t total_vec,
    int hc_count,
    int H8) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  int64_t hcH8 = static_cast<int64_t>(hc_count) * H8;
  int64_t m = idx / hcH8;
  int h8 = static_cast<int>(idx % H8);
  x_hc[idx] = x[m * H8 + h8];
}

__global__ void generic_hc_init_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ x_hc,
    int64_t total_elems,
    int hc_count,
    int H) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  int64_t hcH = static_cast<int64_t>(hc_count) * H;
  int64_t m = idx / hcH;
  int h = static_cast<int>(idx % H);
  x_hc[idx] = x[m * H + h];
}

cudaError_t generic_hc_init_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* x_hc,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream) {
  if (M <= 0 || hc_count <= 0 || H <= 0) return cudaErrorInvalidValue;
  bool al16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x_hc)) & 15u) == 0;
  int threads = 256;
  if ((H & 7) == 0 && al16) {
    int64_t total_vec = static_cast<int64_t>(M) * hc_count * (H >> 3);
    int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    generic_hc_init_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(x_hc), total_vec, hc_count, H >> 3);
    return cudaGetLastError();
  }
  int64_t total = static_cast<int64_t>(M) * hc_count * H;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  generic_hc_init_bf16_kernel<<<blocks, threads, 0, stream>>>(x, x_hc, total, hc_count, H);
  return cudaGetLastError();
}

__global__ void generic_hc_silu_div_bf16_u4_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ y,
    int64_t numel_vec,
    float inv_div) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) return;
  uint4 v = x[idx];
  __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(v2[i]);
    v2[i] = __floats2bfloat162_rn(qwen4_siluf(f.x * inv_div), qwen4_siluf(f.y * inv_div));
  }
  y[idx] = v;
}

__global__ void generic_hc_silu_div_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int64_t numel,
    float inv_div) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = __bfloat162float(x[idx]) * inv_div;
  y[idx] = __float2bfloat16_rn(qwen4_siluf(v));
}

cudaError_t generic_hc_silu_div_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int64_t numel,
    float div_val,
    cudaStream_t stream) {
  if (numel <= 0 || div_val == 0.0f) return cudaErrorInvalidValue;
  bool al16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0;
  int threads = 256;
  if ((numel & 7) == 0 && al16) {
    int64_t nvec = numel >> 3;
    int blocks = static_cast<int>((nvec + threads - 1) / threads);
    generic_hc_silu_div_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), nvec, 1.0f / div_val);
    return cudaGetLastError();
  }
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_hc_silu_div_bf16_kernel<<<blocks, threads, 0, stream>>>(x, y, numel, 1.0f / div_val);
  return cudaGetLastError();
}

__global__ void generic_hc_mix_reduce_bf16_u4_kernel(
    const uint4* __restrict__ mix_up,
    const uint4* __restrict__ h_norm,
    uint4* __restrict__ out,
    int64_t total_vec,
    int hc_count,
    int H8,
    float inv_hc) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  int64_t m = idx / H8;
  int h8 = static_cast<int>(idx - m * H8);
  size_t base = static_cast<size_t>(m) * hc_count * H8 + h8;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int c = 0; c < hc_count; ++c) {
    size_t off = base + static_cast<size_t>(c) * H8;
    uint4 mu = mix_up[off];
    uint4 hn = h_norm[off];
    const __nv_bfloat162* mu2 = reinterpret_cast<const __nv_bfloat162*>(&mu);
    const __nv_bfloat162* hn2 = reinterpret_cast<const __nv_bfloat162*>(&hn);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fm = __bfloat1622float2(mu2[i]);
      float2 fv = __bfloat1622float2(hn2[i]);
      acc[2 * i + 0] += qwen4_sigmoidf(fm.x) * fv.x;
      acc[2 * i + 1] += qwen4_sigmoidf(fm.y) * fv.y;
    }
  }
  uint4 o;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    o2[i] = __floats2bfloat162_rn(acc[2 * i + 0] * inv_hc, acc[2 * i + 1] * inv_hc);
  }
  out[idx] = o;
}

__global__ void generic_hc_mix_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ mix_up,
    const __nv_bfloat16* __restrict__ h_norm,
    __nv_bfloat16* __restrict__ out,
    int64_t total,
    int hc_count,
    int H,
    float inv_hc) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t m = idx / H;
  int h = static_cast<int>(idx - m * H);
  size_t base = static_cast<size_t>(m) * hc_count * H + h;
  float acc = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    size_t off = base + static_cast<size_t>(c) * H;
    float w = qwen4_sigmoidf(__bfloat162float(mix_up[off]));
    float v = __bfloat162float(h_norm[off]);
    acc += w * v;
  }
  out[idx] = __float2bfloat16_rn(acc * inv_hc);
}

cudaError_t generic_hc_mix_reduce_bf16(
    const __nv_bfloat16* mix_up,
    const __nv_bfloat16* h_norm,
    __nv_bfloat16* out,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream) {
  if (M <= 0 || hc_count <= 0 || H <= 0) return cudaErrorInvalidValue;
  bool al16 = ((reinterpret_cast<uintptr_t>(mix_up) | reinterpret_cast<uintptr_t>(h_norm) |
                reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
  int threads = 256;
  if ((H & 7) == 0 && al16) {
    int64_t total_vec = static_cast<int64_t>(M) * (H >> 3);
    int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    generic_hc_mix_reduce_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(mix_up), reinterpret_cast<const uint4*>(h_norm),
        reinterpret_cast<uint4*>(out), total_vec, hc_count, H >> 3, 1.0f / static_cast<float>(hc_count));
    return cudaGetLastError();
  }
  int64_t total = static_cast<int64_t>(M) * H;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  generic_hc_mix_reduce_bf16_kernel<<<blocks, threads, 0, stream>>>(
      mix_up, h_norm, out, total, hc_count, H, 1.0f / static_cast<float>(hc_count));
  return cudaGetLastError();
}

__global__ void generic_hc_inject_bf16_u4_kernel(
    uint4* __restrict__ x_hc,
    const uint4* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int64_t total_vec,
    int hc_count,
    int H8,
    float inv_hc) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  int64_t hcH8 = static_cast<int64_t>(hc_count) * H8;
  int64_t m = idx / hcH8;
  int rem = static_cast<int>(idx - m * hcH8);
  int c = rem / H8;
  int h8 = rem - c * H8;
  float w = 2.0f * qwen4_sigmoidf(__bfloat162float(inj_logits[m * hc_count + c]) * inv_hc);
  uint4 x = x_hc[idx];
  uint4 s = sub_out[m * H8 + h8];
  __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&x);
  const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&s);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fx = __bfloat1622float2(x2[i]);
    float2 fs = __bfloat1622float2(s2[i]);
    x2[i] = __floats2bfloat162_rn(fx.x + fs.x * w, fx.y + fs.y * w);
  }
  x_hc[idx] = x;
}

__global__ void generic_hc_inject_bf16_kernel(
    __nv_bfloat16* __restrict__ x_hc,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int64_t total,
    int hc_count,
    int H,
    float inv_hc) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t hcH = static_cast<int64_t>(hc_count) * H;
  int64_t m = idx / hcH;
  int rem = static_cast<int>(idx - m * hcH);
  int c = rem / H;
  int h = rem - c * H;
  float w = 2.0f * qwen4_sigmoidf(__bfloat162float(inj_logits[m * hc_count + c]) * inv_hc);
  float v = __bfloat162float(x_hc[idx]) + __bfloat162float(sub_out[m * H + h]) * w;
  x_hc[idx] = __float2bfloat16_rn(v);
}

cudaError_t generic_hc_inject_bf16(
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream) {
  if (M <= 0 || hc_count <= 0 || H <= 0) return cudaErrorInvalidValue;
  bool al16 = ((reinterpret_cast<uintptr_t>(x_hc) | reinterpret_cast<uintptr_t>(sub_out)) & 15u) == 0;
  int threads = 256;
  if ((H & 7) == 0 && al16) {
    int64_t total_vec = static_cast<int64_t>(M) * hc_count * (H >> 3);
    int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    generic_hc_inject_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<uint4*>(x_hc), reinterpret_cast<const uint4*>(sub_out),
        inj_logits, total_vec, hc_count, H >> 3, 1.0f / static_cast<float>(hc_count));
    return cudaGetLastError();
  }
  int64_t total = static_cast<int64_t>(M) * hc_count * H;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  generic_hc_inject_bf16_kernel<<<blocks, threads, 0, stream>>>(
      x_hc, sub_out, inj_logits, total, hc_count, H, 1.0f / static_cast<float>(hc_count));
  return cudaGetLastError();
}

// Pass 1: compute causal depthwise Conv1D output (reads old conv_state + x, never mutates conv_state).
__global__ void generic_causal_conv1d_eval_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ y,
    int M,
    int C,
    int K_conv,
    int dilation,
    int state_len,
    bool apply_silu) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (c >= C || m >= M) return;
  const __nv_bfloat16* wc = w + static_cast<size_t>(c) * K_conv;
  float acc = 0.0f;
  for (int k = 0; k < K_conv; ++k) {
    int hist_idx = m - (K_conv - 1 - k) * dilation;
    float xv = 0.0f;
    if (hist_idx >= 0) {
      xv = __bfloat162float(x[static_cast<size_t>(hist_idx) * C + c]);
    } else if (conv_state != nullptr) {
      int st_idx = state_len + hist_idx;
      if (st_idx >= 0 && st_idx < state_len) {
        xv = __bfloat162float(conv_state[static_cast<size_t>(st_idx) * C + c]);
      }
    }
    acc = fmaf(xv, __bfloat162float(wc[k]), acc);
  }
  if (apply_silu) acc = qwen4_siluf(acc);
  y[static_cast<size_t>(m) * C + c] = __float2bfloat16_rn(acc);
}

// Pass 2: update conv_state to hold the last state_len rows of [old_conv_state; x] (race-free per channel).
__global__ void generic_causal_conv1d_state_update_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    int M,
    int C,
    int state_len) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C || state_len <= 0) return;
  // Shifts left safely when M < state_len (oldest slots overwritten first).
  for (int s = 0; s < state_len; ++s) {
    int src_idx = s + M;  // in [0, state_len + M)
    __nv_bfloat16 val;
    if (src_idx < state_len) {
      val = conv_state[static_cast<size_t>(src_idx) * C + c];
    } else {
      val = x[static_cast<size_t>(src_idx - state_len) * C + c];
    }
    conv_state[static_cast<size_t>(s) * C + c] = val;
  }
}

// Tiled register-sliding causal depthwise Conv1D for K=4, dilation=1, (C % 8) == 0.
__global__ void generic_causal_conv1d_k4_u4_tiled_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ y,
    int M,
    int C,
    bool apply_silu) {
  constexpr int TILE_M = 32;
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int C8 = C >> 3;
  if (c8 >= C8) return;
  const int m0 = blockIdx.y * TILE_M;
  if (m0 >= M) return;
  const int m_end = min(M, m0 + TILE_M);
  const int c0 = c8 << 3;

  float w0[8], w1[8], w2[8], w3[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint2 wv = *reinterpret_cast<const uint2*>(w + static_cast<size_t>(c0 + j) * 4);
    const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 a = __bfloat1622float2(w2p[0]);
    float2 b = __bfloat1622float2(w2p[1]);
    w0[j] = a.x; w1[j] = a.y; w2[j] = b.x; w3[j] = b.y;
  }

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const uint4* s8 = reinterpret_cast<const uint4*>(conv_state);
  uint4* y8 = reinterpret_cast<uint4*>(y);
  auto load_row = [&](int row) -> uint4 {
    if (row >= 0) return x8[static_cast<size_t>(row) * C8 + c8];
    int st_idx = 3 + row;
    if (s8 != nullptr && st_idx >= 0 && st_idx < 3) {
      return s8[static_cast<size_t>(st_idx) * C8 + c8];
    }
    return make_uint4(0u, 0u, 0u, 0u);
  };

  auto unpack_u4 = [](uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      out[2 * i + 0] = f.x;
      out[2 * i + 1] = f.y;
    }
  };

  float r0[8], r1[8], r2[8], r3[8];
  unpack_u4(load_row(m0 - 3), r0);
  unpack_u4(load_row(m0 - 2), r1);
  unpack_u4(load_row(m0 - 1), r2);

  for (int m = m0; m < m_end; ++m) {
    unpack_u4(x8[static_cast<size_t>(m) * C8 + c8], r3);
    uint4 out_v;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int j0 = 2 * i, j1 = 2 * i + 1;
      float acc0 = fmaf(r0[j0], w0[j0], fmaf(r1[j0], w1[j0], fmaf(r2[j0], w2[j0], r3[j0] * w3[j0])));
      float acc1 = fmaf(r0[j1], w0[j1], fmaf(r1[j1], w1[j1], fmaf(r2[j1], w2[j1], r3[j1] * w3[j1])));
      if (apply_silu) {
        acc0 = qwen4_siluf(acc0);
        acc1 = qwen4_siluf(acc1);
      }
      o2[i] = __floats2bfloat162_rn(acc0, acc1);
    }
    y8[static_cast<size_t>(m) * C8 + c8] = out_v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      r0[j] = r1[j];
      r1[j] = r2[j];
      r2[j] = r3[j];
    }
  }
}

__global__ void generic_causal_conv1d_state_update_u4_kernel(
    const uint4* __restrict__ x8,
    uint4* __restrict__ st8,
    int M,
    int C8,
    int state_len) {
  int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= C8 || state_len <= 0) return;
  for (int s = 0; s < state_len; ++s) {
    int src_idx = s + M;
    uint4 val = (src_idx < state_len)
        ? st8[static_cast<size_t>(src_idx) * C8 + c8]
        : x8[static_cast<size_t>(src_idx - state_len) * C8 + c8];
    st8[static_cast<size_t>(s) * C8 + c8] = val;
  }
}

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
    bool update_state) {
  if (M <= 0 || C <= 0 || K_conv <= 0 || dilation <= 0) return cudaErrorInvalidValue;
  int state_len = (K_conv - 1) * dilation;
  const bool al16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                      reinterpret_cast<uintptr_t>(conv_state)) & 15u) == 0;
  const bool al8_w = (reinterpret_cast<uintptr_t>(w) & 7u) == 0;
  if (M >= 16 && K_conv == 4 && dilation == 1 && (C & 7) == 0 && al16 && al8_w) {
    int C8 = C >> 3;
    int threads = 128;
    int bx = (C8 + threads - 1) / threads;
    dim3 grid_t(bx, (M + 31) / 32);
    generic_causal_conv1d_k4_u4_tiled_kernel<<<grid_t, threads, 0, stream>>>(
        x, w, conv_state, y, M, C, apply_silu);
    if (update_state && conv_state != nullptr && state_len > 0) {
      generic_causal_conv1d_state_update_u4_kernel<<<bx, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(conv_state),
          M, C8, state_len);
    }
    return cudaGetLastError();
  }
  int threads = 256;
  int blocks_c = (C + threads - 1) / threads;
  dim3 grid_eval(blocks_c, M);
  generic_causal_conv1d_eval_kernel<<<grid_eval, threads, 0, stream>>>(
      x, w, conv_state, y, M, C, K_conv, dilation, state_len, apply_silu);
  if (update_state && conv_state != nullptr && state_len > 0) {
    if ((C & 7) == 0 && al16) {
      int C8 = C >> 3;
      generic_causal_conv1d_state_update_u4_kernel<<<(C8 + 127) / 128, 128, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(conv_state),
          M, C8, state_len);
    } else {
      generic_causal_conv1d_state_update_kernel<<<blocks_c, threads, 0, stream>>>(
          x, conv_state, M, C, state_len);
    }
  }
  return cudaGetLastError();
}

cudaError_t generic_causal_conv1d_state_update_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* conv_state,
    int M,
    int C,
    int state_len,
    cudaStream_t stream) {
  if (M <= 0 || C <= 0 || state_len < 0) return cudaErrorInvalidValue;
  if (conv_state == nullptr || state_len == 0) return cudaSuccess;
  int threads = 256;
  int blocks_c = (C + threads - 1) / threads;
  generic_causal_conv1d_state_update_kernel<<<blocks_c, threads, 0, stream>>>(
      x, conv_state, M, C, state_len);
  return cudaGetLastError();
}

// GatedDeltaNet exact FP32 recurrent rule.
// Grid: (n_v_heads, dv / 8), Block: dk threads (supports dk <= 256, multiple of 32).
__global__ void generic_gated_delta_rule_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ S_state,
    __nv_bfloat16* __restrict__ out,
    int M,
    int n_k_heads,
    int n_v_heads,
    int dk,
    int dv,
    int ab_stride,
    bool update_state) {
  const int hv = blockIdx.x;
  const int v0 = blockIdx.y * 8;
  const int hk = hv / (n_v_heads / n_k_heads);
  const int k = threadIdx.x;
  const int lane = k & 31;
  const int wid = k >> 5;
  const int nwarps = dk >> 5;
  const int key_dim = n_k_heads * dk;
  const int val_dim = n_v_heads * dv;
  const int qkv_stride = 2 * key_dim + val_dim;
  const float q_scale = rsqrtf(static_cast<float>(dk));
  const float A_exp = expf(A_log[hv]);
  const float dt_b = dt_bias[hv];

  // Load state tile S[hv, k, v0..v0+7] into registers once.
  float s[8];
  size_t s_base = (static_cast<size_t>(hv) * dk + k) * dv + v0;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    s[j] = S_state[s_base + j];
  }

  __shared__ float s_qk[2][8];      // warp sums for q_sq, k_sq
  __shared__ float s_red[8][8];     // [j][wid] reductions for kv_mem and y_t
  __shared__ float s_norm[2];       // [q_inv, k_inv]
  __shared__ float s_ab[2];         // [decay, beta]

  for (int t = 0; t < M; ++t) {
    const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * qkv_stride;
    float q_val = __bfloat162float(row[hk * dk + k]);
    float k_val = __bfloat162float(row[key_dim + hk * dk + k]);

    float qs = q_val * q_val;
    float ks = k_val * k_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      qs += __shfl_down_sync(0xffffffffu, qs, off);
      ks += __shfl_down_sync(0xffffffffu, ks, off);
    }
    if (lane == 0) {
      s_qk[0][wid] = qs;
      s_qk[1][wid] = ks;
    }
    __syncthreads();
    if (k == 0) {
      float qt = 0.0f, kt = 0.0f;
      for (int w = 0; w < nwarps; ++w) { qt += s_qk[0][w]; kt += s_qk[1][w]; }
      s_norm[0] = rsqrtf(qt + 1e-6f) * q_scale;
      s_norm[1] = rsqrtf(kt + 1e-6f);
      float g = -A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t) * ab_stride + hv]) + dt_b);
      s_ab[0] = expf(g);
      s_ab[1] = qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t) * ab_stride + hv]));
    }
    __syncthreads();

    q_val *= s_norm[0];
    k_val *= s_norm[1];
    float decay = s_ab[0];
    float beta = s_ab[1];

    float kv_part[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j] *= decay;
      float p = s[j] * k_val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        p += __shfl_down_sync(0xffffffffu, p, off);
      }
      kv_part[j] = p;
    }
    if (lane == 0) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) s_red[j][wid] = kv_part[j];
    }
    __syncthreads();

    float delta_j[8];
    if (k < 8) {
      float mem = 0.0f;
      for (int w = 0; w < nwarps; ++w) mem += s_red[k][w];
      float vt = __bfloat162float(row[2 * key_dim + hv * dv + v0 + k]);
      s_red[k][0] = (vt - mem) * beta;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      delta_j[j] = s_red[j][0];
      s[j] = fmaf(k_val, delta_j[j], s[j]);
    }

    float y_part[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float p = s[j] * q_val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        p += __shfl_down_sync(0xffffffffu, p, off);
      }
      y_part[j] = p;
    }
    if (lane == 0) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) s_red[j][wid] = y_part[j];
    }
    __syncthreads();
    if (out != nullptr && k < 8) {
      float yt = 0.0f;
      for (int w = 0; w < nwarps; ++w) yt += s_red[k][w];
      out[(static_cast<size_t>(t) * n_v_heads + hv) * dv + v0 + k] = __float2bfloat16_rn(yt);
    }
    __syncthreads();
  }

  // Write updated state back once.
  if (update_state) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      S_state[s_base + j] = s[j];
    }
  }
}

// ==================== Chunked WY GatedDeltaNet Prefill (C=64, dk=dv=128, BF16-MMA) ====================
__global__ void gdn_chunk_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ q_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ k_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ W_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ U_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ P_buf,     // [n_v_heads, n_chunks, 64, 64]
    float* __restrict__ gc_buf,            // [n_v_heads, M_sub]
    int M_sub,
    int n_k_heads,
    int n_v_heads,
    int n_chunks,
    int ab_stride) {
  constexpr int D = 128;
  constexpr int C = 64;
  const int hv = blockIdx.x;
  const int chunk_id = blockIdx.y;
  const int t0 = chunk_id * C;
  const int L = min(C, M_sub - t0);
  if (L <= 0) return;

  const int hk = hv / (n_v_heads / n_k_heads);
  const int k = threadIdx.x;  // 0..127
  const int lane = k & 31;
  const int wid = k >> 5;     // 0..3
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int key_dim = n_k_heads * D;
  const int val_dim = n_v_heads * D;
  const int qkv_stride = 2 * key_dim + val_dim;
  const float q_scale = rsqrtf(static_cast<float>(D));
  const float A_exp = expf(A_log[hv]);
  const float dt_b = dt_bias[hv];

  __shared__ __align__(16) union {
    __nv_bfloat16 sK[64][136];  // 17,408 B
    float sTmp[32][33];         //  4,224 B (used only in Pass 3)
  } u_wk;
  __shared__ __align__(16) float sA[64][65];           // 16,640 B
  __shared__ float s_gc_l2[64];                        // 256 B
  __shared__ float s_beta[64];                         // 256 B

  // Pass 1: warp 0 parallel prefix sum for cumulative log-decay + beta.
  const size_t hv_sub = static_cast<size_t>(hv) * M_sub;
  if (wid == 0) {
    float gi0 = (lane < L)
        ? (-A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t0 + lane) * ab_stride + hv]) + dt_b))
        : 0.0f;
    float bi0 = (lane < L)
        ? qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t0 + lane) * ab_stride + hv]))
        : 0.0f;
    float g0 = gi0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float u = __shfl_up_sync(0xffffffffu, g0, off);
      if (lane >= off) g0 += u;
    }
    if (lane < L) {
      s_gc_l2[lane] = g0 * kLog2e;
      s_beta[lane] = bi0;
      gc_buf[hv_sub + t0 + lane] = g0;
    }
    float base_hi = __shfl_sync(0xffffffffu, g0, 31);
    int i1 = lane + 32;
    float gi1 = (i1 < L)
        ? (-A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t0 + i1) * ab_stride + hv]) + dt_b))
        : 0.0f;
    float bi1 = (i1 < L)
        ? qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t0 + i1) * ab_stride + hv]))
        : 0.0f;
    float g1 = gi1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float u = __shfl_up_sync(0xffffffffu, g1, off);
      if (lane >= off) g1 += u;
    }
    g1 += base_hi;
    if (i1 < L) {
      s_gc_l2[i1] = g1 * kLog2e;
      s_beta[i1] = bi1;
      gc_buf[hv_sub + t0 + i1] = g1;
    }
  }
  // All 128 threads normalize rows i = row_grp; i < C; i += 8 in parallel with vectorized uint4 loads/stores.
  {
    const int row_grp = k >> 4;   // 0..7
    const int lane16 = k & 15;    // 0..15
    const int col8 = lane16 << 3; // 0, 8, ..., 120
    const unsigned hw_mask = (k & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    for (int i = row_grp; i < C; i += 8) {
      if (i < L) {
        const int t = t0 + i;
        const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * qkv_stride;
        uint4 qv4 = *reinterpret_cast<const uint4*>(row + hk * D + col8);
        uint4 kv4 = *reinterpret_cast<const uint4*>(row + key_dim + hk * D + col8);
        const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
        float2 qf[4], kf[4];
        float qs = 0.0f, ks = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          qf[u] = __bfloat1622float2(qb2[u]);
          kf[u] = __bfloat1622float2(kb2[u]);
          qs = fmaf(qf[u].x, qf[u].x, qs);
          qs = fmaf(qf[u].y, qf[u].y, qs);
          ks = fmaf(kf[u].x, kf[u].x, ks);
          ks = fmaf(kf[u].y, kf[u].y, ks);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          qs += __shfl_xor_sync(hw_mask, qs, off);
          ks += __shfl_xor_sync(hw_mask, ks, off);
        }
        float q_inv = rsqrtf(qs + 1e-6f) * q_scale;
        float k_inv = rsqrtf(ks + 1e-6f);
        __nv_bfloat162 qo2[4], ko2[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          qo2[u] = __floats2bfloat162_rn(qf[u].x * q_inv, qf[u].y * q_inv);
          ko2[u] = __floats2bfloat162_rn(kf[u].x * k_inv, kf[u].y * k_inv);
        }
        size_t base_off = (hv_sub + t) * D + col8;
        uint4 qo4 = *reinterpret_cast<const uint4*>(qo2);
        uint4 ko4 = *reinterpret_cast<const uint4*>(ko2);
        *reinterpret_cast<uint4*>(q_buf + base_off) = qo4;
        *reinterpret_cast<uint4*>(k_buf + base_off) = ko4;
        *reinterpret_cast<uint4*>(&u_wk.sK[i][col8]) = ko4;
      } else {
        *reinterpret_cast<uint4*>(&u_wk.sK[i][col8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  // Pass 2: BF16-MMA K @ K^T -> strictly-lower sA, and Q @ K^T -> causal P_chunk.
  const int m_base = wid * 16;
  const int r0 = m_base + group;
  const int r1 = r0 + 8;
  const int ar0 = (tile_id & 1) * 8 + rn;
  const int ac0 = (tile_id >> 1) * 8;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;

  // 2a: K @ K^T -> sA (strictly lower triangle).
  {
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a0, a1, a2, a3;
      g_ldm_x4(a0, a1, a2, a3, &u_wk.sK[m_base + ar0][ks * 16 + ac0]);
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        uint32_t b0, b1, b2, b3;
        g_ldm_x4(b0, b1, b2, b3, &u_wk.sK[nb * 16 + kr0][ks * 16 + kc0]);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 0][0], s_acc[nb * 2 + 0][1],
                            s_acc[nb * 2 + 0][2], s_acc[nb * 2 + 0][3], a0, a1, a2, a3, b0, b1);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 1][0], s_acc[nb * 2 + 1][1],
                            s_acc[nb * 2 + 1][2], s_acc[nb * 2 + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    float g0 = (r0 < L) ? s_gc_l2[r0] : 0.0f;
    float g1 = (r1 < L) ? s_gc_l2[r1] : 0.0f;
    float b0 = (r0 < L) ? s_beta[r0] : 0.0f;
    float b1 = (r1 < L) ? s_beta[r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c0 = nt * 8 + tid * 2;
      int c1 = c0 + 1;
      float gc0 = (c0 < L) ? s_gc_l2[c0] : 0.0f;
      float gc1 = (c1 < L) ? s_gc_l2[c1] : 0.0f;
      sA[r0][c0] = (r0 < L && c0 < r0) ? (b0 * exp2f(g0 - gc0) * s_acc[nt][0]) : 0.0f;
      sA[r0][c1] = (r0 < L && c1 < r0) ? (b0 * exp2f(g0 - gc1) * s_acc[nt][1]) : 0.0f;
      sA[r1][c0] = (r1 < L && c0 < r1) ? (b1 * exp2f(g1 - gc0) * s_acc[nt][2]) : 0.0f;
      sA[r1][c1] = (r1 < L && c1 < r1) ? (b1 * exp2f(g1 - gc1) * s_acc[nt][3]) : 0.0f;
    }
  }

  // 2b: Q @ K^T -> P_chunk (lower triangular including diagonal, upper zeroed for MMA).
  __nv_bfloat16* P_chunk = P_buf + ((static_cast<size_t>(hv) * n_chunks + chunk_id) * C) * C;
  {
    const __nv_bfloat16* q0_ptr = (r0 < L) ? (q_buf + (hv_sub + t0 + r0) * D) : nullptr;
    const __nv_bfloat16* q1_ptr = (r1 < L) ? (q_buf + (hv_sub + t0 + r1) * D) : nullptr;
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int col = ks * 16 + tid * 2;
      uint32_t a0 = q0_ptr ? *reinterpret_cast<const uint32_t*>(q0_ptr + col) : 0u;
      uint32_t a1 = q1_ptr ? *reinterpret_cast<const uint32_t*>(q1_ptr + col) : 0u;
      uint32_t a2 = q0_ptr ? *reinterpret_cast<const uint32_t*>(q0_ptr + col + 8) : 0u;
      uint32_t a3 = q1_ptr ? *reinterpret_cast<const uint32_t*>(q1_ptr + col + 8) : 0u;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        uint32_t b0, b1, b2, b3;
        g_ldm_x4(b0, b1, b2, b3, &u_wk.sK[nb * 16 + kr0][ks * 16 + kc0]);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 0][0], s_acc[nb * 2 + 0][1],
                            s_acc[nb * 2 + 0][2], s_acc[nb * 2 + 0][3], a0, a1, a2, a3, b0, b1);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 1][0], s_acc[nb * 2 + 1][1],
                            s_acc[nb * 2 + 1][2], s_acc[nb * 2 + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    float g0 = (r0 < L) ? s_gc_l2[r0] : 0.0f;
    float g1 = (r1 < L) ? s_gc_l2[r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c0 = nt * 8 + tid * 2;
      int c1 = c0 + 1;
      float gc0 = (c0 < L) ? s_gc_l2[c0] : 0.0f;
      float gc1 = (c1 < L) ? s_gc_l2[c1] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(P_chunk + r0 * C + c0) = __floats2bfloat162_rn(
          (r0 < L && c0 <= r0) ? (exp2f(g0 - gc0) * s_acc[nt][0]) : 0.0f,
          (r0 < L && c1 <= r0) ? (exp2f(g0 - gc1) * s_acc[nt][1]) : 0.0f);
      *reinterpret_cast<__nv_bfloat162*>(P_chunk + r1 * C + c0) = __floats2bfloat162_rn(
          (r1 < L && c0 <= r1) ? (exp2f(g1 - gc0) * s_acc[nt][2]) : 0.0f,
          (r1 < L && c1 <= r1) ? (exp2f(g1 - gc1) * s_acc[nt][3]) : 0.0f);
    }
  }
  __syncthreads();

  // Pass 3: exact FP32 block-triangular inversion T = (I + A)^{-1} in-place on strictly-lower sA
  // (5 block barriers total vs 63 sequential row barriers).
  {
    // Stage 1: 4 warps invert their 16x16 diagonal blocks in parallel.
    const int b = wid * 16;
    for (int i = 1; i < 16; ++i) {
      if (lane < i) {
        float sum = sA[b + i][b + lane];
        for (int m = lane + 1; m < i; ++m) {
          sum = fmaf(sA[b + i][b + m], sA[b + m][b + lane], sum);
        }
        sA[b + i][b + lane] = -sum;
      }
      __syncwarp();
    }
    if (lane < 16) sA[b + lane][b + lane] = (b + lane < L) ? 1.0f : 0.0f;
    __syncthreads();

    // Stage 2: merge (0,1) and (2,3) 16x16 blocks -> 32x32 diagonal blocks.
    #pragma unroll
    for (int idx = k; idx < 512; idx += 128) {
      int pair = idx >> 8;
      int r = (idx >> 4) & 15;
      int c = idx & 15;
      int b0 = pair * 32;
      int b1 = b0 + 16;
      float sum = 0.0f;
      for (int m = c; m < 16; ++m) sum = fmaf(sA[b1 + r][b0 + m], sA[b0 + m][b0 + c], sum);
      u_wk.sTmp[pair * 16 + r][c] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int idx = k; idx < 512; idx += 128) {
      int pair = idx >> 8;
      int r = (idx >> 4) & 15;
      int c = idx & 15;
      int b0 = pair * 32;
      int b1 = b0 + 16;
      float sum = 0.0f;
      for (int m = 0; m <= r; ++m) sum = fmaf(sA[b1 + r][b1 + m], u_wk.sTmp[pair * 16 + m][c], sum);
      sA[b1 + r][b0 + c] = -sum;
    }
    __syncthreads();

    // Stage 3: merge top & bottom 32x32 blocks -> full 64x64 lower triangular inverse.
    #pragma unroll
    for (int idx = k; idx < 1024; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      float sum = 0.0f;
      for (int m = c; m < 32; ++m) sum = fmaf(sA[32 + r][m], sA[m][c], sum);
      u_wk.sTmp[r][c] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int idx = k; idx < 1024; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      float sum = 0.0f;
      for (int m = 0; m <= r; ++m) sum = fmaf(sA[32 + r][32 + m], u_wk.sTmp[m][c], sum);
      sA[32 + r][c] = -sum;
    }
    __syncthreads();
  }

  // Pass 4: BF16-MMA W = T @ (beta * exp(g_cum) * K) and U = T @ (beta * V).
  uint32_t a_t[4][4];
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    int col = ks * 16 + tid * 2;
    a_t[ks][0] = g_pack_bf16x2_f(sA[r0][col], sA[r0][col + 1]);
    a_t[ks][1] = g_pack_bf16x2_f(sA[r1][col], sA[r1][col + 1]);
    a_t[ks][2] = g_pack_bf16x2_f(sA[r0][col + 8], sA[r0][col + 9]);
    a_t[ks][3] = g_pack_bf16x2_f(sA[r1][col + 8], sA[r1][col + 9]);
  }
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  // 4a: W (vectorized uint4 loads, head-major scratch, exp2f)
  #pragma unroll
  for (int idx = k; idx < 1024; idx += 128) {
    int j = idx >> 4;
    int col8 = (idx & 15) << 3;
    if (j < L) {
      float bw = s_beta[j] * exp2f(s_gc_l2[j]);
      uint4 kv = *reinterpret_cast<const uint4*>(k_buf + (hv_sub + t0 + j) * D + col8);
      __nv_bfloat162* k2 = reinterpret_cast<__nv_bfloat162*>(&kv);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 fk = __bfloat1622float2(k2[u]);
        k2[u] = __floats2bfloat162_rn(bw * fk.x, bw * fk.y);
      }
      *reinterpret_cast<uint4*>(&u_wk.sK[j][col8]) = kv;
    } else {
      *reinterpret_cast<uint4*>(&u_wk.sK[j][col8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int dh = 0; dh < 8; ++dh) {
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &u_wk.sK[ks * 16 + vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(c00, c01, c02, c03, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v0, v1);
      g_mma_bf16_m16n8k16(c10, c11, c12, c13, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v2, v3);
    }
    int col0 = dh * 16 + tid * 2;
    if (r0 < L) {
      __nv_bfloat16* dst = W_buf + (hv_sub + t0 + r0) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c00, c01);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c10, c11);
    }
    if (r1 < L) {
      __nv_bfloat16* dst = W_buf + (hv_sub + t0 + r1) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c02, c03);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c12, c13);
    }
  }
  __syncthreads();

  // 4b: U (vectorized uint4 loads, head-major scratch)
  #pragma unroll
  for (int idx = k; idx < 1024; idx += 128) {
    int j = idx >> 4;
    int col8 = (idx & 15) << 3;
    if (j < L) {
      float bv = s_beta[j];
      const __nv_bfloat16* row = qkv + static_cast<size_t>(t0 + j) * qkv_stride + 2 * key_dim + hv * D;
      uint4 vv = *reinterpret_cast<const uint4*>(row + col8);
      __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&vv);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 fv = __bfloat1622float2(v2[u]);
        v2[u] = __floats2bfloat162_rn(bv * fv.x, bv * fv.y);
      }
      *reinterpret_cast<uint4*>(&u_wk.sK[j][col8]) = vv;
    } else {
      *reinterpret_cast<uint4*>(&u_wk.sK[j][col8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();
  #pragma unroll
  for (int dh = 0; dh < 8; ++dh) {
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &u_wk.sK[ks * 16 + vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(c00, c01, c02, c03, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v0, v1);
      g_mma_bf16_m16n8k16(c10, c11, c12, c13, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v2, v3);
    }
    int col0 = dh * 16 + tid * 2;
    if (r0 < L) {
      __nv_bfloat16* dst = U_buf + (hv_sub + t0 + r0) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c00, c01);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c10, c11);
    }
    if (r1 < L) {
      __nv_bfloat16* dst = U_buf + (hv_sub + t0 + r1) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c02, c03);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c12, c13);
    }
  }
}

// Fast WY prep kernel: keeps sK resident across Pass 3 (sTmp separated),
// stages Q in u_a.sQ for smem g_ldm_x4 P_chunk MMA, scales sK in-place while
// loading V into u_a.sV, and runs W/U MMAs back-to-back. (39.5 KB static smem)
__global__ void gdn_chunk_wy_prep_fast_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ q_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ k_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ W_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ U_buf,     // [n_v_heads, M_sub, 128]
    __nv_bfloat16* __restrict__ P_buf,     // [n_v_heads, n_chunks, 64, 64]
    float* __restrict__ gc_buf,            // [n_v_heads, M_sub]
    int M_sub,
    int n_k_heads,
    int n_v_heads,
    int n_chunks,
    int ab_stride) {
  constexpr int D = 128;
  constexpr int C = 64;
  const int hv = blockIdx.x;
  const int chunk_id = blockIdx.y;
  const int t0 = chunk_id * C;
  const int L = min(C, M_sub - t0);
  if (L <= 0) return;

  const int hk = hv / (n_v_heads / n_k_heads);
  const int k = threadIdx.x;  // 0..127
  const int lane = k & 31;
  const int wid = k >> 5;     // 0..3
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int key_dim = n_k_heads * D;
  const int val_dim = n_v_heads * D;
  const int qkv_stride = 2 * key_dim + val_dim;
  const float q_scale = rsqrtf(static_cast<float>(D));
  const float A_exp = expf(A_log[hv]);
  const float dt_b = dt_bias[hv];

  __shared__ __align__(16) __nv_bfloat16 sK[64][136];  // 17,408 B
  __shared__ __align__(16) union {
    __nv_bfloat16 sQ[64][136];  // 17,408 B (Pass 1 -> 2b)
    float sA[64][65];           // 16,640 B (Pass 2a -> 3)
    __nv_bfloat16 sV[64][136];  // 17,408 B (Pass 4)
  } u_a;
  __shared__ __align__(16) float sTmp[32][33];         //  4,224 B (Pass 3)
  __shared__ float s_gc_l2[64];                        //    256 B
  __shared__ float s_beta[64];                         //    256 B

  const size_t hv_sub = static_cast<size_t>(hv) * M_sub;
  // Pass 1: warp 0 prefix sum for cumulative log-decay + beta.
  if (wid == 0) {
    float gi0 = (lane < L)
        ? (-A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t0 + lane) * ab_stride + hv]) + dt_b))
        : 0.0f;
    float bi0 = (lane < L)
        ? qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t0 + lane) * ab_stride + hv]))
        : 0.0f;
    float g0 = gi0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float u = __shfl_up_sync(0xffffffffu, g0, off);
      if (lane >= off) g0 += u;
    }
    if (lane < L) {
      s_gc_l2[lane] = g0 * kLog2e;
      s_beta[lane] = bi0;
      gc_buf[hv_sub + t0 + lane] = g0;
    }
    float base_hi = __shfl_sync(0xffffffffu, g0, 31);
    int i1 = lane + 32;
    float gi1 = (i1 < L)
        ? (-A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t0 + i1) * ab_stride + hv]) + dt_b))
        : 0.0f;
    float bi1 = (i1 < L)
        ? qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t0 + i1) * ab_stride + hv]))
        : 0.0f;
    float g1 = gi1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float u = __shfl_up_sync(0xffffffffu, g1, off);
      if (lane >= off) g1 += u;
    }
    g1 += base_hi;
    if (i1 < L) {
      s_gc_l2[i1] = g1 * kLog2e;
      s_beta[i1] = bi1;
      gc_buf[hv_sub + t0 + i1] = g1;
    }
  }
  // Normalize Q/K into global buffers AND smem u_a.sQ / sK.
  {
    const int row_grp = k >> 4;   // 0..7
    const int lane16 = k & 15;    // 0..15
    const int col8 = lane16 << 3; // 0, 8, ..., 120
    const unsigned hw_mask = (k & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    for (int i = row_grp; i < C; i += 8) {
      if (i < L) {
        const int t = t0 + i;
        const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * qkv_stride;
        uint4 qv4 = *reinterpret_cast<const uint4*>(row + hk * D + col8);
        uint4 kv4 = *reinterpret_cast<const uint4*>(row + key_dim + hk * D + col8);
        const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
        float2 qf[4], kf[4];
        float qs = 0.0f, ks = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          qf[u] = __bfloat1622float2(qb2[u]);
          kf[u] = __bfloat1622float2(kb2[u]);
          qs = fmaf(qf[u].x, qf[u].x, qs);
          qs = fmaf(qf[u].y, qf[u].y, qs);
          ks = fmaf(kf[u].x, kf[u].x, ks);
          ks = fmaf(kf[u].y, kf[u].y, ks);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          qs += __shfl_xor_sync(hw_mask, qs, off);
          ks += __shfl_xor_sync(hw_mask, ks, off);
        }
        float q_inv = rsqrtf(qs + 1e-6f) * q_scale;
        float k_inv = rsqrtf(ks + 1e-6f);
        __nv_bfloat162 qo2[4], ko2[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          qo2[u] = __floats2bfloat162_rn(qf[u].x * q_inv, qf[u].y * q_inv);
          ko2[u] = __floats2bfloat162_rn(kf[u].x * k_inv, kf[u].y * k_inv);
        }
        size_t base_off = (hv_sub + t) * D + col8;
        uint4 qo4 = *reinterpret_cast<const uint4*>(qo2);
        uint4 ko4 = *reinterpret_cast<const uint4*>(ko2);
        *reinterpret_cast<uint4*>(q_buf + base_off) = qo4;
        *reinterpret_cast<uint4*>(k_buf + base_off) = ko4;
        *reinterpret_cast<uint4*>(&u_a.sQ[i][col8]) = qo4;
        *reinterpret_cast<uint4*>(&sK[i][col8]) = ko4;
      } else {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_a.sQ[i][col8]) = z4;
        *reinterpret_cast<uint4*>(&sK[i][col8]) = z4;
      }
    }
  }
  __syncthreads();

  const int m_base = wid * 16;
  const int r0 = m_base + group;
  const int r1 = r0 + 8;
  const int ar0 = (tile_id & 1) * 8 + rn;
  const int ac0 = (tile_id >> 1) * 8;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;

  // Pass 2b FIRST: Q @ K^T -> P_chunk (both Q and K from smem via g_ldm_x4!).
  __nv_bfloat16* P_chunk = P_buf + ((static_cast<size_t>(hv) * n_chunks + chunk_id) * C) * C;
  {
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a0, a1, a2, a3;
      g_ldm_x4(a0, a1, a2, a3, &u_a.sQ[m_base + ar0][ks * 16 + ac0]);
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        uint32_t b0, b1, b2, b3;
        g_ldm_x4(b0, b1, b2, b3, &sK[nb * 16 + kr0][ks * 16 + kc0]);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 0][0], s_acc[nb * 2 + 0][1],
                            s_acc[nb * 2 + 0][2], s_acc[nb * 2 + 0][3], a0, a1, a2, a3, b0, b1);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 1][0], s_acc[nb * 2 + 1][1],
                            s_acc[nb * 2 + 1][2], s_acc[nb * 2 + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    float g0 = (r0 < L) ? s_gc_l2[r0] : 0.0f;
    float g1 = (r1 < L) ? s_gc_l2[r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c0 = nt * 8 + tid * 2;
      int c1 = c0 + 1;
      float gc0 = (c0 < L) ? s_gc_l2[c0] : 0.0f;
      float gc1 = (c1 < L) ? s_gc_l2[c1] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(P_chunk + r0 * C + c0) = __floats2bfloat162_rn(
          (r0 < L && c0 <= r0) ? (exp2f(g0 - gc0) * s_acc[nt][0]) : 0.0f,
          (r0 < L && c1 <= r0) ? (exp2f(g0 - gc1) * s_acc[nt][1]) : 0.0f);
      *reinterpret_cast<__nv_bfloat162*>(P_chunk + r1 * C + c0) = __floats2bfloat162_rn(
          (r1 < L && c0 <= r1) ? (exp2f(g1 - gc0) * s_acc[nt][2]) : 0.0f,
          (r1 < L && c1 <= r1) ? (exp2f(g1 - gc1) * s_acc[nt][3]) : 0.0f);
    }
  }
  __syncthreads();

  // Pass 2a SECOND: K @ K^T -> u_a.sA (strictly lower triangle).
  {
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a0, a1, a2, a3;
      g_ldm_x4(a0, a1, a2, a3, &sK[m_base + ar0][ks * 16 + ac0]);
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        uint32_t b0, b1, b2, b3;
        g_ldm_x4(b0, b1, b2, b3, &sK[nb * 16 + kr0][ks * 16 + kc0]);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 0][0], s_acc[nb * 2 + 0][1],
                            s_acc[nb * 2 + 0][2], s_acc[nb * 2 + 0][3], a0, a1, a2, a3, b0, b1);
        g_mma_bf16_m16n8k16(s_acc[nb * 2 + 1][0], s_acc[nb * 2 + 1][1],
                            s_acc[nb * 2 + 1][2], s_acc[nb * 2 + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    float g0 = (r0 < L) ? s_gc_l2[r0] : 0.0f;
    float g1 = (r1 < L) ? s_gc_l2[r1] : 0.0f;
    float b0 = (r0 < L) ? s_beta[r0] : 0.0f;
    float b1 = (r1 < L) ? s_beta[r1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c0 = nt * 8 + tid * 2;
      int c1 = c0 + 1;
      float gc0 = (c0 < L) ? s_gc_l2[c0] : 0.0f;
      float gc1 = (c1 < L) ? s_gc_l2[c1] : 0.0f;
      u_a.sA[r0][c0] = (r0 < L && c0 < r0) ? (b0 * exp2f(g0 - gc0) * s_acc[nt][0]) : 0.0f;
      u_a.sA[r0][c1] = (r0 < L && c1 < r0) ? (b0 * exp2f(g0 - gc1) * s_acc[nt][1]) : 0.0f;
      u_a.sA[r1][c0] = (r1 < L && c0 < r1) ? (b1 * exp2f(g1 - gc0) * s_acc[nt][2]) : 0.0f;
      u_a.sA[r1][c1] = (r1 < L && c1 < r1) ? (b1 * exp2f(g1 - gc1) * s_acc[nt][3]) : 0.0f;
    }
  }
  __syncthreads();

  // Pass 3: exact FP32 block-triangular inversion T = (I + A)^{-1} in u_a.sA using sTmp (sK untouched!).
  {
    const int b = wid * 16;
    for (int i = 1; i < 16; ++i) {
      if (lane < i) {
        float sum = u_a.sA[b + i][b + lane];
        for (int m = lane + 1; m < i; ++m) {
          sum = fmaf(u_a.sA[b + i][b + m], u_a.sA[b + m][b + lane], sum);
        }
        u_a.sA[b + i][b + lane] = -sum;
      }
      __syncwarp();
    }
    if (lane < 16) u_a.sA[b + lane][b + lane] = (b + lane < L) ? 1.0f : 0.0f;
    __syncthreads();

    #pragma unroll
    for (int idx = k; idx < 512; idx += 128) {
      int pair = idx >> 8;
      int r = (idx >> 4) & 15;
      int c = idx & 15;
      int b0 = pair * 32;
      int b1 = b0 + 16;
      float sum = 0.0f;
      for (int m = c; m < 16; ++m) sum = fmaf(u_a.sA[b1 + r][b0 + m], u_a.sA[b0 + m][b0 + c], sum);
      sTmp[pair * 16 + r][c] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int idx = k; idx < 512; idx += 128) {
      int pair = idx >> 8;
      int r = (idx >> 4) & 15;
      int c = idx & 15;
      int b0 = pair * 32;
      int b1 = b0 + 16;
      float sum = 0.0f;
      for (int m = 0; m <= r; ++m) sum = fmaf(u_a.sA[b1 + r][b1 + m], sTmp[pair * 16 + m][c], sum);
      u_a.sA[b1 + r][b0 + c] = -sum;
    }
    __syncthreads();

    #pragma unroll
    for (int idx = k; idx < 1024; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      float sum = 0.0f;
      for (int m = c; m < 32; ++m) sum = fmaf(u_a.sA[32 + r][m], u_a.sA[m][c], sum);
      sTmp[r][c] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int idx = k; idx < 1024; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      float sum = 0.0f;
      for (int m = 0; m <= r; ++m) sum = fmaf(u_a.sA[32 + r][32 + m], sTmp[m][c], sum);
      u_a.sA[32 + r][c] = -sum;
    }
    __syncthreads();
  }

  // Pass 4: hoist T into registers, then scale sK in-place + load V into u_a.sV in ONE loop!
  uint32_t a_t[4][4];
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    int col = ks * 16 + tid * 2;
    a_t[ks][0] = g_pack_bf16x2_f(u_a.sA[r0][col], u_a.sA[r0][col + 1]);
    a_t[ks][1] = g_pack_bf16x2_f(u_a.sA[r1][col], u_a.sA[r1][col + 1]);
    a_t[ks][2] = g_pack_bf16x2_f(u_a.sA[r0][col + 8], u_a.sA[r0][col + 9]);
    a_t[ks][3] = g_pack_bf16x2_f(u_a.sA[r1][col + 8], u_a.sA[r1][col + 9]);
  }
  __syncthreads();

  #pragma unroll
  for (int idx = k; idx < 1024; idx += 128) {
    int j = idx >> 4;
    int col8 = (idx & 15) << 3;
    if (j < L) {
      float bv = s_beta[j];
      float bw = bv * exp2f(s_gc_l2[j]);
      uint4 kv = *reinterpret_cast<const uint4*>(&sK[j][col8]);
      const __nv_bfloat16* vrow = qkv + static_cast<size_t>(t0 + j) * qkv_stride + 2 * key_dim + hv * D;
      uint4 vv = *reinterpret_cast<const uint4*>(vrow + col8);
      __nv_bfloat162* k2 = reinterpret_cast<__nv_bfloat162*>(&kv);
      __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&vv);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 fk = __bfloat1622float2(k2[u]);
        float2 fv = __bfloat1622float2(v2[u]);
        k2[u] = __floats2bfloat162_rn(bw * fk.x, bw * fk.y);
        v2[u] = __floats2bfloat162_rn(bv * fv.x, bv * fv.y);
      }
      *reinterpret_cast<uint4*>(&sK[j][col8]) = kv;
      *reinterpret_cast<uint4*>(&u_a.sV[j][col8]) = vv;
    } else {
      *reinterpret_cast<uint4*>(&u_a.sV[j][col8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  // 4a & 4b back-to-back with ZERO intervening barrier!
  #pragma unroll
  for (int dh = 0; dh < 8; ++dh) {
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &sK[ks * 16 + vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(c00, c01, c02, c03, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v0, v1);
      g_mma_bf16_m16n8k16(c10, c11, c12, c13, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v2, v3);
    }
    int col0 = dh * 16 + tid * 2;
    if (r0 < L) {
      __nv_bfloat16* dst = W_buf + (hv_sub + t0 + r0) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c00, c01);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c10, c11);
    }
    if (r1 < L) {
      __nv_bfloat16* dst = W_buf + (hv_sub + t0 + r1) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c02, c03);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c12, c13);
    }
  }
  #pragma unroll
  for (int dh = 0; dh < 8; ++dh) {
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &u_a.sV[ks * 16 + vk0][dh * 16 + vc0]);
      g_mma_bf16_m16n8k16(c00, c01, c02, c03, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v0, v1);
      g_mma_bf16_m16n8k16(c10, c11, c12, c13, a_t[ks][0], a_t[ks][1], a_t[ks][2], a_t[ks][3], v2, v3);
    }
    int col0 = dh * 16 + tid * 2;
    if (r0 < L) {
      __nv_bfloat16* dst = U_buf + (hv_sub + t0 + r0) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c00, c01);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c10, c11);
    }
    if (r1 < L) {
      __nv_bfloat16* dst = U_buf + (hv_sub + t0 + r1) * D + col0;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c02, c03);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c12, c13);
    }
  }
}

namespace {

__device__ __forceinline__ void g_cp_async_16B_L2(void* smem_dst, const void* gmem_src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void g_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void g_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

}  // namespace

template <bool FAST_PIPE = false>
__global__ void gdn_chunk_state_out_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ k_buf,
    const __nv_bfloat16* __restrict__ W_buf,
    const __nv_bfloat16* __restrict__ U_buf,
    const __nv_bfloat16* __restrict__ P_buf,
    const float* __restrict__ gc_buf,
    float* __restrict__ S_state,
    __nv_bfloat16* __restrict__ out,
    int M_sub,
    int n_v_heads,
    int n_chunks) {
  constexpr int D = 128;
  constexpr int C = 64;
  const int hv = blockIdx.x;
  const int v0 = blockIdx.y * 32;  // grid: (n_v_heads, 4) -> 32 V-cols per block
  const size_t hv_sub = static_cast<size_t>(hv) * M_sub;
  const int k = threadIdx.x;       // 0..127
  const int lane = k & 31;
  const int wid = k >> 5;          // 0..3
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;

  const int ar0 = (tile_id & 1) * 8 + rn;
  const int ac0 = (tile_id >> 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;

  // Persistent FP32 state S[k_base + 0..31, v0 + 0..31] in MMA accumulator layout.
  const int k_base = wid * 32;
  float S_reg[2][4][4];
  #pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    int kr_s0 = k_base + kt * 16 + group;
    int kr_s1 = kr_s0 + 8;
    const float* p0 = S_state + (static_cast<size_t>(hv) * D + kr_s0) * D + v0;
    const float* p1 = S_state + (static_cast<size_t>(hv) * D + kr_s1) * D + v0;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int vc = nt * 8 + tid * 2;
      S_reg[kt][nt][0] = p0[vc + 0];
      S_reg[kt][nt][1] = p0[vc + 1];
      S_reg[kt][nt][2] = p1[vc + 0];
      S_reg[kt][nt][3] = p1[vc + 1];
    }
  }

  __shared__ __align__(16) __nv_bfloat16 sA[64][136];       // 17,408 B
  __shared__ __align__(16) __nv_bfloat16 sS_bf16[128][40];  // 10,240 B
  __shared__ __align__(16) __nv_bfloat16 sVN[64][40];       //  5,120 B
  __shared__ float s_gc[64];                                //    256 B
  __shared__ float s_dec[64];                               //    256 B

  const int m_base = wid * 16;
  const int r0 = m_base + group;
  const int r1 = r0 + 8;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * C;
    const int L = min(C, M_sub - t0);
    if (L <= 0) break;

    // Barrier 1: load s_gc & precompute s_dec, spill S_reg -> sS_bf16, and vectorized load W -> sA.
    if constexpr (FAST_PIPE) {
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        if (row < L) {
          g_cp_async_16B_L2(&sA[row][col8], W_buf + (hv_sub + t0 + row) * D + col8);
        } else {
          *reinterpret_cast<uint4*>(&sA[row][col8]) = zero4;
        }
      }
      g_cp_async_commit();
    }
    const float g_last = gc_buf[hv_sub + t0 + L - 1];
    if (k < L) {
      float gc = gc_buf[hv_sub + t0 + k];
      s_gc[k] = gc;
      s_dec[k] = exp2f((g_last - gc) * kLog2e);
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kr_s0 = k_base + kt * 16 + group;
      int kr_s1 = kr_s0 + 8;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int vc = nt * 8 + tid * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[kr_s0][vc]) =
            __floats2bfloat162_rn(S_reg[kt][nt][0], S_reg[kt][nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[kr_s1][vc]) =
            __floats2bfloat162_rn(S_reg[kt][nt][2], S_reg[kt][nt][3]);
      }
    }
    if constexpr (FAST_PIPE) {
      g_cp_async_wait<0>();
    } else {
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&sA[row][col8]) = (row < L)
            ? *reinterpret_cast<const uint4*>(W_buf + (hv_sub + t0 + row) * D + col8)
            : zero4;
      }
    }
    __syncthreads();

    // Step 1a: v_new = U - W @ S -> sVN[64][40].
    {
      float ws[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        ws[nt][0] = ws[nt][1] = ws[nt][2] = ws[nt][3] = 0.0f;
      }
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0, a1, a2, a3;
        g_ldm_x4(a0, a1, a2, a3, &sA[m_base + ar0][ks * 16 + ac0]);
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
          uint32_t b0, b1, b2, b3;
          g_ldm_x4_trans(b0, b1, b2, b3, &sS_bf16[ks * 16 + vk0][vh * 16 + vc0]);
          g_mma_bf16_m16n8k16(ws[vh * 2 + 0][0], ws[vh * 2 + 0][1],
                              ws[vh * 2 + 0][2], ws[vh * 2 + 0][3], a0, a1, a2, a3, b0, b1);
          g_mma_bf16_m16n8k16(ws[vh * 2 + 1][0], ws[vh * 2 + 1][1],
                              ws[vh * 2 + 1][2], ws[vh * 2 + 1][3], a0, a1, a2, a3, b2, b3);
        }
      }
      const __nv_bfloat16* u0 = (r0 < L) ? (U_buf + (hv_sub + t0 + r0) * D + v0) : nullptr;
      const __nv_bfloat16* u1 = (r1 < L) ? (U_buf + (hv_sub + t0 + r1) * D + v0) : nullptr;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int vc = nt * 8 + tid * 2;
        if (u0) {
          float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u0 + vc));
          *reinterpret_cast<__nv_bfloat162*>(&sVN[r0][vc]) =
              __floats2bfloat162_rn(uv.x - ws[nt][0], uv.y - ws[nt][1]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(&sVN[r0][vc]) = __floats2bfloat162_rn(0.0f, 0.0f);
        }
        if (u1) {
          float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u1 + vc));
          *reinterpret_cast<__nv_bfloat162*>(&sVN[r1][vc]) =
              __floats2bfloat162_rn(uv.x - ws[nt][2], uv.y - ws[nt][3]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(&sVN[r1][vc]) = __floats2bfloat162_rn(0.0f, 0.0f);
        }
      }
    }
    __syncthreads();

    // Barrier 2: vectorized load Q -> sA.
    float e0 = 0.0f, e1 = 0.0f;
    if constexpr (FAST_PIPE) {
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        if (row < L) {
          g_cp_async_16B_L2(&sA[row][col8], q_buf + (hv_sub + t0 + row) * D + col8);
        } else {
          *reinterpret_cast<uint4*>(&sA[row][col8]) = zero4;
        }
      }
      g_cp_async_commit();
      e0 = (r0 < L) ? exp2f(s_gc[r0] * kLog2e) : 0.0f;
      e1 = (r1 < L) ? exp2f(s_gc[r1] * kLog2e) : 0.0f;
      g_cp_async_wait<0>();
    } else {
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&sA[row][col8]) = (row < L)
            ? *reinterpret_cast<const uint4*>(q_buf + (hv_sub + t0 + row) * D + col8)
            : zero4;
      }
    }
    __syncthreads();

    // Step 1b + Step 3 fused: out = exp2(g_cum * log2e) * (Q @ S) + P @ v_new.
    {
      float oi[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        oi[nt][0] = oi[nt][1] = oi[nt][2] = oi[nt][3] = 0.0f;
      }
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0, a1, a2, a3;
        g_ldm_x4(a0, a1, a2, a3, &sA[m_base + ar0][ks * 16 + ac0]);
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
          uint32_t b0, b1, b2, b3;
          g_ldm_x4_trans(b0, b1, b2, b3, &sS_bf16[ks * 16 + vk0][vh * 16 + vc0]);
          g_mma_bf16_m16n8k16(oi[vh * 2 + 0][0], oi[vh * 2 + 0][1],
                              oi[vh * 2 + 0][2], oi[vh * 2 + 0][3], a0, a1, a2, a3, b0, b1);
          g_mma_bf16_m16n8k16(oi[vh * 2 + 1][0], oi[vh * 2 + 1][1],
                              oi[vh * 2 + 1][2], oi[vh * 2 + 1][3], a0, a1, a2, a3, b2, b3);
        }
      }
      const __nv_bfloat16* P_chunk = P_buf + ((static_cast<size_t>(hv) * n_chunks + c) * C) * C;
      if constexpr (FAST_PIPE) {
        __syncthreads();
        #pragma unroll
        for (int idx = k; idx < 512; idx += 128) {
          int row = idx >> 3;
          int col8 = (idx & 7) << 3;
          if (row < L) {
            g_cp_async_16B_L2(&sA[row][col8], P_chunk + row * C + col8);
          } else {
            *reinterpret_cast<uint4*>(&sA[row][col8]) = zero4;
          }
        }
        g_cp_async_commit();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          oi[nt][0] *= e0; oi[nt][1] *= e0;
          oi[nt][2] *= e1; oi[nt][3] *= e1;
        }
        g_cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t a0, a1, a2, a3;
          g_ldm_x4(a0, a1, a2, a3, &sA[m_base + ar0][ks * 16 + ac0]);
          #pragma unroll
          for (int vh = 0; vh < 2; ++vh) {
            uint32_t b0, b1, b2, b3;
            g_ldm_x4_trans(b0, b1, b2, b3, &sVN[ks * 16 + vk0][vh * 16 + vc0]);
            g_mma_bf16_m16n8k16(oi[vh * 2 + 0][0], oi[vh * 2 + 0][1],
                                oi[vh * 2 + 0][2], oi[vh * 2 + 0][3], a0, a1, a2, a3, b0, b1);
            g_mma_bf16_m16n8k16(oi[vh * 2 + 1][0], oi[vh * 2 + 1][1],
                                oi[vh * 2 + 1][2], oi[vh * 2 + 1][3], a0, a1, a2, a3, b2, b3);
          }
        }
        __syncthreads();
        #pragma unroll
        for (int idx = k; idx < 1024; idx += 128) {
          int row = idx >> 4;
          int col8 = (idx & 15) << 3;
          if (row < L) {
            g_cp_async_16B_L2(&sA[row][col8], k_buf + (hv_sub + t0 + row) * D + col8);
          } else {
            *reinterpret_cast<uint4*>(&sA[row][col8]) = zero4;
          }
        }
        g_cp_async_commit();
      } else {
        e0 = (r0 < L) ? exp2f(s_gc[r0] * kLog2e) : 0.0f;
        e1 = (r1 < L) ? exp2f(s_gc[r1] * kLog2e) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          oi[nt][0] *= e0; oi[nt][1] *= e0;
          oi[nt][2] *= e1; oi[nt][3] *= e1;
        }
        const __nv_bfloat16* P0 = (r0 < L) ? (P_chunk + r0 * C) : nullptr;
        const __nv_bfloat16* P1 = (r1 < L) ? (P_chunk + r1 * C) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          int col = ks * 16 + tid * 2;
          uint32_t a0 = P0 ? *reinterpret_cast<const uint32_t*>(P0 + col) : 0u;
          uint32_t a1 = P1 ? *reinterpret_cast<const uint32_t*>(P1 + col) : 0u;
          uint32_t a2 = P0 ? *reinterpret_cast<const uint32_t*>(P0 + col + 8) : 0u;
          uint32_t a3 = P1 ? *reinterpret_cast<const uint32_t*>(P1 + col + 8) : 0u;
          #pragma unroll
          for (int vh = 0; vh < 2; ++vh) {
            uint32_t b0, b1, b2, b3;
            g_ldm_x4_trans(b0, b1, b2, b3, &sVN[ks * 16 + vk0][vh * 16 + vc0]);
            g_mma_bf16_m16n8k16(oi[vh * 2 + 0][0], oi[vh * 2 + 0][1],
                                oi[vh * 2 + 0][2], oi[vh * 2 + 0][3], a0, a1, a2, a3, b0, b1);
            g_mma_bf16_m16n8k16(oi[vh * 2 + 1][0], oi[vh * 2 + 1][1],
                                oi[vh * 2 + 1][2], oi[vh * 2 + 1][3], a0, a1, a2, a3, b2, b3);
          }
        }
      }
      if (r0 < L) {
        __nv_bfloat16* dst = out + (static_cast<size_t>(t0 + r0) * n_v_heads + hv) * D + v0;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + tid * 2) =
              __floats2bfloat162_rn(oi[nt][0], oi[nt][1]);
        }
      }
      if (r1 < L) {
        __nv_bfloat16* dst = out + (static_cast<size_t>(t0 + r1) * n_v_heads + hv) * D + v0;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + tid * 2) =
              __floats2bfloat162_rn(oi[nt][2], oi[nt][3]);
        }
      }
    }

    const float d_last = exp2f(g_last * kLog2e);
    if constexpr (FAST_PIPE) {
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          S_reg[kt][nt][0] *= d_last;
          S_reg[kt][nt][1] *= d_last;
          S_reg[kt][nt][2] *= d_last;
          S_reg[kt][nt][3] *= d_last;
        }
      }
      g_cp_async_wait<0>();
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        if (row < L) {
          float dec = s_dec[row];
          uint4 kv = *reinterpret_cast<const uint4*>(&sA[row][col8]);
          __nv_bfloat162* k2 = reinterpret_cast<__nv_bfloat162*>(&kv);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            float2 fk = __bfloat1622float2(k2[u]);
            k2[u] = __floats2bfloat162_rn(dec * fk.x, dec * fk.y);
          }
          *reinterpret_cast<uint4*>(&sA[row][col8]) = kv;
        }
      }
      __syncthreads();
    } else {
      __syncthreads();

      // Load K_dec -> sA (s_dec was precomputed in Barrier 1).
      #pragma unroll
      for (int idx = k; idx < 1024; idx += 128) {
        int row = idx >> 4;
        int col8 = (idx & 15) << 3;
        if (row < L) {
          float dec = s_dec[row];
          uint4 kv = *reinterpret_cast<const uint4*>(k_buf + (hv_sub + t0 + row) * D + col8);
          __nv_bfloat162* k2 = reinterpret_cast<__nv_bfloat162*>(&kv);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            float2 fk = __bfloat1622float2(k2[u]);
            k2[u] = __floats2bfloat162_rn(dec * fk.x, dec * fk.y);
          }
          *reinterpret_cast<uint4*>(&sA[row][col8]) = kv;
        } else {
          *reinterpret_cast<uint4*>(&sA[row][col8]) = zero4;
        }
      }
      __syncthreads();

      // Step 2: S = exp2(g_last * log2e) * S + K_dec^T @ v_new in FP32 registers via ldmatrix.trans.
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          S_reg[kt][nt][0] *= d_last;
          S_reg[kt][nt][1] *= d_last;
          S_reg[kt][nt][2] *= d_last;
          S_reg[kt][nt][3] *= d_last;
        }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b_vh[2][4];
      #pragma unroll
      for (int vh = 0; vh < 2; ++vh) {
        g_ldm_x4_trans(b_vh[vh][0], b_vh[vh][1], b_vh[vh][2], b_vh[vh][3],
                       &sVN[ks * 16 + vk0][vh * 16 + vc0]);
      }
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t a0, a1, a2, a3;
        g_ldm_x4_trans(a0, a1, a2, a3, &sA[ks * 16 + kr0][k_base + kt * 16 + kc0]);
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
          g_mma_bf16_m16n8k16(S_reg[kt][vh * 2 + 0][0], S_reg[kt][vh * 2 + 0][1],
                              S_reg[kt][vh * 2 + 0][2], S_reg[kt][vh * 2 + 0][3],
                              a0, a1, a2, a3, b_vh[vh][0], b_vh[vh][1]);
          g_mma_bf16_m16n8k16(S_reg[kt][vh * 2 + 1][0], S_reg[kt][vh * 2 + 1][1],
                              S_reg[kt][vh * 2 + 1][2], S_reg[kt][vh * 2 + 1][3],
                              a0, a1, a2, a3, b_vh[vh][2], b_vh[vh][3]);
        }
      }
    }
    __syncthreads();
  }

  // Write final FP32 state back once.
  #pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    int kr_s0 = k_base + kt * 16 + group;
    int kr_s1 = kr_s0 + 8;
    float* p0 = S_state + (static_cast<size_t>(hv) * D + kr_s0) * D + v0;
    float* p1 = S_state + (static_cast<size_t>(hv) * D + kr_s1) * D + v0;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int vc = nt * 8 + tid * 2;
      p0[vc + 0] = S_reg[kt][nt][0];
      p0[vc + 1] = S_reg[kt][nt][1];
      p1[vc + 0] = S_reg[kt][nt][2];
      p1[vc + 1] = S_reg[kt][nt][3];
    }
  }
}

// Coalesced S_state GatedDeltaNet decode/commit kernel (dk == dv == 128).
// Threads (vx = tid & 15, ky = tid >> 4) read/write 16 contiguous floats across v per row -> 100% coalesced!
__global__ void __launch_bounds__(128)
generic_gated_delta_rule_d128_coalesced_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ S_state,
    __nv_bfloat16* __restrict__ out,
    int M,
    int n_k_heads,
    int n_v_heads,
    int ab_stride,
    bool update_state) {
  constexpr int D = 128;
  const int hv = blockIdx.x;
  const int v0 = blockIdx.y * 16;
  const int hk = hv / (n_v_heads / n_k_heads);
  const int tx = threadIdx.x;
  const int vx = tx & 15;
  const int ky = tx >> 4;
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int key_dim = n_k_heads * D;
  const int val_dim = n_v_heads * D;
  const int qkv_stride = 2 * key_dim + val_dim;
  const float q_scale = rsqrtf(static_cast<float>(D));
  const float A_exp = expf(A_log[hv]);
  const float dt_b = dt_bias[hv];

  float s[16];
  size_t s_base = (static_cast<size_t>(hv) * D + ky * 16) * D + v0 + vx;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    s[i] = S_state[s_base + i * D];
  }

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float s_qk[2][4];
  __shared__ float s_red[8][16];
  __shared__ float s_delta[16];
  __shared__ float s_ab[2];

  for (int t = 0; t < M; ++t) {
    const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * qkv_stride;
    float qv = __bfloat162float(row[hk * D + tx]);
    float kv = __bfloat162float(row[key_dim + hk * D + tx]);
    float qs = qv * qv;
    float ks = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      qs += __shfl_down_sync(0xffffffffu, qs, off);
      ks += __shfl_down_sync(0xffffffffu, ks, off);
    }
    if (lane == 0) {
      s_qk[0][wid] = qs;
      s_qk[1][wid] = ks;
    }
    __syncthreads();

    float qt = s_qk[0][0] + s_qk[0][1] + s_qk[0][2] + s_qk[0][3];
    float kt = s_qk[1][0] + s_qk[1][1] + s_qk[1][2] + s_qk[1][3];
    float q_inv = rsqrtf(qt + 1e-6f) * q_scale;
    float k_inv = rsqrtf(kt + 1e-6f);
    if (tx == 0) {
      float g = -A_exp * qwen4_softplusf(__bfloat162float(a[static_cast<size_t>(t) * ab_stride + hv]) + dt_b);
      s_ab[0] = expf(g);
      s_ab[1] = qwen4_sigmoidf(__bfloat162float(b[static_cast<size_t>(t) * ab_stride + hv]));
    }
    sq[tx] = qv * q_inv;
    sk[tx] = kv * k_inv;
    __syncthreads();

    const float decay = s_ab[0];
    const float beta = s_ab[1];
    float mem_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      s[i] *= decay;
      mem_p = fmaf(s[i], sk[ky * 16 + i], mem_p);
    }
    s_red[ky][vx] = mem_p;
    __syncthreads();

    if (ky == 0) {
      float mem = s_red[0][vx] + s_red[1][vx] + s_red[2][vx] + s_red[3][vx] +
                  s_red[4][vx] + s_red[5][vx] + s_red[6][vx] + s_red[7][vx];
      float vt = __bfloat162float(row[2 * key_dim + hv * D + v0 + vx]);
      s_delta[vx] = (vt - mem) * beta;
    }
    __syncthreads();

    const float dv_t = s_delta[vx];
    float y_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      s[i] = fmaf(sk[ky * 16 + i], dv_t, s[i]);
      y_p = fmaf(s[i], sq[ky * 16 + i], y_p);
    }
    s_red[ky][vx] = y_p;
    __syncthreads();

    if (out != nullptr && ky == 0) {
      float yt = s_red[0][vx] + s_red[1][vx] + s_red[2][vx] + s_red[3][vx] +
                 s_red[4][vx] + s_red[5][vx] + s_red[6][vx] + s_red[7][vx];
      out[(static_cast<size_t>(t) * n_v_heads + hv) * D + v0 + vx] = __float2bfloat16_rn(yt);
    }
  }

  if (update_state) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      S_state[s_base + i * D] = s[i];
    }
  }
}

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
    float* chunk_scratch,
    bool update_state,
    int ab_stride) {
  if (M <= 0 || n_k_heads <= 0 || n_v_heads <= 0 || (n_v_heads % n_k_heads) != 0 ||
      dk <= 0 || dk > 256 || (dk % 32) != 0 || dv <= 0 || (dv % 8) != 0) {
    return cudaErrorInvalidValue;
  }
  const int eff_ab_stride = (ab_stride > 0) ? ab_stride : n_v_heads;
  if (M >= 64 && dk == 128 && dv == 128 && chunk_scratch != nullptr && update_state && out != nullptr) {
    constexpr int kSubM = 512;
    const int key_dim = n_k_heads * 128;
    const int val_dim = n_v_heads * 128;
    const int qkv_stride = 2 * key_dim + val_dim;
    const size_t t_stride = static_cast<size_t>(kSubM) * n_v_heads * 128;
    __nv_bfloat16* q_buf = reinterpret_cast<__nv_bfloat16*>(chunk_scratch);
    __nv_bfloat16* k_buf = q_buf + t_stride;
    __nv_bfloat16* W_buf = k_buf + t_stride;
    __nv_bfloat16* U_buf = W_buf + t_stride;
    __nv_bfloat16* P_buf = U_buf + t_stride;
    float* gc_buf = reinterpret_cast<float*>(P_buf + static_cast<size_t>(8) * n_v_heads * 64 * 64);
    for (int m0 = 0; m0 < M; m0 += kSubM) {
      int m_sub = std::min(kSubM, M - m0);
      int n_ch = (m_sub + 63) / 64;
      const char* gdn_wy_env = std::getenv("SMIDDY_GDN_WY_FAST");
      const bool gdn_wy_fast = !(gdn_wy_env && gdn_wy_env[0] == '0' && gdn_wy_env[1] == '\0');
      if (gdn_wy_fast) {
        gdn_chunk_wy_prep_fast_kernel<<<dim3(n_v_heads, n_ch), 128, 0, stream>>>(
            qkv + static_cast<size_t>(m0) * qkv_stride,
            a + static_cast<size_t>(m0) * eff_ab_stride,
            b + static_cast<size_t>(m0) * eff_ab_stride,
            A_log, dt_bias, q_buf, k_buf, W_buf, U_buf, P_buf, gc_buf,
            m_sub, n_k_heads, n_v_heads, n_ch, eff_ab_stride);
      } else {
        gdn_chunk_wy_prep_kernel<<<dim3(n_v_heads, n_ch), 128, 0, stream>>>(
            qkv + static_cast<size_t>(m0) * qkv_stride,
            a + static_cast<size_t>(m0) * eff_ab_stride,
            b + static_cast<size_t>(m0) * eff_ab_stride,
            A_log, dt_bias, q_buf, k_buf, W_buf, U_buf, P_buf, gc_buf,
            m_sub, n_k_heads, n_v_heads, n_ch, eff_ab_stride);
      }
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
      const char* gdn_fast_env = std::getenv("SMIDDY_GDN_STATE_FAST");
      const bool gdn_state_fast = !(gdn_fast_env && gdn_fast_env[0] == '0' && gdn_fast_env[1] == '\0');
      if (gdn_state_fast) {
        gdn_chunk_state_out_kernel<true><<<dim3(n_v_heads, 4), 128, 0, stream>>>(
            q_buf, k_buf, W_buf, U_buf, P_buf, gc_buf, S_state,
            out + static_cast<size_t>(m0) * val_dim, m_sub, n_v_heads, n_ch);
      } else {
        gdn_chunk_state_out_kernel<false><<<dim3(n_v_heads, 4), 128, 0, stream>>>(
            q_buf, k_buf, W_buf, U_buf, P_buf, gc_buf, S_state,
            out + static_cast<size_t>(m0) * val_dim, m_sub, n_v_heads, n_ch);
      }
      ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
    }
    return cudaSuccess;
  }
  if (dk == 128 && dv == 128 && M >= 1) {
    dim3 grid(n_v_heads, dv / 16);
    generic_gated_delta_rule_d128_coalesced_kernel<<<grid, 128, 0, stream>>>(
        qkv, a, b, A_log, dt_bias, S_state, out, M, n_k_heads, n_v_heads, eff_ab_stride, update_state);
    return cudaGetLastError();
  }
  dim3 grid(n_v_heads, dv / 8);
  dim3 block(dk);
  generic_gated_delta_rule_bf16_kernel<<<grid, block, 0, stream>>>(
      qkv, a, b, A_log, dt_bias, S_state, out, M, n_k_heads, n_v_heads, dk, dv, eff_ab_stride, update_state);
  return cudaGetLastError();
}

// ==================== DFlash2 Generic Primitives ====================

__global__ void generic_dflash_grouped_conv_apply_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ coeff,
    int side,
    __nv_bfloat16* __restrict__ out,
    int H,
    int group_size,
    int num_groups,
    int proj_out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (col >= H) return;
  const int group = col / group_size;
  const size_t side_base = static_cast<size_t>(side) * 2ULL;
  const float bk0 = __bfloat162float(base_kernel[(side_base + 0) * H + col]);
  const float bk1 = __bfloat162float(base_kernel[(side_base + 1) * H + col]);
  const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * proj_out;
  const float cm0 = __bfloat162float(cm[(side * 2 + 0) * num_groups + group]);
  const float cm1 = __bfloat162float(cm[(side * 2 + 1) * num_groups + group]);
  const float x0 = __bfloat162float(x[static_cast<size_t>(m) * H + col]);
  const float x1 = (m > 0) ? __bfloat162float(x[static_cast<size_t>(m - 1) * H + col]) : 0.0f;
  out[static_cast<size_t>(m) * H + col] = __float2bfloat16_rn((bk0 + cm0) * x0 + (bk1 + cm1) * x1);
}

cudaError_t generic_dflash_grouped_conv_apply_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* coeff,
    int side,
    __nv_bfloat16* out,
    int M,
    int H,
    int group_size,
    cudaStream_t stream) {
  if (!x || !base_kernel || !coeff || !out || M <= 0 || H <= 0 ||
      group_size <= 0 || (H % group_size) != 0 || (side != 0 && side != 1)) {
    return cudaErrorInvalidValue;
  }
  const int num_groups = H / group_size;
  const int proj_out = 4 * num_groups;
  constexpr int threads = 256;
  dim3 grid((H + threads - 1) / threads, M);
  generic_dflash_grouped_conv_apply_bf16_kernel<<<grid, threads, 0, stream>>>(
      x, base_kernel, coeff, side, out, H, group_size, num_groups, proj_out);
  return cudaGetLastError();
}

__global__ void generic_dflash_qkv_norm_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ kv_cat,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_rope_out,
    __nv_bfloat16* __restrict__ k_rope_out,
    __nv_bfloat16* __restrict__ v_out,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  const int bh = blockIdx.x;
  const int m = blockIdx.y;
  const int pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  const int half_d = D >> 1;
  const bool is_q = (bh < Hq);
  const int h_idx = is_q ? bh : (bh - Hq);
  const int kv_dim = Hkv * D;
  const __nv_bfloat16* src = is_q
      ? (q_in + (static_cast<size_t>(m) * Hq + h_idx) * D)
      : (kv_cat + static_cast<size_t>(m) * (2 * kv_dim) + static_cast<size_t>(h_idx) * D);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  __nv_bfloat16* dst = is_q
      ? (q_rope_out + (static_cast<size_t>(m) * Hq + h_idx) * D)
      : (k_rope_out + (static_cast<size_t>(m) * Hkv + h_idx) * D);

  extern __shared__ float smem_head[];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(src[d]);
    smem_head[d] = v;
    sq += v * v;
  }
  if (nw != nullptr) {
    float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      smem_head[d] = smem_head[d] * inv_rms * __bfloat162float(nw[d]);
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
  if (!is_q) {
    const __nv_bfloat16* v_src = kv_cat + static_cast<size_t>(m) * (2 * kv_dim) + kv_dim + static_cast<size_t>(h_idx) * D;
    __nv_bfloat16* v_dst = v_out + (static_cast<size_t>(m) * Hkv + h_idx) * D;
    const bool al16 = ((D & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(v_src) | reinterpret_cast<uintptr_t>(v_dst)) & 15u) == 0);
    if (al16) {
      const int d8 = D >> 3;
      const uint4* vs8 = reinterpret_cast<const uint4*>(v_src);
      uint4* vd8 = reinterpret_cast<uint4*>(v_dst);
      for (int i = threadIdx.x; i < d8; i += blockDim.x) vd8[i] = vs8[i];
    } else {
      for (int d = threadIdx.x; d < D; d += blockDim.x) v_dst[d] = v_src[d];
    }
  }
}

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
    const int32_t* d_pos_opt) {
  if (!q_in || !kv_cat || !q_rope_out || !k_rope_out || !v_out ||
      M <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(Hq + Hkv, M);
  int threads = (D >= 256) ? 256 : 128;
  size_t smem = static_cast<size_t>(D) * sizeof(float);
  generic_dflash_qkv_norm_rope_bf16_kernel<<<grid, threads, smem, stream>>>(
      q_in, kv_cat, q_norm_w, k_norm_w, inv_freq,
      q_rope_out, k_rope_out, v_out, Hq, Hkv, D, start_pos, eps, d_pos_opt);
  return cudaGetLastError();
}

template <bool REG_CACHE>
__global__ void generic_dflash_conv_res_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ coeff,
    __nv_bfloat16* __restrict__ x_inout,
    const __nv_bfloat16* __restrict__ norm_w_opt,
    __nv_bfloat16* __restrict__ norm_out_opt,
    int H,
    int group_size,
    int num_groups,
    int proj_out,
    float eps) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * proj_out;
  const __nv_bfloat16* sub_m = sub_out + static_cast<size_t>(m) * H;
  const __nv_bfloat16* sub_p = (m > 0) ? (sub_out + static_cast<size_t>(m - 1) * H) : nullptr;
  __nv_bfloat16* x_m = x_inout + static_cast<size_t>(m) * H;
  const bool do_norm = (norm_w_opt != nullptr && norm_out_opt != nullptr);

  float vals[REG_CACHE ? 16 : 1];
  float ss = 0.0f;
  int idx = 0;
  for (int c = tid; c < H; c += 256) {
    const int group = c / group_size;
    const float bk0 = __bfloat162float(base_kernel[2ULL * H + c]);
    const float bk1 = __bfloat162float(base_kernel[3ULL * H + c]);
    const float cm0 = __bfloat162float(cm[2 * num_groups + group]);
    const float cm1 = __bfloat162float(cm[3 * num_groups + group]);
    const float x0 = __bfloat162float(sub_m[c]);
    const float x1 = sub_p ? __bfloat162float(sub_p[c]) : 0.0f;
    const float cv = __bfloat162float(__float2bfloat16_rn((bk0 + cm0) * x0 + (bk1 + cm1) * x1));
    const float xn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x_m[c]) + cv));
    x_m[c] = __float2bfloat16_rn(xn);
    if constexpr (REG_CACHE) vals[idx++] = xn;
    if (do_norm) ss = fmaf(xn, xn, ss);
  }
  if (!do_norm) return;
  const float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(H) + eps);
  __nv_bfloat16* n_m = norm_out_opt + static_cast<size_t>(m) * H;
  idx = 0;
  for (int c = tid; c < H; c += 256) {
    const float xn = REG_CACHE ? vals[idx++] : __bfloat162float(x_m[c]);
    n_m[c] = __float2bfloat16_rn(xn * inv_rms * __bfloat162float(norm_w_opt[c]));
  }
}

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
    cudaStream_t stream) {
  if (!sub_out || !base_kernel || !coeff || !x_inout ||
      M <= 0 || H <= 0 || group_size <= 0 || (H % group_size) != 0) {
    return cudaErrorInvalidValue;
  }
  const int num_groups = H / group_size;
  const int proj_out = 4 * num_groups;
  if (H <= 4096) {
    generic_dflash_conv_res_norm_bf16_kernel<true><<<M, 256, 0, stream>>>(
        sub_out, base_kernel, coeff, x_inout, norm_w_opt, norm_out_opt,
        H, group_size, num_groups, proj_out, eps);
  } else {
    generic_dflash_conv_res_norm_bf16_kernel<false><<<M, 256, 0, stream>>>(
        sub_out, base_kernel, coeff, x_inout, norm_w_opt, norm_out_opt,
        H, group_size, num_groups, proj_out, eps);
  }
  return cudaGetLastError();
}

template <int MAX_K>
__global__ void generic_topk_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int K,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    float scale) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;

  float lv[MAX_K];
  int32_t li[MAX_K];
  #pragma unroll
  for (int i = 0; i < MAX_K; ++i) {
    lv[i] = -INFINITY;
    li[i] = 0x7fffffff;
  }
  float min_v = -INFINITY;
  int32_t min_i = 0x7fffffff;

  for (int idx = tid; idx < V; idx += 256) {
    float v = __bfloat162float(row[idx]);
    if (v > min_v || (v == min_v && idx < min_i)) {
      int pos = K - 1;
      while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && idx < li[pos - 1]))) {
        lv[pos] = lv[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
      }
      lv[pos] = v;
      li[pos] = idx;
      min_v = lv[K - 1];
      min_i = li[K - 1];
    }
  }

  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ int32_t s_src[256];
  int cur = 0;
  s_val[tid] = lv[0];
  s_id[tid] = li[0];
  s_src[tid] = tid;
  __syncthreads();

  for (int r = 0; r < K; ++r) {
    float bv = s_val[tid];
    int32_t bi = s_id[tid];
    int32_t bs = s_src[tid];
    __shared__ float w_val[8];
    __shared__ int32_t w_id[8];
    __shared__ int32_t w_src[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      int32_t os = __shfl_down_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov; bi = oi; bs = os;
      }
    }
    if (lane == 0) {
      w_val[wid] = bv;
      w_id[wid] = bi;
      w_src[wid] = bs;
    }
    __syncthreads();
    __shared__ int32_t win_tid;
    if (tid == 0) {
      float gv = w_val[0];
      int32_t gi = w_id[0];
      int32_t gs = w_src[0];
      for (int w = 1; w < 8; ++w) {
        if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
          gv = w_val[w]; gi = w_id[w]; gs = w_src[w];
        }
      }
      out_vals[static_cast<size_t>(m) * K + r] = gv * scale;
      out_ids[static_cast<size_t>(m) * K + r] = gi;
      win_tid = gs;
    }
    __syncthreads();
    if (tid == win_tid) {
      ++cur;
      if (cur < K) {
        s_val[tid] = lv[cur];
        s_id[tid] = li[cur];
      } else {
        s_val[tid] = -INFINITY;
        s_id[tid] = 0x7fffffff;
      }
    }
    __syncthreads();
  }
}

template <int MAX_K>
__global__ void generic_topk_rows_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int K,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;
  const int chunk = ((V + 31) / 32 + 7) & ~7;
  const int start = b * chunk;
  const int end = min(V, start + chunk);

  float lv[MAX_K];
  int32_t li[MAX_K];
  #pragma unroll
  for (int i = 0; i < MAX_K; ++i) {
    lv[i] = -INFINITY;
    li[i] = 0x7fffffff;
  }
  float min_v = -INFINITY;
  int32_t min_i = 0x7fffffff;

  auto ins = [&](float v, int32_t idx) {
    if (v > min_v || (v == min_v && idx < min_i)) {
      int pos = K - 1;
      while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && idx < li[pos - 1]))) {
        lv[pos] = lv[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
      }
      lv[pos] = v;
      li[pos] = idx;
      min_v = lv[K - 1];
      min_i = li[K - 1];
    }
  };

  if (start < end) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
    const int aligned_end = aligned16 ? (end & ~7) : start;
    if (aligned16) {
      for (int idx = start + tid * 8; idx < aligned_end; idx += 256 * 8) {
        uint4 u = *reinterpret_cast<const uint4*>(row + idx);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f2 = __bfloat1622float2(b2[j]);
          ins(f2.x, idx + 2 * j + 0);
          ins(f2.y, idx + 2 * j + 1);
        }
      }
    }
    for (int idx = aligned_end + tid; idx < end; idx += 256) {
      ins(__bfloat162float(row[idx]), idx);
    }
  }

  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ int32_t s_src[256];
  __shared__ float w_val[8];
  __shared__ int32_t w_id[8];
  __shared__ int32_t w_src[8];
  __shared__ int32_t win_tid;

  int cur = 0;
  s_val[tid] = lv[0];
  s_id[tid] = li[0];
  s_src[tid] = tid;
  __syncthreads();

  const size_t out_off = (static_cast<size_t>(m) * 32 + b) * K;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int r = 0; r < K; ++r) {
    float bv = s_val[tid];
    int32_t bi = s_id[tid];
    int32_t bs = s_src[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      int32_t os = __shfl_down_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov; bi = oi; bs = os;
      }
    }
    if (lane == 0) { w_val[wid] = bv; w_id[wid] = bi; w_src[wid] = bs; }
    __syncthreads();
    if (tid == 0) {
      float gv = w_val[0];
      int32_t gi = w_id[0];
      int32_t gs = w_src[0];
      for (int w = 1; w < 8; ++w) {
        if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
          gv = w_val[w]; gi = w_id[w]; gs = w_src[w];
        }
      }
      part_vals[out_off + r] = gv;
      part_ids[out_off + r] = gi;
      win_tid = gs;
    }
    __syncthreads();
    if (tid == win_tid) {
      ++cur;
      if (cur < K) { s_val[tid] = lv[cur]; s_id[tid] = li[cur]; }
      else { s_val[tid] = -INFINITY; s_id[tid] = 0x7fffffff; }
    }
    __syncthreads();
  }
}

// Zero-spill exact top-K stage 1: keeps only top-2 + overflow max per thread (5 regs, 0B local mem).
// Falls back cleanly via __syncthreads_or to exact multi-pass scan if any thread's #3+ could tie/beat kth.
__global__ void generic_topk_rows_stage1_bf16_fast_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    int K,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;
  const int chunk = ((V + 31) / 32 + 7) & ~7;
  const int start = b * chunk;
  const int end = min(V, start + chunk);

  float v0 = -INFINITY, v1 = -INFINITY, v_rem = -INFINITY;
  int32_t i0 = 0x7fffffff, i1 = 0x7fffffff;
  auto ins = [&](float v, int32_t idx) {
    if (v > v0 || (v == v0 && idx < i0)) {
      v_rem = fmaxf(v_rem, v1);
      v1 = v0; i1 = i0;
      v0 = v; i0 = idx;
    } else if (v > v1 || (v == v1 && idx < i1)) {
      v_rem = fmaxf(v_rem, v1);
      v1 = v; i1 = idx;
    } else {
      v_rem = fmaxf(v_rem, v);
    }
  };

  const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
  const int aligned_end = aligned16 ? (end & ~7) : start;
  if (start < end) {
    if (aligned16) {
      for (int idx = start + tid * 8; idx < aligned_end; idx += 256 * 8) {
        uint4 u = *reinterpret_cast<const uint4*>(row + idx);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f2 = __bfloat1622float2(b2[j]);
          ins(f2.x, idx + 2 * j + 0);
          ins(f2.y, idx + 2 * j + 1);
        }
      }
    }
    for (int idx = aligned_end + tid; idx < end; idx += 256) {
      ins(__bfloat162float(row[idx]), idx);
    }
  }

  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ int32_t s_src[256];
  __shared__ float w_val[8];
  __shared__ int32_t w_id[8];
  __shared__ int32_t w_src[8];
  __shared__ int32_t win_tid;
  __shared__ float s_kth_v;
  __shared__ int32_t s_pi;

  int cur = 0;
  s_val[tid] = v0;
  s_id[tid] = i0;
  s_src[tid] = tid;
  __syncthreads();

  const size_t out_off = (static_cast<size_t>(m) * 32 + b) * K;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int r = 0; r < K; ++r) {
    float bv = s_val[tid];
    int32_t bi = s_id[tid];
    int32_t bs = s_src[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      int32_t os = __shfl_down_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov; bi = oi; bs = os;
      }
    }
    if (lane == 0) { w_val[wid] = bv; w_id[wid] = bi; w_src[wid] = bs; }
    __syncthreads();
    if (tid == 0) {
      float gv = w_val[0];
      int32_t gi = w_id[0];
      int32_t gs = w_src[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
          gv = w_val[w]; gi = w_id[w]; gs = w_src[w];
        }
      }
      part_vals[out_off + r] = gv;
      part_ids[out_off + r] = gi;
      win_tid = gs;
      if (r == K - 1) s_kth_v = gv;
    }
    __syncthreads();
    if (tid == win_tid) {
      ++cur;
      if (cur == 1) { s_val[tid] = v1; s_id[tid] = i1; }
      else { s_val[tid] = -INFINITY; s_id[tid] = 0x7fffffff; }
    }
    __syncthreads();
  }

  const bool ovf = (v_rem > -INFINITY) && (v_rem >= s_kth_v);
  if (__syncthreads_or(ovf)) {
    if (tid == 0) { s_kth_v = INFINITY; s_pi = -1; }
    __syncthreads();
    for (int r = 0; r < K; ++r) {
      const float pv = s_kth_v;
      const int32_t pi = s_pi;
      float bv = -INFINITY;
      int32_t bi = 0x7fffffff;
      auto consider = [&](float v, int32_t idx) {
        if ((v < pv || (v == pv && idx > pi)) &&
            (v > bv || (v == bv && idx < bi))) {
          bv = v; bi = idx;
        }
      };
      if (start < end) {
        if (aligned16) {
          for (int idx = start + tid * 8; idx < aligned_end; idx += 256 * 8) {
            uint4 u = *reinterpret_cast<const uint4*>(row + idx);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f2 = __bfloat1622float2(b2[j]);
              consider(f2.x, idx + 2 * j + 0);
              consider(f2.y, idx + 2 * j + 1);
            }
          }
        }
        for (int idx = aligned_end + tid; idx < end; idx += 256) {
          consider(__bfloat162float(row[idx]), idx);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov; bi = oi;
        }
      }
      if (lane == 0) { w_val[wid] = bv; w_id[wid] = bi; }
      __syncthreads();
      if (tid == 0) {
        float gv = w_val[0];
        int32_t gi = w_id[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
          if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
            gv = w_val[w]; gi = w_id[w];
          }
        }
        part_vals[out_off + r] = gv;
        part_ids[out_off + r] = gi;
        s_kth_v = gv;
        s_pi = gi;
      }
      __syncthreads();
    }
  }
}

__global__ void generic_topk_rows_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int K,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    float scale) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_cand = 32 * K;
  const float* pv = part_vals + static_cast<size_t>(m) * n_cand;
  const int32_t* pi = part_ids + static_cast<size_t>(m) * n_cand;

  float cv[4];
  int32_t ci[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) { cv[i] = -INFINITY; ci[i] = 0x7fffffff; }
  for (int c = tid; c < n_cand; c += 256) {
    float v = pv[c];
    int32_t idx = pi[c];
    int pos = 3;
    if (v > cv[3] || (v == cv[3] && idx < ci[3])) {
      while (pos > 0 && (v > cv[pos - 1] || (v == cv[pos - 1] && idx < ci[pos - 1]))) {
        cv[pos] = cv[pos - 1];
        ci[pos] = ci[pos - 1];
        --pos;
      }
      cv[pos] = v;
      ci[pos] = idx;
    }
  }

  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ int32_t s_src[256];
  __shared__ float w_val[8];
  __shared__ int32_t w_id[8];
  __shared__ int32_t w_src[8];
  __shared__ int32_t win_tid;

  int cur = 0;
  s_val[tid] = cv[0];
  s_id[tid] = ci[0];
  s_src[tid] = tid;
  __syncthreads();

  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int r = 0; r < K; ++r) {
    float bv = s_val[tid];
    int32_t bi = s_id[tid];
    int32_t bs = s_src[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      int32_t os = __shfl_down_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov; bi = oi; bs = os;
      }
    }
    if (lane == 0) { w_val[wid] = bv; w_id[wid] = bi; w_src[wid] = bs; }
    __syncthreads();
    if (tid == 0) {
      float gv = w_val[0];
      int32_t gi = w_id[0];
      int32_t gs = w_src[0];
      for (int w = 1; w < 8; ++w) {
        if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
          gv = w_val[w]; gi = w_id[w]; gs = w_src[w];
        }
      }
      out_vals[static_cast<size_t>(m) * K + r] = gv * scale;
      out_ids[static_cast<size_t>(m) * K + r] = gi;
      win_tid = gs;
    }
    __syncthreads();
    if (tid == win_tid) {
      ++cur;
      if (cur < 4) { s_val[tid] = cv[cur]; s_id[tid] = ci[cur]; }
      else { s_val[tid] = -INFINITY; s_id[tid] = 0x7fffffff; }
    }
    __syncthreads();
  }
}

cudaError_t generic_topk_rows_bf16(
    const __nv_bfloat16* logits,
    int M,
    int V,
    int K,
    float* out_vals,
    int32_t* out_ids,
    float scale,
    cudaStream_t stream) {
  if (!logits || !out_vals || !out_ids || M <= 0 || V <= 0 || K <= 0 || K > 32 || K > V) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
  if (g_topk_val[dev] == nullptr || g_topk_idx[dev] == nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
      init_generic_smalln_scratch(dev, stream);
    }
  }
  if (M <= 16 && V >= 4096 && g_topk_val[dev] != nullptr && g_topk_idx[dev] != nullptr) {
    const char* tf = std::getenv("SMIDDY_TOPK_FAST");
    const bool topk_fast = !(tf && tf[0] == '0' && tf[1] == '\0');
    if (topk_fast) {
      generic_topk_rows_stage1_bf16_fast_kernel<<<dim3(32, M), 256, 0, stream>>>(
          logits, V, K, g_topk_val[dev], g_topk_idx[dev]);
    } else if (K <= 16) {
      generic_topk_rows_stage1_bf16_kernel<16><<<dim3(32, M), 256, 0, stream>>>(
          logits, V, K, g_topk_val[dev], g_topk_idx[dev]);
    } else {
      generic_topk_rows_stage1_bf16_kernel<32><<<dim3(32, M), 256, 0, stream>>>(
          logits, V, K, g_topk_val[dev], g_topk_idx[dev]);
    }
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
    generic_topk_rows_stage2_kernel<<<M, 256, 0, stream>>>(
        g_topk_val[dev], g_topk_idx[dev], K, out_vals, out_ids, scale);
    return cudaGetLastError();
  }
  if (K <= 16) {
    generic_topk_rows_bf16_kernel<16><<<M, 256, 0, stream>>>(logits, V, K, out_vals, out_ids, scale);
  } else {
    generic_topk_rows_bf16_kernel<32><<<M, 256, 0, stream>>>(logits, V, K, out_vals, out_ids, scale);
  }
  return cudaGetLastError();
}

__global__ void generic_rmsnorm_gated_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int D,
    float eps,
    bool use_sigmoid) {
  int r = blockIdx.x;
  size_t off = static_cast<size_t>(r) * D;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(x[off + d]);
    sq += v * v;
  }
  float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float xn = __bfloat162float(x[off + d]) * inv_rms;
    float wt = (w != nullptr) ? __bfloat162float(w[d]) : 1.0f;
    float zv = __bfloat162float(z[off + d]);
    float g = use_sigmoid ? qwen4_sigmoidf(zv) : qwen4_siluf(zv);
    y[off + d] = __float2bfloat16_rn((xn * wt) * g);
  }
}

__global__ void __launch_bounds__(128)
generic_rmsnorm_gated_d128_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int rows,
    float eps,
    bool use_sigmoid) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  if (r >= rows) return;
  const int off = lane << 2;
  const size_t row_off = static_cast<size_t>(r) * 128 + off;

  uint2 ux = *reinterpret_cast<const uint2*>(x + row_off);
  uint2 uz = *reinterpret_cast<const uint2*>(z + row_off);
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
  const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&uz);
  float2 fx0 = __bfloat1622float2(x2[0]);
  float2 fx1 = __bfloat1622float2(x2[1]);
  float sq = fx0.x * fx0.x + fx0.y * fx0.y + fx1.x * fx1.x + fx1.y * fx1.y;
  #pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
  float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float2 fw0 = make_float2(1.0f, 1.0f), fw1 = make_float2(1.0f, 1.0f);
  if (w != nullptr) {
    uint2 uw = *reinterpret_cast<const uint2*>(w + off);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
    fw0 = __bfloat1622float2(w2[0]);
    fw1 = __bfloat1622float2(w2[1]);
  }
  float2 fz0 = __bfloat1622float2(z2[0]);
  float2 fz1 = __bfloat1622float2(z2[1]);
  float g00 = use_sigmoid ? qwen4_sigmoidf(fz0.x) : qwen4_siluf(fz0.x);
  float g01 = use_sigmoid ? qwen4_sigmoidf(fz0.y) : qwen4_siluf(fz0.y);
  float g10 = use_sigmoid ? qwen4_sigmoidf(fz1.x) : qwen4_siluf(fz1.x);
  float g11 = use_sigmoid ? qwen4_sigmoidf(fz1.y) : qwen4_siluf(fz1.y);
  uint2 uy;
  __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&uy);
  y2[0] = __floats2bfloat162_rn((fx0.x * inv_rms * fw0.x) * g00, (fx0.y * inv_rms * fw0.y) * g01);
  y2[1] = __floats2bfloat162_rn((fx1.x * inv_rms * fw1.x) * g10, (fx1.y * inv_rms * fw1.y) * g11);
  *reinterpret_cast<uint2*>(y + row_off) = uy;
}

cudaError_t generic_rmsnorm_gated_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* z,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int rows,
    int D,
    float eps,
    bool use_sigmoid,
    cudaStream_t stream) {
  if (rows <= 0 || D <= 0) return cudaErrorInvalidValue;
  const bool al8 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(z) |
                     reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) & 7u) == 0;
  if (D == 128 && al8) {
    generic_rmsnorm_gated_d128_warp_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(
        x, z, w, y, rows, eps, use_sigmoid);
    return cudaGetLastError();
  }
  int threads = (D >= 256) ? 128 : 64;
  generic_rmsnorm_gated_bf16_kernel<<<rows, threads, 0, stream>>>(x, z, w, y, D, eps, use_sigmoid);
  return cudaGetLastError();
}

__global__ void generic_split_q_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ qg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int64_t total,
    int D) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t mh = idx / D;
  int d = static_cast<int>(idx - mh * D);
  const __nv_bfloat16* src = qg + mh * (2LL * D);
  q_out[idx] = src[d];
  gate_out[idx] = src[d + D];
}

cudaError_t generic_split_q_gate_bf16(
    const __nv_bfloat16* qg,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    int M,
    int Hq,
    int D,
    cudaStream_t stream) {
  if (M <= 0 || Hq <= 0 || D <= 0) return cudaErrorInvalidValue;
  int64_t total = static_cast<int64_t>(M) * Hq * D;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  generic_split_q_gate_bf16_kernel<<<blocks, threads, 0, stream>>>(qg, q_out, gate_out, total, D);
  return cudaGetLastError();
}

__global__ void generic_apply_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = __bfloat162float(x[idx]) * qwen4_sigmoidf(__bfloat162float(gate[idx]));
  out[idx] = __float2bfloat16_rn(v);
}

cudaError_t generic_apply_sigmoid_gate_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int64_t numel,
    cudaStream_t stream) {
  if (numel <= 0) return cudaErrorInvalidValue;
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  generic_apply_sigmoid_gate_bf16_kernel<<<blocks, threads, 0, stream>>>(x, gate, out, numel);
  return cudaGetLastError();
}

__global__ void generic_sigmoid_scalar_gate_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ gate_logit,
    __nv_bfloat16* __restrict__ mlp_out,
    int64_t total,
    int H) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t m = idx / H;
  float g = qwen4_sigmoidf(__bfloat162float(gate_logit[m]));
  float v = __bfloat162float(mlp_out[idx]) + g * __bfloat162float(shared_out[idx]);
  mlp_out[idx] = __float2bfloat16_rn(v);
}

cudaError_t generic_sigmoid_scalar_gate_add_bf16(
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* gate_logit,
    __nv_bfloat16* mlp_out,
    int M,
    int H,
    cudaStream_t stream) {
  if (M <= 0 || H <= 0) return cudaErrorInvalidValue;
  int64_t total = static_cast<int64_t>(M) * H;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  generic_sigmoid_scalar_gate_add_bf16_kernel<<<blocks, threads, 0, stream>>>(
      shared_out, gate_logit, mlp_out, total, H);
  return cudaGetLastError();
}

__global__ void generic_ple_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ key_normed,
    const __nv_bfloat16* __restrict__ query_normed,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ gated_val_out,
    int hc_count,
    int H,
    float inv_sqrt_h) {
  int c = blockIdx.x;
  int m = blockIdx.y;
  size_t kq_off = (static_cast<size_t>(m) * hc_count + c) * H;
  size_t v_off = static_cast<size_t>(m) * H;
  float dot = 0.0f;
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    dot = fmaf(__bfloat162float(key_normed[kq_off + h]), __bfloat162float(query_normed[kq_off + h]), dot);
  }
  float g = block_reduce_sum(dot) * inv_sqrt_h;
  float gs = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
  float sg = qwen4_sigmoidf(gs);
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    gated_val_out[kq_off + h] = __float2bfloat16_rn(sg * __bfloat162float(value[v_off + h]));
  }
}

cudaError_t generic_ple_gate_bf16(
    const __nv_bfloat16* key_normed,
    const __nv_bfloat16* query_normed,
    const __nv_bfloat16* value,
    __nv_bfloat16* gated_val_out,
    int M,
    int hc_count,
    int H,
    cudaStream_t stream) {
  if (M <= 0 || hc_count <= 0 || H <= 0) return cudaErrorInvalidValue;
  dim3 grid(hc_count, M);
  int threads = 256;
  generic_ple_gate_bf16_kernel<<<grid, threads, 0, stream>>>(
      key_normed, query_normed, value, gated_val_out, hc_count, H,
      rsqrtf(static_cast<float>(H)));
  return cudaGetLastError();
}

// QSA key compression kernel: single-block-per-chunk safe ordering via sequential flush.
// Grid: 1 block per thread-group of dims? No, flush completed groups sequentially in 1 CTA (fast since M <= 256).
__global__ void generic_qsa_update_keys_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ idx_k_tail,
    __nv_bfloat16* __restrict__ idx_k_cache,
    int M,
    int start_pos,
    int D_idx,
    int rotary_dim,
    int compress_ratio,
    int max_groups,
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  extern __shared__ float smem_qsa[];  // D_idx floats
  int eff_rot = (rotary_dim > 0 && rotary_dim < D_idx) ? rotary_dim : D_idx;
  int half_r = eff_rot >> 1;
  int base_pos = d_pos_opt ? *d_pos_opt : start_pos;

  for (int m = 0; m < M; ++m) {
    int pos = base_pos + m;
    int t_slot = pos % compress_ratio;
    for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
      idx_k_tail[static_cast<size_t>(t_slot) * D_idx + d] = k_idx[static_cast<size_t>(m) * D_idx + d];
    }
    __syncthreads();
    if (t_slot == compress_ratio - 1) {
      int g = pos / compress_ratio;
      if (g >= 0 && g < max_groups) {
        int g_start_pos = g * compress_ratio;
        float inv_r = 1.0f / static_cast<float>(compress_ratio);
        float sq = 0.0f;
        for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
          float acc = 0.0f;
          for (int r = 0; r < compress_ratio; ++r) {
            acc += __bfloat162float(idx_k_tail[static_cast<size_t>(r) * D_idx + d]);
          }
          float mv = acc * inv_r;
          smem_qsa[d] = mv;
          sq += mv * mv;
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D_idx) + eps);
        for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
          float w = (k_norm_w != nullptr) ? (1.0f + __bfloat162float(k_norm_w[d])) : 1.0f;
          smem_qsa[d] = smem_qsa[d] * inv_rms * w;
        }
        __syncthreads();
        __nv_bfloat16* g_dst = idx_k_cache + static_cast<size_t>(g) * D_idx;
        for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
          float x0 = smem_qsa[j];
          float x1 = smem_qsa[j + half_r];
          float c = 1.0f, s = 0.0f;
          if (inv_freq != nullptr) {
            float ang = static_cast<float>(g_start_pos) * inv_freq[j];
            c = cosf(ang);
            s = sinf(ang);
          }
          g_dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
          g_dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
        for (int d = eff_rot + threadIdx.x; d < D_idx; d += blockDim.x) {
          g_dst[d] = __float2bfloat16_rn(smem_qsa[d]);
        }
        __syncthreads();
      }
    }
  }
}

__global__ void generic_qsa_update_keys_parallel_kernel(
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const __nv_bfloat16* __restrict__ idx_k_tail,
    __nv_bfloat16* __restrict__ idx_k_cache,
    int first_g,
    int start_pos,
    int D_idx,
    int rotary_dim,
    int compress_ratio,
    float eps) {
  extern __shared__ float smem_qsa[];  // D_idx floats
  const int g = first_g + blockIdx.x;
  const int g_start_pos = g * compress_ratio;
  const int eff_rot = (rotary_dim > 0 && rotary_dim < D_idx) ? rotary_dim : D_idx;
  const int half_r = eff_rot >> 1;
  const float inv_r = 1.0f / static_cast<float>(compress_ratio);
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
    float acc = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
      int p = g_start_pos + r;
      __nv_bfloat16 bv = (p < start_pos)
          ? idx_k_tail[static_cast<size_t>(r) * D_idx + d]
          : k_idx[static_cast<size_t>(p - start_pos) * D_idx + d];
      acc += __bfloat162float(bv);
    }
    float mv = acc * inv_r;
    smem_qsa[d] = mv;
    sq += mv * mv;
  }
  float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D_idx) + eps);
  for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
    float w = (k_norm_w != nullptr) ? (1.0f + __bfloat162float(k_norm_w[d])) : 1.0f;
    smem_qsa[d] = smem_qsa[d] * inv_rms * w;
  }
  __syncthreads();
  __nv_bfloat16* g_dst = idx_k_cache + static_cast<size_t>(g) * D_idx;
  for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
    float x0 = smem_qsa[j];
    float x1 = smem_qsa[j + half_r];
    float c = 1.0f, s = 0.0f;
    if (inv_freq != nullptr) {
      float ang = static_cast<float>(g_start_pos) * inv_freq[j];
      c = cosf(ang);
      s = sinf(ang);
    }
    g_dst[j] = __float2bfloat16_rn(x0 * c - x1 * s);
    g_dst[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
  for (int d = eff_rot + threadIdx.x; d < D_idx; d += blockDim.x) {
    g_dst[d] = __float2bfloat16_rn(smem_qsa[d]);
  }
}

__global__ void generic_qsa_update_tail_kernel(
    const __nv_bfloat16* __restrict__ k_idx,
    __nv_bfloat16* __restrict__ idx_k_tail,
    int M,
    int start_pos,
    int D_idx,
    int compress_ratio) {
  const int copy_n = min(M, compress_ratio);
  for (int i = 0; i < copy_n; ++i) {
    int m = M - copy_n + i;
    int t_slot = (start_pos + m) % compress_ratio;
    for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
      idx_k_tail[static_cast<size_t>(t_slot) * D_idx + d] = k_idx[static_cast<size_t>(m) * D_idx + d];
    }
  }
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || D_idx <= 0 || compress_ratio <= 0 || max_groups <= 0) return cudaErrorInvalidValue;
  int threads = (D_idx >= 256) ? 128 : 64;
  if (M >= 16 && d_pos_opt == nullptr) {
    int first_g = start_pos / compress_ratio;
    int last_g_excl = std::min(max_groups, (start_pos + M) / compress_ratio);
    int n_done = std::max(0, last_g_excl - first_g);
    if (n_done > 0) {
      size_t smem = static_cast<size_t>(D_idx) * sizeof(float);
      generic_qsa_update_keys_parallel_kernel<<<n_done, threads, smem, stream>>>(
          k_idx, k_norm_w, inv_freq, idx_k_tail, idx_k_cache,
          first_g, start_pos, D_idx, rotary_dim, compress_ratio, eps);
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
    }
    generic_qsa_update_tail_kernel<<<1, threads, 0, stream>>>(
        k_idx, idx_k_tail, M, start_pos, D_idx, compress_ratio);
    return cudaGetLastError();
  }
  size_t smem = static_cast<size_t>(D_idx) * sizeof(float);
  generic_qsa_update_keys_bf16_kernel<<<1, threads, smem, stream>>>(
      k_idx, k_norm_w, inv_freq, idx_k_tail, idx_k_cache,
      M, start_pos, D_idx, rotary_dim, compress_ratio, max_groups, eps, d_pos_opt);
  return cudaGetLastError();
}

// QSA score + exact iterative top-k group selection (1 block per query row m).
__global__ void generic_qsa_score_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const float* __restrict__ inv_freq,
    float* __restrict__ d_scores,
    int start_pos,
    int n_q_heads,
    int D_idx,
    int rotary_dim,
    int compress_ratio,
    int group_budget,
    int max_groups,
    int per_split,
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  int m = blockIdx.x;
  int split = blockIdx.y;
  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int n_complete = min(max_groups, (q_pos + 1) / compress_ratio);
  if (n_complete <= group_budget) return;

  int g_start = split * per_split;
  if (g_start >= n_complete) return;
  int g_end = min(n_complete, g_start + per_split);

  int eff_rot = (rotary_dim > 0 && rotary_dim < D_idx) ? rotary_dim : D_idx;
  int half_r = eff_rot >> 1;
  float inv_sqrt_d = rsqrtf(static_cast<float>(D_idx));

  extern __shared__ float smem_q[];  // n_q_heads * D_idx floats
  for (int h = 0; h < n_q_heads; ++h) {
    const __nv_bfloat16* qh = q_idx + (static_cast<size_t>(m) * n_q_heads + h) * D_idx;
    float* sh = smem_q + h * D_idx;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
      float v = __bfloat162float(qh[d]);
      sh[d] = v;
      sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D_idx) + eps);
    for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
      float w = (q_norm_w != nullptr) ? (1.0f + __bfloat162float(q_norm_w[d])) : 1.0f;
      sh[d] = sh[d] * inv_rms * w;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
      float x0 = sh[j];
      float x1 = sh[j + half_r];
      float c = 1.0f, s = 0.0f;
      if (inv_freq != nullptr) {
        float ang = static_cast<float>(q_pos) * inv_freq[j];
        c = cosf(ang);
        s = sinf(ang);
      }
      sh[j] = x0 * c - x1 * s;
      sh[j + half_r] = x1 * c + x0 * s;
    }
    __syncthreads();
  }

  float* sc_row = d_scores + static_cast<size_t>(m) * max_groups;
  if ((D_idx & 7) == 0) {
    int d_vec = D_idx >> 3;
    for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
      const uint4* kg_u4 = reinterpret_cast<const uint4*>(idx_k_cache + static_cast<size_t>(g) * D_idx);
      float sum_relu = 0.0f;
      if (n_q_heads == 4) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const float* s0 = smem_q;
        const float* s1 = smem_q + D_idx;
        const float* s2 = smem_q + 2 * D_idx;
        const float* s3 = smem_q + 3 * D_idx;
        for (int dv = 0; dv < d_vec; ++dv) {
          uint4 raw = kg_u4[dv];
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
          int b = dv << 3;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 kv = __bfloat1622float2(b2[j]);
            int o = b + (j << 1);
            d0 = fmaf(s0[o], kv.x, fmaf(s0[o + 1], kv.y, d0));
            d1 = fmaf(s1[o], kv.x, fmaf(s1[o + 1], kv.y, d1));
            d2 = fmaf(s2[o], kv.x, fmaf(s2[o + 1], kv.y, d2));
            d3 = fmaf(s3[o], kv.x, fmaf(s3[o + 1], kv.y, d3));
          }
        }
        sum_relu = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      } else {
        for (int h = 0; h < n_q_heads; ++h) {
          const float* sh = smem_q + h * D_idx;
          float dot = 0.0f;
          for (int dv = 0; dv < d_vec; ++dv) {
            uint4 raw = kg_u4[dv];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            int b = dv << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 kv = __bfloat1622float2(b2[j]);
              int o = b + (j << 1);
              dot = fmaf(sh[o], kv.x, fmaf(sh[o + 1], kv.y, dot));
            }
          }
          if (dot > 0.0f) sum_relu += dot;
        }
      }
      sc_row[g] = sum_relu * inv_sqrt_d;
    }
  } else {
    for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
      const __nv_bfloat16* kg = idx_k_cache + static_cast<size_t>(g) * D_idx;
      float sum_relu = 0.0f;
      for (int h = 0; h < n_q_heads; ++h) {
        const float* sh = smem_q + h * D_idx;
        float dot = 0.0f;
        for (int d = 0; d < D_idx; ++d) {
          dot = fmaf(sh[d], __bfloat162float(kg[d]), dot);
        }
        if (dot > 0.0f) sum_relu += dot;
      }
      sc_row[g] = sum_relu * inv_sqrt_d;
    }
  }
}

__device__ __forceinline__ uint32_t qsa_score_to_key(float v) {
  return (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
}

// Per-device BF16 scratch for normalized+RoPE'd QSA queries (64 KB for Qwen4 kQsaBatch=64).
struct QsaQScratch {
  __nv_bfloat16* buf = nullptr;
  size_t cap_elems = 0;
};
static QsaQScratch g_qsa_q_scratch[kSdpaMaxDevices];

static __nv_bfloat16* ensure_qsa_q_scratch(size_t need_elems) {
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= kSdpaMaxDevices) return nullptr;
  auto& st = g_qsa_q_scratch[dev];
  if (st.buf && st.cap_elems >= need_elems) return st.buf;
  if (st.buf) cudaFree(st.buf);
  st.buf = nullptr;
  st.cap_elems = 0;
  if (cudaMalloc(&st.buf, need_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
    st.buf = nullptr;
    return nullptr;
  }
  st.cap_elems = need_elems;
  return st.buf;
}

// Pre-normalize + RoPE QSA query heads into BF16 [M, n_q_heads, D_idx].
__global__ void generic_qsa_prep_q_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    int start_pos,
    int n_q_heads,
    int D_idx,
    int rotary_dim,
    float eps) {
  int m = blockIdx.x;
  int h = blockIdx.y;
  int q_pos = start_pos + m;
  const __nv_bfloat16* qh = q_idx + (static_cast<size_t>(m) * n_q_heads + h) * D_idx;
  __nv_bfloat16* oh = q_out + (static_cast<size_t>(m) * n_q_heads + h) * D_idx;
  extern __shared__ float s_q[];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
    float v = __bfloat162float(qh[d]);
    s_q[d] = v;
    sq += v * v;
  }
  float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D_idx) + eps);
  for (int d = threadIdx.x; d < D_idx; d += blockDim.x) {
    float w = (q_norm_w != nullptr) ? (1.0f + __bfloat162float(q_norm_w[d])) : 1.0f;
    s_q[d] = s_q[d] * inv_rms * w;
  }
  __syncthreads();
  int eff_rot = (rotary_dim > 0 && rotary_dim < D_idx) ? rotary_dim : D_idx;
  int half_r = eff_rot >> 1;
  for (int j = threadIdx.x; j < half_r; j += blockDim.x) {
    float x0 = s_q[j];
    float x1 = s_q[j + half_r];
    float c = 1.0f, s = 0.0f;
    if (inv_freq != nullptr) {
      float ang = static_cast<float>(q_pos) * inv_freq[j];
      c = cosf(ang);
      s = sinf(ang);
    }
    oh[j] = __float2bfloat16_rn(x0 * c - x1 * s);
    oh[j + half_r] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
  for (int d = eff_rot + threadIdx.x; d < D_idx; d += blockDim.x) {
    oh[d] = __float2bfloat16_rn(s_q[d]);
  }
}

// BF16-MMA tiled QSA scorer: D_idx=128, n_q_heads=4, 4 warps (1 warp per Q-head),
// M_tile=16 query rows sharing each [TILE_G=32, 128] idx_k_cache tile.
// Cuts L2/DRAM traffic 16x and replaces scalar FP32 FMAs with Tensor Core m16n8k16 MMA.
__global__ void generic_qsa_score_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_prep,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ d_scores,
    int M,
    int start_pos,
    int compress_ratio,
    int group_budget,
    int max_groups,
    int g_per_cta) {
  constexpr int D_IDX = 128;
  constexpr int N_H = 4;
  constexpr int TILE_G = 32;
  constexpr int D_STEPS = D_IDX / 16;   // 8
  constexpr int N_TILES = TILE_G / 8;   // 4

  int m_base = blockIdx.y * 16;
  int g_cta_base = blockIdx.x * g_per_cta;
  int m_last = min(M - 1, m_base + 15);
  int max_nc = min(max_groups, (start_pos + m_last + 1) / compress_ratio);
  if (max_nc <= group_budget || g_cta_base >= max_nc) return;
  int g_cta_end = min(max_nc, g_cta_base + g_per_cta);

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_G][D_IDX + 8];
  __shared__ float sH[N_H][16][TILE_G];

  int h = threadIdx.x >> 5;  // warp == Q-head (0..3)
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int rn = lane & 7;
  int tile_id = lane >> 3;

  int r0 = group;
  int r1 = group + 8;
  int m0 = m_base + r0;
  int m1 = m_base + r1;
  bool valid0 = (m0 < M);
  bool valid1 = (m1 < M);
  int nc0 = valid0 ? min(max_groups, (start_pos + m0 + 1) / compress_ratio) : 0;
  int nc1 = valid1 ? min(max_groups, (start_pos + m1 + 1) / compress_ratio) : 0;
  bool need0 = (nc0 > group_budget);
  bool need1 = (nc1 > group_budget);

  // Load this warp's [16, 128] Q slice into MMA A registers (reused across all g tiles).
  auto ld_q2 = [&](bool valid, int m, int col) -> uint32_t {
    if (!valid) return 0u;
    return *reinterpret_cast<const uint32_t*>(
        q_prep + (static_cast<size_t>(m) * N_H + h) * D_IDX + col);
  };
  uint32_t a_reg[D_STEPS][4];
  #pragma unroll
  for (int ks = 0; ks < D_STEPS; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = ld_q2(valid0 && need0, m0, col);
    a_reg[ks][1] = ld_q2(valid1 && need1, m1, col);
    a_reg[ks][2] = ld_q2(valid0 && need0, m0, col + 8);
    a_reg[ks][3] = ld_q2(valid1 && need1, m1, col + 8);
  }

  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D_IDX));
  constexpr int VEC8_PER_ROW = D_IDX / 8;       // 16
  constexpr int TOTAL_VEC8 = TILE_G * VEC8_PER_ROW;  // 512

  for (int g_base = g_cta_base; g_base < g_cta_end; g_base += TILE_G) {
    int tile_len = min(TILE_G, g_cta_end - g_base);
    // Cooperative uint4 load of [TILE_G, 128] idx_k_cache into sK.
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += 128) {
      int tg = idx / VEC8_PER_ROW;
      int d0 = (idx % VEC8_PER_ROW) * 8;
      if (tg < tile_len) {
        *reinterpret_cast<uint4*>(&sK[tg][d0]) =
            *reinterpret_cast<const uint4*>(
                idx_k_cache + static_cast<size_t>(g_base + tg) * D_IDX + d0);
      } else {
        *reinterpret_cast<uint4*>(&sK[tg][d0]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < D_STEPS; ++ks) {
      int kcol = ks * 16 + kc0;
      uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
      g_ldm_x4(b00, b01, b02, b03, &sK[kr0][kcol]);
      g_ldm_x4(b10, b11, b12, b13, &sK[16 + kr0][kcol]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b02, b03);
      g_mma_bf16_m16n8k16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b10, b11);
      g_mma_bf16_m16n8k16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b12, b13);
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      int col = nt * 8 + tid * 2;
      sH[h][r0][col + 0] = fmaxf(acc[nt][0], 0.0f);
      sH[h][r0][col + 1] = fmaxf(acc[nt][1], 0.0f);
      sH[h][r1][col + 0] = fmaxf(acc[nt][2], 0.0f);
      sH[h][r1][col + 1] = fmaxf(acc[nt][3], 0.0f);
    }
    __syncthreads();

    // All 128 threads sum the 4 heads across 16*32=512 (r, g) entries (4 entries/thread).
    for (int idx = threadIdx.x; idx < 16 * TILE_G; idx += 128) {
      int r = idx / TILE_G;
      int tg = idx - r * TILE_G;
      if (tg < tile_len) {
        int m = m_base + r;
        int g = g_base + tg;
        if (m < M) {
          int nc = min(max_groups, (start_pos + m + 1) / compress_ratio);
          if (nc > group_budget && g < nc) {
            float sum = sH[0][r][tg] + sH[1][r][tg] + sH[2][r][tg] + sH[3][r][tg];
            d_scores[static_cast<size_t>(m) * max_groups + g] = sum * inv_sqrt_d;
          }
        }
      }
    }
    __syncthreads();
  }
}

// Exact parallel 256-thread descending bucket picker (256x fewer serial steps).
template <int NB>
__device__ __forceinline__ void qsa_radix_pick_bucket(
    const uint32_t* hist,
    uint32_t target,
    uint32_t& s_bucket,
    uint32_t& s_rem) {
  constexpr int CHUNK = NB / 256;
  __shared__ uint32_t wsum[8];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int hi = NB - 1 - tid * CHUNK;
  const int lo = hi - CHUNK + 1;
  uint32_t my_sum = 0u;
  #pragma unroll
  for (int b = hi; b >= lo; --b) my_sum += hist[b];
  uint32_t pref = my_sum;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, pref, off);
    if (lane >= off) pref += up;
  }
  if (lane == 31) wsum[wid] = pref;
  __syncthreads();
  uint32_t w_base = 0u;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < wid) w_base += wsum[w];
  }
  uint32_t incl = w_base + pref;
  uint32_t excl = incl - my_sum;
  if (excl < target && incl >= target) {
    uint32_t above = excl;
    for (int b = hi; b >= lo; --b) {
      uint32_t c = hist[b];
      if (above + c >= target) {
        s_bucket = static_cast<uint32_t>(b);
        s_rem = target - above;
        break;
      }
      above += c;
    }
  } else if (tid == 255 && incl < target) {
    s_bucket = 0u;
    s_rem = target - incl;
  }
  __syncthreads();
}

// Exact 3-stage non-negative IEEE-754 float radix select (11 / 11 / 9 bits -> 32-bit exact).
__global__ void generic_qsa_radix_topk_kernel(
    const float* __restrict__ d_scores,
    int32_t* __restrict__ d_sel_groups,
    int start_pos,
    int compress_ratio,
    int group_budget,
    int max_groups,
    const int32_t* __restrict__ d_pos_opt) {
  int m = blockIdx.x;
  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int n_complete = min(max_groups, (q_pos + 1) / compress_ratio);
  int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;
  if (n_complete <= group_budget) {
    for (int g = threadIdx.x; g < group_budget; g += blockDim.x) {
      sel_row[g] = (g < n_complete) ? g : -1;
    }
    return;
  }

  const float* sc_row = d_scores + static_cast<size_t>(m) * max_groups;
  __shared__ uint32_t hist[2048];
  __shared__ int32_t s_cand_g[2048];
  __shared__ uint32_t s_cand_k[2048];
  __shared__ uint32_t s_bucket;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_out;
  __shared__ uint32_t s_n_cand;

  if (threadIdx.x == 0) {
    s_out = 0u;
    s_n_cand = 0u;
  }

  // Stage 1: bits 30..20 (11 bits -> 2048 buckets). Compact b1 bucket into shared memory.
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0u;
  __syncthreads();
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t bk = qsa_score_to_key(sc_row[g]) >> 20;
    atomicAdd(&hist[bk], 1u);
  }
  __syncthreads();
  qsa_radix_pick_bucket<2048>(hist, static_cast<uint32_t>(group_budget), s_bucket, s_rem);
  uint32_t b1 = s_bucket;
  uint32_t rem1 = s_rem;
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t key = qsa_score_to_key(sc_row[g]);
    uint32_t bk = key >> 20;
    if (bk > b1) {
      uint32_t pos = atomicAdd(&s_out, 1u);
      sel_row[pos] = g;
    } else if (bk == b1 && rem1 > 0u) {
      uint32_t ci = atomicAdd(&s_n_cand, 1u);
      if (ci < 2048u) {
        s_cand_g[ci] = g;
        s_cand_k[ci] = key;
      }
    }
  }
  __syncthreads();
  if (rem1 == 0u) return;

  // Fast shared-memory Stage 2 & Stage 3 (zero DRAM reads when candidate bucket <= 2048).
  if (s_n_cand <= 2048u) {
    const uint32_t nc = s_n_cand;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < nc; i += blockDim.x) {
      atomicAdd(&hist[(s_cand_k[i] >> 9) & 0x7FFu], 1u);
    }
    __syncthreads();
    qsa_radix_pick_bucket<2048>(hist, rem1, s_bucket, s_rem);
    uint32_t b2 = s_bucket;
    uint32_t rem2 = s_rem;
    for (uint32_t i = threadIdx.x; i < nc; i += blockDim.x) {
      if (((s_cand_k[i] >> 9) & 0x7FFu) > b2) {
        uint32_t pos = atomicAdd(&s_out, 1u);
        sel_row[pos] = s_cand_g[i];
      }
    }
    __syncthreads();
    if (rem2 == 0u) return;

    uint32_t prefix22 = (b1 << 20) | (b2 << 9);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < nc; i += blockDim.x) {
      uint32_t key = s_cand_k[i];
      if ((key & ~0x1FFu) == prefix22) {
        atomicAdd(&hist[key & 0x1FFu], 1u);
      }
    }
    __syncthreads();
    qsa_radix_pick_bucket<512>(hist, rem2, s_bucket, s_rem);
    uint32_t b3 = s_bucket;
    uint32_t rem3 = s_rem;
    for (uint32_t i = threadIdx.x; i < nc; i += blockDim.x) {
      uint32_t key = s_cand_k[i];
      if ((key & ~0x1FFu) == prefix22 && (key & 0x1FFu) > b3) {
        uint32_t pos = atomicAdd(&s_out, 1u);
        sel_row[pos] = s_cand_g[i];
      }
    }
    __syncthreads();
    // Deterministic lowest-g tie-break using warp 0 ballot scan in ascending g order.
    if (rem3 > 0u) {
      uint32_t tie_key = prefix22 | b3;
      if (threadIdx.x < 32) {
        uint32_t taken = 0u;
        uint32_t base_out = s_out;
        for (int base = 0; base < n_complete && taken < rem3; base += 32) {
          int g = base + threadIdx.x;
          bool is_tie = (g < n_complete) && (qsa_score_to_key(sc_row[g]) == tie_key);
          uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
          uint32_t rank = __popc(mask & ((1u << threadIdx.x) - 1u));
          if (is_tie && (taken + rank) < rem3) {
            sel_row[base_out + taken + rank] = g;
          }
          taken += __popc(mask);
        }
      }
    }
    return;
  }

  // Fallback DRAM Stage 2 & Stage 3 when >2048 candidates share the same top-11-bit bucket.
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0u;
  __syncthreads();
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t key = qsa_score_to_key(sc_row[g]);
    if ((key >> 20) == b1) {
      atomicAdd(&hist[(key >> 9) & 0x7FFu], 1u);
    }
  }
  __syncthreads();
  qsa_radix_pick_bucket<2048>(hist, rem1, s_bucket, s_rem);
  uint32_t b2 = s_bucket;
  uint32_t rem2 = s_rem;
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t key = qsa_score_to_key(sc_row[g]);
    if ((key >> 20) == b1 && ((key >> 9) & 0x7FFu) > b2) {
      uint32_t pos = atomicAdd(&s_out, 1u);
      sel_row[pos] = g;
    }
  }
  __syncthreads();

  // Stage 3: bits 8..0 (9 bits -> 512 buckets), filtered to prefix22.
  uint32_t prefix22 = (b1 << 20) | (b2 << 9);
  for (int i = threadIdx.x; i < 512; i += blockDim.x) hist[i] = 0u;
  __syncthreads();
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t key = qsa_score_to_key(sc_row[g]);
    if ((key & ~0x1FFu) == prefix22) {
      atomicAdd(&hist[key & 0x1FFu], 1u);
    }
  }
  __syncthreads();
  qsa_radix_pick_bucket<512>(hist, rem2, s_bucket, s_rem);
  uint32_t b3 = s_bucket;
  uint32_t rem3 = s_rem;
  for (int g = threadIdx.x; g < n_complete; g += blockDim.x) {
    uint32_t key = qsa_score_to_key(sc_row[g]);
    if ((key & ~0x1FFu) == prefix22 && (key & 0x1FFu) > b3) {
      uint32_t pos = atomicAdd(&s_out, 1u);
      sel_row[pos] = g;
    }
  }
  __syncthreads();

  // Deterministic exact-tie emission for remaining rem3 elements matching (prefix22 | b3) in ascending g order.
  if (rem3 > 0u) {
    uint32_t tie_key = prefix22 | b3;
    if (threadIdx.x < 32) {
      uint32_t taken = 0u;
      uint32_t base_out = s_out;
      for (int base = 0; base < n_complete && taken < rem3; base += 32) {
        int g = base + threadIdx.x;
        bool is_tie = (g < n_complete) && (qsa_score_to_key(sc_row[g]) == tie_key);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
        uint32_t rank = __popc(mask & ((1u << threadIdx.x) - 1u));
        if (is_tie && (taken + rank) < rem3) {
          sel_row[base_out + taken + rank] = g;
        }
        taken += __popc(mask);
      }
    }
  }
}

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
    const int32_t* d_pos_opt) {
  if (M <= 0 || n_q_heads <= 0 || D_idx <= 0 || compress_ratio <= 0 ||
      group_budget <= 0 || max_groups <= 0) {
    return cudaErrorInvalidValue;
  }
  int threads = 256;
  int est_groups = d_pos_opt ? max_groups : std::min(max_groups, (start_pos + M) / compress_ratio);
  static const bool qsa_scalar_only =
      (std::getenv("SMIDDY_QSA_SCALAR") && std::string(std::getenv("SMIDDY_QSA_SCALAR")) == "1");
  __nv_bfloat16* q_prep = nullptr;
  if (!qsa_scalar_only && d_pos_opt == nullptr && M >= 16 && D_idx == 128 &&
      n_q_heads == 4 && est_groups > group_budget) {
    q_prep = ensure_qsa_q_scratch(static_cast<size_t>(M) * n_q_heads * D_idx);
  }
  if (q_prep != nullptr) {
    size_t prep_smem = static_cast<size_t>(D_idx) * sizeof(float);
    generic_qsa_prep_q_bf16_kernel<<<dim3(M, n_q_heads), 128, prep_smem, stream>>>(
        q_idx, q_norm_w, inv_freq, q_prep, start_pos, n_q_heads, D_idx, rotary_dim, eps);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
    int g_per_cta = (est_groups >= 4096) ? 128 : ((est_groups >= 1024) ? 64 : 32);
    dim3 grid((est_groups + g_per_cta - 1) / g_per_cta, (M + 15) / 16);
    generic_qsa_score_mma_bf16_kernel<<<grid, 128, 0, stream>>>(
        q_prep, idx_k_cache, d_scores, M, start_pos, compress_ratio, group_budget, max_groups, g_per_cta);
  } else {
    int n_splits = (M <= 8)
        ? std::min(64, std::max(1, (est_groups + 255) / 256))
        : std::min(64, std::max(1, std::min((est_groups + 255) / 256, (256 + M - 1) / M)));
    int per_split = std::max(1, (est_groups + n_splits - 1) / n_splits);
    size_t smem = static_cast<size_t>(n_q_heads) * D_idx * sizeof(float);
    generic_qsa_score_bf16_kernel<<<dim3(M, n_splits), threads, smem, stream>>>(
        q_idx, q_norm_w, idx_k_cache, inv_freq, d_scores,
        start_pos, n_q_heads, D_idx, rotary_dim, compress_ratio, group_budget, max_groups, per_split, eps, d_pos_opt);
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) return ce;
  generic_qsa_radix_topk_kernel<<<M, threads, 0, stream>>>(
      d_scores, d_sel_groups, start_pos, compress_ratio, group_budget, max_groups, d_pos_opt);
  return cudaGetLastError();
}

// GQA-shared Sparse SDPA (attends over selected compressed groups + unfinished tail tokens).
// Supports BF16 (0), INT8 (1), and Q4 (2) KV caches with cooperative 128-bit gathers shared across
// up to 8 Q-heads per KV-head, plus Split-K FlashDecoding for decode (M <= 9).
template <int VEC_PAIRS, int KV_MODE>
__global__ void generic_sdpa_sparse_gqa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const void* __restrict__ k_scale_v,
    const void* __restrict__ v_scale_v,
    const int32_t* __restrict__ d_sel_groups,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  constexpr int BK = (D <= 128) ? 16 : ((D == 256) ? 8 : 4);
  constexpr int ROW_ELEMS = (KV_MODE == 2) ? (D / 2) : D;
  constexpr int N_SC = D >> 5;
  using KVT = typename std::conditional<KV_MODE == 0, __nv_bfloat16,
              typename std::conditional<KV_MODE == 1, int8_t, uint8_t>::type>::type;
  constexpr int VEC16_PER_ROW = (ROW_ELEMS * static_cast<int>(sizeof(KVT))) / 16;
  constexpr int VEC16_PER_TILE = BK * VEC16_PER_ROW;

  __shared__ __align__(16) KVT sK[BK][ROW_ELEMS];
  __shared__ __align__(16) KVT sV[BK][ROW_ELEMS];
  __shared__ int32_t s_pos[BK];
  __shared__ float sKs_i8[KV_MODE == 1 ? BK : 1];
  __shared__ float sVs_i8[KV_MODE == 1 ? BK : 1];
  __shared__ uint16_t sKs_q4[KV_MODE == 2 ? BK : 1][KV_MODE == 2 ? N_SC : 1];
  __shared__ uint16_t sVs_q4[KV_MODE == 2 ? BK : 1][KV_MODE == 2 ? N_SC : 1];

  int gqa = Hq / Hkv;
  int groups_per_kvh = (gqa + 7) / 8;
  int hkv = blockIdx.x / groups_per_kvh;
  int grp = blockIdx.x % groups_per_kvh;
  int split = blockIdx.y;
  int m = blockIdx.z;

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int hq_local = grp * 8 + wid;
  int hq = hkv * gqa + hq_local;
  bool valid_head = (hq_local < gqa && hq < Hq);

  int q_pos = (d_pos_opt ? *d_pos_opt : start_pos) + m;
  int n_complete = (q_pos + 1) / compress_ratio;
  int tail_start = n_complete * compress_ratio;
  int tail_n = (q_pos + 1) - tail_start;
  int grp_tokens = group_budget * compress_ratio;
  int total_k = grp_tokens + tail_n;
  int chunk = (total_k > 0) ? ((total_k + num_splits - 1) / num_splits) : 0;
  int idx_begin = split * chunk;
  int idx_end = min(total_k, idx_begin + chunk);

  size_t ml_idx = (static_cast<size_t>(m) * Hq + hq) * num_splits + split;
  if (idx_begin >= idx_end) {
    if (valid_head) {
      if (num_splits > 1) {
        if (lane == 0) part_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
      } else {
        float zero[E];
        #pragma unroll
        for (int i = 0; i < E; ++i) zero[i] = 0.0f;
        store_f32_vec_as_bf16<VEC_PAIRS>(out + (static_cast<size_t>(m) * Hq + hq) * D, lane, zero, 0.0f);
      }
    }
    return;
  }

  float q_reg[E];
  float acc[E];
  if (valid_head) {
    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(m) * Hq + hq) * D;
    load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
      q_reg[i] *= scale;
      acc[i] = 0.0f;
    }
  }

  const int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;
  const KVT* k_base = reinterpret_cast<const KVT*>(k_cache_v);
  const KVT* v_base = reinterpret_cast<const KVT*>(v_cache_v);
  const float* k_sc_f = reinterpret_cast<const float*>(k_scale_v);
  const float* v_sc_f = reinterpret_cast<const float*>(v_scale_v);
  const uint16_t* k_sc_u16 = reinterpret_cast<const uint16_t*>(k_scale_v);
  const uint16_t* v_sc_u16 = reinterpret_cast<const uint16_t*>(v_scale_v);

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int tile_idx = idx_begin; tile_idx < idx_end; tile_idx += BK) {
    int tile_len = min(BK, idx_end - tile_idx);
    if (threadIdx.x < BK) {
      int p = -1;
      if (threadIdx.x < tile_len) {
        int idx = tile_idx + threadIdx.x;
        if (idx < grp_tokens) {
          int g_slot = idx / compress_ratio;
          int g_off = idx - g_slot * compress_ratio;
          int g_id = sel_row[g_slot];
          if (g_id >= 0) p = g_id * compress_ratio + g_off;
        } else {
          p = tail_start + (idx - grp_tokens);
        }
        if (p < 0 || p > q_pos || p >= cache_cap) p = -1;
      }
      s_pos[threadIdx.x] = p;
    }
    __syncthreads();

    uint4* sK_u4 = reinterpret_cast<uint4*>(&sK[0][0]);
    uint4* sV_u4 = reinterpret_cast<uint4*>(&sV[0][0]);
    for (int vi = threadIdx.x; vi < VEC16_PER_TILE; vi += blockDim.x) {
      int r = vi / VEC16_PER_ROW;
      int c = vi % VEC16_PER_ROW;
      int p = (r < tile_len) ? s_pos[r] : -1;
      if (p >= 0) {
        size_t row_off = (static_cast<size_t>(p) * Hkv + hkv) * VEC16_PER_ROW + c;
        sK_u4[vi] = reinterpret_cast<const uint4*>(k_base)[row_off];
        sV_u4[vi] = reinterpret_cast<const uint4*>(v_base)[row_off];
      }
    }
    if constexpr (KV_MODE == 1) {
      if (threadIdx.x < tile_len) {
        int p = s_pos[threadIdx.x];
        if (p >= 0) {
          size_t sc_idx = static_cast<size_t>(p) * Hkv + hkv;
          sKs_i8[threadIdx.x] = k_sc_f[sc_idx];
          sVs_i8[threadIdx.x] = v_sc_f[sc_idx];
        }
      }
    } else if constexpr (KV_MODE == 2) {
      int total_sc = tile_len * N_SC;
      for (int si = threadIdx.x; si < total_sc; si += blockDim.x) {
        int r = si / N_SC;
        int g = si - r * N_SC;
        int p = s_pos[r];
        if (p >= 0) {
          size_t sc_idx = (static_cast<size_t>(p) * Hkv + hkv) * N_SC + g;
          sKs_q4[r][g] = k_sc_u16[sc_idx];
          sVs_q4[r][g] = v_sc_u16[sc_idx];
        }
      }
    }
    __syncthreads();

    if (valid_head) {
      for (int bk = 0; bk < tile_len; ++bk) {
        if (s_pos[bk] < 0) continue;
        float k_reg[E], v_reg[E];
        if constexpr (KV_MODE == 2) {
          load_q4_vec_as_f32<VEC_PAIRS>(&sK[bk][0], &sKs_q4[bk][0], lane, k_reg);
        } else if constexpr (KV_MODE == 1) {
          load_i8_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        } else {
          load_bf16_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if constexpr (KV_MODE == 1) dot *= sKs_i8[bk];

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        float pv = (KV_MODE == 1) ? (beta * sVs_i8[bk]) : beta;
        if constexpr (KV_MODE == 2) {
          load_q4_vec_as_f32<VEC_PAIRS>(&sV[bk][0], &sVs_q4[bk][0], lane, v_reg);
        } else if constexpr (KV_MODE == 1) {
          load_i8_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        } else {
          load_bf16_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        }
        #pragma unroll
        for (int i = 0; i < E; ++i) acc[i] = fmaf(pv, v_reg[i], acc[i] * alpha);
      }
    }
    __syncthreads();
  }

  if (valid_head) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (num_splits > 1) {
      if (lane == 0) part_ml[ml_idx] = make_float2(m_i, l_i);
      float* po = part_o + ml_idx * D;
      #pragma unroll
      for (int p = 0; p < VEC_PAIRS; ++p) {
        int base = p * 64 + lane * 2;
        po[base + 0] = acc[2 * p + 0] * inv_l;
        po[base + 1] = acc[2 * p + 1] * inv_l;
      }
    } else {
      __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
      store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
    }
  }
}

template <int D, int TILE_K, int KV_MODE>
__device__ __forceinline__ void g_load_kv_tile_indexed(
    __nv_bfloat16 (&dst)[TILE_K][D + 8],
    const void* cache_v,
    const void* scale_v,
    int hkv,
    int Hkv,
    const int32_t* s_pos,
    int tile_len) {
  constexpr int VEC8_PER_ROW = D / 8;
  constexpr int TOTAL_VEC8 = TILE_K * VEC8_PER_ROW;
  const uint4 z = make_uint4(0, 0, 0, 0);
  if constexpr (KV_MODE == 2) {
    const uint8_t* c_q4 = reinterpret_cast<const uint8_t*>(cache_v);
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(scale_v);
    constexpr int N_SC = D >> 5;
    constexpr int TOTAL_BLK = TILE_K * N_SC;
    for (int bi = threadIdx.x; bi < TOTAL_BLK; bi += blockDim.x) {
      int tk = bi / N_SC;
      int blk = bi % N_SC;
      int d0 = blk << 5;
      int p = (tk < tile_len) ? s_pos[tk] : -1;
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16[row_idx * N_SC + blk]));
        const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
        const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
        uint4 qv = *reinterpret_cast<const uint4*>(c_q4 + row_idx * (D >> 1) + (blk << 4));
        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          uint32_t u = words[w];
          uint32_t p0 = ((u & 0x0000000Fu) | ((u & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p1 = (((u >> 8) & 0x0000000Fu) | (((u >> 8) & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p2 = (((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p3 = (((u >> 24) & 0x0000000Fu) | (((u >> 24) & 0x000000F0u) << 12)) | 0x43004300u;
          __nv_bfloat162 out2[4] = {
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p0), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p1), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p2), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p3), k136), sc2),
          };
          *reinterpret_cast<uint4*>(&dst[tk][d0 + w * 8]) = *reinterpret_cast<const uint4*>(out2);
        }
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 0]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 8]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 16]) = z;
        *reinterpret_cast<uint4*>(&dst[tk][d0 + 24]) = z;
      }
    }
  } else if constexpr (KV_MODE == 1) {
    const int8_t* c_i8 = reinterpret_cast<const int8_t*>(cache_v);
    const float* scale_opt = reinterpret_cast<const float*>(scale_v);
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d0 = (idx % VEC8_PER_ROW) * 8;
      int p = (tk < tile_len) ? s_pos[tk] : -1;
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        float sc = scale_opt[row_idx];
        uint2 u = *reinterpret_cast<const uint2*>(c_i8 + row_idx * D + d0);
        const int8_t* sp = reinterpret_cast<const int8_t*>(&u);
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          out2[j] = __floats2bfloat162_rn(static_cast<float>(sp[2 * j + 0]) * sc,
                                          static_cast<float>(sp[2 * j + 1]) * sc);
        }
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = *reinterpret_cast<const uint4*>(out2);
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = z;
      }
    }
  } else {
    const __nv_bfloat16* c_bf = reinterpret_cast<const __nv_bfloat16*>(cache_v);
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d0 = (idx % VEC8_PER_ROW) * 8;
      int p = (tk < tile_len) ? s_pos[tk] : -1;
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        *reinterpret_cast<uint4*>(&dst[tk][d0]) =
            *reinterpret_cast<const uint4*>(c_bf + row_idx * D + d0);
      } else {
        *reinterpret_cast<uint4*>(&dst[tk][d0]) = z;
      }
    }
  }
}

// BF16-MMA GQA-packed QSA sparse prefill kernel (4 warps split D, up to 16 Q-heads per KV-head).
// Eliminates the 8x redundant Q4/I8 dequant and scalar FP32 inner loop of the warp kernel.
template <int D, int KV_MODE, bool GQA_GT8>
__global__ void generic_sdpa_sparse_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const void* __restrict__ k_scale_v,
    const void* __restrict__ v_scale_v,
    const int32_t* __restrict__ d_sel_groups,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale) {
  constexpr int TILE_K = (D >= 256) ? 16 : 32;
  constexpr int N_TILES_K = TILE_K / 8;    // 4 or 2
  constexpr int D_W = D / 4;               // 16, 32, 64, 128
  constexpr int D_STEPS_K = D_W / 16;      // 1, 2, 4, 8
  constexpr int D_TILES_O = D_W / 8;       // 2, 4, 8, 16
  constexpr int K_STEPS_PV = TILE_K / 16;  // 2 or 1
  constexpr bool SPLIT_KV = (D <= 256);
  constexpr int S_ROWS = GQA_GT8 ? 16 : 8;

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[SPLIT_KV ? TILE_K : 1][SPLIT_KV ? (D + 8) : 1];
  __shared__ float sS[4][S_ROWS][TILE_K];
  __shared__ int32_t s_pos[TILE_K];

  int hkv = blockIdx.x;
  int m = blockIdx.y;
  int gqa = Hq / Hkv;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int rn = lane & 7;
  int tile_id = lane >> 3;

  int r0 = group;
  int r1 = group + 8;
  int hq0 = hkv * gqa + r0;
  int hq1 = hkv * gqa + r1;
  bool valid0 = (r0 < gqa && hq0 < Hq);
  bool valid1 = GQA_GT8 && (r1 < gqa && hq1 < Hq);
  int d_warp_base = warp * D_W;

  int q_pos = start_pos + m;
  int n_complete = (q_pos + 1) / compress_ratio;
  int tail_start = n_complete * compress_ratio;
  int tail_n = (q_pos + 1) - tail_start;
  int grp_tokens = group_budget * compress_ratio;
  int total_k = grp_tokens + tail_n;
  const int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;

  float qs = scale * kLog2e;
  auto ld_q2 = [&](bool valid, int hq, int col) -> uint32_t {
    if (!valid) return 0u;
    return *reinterpret_cast<const uint32_t*>(
        q + (static_cast<size_t>(m) * Hq + hq) * D + col);
  };

  uint32_t a_reg[D_STEPS_K][4];
  #pragma unroll
  for (int ks = 0; ks < D_STEPS_K; ++ks) {
    int col = d_warp_base + ks * 16 + tid * 2;
    a_reg[ks][0] = ld_q2(valid0, hq0, col);
    a_reg[ks][1] = GQA_GT8 ? ld_q2(valid1, hq1, col) : 0u;
    a_reg[ks][2] = ld_q2(valid0, hq0, col + 8);
    a_reg[ks][3] = GQA_GT8 ? ld_q2(valid1, hq1, col + 8) : 0u;
  }

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  int vk0 = (tile_id & 1) * 8 + rn;
  int vc0 = (tile_id >> 1) * 8;

  for (int tile_idx = 0; tile_idx < total_k; tile_idx += TILE_K) {
    int tile_len = min(TILE_K, total_k - tile_idx);
    if (threadIdx.x < TILE_K) {
      int p = -1;
      if (threadIdx.x < tile_len) {
        int idx = tile_idx + threadIdx.x;
        if (idx < grp_tokens) {
          int g_slot = idx / compress_ratio;
          int g_off = idx - g_slot * compress_ratio;
          int g_id = sel_row[g_slot];
          if (g_id >= 0) p = g_id * compress_ratio + g_off;
        } else {
          p = tail_start + (idx - grp_tokens);
        }
        if (p < 0 || p > q_pos || p >= cache_cap) p = -1;
      }
      s_pos[threadIdx.x] = p;
    }
    __syncthreads();

    g_load_kv_tile_indexed<D, TILE_K, KV_MODE>(sK, k_cache_v, k_scale_v, hkv, Hkv, s_pos, tile_len);
    if constexpr (SPLIT_KV) {
      g_load_kv_tile_indexed<D, TILE_K, KV_MODE>(sV, v_cache_v, v_scale_v, hkv, Hkv, s_pos, tile_len);
    }
    __syncthreads();

    float s_acc[N_TILES_K][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < D_STEPS_K; ++ks) {
      int kcol = d_warp_base + ks * 16 + kc0;
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sK[kr0][kcol]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
      if constexpr (TILE_K == 32) {
        uint32_t b10, b11, b12, b13;
        g_ldm_x4(b10, b11, b12, b13, &sK[16 + kr0][kcol]);
        g_mma_bf16_m16n8k16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b10, b11);
        g_mma_bf16_m16n8k16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b12, b13);
      }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      sS[warp][r0][col + 0] = s_acc[nt][0];
      sS[warp][r0][col + 1] = s_acc[nt][1];
      if constexpr (GQA_GT8) {
        sS[warp][r1][col + 0] = s_acc[nt][2];
        sS[warp][r1][col + 1] = s_acc[nt][3];
      }
    }
    __syncthreads();

    float rmax0 = -1e30f, rmax1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int k0 = nt * 8 + tid * 2;
      int k1 = k0 + 1;
      bool ok0 = (k0 < tile_len && s_pos[k0] >= 0);
      bool ok1 = (k1 < tile_len && s_pos[k1] >= 0);
      float v0 = (sS[0][r0][k0] + sS[1][r0][k0] + sS[2][r0][k0] + sS[3][r0][k0]) * qs;
      float v1 = (sS[0][r0][k1] + sS[1][r0][k1] + sS[2][r0][k1] + sS[3][r0][k1]) * qs;
      s_acc[nt][0] = ok0 ? v0 : -1e30f;
      s_acc[nt][1] = ok1 ? v1 : -1e30f;
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      if constexpr (GQA_GT8) {
        float v2 = (sS[0][r1][k0] + sS[1][r1][k0] + sS[2][r1][k0] + sS[3][r1][k0]) * qs;
        float v3 = (sS[0][r1][k1] + sS[1][r1][k1] + sS[2][r1][k1] + sS[3][r1][k1]) * qs;
        s_acc[nt][2] = ok0 ? v2 : -1e30f;
        s_acc[nt][3] = ok1 ? v3 : -1e30f;
        rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    float mn0 = fmaxf(m0, rmax0);
    float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
    float mn1 = -1e30f, al1 = 0.0f;
    if constexpr (GQA_GT8) {
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
      mn1 = fmaxf(m1, rmax1);
      al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      if constexpr (GQA_GT8) {
        o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
      }
    }

    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t p_reg[K_STEPS_PV][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
      float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
      psum0 += p0 + p1;
      int kt = nt >> 1, hi = nt & 1;
      p_reg[kt][hi * 2 + 0] = g_pack_bf16x2_f(p0, p1);
      if constexpr (GQA_GT8) {
        float p2 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - mn1) : 0.0f;
        float p3 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - mn1) : 0.0f;
        psum1 += p2 + p3;
        p_reg[kt][hi * 2 + 1] = g_pack_bf16x2_f(p2, p3);
      } else {
        p_reg[kt][hi * 2 + 1] = 0u;
      }
    }
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    l0 = l0 * al0 + psum0; m0 = mn0;
    if constexpr (GQA_GT8) {
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
      l1 = l1 * al1 + psum1; m1 = mn1;
    }

    if constexpr (!SPLIT_KV) {
      __syncthreads();
      g_load_kv_tile_indexed<D, TILE_K, KV_MODE>(sK, v_cache_v, v_scale_v, hkv, Hkv, s_pos, tile_len);
      __syncthreads();
    }

    #pragma unroll
    for (int kt = 0; kt < K_STEPS_PV; ++kt) {
      int kb = kt * 16 + vk0;
      #pragma unroll
      for (int dh = 0; dh < D_STEPS_K; ++dh) {
        uint32_t v0, v1, v2, v3;
        if constexpr (SPLIT_KV) {
          g_ldm_x4_trans(v0, v1, v2, v3, &sV[kb][d_warp_base + dh * 16 + vc0]);
        } else {
          g_ldm_x4_trans(v0, v1, v2, v3, &sK[kb][d_warp_base + dh * 16 + vc0]);
        }
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v2, v3);
      }
    }
    __syncthreads();
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  if (valid0) {
    __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq0) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
  if constexpr (GQA_GT8) {
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (valid1) {
      __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq1) * D + d_warp_base;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
            __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
      }
    }
  }
}

// Software-pipelined Q4 sparse SDPA prefill kernel for D=256, gqa<=8:
// Prefetches tile t+1 K/V Q4 blocks into registers while tile t runs Q@K^T, softmax, and P@V.
__global__ void __launch_bounds__(128)
generic_sdpa_sparse_q4_d256_pipe_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    const int32_t* __restrict__ d_sel_groups,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale) {
  constexpr int D = 256;
  constexpr int TILE_K = 16;
  constexpr int N_TILES_K = 2;
  constexpr int D_W = 64;
  constexpr int D_STEPS_K = 4;
  constexpr int D_TILES_O = 8;
  constexpr int N_SC = 8;

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[TILE_K][D + 8];
  __shared__ float sS[4][8][TILE_K];
  __shared__ uint8_t s_valid[TILE_K];

  const int hkv = blockIdx.x;
  const int m = blockIdx.y;
  const int gqa = Hq / Hkv;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;

  const int r0 = group;
  const int hq0 = hkv * gqa + r0;
  const bool valid0 = (r0 < gqa && hq0 < Hq);
  const int d_warp_base = warp * D_W;

  const int q_pos = start_pos + m;
  const int n_complete = (q_pos + 1) / compress_ratio;
  const int tail_start = n_complete * compress_ratio;
  const int tail_n = (q_pos + 1) - tail_start;
  const int grp_tokens = group_budget * compress_ratio;
  const int total_k = grp_tokens + tail_n;
  const int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;

  const float qs = scale * kLog2e;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint32_t a_reg[D_STEPS_K][4];
  const __nv_bfloat16* q_ptr = valid0 ? (q + (static_cast<size_t>(m) * Hq + hq0) * D + d_warp_base) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < D_STEPS_K; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col) : 0u;
    a_reg[ks][1] = 0u;
    a_reg[ks][2] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col + 8) : 0u;
    a_reg[ks][3] = 0u;
  }

  float m0 = -1e30f, l0 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  const int tk = threadIdx.x >> 3;   // 0..15
  const int blk = threadIdx.x & 7;   // 0..7
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  auto prefetch_tile = [&](int tile_idx, int& p_out, uint4& qv_k, uint16_t& sc_k, uint4& qv_v, uint16_t& sc_v) {
    int idx = tile_idx + tk;
    int p = -1;
    if (idx < total_k) {
      if (idx < grp_tokens) {
        int g_slot = idx / compress_ratio;
        int g_off = idx - g_slot * compress_ratio;
        int g_id = sel_row[g_slot];
        if (g_id >= 0) p = g_id * compress_ratio + g_off;
      } else {
        p = tail_start + (idx - grp_tokens);
      }
      if (p < 0 || p > q_pos || p >= cache_cap) p = -1;
    }
    p_out = p;
    if (p >= 0) {
      size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
      sc_k = k_sc_u16[row_idx * N_SC + blk];
      qv_k = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
      sc_v = v_sc_u16[row_idx * N_SC + blk];
      qv_v = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
    }
  };

  auto dequant_to_smem = [&](__nv_bfloat16 (&dst)[TILE_K][D + 8], int p, const uint4& qv, uint16_t sc_u16) {
    if (p >= 0) {
      float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
      __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
      const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t u = words[w];
        uint32_t p0 = ((u & 0x0000000Fu) | ((u & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p1 = (((u >> 8) & 0x0000000Fu) | (((u >> 8) & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p2 = (((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p3 = (((u >> 24) & 0x0000000Fu) | (((u >> 24) & 0x000000F0u) << 12)) | 0x43004300u;
        __nv_bfloat162 out2[4] = {
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p0), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p1), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p2), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p3), k136), sc2),
        };
        *reinterpret_cast<uint4*>(&dst[tk][d0 + w * 8]) = *reinterpret_cast<const uint4*>(out2);
      }
    } else {
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 0]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 8]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 16]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 24]) = z4;
    }
  };

  int p_cur = -1;
  uint4 qk_cur = z4, qv_cur = z4;
  uint16_t sk_cur = 0u, sv_cur = 0u;
  if (total_k > 0) {
    prefetch_tile(0, p_cur, qk_cur, sk_cur, qv_cur, sv_cur);
  }

  for (int tile_idx = 0; tile_idx < total_k; tile_idx += TILE_K) {
    dequant_to_smem(sK, p_cur, qk_cur, sk_cur);
    dequant_to_smem(sV, p_cur, qv_cur, sv_cur);
    if (blk == 0) s_valid[tk] = (p_cur >= 0) ? 1u : 0u;
    __syncthreads();

    if (tile_idx + TILE_K < total_k) {
      prefetch_tile(tile_idx + TILE_K, p_cur, qk_cur, sk_cur, qv_cur, sv_cur);
    }

    float s_acc[N_TILES_K][4];
    s_acc[0][0] = s_acc[0][1] = s_acc[0][2] = s_acc[0][3] = 0.0f;
    s_acc[1][0] = s_acc[1][1] = s_acc[1][2] = s_acc[1][3] = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < D_STEPS_K; ++ks) {
      int kcol = d_warp_base + ks * 16 + kc0;
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sK[kr0][kcol]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      sS[warp][r0][col + 0] = s_acc[nt][0];
      sS[warp][r0][col + 1] = s_acc[nt][1];
    }
    __syncthreads();

    float rmax0 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int k0 = nt * 8 + tid * 2;
      int k1 = k0 + 1;
      bool ok0 = (s_valid[k0] != 0u);
      bool ok1 = (s_valid[k1] != 0u);
      float v0 = (sS[0][r0][k0] + sS[1][r0][k0] + sS[2][r0][k0] + sS[3][r0][k0]) * qs;
      float v1 = (sS[0][r0][k1] + sS[1][r0][k1] + sS[2][r0][k1] + sS[3][r0][k1]) * qs;
      s_acc[nt][0] = ok0 ? v0 : -1e30f;
      s_acc[nt][1] = ok1 ? v1 : -1e30f;
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    if (rmax0 > -1e29f) {
      float mn0 = fmaxf(m0, rmax0);
      float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      }
      float psum0 = 0.0f;
      uint32_t p_reg[4];
      #pragma unroll
      for (int nt = 0; nt < N_TILES_K; ++nt) {
        float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
        float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
        psum0 += p0 + p1;
        p_reg[nt * 2 + 0] = g_pack_bf16x2_f(p0, p1);
        p_reg[nt * 2 + 1] = 0u;
      }
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
      l0 = l0 * al0 + psum0;
      m0 = mn0;

      #pragma unroll
      for (int dh = 0; dh < D_STEPS_K; ++dh) {
        uint32_t v0, v1, v2, v3;
        g_ldm_x4_trans(v0, v1, v2, v3, &sV[vk0][d_warp_base + dh * 16 + vc0]);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            p_reg[0], p_reg[1], p_reg[2], p_reg[3], v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            p_reg[0], p_reg[1], p_reg[2], p_reg[3], v2, v3);
      }
    }
    __syncthreads();
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  if (valid0) {
    __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq0) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
}

// Sprint 7A.1: Exact 2-query paired (2Q x 8 GQA = 16 rows) Q4 D=256 Sparse SDPA prefill kernel.
// Fills 100% of m16n8k16 Tensor Cores with zero extra accumulator registers and unionizes QSA groups.
__global__ void __launch_bounds__(128)
generic_sdpa_sparse_q4_d256_pipe2q_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    const int32_t* __restrict__ d_sel_groups,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale) {
  constexpr int D = 256;
  constexpr int TILE_K = 16;
  constexpr int N_TILES_K = 2;
  constexpr int D_W = 64;
  constexpr int D_STEPS_K = 4;
  constexpr int D_TILES_O = 8;
  constexpr int N_SC = 8;

  __shared__ __align__(16) union {
    int32_t key[2048];
    __nv_bfloat16 sK[TILE_K][D + 8];
  } uK;
  __shared__ __align__(16) union {
    uint32_t mask[2048];
    __nv_bfloat16 sV[TILE_K][D + 8];
  } uV;
  __shared__ float sS[4][16][TILE_K];
  __shared__ int32_t s_ug[1024];
  __shared__ uint8_t s_um[1024];
  __shared__ uint8_t s_valid[TILE_K];
  __shared__ int32_t s_u_cnt;

  const int hkv = blockIdx.x;
  const int m0 = blockIdx.y * 2;
  const int m1 = m0 + 1;
  const bool has_m1 = (m1 < M);
  const int gqa = Hq / Hkv;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;

  const int r0 = group;
  const int hq0 = hkv * gqa + r0;
  const bool valid0 = (r0 < gqa && hq0 < Hq);
  const int d_warp_base = warp * D_W;

  // Build exact union of QSA selected groups for (m0, m1) inside uK.key / uV.mask (reclaimed as sK/sV below).
  for (int i = threadIdx.x; i < 2048; i += 128) {
    uK.key[i] = -1;
    uV.mask[i] = 0u;
  }
  if (threadIdx.x == 0) s_u_cnt = 0;
  __syncthreads();

  auto insert_g = [&](int32_t g, uint32_t bit) {
    if (g < 0) return;
    uint32_t slot = (static_cast<uint32_t>(g) * 2654435761u) >> 21;
    while (true) {
      int32_t prev = atomicCAS(&uK.key[slot], -1, g);
      if (prev == -1 || prev == g) {
        atomicOr(&uV.mask[slot], bit);
        return;
      }
      slot = (slot + 1u) & 2047u;
    }
  };

  const int32_t* sel_row0 = d_sel_groups + static_cast<size_t>(m0) * group_budget;
  for (int i = threadIdx.x; i < group_budget; i += 128) {
    insert_g(sel_row0[i], 1u);
  }
  if (has_m1) {
    const int32_t* sel_row1 = d_sel_groups + static_cast<size_t>(m1) * group_budget;
    for (int i = threadIdx.x; i < group_budget; i += 128) {
      insert_g(sel_row1[i], 2u);
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < 2048; i += 128) {
    int32_t g = uK.key[i];
    if (g >= 0) {
      int pos = atomicAdd(&s_u_cnt, 1);
      if (pos < 1024) {
        s_ug[pos] = g;
        s_um[pos] = static_cast<uint8_t>(uV.mask[i]);
      }
    }
  }
  __syncthreads();

  const int cr_shift = __ffs(compress_ratio) - 1;
  const int cr_mask = compress_ratio - 1;
  const int q_pos0 = start_pos + m0;
  const int q_pos1 = has_m1 ? (start_pos + m1) : q_pos0;
  const int n_comp0 = (q_pos0 + 1) >> cr_shift;
  const int ts0 = n_comp0 << cr_shift;
  const int n_comp1 = (q_pos1 + 1) >> cr_shift;
  const int ts1 = n_comp1 << cr_shift;
  const bool same_tail = (!has_m1 || n_comp0 == n_comp1);
  const int tail0_n = (q_pos0 + 1) - ts0;
  const int tail1_n = has_m1 ? ((q_pos1 + 1) - ts1) : 0;
  const int tail_n = same_tail ? (has_m1 ? tail1_n : tail0_n) : (tail0_n + tail1_n);
  const int grp_tokens = min(s_u_cnt, 1024) << cr_shift;
  const int total_k = grp_tokens + tail_n;

  const float qs = scale * kLog2e;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint32_t a_reg[D_STEPS_K][4];
  const __nv_bfloat16* q_ptr0 = valid0 ? (q + (static_cast<size_t>(m0) * Hq + hq0) * D + d_warp_base) : nullptr;
  const __nv_bfloat16* q_ptr1 = (has_m1 && valid0) ? (q + (static_cast<size_t>(m1) * Hq + hq0) * D + d_warp_base) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < D_STEPS_K; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = q_ptr0 ? *reinterpret_cast<const uint32_t*>(q_ptr0 + col) : 0u;
    a_reg[ks][1] = q_ptr1 ? *reinterpret_cast<const uint32_t*>(q_ptr1 + col) : 0u;
    a_reg[ks][2] = q_ptr0 ? *reinterpret_cast<const uint32_t*>(q_ptr0 + col + 8) : 0u;
    a_reg[ks][3] = q_ptr1 ? *reinterpret_cast<const uint32_t*>(q_ptr1 + col + 8) : 0u;
  }

  float m_max0 = -1e30f, l_sum0 = 0.0f;
  float m_max1 = -1e30f, l_sum1 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  const int tk = threadIdx.x >> 3;   // 0..15
  const int blk = threadIdx.x & 7;   // 0..7
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  auto prefetch_tile = [&](int tile_idx, int& p_out, uint8_t& msk_out, uint4& qv_k, uint16_t& sc_k, uint4& qv_v, uint16_t& sc_v) {
    int idx = tile_idx + tk;
    int p = -1;
    uint8_t msk = 0u;
    if (idx < total_k) {
      if (idx < grp_tokens) {
        int g_slot = idx >> cr_shift;
        int g_off = idx & cr_mask;
        p = (s_ug[g_slot] << cr_shift) + g_off;
        msk = s_um[g_slot];
        if (p < 0 || p >= cache_cap) {
          msk = 0u;
        } else {
          if (p > q_pos0) msk &= static_cast<uint8_t>(~1u);
          if (!has_m1 || p > q_pos1) msk &= static_cast<uint8_t>(~2u);
        }
        if (msk == 0u) p = -1;
      } else {
        int t_off = idx - grp_tokens;
        if (same_tail) {
          p = ts0 + t_off;
          msk = static_cast<uint8_t>((p <= q_pos0 ? 1u : 0u) | ((has_m1 && p <= q_pos1) ? 2u : 0u));
        } else if (t_off < tail0_n) {
          p = ts0 + t_off;
          msk = 1u;
        } else {
          p = ts1 + (t_off - tail0_n);
          msk = 2u;
        }
        if (p < 0 || p >= cache_cap) {
          p = -1;
          msk = 0u;
        }
      }
    }
    p_out = p;
    msk_out = msk;
    if (p >= 0) {
      size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
      sc_k = k_sc_u16[row_idx * N_SC + blk];
      qv_k = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
      sc_v = v_sc_u16[row_idx * N_SC + blk];
      qv_v = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
    }
  };

  auto dequant_to_smem = [&](__nv_bfloat16 (&dst)[TILE_K][D + 8], int p, const uint4& qv, uint16_t sc_u16) {
    if (p >= 0) {
      float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
      __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
      const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t u = words[w];
        uint32_t p0 = ((u & 0x0000000Fu) | ((u & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p1 = (((u >> 8) & 0x0000000Fu) | (((u >> 8) & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p2 = (((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x000000F0u) << 12)) | 0x43004300u;
        uint32_t p3 = (((u >> 24) & 0x0000000Fu) | (((u >> 24) & 0x000000F0u) << 12)) | 0x43004300u;
        __nv_bfloat162 out2[4] = {
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p0), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p1), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p2), k136), sc2),
            __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p3), k136), sc2),
        };
        *reinterpret_cast<uint4*>(&dst[tk][d0 + w * 8]) = *reinterpret_cast<const uint4*>(out2);
      }
    } else {
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 0]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 8]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 16]) = z4;
      *reinterpret_cast<uint4*>(&dst[tk][d0 + 24]) = z4;
    }
  };

  int p_cur = -1;
  uint8_t msk_cur = 0u;
  uint4 qk_cur = z4, qv_cur = z4;
  uint16_t sk_cur = 0u, sv_cur = 0u;
  if (total_k > 0) {
    prefetch_tile(0, p_cur, msk_cur, qk_cur, sk_cur, qv_cur, sv_cur);
  }

  for (int tile_idx = 0; tile_idx < total_k; tile_idx += TILE_K) {
    dequant_to_smem(uK.sK, p_cur, qk_cur, sk_cur);
    dequant_to_smem(uV.sV, p_cur, qv_cur, sv_cur);
    if (blk == 0) s_valid[tk] = msk_cur;
    __syncthreads();

    if (tile_idx + TILE_K < total_k) {
      prefetch_tile(tile_idx + TILE_K, p_cur, msk_cur, qk_cur, sk_cur, qv_cur, sv_cur);
    }

    float s_acc[N_TILES_K][4];
    s_acc[0][0] = s_acc[0][1] = s_acc[0][2] = s_acc[0][3] = 0.0f;
    s_acc[1][0] = s_acc[1][1] = s_acc[1][2] = s_acc[1][3] = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < D_STEPS_K; ++ks) {
      int kcol = d_warp_base + ks * 16 + kc0;
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &uK.sK[kr0][kcol]);
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      g_mma_bf16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      g_mma_bf16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      sS[warp][r0][col + 0] = s_acc[nt][0];
      sS[warp][r0][col + 1] = s_acc[nt][1];
      sS[warp][8 + r0][col + 0] = s_acc[nt][2];
      sS[warp][8 + r0][col + 1] = s_acc[nt][3];
    }
    __syncthreads();

    float rmax0 = -1e30f, rmax1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int k0 = nt * 8 + tid * 2;
      int k1 = k0 + 1;
      uint8_t mv0 = s_valid[k0];
      uint8_t mv1 = s_valid[k1];
      float v00 = (sS[0][r0][k0] + sS[1][r0][k0] + sS[2][r0][k0] + sS[3][r0][k0]) * qs;
      float v01 = (sS[0][r0][k1] + sS[1][r0][k1] + sS[2][r0][k1] + sS[3][r0][k1]) * qs;
      float v10 = (sS[0][8 + r0][k0] + sS[1][8 + r0][k0] + sS[2][8 + r0][k0] + sS[3][8 + r0][k0]) * qs;
      float v11 = (sS[0][8 + r0][k1] + sS[1][8 + r0][k1] + sS[2][8 + r0][k1] + sS[3][8 + r0][k1]) * qs;
      s_acc[nt][0] = (mv0 & 1u) ? v00 : -1e30f;
      s_acc[nt][1] = (mv1 & 1u) ? v01 : -1e30f;
      s_acc[nt][2] = (mv0 & 2u) ? v10 : -1e30f;
      s_acc[nt][3] = (mv1 & 2u) ? v11 : -1e30f;
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

    uint32_t p_reg[4] = {0u, 0u, 0u, 0u};
    if (rmax0 > -1e29f) {
      float mn0 = fmaxf(m_max0, rmax0);
      float al0 = (m_max0 > -1e29f) ? exp2f(m_max0 - mn0) : 0.0f;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      }
      float psum0 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < N_TILES_K; ++nt) {
        float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
        float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
        psum0 += p0 + p1;
        p_reg[nt * 2 + 0] = g_pack_bf16x2_f(p0, p1);
      }
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
      l_sum0 = l_sum0 * al0 + psum0;
      m_max0 = mn0;
    }
    if (rmax1 > -1e29f) {
      float mn1 = fmaxf(m_max1, rmax1);
      float al1 = (m_max1 > -1e29f) ? exp2f(m_max1 - mn1) : 0.0f;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
      }
      float psum1 = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < N_TILES_K; ++nt) {
        float p0 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - mn1) : 0.0f;
        float p1 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - mn1) : 0.0f;
        psum1 += p0 + p1;
        p_reg[nt * 2 + 1] = g_pack_bf16x2_f(p0, p1);
      }
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
      l_sum1 = l_sum1 * al1 + psum1;
      m_max1 = mn1;
    }
    if (rmax0 > -1e29f || rmax1 > -1e29f) {
      #pragma unroll
      for (int dh = 0; dh < D_STEPS_K; ++dh) {
        uint32_t v0, v1, v2, v3;
        g_ldm_x4_trans(v0, v1, v2, v3, &uV.sV[vk0][d_warp_base + dh * 16 + vc0]);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            p_reg[0], p_reg[1], p_reg[2], p_reg[3], v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            p_reg[0], p_reg[1], p_reg[2], p_reg[3], v2, v3);
      }
    }
    __syncthreads();
  }

  if (valid0) {
    float il0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    __nv_bfloat16* op0 = out + (static_cast<size_t>(m0) * Hq + hq0) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op0 + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
    if (has_m1) {
      float il1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
      __nv_bfloat16* op1 = out + (static_cast<size_t>(m1) * Hq + hq0) * D + d_warp_base;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        *reinterpret_cast<__nv_bfloat162*>(op1 + dt * 8 + tid * 2) =
            __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
      }
    }
  }
}

// Sprint 6X.3: TILE_K=32 single-sKV Q4 D=256 Sparse SDPA prefill kernel with fused hfma2 dequant.
__global__ void __launch_bounds__(128)
generic_sdpa_sparse_q4_d256_pipe_tk32_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    const int32_t* __restrict__ d_sel_groups,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale) {
  constexpr int D = 256;
  constexpr int TILE_K = 32;
  constexpr int N_TILES_K = 4;
  constexpr int D_W = 64;
  constexpr int D_STEPS_K = 4;
  constexpr int D_TILES_O = 8;
  constexpr int N_SC = 8;

  __shared__ __align__(16) __nv_bfloat16 sKV[TILE_K][D + 8];
  __shared__ float sS[4][8][TILE_K];
  __shared__ uint8_t s_valid[TILE_K];

  const int hkv = blockIdx.x;
  const int m = blockIdx.y;
  const int gqa = Hq / Hkv;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;

  const int r0 = group;
  const int hq0 = hkv * gqa + r0;
  const bool valid0 = (r0 < gqa && hq0 < Hq);
  const int d_warp_base = warp * D_W;

  const int q_pos = start_pos + m;
  const int n_complete = (q_pos + 1) / compress_ratio;
  const int tail_start = n_complete * compress_ratio;
  const int tail_n = (q_pos + 1) - tail_start;
  const int grp_tokens = group_budget * compress_ratio;
  const int total_k = grp_tokens + tail_n;
  const int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;

  const float qs = scale * kLog2e;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint32_t a_reg[D_STEPS_K][4];
  const __nv_bfloat16* q_ptr = valid0 ? (q + (static_cast<size_t>(m) * Hq + hq0) * D + d_warp_base) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < D_STEPS_K; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col) : 0u;
    a_reg[ks][1] = 0u;
    a_reg[ks][2] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col + 8) : 0u;
    a_reg[ks][3] = 0u;
  }

  float m0 = -1e30f, l0 = 0.0f;
  float o_acc[D_TILES_O][4];
  #pragma unroll
  for (int dt = 0; dt < D_TILES_O; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  const int tk = threadIdx.x >> 3;   // 0..15
  const int blk = threadIdx.x & 7;   // 0..7
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  auto prefetch_pair = [&](int tile_idx, int (&p_out)[2], uint4 (&qk_out)[2], uint16_t (&sk_out)[2],
                           uint4 (&qv_out)[2], uint16_t (&sv_out)[2]) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      int idx = tile_idx + tk + sub * 16;
      int p = -1;
      if (idx < total_k) {
        if (idx < grp_tokens) {
          int g_slot = idx / compress_ratio;
          int g_off = idx - g_slot * compress_ratio;
          int g_id = sel_row[g_slot];
          if (g_id >= 0) p = g_id * compress_ratio + g_off;
        } else {
          p = tail_start + (idx - grp_tokens);
        }
        if (p < 0 || p > q_pos || p >= cache_cap) p = -1;
      }
      p_out[sub] = p;
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        sk_out[sub] = k_sc_u16[row_idx * N_SC + blk];
        qk_out[sub] = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
        sv_out[sub] = v_sc_u16[row_idx * N_SC + blk];
        qv_out[sub] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
      }
    }
  };

  auto dequant_pair = [&](int (&p_arr)[2], const uint4 (&qv_arr)[2], const uint16_t (&sc_arr)[2]) {
    const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int row = tk + sub * 16;
      if (p_arr[sub] >= 0) {
        float sc = __half2float(*reinterpret_cast<const __half*>(&sc_arr[sub]));
        __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
        const uint32_t words[4] = {qv_arr[sub].x, qv_arr[sub].y, qv_arr[sub].z, qv_arr[sub].w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          uint32_t u = words[w];
          uint32_t p0 = ((u & 0x0000000Fu) | ((u & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p1 = (((u >> 8) & 0x0000000Fu) | (((u >> 8) & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p2 = (((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x000000F0u) << 12)) | 0x43004300u;
          uint32_t p3 = (((u >> 24) & 0x0000000Fu) | (((u >> 24) & 0x000000F0u) << 12)) | 0x43004300u;
          __nv_bfloat162 out2[4] = {
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p0), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p1), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p2), k136), sc2),
              __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&p3), k136), sc2),
          };
          *reinterpret_cast<uint4*>(&sKV[row][d0 + w * 8]) = *reinterpret_cast<const uint4*>(out2);
        }
      } else {
        *reinterpret_cast<uint4*>(&sKV[row][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&sKV[row][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&sKV[row][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&sKV[row][d0 + 24]) = z4;
      }
    }
  };

  int p_cur[2] = {-1, -1};
  uint4 qk_cur[2] = {z4, z4}, qv_cur[2] = {z4, z4};
  uint16_t sk_cur[2] = {0u, 0u}, sv_cur[2] = {0u, 0u};
  if (total_k > 0) {
    prefetch_pair(0, p_cur, qk_cur, sk_cur, qv_cur, sv_cur);
  }

  for (int tile_idx = 0; tile_idx < total_k; tile_idx += TILE_K) {
    // 1. Dequant K into sKV
    dequant_pair(p_cur, qk_cur, sk_cur);
    if (blk == 0) {
      s_valid[tk] = (p_cur[0] >= 0) ? 1u : 0u;
      s_valid[tk + 16] = (p_cur[1] >= 0) ? 1u : 0u;
    }
    __syncthreads();

    // 2. Q @ K^T -> sS[warp][r0][0..31]
    float s_acc[N_TILES_K][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < D_STEPS_K; ++ks) {
      int kcol = d_warp_base + ks * 16 + kc0;
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        uint32_t b00, b01, b02, b03;
        g_ldm_x4(b00, b01, b02, b03, &sKV[kh * 16 + kr0][kcol]);
        g_mma_bf16_m16n8k16(s_acc[kh * 2 + 0][0], s_acc[kh * 2 + 0][1], s_acc[kh * 2 + 0][2], s_acc[kh * 2 + 0][3], a0, a1, a2, a3, b00, b01);
        g_mma_bf16_m16n8k16(s_acc[kh * 2 + 1][0], s_acc[kh * 2 + 1][1], s_acc[kh * 2 + 1][2], s_acc[kh * 2 + 1][3], a0, a1, a2, a3, b02, b03);
      }
    }
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int col = nt * 8 + tid * 2;
      sS[warp][r0][col + 0] = s_acc[nt][0];
      sS[warp][r0][col + 1] = s_acc[nt][1];
    }
    __syncthreads();

    // 3. Overwrite sKV with V (all warps finished reading K at barrier above)
    dequant_pair(p_cur, qv_cur, sv_cur);
    if (tile_idx + TILE_K < total_k) {
      prefetch_pair(tile_idx + TILE_K, p_cur, qk_cur, sk_cur, qv_cur, sv_cur);
    }

    // 4. Online softmax over all 32 K-tokens (reads only sS while V is writing sKV)
    float rmax0 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
      int k0 = nt * 8 + tid * 2;
      int k1 = k0 + 1;
      bool ok0 = (s_valid[k0] != 0u);
      bool ok1 = (s_valid[k1] != 0u);
      float v0 = (sS[0][r0][k0] + sS[1][r0][k0] + sS[2][r0][k0] + sS[3][r0][k0]) * qs;
      float v1 = (sS[0][r0][k1] + sS[1][r0][k1] + sS[2][r0][k1] + sS[3][r0][k1]) * qs;
      s_acc[nt][0] = ok0 ? v0 : -1e30f;
      s_acc[nt][1] = ok1 ? v1 : -1e30f;
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
    uint32_t p_reg[2][4];
    bool do_pv = (rmax0 > -1e29f);
    if (do_pv) {
      float mn0 = fmaxf(m0, rmax0);
      float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
      #pragma unroll
      for (int dt = 0; dt < D_TILES_O; ++dt) {
        o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      }
      float psum0 = 0.0f;
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        #pragma unroll
        for (int snt = 0; snt < 2; ++snt) {
          int nt = kh * 2 + snt;
          float p0 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - mn0) : 0.0f;
          float p1 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - mn0) : 0.0f;
          psum0 += p0 + p1;
          p_reg[kh][snt * 2 + 0] = g_pack_bf16x2_f(p0, p1);
          p_reg[kh][snt * 2 + 1] = 0u;
        }
      }
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
      l0 = l0 * al0 + psum0;
      m0 = mn0;
    }
    __syncthreads();

    // 5. P @ V (2 k16 halves)
    if (do_pv) {
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        #pragma unroll
        for (int dh = 0; dh < D_STEPS_K; ++dh) {
          uint32_t v0, v1, v2, v3;
          g_ldm_x4_trans(v0, v1, v2, v3, &sKV[kh * 16 + vk0][d_warp_base + dh * 16 + vc0]);
          g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                              o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                              p_reg[kh][0], p_reg[kh][1], p_reg[kh][2], p_reg[kh][3], v0, v1);
          g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                              o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                              p_reg[kh][0], p_reg[kh][1], p_reg[kh][2], p_reg[kh][3], v2, v3);
        }
      }
    }
    __syncthreads();
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  if (valid0) {
    __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq0) * D + d_warp_base;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_O; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
          __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
}

// ==================== Sprint 6L: 1-warp Q4 D=256 Sparse SDPA (Decode Split-KV) ====================
// (sdpa_q4_dequant_row_u4 moved above g_load_kv_tile so both kernels share it.)

__device__ __forceinline__ void sdpa_q4_d256_warp_loop(
    __nv_bfloat16 (&sKV)[16][256 + 8],
    const uint32_t (&q_reg)[16][2],
    float (&o_acc)[32][2],
    float& m0,
    float& l0,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    const int32_t* __restrict__ sel_row,
    int hkv,
    int Hkv,
    int q_pos,
    int cache_cap,
    int compress_ratio,
    int grp_tokens,
    int tail_start,
    int k_begin,
    int k_end,
    int k_stride,
    float qs) {
  constexpr int D = 256;
  constexpr int N_SC = 8;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int grp = lane >> 3;   // 0..3
  const int blk = lane & 7;    // 0..7
  const int d0 = blk << 5;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;
  const __nv_bfloat162 k136 = __float2bfloat162_rn(136.0f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int k0 = tid * 2;
  const int k1 = k0 + 1;
  const int k2 = 8 + k0;
  const int k3 = 8 + k1;
  (void)group;

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += k_stride) {
    int p_my = -1;
    if (lane < 16) {
      int idx = tile_idx + lane;
      if (idx < k_end) {
        if (idx < grp_tokens) {
          int g_slot = idx / compress_ratio;
          int g_off = idx - g_slot * compress_ratio;
          int g_id = sel_row[g_slot];
          if (g_id >= 0) p_my = g_id * compress_ratio + g_off;
        } else {
          p_my = tail_start + (idx - grp_tokens);
        }
        if (p_my < 0 || p_my > q_pos || p_my >= cache_cap) p_my = -1;
      }
    }
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (p_my >= 0));
    if (valid_mask == 0u) continue;

    int p_row[4];
    #pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      int tk = pi * 4 + grp;
      int p = __shfl_sync(0xFFFFFFFFu, p_my, tk);
      p_row[pi] = p;
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        uint16_t sk = k_sc_u16[row_idx * N_SC + blk];
        uint4 qk = *reinterpret_cast<const uint4*>(k_q4 + row_idx * (D >> 1) + (blk << 4));
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], qk, sk, k136);
      } else {
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    // Overlap V Q4 DRAM loads with Q@K^T MMA + softmax.
    uint4 vq[4];
    uint16_t vs[4];
    #pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      int p = p_row[pi];
      if (p >= 0) {
        size_t row_idx = static_cast<size_t>(p) * Hkv + hkv;
        vs[pi] = v_sc_u16[row_idx * N_SC + blk];
        vq[pi] = *reinterpret_cast<const uint4*>(v_q4 + row_idx * (D >> 1) + (blk << 4));
      } else {
        vs[pi] = 0u;
        vq[pi] = z4;
      }
    }

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    #pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t b00, b01, b02, b03;
      g_ldm_x4(b00, b01, b02, b03, &sKV[kr0][ks * 16 + kc0]);
      uint32_t a0 = q_reg[ks][0], a2 = q_reg[ks][1];
      float d2 = 0.0f, d3 = 0.0f;
      g_mma_bf16_m16n8k16(s00, s01, d2, d3, a0, 0u, a2, 0u, b00, b01);
      g_mma_bf16_m16n8k16(s10, s11, d2, d3, a0, 0u, a2, 0u, b02, b03);
    }

    s00 = ((valid_mask >> k0) & 1u) ? (s00 * qs) : -1e30f;
    s01 = ((valid_mask >> k1) & 1u) ? (s01 * qs) : -1e30f;
    s10 = ((valid_mask >> k2) & 1u) ? (s10 * qs) : -1e30f;
    s11 = ((valid_mask >> k3) & 1u) ? (s11 * qs) : -1e30f;

    float rmax = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));

    float mn = fmaxf(m0, rmax);
    float al = (m0 > -1e29f) ? exp2f(m0 - mn) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
      o_acc[dt][0] *= al;
      o_acc[dt][1] *= al;
    }
    float p0 = (s00 > -1e29f) ? exp2f(s00 - mn) : 0.0f;
    float p1 = (s01 > -1e29f) ? exp2f(s01 - mn) : 0.0f;
    float p2 = (s10 > -1e29f) ? exp2f(s10 - mn) : 0.0f;
    float p3 = (s11 > -1e29f) ? exp2f(s11 - mn) : 0.0f;
    float psum = (p0 + p1) + (p2 + p3);
    psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
    psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
    l0 = l0 * al + psum;
    m0 = mn;
    uint32_t pr0 = g_pack_bf16x2_f(p0, p1);
    uint32_t pr2 = g_pack_bf16x2_f(p2, p3);

    __syncwarp();
    #pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
      int tk = pi * 4 + grp;
      if (p_row[pi] >= 0) {
        sdpa_q4_dequant_row_u4(&sKV[tk][d0], vq[pi], vs[pi], k136);
      } else {
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 0]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 8]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 16]) = z4;
        *reinterpret_cast<uint4*>(&sKV[tk][d0 + 24]) = z4;
      }
    }
    __syncwarp();

    #pragma unroll
    for (int dh = 0; dh < 16; ++dh) {
      uint32_t v0, v1, v2, v3;
      g_ldm_x4_trans(v0, v1, v2, v3, &sKV[vk0][dh * 16 + vc0]);
      float d2 = 0.0f, d3 = 0.0f;
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1], d2, d3, pr0, 0u, pr2, 0u, v0, v1);
      g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1], d2, d3, pr0, 0u, pr2, 0u, v2, v3);
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(32)
generic_sdpa_sparse_q4_d256_decode_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ k_sc_u16,
    const uint16_t* __restrict__ v_sc_u16,
    const int32_t* __restrict__ d_sel_groups,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int Hkv,
    int num_splits,
    int start_pos,
    int cache_cap,
    int compress_ratio,
    int group_budget,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = 256;
  __shared__ __align__(16) __nv_bfloat16 sKV[16][D + 8];

  const int hkv = blockIdx.x;
  const int split_id = blockIdx.y;
  const int m = blockIdx.z;
  const int gqa = Hq / Hkv;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int hq0 = hkv * gqa + group;
  const bool valid0 = (group < gqa && hq0 < Hq);

  const int sp = d_pos_opt ? d_pos_opt[0] : start_pos;
  const int q_pos = sp + m;
  const int n_complete = (q_pos + 1) / compress_ratio;
  const int tail_start = n_complete * compress_ratio;
  const int tail_n = (q_pos + 1) - tail_start;
  const int grp_tokens = group_budget * compress_ratio;
  const int total_k = grp_tokens + tail_n;
  const int32_t* sel_row = d_sel_groups + static_cast<size_t>(m) * group_budget;

  const int k_per_split = (total_k + num_splits - 1) / num_splits;
  const int k_begin = split_id * k_per_split;
  const int k_end = min(total_k, k_begin + k_per_split);

  const size_t ml_idx = (static_cast<size_t>(m) * Hq + hq0) * num_splits + split_id;
  if (k_begin >= k_end) {
    if (valid0) {
      if (num_splits > 1) {
        if (tid == 0) part_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
        float* po = part_o + ml_idx * D;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
          po[tid * 64 + dt * 2 + 0] = 0.0f;
          po[tid * 64 + dt * 2 + 1] = 0.0f;
        }
      } else {
        __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq0) * D;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
          *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) = __floats2bfloat162_rn(0.0f, 0.0f);
        }
      }
    }
    return;
  }

  uint32_t q_reg[16][2];
  const __nv_bfloat16* q_ptr = valid0 ? (q + (static_cast<size_t>(m) * Hq + hq0) * D) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < 16; ++ks) {
    int col = ks * 16 + tid * 2;
    q_reg[ks][0] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col) : 0u;
    q_reg[ks][1] = q_ptr ? *reinterpret_cast<const uint32_t*>(q_ptr + col + 8) : 0u;
  }

  float o_acc[32][2];
  #pragma unroll
  for (int dt = 0; dt < 32; ++dt) o_acc[dt][0] = o_acc[dt][1] = 0.0f;
  float m0 = -1e30f, l0 = 0.0f;

  sdpa_q4_d256_warp_loop(
      sKV, q_reg, o_acc, m0, l0,
      k_q4, v_q4, k_sc_u16, v_sc_u16, sel_row,
      hkv, Hkv, q_pos, cache_cap, compress_ratio, grp_tokens, tail_start,
      k_begin, k_end, 16, scale * kLog2e);

  if (valid0) {
    const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    if (num_splits > 1) {
      constexpr float kLn2 = 0.6931471805599453f;
      if (tid == 0) part_ml[ml_idx] = (l0 > 0.0f && m0 > -1e29f)
          ? make_float2(m0 * kLn2, l0)
          : make_float2(-INFINITY, 0.0f);
      float* po = part_o + ml_idx * D;
      #pragma unroll
      for (int dt = 0; dt < 32; ++dt) {
        po[tid * 64 + dt * 2 + 0] = o_acc[dt][0] * inv_l;
        po[tid * 64 + dt * 2 + 1] = o_acc[dt][1] * inv_l;
      }
    } else {
      __nv_bfloat16* op = out + (static_cast<size_t>(m) * Hq + hq0) * D;
      #pragma unroll
      for (int dt = 0; dt < 32; ++dt) {
        *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
            __floats2bfloat162_rn(o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l);
      }
    }
  }
}

template <int KV_MODE>
static cudaError_t dispatch_sdpa_sparse(
    const __nv_bfloat16* q,
    const void* k_cache_v,
    const void* v_cache_v,
    const void* k_scale_v,
    const void* v_scale_v,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M, int Hq, int Hkv, int D, int start_pos, int cache_cap,
    int compress_ratio, int group_budget, float scale, cudaStream_t stream,
    const int32_t* d_pos_opt) {
  if (M <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || compress_ratio <= 0 || group_budget <= 0) {
    return cudaErrorInvalidValue;
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) return cudaErrorInvalidValue;

  int gqa = Hq / Hkv;
  if constexpr (KV_MODE == 2) {
    static const bool use_prefill_warp =
        (std::getenv("SMIDDY_SDPA_SPARSE_Q4_PREFILL_WARP") &&
         std::string(std::getenv("SMIDDY_SDPA_SPARSE_Q4_PREFILL_WARP")) == "1");
    static const bool use_pipe_tk32 =
        (std::getenv("SMIDDY_SDPA_PIPE_TK32") &&
         std::string(std::getenv("SMIDDY_SDPA_PIPE_TK32")) == "1");
    static const bool use_pipe =
        !(std::getenv("SMIDDY_SDPA_PIPE") && std::string(std::getenv("SMIDDY_SDPA_PIPE")) == "0");
    if (D == 256 && M >= 16 && gqa <= 8 && d_pos_opt == nullptr) {
      dim3 g(Hkv, M);
      if (use_prefill_warp) {
        generic_sdpa_sparse_q4_d256_decode_mma_kernel<<<dim3(Hkv, 1, M), 32, 0, stream>>>(
            q,
            reinterpret_cast<const uint8_t*>(k_cache_v),
            reinterpret_cast<const uint8_t*>(v_cache_v),
            reinterpret_cast<const uint16_t*>(k_scale_v),
            reinterpret_cast<const uint16_t*>(v_scale_v),
            d_sel_groups, nullptr, nullptr, out,
            Hq, Hkv, 1, start_pos, cache_cap, compress_ratio, group_budget, scale, nullptr);
        return cudaGetLastError();
      }
      if (use_pipe_tk32) {
        generic_sdpa_sparse_q4_d256_pipe_tk32_kernel<<<g, 128, 0, stream>>>(
            q,
            reinterpret_cast<const uint8_t*>(k_cache_v),
            reinterpret_cast<const uint8_t*>(v_cache_v),
            reinterpret_cast<const uint16_t*>(k_scale_v),
            reinterpret_cast<const uint16_t*>(v_scale_v),
            d_sel_groups, out, Hq, Hkv, start_pos, cache_cap, compress_ratio, group_budget, scale);
        return cudaGetLastError();
      }
      const char* p2q_env = std::getenv("SMIDDY_SDPA_PIPE_2Q");
      const bool use_pipe2q = !(p2q_env && p2q_env[0] == '0' && p2q_env[1] == '\0');
      if (use_pipe2q && use_pipe && !use_pipe_tk32 && !use_prefill_warp &&
          group_budget <= 512 && compress_ratio > 0 && (compress_ratio & (compress_ratio - 1)) == 0) {
        dim3 g2(Hkv, (M + 1) / 2);
        generic_sdpa_sparse_q4_d256_pipe2q_kernel<<<g2, 128, 0, stream>>>(
            q,
            reinterpret_cast<const uint8_t*>(k_cache_v),
            reinterpret_cast<const uint8_t*>(v_cache_v),
            reinterpret_cast<const uint16_t*>(k_scale_v),
            reinterpret_cast<const uint16_t*>(v_scale_v),
            d_sel_groups, out, M, Hq, Hkv, start_pos, cache_cap, compress_ratio, group_budget, scale);
        return cudaGetLastError();
      }
      if (use_pipe) {
        generic_sdpa_sparse_q4_d256_pipe_kernel<<<g, 128, 0, stream>>>(
            q,
            reinterpret_cast<const uint8_t*>(k_cache_v),
            reinterpret_cast<const uint8_t*>(v_cache_v),
            reinterpret_cast<const uint16_t*>(k_scale_v),
            reinterpret_cast<const uint16_t*>(v_scale_v),
            d_sel_groups, out, Hq, Hkv, start_pos, cache_cap, compress_ratio, group_budget, scale);
        return cudaGetLastError();
      }
    }
  }
  if (M >= 16 && gqa <= 16 && d_pos_opt == nullptr) {
    dim3 g(Hkv, M);
    bool gt8 = (gqa > 8);
    #define LAUNCH_SPARSE_MMA(DV) do { \
      if (gt8) { \
        generic_sdpa_sparse_mma_kernel<DV, KV_MODE, true><<<g, 128, 0, stream>>>( \
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, out, \
            Hq, Hkv, start_pos, cache_cap, compress_ratio, group_budget, scale); \
      } else { \
        generic_sdpa_sparse_mma_kernel<DV, KV_MODE, false><<<g, 128, 0, stream>>>( \
            q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, out, \
            Hq, Hkv, start_pos, cache_cap, compress_ratio, group_budget, scale); \
      } \
    } while (0)
    switch (D) {
      case 64: LAUNCH_SPARSE_MMA(64); break;
      case 128: LAUNCH_SPARSE_MMA(128); break;
      case 256: LAUNCH_SPARSE_MMA(256); break;
      case 512: LAUNCH_SPARSE_MMA(512); break;
      default: return cudaErrorInvalidValue;
    }
    #undef LAUNCH_SPARSE_MMA
    return cudaGetLastError();
  }

  int warps_per_cta = std::min(gqa, 8);
  int groups_per_kvh = (gqa + 7) / 8;
  int threads = warps_per_cta * 32;

  int num_splits = 1;
  float* part_o = nullptr;
  float2* part_ml = nullptr;
  if (M <= 9) {
    int want_splits = std::min(kSdpaMaxSplits, std::max(2, (sdpa_target_ctas_2x_sm() + Hkv * M - 1) / std::max(1, Hkv * M)));
    if (ensure_sdpa_scratch(M, Hq, want_splits, D, /*allow_alloc=*/(d_pos_opt == nullptr)) == cudaSuccess) {
      int dev = 0;
      cudaGetDevice(&dev);
      part_o = g_sdpa_scratch[dev].part_o;
      part_ml = g_sdpa_scratch[dev].part_ml;
      num_splits = want_splits;
    } else {
      cudaGetLastError();
    }
  }

  dim3 g2(Hq, M);
  if constexpr (KV_MODE == 2) {
    static const bool use_dec_mma =
        !(std::getenv("SMIDDY_SDPA_DEC_MMA") && std::string(std::getenv("SMIDDY_SDPA_DEC_MMA")) == "0");
    if (use_dec_mma && D == 256 && M <= 9 && gqa <= 8) {
      dim3 gm(Hkv, num_splits, M);
      generic_sdpa_sparse_q4_d256_decode_mma_kernel<<<gm, 32, 0, stream>>>(
          q,
          reinterpret_cast<const uint8_t*>(k_cache_v),
          reinterpret_cast<const uint8_t*>(v_cache_v),
          reinterpret_cast<const uint16_t*>(k_scale_v),
          reinterpret_cast<const uint16_t*>(v_scale_v),
          d_sel_groups, part_o, part_ml, out,
          Hq, Hkv, num_splits, start_pos, cache_cap, compress_ratio, group_budget, scale, d_pos_opt);
      if (num_splits > 1) {
        generic_sdpa_splitkv_combine_kernel<4><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
      }
      return cudaGetLastError();
    }
  }

  dim3 g1(Hkv * groups_per_kvh, num_splits, M);
  switch (D) {
    case 64:
      generic_sdpa_sparse_gqa_kernel<1, KV_MODE><<<g1, threads, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, part_o, part_ml, out,
          Hq, Hkv, num_splits, start_pos, cache_cap, compress_ratio, group_budget, scale, d_pos_opt);
      if (num_splits > 1) {
        generic_sdpa_splitkv_combine_kernel<1><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
      }
      break;
    case 128:
      generic_sdpa_sparse_gqa_kernel<2, KV_MODE><<<g1, threads, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, part_o, part_ml, out,
          Hq, Hkv, num_splits, start_pos, cache_cap, compress_ratio, group_budget, scale, d_pos_opt);
      if (num_splits > 1) {
        generic_sdpa_splitkv_combine_kernel<2><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
      }
      break;
    case 256:
      generic_sdpa_sparse_gqa_kernel<4, KV_MODE><<<g1, threads, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, part_o, part_ml, out,
          Hq, Hkv, num_splits, start_pos, cache_cap, compress_ratio, group_budget, scale, d_pos_opt);
      if (num_splits > 1) {
        generic_sdpa_splitkv_combine_kernel<4><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
      }
      break;
    case 512:
      generic_sdpa_sparse_gqa_kernel<8, KV_MODE><<<g1, threads, 0, stream>>>(
          q, k_cache_v, v_cache_v, k_scale_v, v_scale_v, d_sel_groups, part_o, part_ml, out,
          Hq, Hkv, num_splits, start_pos, cache_cap, compress_ratio, group_budget, scale, d_pos_opt);
      if (num_splits > 1) {
        generic_sdpa_splitkv_combine_kernel<8><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
      }
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t generic_sdpa_sparse_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M, int Hq, int Hkv, int D, int start_pos, int cache_cap,
    int compress_ratio, int group_budget, float scale, cudaStream_t stream,
    const int32_t* d_pos_opt) {
  return dispatch_sdpa_sparse<0>(
      q, k_cache, v_cache, nullptr, nullptr, d_sel_groups, out,
      M, Hq, Hkv, D, start_pos, cache_cap, compress_ratio, group_budget, scale, stream, d_pos_opt);
}

cudaError_t generic_sdpa_sparse_i8(
    const __nv_bfloat16* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scale,
    const float* v_scale,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M, int Hq, int Hkv, int D, int start_pos, int cache_cap,
    int compress_ratio, int group_budget, float scale, cudaStream_t stream,
    const int32_t* d_pos_opt) {
  return dispatch_sdpa_sparse<1>(
      q, k_cache, v_cache, k_scale, v_scale, d_sel_groups, out,
      M, Hq, Hkv, D, start_pos, cache_cap, compress_ratio, group_budget, scale, stream, d_pos_opt);
}

cudaError_t generic_sdpa_sparse_q4(
    const __nv_bfloat16* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint16_t* k_scale,
    const uint16_t* v_scale,
    const int32_t* d_sel_groups,
    __nv_bfloat16* out,
    int M, int Hq, int Hkv, int D, int start_pos, int cache_cap,
    int compress_ratio, int group_budget, float scale, cudaStream_t stream,
    const int32_t* d_pos_opt) {
  return dispatch_sdpa_sparse<2>(
      q, k_cache, v_cache, k_scale, v_scale, d_sel_groups, out,
      M, Hq, Hkv, D, start_pos, cache_cap, compress_ratio, group_budget, scale, stream, d_pos_opt);
}

// Self-contained Marlin W4A16 helpers for grouped resident MoE prefill (sm_86, sm_89, sm_120a).
namespace {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t g_cvt_e2m1x2_to_f16x2_u32(uint32_t b) {
  uint32_t h2;
  asm("{ .reg .b8 x; cvt.u8.u32 x, %1; cvt.rn.f16x2.e2m1x2 %0, x; }\n" : "=r"(h2) : "r"(b));
  return h2;
}
#endif

__device__ __forceinline__ uint32_t g_cvt_ue4m3x2_div256_to_f16x2_u32(uint32_t b2) {
  return ((b2 & 0x7Fu) << 7) | ((b2 & 0x7F00u) << 15);
}

__device__ __forceinline__ void g_dequant_e2m1x8_div256_to_f16x2(
    uint32_t w32, uint32_t sh16_div256, uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  __half2 shh = *reinterpret_cast<const __half2*>(&sh16_div256);
  __half2 hsc0 = __low2half2(shh), hsc1 = __high2half2(shh);
  uint32_t t0 = g_cvt_e2m1x2_to_f16x2_u32(w32 & 0xFFu);
  uint32_t t1 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 8) & 0xFFu);
  uint32_t t2 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 16) & 0xFFu);
  uint32_t t3 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 24) & 0xFFu);
  __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&t0), hsc0);
  __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&t1), hsc0);
  __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&t2), hsc1);
  __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&t3), hsc1);
  u0 = *reinterpret_cast<uint32_t*>(&h0);
  u1 = *reinterpret_cast<uint32_t*>(&h1);
  u2 = *reinterpret_cast<uint32_t*>(&h2);
  u3 = *reinterpret_cast<uint32_t*>(&h3);
#else
  constexpr uint32_t k16384 = 0x74007400u;
  __half2 shh = __hmul2(*reinterpret_cast<const __half2*>(&sh16_div256),
                        *reinterpret_cast<const __half2*>(&k16384));
  uint32_t l02 = ((w32 << 9) & 0x0E000E00u) | ((w32 << 12) & 0x80008000u);
  uint32_t h02 = ((w32 << 5) & 0x0E000E00u) | ((w32 << 8)  & 0x80008000u);
  uint32_t l13 = ((w32 << 1) & 0x0E000E00u) | ((w32 << 4)  & 0x80008000u);
  uint32_t h13 = ((w32 >> 3) & 0x0E000E00u) | (w32         & 0x80008000u);
  __half2 p0 = __hmul2(*reinterpret_cast<__half2*>(&l02), shh);
  __half2 p1 = __hmul2(*reinterpret_cast<__half2*>(&h02), shh);
  __half2 p2 = __hmul2(*reinterpret_cast<__half2*>(&l13), shh);
  __half2 p3 = __hmul2(*reinterpret_cast<__half2*>(&h13), shh);
  uint32_t q0 = *reinterpret_cast<uint32_t*>(&p0), q1 = *reinterpret_cast<uint32_t*>(&p1);
  uint32_t q2 = *reinterpret_cast<uint32_t*>(&p2), q3 = *reinterpret_cast<uint32_t*>(&p3);
  u0 = __byte_perm(q0, q1, 0x5410u);
  u2 = __byte_perm(q0, q1, 0x7632u);
  u1 = __byte_perm(q2, q3, 0x5410u);
  u3 = __byte_perm(q2, q3, 0x7632u);
#endif
}

__device__ __forceinline__ uint32_t g_load_s6_word(const uint32_t* p, int r4, uint32_t base4) {
  const int w0 = (r4 * 3) >> 2;
  const int w1 = (w0 < 2) ? (w0 + 1) : 2;
  const uint32_t sh = static_cast<uint32_t>(((r4 * 3) & 3) << 3);
  const uint32_t q = __funnelshift_r(p[w0], p[w1], sh);
  const uint32_t u0 = q & 0x0000003Fu;
  const uint32_t u1 = (q << 2) & 0x00003F00u;
  const uint32_t u2 = (q << 4) & 0x003F0000u;
  const uint32_t u3 = (q << 6) & 0x3F000000u;
  return (u0 | u1 | u2 | u3) + base4;
}

__device__ __forceinline__ void g_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void g_mma_f16_m16n8k16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace

__global__ void generic_moe_segmented_add_bf16_vec8_kernel(
    const uint4* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    uint4* __restrict__ dst_mlp_out,
    int H8) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  uint4* d_row = dst_mlp_out + static_cast<size_t>(dst_m) * H8;
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    uint4 du = d_row[i];
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&du);
    float2 acc[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) acc[p] = __bfloat1622float2(d2[p]);
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      float w = d_red_w[src_off + j];
      uint4 su = src_exp_out[static_cast<size_t>(sr) * H8 + i];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 sf = __bfloat1622float2(s2[p]);
        acc[p].x = fmaf(w, sf.x, acc[p].x);
        acc[p].y = fmaf(w, sf.y, acc[p].y);
      }
    }
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) o2[p] = __float22bfloat162_rn(acc[p]);
    d_row[i] = *reinterpret_cast<const uint4*>(o2);
  }
}

__global__ void generic_moe_segmented_add_bf16_vec2_kernel(
    const __nv_bfloat162* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    __nv_bfloat162* __restrict__ dst_mlp_out,
    int H2) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  __nv_bfloat162* d_row = dst_mlp_out + static_cast<size_t>(dst_m) * H2;
  for (int i = threadIdx.x; i < H2; i += blockDim.x) {
    float2 acc = __bfloat1622float2(d_row[i]);
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      float w = d_red_w[src_off + j];
      float2 s = __bfloat1622float2(src_exp_out[static_cast<size_t>(sr) * H2 + i]);
      acc.x = fmaf(w, s.x, acc.x);
      acc.y = fmaf(w, s.y, acc.y);
    }
    d_row[i] = __float22bfloat162_rn(acc);
  }
}

__global__ void generic_moe_segmented_add_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    __nv_bfloat16* __restrict__ dst_mlp_out,
    int H) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  __nv_bfloat16* d_row = dst_mlp_out + static_cast<size_t>(dst_m) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float acc = __bfloat162float(d_row[i]);
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      float w = d_red_w[src_off + j];
      acc = fmaf(w, __bfloat162float(src_exp_out[static_cast<size_t>(sr) * H + i]), acc);
    }
    d_row[i] = __float2bfloat16_rn(acc);
  }
}

cudaError_t generic_moe_segmented_add_bf16(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    __nv_bfloat16* dst_mlp_out,
    int n_groups,
    int H,
    cudaStream_t stream) {
  if (n_groups == 0) return cudaSuccess;
  if (!src_exp_out || !d_red_meta || !d_red_src || !d_red_w || !dst_mlp_out || n_groups < 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src_exp_out) | reinterpret_cast<uintptr_t>(dst_mlp_out)) & 15u) == 0;
  if ((H & 7) == 0 && aligned16) {
    generic_moe_segmented_add_bf16_vec8_kernel<<<n_groups, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_exp_out),
        d_red_meta, d_red_src, d_red_w,
        reinterpret_cast<uint4*>(dst_mlp_out), H >> 3);
  } else if ((H & 1) == 0) {
    generic_moe_segmented_add_bf16_vec2_kernel<<<n_groups, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(src_exp_out),
        d_red_meta, d_red_src, d_red_w,
        reinterpret_cast<__nv_bfloat162*>(dst_mlp_out), H >> 1);
  } else {
    generic_moe_segmented_add_bf16_scalar_kernel<<<n_groups, threads, 0, stream>>>(
        src_exp_out, d_red_meta, d_red_src, d_red_w, dst_mlp_out, H);
  }
  return cudaGetLastError();
}

// ==================== Sprint 6M: Zero-Atomic GPU Warm Pool Pack ====================
__global__ void generic_wp_count_experts_smem_kernel(
    const int32_t* __restrict__ d_topk_ids,
    int32_t* __restrict__ d_exp_cnt,
    int n_assign,
    int E) {
  __shared__ int32_t s_cnt[1024];
  for (int i = threadIdx.x; i < E; i += blockDim.x) s_cnt[i] = 0;
  __syncthreads();
  int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_assign; idx += stride) {
    int e = d_topk_ids[idx];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    int c = s_cnt[i];
    if (c > 0) atomicAdd(&d_exp_cnt[i], c);
  }
}

__global__ void generic_wp_count_experts_global_kernel(
    const int32_t* __restrict__ d_topk_ids,
    int32_t* __restrict__ d_exp_cnt,
    int n_assign,
    int E) {
  int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_assign; idx += stride) {
    int e = d_topk_ids[idx];
    if (e >= 0 && e < E) atomicAdd(&d_exp_cnt[e], 1);
  }
}

cudaError_t generic_wp_count_experts(
    const int32_t* d_topk_ids,
    int32_t* d_exp_cnt,
    int n_assign,
    int E,
    cudaStream_t stream) {
  if (!d_topk_ids || !d_exp_cnt || n_assign < 0 || E <= 0) return cudaErrorInvalidValue;
  cudaError_t ce = cudaMemsetAsync(d_exp_cnt, 0, static_cast<size_t>(E) * sizeof(int32_t), stream);
  if (ce != cudaSuccess || n_assign == 0) return ce;
  int blocks = std::min(256, (n_assign + 255) / 256);
  if (E <= 1024) {
    generic_wp_count_experts_smem_kernel<<<blocks, 256, 0, stream>>>(d_topk_ids, d_exp_cnt, n_assign, E);
  } else {
    generic_wp_count_experts_global_kernel<<<blocks, 256, 0, stream>>>(d_topk_ids, d_exp_cnt, n_assign, E);
  }
  return cudaGetLastError();
}

__global__ void generic_wp_scatter_assigns_inv_kernel(
    const int32_t* __restrict__ d_topk_ids,
    int32_t* __restrict__ d_exp_off,
    int32_t* __restrict__ d_exp_row_ids,
    int32_t* __restrict__ d_tok_slots,
    int n_assign,
    int tk) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_assign) return;
  int e = d_topk_ids[idx];
  int m = idx / tk;
  int pos = atomicAdd(&d_exp_off[e], 1);
  d_exp_row_ids[pos] = m;
  d_tok_slots[idx] = pos;
}

cudaError_t generic_wp_scatter_assigns_inv(
    const int32_t* d_topk_ids,
    int32_t* d_exp_off,
    int32_t* d_exp_row_ids,
    int32_t* d_tok_slots,
    int n_assign,
    int tk,
    cudaStream_t stream) {
  if (n_assign == 0) return cudaSuccess;
  if (!d_topk_ids || !d_exp_off || !d_exp_row_ids || !d_tok_slots || n_assign < 0 || tk <= 0) {
    return cudaErrorInvalidValue;
  }
  int blocks = (n_assign + 255) / 256;
  generic_wp_scatter_assigns_inv_kernel<<<blocks, 256, 0, stream>>>(
      d_topk_ids, d_exp_off, d_exp_row_ids, d_tok_slots, n_assign, tk);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(256)
generic_moe_range_gather_add_bf16_kernel(
    const uint4* __restrict__ exp_out,
    const int32_t* __restrict__ d_tok_slots,
    const float* __restrict__ d_topk_weights,
    uint4* __restrict__ mlp_out,
    int tk,
    int H8,
    int b_begin,
    int b_end) {
  __shared__ int32_t s_rel[16];
  __shared__ float s_w[16];
  __shared__ int s_cnt;

  const int m = blockIdx.x;
  if (threadIdx.x == 0) {
    const int32_t* ts = d_tok_slots + static_cast<size_t>(m) * tk;
    const float* tw = d_topk_weights + static_cast<size_t>(m) * tk;
    int c = 0;
    for (int k = 0; k < tk; ++k) {
      int pos = ts[k];
      if (pos >= b_begin && pos < b_end) {
        s_rel[c] = pos - b_begin;
        s_w[c] = tw[k];
        ++c;
      }
    }
    s_cnt = c;
  }
  __syncthreads();

  const int cnt = s_cnt;
  if (cnt == 0) return;

  uint4* d_row = mlp_out + static_cast<size_t>(m) * H8;
  for (int h8 = threadIdx.x; h8 < H8; h8 += 256) {
    uint4 du = d_row[h8];
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&du);
    float2 acc[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) acc[p] = __bfloat1622float2(d2[p]);
    for (int j = 0; j < cnt; ++j) {
      uint4 su = exp_out[static_cast<size_t>(s_rel[j]) * H8 + h8];
      float w = s_w[j];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 sf = __bfloat1622float2(s2[p]);
        acc[p].x = fmaf(w, sf.x, acc[p].x);
        acc[p].y = fmaf(w, sf.y, acc[p].y);
      }
    }
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) o2[p] = __float22bfloat162_rn(acc[p]);
    d_row[h8] = *reinterpret_cast<const uint4*>(o2);
  }
}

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
    cudaStream_t stream) {
  if (M == 0 || batch_n == 0) return cudaSuccess;
  if (!exp_out || !d_tok_slots || !d_topk_weights || !mlp_out ||
      M < 0 || tk <= 0 || tk > 16 || H <= 0 || (H & 7) != 0 || batch_n < 0) {
    return cudaErrorInvalidValue;
  }
  generic_moe_range_gather_add_bf16_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(exp_out),
      d_tok_slots, d_topk_weights,
      reinterpret_cast<uint4*>(mlp_out),
      tk, H >> 3, b_begin, b_begin + batch_n);
  return cudaGetLastError();
}

__global__ void generic_moe_segmented_add_f32_vec8_kernel(
    const uint4* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    float* __restrict__ dst_mlp_out_f32,
    int H8) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  float* d_row = dst_mlp_out_f32 + static_cast<size_t>(dst_m) * (H8 << 3);
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    float* dp = d_row + (i << 3);
    float4 d0 = *reinterpret_cast<const float4*>(dp);
    float4 d1 = *reinterpret_cast<const float4*>(dp + 4);
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      float w = d_red_w[src_off + j];
      uint4 su = src_exp_out[static_cast<size_t>(sr) * H8 + i];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      float2 s0 = __bfloat1622float2(s2[0]);
      float2 s1 = __bfloat1622float2(s2[1]);
      float2 s2f = __bfloat1622float2(s2[2]);
      float2 s3 = __bfloat1622float2(s2[3]);
      d0.x = fmaf(w, s0.x, d0.x); d0.y = fmaf(w, s0.y, d0.y);
      d0.z = fmaf(w, s1.x, d0.z); d0.w = fmaf(w, s1.y, d0.w);
      d1.x = fmaf(w, s2f.x, d1.x); d1.y = fmaf(w, s2f.y, d1.y);
      d1.z = fmaf(w, s3.x, d1.z); d1.w = fmaf(w, s3.y, d1.w);
    }
    *reinterpret_cast<float4*>(dp) = d0;
    *reinterpret_cast<float4*>(dp + 4) = d1;
  }
}

__global__ void generic_moe_segmented_add_f32_scalar_kernel(
    const __nv_bfloat16* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    float* __restrict__ dst_mlp_out_f32,
    int H) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  float* d_row = dst_mlp_out_f32 + static_cast<size_t>(dst_m) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float acc = d_row[i];
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      float w = d_red_w[src_off + j];
      acc = fmaf(w, __bfloat162float(src_exp_out[static_cast<size_t>(sr) * H + i]), acc);
    }
    d_row[i] = acc;
  }
}

cudaError_t generic_moe_segmented_add_f32(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    float* dst_mlp_out_f32,
    int n_groups,
    int H,
    cudaStream_t stream) {
  if (n_groups == 0) return cudaSuccess;
  if (!src_exp_out || !d_red_meta || !d_red_src || !d_red_w || !dst_mlp_out_f32 || n_groups < 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src_exp_out) | reinterpret_cast<uintptr_t>(dst_mlp_out_f32)) & 15u) == 0;
  if ((H & 7) == 0 && aligned16) {
    generic_moe_segmented_add_f32_vec8_kernel<<<n_groups, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_exp_out),
        d_red_meta, d_red_src, d_red_w,
        dst_mlp_out_f32, H >> 3);
  } else {
    generic_moe_segmented_add_f32_scalar_kernel<<<n_groups, threads, 0, stream>>>(
        src_exp_out, d_red_meta, d_red_src, d_red_w, dst_mlp_out_f32, H);
  }
  return cudaGetLastError();
}

__global__ void __launch_bounds__(256)
generic_moe_range_gather_add_f32_kernel(
    const uint4* __restrict__ exp_out,
    const int32_t* __restrict__ d_tok_slots,
    const float* __restrict__ d_topk_weights,
    float* __restrict__ mlp_out_f32,
    int tk,
    int H8,
    int b_begin,
    int b_end) {
  __shared__ int32_t s_rel[16];
  __shared__ float s_w[16];
  __shared__ int s_cnt;

  const int m = blockIdx.x;
  if (threadIdx.x == 0) {
    const int32_t* ts = d_tok_slots + static_cast<size_t>(m) * tk;
    const float* tw = d_topk_weights + static_cast<size_t>(m) * tk;
    int c = 0;
    for (int k = 0; k < tk; ++k) {
      int pos = ts[k];
      if (pos >= b_begin && pos < b_end) {
        s_rel[c] = pos - b_begin;
        s_w[c] = tw[k];
        ++c;
      }
    }
    s_cnt = c;
  }
  __syncthreads();

  const int cnt = s_cnt;
  if (cnt == 0) return;

  float* d_row = mlp_out_f32 + static_cast<size_t>(m) * (H8 << 3);
  for (int h8 = threadIdx.x; h8 < H8; h8 += 256) {
    float* dp = d_row + (h8 << 3);
    float4 d0 = *reinterpret_cast<const float4*>(dp);
    float4 d1 = *reinterpret_cast<const float4*>(dp + 4);
    for (int j = 0; j < cnt; ++j) {
      uint4 su = exp_out[static_cast<size_t>(s_rel[j]) * H8 + h8];
      float w = s_w[j];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      float2 s0 = __bfloat1622float2(s2[0]);
      float2 s1 = __bfloat1622float2(s2[1]);
      float2 s2f = __bfloat1622float2(s2[2]);
      float2 s3 = __bfloat1622float2(s2[3]);
      d0.x = fmaf(w, s0.x, d0.x); d0.y = fmaf(w, s0.y, d0.y);
      d0.z = fmaf(w, s1.x, d0.z); d0.w = fmaf(w, s1.y, d0.w);
      d1.x = fmaf(w, s2f.x, d1.x); d1.y = fmaf(w, s2f.y, d1.y);
      d1.z = fmaf(w, s3.x, d1.z); d1.w = fmaf(w, s3.y, d1.w);
    }
    *reinterpret_cast<float4*>(dp) = d0;
    *reinterpret_cast<float4*>(dp + 4) = d1;
  }
}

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
    cudaStream_t stream) {
  if (M == 0 || batch_n == 0) return cudaSuccess;
  if (!exp_out || !d_tok_slots || !d_topk_weights || !mlp_out_f32 ||
      M < 0 || tk <= 0 || tk > 16 || H <= 0 || (H & 7) != 0 || batch_n < 0) {
    return cudaErrorInvalidValue;
  }
  generic_moe_range_gather_add_f32_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(exp_out),
      d_tok_slots, d_topk_weights,
      mlp_out_f32,
      tk, H >> 3, b_begin, b_begin + batch_n);
  return cudaGetLastError();
}

__global__ void generic_f32_to_bf16_vec8_kernel(
    const float* __restrict__ src,
    uint4* __restrict__ dst,
    size_t n_vec8) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec8) return;
  const float4 f0 = *reinterpret_cast<const float4*>(src + (i << 3));
  const float4 f1 = *reinterpret_cast<const float4*>(src + (i << 3) + 4);
  __nv_bfloat162 o2[4];
  o2[0] = __floats2bfloat162_rn(f0.x, f0.y);
  o2[1] = __floats2bfloat162_rn(f0.z, f0.w);
  o2[2] = __floats2bfloat162_rn(f1.x, f1.y);
  o2[3] = __floats2bfloat162_rn(f1.z, f1.w);
  dst[i] = *reinterpret_cast<const uint4*>(o2);
}

__global__ void generic_f32_to_bf16_scalar_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

cudaError_t generic_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    size_t n_elems,
    cudaStream_t stream) {
  if (n_elems == 0) return cudaSuccess;
  if (!src || !dst) return cudaErrorInvalidValue;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  if ((n_elems & 7ULL) == 0ULL && aligned16) {
    size_t nv = n_elems >> 3;
    int blocks = static_cast<int>((nv + 255ULL) >> 8);
    generic_f32_to_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(src, reinterpret_cast<uint4*>(dst), nv);
  } else {
    int blocks = static_cast<int>((n_elems + 255ULL) >> 8);
    generic_f32_to_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_elems);
  }
  return cudaGetLastError();
}

__global__ void generic_moe_segmented_add_f64_vec8_kernel(
    const uint4* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    double* __restrict__ dst_mlp_out_f64,
    int H8) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  double* d_row = dst_mlp_out_f64 + static_cast<size_t>(dst_m) * (H8 << 3);
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    double2* dp = reinterpret_cast<double2*>(d_row + (i << 3));
    double2 d0 = dp[0];
    double2 d1 = dp[1];
    double2 d2 = dp[2];
    double2 d3 = dp[3];
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      double w = static_cast<double>(d_red_w[src_off + j]);
      uint4 su = src_exp_out[static_cast<size_t>(sr) * H8 + i];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      float2 s0 = __bfloat1622float2(s2[0]);
      float2 s1 = __bfloat1622float2(s2[1]);
      float2 s2f = __bfloat1622float2(s2[2]);
      float2 s3 = __bfloat1622float2(s2[3]);
      d0.x = fma(w, static_cast<double>(s0.x), d0.x);
      d0.y = fma(w, static_cast<double>(s0.y), d0.y);
      d1.x = fma(w, static_cast<double>(s1.x), d1.x);
      d1.y = fma(w, static_cast<double>(s1.y), d1.y);
      d2.x = fma(w, static_cast<double>(s2f.x), d2.x);
      d2.y = fma(w, static_cast<double>(s2f.y), d2.y);
      d3.x = fma(w, static_cast<double>(s3.x), d3.x);
      d3.y = fma(w, static_cast<double>(s3.y), d3.y);
    }
    dp[0] = d0;
    dp[1] = d1;
    dp[2] = d2;
    dp[3] = d3;
  }
}

__global__ void generic_moe_segmented_add_f64_scalar_kernel(
    const __nv_bfloat16* __restrict__ src_exp_out,
    const int32_t* __restrict__ d_red_meta,
    const int32_t* __restrict__ d_red_src,
    const float* __restrict__ d_red_w,
    double* __restrict__ dst_mlp_out_f64,
    int H) {
  int g = blockIdx.x;
  int dst_m = d_red_meta[g * 3 + 0];
  int src_off = d_red_meta[g * 3 + 1];
  int cnt = d_red_meta[g * 3 + 2];
  double* d_row = dst_mlp_out_f64 + static_cast<size_t>(dst_m) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    double acc = d_row[i];
    for (int j = 0; j < cnt; ++j) {
      int sr = d_red_src[src_off + j];
      double w = static_cast<double>(d_red_w[src_off + j]);
      acc = fma(w, static_cast<double>(__bfloat162float(src_exp_out[static_cast<size_t>(sr) * H + i])), acc);
    }
    d_row[i] = acc;
  }
}

cudaError_t generic_moe_segmented_add_f64(
    const __nv_bfloat16* src_exp_out,
    const int32_t* d_red_meta,
    const int32_t* d_red_src,
    const float* d_red_w,
    double* dst_mlp_out_f64,
    int n_groups,
    int H,
    cudaStream_t stream) {
  if (n_groups == 0) return cudaSuccess;
  if (!src_exp_out || !d_red_meta || !d_red_src || !d_red_w || !dst_mlp_out_f64 || n_groups < 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src_exp_out) | reinterpret_cast<uintptr_t>(dst_mlp_out_f64)) & 15u) == 0;
  if ((H & 7) == 0 && aligned16) {
    generic_moe_segmented_add_f64_vec8_kernel<<<n_groups, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_exp_out),
        d_red_meta, d_red_src, d_red_w,
        dst_mlp_out_f64, H >> 3);
  } else {
    generic_moe_segmented_add_f64_scalar_kernel<<<n_groups, threads, 0, stream>>>(
        src_exp_out, d_red_meta, d_red_src, d_red_w, dst_mlp_out_f64, H);
  }
  return cudaGetLastError();
}

__global__ void __launch_bounds__(256)
generic_moe_range_gather_add_f64_kernel(
    const uint4* __restrict__ exp_out,
    const int32_t* __restrict__ d_tok_slots,
    const float* __restrict__ d_topk_weights,
    double* __restrict__ mlp_out_f64,
    int tk,
    int H8,
    int b_begin,
    int b_end) {
  __shared__ int32_t s_rel[16];
  __shared__ float s_w[16];
  __shared__ int s_cnt;

  const int m = blockIdx.x;
  if (threadIdx.x == 0) {
    const int32_t* ts = d_tok_slots + static_cast<size_t>(m) * tk;
    const float* tw = d_topk_weights + static_cast<size_t>(m) * tk;
    int c = 0;
    for (int k = 0; k < tk; ++k) {
      int pos = ts[k];
      if (pos >= b_begin && pos < b_end) {
        s_rel[c] = pos - b_begin;
        s_w[c] = tw[k];
        ++c;
      }
    }
    s_cnt = c;
  }
  __syncthreads();

  const int cnt = s_cnt;
  if (cnt == 0) return;

  double* d_row = mlp_out_f64 + static_cast<size_t>(m) * (H8 << 3);
  for (int h8 = threadIdx.x; h8 < H8; h8 += 256) {
    double2* dp = reinterpret_cast<double2*>(d_row + (h8 << 3));
    double2 d0 = dp[0];
    double2 d1 = dp[1];
    double2 d2 = dp[2];
    double2 d3 = dp[3];
    for (int j = 0; j < cnt; ++j) {
      uint4 su = exp_out[static_cast<size_t>(s_rel[j]) * H8 + h8];
      double w = static_cast<double>(s_w[j]);
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
      float2 s0 = __bfloat1622float2(s2[0]);
      float2 s1 = __bfloat1622float2(s2[1]);
      float2 s2f = __bfloat1622float2(s2[2]);
      float2 s3 = __bfloat1622float2(s2[3]);
      d0.x = fma(w, static_cast<double>(s0.x), d0.x);
      d0.y = fma(w, static_cast<double>(s0.y), d0.y);
      d1.x = fma(w, static_cast<double>(s1.x), d1.x);
      d1.y = fma(w, static_cast<double>(s1.y), d1.y);
      d2.x = fma(w, static_cast<double>(s2f.x), d2.x);
      d2.y = fma(w, static_cast<double>(s2f.y), d2.y);
      d3.x = fma(w, static_cast<double>(s3.x), d3.x);
      d3.y = fma(w, static_cast<double>(s3.y), d3.y);
    }
    dp[0] = d0;
    dp[1] = d1;
    dp[2] = d2;
    dp[3] = d3;
  }
}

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
    cudaStream_t stream) {
  if (M == 0 || batch_n == 0) return cudaSuccess;
  if (!exp_out || !d_tok_slots || !d_topk_weights || !mlp_out_f64 ||
      M < 0 || tk <= 0 || tk > 16 || H <= 0 || (H & 7) != 0 || batch_n < 0) {
    return cudaErrorInvalidValue;
  }
  generic_moe_range_gather_add_f64_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(exp_out),
      d_tok_slots, d_topk_weights,
      mlp_out_f64,
      tk, H >> 3, b_begin, b_begin + batch_n);
  return cudaGetLastError();
}

__global__ void generic_f64_to_bf16_vec8_kernel(
    const double* __restrict__ src,
    uint4* __restrict__ dst,
    size_t n_vec8) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec8) return;
  const double2* sp = reinterpret_cast<const double2*>(src + (i << 3));
  const double2 d0 = sp[0];
  const double2 d1 = sp[1];
  const double2 d2 = sp[2];
  const double2 d3 = sp[3];
  __nv_bfloat162 o2[4];
  o2[0] = __floats2bfloat162_rn(static_cast<float>(d0.x), static_cast<float>(d0.y));
  o2[1] = __floats2bfloat162_rn(static_cast<float>(d1.x), static_cast<float>(d1.y));
  o2[2] = __floats2bfloat162_rn(static_cast<float>(d2.x), static_cast<float>(d2.y));
  o2[3] = __floats2bfloat162_rn(static_cast<float>(d3.x), static_cast<float>(d3.y));
  dst[i] = *reinterpret_cast<const uint4*>(o2);
}

__global__ void generic_f64_to_bf16_scalar_kernel(
    const double* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(static_cast<float>(src[i]));
}

cudaError_t generic_f64_to_bf16(
    const double* src,
    __nv_bfloat16* dst,
    size_t n_elems,
    cudaStream_t stream) {
  if (n_elems == 0) return cudaSuccess;
  if (!src || !dst) return cudaErrorInvalidValue;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  if ((n_elems & 7ULL) == 0ULL && aligned16) {
    size_t nv = n_elems >> 3;
    int blocks = static_cast<int>((nv + 255ULL) >> 8);
    generic_f64_to_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(src, reinterpret_cast<uint4*>(dst), nv);
  } else {
    int blocks = static_cast<int>((n_elems + 255ULL) >> 8);
    generic_f64_to_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_elems);
  }
  return cudaGetLastError();
}

template <bool S_6B, bool F16ACC, int M_TILES, bool W4A4_LAYOUT = false>
__global__ void generic_marlin_w4a16_moe_grouped_bf16_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_tile_meta,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4,
    const int32_t* __restrict__ d_tile_exp_ids,
    const int32_t* __restrict__ d_n_tiles_opt,
    const uint4* __restrict__ b_host_all,
    const uint4* __restrict__ s_host_all,
    size_t host_b_stride_u4,
    size_t host_s_stride_u4) {
  if (d_n_tiles_opt && static_cast<int>(blockIdx.z) >= d_n_tiles_opt[0]) return;
  constexpr int STAGES = 2;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;  // 128 or 256 uint4
  constexpr int B_VEC_STG = BN_WARPS * 32;     // 128 uint4
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int tile_idx = blockIdx.z;
  int e = d_tile_meta[tile_idx * 3 + 0];
  int pos_start = d_tile_meta[tile_idx * 3 + 1];
  int row_count = d_tile_meta[tile_idx * 3 + 2];
  const bool is_host = (e < 0) && (b_host_all != nullptr) && (s_host_all != nullptr);
  const int real_e = (e < 0) ? (-1 - e) : e;
  int w_e = d_tile_exp_ids ? d_tile_exp_ids[tile_idx] : real_e;

  const uint4* B_slot = is_host
      ? (b_host_all + static_cast<size_t>(real_e) * host_b_stride_u4)
      : (B_pack_all + static_cast<size_t>(real_e) * b_stride_u4);
  const uint4* S_slot = is_host
      ? (s_host_all + static_cast<size_t>(real_e) * host_s_stride_u4)
      : (S_pack_all + static_cast<size_t>(real_e) * s_stride_u4);
  const float g_sc = (w_pts_all ? w_pts_all[w_e] : 1.0f) * 256.0f;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx = blockIdx.x;
  int k_tiles = K >> 6;
  int n_chunks = N >> 4;
  const bool do_mt1 = (M_TILES > 1) && (row_count > 16);

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    __half* dstA = reinterpret_cast<__half*>(sA + st * A_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;

    int idx = threadIdx.x;
    int c8 = idx & 7;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int r_loc = mt * 16 + (idx >> 3);
      int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
      if (r_loc < row_count) {
        int in_row = d_in_rows ? d_in_rows[pos_start + r_loc] : (pos_start + r_loc);
        uint4 raw = *reinterpret_cast<const uint4*>(
            A_bf16 + static_cast<size_t>(in_row) * K + k0 + (c8 << 3));
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 hf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f2 = __bfloat1622float2(bf[j]);
          f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
          f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
          hf[j] = __float22half2_rn(f2);
        }
        *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
      } else {
        *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (!is_host) {
      g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
      if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
    } else {
      dstB[b_idx] = gB[b_idx];
      if (threadIdx.x < S_VEC_STG) dstS[threadIdx.x] = gS[threadIdx.x];
    }
  };

  float acc[M_TILES][2][4];
  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
    }
  }

  issue_stage(0, 0);
  g_cp_async_commit();
  for (int it = 0; it < k_tiles; ++it) {
    int cur_s = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt > 0 && !do_mt1) continue;
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
      int swz_x = (r0 & 7) << 3;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }
    }

    int wc = warp_id;
    uint4 bv = curB[wc * 32 + lane];
    uint32_t bwords[4];
    if constexpr (W4A4_LAYOUT) {
      const int g4 = group << 2;
      const uint32_t sh = static_cast<uint32_t>(tid * 8);
      auto xpose = [&](uint32_t w) -> uint32_t {
        uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
        uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
        uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
        uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      };
      bwords[0] = xpose(bv.x);
      bwords[1] = xpose(bv.y);
      bwords[2] = xpose(bv.z);
      bwords[3] = xpose(bv.w);
    } else {
      bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
    }
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32;
      if constexpr (S_6B) {
        sc_u32 = g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
      } else {
        sc_u32 = sw[nt * 8 + group];
      }
      uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
      uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
      uint32_t u0, u1, u2, u3;
      uint32_t h0[M_TILES], h1[M_TILES];
      if constexpr (F16ACC) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { h0[mt] = 0u; h1[mt] = 0u; }
      }
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0 && !do_mt1) continue;
        if constexpr (F16ACC) {
          g_mma_f16_m16n8k16_f16acc(
              h0[mt], h1[mt],
              a_f[mt][0][0], a_f[mt][0][1], a_f[mt][0][2], a_f[mt][0][3], u0, u1);
          g_mma_f16_m16n8k16_f16acc(
              h0[mt], h1[mt],
              a_f[mt][1][0], a_f[mt][1][1], a_f[mt][1][2], a_f[mt][1][3], u2, u3);
        } else {
          g_mma_f16_m16n8k16(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a_f[mt][0][0], a_f[mt][0][1], a_f[mt][0][2], a_f[mt][0][3], u0, u1);
          g_mma_f16_m16n8k16(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a_f[mt][1][0], a_f[mt][1][1], a_f[mt][1][2], a_f[mt][1][3], u2, u3);
        }
      }
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0 && !do_mt1) continue;
        if constexpr (F16ACC) {
          g_mma_f16_m16n8k16_f16acc(
              h0[mt], h1[mt],
              a_f[mt][2][0], a_f[mt][2][1], a_f[mt][2][2], a_f[mt][2][3], u0, u1);
          g_mma_f16_m16n8k16_f16acc(
              h0[mt], h1[mt],
              a_f[mt][3][0], a_f[mt][3][1], a_f[mt][3][2], a_f[mt][3][3], u2, u3);
          float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[mt]));
          float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[mt]));
          acc[mt][nt][0] += f0.x;
          acc[mt][nt][1] += f0.y;
          acc[mt][nt][2] += f1.x;
          acc[mt][nt][3] += f1.y;
        } else {
          g_mma_f16_m16n8k16(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a_f[mt][2][0], a_f[mt][2][1], a_f[mt][2][2], a_f[mt][2][3], u0, u1);
          g_mma_f16_m16n8k16(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a_f[mt][3][0], a_f[mt][3][1], a_f[mt][3][2], a_f[mt][3][3], u2, u3);
        }
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt > 0 && !do_mt1) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    int out_r0 = (r0 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r0] : (pos_start + r0)) : -1;
    int out_r1 = (r1 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r1] : (pos_start + r1)) : -1;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
      if (out_r0 >= 0) {
        __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(acc[mt][nt][0] * g_sc, acc[mt][nt][1] * g_sc));
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r0) * N + col) = o0;
      }
      if (out_r1 >= 0) {
        __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(acc[mt][nt][2] * g_sc, acc[mt][nt][3] * g_sc));
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r1) * N + col) = o1;
      }
    }
  }
}

namespace {
constexpr int kMoeSplitK = 4;
constexpr int kMoeSkMaxTiles = 4;
constexpr int kMoeSkMaxN = 2048;
static float* g_moe_sk_part[16] = {};
static int32_t* g_moe_sk_cnt[16] = {};
}  // namespace

__device__ __forceinline__ float2 g_moe_ldcg_f32x2(const float2* ptr) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n"
               : "=f"(v.x), "=f"(v.y) : "l"(ptr));
  return v;
}

template <bool S_6B, bool W4A4_LAYOUT>
__global__ void __launch_bounds__(128)
generic_marlin_w4a16_moe_grouped_splitk_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_tile_meta,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    float* __restrict__ part_out,
    int32_t* __restrict__ tile_cnt,
    int N,
    int K,
    uint32_t s_base4,
    const int32_t* __restrict__ d_tile_exp_ids) {
  constexpr int STAGES = 2;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (16 * 64) / 8;  // 128 uint4
  constexpr int B_VEC_STG = BN_WARPS * 32;  // 128 uint4
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  const int n_tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int tile_idx = blockIdx.z;
  const int gn = gridDim.x;
  const int e = d_tile_meta[tile_idx * 3 + 0];
  const int pos_start = d_tile_meta[tile_idx * 3 + 1];
  const int row_count = d_tile_meta[tile_idx * 3 + 2];
  const int w_e = d_tile_exp_ids ? d_tile_exp_ids[tile_idx] : e;

  const uint4* B_slot = B_pack_all + static_cast<size_t>(e) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(e) * s_stride_u4;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int k_tiles = K >> 6;
  const int kt_begin = (k_tiles * sk) / kMoeSplitK;
  const int kt_end = (k_tiles * (sk + 1)) / kMoeSplitK;
  const int n_chunks = N >> 4;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    __half* dstA = reinterpret_cast<__half*>(sA + st * A_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    int idx = threadIdx.x;
    int r_loc = idx >> 3;
    int c8 = idx & 7;
    int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
    if (r_loc < row_count) {
      int in_row = d_in_rows ? d_in_rows[pos_start + r_loc] : (pos_start + r_loc);
      uint4 raw = *reinterpret_cast<const uint4*>(
          A_bf16 + static_cast<size_t>(in_row) * K + k0 + (c8 << 3));
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      __half2 hf[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bf[j]);
        f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
        f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
        hf[j] = __float22half2_rn(f2);
      }
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
    } else {
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][4];
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
  }

  if (kt_begin < kt_end) {
    issue_stage(kt_begin, 0);
    g_cp_async_commit();
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      int cur_s = it & 1;
      issue_stage(kt_begin + it + 1, (it + 1) & 1);
      g_cp_async_commit();
      g_cp_async_wait<1>();
      __syncthreads();

      const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
      const uint4* curB = sB + cur_s * B_VEC_STG;
      const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

      uint32_t a_f[4][4];
      int r0 = group;
      int r1 = r0 + 8;
      int swz_x = (r0 & 7) << 3;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }

      uint4 bv = curB[warp_id * 32 + lane];
      uint32_t bwords[4];
      if constexpr (W4A4_LAYOUT) {
        const int g4 = group << 2;
        const uint32_t sh = static_cast<uint32_t>(tid * 8);
        auto xpose = [&](uint32_t w) -> uint32_t {
          uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
          uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
          uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
          uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
          return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        };
        bwords[0] = xpose(bv.x);
        bwords[1] = xpose(bv.y);
        bwords[2] = xpose(bv.z);
        bwords[3] = xpose(bv.w);
      } else {
        bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
      }
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + warp_id * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + warp_id * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t sc_u32 = S_6B
            ? g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4)
            : sw[nt * 8 + group];
        uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
        uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
        uint32_t u0, u1, u2, u3;
        g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], u0, u1);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], u2, u3);
        g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], u0, u1);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], u2, u3);
      }
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  const int flat_tile = tile_idx * gn + n_tile_idx;
  float* dst_base = part_out + (static_cast<size_t>(flat_tile) * kMoeSplitK + sk) * (16 * 64);
  const int r0 = group;
  const int r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int lcol = warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < row_count) {
      *reinterpret_cast<float2*>(dst_base + r0 * 64 + lcol) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (r1 < row_count) {
      *reinterpret_cast<float2*>(dst_base + r1 * 64 + lcol) = make_float2(acc[nt][2], acc[nt][3]);
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[flat_tile], 1) + 1;
    s_is_last = (done == kMoeSplitK) ? 1 : 0;
    if (s_is_last) tile_cnt[flat_tile] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    const float g_sc = (w_pts_all ? w_pts_all[w_e] : 1.0f) * 256.0f;
    const int total_p = row_count * 32;
    const size_t base_off = static_cast<size_t>(flat_tile) * kMoeSplitK * (16 * 64);
    for (int idx = threadIdx.x; idx < total_p; idx += 128) {
      const int r = idx >> 5;
      const int c2 = (idx & 31) << 1;
      const int out_r = d_out_rows ? d_out_rows[pos_start + r] : (pos_start + r);
      const int col = n_tile_idx * 64 + c2;
      float s0 = 0.0f, s1 = 0.0f;
      #pragma unroll
      for (int sk_i = 0; sk_i < kMoeSplitK; ++sk_i) {
        const float2 v = g_moe_ldcg_f32x2(
            reinterpret_cast<const float2*>(part_out + base_off + static_cast<size_t>(sk_i) * (16 * 64) + r * 64 + c2));
        s0 += v.x;
        s1 += v.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r) * N + col) =
          __float22bfloat162_rn(make_float2(s0 * g_sc, s1 * g_sc));
    }
  }
}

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
    int s_base,
    int tile_m,
    const int32_t* d_tile_exp_ids,
    bool force_fp32acc,
    const int32_t* d_n_tiles_opt,
    const uint4* b_host_all,
    const uint4* s_host_all,
    size_t host_b_stride_u4,
    size_t host_s_stride_u4) {
  if (!a_bf16 || !b_pack_all || !s_pack_all || !d_tile_meta || !c_out ||
      n_tiles <= 0 || (N % 64) != 0 || (K % 64) != 0 || (tile_m != 16 && tile_m != 32)) {
    return (n_tiles == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  const int gn = N / 64;
  const bool use_s6b = (s_base >= 0);
  const bool use_f16acc = !force_fp32acc && cuda::get_marlin_prefill_f16acc_enabled();
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  static const bool use_moe_miss_splitk =
      (std::getenv("SMIDDY_MOE_MISS_SPLITK") &&
       std::string(std::getenv("SMIDDY_MOE_MISS_SPLITK")) == "1");
  if (use_moe_miss_splitk && tile_m == 16 && n_tiles >= 1 && n_tiles <= kMoeSkMaxTiles &&
      N <= kMoeSkMaxN && (K >> 6) >= 8 && d_n_tiles_opt == nullptr && b_host_all == nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16) {
      if (!g_moe_sk_part[dev] || !g_moe_sk_cnt[dev]) {
        init_generic_smalln_scratch(dev, stream);
      }
      if (g_moe_sk_part[dev] && g_moe_sk_cnt[dev]) {
        const size_t s_vec = use_s6b ? 12ULL : 16ULL;
        const size_t smem = 2ULL * (128ULL + 128ULL + s_vec) * sizeof(uint4);
        if (use_s6b) {
          generic_marlin_w4a16_moe_grouped_splitk_kernel<true, false>
              <<<dim3(gn, kMoeSplitK, n_tiles), 128, smem, stream>>>(
                  a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
                  d_in_rows, d_out_rows, c_out, g_moe_sk_part[dev], g_moe_sk_cnt[dev],
                  N, K, s_base4, d_tile_exp_ids);
        } else {
          generic_marlin_w4a16_moe_grouped_splitk_kernel<false, false>
              <<<dim3(gn, kMoeSplitK, n_tiles), 128, smem, stream>>>(
                  a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
                  d_in_rows, d_out_rows, c_out, g_moe_sk_part[dev], g_moe_sk_cnt[dev],
                  N, K, s_base4, d_tile_exp_ids);
        }
        return cudaGetLastError();
      }
    }
  }
  auto launch = [&]<bool S6B, bool F16A, int MT>() {
    constexpr size_t a_vec = (MT * 16 * 64) / 8;
    constexpr size_t s_vec = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (a_vec + 128ULL + s_vec) * sizeof(uint4);
    generic_marlin_w4a16_moe_grouped_bf16_kernel<S6B, F16A, MT><<<dim3(gn, 1, n_tiles), 128, smem, stream>>>(
        a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
        d_in_rows, d_out_rows, c_out, N, K, s_base4, d_tile_exp_ids,
        d_n_tiles_opt, b_host_all, s_host_all, host_b_stride_u4, host_s_stride_u4);
  };
  if (tile_m == 32) {
    if (use_s6b) {
      if (use_f16acc) launch.template operator()<true, true, 2>();
      else launch.template operator()<true, false, 2>();
    } else {
      if (use_f16acc) launch.template operator()<false, true, 2>();
      else launch.template operator()<false, false, 2>();
    }
  } else {
    if (use_s6b) {
      if (use_f16acc) launch.template operator()<true, true, 1>();
      else launch.template operator()<true, false, 1>();
    } else {
      if (use_f16acc) launch.template operator()<false, true, 1>();
      else launch.template operator()<false, false, 1>();
    }
  }
  return cudaGetLastError();
}

namespace {

__device__ __forceinline__ void g_cp_async_16B_z(void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_src), "r"(sz));
}

__device__ __forceinline__ void g_cp_async_4B_z(void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int sz = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem_src), "r"(sz));
}

__device__ __forceinline__ void g_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

static bool g_is_sm120_device() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  return (maj * 10 + min) == 120;
}

}  // namespace

template <bool S_6B, int M_TILES>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4_moe_grouped_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_tile_meta,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4,
    const int32_t* __restrict__ d_tile_exp_ids) {
  constexpr int STAGES = 2;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int AV = M_MAX * 2;
  constexpr int ASV = M_MAX / 4;
  constexpr int BV = BN_WARPS * 32;
  constexpr int SV = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * AV;
  uint4* sB = sAS + STAGES * ASV;
  uint4* sS = sB + STAGES * BV;
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];

  const int tile_idx = blockIdx.z;
  const int e = d_tile_meta[tile_idx * 3 + 0];
  const int pos_start = d_tile_meta[tile_idx * 3 + 1];
  const int row_count = d_tile_meta[tile_idx * 3 + 2];
  const int w_e = d_tile_exp_ids ? d_tile_exp_ids[tile_idx] : e;

  const uint4* B_slot = B_pack_all + static_cast<size_t>(e) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(e) * s_stride_u4;
  const float g_sc = w_pts_all ? w_pts_all[w_e] : 1.0f;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_tile_idx = blockIdx.x;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const int a_rb = K >> 1;
  const int as_rb = K >> 4;
  const bool do_mt1 = (M_TILES > 1) && (row_count > 16);

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dA = sA + st * AV;
    uint32_t* dAS = reinterpret_cast<uint32_t*>(sAS + st * ASV);
    uint4* dB = sB + st * BV;
    uint4* dS = sS + st * SV;
    if (threadIdx.x < AV) {
      int rl = threadIdx.x >> 1;
      int h = threadIdx.x & 1;
      bool valid = (rl < row_count);
      int in_row = valid ? (d_in_rows ? d_in_rows[pos_start + rl] : (pos_start + rl)) : 0;
      const uint8_t* src = valid ? (A_fp4 + static_cast<size_t>(in_row) * a_rb + kt * 32 + (h << 4)) : A_fp4;
      g_cp_async_16B_z(dA + ((rl << 1) | (h ^ ((rl >> 2) & 1))), src, valid);
    }
    if (threadIdx.x < M_MAX) {
      int r2 = threadIdx.x;
      bool valid = (r2 < row_count);
      int in_row = valid ? (d_in_rows ? d_in_rows[pos_start + r2] : (pos_start + r2)) : 0;
      const uint8_t* src = valid ? (A_sc + static_cast<size_t>(in_row) * as_rb + kt * 4) : A_sc;
      g_cp_async_4B_z(dAS + r2, src, valid);
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dB + b_idx, gB + b_idx);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < SV) g_cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[M_TILES][2][4] = {};
  issue_stage(0, 0);
  g_cp_async_commit();
  for (int it = 0; it < k_tiles; ++it) {
    int cs = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cs * AV);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cs * ASV);
    const uint4* cB = sB + cs * BV;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cs * SV);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += 128) {
        sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }

    uint32_t af[M_TILES][4];
    uint32_t sfa[M_TILES];
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    int rn = lane & 7, ti = lane >> 3;
#endif
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt > 0 && !do_mt1) continue;
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
          cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[mt][0]), "=r"(af[mt][1]), "=r"(af[mt][2]), "=r"(af[mt][3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[mt][0] = cA[r0 * 8 + (tid ^ swx)];
      af[mt][1] = cA[r1 * 8 + (tid ^ swx)];
      af[mt][2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
      af[mt][3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      sfa[mt] = cAS[(tid & 1) ? r1 : r0];
    }

    uint4 bv = cB[warp_id * 32 + lane];
    uint32_t sf0, sf1;
    if constexpr (S_6B) {
      sf0 = sS_u32[warp_id * 16 + group];
      sf1 = sS_u32[warp_id * 16 + 8 + group];
    } else {
      sf0 = cS[warp_id * 16 + group];
      sf1 = cS[warp_id * 16 + 8 + group];
    }
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt > 0 && !do_mt1) continue;
      g_mma_nvfp4_m16n8k64(
          acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
          af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.x, bv.y, sfa[mt], sf0);
      g_mma_nvfp4_m16n8k64(
          acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
          af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.z, bv.w, sfa[mt], sf1);
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt > 0 && !do_mt1) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    int out_r0 = (r0 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r0] : (pos_start + r0)) : -1;
    int out_r1 = (r1 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r1] : (pos_start + r1)) : -1;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
      if (out_r0 >= 0) {
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r0) * N + col) =
            __float22bfloat162_rn(make_float2(acc[mt][nt][0] * g_sc, acc[mt][nt][1] * g_sc));
      }
      if (out_r1 >= 0) {
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r1) * N + col) =
            __float22bfloat162_rn(make_float2(acc[mt][nt][2] * g_sc, acc[mt][nt][3] * g_sc));
      }
    }
  }
}

template <bool S_6B>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4_moe_decode_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_exp_ids,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    int in_div,
    const int32_t* __restrict__ d_cache_slots,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4) {
  constexpr int STAGES = 2;
  constexpr int M_MAX = 16;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int AV = M_MAX * 2;
  constexpr int ASV = M_MAX / 4;
  constexpr int BV = BN_WARPS * 32;
  constexpr int SV = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * AV;
  uint4* sB = sAS + STAGES * ASV;
  uint4* sS = sB + STAGES * BV;
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];

  const int slot = blockIdx.z;
  const int e = d_exp_ids[slot];
  const int cs = d_cache_slots ? d_cache_slots[slot] : e;
  const int in_row = d_in_rows ? d_in_rows[slot] : (in_batched ? (slot / in_div) : 0);
  const int out_row = d_out_rows ? d_out_rows[slot] : slot;

  const uint4* B_slot = B_pack_all + static_cast<size_t>(cs) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(cs) * s_stride_u4;
  const float g_sc = w_pts_all ? w_pts_all[e] : 1.0f;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_tile_idx = blockIdx.x;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const int a_rb = K >> 1;
  const int as_rb = K >> 4;

  const uint8_t* a_row_ptr = A_fp4 + static_cast<size_t>(in_row) * a_rb;
  const uint8_t* as_row_ptr = A_sc + static_cast<size_t>(in_row) * as_rb;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dA = sA + st * AV;
    uint32_t* dAS = reinterpret_cast<uint32_t*>(sAS + st * ASV);
    uint4* dB = sB + st * BV;
    uint4* dS = sS + st * SV;
    if (threadIdx.x < AV) {
      int rl = threadIdx.x >> 1;
      int h = threadIdx.x & 1;
      bool valid = (rl == 0);
      const uint8_t* src = valid ? (a_row_ptr + kt * 32 + (h << 4)) : A_fp4;
      g_cp_async_16B_z(dA + ((rl << 1) | (h ^ ((rl >> 2) & 1))), src, valid);
    }
    if (threadIdx.x < M_MAX) {
      bool valid = (threadIdx.x == 0);
      const uint8_t* src = valid ? (as_row_ptr + kt * 4) : A_sc;
      g_cp_async_4B_z(dAS + threadIdx.x, src, valid);
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dB + b_idx, gB + b_idx);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < SV) g_cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][4] = {};
  issue_stage(0, 0);
  g_cp_async_commit();
  for (int it = 0; it < k_tiles; ++it) {
    int st_cur = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + st_cur * AV);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + st_cur * ASV);
    const uint4* cB = sB + st_cur * BV;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + st_cur * SV);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += 128) {
        sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }

    uint32_t af[4];
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    int rn = lane & 7, ti = lane >> 3;
    int rm = (ti & 1) * 8 + rn;
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
        cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(sp));
#else
    int r0 = group, r1 = r0 + 8;
    int swx = ((r0 >> 2) & 1) << 2;
    af[0] = cA[r0 * 8 + (tid ^ swx)];
    af[1] = cA[r1 * 8 + (tid ^ swx)];
    af[2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
    af[3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
    uint32_t sfa = cAS[(tid & 1) ? (group + 8) : group];
    uint4 bv = cB[warp_id * 32 + lane];
    uint32_t sf0, sf1;
    if constexpr (S_6B) {
      sf0 = sS_u32[warp_id * 16 + group];
      sf1 = sS_u32[warp_id * 16 + 8 + group];
    } else {
      sf0 = cS[warp_id * 16 + group];
      sf1 = cS[warp_id * 16 + 8 + group];
    }
    g_mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                         af[0], af[1], af[2], af[3], bv.x, bv.y, sfa, sf0);
    g_mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                         af[0], af[1], af[2], af[3], bv.z, bv.w, sfa, sf1);
    __syncthreads();
  }
  g_cp_async_wait<0>();

  if (group == 0) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
      *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_row) * N + col) =
          __float22bfloat162_rn(make_float2(acc[nt][0] * g_sc, acc[nt][1] * g_sc));
    }
  }
}

template <bool S_6B>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4_moe_grouped_64x128_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_tile_meta,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4,
    const int32_t* __restrict__ d_tile_exp_ids) {
  constexpr int STAGES = 2;
  constexpr int M_TILES = 4;
  constexpr int M_MAX = M_TILES * 16;  // 64
  constexpr int BN_CHUNKS = 8;         // 128 columns (2 chunks per warp)
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int AV = M_MAX * 2;        // 128 uint4 (2 KB)
  constexpr int ASV = M_MAX / 4;       // 16 uint4 (256 B)
  constexpr int BV = BN_CHUNKS * 32;   // 256 uint4 (4 KB)
  constexpr int SV = BN_CHUNKS * SV_PER_CHUNK;  // 24 or 32 uint4

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * AV;
  uint4* sB = sAS + STAGES * ASV;
  uint4* sS = sB + STAGES * BV;
  __shared__ uint32_t sS_u32[S_6B ? (BN_CHUNKS * 16) : 1];

  const int tile_idx = blockIdx.z;
  const int e = d_tile_meta[tile_idx * 3 + 0];
  const int pos_start = d_tile_meta[tile_idx * 3 + 1];
  const int row_count = d_tile_meta[tile_idx * 3 + 2];
  const int w_e = d_tile_exp_ids ? d_tile_exp_ids[tile_idx] : e;

  const uint4* B_slot = B_pack_all + static_cast<size_t>(e) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(e) * s_stride_u4;
  const float g_sc = w_pts_all ? w_pts_all[w_e] : 1.0f;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_tile_idx = blockIdx.x;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const int a_rb = K >> 1;
  const int as_rb = K >> 4;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dA = sA + st * AV;
    uint32_t* dAS = reinterpret_cast<uint32_t*>(sAS + st * ASV);
    uint4* dB = sB + st * BV;
    uint4* dS = sS + st * SV;
    {
      int rl = threadIdx.x >> 1;
      int h = threadIdx.x & 1;
      bool valid = (rl < row_count);
      int in_row = valid ? (d_in_rows ? d_in_rows[pos_start + rl] : (pos_start + rl)) : 0;
      const uint8_t* src = valid ? (A_fp4 + static_cast<size_t>(in_row) * a_rb + kt * 32 + (h << 4)) : A_fp4;
      g_cp_async_16B_z(dA + ((rl << 1) | (h ^ ((rl >> 2) & 1))), src, valid);
    }
    if (threadIdx.x < M_MAX) {
      int r2 = threadIdx.x;
      bool valid = (r2 < row_count);
      int in_row = valid ? (d_in_rows ? d_in_rows[pos_start + r2] : (pos_start + r2)) : 0;
      const uint8_t* src = valid ? (A_sc + static_cast<size_t>(in_row) * as_rb + kt * 4) : A_sc;
      g_cp_async_4B_z(dAS + r2, src, valid);
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_CHUNKS) * 32;
    g_cp_async_16B_L2(dB + threadIdx.x, gB + threadIdx.x);
    g_cp_async_16B_L2(dB + threadIdx.x + 128, gB + threadIdx.x + 128);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_CHUNKS) * SV_PER_CHUNK;
    if (threadIdx.x < SV) g_cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[M_TILES][4][4] = {};
  issue_stage(0, 0);
  g_cp_async_commit();
  for (int it = 0; it < k_tiles; ++it) {
    int cs = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cs * AV);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cs * ASV);
    const uint4* cB = sB + cs * BV;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cs * SV);
    if constexpr (S_6B) {
      sS_u32[threadIdx.x] = g_load_s6_word(cS + (threadIdx.x >> 2) * 3, threadIdx.x & 3, s_base4);
      __syncthreads();
    }

    uint32_t af[M_TILES][4];
    uint32_t sfa[M_TILES];
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    int rn = lane & 7, ti = lane >> 3;
#endif
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt * 16 >= row_count) continue;
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
          cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[mt][0]), "=r"(af[mt][1]), "=r"(af[mt][2]), "=r"(af[mt][3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[mt][0] = cA[r0 * 8 + (tid ^ swx)];
      af[mt][1] = cA[r1 * 8 + (tid ^ swx)];
      af[mt][2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
      af[mt][3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      sfa[mt] = cAS[(tid & 1) ? r1 : r0];
    }

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      int c_idx = warp_id * 2 + ch;
      uint4 bv = cB[c_idx * 32 + lane];
      uint32_t sf0, sf1;
      if constexpr (S_6B) {
        sf0 = sS_u32[c_idx * 16 + group];
        sf1 = sS_u32[c_idx * 16 + 8 + group];
      } else {
        sf0 = cS[c_idx * 16 + group];
        sf1 = cS[c_idx * 16 + 8 + group];
      }
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt * 16 >= row_count) continue;
        g_mma_nvfp4_m16n8k64(
            acc[mt][ch * 2 + 0][0], acc[mt][ch * 2 + 0][1], acc[mt][ch * 2 + 0][2], acc[mt][ch * 2 + 0][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.x, bv.y, sfa[mt], sf0);
        g_mma_nvfp4_m16n8k64(
            acc[mt][ch * 2 + 1][0], acc[mt][ch * 2 + 1][1], acc[mt][ch * 2 + 1][2], acc[mt][ch * 2 + 1][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.z, bv.w, sfa[mt], sf1);
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt * 16 >= row_count) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    int out_r0 = (r0 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r0] : (pos_start + r0)) : -1;
    int out_r1 = (r1 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r1] : (pos_start + r1)) : -1;
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int col = n_tile_idx * 128 + warp_id * 32 + ch * 16 + nt * 8 + tid * 2;
        if (out_r0 >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r0) * N + col) =
              __float22bfloat162_rn(make_float2(acc[mt][ch * 2 + nt][0] * g_sc, acc[mt][ch * 2 + nt][1] * g_sc));
        }
        if (out_r1 >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r1) * N + col) =
              __float22bfloat162_rn(make_float2(acc[mt][ch * 2 + nt][2] * g_sc, acc[mt][ch * 2 + nt][3] * g_sc));
        }
      }
    }
  }
}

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
    int s_base,
    int tile_m,
    const int32_t* d_tile_exp_ids) {
  if (n_tiles == 0) return cudaSuccess;
  if (!a_fp4 || !a_sc || !b_pack_all || !s_pack_all || !d_tile_meta || !c_out ||
      n_tiles < 0 || (N % 64) != 0 || (K % 64) != 0 ||
      (tile_m != 16 && tile_m != 32 && tile_m != 64)) {
    return cudaErrorInvalidValue;
  }
  if (tile_m == 64 && (N % 128) != 0) return cudaErrorInvalidValue;
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  if (tile_m == 64) {
    const int gn = N / 128;
    auto launch64 = [&]<bool S6B>() {
      constexpr size_t av = 64 * 2;
      constexpr size_t asv = 64 / 4;
      constexpr size_t sv = S6B ? 24ULL : 32ULL;
      size_t smem = 2ULL * (av + asv + 256ULL + sv) * sizeof(uint4);
      generic_marlin_w4a4_moe_grouped_64x128_nvfp4_kernel<S6B><<<dim3(gn, 1, n_tiles), 128, smem, stream>>>(
          a_fp4, a_sc, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
          d_in_rows, d_out_rows, c_out, N, K, s_base4, d_tile_exp_ids);
    };
    if (use_s6b) launch64.template operator()<true>();
    else launch64.template operator()<false>();
    return cudaGetLastError();
  }
  const int gn = N / 64;
  auto launch = [&]<bool S6B, int MT>() {
    constexpr size_t av = MT * 16 * 2;
    constexpr size_t asv = (MT * 16) / 4;
    constexpr size_t sv = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (av + asv + 128ULL + sv) * sizeof(uint4);
    generic_marlin_w4a4_moe_grouped_nvfp4_kernel<S6B, MT><<<dim3(gn, 1, n_tiles), 128, smem, stream>>>(
        a_fp4, a_sc, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
        d_in_rows, d_out_rows, c_out, N, K, s_base4, d_tile_exp_ids);
  };
  if (tile_m == 32) {
    if (use_s6b) launch.template operator()<true, 2>();
    else launch.template operator()<false, 2>();
  } else {
    if (use_s6b) launch.template operator()<true, 1>();
    else launch.template operator()<false, 1>();
  }
  return cudaGetLastError();
}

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
    int s_base,
    int in_div,
    const int32_t* d_cache_slots,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows) {
  if (n_slots == 0) return cudaSuccess;
  if (!a_fp4 || !a_sc || !b_pack_all || !s_pack_all || !d_exp_ids || !c_out ||
      n_slots < 0 || (N % 64) != 0 || (K % 64) != 0 || in_div <= 0) {
    return cudaErrorInvalidValue;
  }
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  const int gn = N / 64;
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool S6B>() {
    constexpr size_t av = 32;
    constexpr size_t asv = 4;
    constexpr size_t sv = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (av + asv + 128ULL + sv) * sizeof(uint4);
    generic_marlin_w4a4_moe_decode_nvfp4_kernel<S6B><<<dim3(gn, 1, n_slots), 128, smem, stream>>>(
        a_fp4, a_sc, b_pack_all, s_pack_all, w_pts_all, d_exp_ids, b_stride_u4, s_stride_u4,
        in_batched, in_div, d_cache_slots, d_in_rows, d_out_rows, c_out, N, K, s_base4);
  };
  if (use_s6b) launch.template operator()<true>();
  else launch.template operator()<false>();
  return cudaGetLastError();
}

namespace {

__device__ __forceinline__ void g_dequant_w4a4_u32_to_f32x8(
    uint32_t w32, uint32_t sc_byte, float out[8]) {
  uint16_t h16 = static_cast<uint16_t>((sc_byte & 0x7Fu) << 7);
  float sf = __half2float(*reinterpret_cast<const __half*>(&h16));
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t t0 = g_cvt_e2m1x2_to_f16x2_u32(w32 & 0xFFu);
  uint32_t t1 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 8) & 0xFFu);
  uint32_t t2 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 16) & 0xFFu);
  uint32_t t3 = g_cvt_e2m1x2_to_f16x2_u32((w32 >> 24) & 0xFFu);
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&t0));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&t1));
  float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&t2));
  float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&t3));
  out[0] = f0.x * sf; out[1] = f0.y * sf;
  out[2] = f1.x * sf; out[3] = f1.y * sf;
  out[4] = f2.x * sf; out[5] = f2.y * sf;
  out[6] = f3.x * sf; out[7] = f3.y * sf;
#else
  constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[j] = kLut[(w32 >> (j * 4)) & 0xFu] * sf;
  }
#endif
}

}  // namespace

template <bool S_6B>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4b_w4a16_moe_decode_bf16_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_exp_ids,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    int in_div,
    const int32_t* __restrict__ d_cache_slots,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4) {
  constexpr int STAGES = 2;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int BV = BN_WARPS * 32;
  constexpr int SV = BN_WARPS * SV_PER_CHUNK;

  __shared__ __align__(16) float sA[STAGES][64];
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];
  extern __shared__ uint4 smem[];
  uint4* sB = smem;
  uint4* sS = sB + STAGES * BV;

  const int slot = blockIdx.z;
  const int e = d_exp_ids ? d_exp_ids[slot] : 0;
  const int cs = d_cache_slots ? d_cache_slots[slot] : e;
  const int in_row = d_in_rows ? d_in_rows[slot] : (in_batched ? (slot / in_div) : 0);
  const int out_row = d_out_rows ? d_out_rows[slot] : slot;

  const uint4* B_slot = B_pack_all + static_cast<size_t>(cs) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(cs) * s_stride_u4;
  const float g_sc = (w_pts_all ? w_pts_all[e] : 1.0f) * 256.0f;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_tile_idx = blockIdx.x;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const __nv_bfloat16* a_row_ptr = A_bf16 + static_cast<size_t>(in_row) * K;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dB = sB + st * BV;
    uint4* dS = sS + st * SV;
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dB + b_idx, gB + b_idx);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < SV) g_cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
    if (threadIdx.x < 8) {
      int c8 = threadIdx.x << 3;
      uint4 raw = *reinterpret_cast<const uint4*>(a_row_ptr + kt * 64 + c8);
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      float2 f0 = __bfloat1622float2(bf[0]);
      float2 f1 = __bfloat1622float2(bf[1]);
      float2 f2 = __bfloat1622float2(bf[2]);
      float2 f3 = __bfloat1622float2(bf[3]);
      *reinterpret_cast<float4*>(&sA[st][c8]) = make_float4(f0.x, f0.y, f1.x, f1.y);
      *reinterpret_cast<float4*>(&sA[st][c8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
  };

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  issue_stage(0, 0);
  g_cp_async_commit();
  const int k_lo = t << 3;
  const int k_hi = 32 + k_lo;
  const uint32_t sh_lo = static_cast<uint32_t>((t >> 1) * 8);
  const uint32_t sh_hi = static_cast<uint32_t>((2 + (t >> 1)) * 8);
  for (int it = 0; it < k_tiles; ++it) {
    int st_cur = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint4* cB = sB + st_cur * BV;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + st_cur * SV);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += 128) {
        sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }

    uint4 bv = cB[warp_id * 32 + lane];
    uint32_t sc0, sc1;
    if constexpr (S_6B) {
      sc0 = sS_u32[warp_id * 16 + g];
      sc1 = sS_u32[warp_id * 16 + 8 + g];
    } else {
      sc0 = cS[warp_id * 16 + g];
      sc1 = cS[warp_id * 16 + 8 + g];
    }
    float wx[8], wy[8], wz[8], ww[8];
    g_dequant_w4a4_u32_to_f32x8(bv.x, sc0 >> sh_lo, wx);
    g_dequant_w4a4_u32_to_f32x8(bv.y, sc0 >> sh_hi, wy);
    g_dequant_w4a4_u32_to_f32x8(bv.z, sc1 >> sh_lo, wz);
    g_dequant_w4a4_u32_to_f32x8(bv.w, sc1 >> sh_hi, ww);

    float4 al0 = *reinterpret_cast<const float4*>(&sA[st_cur][k_lo]);
    float4 al1 = *reinterpret_cast<const float4*>(&sA[st_cur][k_lo + 4]);
    float4 ah0 = *reinterpret_cast<const float4*>(&sA[st_cur][k_hi]);
    float4 ah1 = *reinterpret_cast<const float4*>(&sA[st_cur][k_hi + 4]);
    acc0 = fmaf(wx[0], al0.x, acc0); acc0 = fmaf(wx[1], al0.y, acc0);
    acc0 = fmaf(wx[2], al0.z, acc0); acc0 = fmaf(wx[3], al0.w, acc0);
    acc0 = fmaf(wx[4], al1.x, acc0); acc0 = fmaf(wx[5], al1.y, acc0);
    acc0 = fmaf(wx[6], al1.z, acc0); acc0 = fmaf(wx[7], al1.w, acc0);
    acc0 = fmaf(wy[0], ah0.x, acc0); acc0 = fmaf(wy[1], ah0.y, acc0);
    acc0 = fmaf(wy[2], ah0.z, acc0); acc0 = fmaf(wy[3], ah0.w, acc0);
    acc0 = fmaf(wy[4], ah1.x, acc0); acc0 = fmaf(wy[5], ah1.y, acc0);
    acc0 = fmaf(wy[6], ah1.z, acc0); acc0 = fmaf(wy[7], ah1.w, acc0);
    acc1 = fmaf(wz[0], al0.x, acc1); acc1 = fmaf(wz[1], al0.y, acc1);
    acc1 = fmaf(wz[2], al0.z, acc1); acc1 = fmaf(wz[3], al0.w, acc1);
    acc1 = fmaf(wz[4], al1.x, acc1); acc1 = fmaf(wz[5], al1.y, acc1);
    acc1 = fmaf(wz[6], al1.z, acc1); acc1 = fmaf(wz[7], al1.w, acc1);
    acc1 = fmaf(ww[0], ah0.x, acc1); acc1 = fmaf(ww[1], ah0.y, acc1);
    acc1 = fmaf(ww[2], ah0.z, acc1); acc1 = fmaf(ww[3], ah0.w, acc1);
    acc1 = fmaf(ww[4], ah1.x, acc1); acc1 = fmaf(ww[5], ah1.y, acc1);
    acc1 = fmaf(ww[6], ah1.z, acc1); acc1 = fmaf(ww[7], ah1.w, acc1);
    __syncthreads();
  }
  g_cp_async_wait<0>();

  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
  if (t == 0) {
    const int col0 = n_tile_idx * 64 + warp_id * 16 + g;
    C_out[static_cast<size_t>(out_row) * N + col0] = __float2bfloat16_rn(acc0 * g_sc);
    C_out[static_cast<size_t>(out_row) * N + col0 + 8] = __float2bfloat16_rn(acc1 * g_sc);
  }
}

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
    int s_base,
    int tile_m,
    const int32_t* d_tile_exp_ids,
    bool force_fp32acc,
    const int32_t* d_n_tiles_opt,
    const uint4* b_host_all,
    const uint4* s_host_all,
    size_t host_b_stride_u4,
    size_t host_s_stride_u4) {
  if (!a_bf16 || !b_pack_all || !s_pack_all || !d_tile_meta || !c_out ||
      n_tiles <= 0 || (N % 64) != 0 || (K % 64) != 0 || (tile_m != 16 && tile_m != 32)) {
    return (n_tiles == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  const int gn = N / 64;
  const bool use_s6b = (s_base >= 0);
  const bool use_f16acc = !force_fp32acc && cuda::get_marlin_prefill_f16acc_enabled();
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  static const bool use_moe_miss_splitk =
      (std::getenv("SMIDDY_MOE_MISS_SPLITK") &&
       std::string(std::getenv("SMIDDY_MOE_MISS_SPLITK")) == "1");
  if (use_moe_miss_splitk && tile_m == 16 && n_tiles >= 1 && n_tiles <= kMoeSkMaxTiles &&
      N <= kMoeSkMaxN && (K >> 6) >= 8 && d_n_tiles_opt == nullptr && b_host_all == nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16) {
      if (!g_moe_sk_part[dev] || !g_moe_sk_cnt[dev]) {
        init_generic_smalln_scratch(dev, stream);
      }
      if (g_moe_sk_part[dev] && g_moe_sk_cnt[dev]) {
        const size_t s_vec = use_s6b ? 12ULL : 16ULL;
        const size_t smem = 2ULL * (128ULL + 128ULL + s_vec) * sizeof(uint4);
        if (use_s6b) {
          generic_marlin_w4a16_moe_grouped_splitk_kernel<true, true>
              <<<dim3(gn, kMoeSplitK, n_tiles), 128, smem, stream>>>(
                  a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
                  d_in_rows, d_out_rows, c_out, g_moe_sk_part[dev], g_moe_sk_cnt[dev],
                  N, K, s_base4, d_tile_exp_ids);
        } else {
          generic_marlin_w4a16_moe_grouped_splitk_kernel<false, true>
              <<<dim3(gn, kMoeSplitK, n_tiles), 128, smem, stream>>>(
                  a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
                  d_in_rows, d_out_rows, c_out, g_moe_sk_part[dev], g_moe_sk_cnt[dev],
                  N, K, s_base4, d_tile_exp_ids);
        }
        return cudaGetLastError();
      }
    }
  }
  auto launch = [&]<bool S6B, bool F16A, int MT>() {
    constexpr size_t a_vec = (MT * 16 * 64) / 8;
    constexpr size_t s_vec = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (a_vec + 128ULL + s_vec) * sizeof(uint4);
    generic_marlin_w4a16_moe_grouped_bf16_kernel<S6B, F16A, MT, true><<<dim3(gn, 1, n_tiles), 128, smem, stream>>>(
        a_bf16, b_pack_all, s_pack_all, w_pts_all, d_tile_meta, b_stride_u4, s_stride_u4,
        d_in_rows, d_out_rows, c_out, N, K, s_base4, d_tile_exp_ids,
        d_n_tiles_opt, b_host_all, s_host_all, host_b_stride_u4, host_s_stride_u4);
  };
  if (tile_m == 32) {
    if (use_s6b) {
      if (use_f16acc) launch.template operator()<true, true, 2>();
      else launch.template operator()<true, false, 2>();
    } else {
      if (use_f16acc) launch.template operator()<false, true, 2>();
      else launch.template operator()<false, false, 2>();
    }
  } else {
    if (use_s6b) {
      if (use_f16acc) launch.template operator()<true, true, 1>();
      else launch.template operator()<true, false, 1>();
    } else {
      if (use_f16acc) launch.template operator()<false, true, 1>();
      else launch.template operator()<false, false, 1>();
    }
  }
  return cudaGetLastError();
}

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
    int s_base,
    int in_div,
    const int32_t* d_cache_slots,
    const int32_t* d_in_rows,
    const int32_t* d_out_rows) {
  if (n_slots == 0) return cudaSuccess;
  if (!a_bf16 || !b_pack_all || !s_pack_all || !d_exp_ids || !c_out ||
      n_slots < 0 || (N % 64) != 0 || (K % 64) != 0 || in_div <= 0) {
    return cudaErrorInvalidValue;
  }
  const int gn = N / 64;
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool S6B>() {
    constexpr size_t sv = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (128ULL + sv) * sizeof(uint4);
    generic_marlin_w4a4b_w4a16_moe_decode_bf16_kernel<S6B><<<dim3(gn, 1, n_slots), 128, smem, stream>>>(
        a_bf16, b_pack_all, s_pack_all, w_pts_all, d_exp_ids, b_stride_u4, s_stride_u4,
        in_batched, in_div, d_cache_slots, d_in_rows, d_out_rows, c_out, N, K, s_base4);
  };
  if (use_s6b) launch.template operator()<true>();
  else launch.template operator()<false>();
  return cudaGetLastError();
}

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
    int s_base) {
  if (M == 0) return cudaSuccess;
  if (!a_bf16 || !b_pack || !s_pack || !c_out || M < 0 || (N % 64) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const int gn = N / 64;
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool S6B>() {
    constexpr size_t sv = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (128ULL + sv) * sizeof(uint4);
    generic_marlin_w4a4b_w4a16_moe_decode_bf16_kernel<S6B><<<dim3(gn, 1, M), 128, smem, stream>>>(
        a_bf16, b_pack, s_pack, w_pts, nullptr, 0, 0,
        (M > 1), 1, nullptr, nullptr, nullptr, c_out, N, K, s_base4);
  };
  if (use_s6b) launch.template operator()<true>();
  else launch.template operator()<false>();
  return cudaGetLastError();
}

__global__ void generic_split_2d_bf16_u4_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst_a,
    uint4* __restrict__ dst_b,
    int M,
    int a8,
    int b8) {
  const int row8 = a8 + b8;
  const int64_t total = static_cast<int64_t>(M) * row8;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t m = idx / row8;
  const int c = static_cast<int>(idx - m * row8);
  uint4 v = src[idx];
  if (c < a8) dst_a[m * a8 + c] = v;
  else dst_b[m * b8 + (c - a8)] = v;
}

__global__ void generic_split_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_a,
    __nv_bfloat16* __restrict__ dst_b,
    int M,
    int dim_a,
    int dim_b) {
  const int row = dim_a + dim_b;
  const int64_t total = static_cast<int64_t>(M) * row;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t m = idx / row;
  const int c = static_cast<int>(idx - m * row);
  __nv_bfloat16 v = src[idx];
  if (c < dim_a) dst_a[m * dim_a + c] = v;
  else dst_b[m * dim_b + (c - dim_a)] = v;
}

cudaError_t generic_split_2d_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst_a,
    __nv_bfloat16* dst_b,
    int M,
    int dim_a,
    int dim_b,
    cudaStream_t stream) {
  if (M <= 0 || dim_a < 0 || dim_b < 0 || (dim_a + dim_b) == 0) return cudaErrorInvalidValue;
  if (!src || (dim_a > 0 && !dst_a) || (dim_b > 0 && !dst_b)) return cudaErrorInvalidValue;
  const bool al16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_a) |
                      reinterpret_cast<uintptr_t>(dst_b)) & 15u) == 0;
  constexpr int threads = 256;
  if (al16 && (dim_a & 7) == 0 && (dim_b & 7) == 0) {
    int64_t n = static_cast<int64_t>(M) * ((dim_a + dim_b) >> 3);
    int blocks = static_cast<int>((n + threads - 1) / threads);
    generic_split_2d_bf16_u4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src),
        reinterpret_cast<uint4*>(dst_a),
        reinterpret_cast<uint4*>(dst_b),
        M, dim_a >> 3, dim_b >> 3);
    return cudaGetLastError();
  }
  int64_t n = static_cast<int64_t>(M) * (dim_a + dim_b);
  int blocks = static_cast<int>((n + threads - 1) / threads);
  generic_split_2d_bf16_kernel<<<blocks, threads, 0, stream>>>(src, dst_a, dst_b, M, dim_a, dim_b);
  return cudaGetLastError();
}

__device__ __forceinline__ uint2 g_pack_f32x16_to_nvfp4(
    const float vals[16], uint8_t& sc_out) {
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(vals[j]));
  float raw_sc = fminf(amax * (1.0f / 6.0f), kFp8E4M3Max);
  __nv_fp8_storage_t sc_byte = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  sc_out = static_cast<uint8_t>(sc_byte);
  float sc_f = __half2float(__half_raw{__nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3)});
  float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
  uint8_t p8[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float a = vals[2 * j + 0] * inv_sc;
    float b = vals[2 * j + 1] * inv_sc;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t out_u32;
    asm volatile(
        "{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\ncvt.u32.u8 %0, r;\n}\n"
        : "=r"(out_u32)
        : "f"(a), "f"(b));
    p8[j] = static_cast<uint8_t>(out_u32 & 0xFFu);
#else
    uint8_t lo = fp32_to_fp4_e2m1_rn(a) & 0x0Fu;
    uint8_t hi = fp32_to_fp4_e2m1_rn(b) & 0x0Fu;
    p8[j] = lo | (hi << 4);
#endif
  }
  return *reinterpret_cast<const uint2*>(p8);
}

template <int N_BLK, bool DO_QUANT, bool DO_INJ, bool DO_PREV_INJ = false, int INJ_N = 8, bool WRITE_NORM = true>
__global__ void __launch_bounds__(256)
generic_hc_norm_quant_inject_bf16_kernel(
    __nv_bfloat16* __restrict__ x_hc,
    const __nv_bfloat16* __restrict__ prev_sub_out,
    const __nv_bfloat16* __restrict__ prev_inj_logits,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ inject_w,
    __nv_bfloat16* __restrict__ norm_out,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    __nv_bfloat16* __restrict__ inject_out,
    int H,
    int inject_n,
    float eps,
    float* __restrict__ inv_rms_out = nullptr) {
  constexpr int HC = 4;
  const int hcH = HC * H;
  const int m = blockIdx.x;
  const int c = threadIdx.x >> 6;   // 0..3
  const int lt = threadIdx.x & 63;  // 0..63
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __nv_bfloat16* x_row = x_hc + static_cast<size_t>(m) * hcH + static_cast<size_t>(c) * H;
  const __nv_bfloat16* w_grp = norm_w + static_cast<size_t>(c) * H;
  __nv_bfloat16* o_row = WRITE_NORM ? (norm_out + static_cast<size_t>(m) * hcH + static_cast<size_t>(c) * H) : nullptr;
  const float w_prev = DO_PREV_INJ
      ? (2.0f * qwen4_sigmoidf(__bfloat162float(prev_inj_logits[static_cast<size_t>(m) * HC + c]) * 0.25f))
      : 0.0f;
  const __nv_bfloat16* sub_row = DO_PREV_INJ ? (prev_sub_out + static_cast<size_t>(m) * H) : nullptr;

  float vals[N_BLK][16];
  float ss = 0.0f;
  #pragma unroll
  for (int b = 0; b < N_BLK; ++b) {
    int h0 = b * 1024 + lt * 16;
    if (h0 < H) {
      uint4 u0 = *reinterpret_cast<const uint4*>(x_row + h0);
      uint4 u1 = *reinterpret_cast<const uint4*>(x_row + h0 + 8);
      if constexpr (DO_PREV_INJ) {
        uint4 s0 = *reinterpret_cast<const uint4*>(sub_row + h0);
        uint4 s1 = *reinterpret_cast<const uint4*>(sub_row + h0 + 8);
        __nv_bfloat162* x2_0 = reinterpret_cast<__nv_bfloat162*>(&u0);
        __nv_bfloat162* x2_1 = reinterpret_cast<__nv_bfloat162*>(&u1);
        const __nv_bfloat162* s2_0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
        const __nv_bfloat162* s2_1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 fx0 = __bfloat1622float2(x2_0[j]);
          float2 fs0 = __bfloat1622float2(s2_0[j]);
          x2_0[j] = __floats2bfloat162_rn(fx0.x + fs0.x * w_prev, fx0.y + fs0.y * w_prev);
          float2 fx1 = __bfloat1622float2(x2_1[j]);
          float2 fs1 = __bfloat1622float2(s2_1[j]);
          x2_1[j] = __floats2bfloat162_rn(fx1.x + fs1.x * w_prev, fx1.y + fs1.y * w_prev);
        }
        *reinterpret_cast<uint4*>(x_row + h0) = u0;
        *reinterpret_cast<uint4*>(x_row + h0 + 8) = u1;
      }
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        vals[b][2 * j + 0] = f0.x; vals[b][2 * j + 1] = f0.y;
        vals[b][8 + 2 * j + 0] = f1.x; vals[b][8 + 2 * j + 1] = f1.y;
        ss = fmaf(f0.x, f0.x, ss); ss = fmaf(f0.y, f0.y, ss);
        ss = fmaf(f1.x, f1.x, ss); ss = fmaf(f1.y, f1.y, ss);
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float grp_ss[HC][2];
  if (lane == 0) grp_ss[c][lt >> 5] = ss;
  __syncthreads();
  const float inv_rms = rsqrtf((grp_ss[c][0] + grp_ss[c][1]) / static_cast<float>(H) + eps);
  if constexpr (!WRITE_NORM) {
    if (lt == 0 && inv_rms_out) inv_rms_out[static_cast<size_t>(m) * HC + c] = inv_rms;
  }

  float inj_acc[INJ_N] = {};
  const int row_fp4_bytes = hcH >> 1;
  const int row_sc_bytes = hcH >> 4;
  uint8_t* fp4_row = DO_QUANT ? (out_fp4 + static_cast<size_t>(m) * row_fp4_bytes) : nullptr;
  uint8_t* sc_row = DO_QUANT ? (out_sc + static_cast<size_t>(m) * row_sc_bytes) : nullptr;

  #pragma unroll
  for (int b = 0; b < N_BLK; ++b) {
    int h0 = b * 1024 + lt * 16;
    if (h0 < H) {
      uint4 nw0 = *reinterpret_cast<const uint4*>(w_grp + h0);
      uint4 nw1 = *reinterpret_cast<const uint4*>(w_grp + h0 + 8);
      const __nv_bfloat162* nb0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* nb1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      __nv_bfloat162 ob0[4], ob1[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fw0 = __bfloat1622float2(nb0[j]);
        float2 fw1 = __bfloat1622float2(nb1[j]);
        float v0 = vals[b][2 * j + 0] * (1.0f + fw0.x) * inv_rms;
        float v1 = vals[b][2 * j + 1] * (1.0f + fw0.y) * inv_rms;
        float v2 = vals[b][8 + 2 * j + 0] * (1.0f + fw1.x) * inv_rms;
        float v3 = vals[b][8 + 2 * j + 1] * (1.0f + fw1.y) * inv_rms;
        ob0[j] = __floats2bfloat162_rn(v0, v1);
        ob1[j] = __floats2bfloat162_rn(v2, v3);
        if constexpr (DO_QUANT || DO_INJ) {
          float2 r0 = __bfloat1622float2(ob0[j]);
          float2 r1 = __bfloat1622float2(ob1[j]);
          vals[b][2 * j + 0] = r0.x; vals[b][2 * j + 1] = r0.y;
          vals[b][8 + 2 * j + 0] = r1.x; vals[b][8 + 2 * j + 1] = r1.y;
        }
      }
      if constexpr (WRITE_NORM) {
        *reinterpret_cast<uint4*>(o_row + h0) = *reinterpret_cast<const uint4*>(ob0);
        *reinterpret_cast<uint4*>(o_row + h0 + 8) = *reinterpret_cast<const uint4*>(ob1);
      }
      if constexpr (DO_QUANT) {
        uint8_t sc_u8;
        uint2 pk = g_pack_f32x16_to_nvfp4(vals[b], sc_u8);
        int blk_idx = (c * H + h0) >> 4;
        *reinterpret_cast<uint2*>(fp4_row + (blk_idx << 3)) = pk;
        sc_row[blk_idx] = sc_u8;
      }
      if constexpr (DO_INJ) {
        int col_abs = c * H + h0;
        const int lim = (INJ_N == 4) ? 4 : inject_n;
        #pragma unroll
        for (int k = 0; k < INJ_N; ++k) {
          if (k < lim) {
            const __nv_bfloat16* iw = inject_w + static_cast<size_t>(k) * hcH + col_abs;
            uint4 iw0 = *reinterpret_cast<const uint4*>(iw);
            uint4 iw1 = *reinterpret_cast<const uint4*>(iw + 8);
            const __nv_bfloat162* ib0 = reinterpret_cast<const __nv_bfloat162*>(&iw0);
            const __nv_bfloat162* ib1 = reinterpret_cast<const __nv_bfloat162*>(&iw1);
            float acc = inj_acc[k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 fi0 = __bfloat1622float2(ib0[j]);
              float2 fi1 = __bfloat1622float2(ib1[j]);
              acc = fmaf(vals[b][2 * j + 0], fi0.x, acc);
              acc = fmaf(vals[b][2 * j + 1], fi0.y, acc);
              acc = fmaf(vals[b][8 + 2 * j + 0], fi1.x, acc);
              acc = fmaf(vals[b][8 + 2 * j + 1], fi1.y, acc);
            }
            inj_acc[k] = acc;
          }
        }
      }
    }
  }

  if constexpr (DO_INJ) {
    __shared__ float s_inj[INJ_N][8];
    const int lim = (INJ_N == 4) ? 4 : inject_n;
    #pragma unroll
    for (int k = 0; k < INJ_N; ++k) {
      if (k < lim) {
        float v = inj_acc[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_inj[k][wid] = v;
      }
    }
    __syncthreads();
    if (wid == 0 && lane < lim) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_inj[lane][w];
      inject_out[static_cast<size_t>(m) * inject_n + lane] = __float2bfloat16_rn(sum);
    }
  }
}

namespace {
static float* g_hc_inj_part[16] = {};
static int32_t* g_hc_inj_cnt[16] = {};
}  // namespace

__device__ __forceinline__ float g_ldcg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
  return v;
}

template <bool DO_PREV_INJ, bool DO_INJ, int INJ_N, bool DO_QUANT = false>
__global__ void __launch_bounds__(128)
generic_hc_norm_inject_smallm_bf16_kernel(
    __nv_bfloat16* __restrict__ x_hc,
    const __nv_bfloat16* __restrict__ prev_sub_out,
    const __nv_bfloat16* __restrict__ prev_inj_logits,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ inject_w,
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ inject_out,
    float* __restrict__ inj_part,
    int32_t* __restrict__ inj_cnt,
    int inject_n,
    float eps,
    uint8_t* __restrict__ out_fp4 = nullptr,
    uint8_t* __restrict__ out_sc = nullptr) {
  constexpr int HC = 4;
  constexpr int H = 2048;
  constexpr int hcH = HC * H;
  const int m = blockIdx.x;
  const int c = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h0 = threadIdx.x * 16;  // 128 threads * 16 = 2048
  g_pdl_wait();
  __nv_bfloat16* x_row = x_hc + static_cast<size_t>(m) * hcH + static_cast<size_t>(c) * H;
  const __nv_bfloat16* w_grp = norm_w + static_cast<size_t>(c) * H;
  __nv_bfloat16* o_row = norm_out + static_cast<size_t>(m) * hcH + static_cast<size_t>(c) * H;

  uint4 u0 = *reinterpret_cast<const uint4*>(x_row + h0);
  uint4 u1 = *reinterpret_cast<const uint4*>(x_row + h0 + 8);
  if constexpr (DO_PREV_INJ) {
    const float w_prev = 2.0f * qwen4_sigmoidf(__bfloat162float(prev_inj_logits[static_cast<size_t>(m) * HC + c]) * 0.25f);
    const __nv_bfloat16* sub_row = prev_sub_out + static_cast<size_t>(m) * H;
    uint4 s0 = *reinterpret_cast<const uint4*>(sub_row + h0);
    uint4 s1 = *reinterpret_cast<const uint4*>(sub_row + h0 + 8);
    __nv_bfloat162* x2_0 = reinterpret_cast<__nv_bfloat162*>(&u0);
    __nv_bfloat162* x2_1 = reinterpret_cast<__nv_bfloat162*>(&u1);
    const __nv_bfloat162* s2_0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
    const __nv_bfloat162* s2_1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx0 = __bfloat1622float2(x2_0[j]);
      float2 fs0 = __bfloat1622float2(s2_0[j]);
      x2_0[j] = __floats2bfloat162_rn(fx0.x + fs0.x * w_prev, fx0.y + fs0.y * w_prev);
      float2 fx1 = __bfloat1622float2(x2_1[j]);
      float2 fs1 = __bfloat1622float2(s2_1[j]);
      x2_1[j] = __floats2bfloat162_rn(fx1.x + fs1.x * w_prev, fx1.y + fs1.y * w_prev);
    }
    *reinterpret_cast<uint4*>(x_row + h0) = u0;
    *reinterpret_cast<uint4*>(x_row + h0 + 8) = u1;
  }

  float vals[16];
  float ss = 0.0f;
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f0 = __bfloat1622float2(b0[j]);
    float2 f1 = __bfloat1622float2(b1[j]);
    vals[2 * j + 0] = f0.x; vals[2 * j + 1] = f0.y;
    vals[8 + 2 * j + 0] = f1.x; vals[8 + 2 * j + 1] = f1.y;
    ss = fmaf(f0.x, f0.x, ss); ss = fmaf(f0.y, f0.y, ss);
    ss = fmaf(f1.x, f1.x, ss); ss = fmaf(f1.y, f1.y, ss);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  __shared__ float w_ss[4];
  if (lane == 0) w_ss[wid] = ss;
  __syncthreads();
  const float inv_rms = rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(H) + eps);

  uint4 nw0 = *reinterpret_cast<const uint4*>(w_grp + h0);
  uint4 nw1 = *reinterpret_cast<const uint4*>(w_grp + h0 + 8);
  const __nv_bfloat162* nb0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* nb1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
  __nv_bfloat162 ob0[4], ob1[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fw0 = __bfloat1622float2(nb0[j]);
    float2 fw1 = __bfloat1622float2(nb1[j]);
    ob0[j] = __floats2bfloat162_rn(vals[2 * j + 0] * (1.0f + fw0.x) * inv_rms,
                                   vals[2 * j + 1] * (1.0f + fw0.y) * inv_rms);
    ob1[j] = __floats2bfloat162_rn(vals[8 + 2 * j + 0] * (1.0f + fw1.x) * inv_rms,
                                   vals[8 + 2 * j + 1] * (1.0f + fw1.y) * inv_rms);
    if constexpr (DO_INJ || DO_QUANT) {
      float2 r0 = __bfloat1622float2(ob0[j]);
      float2 r1 = __bfloat1622float2(ob1[j]);
      vals[2 * j + 0] = r0.x; vals[2 * j + 1] = r0.y;
      vals[8 + 2 * j + 0] = r1.x; vals[8 + 2 * j + 1] = r1.y;
    }
  }
  *reinterpret_cast<uint4*>(o_row + h0) = *reinterpret_cast<const uint4*>(ob0);
  *reinterpret_cast<uint4*>(o_row + h0 + 8) = *reinterpret_cast<const uint4*>(ob1);
  if constexpr (DO_QUANT) {
    uint8_t sc_u8;
    uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
    const size_t blk_abs = (static_cast<size_t>(m) * hcH + static_cast<size_t>(c) * H + h0) >> 4;
    *reinterpret_cast<uint2*>(out_fp4 + blk_abs * 8) = pk;
    out_sc[blk_abs] = sc_u8;
  }

  if constexpr (DO_INJ) {
    const int lim = (INJ_N == 4) ? 4 : inject_n;
    const int col_abs = c * H + h0;
    float inj_acc[INJ_N] = {};
    #pragma unroll
    for (int k = 0; k < INJ_N; ++k) {
      if (k < lim) {
        const __nv_bfloat16* iw = inject_w + static_cast<size_t>(k) * hcH + col_abs;
        uint4 iw0 = *reinterpret_cast<const uint4*>(iw);
        uint4 iw1 = *reinterpret_cast<const uint4*>(iw + 8);
        const __nv_bfloat162* ib0 = reinterpret_cast<const __nv_bfloat162*>(&iw0);
        const __nv_bfloat162* ib1 = reinterpret_cast<const __nv_bfloat162*>(&iw1);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 fi0 = __bfloat1622float2(ib0[j]);
          float2 fi1 = __bfloat1622float2(ib1[j]);
          acc = fmaf(vals[2 * j + 0], fi0.x, acc);
          acc = fmaf(vals[2 * j + 1], fi0.y, acc);
          acc = fmaf(vals[8 + 2 * j + 0], fi1.x, acc);
          acc = fmaf(vals[8 + 2 * j + 1], fi1.y, acc);
        }
        inj_acc[k] = acc;
      }
    }
    __shared__ float s_inj[INJ_N][4];
    #pragma unroll
    for (int k = 0; k < INJ_N; ++k) {
      if (k < lim) {
        float v = inj_acc[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_inj[k][wid] = v;
      }
    }
    __syncthreads();
    if (wid == 0 && lane < lim) {
      inj_part[(m * 4 + c) * 8 + lane] =
          s_inj[lane][0] + s_inj[lane][1] + s_inj[lane][2] + s_inj[lane][3];
    }
    __syncthreads();
    __shared__ bool s_last;
    if (threadIdx.x == 0) {
      __threadfence();
      s_last = (atomicAdd(&inj_cnt[m], 1) == 3);
    }
    __syncthreads();
    if (s_last) {
      if (wid == 0 && lane < lim) {
        float sum = g_ldcg_f32(&inj_part[(m * 4 + 0) * 8 + lane]) +
                    g_ldcg_f32(&inj_part[(m * 4 + 1) * 8 + lane]) +
                    g_ldcg_f32(&inj_part[(m * 4 + 2) * 8 + lane]) +
                    g_ldcg_f32(&inj_part[(m * 4 + 3) * 8 + lane]);
        inject_out[static_cast<size_t>(m) * inject_n + lane] = __float2bfloat16_rn(sum);
      }
      if (threadIdx.x == 0) inj_cnt[m] = 0;
    }
  }
  g_pdl_trigger();
}

static cudaError_t launch_hc_norm_quant_inject_impl(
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
    bool do_prev_inj,
    cudaStream_t stream,
    float* inv_rms_out_opt = nullptr) {
  if (M <= 0 || hc_count != 4 || (H % 64) != 0 || H <= 0 || H > 4096 || inject_n < 0 || inject_n > 8) {
    return cudaErrorInvalidValue;
  }
  const bool do_q = (out_fp4_opt != nullptr && out_sc_opt != nullptr);
  const bool do_inj = (inject_w_opt != nullptr && inject_out_opt != nullptr && inject_n > 0);
  const bool inj4 = (inject_n == 4);
  static const bool use_hc_smallm =
      !(std::getenv("SMIDDY_HC_NORM_SMALLM") && std::string(std::getenv("SMIDDY_HC_NORM_SMALLM")) == "0");
  if (use_hc_smallm && M <= 16 && H == 2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    if (do_inj && (g_hc_inj_part[dev] == nullptr || g_hc_inj_cnt[dev] == nullptr)) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
        init_generic_smalln_scratch(dev, stream);
      }
    }
    if (!do_inj || (g_hc_inj_part[dev] != nullptr && g_hc_inj_cnt[dev] != nullptr)) {
      dim3 grid(M, 4);
      auto launch_sm = [&]<bool PREV, bool INJ, int IN, bool Q>() {
        launch_generic_pdl(
            generic_hc_norm_inject_smallm_bf16_kernel<PREV, INJ, IN, Q>,
            grid, dim3(128), 0, stream,
            x_hc, PREV ? prev_sub_out : nullptr, PREV ? prev_inj_logits : nullptr,
            norm_w, INJ ? inject_w_opt : nullptr, norm_out, INJ ? inject_out_opt : nullptr,
            INJ ? g_hc_inj_part[dev] : nullptr, INJ ? g_hc_inj_cnt[dev] : nullptr,
            INJ ? inject_n : 0, eps, Q ? out_fp4_opt : nullptr, Q ? out_sc_opt : nullptr);
      };
      if (do_prev_inj) {
        if (do_q) {
          if (do_inj) {
            if (inj4) launch_sm.template operator()<true, true, 4, true>();
            else launch_sm.template operator()<true, true, 8, true>();
          } else {
            launch_sm.template operator()<true, false, 4, true>();
          }
        } else if (do_inj) {
          if (inj4) launch_sm.template operator()<true, true, 4, false>();
          else launch_sm.template operator()<true, true, 8, false>();
        } else {
          launch_sm.template operator()<true, false, 4, false>();
        }
      } else {
        if (do_q) {
          if (do_inj) {
            if (inj4) launch_sm.template operator()<false, true, 4, true>();
            else launch_sm.template operator()<false, true, 8, true>();
          } else {
            launch_sm.template operator()<false, false, 4, true>();
          }
        } else if (do_inj) {
          if (inj4) launch_sm.template operator()<false, true, 4, false>();
          else launch_sm.template operator()<false, true, 8, false>();
        } else {
          launch_sm.template operator()<false, false, 4, false>();
        }
      }
      return cudaGetLastError();
    }
  }
  const int n_blk = (H + 1023) / 1024;
  if (norm_out == nullptr && inv_rms_out_opt != nullptr && do_q) {
    auto launch_nw = [&]<int NB>() {
      if (do_prev_inj) {
        if (do_inj) {
          if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, true, 4, false><<<M, 256, 0, stream>>>(
              x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
          else generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, true, 8, false><<<M, 256, 0, stream>>>(
              x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
        } else {
          generic_hc_norm_quant_inject_bf16_kernel<NB, true, false, true, 4, false><<<M, 256, 0, stream>>>(
              x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
        }
      } else {
        if (do_inj) {
          if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, false, 4, false><<<M, 256, 0, stream>>>(
              x_hc, nullptr, nullptr, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
          else generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, false, 8, false><<<M, 256, 0, stream>>>(
              x_hc, nullptr, nullptr, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
        } else {
          generic_hc_norm_quant_inject_bf16_kernel<NB, true, false, false, 4, false><<<M, 256, 0, stream>>>(
              x_hc, nullptr, nullptr, norm_w, inject_w_opt, nullptr, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps, inv_rms_out_opt);
        }
      }
    };
    switch (n_blk) {
      case 1: launch_nw.template operator()<1>(); break;
      case 2: launch_nw.template operator()<2>(); break;
      case 3: launch_nw.template operator()<3>(); break;
      default: launch_nw.template operator()<4>(); break;
    }
    return cudaGetLastError();
  }
  auto launch = [&]<int NB>() {
    if (do_prev_inj) {
      if (do_q && do_inj) {
        if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, true, 4><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
        else generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, true, 8><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else if (do_q) {
        generic_hc_norm_quant_inject_bf16_kernel<NB, true, false, true, 4><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else if (do_inj) {
        if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, false, true, true, 4><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
        else generic_hc_norm_quant_inject_bf16_kernel<NB, false, true, true, 8><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else {
        generic_hc_norm_quant_inject_bf16_kernel<NB, false, false, true, 4><<<M, 256, 0, stream>>>(
            x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      }
    } else {
      if (do_q && do_inj) {
        if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, false, 4><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
        else generic_hc_norm_quant_inject_bf16_kernel<NB, true, true, false, 8><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else if (do_q) {
        generic_hc_norm_quant_inject_bf16_kernel<NB, true, false, false, 4><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else if (do_inj) {
        if (inj4) generic_hc_norm_quant_inject_bf16_kernel<NB, false, true, false, 4><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
        else generic_hc_norm_quant_inject_bf16_kernel<NB, false, true, false, 8><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      } else {
        generic_hc_norm_quant_inject_bf16_kernel<NB, false, false, false, 4><<<M, 256, 0, stream>>>(
            x_hc, nullptr, nullptr, norm_w, inject_w_opt, norm_out, out_fp4_opt, out_sc_opt, inject_out_opt, H, inject_n, eps);
      }
    }
  };
  switch (n_blk) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    default: launch.template operator()<4>(); break;
  }
  return cudaGetLastError();
}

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
    float* inv_rms_out_opt) {
  return launch_hc_norm_quant_inject_impl(
      const_cast<__nv_bfloat16*>(x_hc), nullptr, nullptr, norm_w, inject_w_opt,
      norm_out, out_fp4_opt, out_sc_opt, inject_out_opt,
      M, hc_count, H, inject_n, eps, false, stream, inv_rms_out_opt);
}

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
    float* inv_rms_out_opt) {
  if (!prev_sub_out || !prev_inj_logits) return cudaErrorInvalidValue;
  return launch_hc_norm_quant_inject_impl(
      x_hc, prev_sub_out, prev_inj_logits, norm_w, inject_w_opt,
      norm_out, out_fp4_opt, out_sc_opt, inject_out_opt,
      M, hc_count, H, inject_n, eps, true, stream, inv_rms_out_opt);
}

__global__ void generic_hc_silu_div_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int M,
    int K,
    float inv_div) {
  const int n_blk16 = K >> 4;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * n_blk16;
  if (idx >= total) return;
  const int m = idx / n_blk16;
  const int b = idx - m * n_blk16;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K + (b << 4);
  uint4 u0 = *reinterpret_cast<const uint4*>(xr);
  uint4 u1 = *reinterpret_cast<const uint4*>(xr + 8);
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
  float vals[16];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f0 = __bfloat1622float2(b0[j]);
    float2 f1 = __bfloat1622float2(b1[j]);
    float2 r0 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f0.x * inv_div), qwen4_siluf(f0.y * inv_div)));
    float2 r1 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f1.x * inv_div), qwen4_siluf(f1.y * inv_div)));
    vals[2 * j + 0] = r0.x;
    vals[2 * j + 1] = r0.y;
    vals[8 + 2 * j + 0] = r1.x;
    vals[8 + 2 * j + 1] = r1.y;
  }
  uint8_t sc_u8;
  uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
  *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (b << 3)) = pk;
  out_sc[static_cast<size_t>(m) * n_blk16 + b] = sc_u8;
}

cudaError_t generic_hc_silu_div_to_nvfp4(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    float div_val,
    cudaStream_t stream) {
  if (!x || !out_fp4 || !out_sc || M <= 0 || K <= 0 || (K & 15) != 0 || div_val == 0.0f) {
    return cudaErrorInvalidValue;
  }
  int total = M * (K >> 4);
  int blocks = (total + 255) / 256;
  generic_hc_silu_div_to_nvfp4_kernel<<<blocks, 256, 0, stream>>>(
      x, out_fp4, out_sc, M, K, 1.0f / div_val);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(128)
generic_rmsnorm_gated_d128_to_nvfp4_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int rows,
    float eps,
    bool use_sigmoid) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  if (r >= rows) return;
  const int off = lane << 2;
  const size_t row_off = static_cast<size_t>(r) * 128 + off;

  uint2 ux = *reinterpret_cast<const uint2*>(x + row_off);
  uint2 uz = *reinterpret_cast<const uint2*>(z + row_off);
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&ux);
  const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&uz);
  float2 fx0 = __bfloat1622float2(x2[0]);
  float2 fx1 = __bfloat1622float2(x2[1]);
  float sq = fx0.x * fx0.x + fx0.y * fx0.y + fx1.x * fx1.x + fx1.y * fx1.y;
  #pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
  float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float2 fw0 = make_float2(1.0f, 1.0f), fw1 = make_float2(1.0f, 1.0f);
  if (w != nullptr) {
    uint2 uw = *reinterpret_cast<const uint2*>(w + off);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
    fw0 = __bfloat1622float2(w2[0]);
    fw1 = __bfloat1622float2(w2[1]);
  }
  float2 fz0 = __bfloat1622float2(z2[0]);
  float2 fz1 = __bfloat1622float2(z2[1]);
  float g00 = use_sigmoid ? qwen4_sigmoidf(fz0.x) : qwen4_siluf(fz0.x);
  float g01 = use_sigmoid ? qwen4_sigmoidf(fz0.y) : qwen4_siluf(fz0.y);
  float g10 = use_sigmoid ? qwen4_sigmoidf(fz1.x) : qwen4_siluf(fz1.x);
  float g11 = use_sigmoid ? qwen4_sigmoidf(fz1.y) : qwen4_siluf(fz1.y);
  // Round through BF16 for bit-exact parity with generic_rmsnorm_gated_bf16 + quant_bf16_to_nvfp4.
  float2 fy0 = __bfloat1622float2(
      __floats2bfloat162_rn((fx0.x * inv_rms * fw0.x) * g00, (fx0.y * inv_rms * fw0.y) * g01));
  float2 fy1 = __bfloat1622float2(
      __floats2bfloat162_rn((fx1.x * inv_rms * fw1.x) * g10, (fx1.y * inv_rms * fw1.y) * g11));

  // 4 consecutive lanes (16 elements) form one NVFP4 block.
  float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  float raw_sc = fminf(amax * (1.0f / 6.0f), kFp8E4M3Max);
  __nv_fp8_storage_t sc_byte = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  float sc_f = __half2float(__half_raw{__nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3)});
  float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

  auto pack2 = [](float a, float b) -> uint8_t {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t out_u32;
    asm volatile(
        "{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\ncvt.u32.u8 %0, r;\n}\n"
        : "=r"(out_u32)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(out_u32 & 0xFFu);
#else
    uint8_t lo = fp32_to_fp4_e2m1_rn(a) & 0x0Fu;
    uint8_t hi = fp32_to_fp4_e2m1_rn(b) & 0x0Fu;
    return lo | (hi << 4);
#endif
  };
  uint8_t b0 = pack2(fy0.x * inv_sc, fy0.y * inv_sc);
  uint8_t b1 = pack2(fy1.x * inv_sc, fy1.y * inv_sc);
  *reinterpret_cast<uint16_t*>(out_fp4 + static_cast<size_t>(r) * 64 + lane * 2) =
      static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  if ((lane & 3) == 0) {
    out_sc[static_cast<size_t>(r) * 8 + (lane >> 2)] = static_cast<uint8_t>(sc_byte);
  }
}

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
    cudaStream_t stream) {
  if (!x || !z || !out_fp4 || !out_sc || rows <= 0 || D != 128) {
    return cudaErrorInvalidValue;
  }
  const bool al8 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(z) |
                     reinterpret_cast<uintptr_t>(w)) & 7u) == 0;
  if (!al8) return cudaErrorInvalidValue;
  generic_rmsnorm_gated_d128_to_nvfp4_warp_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(
      x, z, w, out_fp4, out_sc, rows, eps, use_sigmoid);
  return cudaGetLastError();
}

__global__ void generic_apply_sigmoid_gate_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int M,
    int K) {
  const int n_blk16 = K >> 4;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * n_blk16;
  if (idx >= total) return;
  const int m = idx / n_blk16;
  const int b = idx - m * n_blk16;
  const size_t off = static_cast<size_t>(m) * K + (b << 4);
  uint4 x0 = *reinterpret_cast<const uint4*>(x + off);
  uint4 x1 = *reinterpret_cast<const uint4*>(x + off + 8);
  uint4 g0 = *reinterpret_cast<const uint4*>(gate + off);
  uint4 g1 = *reinterpret_cast<const uint4*>(gate + off + 8);
  const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
  const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
  const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
  const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
  float vals[16];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fx0 = __bfloat1622float2(xb0[j]);
    float2 fx1 = __bfloat1622float2(xb1[j]);
    float2 fg0 = __bfloat1622float2(gb0[j]);
    float2 fg1 = __bfloat1622float2(gb1[j]);
    float2 r0 = __bfloat1622float2(__floats2bfloat162_rn(
        fx0.x * qwen4_sigmoidf(fg0.x), fx0.y * qwen4_sigmoidf(fg0.y)));
    float2 r1 = __bfloat1622float2(__floats2bfloat162_rn(
        fx1.x * qwen4_sigmoidf(fg1.x), fx1.y * qwen4_sigmoidf(fg1.y)));
    vals[2 * j + 0] = r0.x;
    vals[2 * j + 1] = r0.y;
    vals[8 + 2 * j + 0] = r1.x;
    vals[8 + 2 * j + 1] = r1.y;
  }
  uint8_t sc_u8;
  uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
  *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (b << 3)) = pk;
  out_sc[static_cast<size_t>(m) * n_blk16 + b] = sc_u8;
}

cudaError_t generic_apply_sigmoid_gate_to_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
  if (!x || !gate || !out_fp4 || !out_sc || M <= 0 || K <= 0 || (K & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  int total = M * (K >> 4);
  int blocks = (total + 255) / 256;
  generic_apply_sigmoid_gate_to_nvfp4_kernel<<<blocks, 256, 0, stream>>>(
      x, gate, out_fp4, out_sc, M, K);
  return cudaGetLastError();
}

// ==================== Fused HC mix_up_reduce & Small-M Split-K ====================
template <bool USE_GEGLU>
__global__ void generic_act_concat_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int64_t n_blocks,
    int f16) {
  int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= n_blocks) return;
  int64_t row = blk / f16;
  int c16 = static_cast<int>(blk - row * f16);
  const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up) + row * (4LL * f16) + c16 * 2;
  const uint4* u_ptr = g_ptr + (2LL * f16);
  uint4 g0 = g_ptr[0];
  uint4 g1 = g_ptr[1];
  uint4 u0 = u_ptr[0];
  uint4 u1 = u_ptr[1];
  const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
  const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
  const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
  const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
  float vals[16];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 gf0 = __bfloat1622float2(gb0[j]);
    float2 uf0 = __bfloat1622float2(ub0[j]);
    float2 gf1 = __bfloat1622float2(gb1[j]);
    float2 uf1 = __bfloat1622float2(ub1[j]);
    float y0, y1, y2, y3;
    if constexpr (USE_GEGLU) {
      y0 = gelu_tanh_f32(gf0.x) * uf0.x;
      y1 = gelu_tanh_f32(gf0.y) * uf0.y;
      y2 = gelu_tanh_f32(gf1.x) * uf1.x;
      y3 = gelu_tanh_f32(gf1.y) * uf1.y;
    } else {
      y0 = (gf0.x / (1.0f + expf(-gf0.x))) * uf0.x;
      y1 = (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y;
      y2 = (gf1.x / (1.0f + expf(-gf1.x))) * uf1.x;
      y3 = (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y;
    }
    // Round through BF16 for exact parity with act_concat_bf16 + quant_bf16_to_nvfp4.
    float2 r0 = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
    float2 r1 = __bfloat1622float2(__floats2bfloat162_rn(y2, y3));
    vals[2 * j + 0] = r0.x;
    vals[2 * j + 1] = r0.y;
    vals[8 + 2 * j + 0] = r1.x;
    vals[8 + 2 * j + 1] = r1.y;
  }
  uint8_t sc_u8;
  uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
  *reinterpret_cast<uint2*>(out_fp4 + (blk << 3)) = pk;
  out_sc[blk] = sc_u8;
}

cudaError_t generic_swiglu_concat_to_nvfp4(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int F,
    cudaStream_t stream) {
  if (!gate_up || !out_fp4 || !out_sc || M <= 0 || F <= 0 || (F & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(gate_up) & 15u) != 0) return cudaErrorInvalidValue;
  int64_t n_blocks = static_cast<int64_t>(M) * (F >> 4);
  int grid = static_cast<int>((n_blocks + 255) / 256);
  generic_act_concat_to_nvfp4_kernel<false><<<grid, 256, 0, stream>>>(
      gate_up, out_fp4, out_sc, n_blocks, F >> 4);
  return cudaGetLastError();
}

cudaError_t generic_geglu_concat_to_nvfp4(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int F,
    cudaStream_t stream) {
  if (!gate_up || !out_fp4 || !out_sc || M <= 0 || F <= 0 || (F & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(gate_up) & 15u) != 0) return cudaErrorInvalidValue;
  int64_t n_blocks = static_cast<int64_t>(M) * (F >> 4);
  int grid = static_cast<int>((n_blocks + 255) / 256);
  generic_act_concat_to_nvfp4_kernel<true><<<grid, 256, 0, stream>>>(
      gate_up, out_fp4, out_sc, n_blocks, F >> 4);
  return cudaGetLastError();
}

template <bool S_6B, bool W4A4_LAYOUT, int M_TILES, int BN_WARPS = 4>
__global__ void __launch_bounds__(BN_WARPS * 32)
generic_hc_mix_up_reduce_nvfp4_bf16_kernel(
    const __nv_bfloat16* __restrict__ hc_down,
    const uint4* __restrict__ b_pack,
    const uint4* __restrict__ s_pack,
    const float* __restrict__ w_pts,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out_h,
    int M,
    int H,
    int K,
    uint32_t s_base4) {
  constexpr int STAGES = 2;
  constexpr int THREADS = BN_WARPS * 32;
  constexpr int TILE_N = BN_WARPS * 16;
  constexpr int BM = M_TILES * 16;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  const int h_tile = blockIdx.x;
  const int m_base = blockIdx.y * BM;
  const int row_count = min(BM, M - m_base);
  if (row_count <= 0) return;

  const int k_tiles = K >> 6;
  const int h_tiles = H / TILE_N;
  const int n_chunks = H >> 2;  // (4 * H) / 16
  const float g_sc = (w_pts ? w_pts[0] : 1.0f) * 256.0f;

  extern __shared__ uint4 smem[];
  uint4* sB = smem;
  uint4* sS = sB + STAGES * B_VEC_STG;
  __half* sA_all = reinterpret_cast<__half*>(sS + STAGES * S_VEC_STG);

  // Step A: load hc_down[m_base..m_base+row_count-1, 0..K-1], apply silu(x * 0.25) -> BF16 -> FP16 swizzled per kt.
  {
    for (int kt = 0; kt < k_tiles; ++kt) {
      __half* dstA = sA_all + kt * BM * 64;
      int k0 = kt * 64;
      for (int idx = threadIdx.x; idx < BM * 8; idx += THREADS) {
        int r_loc = idx >> 3;
        int c8 = idx & 7;
        int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
        if (r_loc < row_count) {
          uint4 raw = *reinterpret_cast<const uint4*>(
              hc_down + static_cast<size_t>(m_base + r_loc) * K + k0 + (c8 << 3));
          const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
          __half2 hf[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(bf[j]);
            __nv_bfloat162 b_r = __floats2bfloat162_rn(
                qwen4_siluf(f2.x * 0.25f), qwen4_siluf(f2.y * 0.25f));
            float2 rf = __bfloat1622float2(b_r);
            rf.x = fminf(fmaxf(rf.x, -65504.0f), 65504.0f);
            rf.y = fminf(fmaxf(rf.y, -65504.0f), 65504.0f);
            hf[j] = __float22half2_rn(rf);
          }
          *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
        } else {
          *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const bool do_mt1 = (M_TILES > 1) && (row_count > 16);

  const int total_iters = 4 * k_tiles;
  auto issue_bs = [&](int it, int st) {
    if (it >= total_iters) return;
    int c = it / k_tiles;
    int kt = it - c * k_tiles;
    int n_tile_abs = c * h_tiles + h_tile;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    const uint4* gB = b_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_abs * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = s_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_abs * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float red_acc[M_TILES][2][4];
  float up_acc[M_TILES][2][4];
  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        red_acc[mt][nt][i] = 0.0f;
        up_acc[mt][nt][i] = 0.0f;
      }
    }
  }

  issue_bs(0, 0);
  g_cp_async_commit();
  const int hcH = 4 * H;
  for (int it = 0; it < total_iters; ++it) {
    int cur_s = it & 1;
    issue_bs(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    int c = it / k_tiles;
    int kt = it - c * k_tiles;
    const __half* curA = sA_all + kt * BM * 64;
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt > 0 && !do_mt1) continue;
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
      int swz_x = (r0 & 7) << 3;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }
    }

    uint4 bv = curB[warp_id * 32 + lane];
    uint32_t bwords[4];
    if constexpr (W4A4_LAYOUT) {
      const int g4 = group << 2;
      const uint32_t sh = static_cast<uint32_t>(tid * 8);
      auto xpose = [&](uint32_t w) -> uint32_t {
        uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
        uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
        uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
        uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      };
      bwords[0] = xpose(bv.x);
      bwords[1] = xpose(bv.y);
      bwords[2] = xpose(bv.z);
      bwords[3] = xpose(bv.w);
    } else {
      bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
    }

    const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + warp_id * 64);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + warp_id * 12;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32;
      if constexpr (S_6B) {
        sc_u32 = g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
      } else {
        sc_u32 = sw[nt * 8 + group];
      }
      uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
      uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
      uint32_t u0, u1, u2, u3;
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0 && !do_mt1) continue;
        g_mma_f16_m16n8k16(
            up_acc[mt][nt][0], up_acc[mt][nt][1], up_acc[mt][nt][2], up_acc[mt][nt][3],
            a_f[mt][0][0], a_f[mt][0][1], a_f[mt][0][2], a_f[mt][0][3], u0, u1);
        g_mma_f16_m16n8k16(
            up_acc[mt][nt][0], up_acc[mt][nt][1], up_acc[mt][nt][2], up_acc[mt][nt][3],
            a_f[mt][1][0], a_f[mt][1][1], a_f[mt][1][2], a_f[mt][1][3], u2, u3);
      }
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0 && !do_mt1) continue;
        g_mma_f16_m16n8k16(
            up_acc[mt][nt][0], up_acc[mt][nt][1], up_acc[mt][nt][2], up_acc[mt][nt][3],
            a_f[mt][2][0], a_f[mt][2][1], a_f[mt][2][2], a_f[mt][2][3], u0, u1);
        g_mma_f16_m16n8k16(
            up_acc[mt][nt][0], up_acc[mt][nt][1], up_acc[mt][nt][2], up_acc[mt][nt][3],
            a_f[mt][3][0], a_f[mt][3][1], a_f[mt][3][2], a_f[mt][3][3], u2, u3);
      }
    }

    if (kt == k_tiles - 1) {
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0 && !do_mt1) continue;
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int col = h_tile * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
          if (r0 < row_count) {
            float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                hc_norm + static_cast<size_t>(m_base + r0) * hcH + static_cast<size_t>(c) * H + col));
            float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(up_acc[mt][nt][0] * g_sc, up_acc[mt][nt][1] * g_sc)));
            red_acc[mt][nt][0] = fmaf(qwen4_sigmoidf(up_b.x), hn.x, red_acc[mt][nt][0]);
            red_acc[mt][nt][1] = fmaf(qwen4_sigmoidf(up_b.y), hn.y, red_acc[mt][nt][1]);
          }
          if (r1 < row_count) {
            float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                hc_norm + static_cast<size_t>(m_base + r1) * hcH + static_cast<size_t>(c) * H + col));
            float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(up_acc[mt][nt][2] * g_sc, up_acc[mt][nt][3] * g_sc)));
            red_acc[mt][nt][2] = fmaf(qwen4_sigmoidf(up_b.x), hn.x, red_acc[mt][nt][2]);
            red_acc[mt][nt][3] = fmaf(qwen4_sigmoidf(up_b.y), hn.y, red_acc[mt][nt][3]);
          }
          up_acc[mt][nt][0] = up_acc[mt][nt][1] = up_acc[mt][nt][2] = up_acc[mt][nt][3] = 0.0f;
        }
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt > 0 && !do_mt1) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = h_tile * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
      if (r0 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(m_base + r0) * H + col) =
            __float22bfloat162_rn(make_float2(red_acc[mt][nt][0] * 0.25f, red_acc[mt][nt][1] * 0.25f));
      }
      if (r1 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(m_base + r1) * H + col) =
            __float22bfloat162_rn(make_float2(red_acc[mt][nt][2] * 0.25f, red_acc[mt][nt][3] * 0.25f));
      }
    }
  }
}

template <bool S_6B, int M_TILES, int BN_WARPS = 4, bool RECOMPUTE_NORM = false>
__global__ void __launch_bounds__(BN_WARPS * 32)
generic_hc_mix_up_reduce_w4a4_kernel(
    const __nv_bfloat16* __restrict__ hc_down,
    const uint4* __restrict__ b_pack,
    const uint4* __restrict__ s_pack,
    const float* __restrict__ w_pts,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out_h,
    int M,
    int H,
    int K,
    uint32_t s_base4,
    const __nv_bfloat16* __restrict__ hc_norm_w = nullptr,
    const float* __restrict__ hc_inv_rms = nullptr) {
  constexpr int STAGES = 2;
  constexpr int THREADS = BN_WARPS * 32;
  constexpr int BM = M_TILES * 16;  // 64 when M_TILES=4
  constexpr int TILE_N = BN_WARPS * 16;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;
  constexpr int AV = BM * 2;        // uint4s per k_tile (FP4)
  constexpr int ASV = BM / 4;       // uint4s per k_tile (UE4M3 scales)

  const int h_tile = blockIdx.x;
  const int m_base = blockIdx.y * BM;
  const int row_count = min(BM, M - m_base);
  if (row_count <= 0) return;

  const int k_tiles = K >> 6;
  const int h_tiles = H / TILE_N;
  const int n_chunks = H >> 2;  // (4 * H) / 16
  const float g_sc = w_pts ? w_pts[0] : 1.0f;

  extern __shared__ uint4 smem[];
  uint4* sB = smem;
  uint4* sS = sB + STAGES * B_VEC_STG;
  uint4* sA_all = sS + STAGES * S_VEC_STG;
  uint4* sAS_all = sA_all + k_tiles * AV;
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];
  __shared__ float s_ir[RECOMPUTE_NORM ? (BM * 4) : 1];

  // Quantize hc_down[m_base..m_base+row_count-1, 0..K-1] via silu(x*0.25)->BF16->NVFP4 into ldmatrix-swizzled smem.
  {
    const int idx = threadIdx.x;
    for (int kt = 0; kt < k_tiles; ++kt) {
      uint4* dstA = sA_all + kt * AV;
      uint16_t* dstAS16 = reinterpret_cast<uint16_t*>(sAS_all + kt * ASV);
      int k0 = kt * 64;
      for (int p = idx; p < AV; p += THREADS) {
        int rl = p >> 1;
        int h = p & 1;
        int swz = (rl << 1) | (h ^ ((rl >> 2) & 1));
        if (rl < row_count) {
          const __nv_bfloat16* xr = hc_down + static_cast<size_t>(m_base + rl) * K + k0 + (h << 5);
          uint4 u0 = *reinterpret_cast<const uint4*>(xr + 0);
          uint4 u1 = *reinterpret_cast<const uint4*>(xr + 8);
          uint4 u2 = *reinterpret_cast<const uint4*>(xr + 16);
          uint4 u3 = *reinterpret_cast<const uint4*>(xr + 24);
          const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
          const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
          const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
          float v0[16], v1[16];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            float2 r0 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f0.x * 0.25f), qwen4_siluf(f0.y * 0.25f)));
            float2 r1 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f1.x * 0.25f), qwen4_siluf(f1.y * 0.25f)));
            v0[2 * j + 0] = r0.x; v0[2 * j + 1] = r0.y;
            v0[8 + 2 * j + 0] = r1.x; v0[8 + 2 * j + 1] = r1.y;
            float2 f2 = __bfloat1622float2(b2[j]);
            float2 f3 = __bfloat1622float2(b3[j]);
            float2 r2 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f2.x * 0.25f), qwen4_siluf(f2.y * 0.25f)));
            float2 r3 = __bfloat1622float2(__floats2bfloat162_rn(qwen4_siluf(f3.x * 0.25f), qwen4_siluf(f3.y * 0.25f)));
            v1[2 * j + 0] = r2.x; v1[2 * j + 1] = r2.y;
            v1[8 + 2 * j + 0] = r3.x; v1[8 + 2 * j + 1] = r3.y;
          }
          uint8_t sc0, sc1;
          uint2 pk0 = g_pack_f32x16_to_nvfp4(v0, sc0);
          uint2 pk1 = g_pack_f32x16_to_nvfp4(v1, sc1);
          dstA[swz] = make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
          dstAS16[rl * 2 + h] = static_cast<uint16_t>(sc0) | (static_cast<uint16_t>(sc1) << 8);
        } else {
          dstA[swz] = make_uint4(0u, 0u, 0u, 0u);
          dstAS16[rl * 2 + h] = 0u;
        }
      }
    }
    if constexpr (RECOMPUTE_NORM) {
      for (int ir_i = idx; ir_i < row_count * 4; ir_i += THREADS) {
        s_ir[ir_i] = hc_inv_rms[static_cast<size_t>(m_base) * 4 + ir_i];
      }
    }
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int total_iters = 4 * k_tiles;

  auto issue_bs = [&](int it, int st) {
    if (it >= total_iters) return;
    int c = it / k_tiles;
    int kt = it - c * k_tiles;
    int n_tile_abs = c * h_tiles + h_tile;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    const uint4* gB = b_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_abs * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = s_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_abs * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float red_acc[M_TILES][2][4] = {};
  float up_acc[M_TILES][2][4] = {};

  issue_bs(0, 0);
  g_cp_async_commit();
  const int hcH = 4 * H;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const int rn = lane & 7, ti = lane >> 3;
#endif
  for (int it = 0; it < total_iters; ++it) {
    int cur_s = it & 1;
    issue_bs(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    int c = it / k_tiles;
    int kt = it - c * k_tiles;
    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA_all + kt * AV);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS_all + kt * ASV);
    const uint4* cB = sB + cur_s * B_VEC_STG;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += THREADS) {
        sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }

    uint4 bv = cB[warp_id * 32 + lane];
    uint32_t sf0, sf1;
    if constexpr (S_6B) {
      sf0 = sS_u32[warp_id * 16 + group];
      sf1 = sS_u32[warp_id * 16 + 8 + group];
    } else {
      sf0 = cS[warp_id * 16 + group];
      sf1 = cS[warp_id * 16 + 8 + group];
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt * 16 >= row_count) continue;
      uint32_t af[4];
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
          cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[0] = cA[r0 * 8 + (tid ^ swx)];
      af[1] = cA[r1 * 8 + (tid ^ swx)];
      af[2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
      af[3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      uint32_t sfa = cAS[(tid & 1) ? r1 : r0];
      g_mma_nvfp4_m16n8k64(
          up_acc[mt][0][0], up_acc[mt][0][1], up_acc[mt][0][2], up_acc[mt][0][3],
          af[0], af[1], af[2], af[3], bv.x, bv.y, sfa, sf0);
      g_mma_nvfp4_m16n8k64(
          up_acc[mt][1][0], up_acc[mt][1][1], up_acc[mt][1][2], up_acc[mt][1][3],
          af[0], af[1], af[2], af[3], bv.z, bv.w, sfa, sf1);
    }

    if (kt == k_tiles - 1) {
      float2 nw_p1[2];
      if constexpr (RECOMPUTE_NORM) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int col = h_tile * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
          float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
              hc_norm_w + static_cast<size_t>(c) * H + col));
          nw_p1[nt] = make_float2(1.0f + w2.x, 1.0f + w2.y);
        }
      }
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt * 16 >= row_count) continue;
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        float ir0 = 0.0f, ir1 = 0.0f;
        if constexpr (RECOMPUTE_NORM) {
          if (r0 < row_count) ir0 = s_ir[r0 * 4 + c];
          if (r1 < row_count) ir1 = s_ir[r1 * 4 + c];
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int col = h_tile * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
          if (r0 < row_count) {
            float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                hc_norm + static_cast<size_t>(m_base + r0) * hcH + static_cast<size_t>(c) * H + col));
            if constexpr (RECOMPUTE_NORM) {
              hn = __bfloat1622float2(__floats2bfloat162_rn(hn.x * nw_p1[nt].x * ir0, hn.y * nw_p1[nt].y * ir0));
            }
            float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(up_acc[mt][nt][0] * g_sc, up_acc[mt][nt][1] * g_sc)));
            red_acc[mt][nt][0] = fmaf(qwen4_sigmoidf(up_b.x), hn.x, red_acc[mt][nt][0]);
            red_acc[mt][nt][1] = fmaf(qwen4_sigmoidf(up_b.y), hn.y, red_acc[mt][nt][1]);
          }
          if (r1 < row_count) {
            float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                hc_norm + static_cast<size_t>(m_base + r1) * hcH + static_cast<size_t>(c) * H + col));
            if constexpr (RECOMPUTE_NORM) {
              hn = __bfloat1622float2(__floats2bfloat162_rn(hn.x * nw_p1[nt].x * ir1, hn.y * nw_p1[nt].y * ir1));
            }
            float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
                make_float2(up_acc[mt][nt][2] * g_sc, up_acc[mt][nt][3] * g_sc)));
            red_acc[mt][nt][2] = fmaf(qwen4_sigmoidf(up_b.x), hn.x, red_acc[mt][nt][2]);
            red_acc[mt][nt][3] = fmaf(qwen4_sigmoidf(up_b.y), hn.y, red_acc[mt][nt][3]);
          }
          up_acc[mt][nt][0] = up_acc[mt][nt][1] = up_acc[mt][nt][2] = up_acc[mt][nt][3] = 0.0f;
        }
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt * 16 >= row_count) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = h_tile * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
      if (r0 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(m_base + r0) * H + col) =
            __float22bfloat162_rn(make_float2(red_acc[mt][nt][0] * 0.25f, red_acc[mt][nt][1] * 0.25f));
      }
      if (r1 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(m_base + r1) * H + col) =
            __float22bfloat162_rn(make_float2(red_acc[mt][nt][2] * 0.25f, red_acc[mt][nt][3] * 0.25f));
      }
    }
  }
}

// Warp-per-stream (c=0..3) decode W4A16 HC mix_up_reduce kernel (M<=16, H%16==0, K%64==0):
// Zero __syncthreads() inside the K-loop; each warp independently pipelines cp.async for its stream.
template <bool S_6B, bool W4A4_LAYOUT>
__global__ void __launch_bounds__(128)
generic_hc_mix_up_reduce_decode_w4a16_kernel(
    const __nv_bfloat16* __restrict__ hc_down,
    const uint4* __restrict__ b_pack,
    const uint4* __restrict__ s_pack,
    const float* __restrict__ w_pts,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out_h,
    int M,
    int H,
    int K,
    uint32_t s_base4) {
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  const int h_tile = blockIdx.x;  // 16 output cols per CTA
  const int k_tiles = K >> 6;
  const int n_chunks = H >> 2;    // (4 * H) / 16
  const int hcH = 4 * H;
  const float g_sc = (w_pts ? w_pts[0] : 1.0f) * 256.0f;

  extern __shared__ uint4 smem[];
  uint4* sB = smem;                                       // 4 * 2 * 32 uint4
  uint4* sS = sB + 256;                                   // 4 * 2 * SV_PER_CHUNK uint4
  float* sRed = reinterpret_cast<float*>(sS + 8 * SV_PER_CHUNK);  // 4 * 16 * 16 float
  __half* sA_all = reinterpret_cast<__half*>(sRed + 1024);        // k_tiles * 16 * 64 half

  // Step A: cooperatively load hc_down[0..M-1, 0..K-1], apply silu(x * 0.25) -> BF16 -> clamped FP16.
  g_pdl_wait();
  for (int kt = 0; kt < k_tiles; ++kt) {
    __half* dstA = sA_all + kt * 1024;
    int k0 = kt * 64;
    int r_loc = threadIdx.x >> 3;
    int c8 = threadIdx.x & 7;
    int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
    if (r_loc < M) {
      uint4 raw = *reinterpret_cast<const uint4*>(
          hc_down + static_cast<size_t>(r_loc) * K + k0 + (c8 << 3));
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      __half2 hf[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bf[j]);
        __nv_bfloat162 b_r = __floats2bfloat162_rn(
            qwen4_siluf(f2.x * 0.25f), qwen4_siluf(f2.y * 0.25f));
        float2 rf = __bfloat1622float2(b_r);
        rf.x = fminf(fmaxf(rf.x, -65504.0f), 65504.0f);
        rf.y = fminf(fmaxf(rf.y, -65504.0f), 65504.0f);
        hf[j] = __float22half2_rn(rf);
      }
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
    } else {
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int c = threadIdx.x >> 5;  // 0..3 stream
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_chunk_abs = c * (H >> 4) + h_tile;
  uint4* my_sB = sB + c * 64;
  uint4* my_sS = sS + c * (2 * SV_PER_CHUNK);

  auto issue_warp_bs = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    const uint4* gB = b_pack + (static_cast<size_t>(kt) * n_chunks + n_chunk_abs) * 32;
    g_cp_async_16B_L2(my_sB + st * 32 + lane, gB + lane);
    if (lane < SV_PER_CHUNK) {
      const uint4* gS = s_pack + (static_cast<size_t>(kt) * n_chunks + n_chunk_abs) * SV_PER_CHUNK;
      g_cp_async_16B_L2(my_sS + st * SV_PER_CHUNK + lane, gS + lane);
    }
  };

  float up_acc[2][4] = {};
  issue_warp_bs(0, 0);
  g_cp_async_commit();
  const int r0 = group;
  const int r1 = group + 8;
  const int swz_x = (r0 & 7) << 3;
  const int g4 = group << 2;
  const uint32_t sh = static_cast<uint32_t>(tid * 8);

  for (int kt = 0; kt < k_tiles; ++kt) {
    int cur_s = kt & 1;
    issue_warp_bs(kt + 1, (kt + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<1>();
    __syncwarp();

    const __half* curA = sA_all + kt * 1024;
    uint32_t a_f[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int col = ks * 16 + tid * 2;
      a_f[ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
      a_f[ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
      a_f[ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
      a_f[ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
    }

    uint4 bv = (my_sB + cur_s * 32)[lane];
    uint32_t bwords[4];
    if constexpr (W4A4_LAYOUT) {
      auto xpose = [&](uint32_t w) -> uint32_t {
        uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
        uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
        uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
        uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      };
      bwords[0] = xpose(bv.x);
      bwords[1] = xpose(bv.y);
      bwords[2] = xpose(bv.z);
      bwords[3] = xpose(bv.w);
    } else {
      bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
    }

    const uint32_t* sw = reinterpret_cast<const uint32_t*>(my_sS + cur_s * SV_PER_CHUNK);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32 = S_6B
          ? g_load_s6_word(sw + ((group >> 2) + nt * 2) * 3, group & 3, s_base4)
          : sw[nt * 8 + group];
      uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
      uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
      uint32_t u0, u1, u2, u3;
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], u0, u1);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], u2, u3);
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], u0, u1);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], u2, u3);
    }
    __syncwarp();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col_in_16 = nt * 8 + tid * 2;
    int col_abs = h_tile * 16 + col_in_16;
    if (r0 < M) {
      float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          hc_norm + static_cast<size_t>(r0) * hcH + static_cast<size_t>(c) * H + col_abs));
      float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
          make_float2(up_acc[nt][0] * g_sc, up_acc[nt][1] * g_sc)));
      sRed[(c * 16 + r0) * 16 + col_in_16 + 0] = qwen4_sigmoidf(up_b.x) * hn.x;
      sRed[(c * 16 + r0) * 16 + col_in_16 + 1] = qwen4_sigmoidf(up_b.y) * hn.y;
    }
    if (r1 < M) {
      float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          hc_norm + static_cast<size_t>(r1) * hcH + static_cast<size_t>(c) * H + col_abs));
      float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
          make_float2(up_acc[nt][2] * g_sc, up_acc[nt][3] * g_sc)));
      sRed[(c * 16 + r1) * 16 + col_in_16 + 0] = qwen4_sigmoidf(up_b.x) * hn.x;
      sRed[(c * 16 + r1) * 16 + col_in_16 + 1] = qwen4_sigmoidf(up_b.y) * hn.y;
    }
  }
  __syncthreads();

  const int total_p = M * 8;
  for (int i = threadIdx.x; i < total_p; i += 128) {
    int r = i >> 3;
    int p2 = (i & 7) << 1;
    float s0 = sRed[(0 * 16 + r) * 16 + p2 + 0] + sRed[(1 * 16 + r) * 16 + p2 + 0] +
               sRed[(2 * 16 + r) * 16 + p2 + 0] + sRed[(3 * 16 + r) * 16 + p2 + 0];
    float s1 = sRed[(0 * 16 + r) * 16 + p2 + 1] + sRed[(1 * 16 + r) * 16 + p2 + 1] +
               sRed[(2 * 16 + r) * 16 + p2 + 1] + sRed[(3 * 16 + r) * 16 + p2 + 1];
    *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(r) * H + h_tile * 16 + p2) =
        __float22bfloat162_rn(make_float2(s0 * 0.25f, s1 * 0.25f));
  }
  g_pdl_trigger();
}

// Sprint 6W.3: Specialized K=256 (k_tiles=4) upfront 4-stage cp.async prefetch overlapped with sA_all compute.
template <bool S_6B, bool W4A4_LAYOUT>
__global__ void __launch_bounds__(128)
generic_hc_mix_up_reduce_decode_w4a16_k256_kernel(
    const __nv_bfloat16* __restrict__ hc_down,
    const uint4* __restrict__ b_pack,
    const uint4* __restrict__ s_pack,
    const float* __restrict__ w_pts,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out_h,
    int M,
    int H,
    uint32_t s_base4) {
  constexpr int K = 256;
  constexpr int K_TILES = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  const int h_tile = blockIdx.x;
  const int n_chunks = H >> 2;
  const int hcH = 4 * H;
  const float g_sc = (w_pts ? w_pts[0] : 1.0f) * 256.0f;

  extern __shared__ uint4 smem[];
  uint4* sB = smem;                                       // 4 * 4 * 32 = 512 uint4 (8 KB)
  uint4* sS = sB + 512;                                   // 4 * 4 * SV_PER_CHUNK uint4 (<= 1 KB)
  float* sRed = reinterpret_cast<float*>(sS + 16 * SV_PER_CHUNK);  // 4 * 16 * 16 float (4 KB)
  __half* sA_all = reinterpret_cast<__half*>(sRed + 1024);         // 4 * 16 * 64 half (8 KB)

  const int c = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_chunk_abs = c * (H >> 4) + h_tile;
  uint4* my_sB = sB + c * 128;
  uint4* my_sS = sS + c * (4 * SV_PER_CHUNK);

  g_pdl_wait();
  // Step 1: issue all 4 K-tiles of B and S immediately in one batch.
  #pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    const size_t off_chunk = static_cast<size_t>(kt) * n_chunks + n_chunk_abs;
    g_cp_async_16B_L2(my_sB + kt * 32 + lane, b_pack + off_chunk * 32 + lane);
    if (lane < SV_PER_CHUNK) {
      g_cp_async_16B_L2(my_sS + kt * SV_PER_CHUNK + lane, s_pack + off_chunk * SV_PER_CHUNK + lane);
    }
  }
  g_cp_async_commit();

  // Step 2: compute silu(hc_down * 0.25) -> BF16 -> clamped FP16 overlapped under HBM latency.
  const int r_loc = threadIdx.x >> 3;
  const int c8 = threadIdx.x & 7;
  const int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
  #pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    __half* dstA = sA_all + kt * 1024;
    if (r_loc < M) {
      uint4 raw = *reinterpret_cast<const uint4*>(
          hc_down + static_cast<size_t>(r_loc) * K + kt * 64 + (c8 << 3));
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      __half2 hf[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bf[j]);
        __nv_bfloat162 b_r = __floats2bfloat162_rn(
            qwen4_siluf(f2.x * 0.25f), qwen4_siluf(f2.y * 0.25f));
        float2 rf = __bfloat1622float2(b_r);
        rf.x = fminf(fmaxf(rf.x, -65504.0f), 65504.0f);
        rf.y = fminf(fmaxf(rf.y, -65504.0f), 65504.0f);
        hf[j] = __float22half2_rn(rf);
      }
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
    } else {
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Step 3: single wait + sync for all 4 K-tiles + sA_all.
  g_cp_async_wait<0>();
  __syncthreads();

  float up_acc[2][4] = {};
  const int r0 = group;
  const int r1 = group + 8;
  const int swz_x = (r0 & 7) << 3;
  const int g4 = group << 2;
  const uint32_t sh = static_cast<uint32_t>(tid * 8);

  #pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    const __half* curA = sA_all + kt * 1024;
    uint32_t a_f[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int col = ks * 16 + tid * 2;
      a_f[ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
      a_f[ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
      a_f[ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
      a_f[ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
    }

    uint4 bv = my_sB[kt * 32 + lane];
    uint32_t bwords[4];
    if constexpr (W4A4_LAYOUT) {
      auto xpose = [&](uint32_t w) -> uint32_t {
        uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
        uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
        uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
        uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      };
      bwords[0] = xpose(bv.x);
      bwords[1] = xpose(bv.y);
      bwords[2] = xpose(bv.z);
      bwords[3] = xpose(bv.w);
    } else {
      bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
    }

    const uint32_t* sw = reinterpret_cast<const uint32_t*>(my_sS + kt * SV_PER_CHUNK);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32 = S_6B
          ? g_load_s6_word(sw + ((group >> 2) + nt * 2) * 3, group & 3, s_base4)
          : sw[nt * 8 + group];
      uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
      uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
      uint32_t u0, u1, u2, u3;
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], u0, u1);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], u2, u3);
      g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], u0, u1);
      g_mma_f16_m16n8k16(up_acc[nt][0], up_acc[nt][1], up_acc[nt][2], up_acc[nt][3],
                         a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], u2, u3);
    }
  }

  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col_in_16 = nt * 8 + tid * 2;
    int col_abs = h_tile * 16 + col_in_16;
    if (r0 < M) {
      float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          hc_norm + static_cast<size_t>(r0) * hcH + static_cast<size_t>(c) * H + col_abs));
      float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
          make_float2(up_acc[nt][0] * g_sc, up_acc[nt][1] * g_sc)));
      sRed[(c * 16 + r0) * 16 + col_in_16 + 0] = qwen4_sigmoidf(up_b.x) * hn.x;
      sRed[(c * 16 + r0) * 16 + col_in_16 + 1] = qwen4_sigmoidf(up_b.y) * hn.y;
    }
    if (r1 < M) {
      float2 hn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          hc_norm + static_cast<size_t>(r1) * hcH + static_cast<size_t>(c) * H + col_abs));
      float2 up_b = __bfloat1622float2(__float22bfloat162_rn(
          make_float2(up_acc[nt][2] * g_sc, up_acc[nt][3] * g_sc)));
      sRed[(c * 16 + r1) * 16 + col_in_16 + 0] = qwen4_sigmoidf(up_b.x) * hn.x;
      sRed[(c * 16 + r1) * 16 + col_in_16 + 1] = qwen4_sigmoidf(up_b.y) * hn.y;
    }
  }
  __syncthreads();

  const int total_p = M * 8;
  for (int i = threadIdx.x; i < total_p; i += 128) {
    int r = i >> 3;
    int p2 = (i & 7) << 1;
    float s0 = sRed[(0 * 16 + r) * 16 + p2 + 0] + sRed[(1 * 16 + r) * 16 + p2 + 0] +
               sRed[(2 * 16 + r) * 16 + p2 + 0] + sRed[(3 * 16 + r) * 16 + p2 + 0];
    float s1 = sRed[(0 * 16 + r) * 16 + p2 + 1] + sRed[(1 * 16 + r) * 16 + p2 + 1] +
               sRed[(2 * 16 + r) * 16 + p2 + 1] + sRed[(3 * 16 + r) * 16 + p2 + 1];
    *reinterpret_cast<__nv_bfloat162*>(out_h + static_cast<size_t>(r) * H + h_tile * 16 + p2) =
        __float22bfloat162_rn(make_float2(s0 * 0.25f, s1 * 0.25f));
  }
  g_pdl_trigger();
}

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
    int s_base,
    const __nv_bfloat16* hc_norm_w_opt,
    const float* hc_inv_rms_opt) {
  if (!hc_down || !b_pack || !s_pack || !hc_norm || !out_h ||
      M <= 0 || H <= 0 || K <= 0 || (H % 64) != 0 || (K % 64) != 0 || K > 512) {
    return cudaErrorInvalidValue;
  }
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  static const bool hc_dec_w4a4 =
      (std::getenv("SMIDDY_HC_DECODE_W4A4") && std::string(std::getenv("SMIDDY_HC_DECODE_W4A4")) == "1");
  if (is_w4a4 && g_is_sm120_device() && (M > 64 || (M <= 16 && hc_dec_w4a4))) {
    const int k_tiles = K >> 6;
    if (M <= 16) {
      auto launch_w4a4_dec = [&]<bool S6B>() {
        constexpr size_t sv = S6B ? 6ULL : 8ULL;
        size_t smem = (2ULL * (64ULL + sv) + static_cast<size_t>(k_tiles) * (32ULL + 4ULL)) * sizeof(uint4);
        dim3 grid(H / 32, 1);
        generic_hc_mix_up_reduce_w4a4_kernel<S6B, 1, 2><<<grid, 64, smem, stream>>>(
            hc_down, b_pack, s_pack, w_pts, hc_norm, out_h, M, H, K, s_base4);
      };
      if (use_s6b) launch_w4a4_dec.template operator()<true>();
      else launch_w4a4_dec.template operator()<false>();
      return cudaGetLastError();
    }
    const bool rec_norm = (M > 64 && hc_norm_w_opt != nullptr && hc_inv_rms_opt != nullptr);
    auto launch_w4a4 = [&]<bool S6B, bool REC>() {
      constexpr size_t sv = S6B ? 12ULL : 16ULL;
      size_t smem = (2ULL * (128ULL + sv) + static_cast<size_t>(k_tiles) * (64ULL * 2ULL + 16ULL)) * sizeof(uint4);
      dim3 grid(H / 64, (M + 63) / 64);
      generic_hc_mix_up_reduce_w4a4_kernel<S6B, 4, 4, REC><<<grid, 128, smem, stream>>>(
          hc_down, b_pack, s_pack, w_pts, hc_norm, out_h, M, H, K, s_base4,
          REC ? hc_norm_w_opt : nullptr, REC ? hc_inv_rms_opt : nullptr);
    };
    if (rec_norm) {
      if (use_s6b) launch_w4a4.template operator()<true, true>();
      else launch_w4a4.template operator()<false, true>();
    } else {
      if (use_s6b) launch_w4a4.template operator()<true, false>();
      else launch_w4a4.template operator()<false, false>();
    }
    return cudaGetLastError();
  }
  auto launch = [&]<bool S6B, bool W4A4, int MT, int BNW>() {
    constexpr size_t sv = S6B ? (static_cast<size_t>(BNW) * 3ULL) : (static_cast<size_t>(BNW) * 4ULL);
    size_t smem = 2ULL * (static_cast<size_t>(BNW) * 32ULL + sv) * sizeof(uint4) +
                  static_cast<size_t>(MT * 16) * K * sizeof(__half);
    dim3 grid(H / (BNW * 16), (M + MT * 16 - 1) / (MT * 16));
    generic_hc_mix_up_reduce_nvfp4_bf16_kernel<S6B, W4A4, MT, BNW><<<grid, BNW * 32, smem, stream>>>(
        hc_down, b_pack, s_pack, w_pts, hc_norm, out_h, M, H, K, s_base4);
  };
  if (M <= 16) {
    const int k_tiles = K >> 6;
    static const bool use_k256_pf =
        !(std::getenv("SMIDDY_HC_UP_PREFETCH") &&
          std::string(std::getenv("SMIDDY_HC_UP_PREFETCH")) == "0");
    auto launch_dec = [&]<bool S6B, bool W4A4>() {
      constexpr size_t sv = S6B ? 3ULL : 4ULL;
      dim3 grid(H / 16, 1);
      if (use_k256_pf && K == 256) {
        size_t smem = (512ULL + 16ULL * sv) * sizeof(uint4) +
                      1024ULL * sizeof(float) +
                      4ULL * 1024ULL * sizeof(__half);
        launch_generic_pdl(
            generic_hc_mix_up_reduce_decode_w4a16_k256_kernel<S6B, W4A4>,
            grid, dim3(128), smem, stream,
            hc_down, b_pack, s_pack, w_pts, hc_norm, out_h, M, H, s_base4);
      } else {
        size_t smem = (256ULL + 8ULL * sv) * sizeof(uint4) +
                      1024ULL * sizeof(float) +
                      static_cast<size_t>(k_tiles) * 1024ULL * sizeof(__half);
        launch_generic_pdl(
            generic_hc_mix_up_reduce_decode_w4a16_kernel<S6B, W4A4>,
            grid, dim3(128), smem, stream,
            hc_down, b_pack, s_pack, w_pts, hc_norm, out_h, M, H, K, s_base4);
      }
    };
    if (use_s6b) {
      if (is_w4a4) launch_dec.template operator()<true, true>();
      else launch_dec.template operator()<true, false>();
    } else {
      if (is_w4a4) launch_dec.template operator()<false, true>();
      else launch_dec.template operator()<false, false>();
    }
  } else {
    if (use_s6b) {
      if (is_w4a4) launch.template operator()<true, true, 2, 4>();
      else launch.template operator()<true, false, 2, 4>();
    } else {
      if (is_w4a4) launch.template operator()<false, true, 2, 4>();
      else launch.template operator()<false, false, 2, 4>();
    }
  }
  return cudaGetLastError();
}

namespace {
constexpr int kSmallNSplitK = 16;
constexpr int kSmallNMaxM = 16;
constexpr int kSmallNMaxN = 512;
static float* g_smalln_part[16] = {};
static int32_t* g_smalln_cnt[16] = {};
}  // namespace

__device__ __forceinline__ float2 g_ldcg_f32x2(const float2* ptr) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n"
               : "=f"(v.x), "=f"(v.y) : "l"(ptr));
  return v;
}

cudaError_t init_generic_smalln_scratch(int device_id, cudaStream_t stream) {
  (void)stream;
  if (device_id < 0 || device_id >= 16) return cudaErrorInvalidDevice;
  int prev = 0;
  cudaGetDevice(&prev);
  if (prev != device_id) cudaSetDevice(device_id);
  cudaError_t ce = cudaSuccess;
  if (ce == cudaSuccess && g_smalln_part[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_smalln_part[device_id],
        2ULL * static_cast<size_t>(kSmallNSplitK) * kSmallNMaxM * kSmallNMaxN * sizeof(float));
  }
  if (ce == cudaSuccess && g_smalln_cnt[device_id] == nullptr) {
    ce = cudaMalloc(&g_smalln_cnt[device_id], 64ULL * sizeof(int32_t));
    if (ce == cudaSuccess) {
      ce = cudaMemset(g_smalln_cnt[device_id], 0, 64ULL * sizeof(int32_t));
    }
  }
  if (ce == cudaSuccess && g_argmax_val[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_argmax_val[device_id],
        static_cast<size_t>(kArgmaxMaxM) * kArgmaxBlocks * sizeof(float));
  }
  if (ce == cudaSuccess && g_argmax_idx[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_argmax_idx[device_id],
        static_cast<size_t>(kArgmaxMaxM) * kArgmaxBlocks * sizeof(int32_t));
  }
  if (ce == cudaSuccess && g_topk_val[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_topk_val[device_id],
        static_cast<size_t>(kTopkMaxM) * kTopkBlocks * kTopkMaxK * sizeof(float));
  }
  if (ce == cudaSuccess && g_topk_idx[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_topk_idx[device_id],
        static_cast<size_t>(kTopkMaxM) * kTopkBlocks * kTopkMaxK * sizeof(int32_t));
  }
  if (ce == cudaSuccess && g_hc_inj_part[device_id] == nullptr) {
    ce = cudaMalloc(&g_hc_inj_part[device_id], 16ULL * 4ULL * 8ULL * sizeof(float));
  }
  if (ce == cudaSuccess && g_hc_inj_cnt[device_id] == nullptr) {
    ce = cudaMalloc(&g_hc_inj_cnt[device_id], 16ULL * sizeof(int32_t));
    if (ce == cudaSuccess) {
      ce = cudaMemset(g_hc_inj_cnt[device_id], 0, 16ULL * sizeof(int32_t));
    }
  }
  if (ce == cudaSuccess && g_moe_sk_part[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_moe_sk_part[device_id],
        static_cast<size_t>(kMoeSkMaxTiles) * (kMoeSkMaxN / 64) * kMoeSplitK * 16ULL * 64ULL * sizeof(float));
  }
  if (ce == cudaSuccess && g_moe_sk_cnt[device_id] == nullptr) {
    ce = cudaMalloc(
        &g_moe_sk_cnt[device_id],
        static_cast<size_t>(kMoeSkMaxTiles) * (kMoeSkMaxN / 64) * sizeof(int32_t));
    if (ce == cudaSuccess) {
      ce = cudaMemset(
          g_moe_sk_cnt[device_id], 0,
          static_cast<size_t>(kMoeSkMaxTiles) * (kMoeSkMaxN / 64) * sizeof(int32_t));
    }
  }
  if (prev != device_id) cudaSetDevice(prev);
  return ce;
}

template <bool S_6B, bool W4A4_LAYOUT>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4b_w4a16_smalln_splitk_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    float* __restrict__ part_out,
    const float* __restrict__ w_pts,
    __nv_bfloat16* __restrict__ c_out,
    int32_t* __restrict__ tile_cnt,
    int M,
    int N,
    int K,
    uint32_t s_base4) {
  constexpr int STAGES = 2;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (16 * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  const int n_tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int k_tiles = K >> 6;
  const int kt_begin = (k_tiles * sk) / kSmallNSplitK;
  const int kt_end = (k_tiles * (sk + 1)) / kSmallNSplitK;
  const int n_chunks = N >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    __half* dstA = reinterpret_cast<__half*>(sA + st * A_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int idx = threadIdx.x;
    int r_loc = idx >> 3;
    int c8 = idx & 7;
    int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
    if (r_loc < M) {
      uint4 raw = *reinterpret_cast<const uint4*>(
          A_bf16 + static_cast<size_t>(r_loc) * K + kt * 64 + (c8 << 3));
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      __half2 hf[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bf[j]);
        f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
        f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
        hf[j] = __float22half2_rn(f2);
      }
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
    } else {
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][4] = {};
  if (kt_begin < kt_end) {
    issue_stage(kt_begin, 0);
    g_cp_async_commit();
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      int cur_s = it & 1;
      issue_stage(kt_begin + it + 1, (it + 1) & 1);
      g_cp_async_commit();
      g_cp_async_wait<STAGES - 1>();
      __syncthreads();

      const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
      const uint4* curB = sB + cur_s * B_VEC_STG;
      const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

      uint32_t a_f[4][4];
      int r0 = group;
      int r1 = r0 + 8;
      int swz_x = (r0 & 7) << 3;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }

      uint4 bv = curB[warp_id * 32 + lane];
      uint32_t bwords[4];
      if constexpr (W4A4_LAYOUT) {
        const int g4 = group << 2;
        const uint32_t sh = static_cast<uint32_t>(tid * 8);
        auto xpose = [&](uint32_t w) -> uint32_t {
          uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
          uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
          uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
          uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
          return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        };
        bwords[0] = xpose(bv.x);
        bwords[1] = xpose(bv.y);
        bwords[2] = xpose(bv.z);
        bwords[3] = xpose(bv.w);
      } else {
        bwords[0] = bv.x; bwords[1] = bv.y; bwords[2] = bv.z; bwords[3] = bv.w;
      }

      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + warp_id * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + warp_id * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t sc_u32;
        if constexpr (S_6B) {
          sc_u32 = g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
        } else {
          sc_u32 = sw[nt * 8 + group];
        }
        uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
        uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
        uint32_t u0, u1, u2, u3;
        g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], u0, u1);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], u2, u3);
        g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], u0, u1);
        g_mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                           a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], u2, u3);
      }
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  float* dst_base = part_out + static_cast<size_t>(sk) * M * N;
  int r0 = group;
  int r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < M) {
      *reinterpret_cast<float2*>(dst_base + r0 * N + col) = make_float2(acc[nt][0], acc[nt][1]);
    }
    if (r1 < M) {
      *reinterpret_cast<float2*>(dst_base + r1 * N + col) = make_float2(acc[nt][2], acc[nt][3]);
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[n_tile_idx], 1) + 1;
    s_is_last = (done == kSmallNSplitK) ? 1 : 0;
    if (s_is_last) tile_cnt[n_tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    const float g_sc = (w_pts ? w_pts[0] : 1.0f) * 256.0f;
    const int total_p = M * 32;
    const int col_base = n_tile_idx * 64;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    for (int idx = threadIdx.x; idx < total_p; idx += 128) {
      int r = idx >> 5;
      int c2 = (idx & 31) << 1;
      int off2 = (r * N + col_base + c2) >> 1;
      float s0 = 0.0f, s1 = 0.0f;
      const float2* p2 = reinterpret_cast<const float2*>(part_out) + off2;
      #pragma unroll
      for (int sk_i = 0; sk_i < kSmallNSplitK; ++sk_i) {
        float2 v = g_ldcg_f32x2(p2 + static_cast<size_t>(sk_i) * stride2);
        s0 += v.x;
        s1 += v.y;
      }
      reinterpret_cast<__nv_bfloat162*>(c_out)[off2] =
          __float22bfloat162_rn(make_float2(s0 * g_sc, s1 * g_sc));
    }
  }
}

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
    int s_base) {
  if (!a_bf16 || !b_pack || !s_pack || !c_out ||
      M <= 0 || M > kSmallNMaxM || N <= 0 || N > kSmallNMaxN ||
      (N % 64) != 0 || K < 2048 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) {
    cudaError_t ie = init_generic_smalln_scratch(dev, stream);
    if (ie != cudaSuccess) return ie;
  }
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool S6B, bool W4A4>() {
    constexpr size_t sv = S6B ? 12ULL : 16ULL;
    size_t smem = 2ULL * (128ULL + 128ULL + sv) * sizeof(uint4);
    generic_marlin_w4a4b_w4a16_smalln_splitk_kernel<S6B, W4A4>
        <<<dim3(N / 64, kSmallNSplitK), 128, smem, stream>>>(
            a_bf16, b_pack, s_pack, g_smalln_part[dev], w_pts, c_out, g_smalln_cnt[dev], M, N, K, s_base4);
  };
  if (use_s6b) {
    if (is_w4a4) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (is_w4a4) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  return cudaGetLastError();
}

template <int SPLIT_K = 8>
__global__ void __launch_bounds__(64)
generic_bf16_router_mma_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ part_out,
    int32_t* __restrict__ tile_cnt,
    int M,
    int N,
    int K,
    const __nv_bfloat16* __restrict__ extra_w,
    __nv_bfloat16* __restrict__ extra_y) {
  constexpr int BN = 16;
  constexpr int BK = 32;
  const int tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int n_tiles = N >> 4;
  const int k_chunks = K >> 5;
  const int kt_begin = (k_chunks * sk) / SPLIT_K;
  const int kt_end = (k_chunks * (sk + 1)) / SPLIT_K;
  g_pdl_wait();

  // Optional fused extra_w [1, K] row handled by tile_idx == n_tiles.
  if (tile_idx == n_tiles) {
    float* part_extra = part_out + static_cast<size_t>(SPLIT_K) * 16ULL * 512ULL;
    const int k8 = K >> 3;
    const int k_b8 = kt_begin << 2;
    const int k_e8 = kt_end << 2;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* ew8 = reinterpret_cast<const uint4*>(extra_w);
    float acc[9] = {};
    for (int k = k_b8 + threadIdx.x; k < k_e8; k += 64) {
      uint4 wv = ew8[k];
      #pragma unroll
      for (int m = 0; m < 9; ++m) {
        if (m < M) acc[m] += dot8_bf16_u4(x8[static_cast<size_t>(m) * k8 + k], wv);
      }
    }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_ext[9][2];
    #pragma unroll
    for (int m = 0; m < 9; ++m) {
      if (m < M) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_ext[m][wid] = v;
      }
    }
    __syncthreads();
    if (threadIdx.x < M) {
      part_extra[static_cast<size_t>(sk) * 16ULL + threadIdx.x] =
          s_ext[threadIdx.x][0] + s_ext[threadIdx.x][1];
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last_e;
    if (threadIdx.x == 0) {
      int done = atomicAdd(&tile_cnt[tile_idx], 1) + 1;
      s_last_e = (done == SPLIT_K) ? 1 : 0;
      if (s_last_e) tile_cnt[tile_idx] = 0;
    }
    __syncthreads();
    if (s_last_e && threadIdx.x < M) {
      float sum = 0.0f;
      #pragma unroll
      for (int si = 0; si < SPLIT_K; ++si) {
        sum += g_ldcg_f32(&part_extra[static_cast<size_t>(si) * 16ULL + threadIdx.x]);
      }
      extra_y[threadIdx.x] = __float2bfloat16_rn(sum);
    }
    g_pdl_trigger();
    return;
  }

  __shared__ alignas(16) __nv_bfloat16 sA[16][BK];
  __shared__ alignas(16) __nv_bfloat16 sB[BN][BK];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_base = tile_idx * BN;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  float acc[4] = {};
  for (int kt = kt_begin; kt < kt_end; ++kt) {
    const int k0 = kt * BK;
    const int r = threadIdx.x >> 2;      // 0..15
    const int c8 = (threadIdx.x & 3) << 3;
    *reinterpret_cast<uint4*>(&sA[r][c8]) =
        (r < M) ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + k0 + c8) : zero4;
    *reinterpret_cast<uint4*>(&sB[r][c8]) =
        *reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_base + r) * K + k0 + c8);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kc = ks * 16 + tid * 2;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[group][kc]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[group + 8][kc]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[group][kc + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[group + 8][kc + 8]);
      const int rn = wid * 8 + group;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][kc]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][kc + 8]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }

  float* dst = part_out + static_cast<size_t>(sk) * M * N;
  const int r0 = group;
  const int r1 = group + 8;
  const int col = n_base + wid * 8 + tid * 2;
  if (r0 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * N + col) = make_float2(acc[0], acc[1]);
  if (r1 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * N + col) = make_float2(acc[2], acc[3]);

  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[tile_idx], 1) + 1;
    s_is_last = (done == SPLIT_K) ? 1 : 0;
    if (s_is_last) tile_cnt[tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    const int total_p = M * 8;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    for (int idx = threadIdx.x; idx < total_p; idx += 64) {
      int rm = idx >> 3;
      int c2 = (idx & 7) << 1;
      int off2 = (static_cast<size_t>(rm) * N + n_base + c2) >> 1;
      float s0 = 0.0f, s1 = 0.0f;
      const float2* p2 = reinterpret_cast<const float2*>(part_out) + off2;
      #pragma unroll
      for (int si = 0; si < SPLIT_K; ++si) {
        float2 v = g_ldcg_f32x2(p2 + static_cast<size_t>(si) * stride2);
        s0 += v.x;
        s1 += v.y;
      }
      reinterpret_cast<__nv_bfloat162*>(y)[off2] = __float22bfloat162_rn(make_float2(s0, s1));
    }
  }
  g_pdl_trigger();
}

// Sprint 6W.2: 2-stage cp.async pipelined BK=64 BF16-MMA Split-K router GEMV.
template <int SPLIT_K = 8>
__global__ void __launch_bounds__(64)
generic_bf16_router_mma_pipe_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ part_out,
    int32_t* __restrict__ tile_cnt,
    int M,
    int N,
    int K,
    const __nv_bfloat16* __restrict__ extra_w,
    __nv_bfloat16* __restrict__ extra_y) {
  constexpr int BN = 16;
  constexpr int BK = 64;
  constexpr int STAGES = 2;
  const int tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int n_tiles = N >> 4;
  const int k_chunks = K >> 6;
  const int kt_begin = (k_chunks * sk) / SPLIT_K;
  const int kt_end = (k_chunks * (sk + 1)) / SPLIT_K;
  g_pdl_wait();

  // Optional fused extra_w [1, K] row handled by tile_idx == n_tiles.
  if (tile_idx == n_tiles) {
    float* part_extra = part_out + static_cast<size_t>(SPLIT_K) * 16ULL * 512ULL;
    const int k8 = K >> 3;
    const int k_b8 = kt_begin << 3;
    const int k_e8 = kt_end << 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* ew8 = reinterpret_cast<const uint4*>(extra_w);
    float acc[9] = {};
    for (int k = k_b8 + threadIdx.x; k < k_e8; k += 64) {
      uint4 wv = ew8[k];
      #pragma unroll
      for (int m = 0; m < 9; ++m) {
        if (m < M) acc[m] += dot8_bf16_u4(x8[static_cast<size_t>(m) * k8 + k], wv);
      }
    }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_ext[9][2];
    #pragma unroll
    for (int m = 0; m < 9; ++m) {
      if (m < M) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_ext[m][wid] = v;
      }
    }
    __syncthreads();
    if (threadIdx.x < M) {
      part_extra[static_cast<size_t>(sk) * 16ULL + threadIdx.x] =
          s_ext[threadIdx.x][0] + s_ext[threadIdx.x][1];
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last_e;
    if (threadIdx.x == 0) {
      int done = atomicAdd(&tile_cnt[tile_idx], 1) + 1;
      s_last_e = (done == SPLIT_K) ? 1 : 0;
      if (s_last_e) tile_cnt[tile_idx] = 0;
    }
    __syncthreads();
    if (s_last_e && threadIdx.x < M) {
      float sum = 0.0f;
      #pragma unroll
      for (int si = 0; si < SPLIT_K; ++si) {
        sum += g_ldcg_f32(&part_extra[static_cast<size_t>(si) * 16ULL + threadIdx.x]);
      }
      extra_y[threadIdx.x] = __float2bfloat16_rn(sum);
    }
    g_pdl_trigger();
    return;
  }

  __shared__ alignas(16) __nv_bfloat16 sA[STAGES][16][BK];
  __shared__ alignas(16) __nv_bfloat16 sB[STAGES][BN][BK];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int n_base = tile_idx * BN;
  const int lr = threadIdx.x >> 3;       // 0..7
  const int lc8 = (threadIdx.x & 7) << 3;  // 0,8,..,56
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  // Pre-zero inactive rows of sA once before pipelined loop.
  if (lr >= M) {
    *reinterpret_cast<uint4*>(&sA[0][lr][lc8]) = zero4;
    *reinterpret_cast<uint4*>(&sA[1][lr][lc8]) = zero4;
  }
  if (lr + 8 >= M) {
    *reinterpret_cast<uint4*>(&sA[0][lr + 8][lc8]) = zero4;
    *reinterpret_cast<uint4*>(&sA[1][lr + 8][lc8]) = zero4;
  }

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    const int k0 = kt * BK;
    if (lr < M) {
      g_cp_async_16B_L2(reinterpret_cast<uint4*>(&sA[st][lr][lc8]),
                        reinterpret_cast<const uint4*>(x + static_cast<size_t>(lr) * K + k0 + lc8));
    }
    if (lr + 8 < M) {
      g_cp_async_16B_L2(reinterpret_cast<uint4*>(&sA[st][lr + 8][lc8]),
                        reinterpret_cast<const uint4*>(x + static_cast<size_t>(lr + 8) * K + k0 + lc8));
    }
    g_cp_async_16B_L2(reinterpret_cast<uint4*>(&sB[st][lr][lc8]),
                      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_base + lr) * K + k0 + lc8));
    g_cp_async_16B_L2(reinterpret_cast<uint4*>(&sB[st][lr + 8][lc8]),
                      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_base + lr + 8) * K + k0 + lc8));
  };

  float acc[4] = {};
  if (kt_begin < kt_end) {
    issue_stage(kt_begin, 0);
    g_cp_async_commit();
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      const int cur_s = it & 1;
      issue_stage(kt_begin + it + 1, (it + 1) & 1);
      g_cp_async_commit();
      g_cp_async_wait<STAGES - 1>();
      __syncthreads();

      const int rn = wid * 8 + group;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kc = ks * 16 + tid * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[cur_s][group][kc]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[cur_s][group + 8][kc]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[cur_s][group][kc + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[cur_s][group + 8][kc + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[cur_s][rn][kc]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[cur_s][rn][kc + 8]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  float* dst = part_out + static_cast<size_t>(sk) * M * N;
  const int r0 = group;
  const int r1 = group + 8;
  const int col = n_base + wid * 8 + tid * 2;
  if (r0 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * N + col) = make_float2(acc[0], acc[1]);
  if (r1 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * N + col) = make_float2(acc[2], acc[3]);

  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[tile_idx], 1) + 1;
    s_is_last = (done == SPLIT_K) ? 1 : 0;
    if (s_is_last) tile_cnt[tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    const int total_p = M * 8;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    for (int idx = threadIdx.x; idx < total_p; idx += 64) {
      int rm = idx >> 3;
      int c2 = (idx & 7) << 1;
      int off2 = (static_cast<size_t>(rm) * N + n_base + c2) >> 1;
      float s0 = 0.0f, s1 = 0.0f;
      const float2* p2 = reinterpret_cast<const float2*>(part_out) + off2;
      #pragma unroll
      for (int si = 0; si < SPLIT_K; ++si) {
        float2 v = g_ldcg_f32x2(p2 + static_cast<size_t>(si) * stride2);
        s0 += v.x;
        s1 += v.y;
      }
      reinterpret_cast<__nv_bfloat162*>(y)[off2] = __float22bfloat162_rn(make_float2(s0, s1));
    }
  }
  g_pdl_trigger();
}

namespace {
static cudaError_t launch_bf16_router_mma_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* extra_w,
    __nv_bfloat16* extra_y) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return cudaErrorNotSupported;
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
      init_generic_smalln_scratch(dev, stream);
    }
  }
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) return cudaErrorNotSupported;
  static const bool use_v2 =
      !(std::getenv("SMIDDY_ROUTER_MMA_V2") &&
        std::string(std::getenv("SMIDDY_ROUTER_MMA_V2")) == "0");
  static const int split_k = []() {
    const char* env = std::getenv("SMIDDY_ROUTER_SPLITK");
    if (!env || env[0] == '\0') return 8;
    int v = std::atoi(env);
    return (v == 4) ? 4 : 8;
  }();
  const bool fuse_extra = (extra_w != nullptr && extra_y != nullptr);
  const int n_tiles = (N >> 4) + (fuse_extra ? 1 : 0);
  if (use_v2) {
    if (split_k == 4) {
      return launch_generic_pdl(
          generic_bf16_router_mma_pipe_splitk_kernel<4>,
          dim3(n_tiles, 4), dim3(64), 0, stream,
          x, w, y, g_smalln_part[dev], g_smalln_cnt[dev] + 16, M, N, K, extra_w, extra_y);
    }
    return launch_generic_pdl(
        generic_bf16_router_mma_pipe_splitk_kernel<8>,
        dim3(n_tiles, 8), dim3(64), 0, stream,
        x, w, y, g_smalln_part[dev], g_smalln_cnt[dev] + 16, M, N, K, extra_w, extra_y);
  }
  return launch_generic_pdl(
      generic_bf16_router_mma_splitk_kernel<8>,
      dim3(n_tiles, 8), dim3(64), 0, stream,
      x, w, y, g_smalln_part[dev], g_smalln_cnt[dev] + 16, M, N, K, extra_w, extra_y);
}
}  // namespace

template <bool S_6B, int BN_WARPS = 4, int SPLIT_K = 16, int STAGES = 2>
__global__ void __launch_bounds__(BN_WARPS * 32)
generic_marlin_w4a4_smalln_splitk_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    float* __restrict__ part_out,
    const float* __restrict__ w_pts,
    __nv_bfloat16* __restrict__ c_out,
    int32_t* __restrict__ tile_cnt,
    int M,
    int N,
    int K,
    uint32_t s_base4) {
  constexpr int THREADS = BN_WARPS * 32;
  constexpr int TILE_N = BN_WARPS * 16;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = 32;   // 16 rows * 2 uint4s (64 FP4 elements/row)
  constexpr int AS_VEC_STG = 4;   // 16 rows * 4 bytes = 64 bytes
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * A_VEC_STG;
  uint4* sB = sAS + STAGES * AS_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];

  const int n_tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int k_tiles = K >> 6;
  const int kt_begin = (k_tiles * sk) / SPLIT_K;
  const int kt_end = (k_tiles * (sk + 1)) / SPLIT_K;
  const int n_chunks = N >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const uint4* a_fp4_u4 = reinterpret_cast<const uint4*>(a_fp4);
  const uint32_t* a_sc_u32 = reinterpret_cast<const uint32_t*>(a_sc);
  g_pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint32_t* dstAS = reinterpret_cast<uint32_t*>(sAS + st * AS_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    if (threadIdx.x < A_VEC_STG) {
      int rl = threadIdx.x >> 1;
      int h = threadIdx.x & 1;
      int swz = (rl << 1) | (h ^ ((rl >> 2) & 1));
      if (rl < M) {
        g_cp_async_16B_L2(dstA + swz, a_fp4_u4 + (static_cast<size_t>(rl) * k_tiles + kt) * 2 + h);
      } else {
        dstA[swz] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (threadIdx.x < 16) {
      dstAS[threadIdx.x] = (threadIdx.x < M) ? a_sc_u32[static_cast<size_t>(threadIdx.x) * k_tiles + kt] : 0u;
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][4] = {};
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const int rn = lane & 7, ti = lane >> 3;
#endif
  if (kt_begin < kt_end) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      issue_stage(kt_begin + s, s);
      g_cp_async_commit();
    }
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      int cur_s = (STAGES == 2) ? (it & 1) : (it % STAGES);
      int next_it = it + STAGES - 1;
      int next_s = (STAGES == 2) ? (next_it & 1) : (next_it % STAGES);
      issue_stage(kt_begin + next_it, next_s);
      g_cp_async_commit();
      g_cp_async_wait<STAGES - 1>();
      __syncthreads();

      const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG);
      const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG);
      const uint4* cB = sB + cur_s * B_VEC_STG;
      const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG);
      if constexpr (S_6B) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += THREADS) {
          sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
        }
        __syncthreads();
      }

      uint32_t af[4];
      int r0 = group, r1 = group + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
          cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[0] = cA[r0 * 8 + (tid ^ swx)];
      af[1] = cA[r1 * 8 + (tid ^ swx)];
      af[2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
      af[3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      uint32_t sfa = cAS[(tid & 1) ? r1 : r0];
      uint4 bv = cB[warp_id * 32 + lane];
      uint32_t sf0, sf1;
      if constexpr (S_6B) {
        sf0 = sS_u32[warp_id * 16 + group];
        sf1 = sS_u32[warp_id * 16 + 8 + group];
      } else {
        sf0 = cS[warp_id * 16 + group];
        sf1 = cS[warp_id * 16 + 8 + group];
      }
      g_mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0], af[1], af[2], af[3], bv.x, bv.y, sfa, sf0);
      g_mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0], af[1], af[2], af[3], bv.z, bv.w, sfa, sf1);
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  float* dst_base = part_out + static_cast<size_t>(sk) * M * N;
  int r0 = group, r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col = n_tile_idx * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < M) *reinterpret_cast<float2*>(dst_base + r0 * N + col) = make_float2(acc[nt][0], acc[nt][1]);
    if (r1 < M) *reinterpret_cast<float2*>(dst_base + r1 * N + col) = make_float2(acc[nt][2], acc[nt][3]);
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[n_tile_idx], 1) + 1;
    s_is_last = (done == SPLIT_K) ? 1 : 0;
    if (s_is_last) tile_cnt[n_tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    constexpr int HALF_TN = TILE_N >> 1;
    constexpr int HALF_TN_SHIFT = (BN_WARPS == 2) ? 4 : 5;
    const float g_sc = w_pts ? w_pts[0] : 1.0f;
    const int total_p = M * HALF_TN;
    const int col_base = n_tile_idx * TILE_N;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    for (int idx = threadIdx.x; idx < total_p; idx += THREADS) {
      int r = idx >> HALF_TN_SHIFT;
      int c2 = (idx & (HALF_TN - 1)) << 1;
      int off2 = (r * N + col_base + c2) >> 1;
      float s0 = 0.0f, s1 = 0.0f;
      const float2* p2 = reinterpret_cast<const float2*>(part_out) + off2;
      #pragma unroll
      for (int sk_i = 0; sk_i < SPLIT_K; ++sk_i) {
        float2 v = g_ldcg_f32x2(p2 + static_cast<size_t>(sk_i) * stride2);
        s0 += v.x;
        s1 += v.y;
      }
      reinterpret_cast<__nv_bfloat162*>(c_out)[off2] =
          __float22bfloat162_rn(make_float2(s0 * g_sc, s1 * g_sc));
    }
  }
  g_pdl_trigger();
}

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
    int s_base) {
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  if (!a_fp4 || !a_sc || !b_pack || !s_pack || !c_out ||
      M <= 0 || M > kSmallNMaxM || N <= 0 || N > kSmallNMaxN ||
      (N % 64) != 0 || K < 2048 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) {
    cudaError_t ie = init_generic_smalln_scratch(dev, stream);
    if (ie != cudaSuccess) return ie;
  }
  static const int split_k = []() {
    const char* env = std::getenv("SMIDDY_SMALLN_W4A4_SPLITK");
    if (!env || env[0] == '\0') return 16;
    int v = std::atoi(env);
    return (v == 8) ? 8 : 16;
  }();
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool S6B, int BNW, int SK, int STG>() {
    constexpr size_t sv = static_cast<size_t>(BNW) * (S6B ? 3ULL : 4ULL);
    size_t smem = static_cast<size_t>(STG) * (32ULL + 4ULL + static_cast<size_t>(BNW) * 32ULL + sv) * sizeof(uint4);
    return launch_generic_pdl(
        generic_marlin_w4a4_smalln_splitk_kernel<S6B, BNW, SK, STG>,
        dim3(N / (BNW * 16), SK), dim3(BNW * 32), smem, stream,
        a_fp4, a_sc, b_pack, s_pack, g_smalln_part[dev], w_pts, c_out,
        g_smalln_cnt[dev], M, N, K, s_base4);
  };
  if (split_k == 8) {
    if (N <= 256) {
      if (use_s6b) return launch.template operator()<true, 2, 8, 3>();
      return launch.template operator()<false, 2, 8, 3>();
    }
    if (use_s6b) return launch.template operator()<true, 4, 8, 3>();
    return launch.template operator()<false, 4, 8, 3>();
  }
  if (N <= 256) {
    if (use_s6b) return launch.template operator()<true, 2, 16, 2>();
    return launch.template operator()<false, 2, 16, 2>();
  }
  if (use_s6b) return launch.template operator()<true, 4, 16, 2>();
  return launch.template operator()<false, 4, 16, 2>();
}

template <bool S_6B, int BN_WARPS, int STAGES = 4>
__device__ __forceinline__ void w4a4_decode_nosplit_body(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts,
    __nv_bfloat16* __restrict__ c_out,
    int M,
    int N,
    int K,
    uint32_t s_base4,
    int n_tile_idx,
    uint4* smem,
    uint32_t* sS_u32) {
  constexpr int THREADS = BN_WARPS * 32;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = 32;
  constexpr int AS_VEC_STG = 4;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  uint4* sA = smem;
  uint4* sAS = sA + STAGES * A_VEC_STG;
  uint4* sB = sAS + STAGES * AS_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const uint4* a_fp4_u4 = reinterpret_cast<const uint4*>(a_fp4);
  const uint32_t* a_sc_u32 = reinterpret_cast<const uint32_t*>(a_sc);

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint32_t* dstAS = reinterpret_cast<uint32_t*>(sAS + st * AS_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    if (threadIdx.x < A_VEC_STG) {
      int rl = threadIdx.x >> 1;
      int h = threadIdx.x & 1;
      int swz = (rl << 1) | (h ^ ((rl >> 2) & 1));
      if (rl < M) {
        g_cp_async_16B_L2(dstA + swz, a_fp4_u4 + (static_cast<size_t>(rl) * k_tiles + kt) * 2 + h);
      } else {
        dstA[swz] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (threadIdx.x < 16) {
      dstAS[threadIdx.x] = (threadIdx.x < M) ? a_sc_u32[static_cast<size_t>(threadIdx.x) * k_tiles + kt] : 0u;
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][4] = {};
  g_pdl_wait();
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const int rn = lane & 7, ti = lane >> 3;
#endif
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(s, s);
    g_cp_async_commit();
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int cur_s = kt % STAGES;
    const int next_kt = kt + STAGES - 1;
    issue_stage(next_kt, next_kt % STAGES);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG);
    const uint4* cB = sB + cur_s * B_VEC_STG;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += THREADS) {
        sS_u32[idx] = g_load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }

    uint32_t af[4];
    int r0 = group, r1 = group + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    int rm = (ti & 1) * 8 + rn;
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
        cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(sp));
#else
    int swx = ((r0 >> 2) & 1) << 2;
    af[0] = cA[r0 * 8 + (tid ^ swx)];
    af[1] = cA[r1 * 8 + (tid ^ swx)];
    af[2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
    af[3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
    uint32_t sfa = cAS[(tid & 1) ? r1 : r0];
    uint4 bv = cB[warp_id * 32 + lane];
    uint32_t sf0, sf1;
    if constexpr (S_6B) {
      sf0 = sS_u32[warp_id * 16 + group];
      sf1 = sS_u32[warp_id * 16 + 8 + group];
    } else {
      sf0 = cS[warp_id * 16 + group];
      sf1 = cS[warp_id * 16 + 8 + group];
    }
    g_mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0], af[1], af[2], af[3], bv.x, bv.y, sfa, sf0);
    g_mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0], af[1], af[2], af[3], bv.z, bv.w, sfa, sf1);
    __syncthreads();
  }
  g_cp_async_wait<0>();

  const float g_sc = w_pts ? w_pts[0] : 1.0f;
  const int r0 = group, r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int col = n_tile_idx * (BN_WARPS * 16) + warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < M) {
      *reinterpret_cast<__nv_bfloat162*>(c_out + static_cast<size_t>(r0) * N + col) =
          __float22bfloat162_rn(make_float2(acc[nt][0] * g_sc, acc[nt][1] * g_sc));
    }
    if (r1 < M) {
      *reinterpret_cast<__nv_bfloat162*>(c_out + static_cast<size_t>(r1) * N + col) =
          __float22bfloat162_rn(make_float2(acc[nt][2] * g_sc, acc[nt][3] * g_sc));
    }
  }
  g_pdl_trigger();
}

template <bool S_6B, int BN_WARPS, int STAGES = 4>
__global__ void __launch_bounds__(BN_WARPS * 32)
generic_marlin_w4a4_decode_nosplit_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts,
    __nv_bfloat16* __restrict__ c_out,
    int M,
    int N,
    int K,
    uint32_t s_base4) {
  extern __shared__ uint4 smem[];
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];
  w4a4_decode_nosplit_body<S_6B, BN_WARPS, STAGES>(
      a_fp4, a_sc, B_pack, S_pack, w_pts, c_out, M, N, K, s_base4, blockIdx.x, smem, sS_u32);
}

template <bool S1_6B, bool S2_6B, int STAGES = 4>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4_decode_dual_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sc,
    const uint4* __restrict__ B1_pack,
    const uint4* __restrict__ S1_pack,
    const float* __restrict__ w1_pts,
    __nv_bfloat16* __restrict__ c1_out,
    int N1,
    uint32_t s1_base4,
    const uint4* __restrict__ B2_pack,
    const uint4* __restrict__ S2_pack,
    const float* __restrict__ w2_pts,
    __nv_bfloat16* __restrict__ c2_out,
    int N2,
    uint32_t s2_base4,
    int M,
    int K) {
  extern __shared__ uint4 smem[];
  __shared__ uint32_t sS_u32[(S1_6B || S2_6B) ? 64 : 1];
  const int n1_tiles = N1 >> 6;
  if (blockIdx.x < n1_tiles) {
    w4a4_decode_nosplit_body<S1_6B, 4, STAGES>(
        a_fp4, a_sc, B1_pack, S1_pack, w1_pts, c1_out, M, N1, K, s1_base4, blockIdx.x, smem, sS_u32);
  } else {
    w4a4_decode_nosplit_body<S2_6B, 4, STAGES>(
        a_fp4, a_sc, B2_pack, S2_pack, w2_pts, c2_out, M, N2, K, s2_base4, blockIdx.x - n1_tiles, smem, sS_u32);
  }
}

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
    int s_base) {
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  if (!a_fp4 || !a_sc || !b_pack || !s_pack || !c_out ||
      M <= 0 || M > 16 || N <= 0 || (N % 64) != 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const bool use_s6b = (s_base >= 0);
  const uint32_t s_base4 = use_s6b ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  constexpr int STAGES = 4;
  auto launch = [&]<bool S6B, int BNW>() {
    constexpr size_t sv = static_cast<size_t>(BNW) * (S6B ? 3ULL : 4ULL);
    size_t smem = STAGES * (32ULL + 4ULL + static_cast<size_t>(BNW) * 32ULL + sv) * sizeof(uint4);
    return launch_generic_pdl(
        generic_marlin_w4a4_decode_nosplit_kernel<S6B, BNW, STAGES>,
        dim3(N / (BNW * 16)), dim3(BNW * 32), smem, stream,
        a_fp4, a_sc, b_pack, s_pack, w_pts, c_out, M, N, K, s_base4);
  };
  if (N <= 4096) {
    if (use_s6b) return launch.template operator()<true, 2>();
    return launch.template operator()<false, 2>();
  }
  if (use_s6b) return launch.template operator()<true, 4>();
  return launch.template operator()<false, 4>();
}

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
    cudaStream_t stream) {
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  if (!a_fp4 || !a_sc || !b1_pack || !s1_pack || !c1_out || !b2_pack || !s2_pack || !c2_out ||
      M <= 0 || M > 16 || N1 <= 0 || N2 <= 0 || (N1 % 64) != 0 || (N2 % 64) != 0 ||
      K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const bool s1_6b = (s1_base >= 0);
  const bool s2_6b = (s2_base >= 0);
  const uint32_t s1_b4 = s1_6b ? (static_cast<uint32_t>(s1_base & 0xFF) * 0x01010101u) : 0u;
  const uint32_t s2_b4 = s2_6b ? (static_cast<uint32_t>(s2_base & 0xFF) * 0x01010101u) : 0u;
  constexpr int STAGES = 4;
  auto launch = [&]<bool S1, bool S2>() {
    constexpr size_t sv = (S1 && S2) ? 12ULL : 16ULL;
    size_t smem = STAGES * (32ULL + 4ULL + 128ULL + sv) * sizeof(uint4);
    return launch_generic_pdl(
        generic_marlin_w4a4_decode_dual_kernel<S1, S2, STAGES>,
        dim3((N1 + N2) / 64), dim3(128), smem, stream,
        a_fp4, a_sc, b1_pack, s1_pack, w1_pts, c1_out, N1, s1_b4,
        b2_pack, s2_pack, w2_pts, c2_out, N2, s2_b4, M, K);
  };
  if (s1_6b && s2_6b) return launch.template operator()<true, true>();
  if (s1_6b) return launch.template operator()<true, false>();
  if (s2_6b) return launch.template operator()<false, true>();
  return launch.template operator()<false, false>();
}

struct MultiProjArgs {
  W4A4MultiProjDesc p[4];
  int tile_end[4];
  uint32_t s_base4[4];
  int n_projs;
};

template <int STAGES = 4>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4_decode_multi_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sc,
    MultiProjArgs args,
    int M,
    int K) {
  extern __shared__ uint4 smem[];
  __shared__ uint32_t sS_u32[64];
  int pi = 0;
  int tile_start = 0;
  while (pi < args.n_projs - 1 && static_cast<int>(blockIdx.x) >= args.tile_end[pi]) {
    tile_start = args.tile_end[pi];
    ++pi;
  }
  const int local_tile = static_cast<int>(blockIdx.x) - tile_start;
  const W4A4MultiProjDesc& d = args.p[pi];
  if (d.s_base >= 0) {
    w4a4_decode_nosplit_body<true, 4, STAGES>(
        a_fp4, a_sc, d.b_pack, d.s_pack, d.w_pts, d.c_out,
        M, d.N, K, args.s_base4[pi], local_tile, smem, sS_u32);
  } else {
    w4a4_decode_nosplit_body<false, 4, STAGES>(
        a_fp4, a_sc, d.b_pack, d.s_pack, d.w_pts, d.c_out,
        M, d.N, K, 0u, local_tile, smem, sS_u32);
  }
}

cudaError_t generic_marlin_w4a4_decode_multi_bf16(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const W4A4MultiProjDesc* projs,
    int n_projs,
    int M,
    int K,
    cudaStream_t stream) {
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  if (!a_fp4 || !a_sc || !projs || n_projs < 1 || n_projs > 4 ||
      M <= 0 || M > 16 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  MultiProjArgs args{};
  args.n_projs = n_projs;
  int total_tiles = 0;
  bool all_s6b = true;
  for (int i = 0; i < n_projs; ++i) {
    const auto& d = projs[i];
    if (!d.b_pack || !d.s_pack || !d.c_out || d.N <= 0 || (d.N % 64) != 0) {
      return cudaErrorInvalidValue;
    }
    args.p[i] = d;
    total_tiles += (d.N >> 6);
    args.tile_end[i] = total_tiles;
    if (d.s_base >= 0) {
      args.s_base4[i] = static_cast<uint32_t>(d.s_base & 0xFF) * 0x01010101u;
    } else {
      args.s_base4[i] = 0u;
      all_s6b = false;
    }
  }
  constexpr int STAGES = 4;
  const size_t sv = all_s6b ? 12ULL : 16ULL;
  const size_t smem = STAGES * (32ULL + 4ULL + 128ULL + sv) * sizeof(uint4);
  return launch_generic_pdl(
      generic_marlin_w4a4_decode_multi_kernel<STAGES>,
      dim3(total_tiles), dim3(128), smem, stream,
      a_fp4, a_sc, args, M, K);
}

template <bool G_S6B, bool G_W4A4, bool U_S6B, bool U_W4A4>
__global__ void __launch_bounds__(128)
generic_marlin_w4a4b_w4a16_gate_up_splitk_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ g_B_pack,
    const uint4* __restrict__ g_S_pack,
    const uint4* __restrict__ u_B_pack,
    const uint4* __restrict__ u_S_pack,
    float* __restrict__ g_part_out,
    float* __restrict__ u_part_out,
    const float* __restrict__ g_w_pts,
    const float* __restrict__ u_w_pts,
    __nv_bfloat16* __restrict__ mid_out,
    int32_t* __restrict__ tile_cnt,
    bool use_geglu,
    int M,
    int N,
    int K,
    uint32_t g_s_base4,
    uint32_t u_s_base4,
    uint8_t* __restrict__ out_fp4 = nullptr,
    uint8_t* __restrict__ out_sc = nullptr) {
  constexpr int STAGES = 2;
  constexpr int BN_WARPS = 4;
  constexpr int G_SV = G_S6B ? 3 : 4;
  constexpr int U_SV = U_S6B ? 3 : 4;
  constexpr int A_VEC_STG = (16 * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int GS_VEC_STG = BN_WARPS * G_SV;
  constexpr int US_VEC_STG = BN_WARPS * U_SV;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sBG = sA + STAGES * A_VEC_STG;
  uint4* sBU = sBG + STAGES * B_VEC_STG;
  uint4* sSG = sBU + STAGES * B_VEC_STG;
  uint4* sSU = sSG + STAGES * GS_VEC_STG;

  const int n_tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int k_tiles = K >> 6;
  const int kt_begin = (k_tiles * sk) / kSmallNSplitK;
  const int kt_end = (k_tiles * (sk + 1)) / kSmallNSplitK;
  const int n_chunks = N >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    __half* dstA = reinterpret_cast<__half*>(sA + st * A_VEC_STG);
    uint4* dstBG = sBG + st * B_VEC_STG;
    uint4* dstBU = sBU + st * B_VEC_STG;
    uint4* dstSG = sSG + st * GS_VEC_STG;
    uint4* dstSU = sSU + st * US_VEC_STG;
    int idx = threadIdx.x;
    int r_loc = idx >> 3;
    int c8 = idx & 7;
    int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
    if (r_loc < M) {
      uint4 raw = *reinterpret_cast<const uint4*>(
          A_bf16 + static_cast<size_t>(r_loc) * K + kt * 64 + (c8 << 3));
      const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
      __half2 hf[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(bf[j]);
        f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
        f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
        hf[j] = __float22half2_rn(f2);
      }
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = *reinterpret_cast<const uint4*>(hf);
    } else {
      *reinterpret_cast<uint4*>(dstA + swz_idx * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    int b_idx = warp_id * 32 + lane;
    size_t b_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    g_cp_async_16B_L2(dstBG + b_idx, g_B_pack + b_off + b_idx);
    g_cp_async_16B_L2(dstBU + b_idx, u_B_pack + b_off + b_idx);
    if (threadIdx.x < GS_VEC_STG) {
      size_t gs_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * G_SV;
      g_cp_async_16B_L2(dstSG + threadIdx.x, g_S_pack + gs_off + threadIdx.x);
    }
    if (threadIdx.x < US_VEC_STG) {
      size_t us_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * U_SV;
      g_cp_async_16B_L2(dstSU + threadIdx.x, u_S_pack + us_off + threadIdx.x);
    }
  };

  float g_acc[2][4] = {};
  float u_acc[2][4] = {};
  const int g4 = group << 2;
  const uint32_t sh = static_cast<uint32_t>(tid * 8);
  auto xpose_w4a4 = [&](uint32_t w) -> uint32_t {
    uint32_t b0 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 0) >> sh) & 0xFFu;
    uint32_t b1 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 1) >> sh) & 0xFFu;
    uint32_t b2 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 2) >> sh) & 0xFFu;
    uint32_t b3 = (__shfl_sync(0xFFFFFFFFu, w, g4 | 3) >> sh) & 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  };

  if (kt_begin < kt_end) {
    issue_stage(kt_begin, 0);
    g_cp_async_commit();
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      int cur_s = it & 1;
      issue_stage(kt_begin + it + 1, (it + 1) & 1);
      g_cp_async_commit();
      g_cp_async_wait<STAGES - 1>();
      __syncthreads();

      const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
      uint32_t a_f[4][4];
      int r0 = group, r1 = r0 + 8;
      int swz_x = (r0 & 7) << 3;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }

      // Gate branch
      {
        uint4 bv = (sBG + cur_s * B_VEC_STG)[warp_id * 32 + lane];
        uint32_t bw[4];
        if constexpr (G_W4A4) {
          bw[0] = xpose_w4a4(bv.x); bw[1] = xpose_w4a4(bv.y);
          bw[2] = xpose_w4a4(bv.z); bw[3] = xpose_w4a4(bv.w);
        } else {
          bw[0] = bv.x; bw[1] = bv.y; bw[2] = bv.z; bw[3] = bv.w;
        }
        const uint8_t* curS = reinterpret_cast<const uint8_t*>(sSG + cur_s * GS_VEC_STG);
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + warp_id * 64);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + warp_id * 12;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32 = G_S6B ? g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, g_s_base4)
                                  : sw[nt * 8 + group];
          uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
          uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
          uint32_t d0, d1, d2, d3;
          g_dequant_e2m1x8_div256_to_f16x2(bw[nt * 2 + 0], sh01, d0, d1, d2, d3);
          g_mma_f16_m16n8k16(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3], a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], d0, d1);
          g_mma_f16_m16n8k16(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3], a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], d2, d3);
          g_dequant_e2m1x8_div256_to_f16x2(bw[nt * 2 + 1], sh23, d0, d1, d2, d3);
          g_mma_f16_m16n8k16(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3], a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], d0, d1);
          g_mma_f16_m16n8k16(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3], a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], d2, d3);
        }
      }
      // Up branch
      {
        uint4 bv = (sBU + cur_s * B_VEC_STG)[warp_id * 32 + lane];
        uint32_t bw[4];
        if constexpr (U_W4A4) {
          bw[0] = xpose_w4a4(bv.x); bw[1] = xpose_w4a4(bv.y);
          bw[2] = xpose_w4a4(bv.z); bw[3] = xpose_w4a4(bv.w);
        } else {
          bw[0] = bv.x; bw[1] = bv.y; bw[2] = bv.z; bw[3] = bv.w;
        }
        const uint8_t* curS = reinterpret_cast<const uint8_t*>(sSU + cur_s * US_VEC_STG);
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + warp_id * 64);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + warp_id * 12;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32 = U_S6B ? g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, u_s_base4)
                                  : sw[nt * 8 + group];
          uint32_t sh01 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
          uint32_t sh23 = g_cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
          uint32_t d0, d1, d2, d3;
          g_dequant_e2m1x8_div256_to_f16x2(bw[nt * 2 + 0], sh01, d0, d1, d2, d3);
          g_mma_f16_m16n8k16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], a_f[0][0], a_f[0][1], a_f[0][2], a_f[0][3], d0, d1);
          g_mma_f16_m16n8k16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], a_f[1][0], a_f[1][1], a_f[1][2], a_f[1][3], d2, d3);
          g_dequant_e2m1x8_div256_to_f16x2(bw[nt * 2 + 1], sh23, d0, d1, d2, d3);
          g_mma_f16_m16n8k16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], a_f[2][0], a_f[2][1], a_f[2][2], a_f[2][3], d0, d1);
          g_mma_f16_m16n8k16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], a_f[3][0], a_f[3][1], a_f[3][2], a_f[3][3], d2, d3);
        }
      }
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  float* g_dst = g_part_out + static_cast<size_t>(sk) * M * N;
  float* u_dst = u_part_out + static_cast<size_t>(sk) * M * N;
  int r0 = group, r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < M) {
      *reinterpret_cast<float2*>(g_dst + r0 * N + col) = make_float2(g_acc[nt][0], g_acc[nt][1]);
      *reinterpret_cast<float2*>(u_dst + r0 * N + col) = make_float2(u_acc[nt][0], u_acc[nt][1]);
    }
    if (r1 < M) {
      *reinterpret_cast<float2*>(g_dst + r1 * N + col) = make_float2(g_acc[nt][2], g_acc[nt][3]);
      *reinterpret_cast<float2*>(u_dst + r1 * N + col) = make_float2(u_acc[nt][2], u_acc[nt][3]);
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[n_tile_idx], 1) + 1;
    s_is_last = (done == kSmallNSplitK) ? 1 : 0;
    if (s_is_last) tile_cnt[n_tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    const float g_sc = (g_w_pts ? g_w_pts[0] : 1.0f) * 256.0f;
    const float u_sc = (u_w_pts ? u_w_pts[0] : 1.0f) * 256.0f;
    const int total_p = M * 32;
    const int col_base = n_tile_idx * 64;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    const bool fuse_q = (out_fp4 != nullptr && out_sc != nullptr);
    float* s_mid = reinterpret_cast<float*>(smem);
    for (int idx = threadIdx.x; idx < total_p; idx += 128) {
      int r = idx >> 5;
      int c2 = (idx & 31) << 1;
      int off2 = (r * N + col_base + c2) >> 1;
      float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      const float2* gp2 = reinterpret_cast<const float2*>(g_part_out) + off2;
      const float2* up2 = reinterpret_cast<const float2*>(u_part_out) + off2;
      #pragma unroll
      for (int sk_i = 0; sk_i < kSmallNSplitK; ++sk_i) {
        float2 gv = g_ldcg_f32x2(gp2 + static_cast<size_t>(sk_i) * stride2);
        float2 uv = g_ldcg_f32x2(up2 + static_cast<size_t>(sk_i) * stride2);
        g0 += gv.x; g1 += gv.y;
        u0 += uv.x; u1 += uv.y;
      }
      float2 gb = __bfloat1622float2(__float22bfloat162_rn(make_float2(g0 * g_sc, g1 * g_sc)));
      float2 ub = __bfloat1622float2(__float22bfloat162_rn(make_float2(u0 * u_sc, u1 * u_sc)));
      float y0, y1;
      if (use_geglu) {
        y0 = gelu_tanh_f32(gb.x) * ub.x;
        y1 = gelu_tanh_f32(gb.y) * ub.y;
      } else {
        y0 = (gb.x / (1.0f + expf(-gb.x))) * ub.x;
        y1 = (gb.y / (1.0f + expf(-gb.y))) * ub.y;
      }
      __nv_bfloat162 yb = __floats2bfloat162_rn(y0, y1);
      if (fuse_q) {
        float2 yf = __bfloat1622float2(yb);
        s_mid[r * 64 + c2 + 0] = yf.x;
        s_mid[r * 64 + c2 + 1] = yf.y;
      } else {
        reinterpret_cast<__nv_bfloat162*>(mid_out)[off2] = yb;
      }
    }
    if (fuse_q) {
      __syncthreads();
      const int n_blk16 = N >> 4;
      const int blk_base = col_base >> 4;
      for (int idx = threadIdx.x; idx < M * 4; idx += 128) {
        const int r = idx >> 2;
        const int blk = idx & 3;
        float vals[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) vals[j] = s_mid[r * 64 + blk * 16 + j];
        uint8_t sc_u8;
        uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
        *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * (N >> 1) + ((blk_base + blk) << 3)) = pk;
        out_sc[static_cast<size_t>(r) * n_blk16 + blk_base + blk] = sc_u8;
      }
    }
  }
}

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
    int g_s_base,
    int u_s_base,
    uint8_t* out_fp4,
    uint8_t* out_sc) {
  const bool fuse_q = (out_fp4 != nullptr && out_sc != nullptr);
  if (!a_bf16 || !g_b_pack || !g_s_pack || !u_b_pack || !u_s_pack || (!mid_out && !fuse_q) ||
      M <= 0 || M > kSmallNMaxM || N <= 0 || N > kSmallNMaxN ||
      (N % 64) != 0 || K < 2048 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) {
    cudaError_t ie = init_generic_smalln_scratch(dev, stream);
    if (ie != cudaSuccess) return ie;
  }
  float* g_part = g_smalln_part[dev];
  float* u_part = g_part + static_cast<size_t>(kSmallNSplitK) * kSmallNMaxM * kSmallNMaxN;
  const bool gs6 = (g_s_base >= 0);
  const bool us6 = (u_s_base >= 0);
  const uint32_t gs4 = gs6 ? (static_cast<uint32_t>(g_s_base & 0xFF) * 0x01010101u) : 0u;
  const uint32_t us4 = us6 ? (static_cast<uint32_t>(u_s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool GS6, bool GW4, bool US6, bool UW4>() {
    constexpr size_t gsv = GS6 ? 12ULL : 16ULL;
    constexpr size_t usv = US6 ? 12ULL : 16ULL;
    size_t smem = 2ULL * (128ULL + 256ULL + gsv + usv) * sizeof(uint4);
    generic_marlin_w4a4b_w4a16_gate_up_splitk_kernel<GS6, GW4, US6, UW4>
        <<<dim3(N / 64, kSmallNSplitK), 128, smem, stream>>>(
            a_bf16, g_b_pack, g_s_pack, u_b_pack, u_s_pack,
            g_part, u_part, g_w_pts, u_w_pts, mid_out, g_smalln_cnt[dev] + 8,
            use_geglu, M, N, K, gs4, us4, fuse_q ? out_fp4 : nullptr, fuse_q ? out_sc : nullptr);
  };
  if (g_is_w4a4 && u_is_w4a4) {
    if (gs6 && us6) launch.template operator()<true, true, true, true>();
    else if (gs6) launch.template operator()<true, true, false, true>();
    else if (us6) launch.template operator()<false, true, true, true>();
    else launch.template operator()<false, true, false, true>();
  } else if (!g_is_w4a4 && !u_is_w4a4) {
    if (gs6 && us6) launch.template operator()<true, false, true, false>();
    else if (gs6) launch.template operator()<true, false, false, false>();
    else if (us6) launch.template operator()<false, false, true, false>();
    else launch.template operator()<false, false, false, false>();
  } else {
    // Mixed layout fallback (rare): dispatch general templated pair.
    if (g_is_w4a4) {
      if (gs6 && us6) launch.template operator()<true, true, true, false>();
      else if (gs6) launch.template operator()<true, true, false, false>();
      else if (us6) launch.template operator()<false, true, true, false>();
      else launch.template operator()<false, true, false, false>();
    } else {
      if (gs6 && us6) launch.template operator()<true, false, true, true>();
      else if (gs6) launch.template operator()<true, false, false, true>();
      else if (us6) launch.template operator()<false, false, true, true>();
      else launch.template operator()<false, false, false, true>();
    }
  }
  return cudaGetLastError();
}

// Sprint 6W.4b: Native sm_120a W4A4 (mxf4nvf4 m16n8k64) fused gate+up+act Split-K kernel
// with on-the-fly A_bf16 -> ldmatrix-swizzled NVFP4 quantization and optional NVFP4 output pack.
template <bool G_S6B, bool U_S6B, int SPLIT_K = 8, int BN_WARPS = 2>
__global__ void __launch_bounds__(BN_WARPS * 32)
generic_marlin_w4a4_gate_up_splitk_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ g_B_pack,
    const uint4* __restrict__ g_S_pack,
    const uint4* __restrict__ u_B_pack,
    const uint4* __restrict__ u_S_pack,
    float* __restrict__ g_part_out,
    float* __restrict__ u_part_out,
    const float* __restrict__ g_w_pts,
    const float* __restrict__ u_w_pts,
    __nv_bfloat16* __restrict__ mid_out,
    int32_t* __restrict__ tile_cnt,
    bool use_geglu,
    int M,
    int N,
    int K,
    uint32_t g_s_base4,
    uint32_t u_s_base4,
    uint8_t* __restrict__ out_fp4 = nullptr,
    uint8_t* __restrict__ out_sc = nullptr) {
  constexpr int STAGES = 2;
  constexpr int THREADS = BN_WARPS * 32;
  constexpr int TILE_N = BN_WARPS * 16;
  constexpr int G_SV = G_S6B ? 3 : 4;
  constexpr int U_SV = U_S6B ? 3 : 4;
  constexpr int A_VEC_STG = 32;   // 16 rows * 2 uint4 (64 FP4/row)
  constexpr int AS_VEC_STG = 4;   // 16 rows * 4 bytes
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int GS_VEC_STG = BN_WARPS * G_SV;
  constexpr int US_VEC_STG = BN_WARPS * U_SV;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * A_VEC_STG;
  uint4* sBG = sAS + STAGES * AS_VEC_STG;
  uint4* sBU = sBG + STAGES * B_VEC_STG;
  uint4* sSG = sBU + STAGES * B_VEC_STG;
  uint4* sSU = sSG + STAGES * GS_VEC_STG;
  __shared__ uint32_t sSG_u32[G_S6B ? (BN_WARPS * 16) : 1];
  __shared__ uint32_t sSU_u32[U_S6B ? (BN_WARPS * 16) : 1];

  const int n_tile_idx = blockIdx.x;
  const int sk = blockIdx.y;
  const int k_tiles = K >> 6;
  const int kt_begin = (k_tiles * sk) / SPLIT_K;
  const int kt_end = (k_tiles * (sk + 1)) / SPLIT_K;
  const int n_chunks = N >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  g_pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint2* dstA_u2 = reinterpret_cast<uint2*>(dstA);
    uint8_t* dstAS_u8 = reinterpret_cast<uint8_t*>(sAS + st * AS_VEC_STG);
    uint4* dstBG = sBG + st * B_VEC_STG;
    uint4* dstBU = sBU + st * B_VEC_STG;
    uint4* dstSG = sSG + st * GS_VEC_STG;
    uint4* dstSU = sSU + st * US_VEC_STG;

    // Issue weight/scale cp.async first to hide DRAM latency behind A quant.
    int b_idx = warp_id * 32 + lane;
    size_t b_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    g_cp_async_16B_L2(dstBG + b_idx, g_B_pack + b_off + b_idx);
    g_cp_async_16B_L2(dstBU + b_idx, u_B_pack + b_off + b_idx);
    if (threadIdx.x < GS_VEC_STG) {
      size_t gs_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * G_SV;
      g_cp_async_16B_L2(dstSG + threadIdx.x, g_S_pack + gs_off + threadIdx.x);
    }
    if (threadIdx.x < US_VEC_STG) {
      size_t us_off = (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * U_SV;
      g_cp_async_16B_L2(dstSU + threadIdx.x, u_S_pack + us_off + threadIdx.x);
    }

    // Quantize A_bf16[0..M-1, kt*64..kt*64+63] on-the-fly into swizzled NVFP4 smem.
    const int k0 = kt * 64;
    for (int p = threadIdx.x; p < 64; p += THREADS) {
      const int rl = p >> 2;        // 0..15
      const int blk = p & 3;        // 0..3
      const int h = blk >> 1;       // 0..1
      const int sub = blk & 1;      // 0..1
      const int swz_u4 = (rl << 1) | (h ^ ((rl >> 2) & 1));
      if (rl < M) {
        const __nv_bfloat16* xr = A_bf16 + static_cast<size_t>(rl) * K + k0 + (blk << 4);
        uint4 u0 = *reinterpret_cast<const uint4*>(xr + 0);
        uint4 u1 = *reinterpret_cast<const uint4*>(xr + 8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float vals[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f0 = __bfloat1622float2(b0[j]);
          float2 f1 = __bfloat1622float2(b1[j]);
          vals[2 * j + 0] = f0.x; vals[2 * j + 1] = f0.y;
          vals[8 + 2 * j + 0] = f1.x; vals[8 + 2 * j + 1] = f1.y;
        }
        uint8_t sc_u8;
        uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
        dstA_u2[swz_u4 * 2 + sub] = pk;
        dstAS_u8[rl * 4 + blk] = sc_u8;
      } else {
        dstA_u2[swz_u4 * 2 + sub] = make_uint2(0u, 0u);
        dstAS_u8[rl * 4 + blk] = 0u;
      }
    }
  };

  float g_acc[2][4] = {};
  float u_acc[2][4] = {};
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const int rn = lane & 7, ti = lane >> 3;
#endif
  if (kt_begin < kt_end) {
    issue_stage(kt_begin, 0);
    g_cp_async_commit();
    const int n_it = kt_end - kt_begin;
    for (int it = 0; it < n_it; ++it) {
      int cur_s = it & 1;
      issue_stage(kt_begin + it + 1, (it + 1) & 1);
      g_cp_async_commit();
      g_cp_async_wait<STAGES - 1>();
      __syncthreads();

      const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG);
      const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG);
      const uint4* cBG = sBG + cur_s * B_VEC_STG;
      const uint4* cBU = sBU + cur_s * B_VEC_STG;
      const uint32_t* cSG = reinterpret_cast<const uint32_t*>(sSG + cur_s * GS_VEC_STG);
      const uint32_t* cSU = reinterpret_cast<const uint32_t*>(sSU + cur_s * US_VEC_STG);
      if constexpr (G_S6B) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += THREADS) {
          sSG_u32[idx] = g_load_s6_word(cSG + (idx >> 2) * 3, idx & 3, g_s_base4);
        }
      }
      if constexpr (U_S6B) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += THREADS) {
          sSU_u32[idx] = g_load_s6_word(cSU + (idx >> 2) * 3, idx & 3, u_s_base4);
        }
      }
      if constexpr (G_S6B || U_S6B) __syncthreads();

      uint32_t af[4];
      int r0 = group, r1 = group + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(
          cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[0] = cA[r0 * 8 + (tid ^ swx)];
      af[1] = cA[r1 * 8 + (tid ^ swx)];
      af[2] = cA[r0 * 8 + ((tid + 4) ^ swx)];
      af[3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      uint32_t sfa = cAS[(tid & 1) ? r1 : r0];

      uint4 bgv = cBG[warp_id * 32 + lane];
      uint32_t sfg0 = G_S6B ? sSG_u32[warp_id * 16 + group] : cSG[warp_id * 16 + group];
      uint32_t sfg1 = G_S6B ? sSG_u32[warp_id * 16 + 8 + group] : cSG[warp_id * 16 + 8 + group];
      g_mma_nvfp4_m16n8k64(g_acc[0][0], g_acc[0][1], g_acc[0][2], g_acc[0][3], af[0], af[1], af[2], af[3], bgv.x, bgv.y, sfa, sfg0);
      g_mma_nvfp4_m16n8k64(g_acc[1][0], g_acc[1][1], g_acc[1][2], g_acc[1][3], af[0], af[1], af[2], af[3], bgv.z, bgv.w, sfa, sfg1);

      uint4 buv = cBU[warp_id * 32 + lane];
      uint32_t sfu0 = U_S6B ? sSU_u32[warp_id * 16 + group] : cSU[warp_id * 16 + group];
      uint32_t sfu1 = U_S6B ? sSU_u32[warp_id * 16 + 8 + group] : cSU[warp_id * 16 + 8 + group];
      g_mma_nvfp4_m16n8k64(u_acc[0][0], u_acc[0][1], u_acc[0][2], u_acc[0][3], af[0], af[1], af[2], af[3], buv.x, buv.y, sfa, sfu0);
      g_mma_nvfp4_m16n8k64(u_acc[1][0], u_acc[1][1], u_acc[1][2], u_acc[1][3], af[0], af[1], af[2], af[3], buv.z, buv.w, sfa, sfu1);
      __syncthreads();
    }
    g_cp_async_wait<0>();
  }

  float* g_dst = g_part_out + static_cast<size_t>(sk) * M * N;
  float* u_dst = u_part_out + static_cast<size_t>(sk) * M * N;
  int r0 = group, r1 = group + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int col = n_tile_idx * TILE_N + warp_id * 16 + nt * 8 + tid * 2;
    if (r0 < M) {
      *reinterpret_cast<float2*>(g_dst + r0 * N + col) = make_float2(g_acc[nt][0], g_acc[nt][1]);
      *reinterpret_cast<float2*>(u_dst + r0 * N + col) = make_float2(u_acc[nt][0], u_acc[nt][1]);
    }
    if (r1 < M) {
      *reinterpret_cast<float2*>(g_dst + r1 * N + col) = make_float2(g_acc[nt][2], g_acc[nt][3]);
      *reinterpret_cast<float2*>(u_dst + r1 * N + col) = make_float2(u_acc[nt][2], u_acc[nt][3]);
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int done = atomicAdd(&tile_cnt[n_tile_idx], 1) + 1;
    s_is_last = (done == SPLIT_K) ? 1 : 0;
    if (s_is_last) tile_cnt[n_tile_idx] = 0;
  }
  __syncthreads();
  if (s_is_last) {
    constexpr int HALF_TN = TILE_N >> 1;
    constexpr int HALF_TN_SHIFT = (BN_WARPS == 2) ? 4 : 5;
    constexpr int BLK16_PER_TILE = TILE_N >> 4;
    const float g_sc = g_w_pts ? g_w_pts[0] : 1.0f;
    const float u_sc = u_w_pts ? u_w_pts[0] : 1.0f;
    const int total_p = M * HALF_TN;
    const int col_base = n_tile_idx * TILE_N;
    const size_t stride2 = static_cast<size_t>(M * N) >> 1;
    const bool fuse_q = (out_fp4 != nullptr && out_sc != nullptr);
    float* s_mid = reinterpret_cast<float*>(smem);
    for (int idx = threadIdx.x; idx < total_p; idx += THREADS) {
      int r = idx >> HALF_TN_SHIFT;
      int c2 = (idx & (HALF_TN - 1)) << 1;
      int off2 = (r * N + col_base + c2) >> 1;
      float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      const float2* gp2 = reinterpret_cast<const float2*>(g_part_out) + off2;
      const float2* up2 = reinterpret_cast<const float2*>(u_part_out) + off2;
      #pragma unroll
      for (int sk_i = 0; sk_i < SPLIT_K; ++sk_i) {
        float2 gv = g_ldcg_f32x2(gp2 + static_cast<size_t>(sk_i) * stride2);
        float2 uv = g_ldcg_f32x2(up2 + static_cast<size_t>(sk_i) * stride2);
        g0 += gv.x; g1 += gv.y;
        u0 += uv.x; u1 += uv.y;
      }
      float2 gb = __bfloat1622float2(__float22bfloat162_rn(make_float2(g0 * g_sc, g1 * g_sc)));
      float2 ub = __bfloat1622float2(__float22bfloat162_rn(make_float2(u0 * u_sc, u1 * u_sc)));
      float y0, y1;
      if (use_geglu) {
        y0 = gelu_tanh_f32(gb.x) * ub.x;
        y1 = gelu_tanh_f32(gb.y) * ub.y;
      } else {
        y0 = (gb.x / (1.0f + expf(-gb.x))) * ub.x;
        y1 = (gb.y / (1.0f + expf(-gb.y))) * ub.y;
      }
      __nv_bfloat162 yb = __floats2bfloat162_rn(y0, y1);
      if (fuse_q) {
        float2 yf = __bfloat1622float2(yb);
        s_mid[r * TILE_N + c2 + 0] = yf.x;
        s_mid[r * TILE_N + c2 + 1] = yf.y;
      } else {
        reinterpret_cast<__nv_bfloat162*>(mid_out)[off2] = yb;
      }
    }
    if (fuse_q) {
      __syncthreads();
      const int n_blk16 = N >> 4;
      const int blk_base = col_base >> 4;
      const int total_b = M * BLK16_PER_TILE;
      for (int idx = threadIdx.x; idx < total_b; idx += THREADS) {
        const int r = idx / BLK16_PER_TILE;
        const int blk = idx - r * BLK16_PER_TILE;
        float vals[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) vals[j] = s_mid[r * TILE_N + blk * 16 + j];
        uint8_t sc_u8;
        uint2 pk = g_pack_f32x16_to_nvfp4(vals, sc_u8);
        *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * (N >> 1) + ((blk_base + blk) << 3)) = pk;
        out_sc[static_cast<size_t>(r) * n_blk16 + blk_base + blk] = sc_u8;
      }
    }
  }
  g_pdl_trigger();
}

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
    int g_s_base,
    int u_s_base,
    uint8_t* out_fp4,
    uint8_t* out_sc) {
  if (!g_is_sm120_device()) return cudaErrorNotSupported;
  const bool fuse_q = (out_fp4 != nullptr && out_sc != nullptr);
  if (!a_bf16 || !g_b_pack || !g_s_pack || !u_b_pack || !u_s_pack || (!mid_out && !fuse_q) ||
      M <= 0 || M > kSmallNMaxM || N <= 0 || N > kSmallNMaxN ||
      (N % 64) != 0 || K < 2048 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
  if (!g_smalln_part[dev] || !g_smalln_cnt[dev]) {
    cudaError_t ie = init_generic_smalln_scratch(dev, stream);
    if (ie != cudaSuccess) return ie;
  }
  static const int split_k = []() {
    const char* env = std::getenv("SMIDDY_SHARED_GU_SPLITK");
    if (!env || env[0] == '\0') return 4;
    int v = std::atoi(env);
    return (v == 8) ? 8 : 4;
  }();
  float* g_part = g_smalln_part[dev];
  float* u_part = g_part + static_cast<size_t>(kSmallNSplitK) * kSmallNMaxM * kSmallNMaxN;
  const bool gs6 = (g_s_base >= 0);
  const bool us6 = (u_s_base >= 0);
  const uint32_t gs4 = gs6 ? (static_cast<uint32_t>(g_s_base & 0xFF) * 0x01010101u) : 0u;
  const uint32_t us4 = us6 ? (static_cast<uint32_t>(u_s_base & 0xFF) * 0x01010101u) : 0u;
  auto launch = [&]<bool GS6, bool US6, int SK>() {
    constexpr int BNW = 2;
    constexpr size_t gsv = BNW * (GS6 ? 3ULL : 4ULL);
    constexpr size_t usv = BNW * (US6 ? 3ULL : 4ULL);
    size_t smem = 2ULL * (32ULL + 4ULL + 2ULL * BNW * 32ULL + gsv + usv) * sizeof(uint4);
    return launch_generic_pdl(
        generic_marlin_w4a4_gate_up_splitk_kernel<GS6, US6, SK, BNW>,
        dim3(N / (BNW * 16), SK), dim3(BNW * 32), smem, stream,
        a_bf16, g_b_pack, g_s_pack, u_b_pack, u_s_pack,
        g_part, u_part, g_w_pts, u_w_pts, mid_out, g_smalln_cnt[dev] + 8,
        use_geglu, M, N, K, gs4, us4, fuse_q ? out_fp4 : nullptr, fuse_q ? out_sc : nullptr);
  };
  if (split_k == 4) {
    if (gs6 && us6) return launch.template operator()<true, true, 4>();
    if (gs6) return launch.template operator()<true, false, 4>();
    if (us6) return launch.template operator()<false, true, 4>();
    return launch.template operator()<false, false, 4>();
  }
  if (gs6 && us6) return launch.template operator()<true, true, 8>();
  if (gs6) return launch.template operator()<true, false, 8>();
  if (us6) return launch.template operator()<false, true, 8>();
  return launch.template operator()<false, false, 8>();
}

__global__ void generic_moe_gpu_pack_verify_kernel(
    const int32_t* __restrict__ d_topk_ids,
    const int32_t* __restrict__ d_exp_to_slot_layer,
    int n_assign,
    int top_k,
    int layer_idx,
    int32_t* __restrict__ d_exp_row_ids,
    int32_t* __restrict__ d_exp_slot_ids,
    int32_t* __restrict__ d_tile_meta,
    int32_t* __restrict__ d_tile_exp_ids,
    int32_t* __restrict__ d_n_tiles,
    int32_t* __restrict__ d_miss_log,
    int32_t* __restrict__ d_miss_log_cnt,
    int miss_log_cap,
    int ep_begin,
    int ep_end) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint32_t s_keys[128];
  __shared__ int32_t s_grp_off[128];
  __shared__ int32_t s_grp_e[128];
  __shared__ int32_t w_sum[4];
  __shared__ int32_t w_sum2[4];
  __shared__ int32_t s_valid_cnt[4];
  __shared__ int32_t s_n_uniq;
  __shared__ int32_t s_n_valid;

  // Pack (local_expert_id << 8 | assign_idx) so bitonic sort groups by expert and keeps
  // original assignment order inside each expert group. Padding / out-of-EP slots sort last.
  uint32_t init_key = 0xFFFFFFFFu;
  if (tid < n_assign) {
    int eid = d_topk_ids[tid];
    if (ep_end <= 0 || (eid >= ep_begin && eid < ep_end)) {
      int le = (ep_end > 0) ? (eid - ep_begin) : eid;
      init_key = (static_cast<uint32_t>(le) << 8) | static_cast<uint32_t>(tid);
    }
  }
  s_keys[tid] = init_key;
  __syncthreads();

  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      int ixj = tid ^ j;
      if (ixj > tid) {
        uint32_t a = s_keys[tid];
        uint32_t b = s_keys[ixj];
        bool asc = ((tid & k) == 0);
        if ((asc && a > b) || (!asc && a < b)) {
          s_keys[tid] = b;
          s_keys[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  uint32_t key = s_keys[tid];
  uint32_t prev_key = (tid > 0) ? s_keys[tid - 1] : 0xFFFFFFFFu;
  const bool valid = (key != 0xFFFFFFFFu);
  int e_here = static_cast<int>(key >> 8);
  if (valid) {
    int a = static_cast<int>(key & 0xFFu);
    d_exp_row_ids[tid] = a / top_k;
    d_exp_slot_ids[tid] = a;
  }

  unsigned vmask = __ballot_sync(0xFFFFFFFFu, valid);
  if (lane == 31) s_valid_cnt[warp] = __popc(vmask);

  int is_start = (valid && (tid == 0 || e_here != static_cast<int>(prev_key >> 8))) ? 1 : 0;
  unsigned mask = __ballot_sync(0xFFFFFFFFu, is_start != 0);
  int prefix_in_warp = __popc(mask & ((1u << lane) - 1u));
  if (lane == 31) w_sum[warp] = __popc(mask);
  __syncthreads();

  int warp_off = 0;
  for (int w = 0; w < warp; ++w) warp_off += w_sum[w];
  if (is_start) {
    int g = warp_off + prefix_in_warp;
    s_grp_off[g] = tid;
    s_grp_e[g] = e_here;
  }
  if (tid == 0) {
    s_n_uniq = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
    s_n_valid = s_valid_cnt[0] + s_valid_cnt[1] + s_valid_cnt[2] + s_valid_cnt[3];
  }
  __syncthreads();

  int n_uniq = s_n_uniq;
  int n_valid = s_n_valid;
  int cnt = 0;
  int nt = 0;
  if (tid < n_uniq) {
    cnt = ((tid + 1 < n_uniq) ? s_grp_off[tid + 1] : n_valid) - s_grp_off[tid];
    nt = (cnt + 15) >> 4;
  }

  int val = nt;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int up = __shfl_up_sync(0xFFFFFFFFu, val, d);
    if (lane >= d) val += up;
  }
  if (lane == 31) w_sum2[warp] = val;
  __syncthreads();

  int t_warp_off = 0;
  for (int w = 0; w < warp; ++w) t_warp_off += w_sum2[w];
  int t0 = t_warp_off + val - nt;

  if (tid < n_uniq) {
    int off = s_grp_off[tid];
    int e = s_grp_e[tid];
    int cs = d_exp_to_slot_layer ? d_exp_to_slot_layer[e] : e;
    if (cs < 0 && d_miss_log != nullptr && d_miss_log_cnt != nullptr) {
      int li_pos = atomicAdd(d_miss_log_cnt, 1);
      if (li_pos < miss_log_cap) {
        d_miss_log[li_pos] = (layer_idx << 16) | (e & 0xFFFF);
      }
    }
    int meta_e = (cs >= 0) ? cs : (-1 - e);
    for (int p = 0; p < nt; ++p) {
      int p0 = p << 4;
      int tc = (cnt - p0 < 16) ? (cnt - p0) : 16;
      d_tile_meta[(t0 + p) * 3 + 0] = meta_e;
      d_tile_meta[(t0 + p) * 3 + 1] = off + p0;
      d_tile_meta[(t0 + p) * 3 + 2] = tc;
      d_tile_exp_ids[t0 + p] = e;
    }
  }
  if (tid == 0) {
    *d_n_tiles = w_sum2[0] + w_sum2[1] + w_sum2[2] + w_sum2[3];
  }
}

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
    int ep_begin,
    int ep_end) {
  if (!d_topk_ids || !d_exp_row_ids || !d_exp_slot_ids ||
      !d_tile_meta || !d_tile_exp_ids || !d_n_tiles ||
      n_assign <= 0 || n_assign > 128 || top_k <= 0) {
    return cudaErrorInvalidValue;
  }
  generic_moe_gpu_pack_verify_kernel<<<1, 128, 0, stream>>>(
      d_topk_ids, d_exp_to_slot_layer, n_assign, top_k, layer_idx,
      d_exp_row_ids, d_exp_slot_ids, d_tile_meta, d_tile_exp_ids, d_n_tiles,
      d_miss_log, d_miss_log_cnt, miss_log_cap, ep_begin, ep_end);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(128)
generic_moe_router_topk_pack_verify_kernel(
    const __nv_bfloat16* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int E,
    int top_k,
    bool norm_topk_prob,
    int32_t* __restrict__ d_exp_row_ids,
    int32_t* __restrict__ d_exp_slot_ids,
    int32_t* __restrict__ d_tile_meta,
    int32_t* __restrict__ d_tile_exp_ids,
    int32_t* __restrict__ d_n_tiles,
    int32_t* __restrict__ host_topk_ids,
    float* __restrict__ host_topk_weights,
    int ep_begin,
    int ep_end) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint32_t s_keys[128];
  __shared__ int32_t s_grp_off[128];
  __shared__ int32_t s_grp_e[128];
  __shared__ int32_t w_sum[4];
  __shared__ int32_t w_sum2[4];
  __shared__ int32_t s_valid_cnt[4];
  __shared__ int32_t s_n_uniq;
  __shared__ int32_t s_n_valid;

  s_keys[tid] = 0xFFFFFFFFu;
  __syncthreads();

  // Phase 1: Exact warp-per-row softmax + top-K (matches generic_moe_router_topk_warp_bf16_kernel).
  const int n_per_lane = E >> 5;
  const int base_e = lane * n_per_lane;
  for (int m = warp; m < M; m += 4) {
    const __nv_bfloat16* row = router_logits + static_cast<size_t>(m) * E;
    float vals[8];
    float local_max = -INFINITY;
    if (n_per_lane == 8) {
      uint4 u = *reinterpret_cast<const uint4*>(row + base_e);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        vals[2 * j + 0] = f.x;
        vals[2 * j + 1] = f.y;
        local_max = fmaxf(local_max, fmaxf(f.x, f.y));
      }
    } else {
      for (int i = 0; i < n_per_lane; ++i) {
        float v = __bfloat162float(row[base_e + i]);
        vals[i] = v;
        local_max = fmaxf(local_max, v);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }

    float local_sum = 0.0f;
    for (int i = 0; i < n_per_lane; ++i) {
      float p = expf(vals[i] - local_max);
      vals[i] = p;
      local_sum += p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
    for (int i = 0; i < n_per_lane; ++i) vals[i] *= inv_sum;

    int p_ids[16];
    float p_ws[16];
    float k_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float best_v = -2.0f;
      int best_i = E;
      for (int i = 0; i < n_per_lane; ++i) {
        float v = vals[i];
        int e = base_e + i;
        if (v > best_v || (v == best_v && e < best_i)) {
          best_v = v;
          best_i = e;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (best_i >= base_e && best_i < base_e + n_per_lane) {
        vals[best_i - base_e] = -1.0f;
      }
      if (lane == 0) {
        int picked = (best_v >= 0.0f) ? best_i : 0;
        float picked_w = (best_v >= 0.0f) ? best_v : 0.0f;
        p_ids[k] = picked;
        p_ws[k] = picked_w;
        k_sum += picked_w;
      }
    }
    if (lane == 0) {
      int32_t* out_id = topk_ids + static_cast<size_t>(m) * top_k;
      float* out_w = topk_weights + static_cast<size_t>(m) * top_k;
      int32_t* hout_id = host_topk_ids ? (host_topk_ids + static_cast<size_t>(m) * top_k) : nullptr;
      float* hout_w = host_topk_weights ? (host_topk_weights + static_cast<size_t>(m) * top_k) : nullptr;
      float inv_k = (norm_topk_prob && k_sum > 0.0f) ? (1.0f / k_sum) : 1.0f;
      for (int k = 0; k < top_k; ++k) {
        int32_t id = p_ids[k];
        float ww = p_ws[k] * inv_k;
        out_id[k] = id;
        out_w[k] = ww;
        if (hout_id) hout_id[k] = id;
        if (hout_w) hout_w[k] = ww;
        int a = m * top_k + k;
        if (ep_end <= 0 || (id >= ep_begin && id < ep_end)) {
          int le = (ep_end > 0) ? (id - ep_begin) : id;
          s_keys[a] = (static_cast<uint32_t>(le) << 8) | static_cast<uint32_t>(a);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2: Exact 128-thread bitonic sort + warp-ballot scan (matches generic_moe_gpu_pack_verify_kernel).
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      int ixj = tid ^ j;
      if (ixj > tid) {
        uint32_t a = s_keys[tid];
        uint32_t b = s_keys[ixj];
        bool asc = ((tid & k) == 0);
        if ((asc && a > b) || (!asc && a < b)) {
          s_keys[tid] = b;
          s_keys[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  uint32_t key = s_keys[tid];
  uint32_t prev_key = (tid > 0) ? s_keys[tid - 1] : 0xFFFFFFFFu;
  const bool valid = (key != 0xFFFFFFFFu);
  int e_here = static_cast<int>(key >> 8);
  if (valid) {
    int a = static_cast<int>(key & 0xFFu);
    d_exp_row_ids[tid] = a / top_k;
    d_exp_slot_ids[tid] = a;
  }

  unsigned vmask = __ballot_sync(0xFFFFFFFFu, valid);
  if (lane == 31) s_valid_cnt[warp] = __popc(vmask);

  int is_start = (valid && (tid == 0 || e_here != static_cast<int>(prev_key >> 8))) ? 1 : 0;
  unsigned mask = __ballot_sync(0xFFFFFFFFu, is_start != 0);
  int prefix_in_warp = __popc(mask & ((1u << lane) - 1u));
  if (lane == 31) w_sum[warp] = __popc(mask);
  __syncthreads();

  int warp_off = 0;
  for (int w = 0; w < warp; ++w) warp_off += w_sum[w];
  if (is_start) {
    int g = warp_off + prefix_in_warp;
    s_grp_off[g] = tid;
    s_grp_e[g] = e_here;
  }
  if (tid == 0) {
    s_n_uniq = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
    s_n_valid = s_valid_cnt[0] + s_valid_cnt[1] + s_valid_cnt[2] + s_valid_cnt[3];
  }
  __syncthreads();

  int n_uniq = s_n_uniq;
  int n_valid = s_n_valid;
  int cnt = 0;
  int nt = 0;
  if (tid < n_uniq) {
    cnt = ((tid + 1 < n_uniq) ? s_grp_off[tid + 1] : n_valid) - s_grp_off[tid];
    nt = (cnt + 15) >> 4;
  }

  int val = nt;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int up = __shfl_up_sync(0xFFFFFFFFu, val, d);
    if (lane >= d) val += up;
  }
  if (lane == 31) w_sum2[warp] = val;
  __syncthreads();

  int t_warp_off = 0;
  for (int w = 0; w < warp; ++w) t_warp_off += w_sum2[w];
  int t0 = t_warp_off + val - nt;

  if (tid < n_uniq) {
    int off = s_grp_off[tid];
    int e = s_grp_e[tid];
    for (int p = 0; p < nt; ++p) {
      int p0 = p << 4;
      int tc = (cnt - p0 < 16) ? (cnt - p0) : 16;
      d_tile_meta[(t0 + p) * 3 + 0] = e;
      d_tile_meta[(t0 + p) * 3 + 1] = off + p0;
      d_tile_meta[(t0 + p) * 3 + 2] = tc;
      d_tile_exp_ids[t0 + p] = e;
    }
  }
  if (tid == 0) {
    *d_n_tiles = w_sum2[0] + w_sum2[1] + w_sum2[2] + w_sum2[3];
  }
}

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
    int32_t* host_topk_ids,
    float* host_topk_weights,
    int ep_begin,
    int ep_end) {
  const int min_m = (ep_end > 0) ? 1 : 2;
  if (!router_logits || !topk_ids || !topk_weights ||
      !d_exp_row_ids || !d_exp_slot_ids || !d_tile_meta || !d_tile_exp_ids || !d_n_tiles ||
      M < min_m || M > 8 || E <= 0 || E > 256 || (E & 31) != 0 ||
      top_k <= 0 || top_k > 16 || M * top_k > 128) {
    return cudaErrorInvalidValue;
  }
  generic_moe_router_topk_pack_verify_kernel<<<1, 128, 0, stream>>>(
      router_logits, topk_ids, topk_weights, M, E, top_k, norm_topk_prob,
      d_exp_row_ids, d_exp_slot_ids, d_tile_meta, d_tile_exp_ids, d_n_tiles,
      host_topk_ids, host_topk_weights, ep_begin, ep_end);
  return cudaGetLastError();
}

__device__ __forceinline__ void tp2_st_rel_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t tp2_ld_acq_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__global__ void __launch_bounds__(256)
generic_tp2_allreduce_bf16_kernel(
    __nv_bfloat16* __restrict__ in_out,
    int64_t n_elems,
    int64_t per_cta_cap,
    int n_ctas,
    __nv_bfloat16* __restrict__ my_buf0,
    __nv_bfloat16* __restrict__ my_buf1,
    const __nv_bfloat16* __restrict__ peer_buf0,
    const __nv_bfloat16* __restrict__ peer_buf1,
    uint32_t* __restrict__ my_ready_flag,
    const uint32_t* __restrict__ peer_ready_flag,
    uint32_t* __restrict__ my_done_flag,
    const uint32_t* __restrict__ peer_done_flag,
    uint32_t* __restrict__ d_seq) {
  __shared__ uint32_t sh_s;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  uint32_t* my_rf = my_ready_flag + b * 32;
  const uint32_t* peer_rf = peer_ready_flag + b * 32;
  uint32_t* my_df = my_done_flag + b * 32;
  const uint32_t* peer_df = peer_done_flag + b * 32;
  uint32_t* seq_p = d_seq + b;
  constexpr int64_t kMaxWaitCycles = 8000000000LL;
  if (tid == 0) {
    uint32_t s = (*seq_p) + 1u;
    *seq_p = s;
    if (s > 2u) {
      int64_t t0 = clock64();
      while (tp2_ld_acq_sys_u32(peer_df) < s - 2u) {
        if (clock64() - t0 > kMaxWaitCycles) {
          printf("[tp2_ar TIMEOUT done] b=%d s=%u my_r=%u peer_r=%u my_d=%u peer_d=%u n=%lld\n",
                 b, s, *my_rf, *peer_rf, *my_df, *peer_df, (long long)n_elems);
          break;
        }
      }
    }
    sh_s = s;
  }
  __syncthreads();
  const uint32_t s = sh_s;
  const int slot = static_cast<int>(s & 1u);
  const int64_t blk_elems = (((n_elems + n_ctas - 1) / n_ctas) + 7LL) & ~7LL;
  const int64_t e0 = min(n_elems, int64_t(b) * blk_elems);
  const int64_t e1 = min(n_elems, e0 + blk_elems);
  const int64_t cnt = e1 - e0;
  __nv_bfloat16* io_b = in_out + e0;
  __nv_bfloat16* my_b = (slot ? my_buf1 : my_buf0) + int64_t(b) * per_cta_cap;
  const __nv_bfloat16* peer_b = (slot ? peer_buf1 : peer_buf0) + int64_t(b) * per_cta_cap;

  const bool al16 = (cnt > 0) && (((reinterpret_cast<uintptr_t>(io_b) |
                                    reinterpret_cast<uintptr_t>(my_b) |
                                    reinterpret_cast<uintptr_t>(peer_b)) & 15u) == 0);
  if (cnt > 0) {
    if (al16) {
      const int64_t n8 = cnt >> 3;
      const uint4* src4 = reinterpret_cast<const uint4*>(io_b);
      uint4* dst4 = reinterpret_cast<uint4*>(my_b);
      for (int64_t i = tid; i < n8; i += 256) {
        dst4[i] = src4[i];
      }
      for (int64_t i = (n8 << 3) + tid; i < cnt; i += 256) {
        my_b[i] = io_b[i];
      }
    } else {
      for (int64_t i = tid; i < cnt; i += 256) {
        my_b[i] = io_b[i];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    tp2_st_rel_sys_u32(my_rf, s);
    int64_t t0 = clock64();
    while (tp2_ld_acq_sys_u32(peer_rf) < s) {
      if (clock64() - t0 > kMaxWaitCycles) {
        printf("[tp2_ar TIMEOUT ready] b=%d s=%u my_r=%u peer_r=%u my_d=%u peer_d=%u n=%lld\n",
               b, s, *my_rf, *peer_rf, *my_df, *peer_df, (long long)n_elems);
        break;
      }
    }
  }
  __syncthreads();

  if (cnt > 0) {
    if (al16) {
      const int64_t n8 = cnt >> 3;
      uint4* io4 = reinterpret_cast<uint4*>(io_b);
      const uint4* pb4 = reinterpret_cast<const uint4*>(peer_b);
      for (int64_t i = tid; i < n8; i += 256) {
        uint4 va = io4[i];
        uint4 vb = pb4[i];
        uint4 vo;
        const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 fa = __bfloat1622float2(ba[j]);
          float2 fb = __bfloat1622float2(bb[j]);
          bo[j] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        io4[i] = vo;
      }
      for (int64_t i = (n8 << 3) + tid; i < cnt; i += 256) {
        io_b[i] = __float2bfloat16_rn(__bfloat162float(io_b[i]) + __bfloat162float(peer_b[i]));
      }
    } else {
      for (int64_t i = tid; i < cnt; i += 256) {
        io_b[i] = __float2bfloat16_rn(__bfloat162float(io_b[i]) + __bfloat162float(peer_b[i]));
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    tp2_st_rel_sys_u32(my_df, s);
  }
}

cudaError_t generic_tp2_allreduce_bf16(
    __nv_bfloat16* in_out,
    int64_t n_elems,
    const Tp2AllReduceDesc& desc,
    cudaStream_t stream) {
  if (!in_out || n_elems <= 0 || desc.max_elems == 0 ||
      !desc.my_buf[0] || !desc.my_buf[1] || !desc.peer_buf[0] || !desc.peer_buf[1] ||
      !desc.my_ready_flag || !desc.peer_ready_flag ||
      !desc.my_done_flag || !desc.peer_done_flag || !desc.d_seq) {
    return cudaErrorInvalidValue;
  }
  int n_ctas = (desc.n_ctas >= 1 && desc.n_ctas <= 32) ? desc.n_ctas : 1;
  int64_t per_cta_cap = (static_cast<int64_t>(desc.max_elems) / n_ctas) & ~7LL;
  if (per_cta_cap <= 0) {
    n_ctas = 1;
    per_cta_cap = static_cast<int64_t>(desc.max_elems);
  }
  const int64_t chunk = per_cta_cap * n_ctas;
  for (int64_t off = 0; off < n_elems; off += chunk) {
    int64_t cur = (n_elems - off < chunk) ? (n_elems - off) : chunk;
    generic_tp2_allreduce_bf16_kernel<<<n_ctas, 256, 0, stream>>>(
        in_out + off, cur, per_cta_cap, n_ctas,
        desc.my_buf[0], desc.my_buf[1], desc.peer_buf[0], desc.peer_buf[1],
        desc.my_ready_flag, desc.peer_ready_flag,
        desc.my_done_flag, desc.peer_done_flag, desc.d_seq);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
  }
  return cudaSuccess;
}

__device__ __forceinline__ uint16_t g_cvt_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t packed;
  asm volatile(
      "{\n.reg .b16 r;\ncvt.rn.satfinite.e4m3x2.f32 r, %2, %1;\ncvt.u32.u16 %0, r;\n}\n"
      : "=r"(packed)
      : "f"(a), "f"(b));
  return static_cast<uint16_t>(packed);
#else
  __nv_fp8_e4m3 fa(fminf(fmaxf(a, -kFp8E4M3Max), kFp8E4M3Max));
  __nv_fp8_e4m3 fb(fminf(fmaxf(b, -kFp8E4M3Max), kFp8E4M3Max));
  return static_cast<uint16_t>(fa.__x) | (static_cast<uint16_t>(fb.__x) << 8);
#endif
}

__global__ void __launch_bounds__(256)
generic_quant_bf16_to_fp8_e4m3_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int K) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const __nv_bfloat16* row = x + static_cast<size_t>(m) * K;
  __nv_fp8_e4m3* dst = out_fp8 + static_cast<size_t>(m) * K;

  float amax = 0.0f;
  for (int col = tid * 8; col < K; col += 256 * 8) {
    uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[wid] = amax;
  __syncthreads();
  float row_max = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, s_max[w]);
  const float sc = (row_max > 0.0f) ? (row_max * (1.0f / kFp8E4M3Max)) : 1.0f;
  const float inv_sc = (row_max > 0.0f) ? (kFp8E4M3Max / row_max) : 0.0f;
  if (tid == 0) out_sc[m] = sc;

  for (int col = tid * 8; col < K; col += 256 * 8) {
    uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    uint16_t pk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      pk[i] = g_cvt_f32x2_to_e4m3x2(f.x * inv_sc, f.y * inv_sc);
    }
    *reinterpret_cast<uint2*>(dst + col) = *reinterpret_cast<const uint2*>(pk);
  }
}

cudaError_t generic_quant_bf16_to_fp8_e4m3(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
  if (!x || !out_fp8 || !out_sc || M <= 0 || K <= 0 || (K & 7) != 0) {
    return cudaErrorInvalidValue;
  }
  generic_quant_bf16_to_fp8_e4m3_kernel<<<M, 256, 0, stream>>>(x, out_fp8, out_sc, K);
  return cudaGetLastError();
}

// ============================================================================
// v3.3: GPU Fused Logit Softcap + Repetition/Presence Penalty + Top-64 Kernel
// ============================================================================
__global__ void __launch_bounds__(256)
generic_logits_topk64_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    float logit_softcap,
    const uint32_t* __restrict__ d_rep_bits,
    const uint32_t* __restrict__ d_pres_bits,
    float rep_penalty,
    float pres_penalty,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;

  const bool do_softcap = (logit_softcap > 0.0f);
  const float inv_softcap = do_softcap ? (1.0f / logit_softcap) : 0.0f;
  const bool do_rep = (d_rep_bits != nullptr && rep_penalty > 0.0f && fabsf(rep_penalty - 1.0f) > 1e-6f);
  const float inv_rep = do_rep ? (1.0f / rep_penalty) : 1.0f;
  const bool do_pres = (d_pres_bits != nullptr && fabsf(pres_penalty) > 1e-6f);

  // Each of 256 threads keeps its local top-8 (val, id) -> 2048 candidates in shared memory.
  constexpr int kLocalK = 8;
  float lv[kLocalK];
  int32_t li[kLocalK];
  #pragma unroll
  for (int i = 0; i < kLocalK; ++i) {
    lv[i] = -1e30f;
    li[i] = -1;
  }
  float min_v = -1e30f;
  int min_idx = 0;

  auto consider = [&](int32_t id, float val) {
    if (val > min_v || (val == min_v && id < li[min_idx])) {
      lv[min_idx] = val;
      li[min_idx] = id;
      float nv = lv[0];
      int ni = 0;
      #pragma unroll
      for (int i = 1; i < kLocalK; ++i) {
        if (lv[i] < nv || (lv[i] == nv && li[i] > li[ni])) {
          nv = lv[i];
          ni = i;
        }
      }
      min_v = nv;
      min_idx = ni;
    }
  };

  auto transform = [&](int32_t id, float f) -> float {
    if (!isfinite(f)) return -1e30f;
    if (do_softcap) f = logit_softcap * tanhf(f * inv_softcap);
    if (do_rep) {
      if ((d_rep_bits[id >> 5] >> (id & 31)) & 1u) {
        f = (f > 0.0f) ? (f * inv_rep) : (f * rep_penalty);
      }
    }
    if (do_pres) {
      if ((d_pres_bits[id >> 5] >> (id & 31)) & 1u) {
        f -= pres_penalty;
      }
    }
    return f;
  };

  // Vectorized uint4 scan over 8-element aligned prefix.
  const int v_vec = V & ~7;
  for (int col = tid * 8; col < v_vec; col += 256 * 8) {
    uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f2 = __bfloat1622float2(b2[i]);
      int32_t id0 = col + i * 2;
      consider(id0, transform(id0, f2.x));
      consider(id0 + 1, transform(id0 + 1, f2.y));
    }
  }
  for (int col = v_vec + tid; col < V; col += 256) {
    consider(col, transform(col, __bfloat162float(row[col])));
  }

  __shared__ float s_vals[256 * kLocalK];
  __shared__ int32_t s_ids[256 * kLocalK];
  #pragma unroll
  for (int i = 0; i < kLocalK; ++i) {
    s_vals[tid * kLocalK + i] = lv[i];
    s_ids[tid * kLocalK + i] = li[i];
  }
  __syncthreads();

  __shared__ float w_val[8];
  __shared__ int32_t w_id[8];
  __shared__ int32_t w_slot[8];

  float* row_ov = out_vals + static_cast<size_t>(m) * 64;
  int32_t* row_oi = out_ids + static_cast<size_t>(m) * 64;

  const int total_cand = 256 * kLocalK;
  for (int k = 0; k < 64; ++k) {
    float best_v = -1e30f;
    int32_t best_i = 0x7FFFFFFF;
    int32_t best_s = -1;
    for (int s = tid; s < total_cand; s += 256) {
      float cv = s_vals[s];
      int32_t ci = s_ids[s];
      if (ci >= 0 && (cv > best_v || (cv == best_v && ci < best_i))) {
        best_v = cv;
        best_i = ci;
        best_s = s;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
      int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
      int32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
      if (os >= 0 && (best_s < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
        best_v = ov;
        best_i = oi;
        best_s = os;
      }
    }
    if (lane == 0) {
      w_val[wid] = best_v;
      w_id[wid] = best_i;
      w_slot[wid] = best_s;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f;
      int32_t fi = -1;
      int32_t fs = -1;
      for (int w = 0; w < 8; ++w) {
        if (w_slot[w] >= 0 && (fs < 0 || w_val[w] > fv || (w_val[w] == fv && w_id[w] < fi))) {
          fv = w_val[w];
          fi = w_id[w];
          fs = w_slot[w];
        }
      }
      row_ov[k] = fv;
      row_oi[k] = fi;
      if (fs >= 0) {
        s_vals[fs] = -1e30f;
        s_ids[fs] = -1;
      }
    }
    __syncthreads();
  }
}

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
    cudaStream_t stream) {
  if (!logits || !d_out_vals || !d_out_ids || M <= 0 || V <= 0) {
    return cudaErrorInvalidValue;
  }
  generic_logits_topk64_bf16_kernel<<<M, 256, 0, stream>>>(
      logits, V, logit_softcap, d_rep_bits, d_pres_bits, rep_penalty, pres_penalty,
      d_out_vals, d_out_ids);
  return cudaGetLastError();
}

// ============================================================================
// v3.3: INT8 per-head-token KV RMSNorm + RoPE + quant write for DFlash drafter
// ============================================================================
__global__ void generic_kv_norm_rope_write_i8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_bf16,
    const float* __restrict__ inv_freq,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int Hkv,
    int D,
    int start_pos_val,
    int cache_cap,
    bool ring_mode,
    float eps,
    const int32_t* __restrict__ d_pos_opt) {
  const int m = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int half_d = D >> 1;
  const int pos = (d_pos_opt ? *d_pos_opt : start_pos_val) + m;
  const int slot = ring_mode ? (pos % cache_cap) : pos;
  const size_t src_off = (static_cast<size_t>(m) * Hkv + h) * D;
  const size_t dst_sc = static_cast<size_t>(slot) * Hkv + h;
  const size_t dst_off = dst_sc * D;

  extern __shared__ float dflash_i8_smem[];
  float* s_k = dflash_i8_smem;          // [D]
  float* s_v = dflash_i8_smem + D;      // [D]

  float sum_sq = 0.0f;
  float v_amax = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    float kf = __bfloat162float(k_in[src_off + d]);
    float vf = __bfloat162float(v_in[src_off + d]);
    s_k[d] = kf;
    s_v[d] = vf;
    sum_sq += kf * kf;
    v_amax = fmaxf(v_amax, fabsf(vf));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
  }
  __shared__ float s_rms_w[8];
  __shared__ float s_vmax_w[8];
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) {
    s_rms_w[wid] = sum_sq;
    s_vmax_w[wid] = v_amax;
  }
  __syncthreads();
  float tot_sq = 0.0f;
  float max_v = 0.0f;
  for (int w = 0; w < nwarps; ++w) {
    tot_sq += s_rms_w[w];
    max_v = fmaxf(max_v, s_vmax_w[w]);
  }
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(D) + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    float w = k_norm_bf16 ? __bfloat162float(k_norm_bf16[d]) : 1.0f;
    s_k[d] = s_k[d] * inv_rms * w;
  }
  __syncthreads();

  float k_amax = 0.0f;
  for (int i = tid; i < half_d; i += blockDim.x) {
    float ang = static_cast<float>(pos) * inv_freq[i];
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float k0 = s_k[i];
    float k1 = s_k[i + half_d];
    float r0 = k0 * cs - k1 * sn;
    float r1 = k1 * cs + k0 * sn;
    s_k[i] = r0;
    s_k[i + half_d] = r1;
    k_amax = fmaxf(k_amax, fmaxf(fabsf(r0), fabsf(r1)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
  }
  if (lane == 0) s_rms_w[wid] = k_amax;
  __syncthreads();
  float max_k = 0.0f;
  for (int w = 0; w < nwarps; ++w) max_k = fmaxf(max_k, s_rms_w[w]);

  const float ks = (max_k > 0.0f) ? (max_k / 127.0f) : 1.0f;
  const float inv_ks = (max_k > 0.0f) ? (127.0f / max_k) : 0.0f;
  const float vs = (max_v > 0.0f) ? (max_v / 127.0f) : 1.0f;
  const float inv_vs = (max_v > 0.0f) ? (127.0f / max_v) : 0.0f;
  if (tid == 0) {
    k_scale[dst_sc] = ks;
    v_scale[dst_sc] = vs;
  }
  for (int d = tid; d < D; d += blockDim.x) {
    int qk = __float2int_rn(fminf(fmaxf(s_k[d] * inv_ks, -127.0f), 127.0f));
    int qv = __float2int_rn(fminf(fmaxf(s_v[d] * inv_vs, -127.0f), 127.0f));
    k_cache_i8[dst_off + d] = static_cast<int8_t>(qk);
    v_cache_i8[dst_off + d] = static_cast<int8_t>(qv);
  }
}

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
    const int32_t* d_pos_opt) {
  if (!k_in || !v_in || !inv_freq || !k_cache_i8 || !v_cache_i8 || !k_scale || !v_scale ||
      M <= 0 || Hkv <= 0 || D <= 0) {
    return cudaErrorInvalidValue;
  }
  int threads = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
  dim3 grid(M, Hkv);
  size_t smem = static_cast<size_t>(2 * D) * sizeof(float);
  generic_kv_norm_rope_write_i8_kernel<<<grid, threads, smem, stream>>>(
      k_in, v_in, k_norm_bf16, inv_freq, k_cache_i8, v_cache_i8, k_scale, v_scale,
      Hkv, D, start_pos, cache_cap, ring_mode, eps, d_pos_opt);
  return cudaGetLastError();
}

// ============================================================================
// v3.3: INT8 per-head-token DFlash SDPA (halves full-attention drafter KV VRAM)
// ============================================================================
template <int VEC_PER_THREAD>
__global__ void generic_dflash_sdpa_i8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int blk,
    int Hq,
    int Hkv,
    int D,
    int kv_len_val,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    const int32_t* __restrict__ d_kv_len_opt) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int kv_len = d_kv_len_opt ? *d_kv_len_opt : kv_len_val;
  const int gqa = Hq / Hkv;
  const int hkv = h / gqa;
  const int kv_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
  const int n_ctx = kv_len - kv_start;
  const int n_noise = block_causal ? (b + 1) : blk;
  const int total_k = n_ctx + n_noise;
  const __nv_bfloat16* q_row = q + (static_cast<size_t>(b) * Hq + h) * D;

  float q_reg[VEC_PER_THREAD];
  float acc[VEC_PER_THREAD];
  #pragma unroll
  for (int i = 0; i < VEC_PER_THREAD; ++i) {
    int d = tid + i * 32;
    q_reg[i] = (d < D) ? (__bfloat162float(q_row[d]) * scale) : 0.0f;
    acc[i] = 0.0f;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  for (int j = 0; j < total_k; ++j) {
    float dot = 0.0f;
    if (j < n_ctx) {
      int p = kv_start + j;
      int slot = ring_mode ? (p % cache_cap) : p;
      const size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
      const float ks = k_scale[sc_idx];
      const int8_t* k_row = k_cache_i8 + sc_idx * D;
      #pragma unroll
      for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int d = tid + i * 32;
        if (d < D) dot += q_reg[i] * (static_cast<float>(k_row[d]) * ks);
      }
    } else {
      int nb = j - n_ctx;
      const __nv_bfloat16* k_row = k_noise + (static_cast<size_t>(nb) * Hkv + hkv) * D;
      #pragma unroll
      for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int d = tid + i * 32;
        if (d < D) dot += q_reg[i] * __bfloat162float(k_row[d]);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p_w = expf(dot - m_new);
    l_i = l_i * alpha + p_w;
    m_i = m_new;
    if (j < n_ctx) {
      int p = kv_start + j;
      int slot = ring_mode ? (p % cache_cap) : p;
      const size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
      const float vs = v_scale[sc_idx];
      const int8_t* v_row = v_cache_i8 + sc_idx * D;
      #pragma unroll
      for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int d = tid + i * 32;
        float vv = (d < D) ? (static_cast<float>(v_row[d]) * vs) : 0.0f;
        acc[i] = acc[i] * alpha + p_w * vv;
      }
    } else {
      int nb = j - n_ctx;
      const __nv_bfloat16* v_row = v_noise + (static_cast<size_t>(nb) * Hkv + hkv) * D;
      #pragma unroll
      for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int d = tid + i * 32;
        float vv = (d < D) ? __bfloat162float(v_row[d]) : 0.0f;
        acc[i] = acc[i] * alpha + p_w * vv;
      }
    }
  }
  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_row = out + (static_cast<size_t>(b) * Hq + h) * D;
  #pragma unroll
  for (int i = 0; i < VEC_PER_THREAD; ++i) {
    int d = tid + i * 32;
    if (d < D) o_row[d] = __float2bfloat16_rn(acc[i] * inv_l);
  }
}

template <int VEC_PAIRS>
__global__ void generic_dflash_sdpa_gqa_i8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int ctx_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = VEC_PAIRS * 64;
  constexpr int E = 2 * VEC_PAIRS;
  constexpr int TILE_K = 16;
  constexpr int VEC8_PER_ROW = D / 8;

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[TILE_K][D + 8];

  int gqa = Hq / Hkv;
  int groups_per_kvh = (gqa + 7) / 8;
  int hkv = blockIdx.x / groups_per_kvh;
  int h_grp = blockIdx.x - hkv * groups_per_kvh;
  int split = blockIdx.y;
  int m = blockIdx.z;

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int local_h = h_grp * 8 + wid;
  bool valid_head = (local_h < gqa) && (hkv * gqa + local_h < Hq);
  int hq = valid_head ? (hkv * gqa + local_h) : 0;
  size_t ml_idx = (static_cast<size_t>(m) * Hq + hq) * num_splits + split;

  const int eff_ctx = d_pos_opt ? *d_pos_opt : ctx_len;
  const int q_pos = eff_ctx + m;
  const int t_start = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;
  const int ctx_n = max(0, eff_ctx - t_start);
  const int noise_n = block_causal ? (m + 1) : M;
  const int total_k = ctx_n + noise_n;

  int chunk = (total_k + num_splits - 1) / max(1, num_splits);
  int k_begin = split * chunk;
  int k_end = min(total_k, k_begin + chunk);

  if (k_begin >= k_end) {
    if (valid_head) {
      if (num_splits > 1) {
        if (lane == 0) part_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
      } else {
        __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
        float z[E] = {};
        store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, z, 0.0f);
      }
    }
    return;
  }

  float q_reg[E];
  if (valid_head) {
    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(m) * Hq + hq) * D;
    load_bf16_vec_as_f32<VEC_PAIRS>(q_ptr, lane, q_reg);
    #pragma unroll
    for (int i = 0; i < E; ++i) q_reg[i] *= scale;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc[E];
  #pragma unroll
  for (int i = 0; i < E; ++i) acc[i] = 0.0f;

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += TILE_K) {
    int tile_len = min(TILE_K, k_end - tile_idx);
    int load_cnt = tile_len * VEC8_PER_ROW;
    for (int idx = threadIdx.x; idx < load_cnt; idx += blockDim.x) {
      int tk = idx / VEC8_PER_ROW;
      int d8 = idx - tk * VEC8_PER_ROW;
      int k_idx = tile_idx + tk;
      if (k_idx < ctx_n) {
        int t = t_start + k_idx;
        int slot = ring_mode ? (t % cache_cap) : t;
        size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
        size_t off = sc_idx * D + (d8 << 3);
        float ks = k_scale[sc_idx];
        float vs = v_scale[sc_idx];
        uint2 kq = *reinterpret_cast<const uint2*>(k_cache_i8 + off);
        uint2 vq = *reinterpret_cast<const uint2*>(v_cache_i8 + off);
        const int8_t* kp = reinterpret_cast<const int8_t*>(&kq);
        const int8_t* vp = reinterpret_cast<const int8_t*>(&vq);
        __nv_bfloat162 kb[4], vb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          kb[j] = __floats2bfloat162_rn(static_cast<float>(kp[j * 2]) * ks,
                                        static_cast<float>(kp[j * 2 + 1]) * ks);
          vb[j] = __floats2bfloat162_rn(static_cast<float>(vp[j * 2]) * vs,
                                        static_cast<float>(vp[j * 2 + 1]) * vs);
        }
        *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(kb);
        *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(vb);
      } else {
        int j = k_idx - ctx_n;
        size_t off = (static_cast<size_t>(j) * Hkv + hkv) * D + (d8 << 3);
        *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(k_noise + off);
        *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(v_noise + off);
      }
    }
    __syncthreads();

    if (valid_head) {
      for (int bk = 0; bk < tile_len; ++bk) {
        float k_reg[E], v_reg[E];
        load_bf16_vec_as_f32<VEC_PAIRS>(&sK[bk][0], lane, k_reg);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        load_bf16_vec_as_f32<VEC_PAIRS>(&sV[bk][0], lane, v_reg);
        #pragma unroll
        for (int i = 0; i < E; ++i) acc[i] = fmaf(beta, v_reg[i], acc[i] * alpha);
      }
    }
    __syncthreads();
  }

  if (valid_head) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (num_splits > 1) {
      if (lane == 0) part_ml[ml_idx] = make_float2(m_i, l_i);
      float* po = part_o + ml_idx * D;
      #pragma unroll
      for (int p = 0; p < VEC_PAIRS; ++p) {
        int base = p * 64 + lane * 2;
        po[base + 0] = acc[2 * p + 0] * inv_l;
        po[base + 1] = acc[2 * p + 1] * inv_l;
      }
    } else {
      __nv_bfloat16* o_ptr = out + (static_cast<size_t>(m) * Hq + hq) * D;
      store_f32_vec_as_bf16<VEC_PAIRS>(o_ptr, lane, acc, inv_l);
    }
  }
}

// BF16-MMA (m16n8k16) Split-KV DFlash INT8 SDPA kernel for D=128, blk<=16:
// Packs ALL blk<=16 noise tokens into the 16 MMA rows and up to 8 GQA query heads into
// 8 warps of one CTA, loading each INT8 K/V tile ONCE per 128 queries (up to 16x less HBM traffic).
__global__ void __launch_bounds__(256)
generic_dflash_sdpa_i8_d128_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int Hkv,
    int num_splits,
    int ctx_len,
    int cache_cap,
    int window_size,
    bool ring_mode,
    bool block_causal,
    float scale,
    const int32_t* __restrict__ d_pos_opt) {
  constexpr int D = 128;
  constexpr int TILE_K = 16;
  constexpr int VEC8_PER_ROW = 16;
  constexpr int TOTAL_VEC8 = TILE_K * VEC8_PER_ROW;  // 256
  constexpr float kLn2 = 0.6931471805599453f;

  __shared__ __align__(16) __nv_bfloat16 sK[TILE_K][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sV[TILE_K][D + 8];

  const int gqa = Hq / Hkv;
  const int groups_per_kvh = (gqa + 7) / 8;
  const int hkv = blockIdx.x / groups_per_kvh;
  const int h_grp = blockIdx.x - hkv * groups_per_kvh;
  const int split = blockIdx.y;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;    // 0..7
  const int tid = lane & 3;       // 0..3
  const int rn = lane & 7;
  const int tile_id = lane >> 3;
  const int kr0 = (tile_id >> 1) * 8 + rn;
  const int kc0 = (tile_id & 1) * 8;
  const int vk0 = (tile_id & 1) * 8 + rn;
  const int vc0 = (tile_id >> 1) * 8;

  const int local_h = h_grp * 8 + wid;
  const bool valid_head = (local_h < gqa) && (hkv * gqa + local_h < Hq);
  const int hq = valid_head ? (hkv * gqa + local_h) : 0;

  const int r0 = group;      // noise token 0..7
  const int r1 = group + 8;  // noise token 8..15

  const int eff_ctx = d_pos_opt ? *d_pos_opt : ctx_len;
  const int t_min = (window_size > 0) ? max(0, eff_ctx - window_size + 1) : 0;
  const int ctx_n = max(0, eff_ctx - t_min);
  const int total_k = ctx_n + M;

  const int chunk = (total_k + num_splits - 1) / max(1, num_splits);
  const int k_begin = split * chunk;
  const int k_end = min(total_k, k_begin + chunk);

  if (k_begin >= k_end) {
    if (valid_head) {
      if (num_splits > 1) {
        if (tid == 0) {
          if (r0 < M) part_ml[(static_cast<size_t>(r0) * Hq + hq) * num_splits + split] = make_float2(-INFINITY, 0.0f);
          if (r1 < M) part_ml[(static_cast<size_t>(r1) * Hq + hq) * num_splits + split] = make_float2(-INFINITY, 0.0f);
        }
      } else {
        const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
        if (r0 < M) {
          __nv_bfloat16* op = out + (static_cast<size_t>(r0) * Hq + hq) * D;
          #pragma unroll
          for (int dt = 0; dt < 16; ++dt) *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) = z2;
        }
        if (r1 < M) {
          __nv_bfloat16* op = out + (static_cast<size_t>(r1) * Hq + hq) * D;
          #pragma unroll
          for (int dt = 0; dt < 16; ++dt) *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) = z2;
        }
      }
    }
    return;
  }

  // Per-row minimum valid context k_idx (for sliding window) and maximum valid noise index.
  const int min_k0 = (window_size > 0) ? max(0, (eff_ctx + r0 - window_size + 1) - t_min) : 0;
  const int min_k1 = (window_size > 0) ? max(0, (eff_ctx + r1 - window_size + 1) - t_min) : 0;
  const int max_k0 = (r0 < M) ? (ctx_n + (block_causal ? r0 : (M - 1))) : -1;
  const int max_k1 = (r1 < M) ? (ctx_n + (block_causal ? r1 : (M - 1))) : -1;

  uint32_t a_reg[8][4];
  const __nv_bfloat16* qp0 = (valid_head && r0 < M) ? (q + (static_cast<size_t>(r0) * Hq + hq) * D) : nullptr;
  const __nv_bfloat16* qp1 = (valid_head && r1 < M) ? (q + (static_cast<size_t>(r1) * Hq + hq) * D) : nullptr;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int col = ks * 16 + tid * 2;
    a_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col) : 0u;
    a_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col) : 0u;
    a_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + col + 8) : 0u;
    a_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + col + 8) : 0u;
  }

  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  const float qs = scale * kLog2e;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  for (int tile_idx = k_begin; tile_idx < k_end; tile_idx += TILE_K) {
    const int tile_len = min(TILE_K, k_end - tile_idx);
    for (int idx = threadIdx.x; idx < TOTAL_VEC8; idx += blockDim.x) {
      const int tk = idx >> 4;
      const int d8 = idx & 15;
      if (tk < tile_len) {
        const int k_idx = tile_idx + tk;
        if (k_idx < ctx_n) {
          const int t = t_min + k_idx;
          const int slot = ring_mode ? (t % cache_cap) : t;
          const size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
          const size_t off = sc_idx * D + (d8 << 3);
          const float ks = k_scale[sc_idx];
          const float vs = v_scale[sc_idx];
          const uint2 kq = *reinterpret_cast<const uint2*>(k_cache_i8 + off);
          const uint2 vq = *reinterpret_cast<const uint2*>(v_cache_i8 + off);
          const int8_t* kp = reinterpret_cast<const int8_t*>(&kq);
          const int8_t* vp = reinterpret_cast<const int8_t*>(&vq);
          __nv_bfloat162 kb[4], vb[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            kb[j] = __floats2bfloat162_rn(static_cast<float>(kp[j * 2]) * ks,
                                          static_cast<float>(kp[j * 2 + 1]) * ks);
            vb[j] = __floats2bfloat162_rn(static_cast<float>(vp[j * 2]) * vs,
                                          static_cast<float>(vp[j * 2 + 1]) * vs);
          }
          *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(kb);
          *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(vb);
        } else {
          const int j = k_idx - ctx_n;
          const size_t off = (static_cast<size_t>(j) * Hkv + hkv) * D + (d8 << 3);
          *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(k_noise + off);
          *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = *reinterpret_cast<const uint4*>(v_noise + off);
        }
      } else {
        *reinterpret_cast<uint4*>(&sK[tk][d8 << 3]) = z4;
        *reinterpret_cast<uint4*>(&sV[tk][d8 << 3]) = z4;
      }
    }
    __syncthreads();

    if (valid_head) {
      float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
      float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t b00, b01, b02, b03;
        g_ldm_x4(b00, b01, b02, b03, &sK[kr0][ks * 16 + kc0]);
        const uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
        g_mma_bf16_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
        g_mma_bf16_m16n8k16(s10, s11, s12, s13, a0, a1, a2, a3, b02, b03);
      }

      const int k0 = tid * 2, k1 = k0 + 1, k2 = 8 + k0, k3 = 8 + k1;
      const int kp0 = tile_idx + k0, kp1 = tile_idx + k1, kp2 = tile_idx + k2, kp3 = tile_idx + k3;
      const bool need_mask = (tile_len < TILE_K) || (tile_idx < min_k1) || (tile_idx + TILE_K - 1 > max_k0) || (r1 >= M);
      s00 *= qs; s01 *= qs; s02 *= qs; s03 *= qs;
      s10 *= qs; s11 *= qs; s12 *= qs; s13 *= qs;
      if (need_mask) {
        if (k0 >= tile_len || kp0 < min_k0 || kp0 > max_k0) s00 = -1e30f;
        if (k1 >= tile_len || kp1 < min_k0 || kp1 > max_k0) s01 = -1e30f;
        if (k2 >= tile_len || kp2 < min_k0 || kp2 > max_k0) s10 = -1e30f;
        if (k3 >= tile_len || kp3 < min_k0 || kp3 > max_k0) s11 = -1e30f;
        if (k0 >= tile_len || kp0 < min_k1 || kp0 > max_k1) s02 = -1e30f;
        if (k1 >= tile_len || kp1 < min_k1 || kp1 > max_k1) s03 = -1e30f;
        if (k2 >= tile_len || kp2 < min_k1 || kp2 > max_k1) s12 = -1e30f;
        if (k3 >= tile_len || kp3 < min_k1 || kp3 > max_k1) s13 = -1e30f;
      }

      float rmax0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      float rmax1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

      const float mn0 = fmaxf(m0, rmax0), mn1 = fmaxf(m1, rmax1);
      const float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
      const float al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
        o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
      }

      const float p00 = (s00 > -1e29f) ? exp2f(s00 - mn0) : 0.0f;
      const float p01 = (s01 > -1e29f) ? exp2f(s01 - mn0) : 0.0f;
      const float p02 = (s02 > -1e29f) ? exp2f(s02 - mn1) : 0.0f;
      const float p03 = (s03 > -1e29f) ? exp2f(s03 - mn1) : 0.0f;
      const float p10 = (s10 > -1e29f) ? exp2f(s10 - mn0) : 0.0f;
      const float p11 = (s11 > -1e29f) ? exp2f(s11 - mn0) : 0.0f;
      const float p12 = (s12 > -1e29f) ? exp2f(s12 - mn1) : 0.0f;
      const float p13 = (s13 > -1e29f) ? exp2f(s13 - mn1) : 0.0f;

      float psum0 = p00 + p01 + p10 + p11;
      float psum1 = p02 + p03 + p12 + p13;
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
      psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
      psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
      l0 = l0 * al0 + psum0; m0 = mn0;
      l1 = l1 * al1 + psum1; m1 = mn1;

      const uint32_t pr0 = g_pack_bf16x2_f(p00, p01);
      const uint32_t pr1 = g_pack_bf16x2_f(p02, p03);
      const uint32_t pr2 = g_pack_bf16x2_f(p10, p11);
      const uint32_t pr3 = g_pack_bf16x2_f(p12, p13);
      #pragma unroll
      for (int dh = 0; dh < 8; ++dh) {
        uint32_t v0, v1, v2, v3;
        g_ldm_x4_trans(v0, v1, v2, v3, &sV[vk0][dh * 16 + vc0]);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 0][0], o_acc[dh * 2 + 0][1],
                            o_acc[dh * 2 + 0][2], o_acc[dh * 2 + 0][3],
                            pr0, pr1, pr2, pr3, v0, v1);
        g_mma_bf16_m16n8k16(o_acc[dh * 2 + 1][0], o_acc[dh * 2 + 1][1],
                            o_acc[dh * 2 + 1][2], o_acc[dh * 2 + 1][3],
                            pr0, pr1, pr2, pr3, v2, v3);
      }
    }
    __syncthreads();
  }

  if (valid_head) {
    const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (num_splits > 1) {
      if (r0 < M) {
        const size_t ml_idx0 = (static_cast<size_t>(r0) * Hq + hq) * num_splits + split;
        if (tid == 0) {
          part_ml[ml_idx0] = (l0 > 0.0f && m0 > -1e29f)
              ? make_float2(m0 * kLn2, l0)
              : make_float2(-INFINITY, 0.0f);
        }
        float* po0 = part_o + ml_idx0 * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          // Match generic_sdpa_splitkv_combine_kernel<2> + store_f32_vec_as_bf16<2> layout:
          // d = dt * 8 + tid * 2 -> combine lane = dt * 2 + (tid >> 1), p = tid & 1 -> p*64 + lane*2.
          const int po_col = (tid & 1) * 64 + dt * 4 + (tid >> 1) * 2;
          po0[po_col + 0] = o_acc[dt][0] * il0;
          po0[po_col + 1] = o_acc[dt][1] * il0;
        }
      }
      if (r1 < M) {
        const size_t ml_idx1 = (static_cast<size_t>(r1) * Hq + hq) * num_splits + split;
        if (tid == 0) {
          part_ml[ml_idx1] = (l1 > 0.0f && m1 > -1e29f)
              ? make_float2(m1 * kLn2, l1)
              : make_float2(-INFINITY, 0.0f);
        }
        float* po1 = part_o + ml_idx1 * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int po_col = (tid & 1) * 64 + dt * 4 + (tid >> 1) * 2;
          po1[po_col + 0] = o_acc[dt][2] * il1;
          po1[po_col + 1] = o_acc[dt][3] * il1;
        }
      }
    } else {
      if (r0 < M) {
        __nv_bfloat16* op = out + (static_cast<size_t>(r0) * Hq + hq) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
              __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
        }
      }
      if (r1 < M) {
        __nv_bfloat16* op = out + (static_cast<size_t>(r1) * Hq + hq) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          *reinterpret_cast<__nv_bfloat162*>(op + dt * 8 + tid * 2) =
              __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
        }
      }
    }
  }
}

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
    const int32_t* d_kv_len_opt) {
  if (blk <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || (kv_len < 0 && !d_kv_len_opt) || cache_cap <= 0) {
    return cudaErrorInvalidValue;
  }
  const int gqa = Hq / Hkv;
  static const bool use_dflash_mma =
      !(std::getenv("SMIDDY_DFLASH_MMA") && std::string(std::getenv("SMIDDY_DFLASH_MMA")) == "0");
  if (use_dflash_mma && blk >= 2 && blk <= 16 && D == 128) {
    const int warps_per_cta = std::min(gqa, 8);
    const int groups_per_kvh = (gqa + 7) / 8;
    const int threads = warps_per_cta * 32;
    int num_splits = 1;
    float* part_o = nullptr;
    float2* part_ml = nullptr;
    int want_splits = std::min(
        kSdpaMaxSplits,
        std::max(4, (sdpa_target_ctas_2x_sm() + Hkv * groups_per_kvh - 1) / std::max(1, Hkv * groups_per_kvh)));
    if (d_kv_len_opt == nullptr) {
      int eff_tot = ((window_size > 0) ? std::min(kv_len, window_size) : kv_len) + blk;
      want_splits = std::min(want_splits, std::max(1, (eff_tot + 63) / 64));
    }
    if (want_splits > 1 &&
        ensure_sdpa_scratch(blk, Hq, want_splits, D, /*allow_alloc=*/(d_kv_len_opt == nullptr)) == cudaSuccess) {
      int dev = 0;
      cudaGetDevice(&dev);
      part_o = g_sdpa_scratch[dev].part_o;
      part_ml = g_sdpa_scratch[dev].part_ml;
      num_splits = want_splits;
    } else if (want_splits > 1) {
      cudaGetLastError();
    }
    dim3 g1(Hkv * groups_per_kvh, num_splits);
    dim3 g2(Hq, blk);
    generic_dflash_sdpa_i8_d128_mma_kernel<<<g1, threads, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, part_o, part_ml, out,
        blk, Hq, Hkv, num_splits, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt);
    if (num_splits > 1) {
      generic_sdpa_splitkv_combine_kernel<2><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits);
    }
    return cudaGetLastError();
  }
  if (blk <= 16 && gqa >= 2 && (D == 64 || D == 128 || D == 256 || D == 512)) {
    int warps_per_cta = std::min(gqa, 8);
    int groups_per_kvh = (gqa + 7) / 8;
    int threads = warps_per_cta * 32;
    int num_splits = 1;
    float* part_o = nullptr;
    float2* part_ml = nullptr;
    int want_splits = std::min(kSdpaMaxSplits, std::max(2, (sdpa_target_ctas_2x_sm() + Hkv * blk - 1) / std::max(1, Hkv * blk)));
    if (ensure_sdpa_scratch(blk, Hq, want_splits, D, /*allow_alloc=*/(d_kv_len_opt == nullptr)) == cudaSuccess) {
      int dev = 0;
      cudaGetDevice(&dev);
      part_o = g_sdpa_scratch[dev].part_o;
      part_ml = g_sdpa_scratch[dev].part_ml;
      num_splits = want_splits;
    } else {
      cudaGetLastError();
    }
    dim3 g1(Hkv * groups_per_kvh, num_splits, blk);
    dim3 g2(Hq, blk);
    #define LAUNCH_DF_I8_GQA(VP) do { \
      generic_dflash_sdpa_gqa_i8_kernel<VP><<<g1, threads, 0, stream>>>( \
          q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, part_o, part_ml, out, \
          blk, Hq, Hkv, num_splits, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt); \
      if (num_splits > 1) { \
        generic_sdpa_splitkv_combine_kernel<VP><<<g2, 32, 0, stream>>>(part_o, part_ml, out, Hq, num_splits); \
      } \
    } while (0)
    switch (D) {
      case 64: LAUNCH_DF_I8_GQA(1); break;
      case 128: LAUNCH_DF_I8_GQA(2); break;
      case 256: LAUNCH_DF_I8_GQA(4); break;
      case 512: LAUNCH_DF_I8_GQA(8); break;
      default: return cudaErrorInvalidValue;
    }
    #undef LAUNCH_DF_I8_GQA
    return cudaGetLastError();
  }
  dim3 grid(blk, Hq);
  dim3 threads(32);
  if (D <= 64) {
    generic_dflash_sdpa_i8_kernel<2><<<grid, threads, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, out,
        blk, Hq, Hkv, D, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt);
  } else if (D <= 128) {
    generic_dflash_sdpa_i8_kernel<4><<<grid, threads, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, out,
        blk, Hq, Hkv, D, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt);
  } else if (D <= 256) {
    generic_dflash_sdpa_i8_kernel<8><<<grid, threads, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, out,
        blk, Hq, Hkv, D, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt);
  } else {
    generic_dflash_sdpa_i8_kernel<16><<<grid, threads, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, k_noise, v_noise, out,
        blk, Hq, Hkv, D, kv_len, cache_cap, window_size, ring_mode, block_causal, scale, d_kv_len_opt);
  }
  return cudaGetLastError();
}

// ============================================================================
// v3.3 (W567): Ada sm_89 W4A8 Prefill Kernels Reading MarlinMode::W4A16 Weights
// ============================================================================

__device__ __forceinline__ uint32_t g_w4a16_to_w4a8_bword(uint32_t w, int g4, int tid) {
  int src_lo = g4 | ((tid & 1) << 1);
  uint32_t w0 = __shfl_sync(0xFFFFFFFFu, w, src_lo);
  uint32_t w1 = __shfl_sync(0xFFFFFFFFu, w, src_lo | 1);
  return __byte_perm(w0, w1, (tid & 2) ? 0x7351u : 0x6240u);
}

__device__ __forceinline__ uint16_t g_cvt_f16x2_to_e4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
  return out;
#else
  (void)h2;
  __trap();
  return 0;
#endif
}

__device__ __forceinline__ void g_mma_e4m3_m16n8k32_f32acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

template <int M_TILES, int N_REPS, bool S_6B>
__global__ void __launch_bounds__(128)
generic_marlin_w4a16b_w4a8_linear_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    __nv_bfloat16* __restrict__ C_out,
    int M,
    int N,
    int K,
    uint32_t s_base4) {
  constexpr int STAGES = 2;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = 4 * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 16;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int g4 = group << 2;
  const int n_tile_idx = blockIdx.x;
  const int m_base = blockIdx.z * M_MAX;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const float g_sc = (w_pts_ptr ? *w_pts_ptr : 1.0f) * 16.0f;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += 128) {
      int r_loc = idx >> 2;
      int c16 = idx & 3;
      int r = m_base + r_loc;
      int swz_idx = (r_loc << 2) | (c16 ^ ((r_loc >> 1) & 3));
      if (r < M) {
        g_cp_async_16B_L2(dstA + swz_idx, A_fp8 + static_cast<size_t>(r) * K + k0 + (c16 << 4));
      } else {
        dstA[swz_idx] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int b_idx = (warp_id * N_REPS + nr) * 32 + lane;
      g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[N_REPS][2][M_TILES][4];
  #pragma unroll
  for (int nr = 0; nr < N_REPS; ++nr)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nr][nt][mt][i] = 0.0f;

  issue_stage(0, 0);
  g_cp_async_commit();
  constexpr uint32_t k16_f16x2 = 0x4C004C00u;
  const __half2 h16 = *reinterpret_cast<const __half2*>(&k16_f16x2);

  for (int it = 0; it < k_tiles; ++it) {
    int cur_s = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][2][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int rn = lane & 7, ti = lane >> 3;
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      int swz_m = ((rm >> 1) & 3) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        int col_ld = (ks * 32 + (ti >> 1) * 16) ^ swz_m;
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 64 + col_ld));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_f[mt][ks][0]), "=r"(a_f[mt][ks][1]),
                       "=r"(a_f[mt][ks][2]), "=r"(a_f[mt][ks][3])
                     : "r"(sp));
      }
    }

    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = curB[wc * 32 + lane];
      uint32_t bwords[4] = {
          g_w4a16_to_w4a8_bword(bv.x, g4, tid),
          g_w4a16_to_w4a8_bword(bv.y, g4, tid),
          g_w4a16_to_w4a8_bword(bv.z, g4, tid),
          g_w4a16_to_w4a8_bword(bv.w, g4, tid),
      };
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t sc_u32;
        if constexpr (S_6B) {
          sc_u32 = g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
        } else {
          sc_u32 = sw[nt * 8 + group];
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t sh16 = g_cvt_ue4m3x2_div256_to_f16x2_u32((ks == 0) ? (sc_u32 & 0xFFFFu) : (sc_u32 >> 16));
          uint32_t u0, u1, u2, u3;
          g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + ks], sh16, u0, u1, u2, u3);
          __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), h16);
          __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), h16);
          __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), h16);
          __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), h16);
          uint32_t b0 = static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0)))
                      | (static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1))) << 16);
          uint32_t b1 = static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2)))
                      | (static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3))) << 16);
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            g_mma_e4m3_m16n8k32_f32acc(
                acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3],
                a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    int r0 = m_base + mt * 16 + group;
    int r1 = r0 + 8;
    float sc0 = (r0 < M) ? (A_sc[r0] * g_sc) : 0.0f;
    float sc1 = (r1 < M) ? (A_sc[r1] * g_sc) : 0.0f;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int col = n_tile_idx * (BN_WARPS * 16) + wc * 16 + nt * 8 + tid * 2;
        if (r0 < M) {
          __nv_bfloat162 o0 = __float22bfloat162_rn(
              make_float2(acc[nr][nt][mt][0] * sc0, acc[nr][nt][mt][1] * sc0));
          *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(r0) * N + col) = o0;
        }
        if (r1 < M) {
          __nv_bfloat162 o1 = __float22bfloat162_rn(
              make_float2(acc[nr][nt][mt][2] * sc1, acc[nr][nt][mt][3] * sc1));
          *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(r1) * N + col) = o1;
        }
      }
    }
  }
}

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
    int s_base) {
  if (M <= 0 || N <= 0 || K <= 0 || (N % 128) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const bool use_s6 = (s_base >= 0);
  const uint32_t s_base4 = use_s6 ? (static_cast<uint32_t>(s_base) * 0x01010101u) : 0u;
  auto launch = [&]<int MT, bool S6>() -> cudaError_t {
    constexpr int N_REPS = 2;
    constexpr int BN_WARPS = 4 * N_REPS;
    constexpr int SV_PER_CHUNK = S6 ? 3 : 4;
    size_t smem = 2ULL * ((MT * 16 * 64) / 16 + BN_WARPS * 32 + BN_WARPS * SV_PER_CHUNK) * sizeof(uint4);
    dim3 grid(N / 128, 1, (M + MT * 16 - 1) / (MT * 16));
    generic_marlin_w4a16b_w4a8_linear_bf16_kernel<MT, N_REPS, S6><<<grid, 128, smem, stream>>>(
        A_fp8, A_sc, B_pack, S_pack, w_pts, C_out, M, N, K, s_base4);
    return cudaGetLastError();
  };
  if (M >= 64) {
    return use_s6 ? launch.template operator()<4, true>() : launch.template operator()<4, false>();
  }
  return use_s6 ? launch.template operator()<2, true>() : launch.template operator()<2, false>();
}

template <bool S_6B, int M_TILES>
__global__ void __launch_bounds__(128)
generic_marlin_w4a16b_w4a8_moe_grouped_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_tile_meta,
    size_t b_stride_u4,
    size_t s_stride_u4,
    const int32_t* __restrict__ d_in_rows,
    const int32_t* __restrict__ d_out_rows,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4,
    const int32_t* __restrict__ d_tile_exp_ids,
    const int32_t* __restrict__ d_n_tiles_opt,
    const uint4* __restrict__ b_host_all,
    const uint4* __restrict__ s_host_all,
    size_t host_b_stride_u4,
    size_t host_s_stride_u4) {
  if (d_n_tiles_opt && static_cast<int>(blockIdx.z) >= d_n_tiles_opt[0]) return;
  constexpr int STAGES = 2;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 16;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  const int tile_idx = blockIdx.z;
  const int e = d_tile_meta[tile_idx * 3 + 0];
  const int pos_start = d_tile_meta[tile_idx * 3 + 1];
  const int row_count = d_tile_meta[tile_idx * 3 + 2];
  const bool is_host = (e < 0) && (b_host_all != nullptr) && (s_host_all != nullptr);
  const int real_e = (e < 0) ? (-1 - e) : e;
  const int w_e = d_tile_exp_ids ? d_tile_exp_ids[tile_idx] : real_e;

  const uint4* B_slot = is_host
      ? (b_host_all + static_cast<size_t>(real_e) * host_b_stride_u4)
      : (B_pack_all + static_cast<size_t>(real_e) * b_stride_u4);
  const uint4* S_slot = is_host
      ? (s_host_all + static_cast<size_t>(real_e) * host_s_stride_u4)
      : (S_pack_all + static_cast<size_t>(real_e) * s_stride_u4);
  const float g_sc = (w_pts_all ? w_pts_all[w_e] : 1.0f) * 16.0f;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int g4 = group << 2;
  const int n_tile_idx = blockIdx.x;
  const int k_tiles = K >> 6;
  const int n_chunks = N >> 4;
  const bool do_mt1 = (M_TILES > 1) && (row_count > 16);

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += 128) {
      int r_loc = idx >> 2;
      int c16 = idx & 3;
      int swz_idx = (r_loc << 2) | (c16 ^ ((r_loc >> 1) & 3));
      if (r_loc < row_count) {
        int in_row = d_in_rows ? d_in_rows[pos_start + r_loc] : (pos_start + r_loc);
        g_cp_async_16B_L2(dstA + swz_idx, A_fp8 + static_cast<size_t>(in_row) * K + k0 + (c16 << 4));
      } else {
        dstA[swz_idx] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (!is_host) {
      g_cp_async_16B_L2(dstB + b_idx, gB + b_idx);
      if (threadIdx.x < S_VEC_STG) g_cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
    } else {
      dstB[b_idx] = gB[b_idx];
      if (threadIdx.x < S_VEC_STG) dstS[threadIdx.x] = gS[threadIdx.x];
    }
  };

  float acc[M_TILES][2][4];
  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

  issue_stage(0, 0);
  g_cp_async_commit();
  constexpr uint32_t k16_f16x2 = 0x4C004C00u;
  const __half2 h16 = *reinterpret_cast<const __half2*>(&k16_f16x2);

  for (int it = 0; it < k_tiles; ++it) {
    int cur_s = it & 1;
    issue_stage(it + 1, (it + 1) & 1);
    g_cp_async_commit();
    g_cp_async_wait<STAGES - 1>();
    __syncthreads();

    const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][2][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      if (mt > 0 && !do_mt1) continue;
      int rn = lane & 7, ti = lane >> 3;
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      int swz_m = ((rm >> 1) & 3) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        int col_ld = (ks * 32 + (ti >> 1) * 16) ^ swz_m;
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 64 + col_ld));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_f[mt][ks][0]), "=r"(a_f[mt][ks][1]),
                       "=r"(a_f[mt][ks][2]), "=r"(a_f[mt][ks][3])
                     : "r"(sp));
      }
    }

    int wc = warp_id;
    uint4 bv = curB[wc * 32 + lane];
    uint32_t bwords[4] = {
        g_w4a16_to_w4a8_bword(bv.x, g4, tid),
        g_w4a16_to_w4a8_bword(bv.y, g4, tid),
        g_w4a16_to_w4a8_bword(bv.z, g4, tid),
        g_w4a16_to_w4a8_bword(bv.w, g4, tid),
    };
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32;
      if constexpr (S_6B) {
        sc_u32 = g_load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
      } else {
        sc_u32 = sw[nt * 8 + group];
      }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t sh16 = g_cvt_ue4m3x2_div256_to_f16x2_u32((ks == 0) ? (sc_u32 & 0xFFFFu) : (sc_u32 >> 16));
        uint32_t u0, u1, u2, u3;
        g_dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + ks], sh16, u0, u1, u2, u3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), h16);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), h16);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), h16);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), h16);
        uint32_t b0 = static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0)))
                    | (static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1))) << 16);
        uint32_t b1 = static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2)))
                    | (static_cast<uint32_t>(g_cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3))) << 16);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          if (mt > 0 && !do_mt1) continue;
          g_mma_e4m3_m16n8k32_f32acc(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }
  g_cp_async_wait<0>();

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    if (mt > 0 && !do_mt1) continue;
    int r0 = mt * 16 + group;
    int r1 = r0 + 8;
    int out_r0 = (r0 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r0] : (pos_start + r0)) : -1;
    int out_r1 = (r1 < row_count) ? (d_out_rows ? d_out_rows[pos_start + r1] : (pos_start + r1)) : -1;
    float sc0 = 0.0f;
    float sc1 = 0.0f;
    if (out_r0 >= 0) {
      int in_r0 = d_in_rows ? d_in_rows[pos_start + r0] : (pos_start + r0);
      sc0 = A_sc[in_r0] * g_sc;
    }
    if (out_r1 >= 0) {
      int in_r1 = d_in_rows ? d_in_rows[pos_start + r1] : (pos_start + r1);
      sc1 = A_sc[in_r1] * g_sc;
    }
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = n_tile_idx * 64 + warp_id * 16 + nt * 8 + tid * 2;
      if (out_r0 >= 0) {
        __nv_bfloat162 o0 = __float22bfloat162_rn(
            make_float2(acc[mt][nt][0] * sc0, acc[mt][nt][1] * sc0));
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r0) * N + col) = o0;
      }
      if (out_r1 >= 0) {
        __nv_bfloat162 o1 = __float22bfloat162_rn(
            make_float2(acc[mt][nt][2] * sc1, acc[mt][nt][3] * sc1));
        *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(out_r1) * N + col) = o1;
      }
    }
  }
}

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
    int s_base,
    int tile_m,
    const int32_t* d_tile_exp_ids,
    const int32_t* d_n_tiles_opt,
    const uint4* b_host_all,
    const uint4* s_host_all,
    size_t host_b_stride_u4,
    size_t host_s_stride_u4) {
  if (n_tiles <= 0) return cudaSuccess;
  if (N <= 0 || K <= 0 || (N % 64) != 0 || (K % 64) != 0) return cudaErrorInvalidValue;
  const bool use_s6 = (s_base >= 0);
  const uint32_t s_base4 = use_s6 ? (static_cast<uint32_t>(s_base) * 0x01010101u) : 0u;
  const int gn = N / 64;
  auto launch = [&]<bool S6, int MT>() -> cudaError_t {
    constexpr int SV = S6 ? 3 : 4;
    size_t smem = 2ULL * ((MT * 16 * 64) / 16 + 4 * 32 + 4 * SV) * sizeof(uint4);
    generic_marlin_w4a16b_w4a8_moe_grouped_bf16_kernel<S6, MT><<<dim3(gn, 1, n_tiles), 128, smem, stream>>>(
        A_fp8, A_sc, B_pack_all, S_pack_all, w_pts_all,
        d_tile_meta, b_stride_u4, s_stride_u4,
        d_in_rows, d_out_rows, C_out, N, K, s_base4,
        d_tile_exp_ids, d_n_tiles_opt, b_host_all, s_host_all,
        host_b_stride_u4, host_s_stride_u4);
    return cudaGetLastError();
  };
  if (tile_m >= 32) {
    return use_s6 ? launch.template operator()<true, 2>() : launch.template operator()<false, 2>();
  }
  return use_s6 ? launch.template operator()<true, 1>() : launch.template operator()<false, 1>();
}

}  // namespace smiddy::cuda
