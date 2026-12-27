#include "glimmer/dflash_sm120.h"

#include <cuda_bf16.h>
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

__device__ __forceinline__ float block_sum_128(float v, float* smem4) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem4[wid] = v;
  __syncthreads();
  float s = smem4[0] + smem4[1] + smem4[2] + smem4[3];
  __syncthreads();
  return s;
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

__global__ void add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void int8_w8a16_conv_mm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  // 1 warp computes 1 output element (m, n), reading 4 bytes/lane (char4 / bf16x4).
  // Block = 128 threads (4 warps -> 4 output columns per block).
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + wid;
  int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  const int8_t* qr = q + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  int k_vec = K >> 3;  // 8 elements per step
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
  // Grid: x = ceil(6656/256) = 26, y = M. Block = 256.
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (col >= kDraftDim || m >= M) return;

  int group = col / kDraftConvGroupSize;  // 0..415
  // base_kernel shape: [2, taps=2, 6656]
  const __nv_bfloat16* bk0 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 0) * kDraftDim;
  const __nv_bfloat16* bk1 = base_kernel + (static_cast<size_t>(side) * kDraftConvTaps + 1) * kDraftDim;
  // coeff shape: [M, 2, taps=2, num_groups=416]
  const __nv_bfloat16* cm = coeff + static_cast<size_t>(m) * kDraftConvProjOut;
  float c0 = __bfloat162float(bk0[col]) + __bfloat162float(cm[(side * kDraftConvTaps + 0) * kDraftConvGroups + group]);
  float c1 = __bfloat162float(bk1[col]) + __bfloat162float(cm[(side * kDraftConvTaps + 1) * kDraftConvGroups + group]);

  float cur = __bfloat162float(x[static_cast<size_t>(m) * kDraftDim + col]);
  float prev = (m > 0) ? __bfloat162float(x[static_cast<size_t>(m - 1) * kDraftDim + col]) : 0.0f;
  out[static_cast<size_t>(m) * kDraftDim + col] = __float2bfloat16_rn(c0 * cur + c1 * prev);
}

// Neox half-split RoPE (rotate_half): pairs (d, d+64).
__device__ __forceinline__ void apply_neox_rope(
    float* sh, int d, int pos, const float* inv_freq, float& out_val) {
  int half = kDraftHeadDim >> 1;  // 64
  int idx = (d < half) ? d : (d - half);
  float freq = static_cast<float>(pos) * inv_freq[idx];
  float cs = cosf(freq), sn = sinf(freq);
  float x1 = sh[idx];
  float x2 = sh[idx + half];
  out_val = (d < half) ? (x1 * cs - x2 * sn) : (x1 * sn + x2 * cs);
}

__global__ void dflash_k_norm_rope_write_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    int ctx_start,
    int cache_cap,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int n_new) {
  int h = blockIdx.x;
  int t = blockIdx.y;
  int d = threadIdx.x;
  if (h >= kDraftKvHeads || t >= n_new) return;

  int pos = ctx_start + t;
  int slot = pos % cache_cap;
  __shared__ float smem4[4];
  __shared__ float sh[kDraftHeadDim];

  float x = __bfloat162float(k_in[(static_cast<size_t>(t) * kDraftKvHeads + h) * kDraftHeadDim + d]);
  float inv_rms = rsqrtf(block_sum_128(x * x, smem4) / static_cast<float>(kDraftHeadDim) + kDraftNormEps);
  sh[d] = x * inv_rms * __bfloat162float(k_norm_w[d]);
  __syncthreads();
  float kr = 0.0f;
  apply_neox_rope(sh, d, pos, inv_freq, kr);
  k_cache[(static_cast<size_t>(h) * cache_cap + slot) * kDraftHeadDim + d] = __float2bfloat16_rn(kr);
  v_cache[(static_cast<size_t>(h) * cache_cap + slot) * kDraftHeadDim + d] =
      v_in[(static_cast<size_t>(t) * kDraftKvHeads + h) * kDraftHeadDim + d];
}

__global__ void dflash_blk_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    int total_ctx,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int T) {
  int h_idx = blockIdx.x;
  int t = blockIdx.y;
  int d = threadIdx.x;
  if (t >= T) return;

  int pos = total_ctx + t;
  __shared__ float smem4[4];
  __shared__ float sh[kDraftHeadDim];

  if (h_idx < kDraftHeads) {
    float x = __bfloat162float(q_in[(static_cast<size_t>(t) * kDraftHeads + h_idx) * kDraftHeadDim + d]);
    float inv_rms = rsqrtf(block_sum_128(x * x, smem4) / static_cast<float>(kDraftHeadDim) + kDraftNormEps);
    sh[d] = x * inv_rms * __bfloat162float(q_norm_w[d]);
    __syncthreads();
    float qr = 0.0f;
    apply_neox_rope(sh, d, pos, inv_freq, qr);
    q_out[(static_cast<size_t>(t) * kDraftHeads + h_idx) * kDraftHeadDim + d] = __float2bfloat16_rn(qr);
  } else {
    int kvh = h_idx - kDraftHeads;
    float x = __bfloat162float(k_in[(static_cast<size_t>(t) * kDraftKvHeads + kvh) * kDraftHeadDim + d]);
    float inv_rms = rsqrtf(block_sum_128(x * x, smem4) / static_cast<float>(kDraftHeadDim) + kDraftNormEps);
    sh[d] = x * inv_rms * __bfloat162float(k_norm_w[d]);
    __syncthreads();
    float kr = 0.0f;
    apply_neox_rope(sh, d, pos, inv_freq, kr);
    k_out[(static_cast<size_t>(t) * kDraftKvHeads + kvh) * kDraftHeadDim + d] = __float2bfloat16_rn(kr);
  }
}

__global__ void dflash_sdpa_noncausal_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    int total_ctx,
    int cache_cap,
    int window_size,
    __nv_bfloat16* __restrict__ out,
    int T) {
  int h = blockIdx.x;
  int t = blockIdx.y;
  int d = threadIdx.x;
  if (h >= kDraftHeads || t >= T) return;

  int kvh = h / (kDraftHeads / kDraftKvHeads);  // GQA 4:1
  int q_pos = total_ctx + t;
  int ctx_start = max(0, total_ctx - (window_size - 1));
  if (window_size > 0) {
    ctx_start = max(0, q_pos - (window_size - 1));
  }

  float qd = __bfloat162float(q_blk[(static_cast<size_t>(t) * kDraftHeads + h) * kDraftHeadDim + d]);
  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kDraftHeadDim;

  __shared__ float smem4[4];
  float m_i = -INFINITY, l_i = 0.0f, acc = 0.0f;

  // 1. Cached context tokens within sliding window [ctx_start, total_ctx).
  for (int p = ctx_start; p < total_ctx; ++p) {
    if (window_size > 0 && abs(q_pos - p) >= window_size) continue;
    int slot = p % cache_cap;
    float kd = __bfloat162float(kh_base[static_cast<size_t>(slot) * kDraftHeadDim + d]);
    float score = block_sum_128(qd * kd, smem4) * kDraftAttnScale;
    float m_new = fmaxf(m_i, score);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(score - m_new);
    float vd = __bfloat162float(vh_base[static_cast<size_t>(slot) * kDraftHeadDim + d]);
    acc = acc * alpha + beta * vd;
    l_i = l_i * alpha + beta;
    m_i = m_new;
  }

  // 2. Non-causal block tokens [0, T).
  for (int bt = 0; bt < T; ++bt) {
    int kp = total_ctx + bt;
    if (window_size > 0 && abs(q_pos - kp) >= window_size) continue;
    float kd = __bfloat162float(k_blk[(static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + d]);
    float score = block_sum_128(qd * kd, smem4) * kDraftAttnScale;
    float m_new = fmaxf(m_i, score);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(score - m_new);
    float vd = __bfloat162float(v_blk[(static_cast<size_t>(bt) * kDraftKvHeads + kvh) * kDraftHeadDim + d]);
    acc = acc * alpha + beta * vd;
    l_i = l_i * alpha + beta;
    m_i = m_new;
  }

  float y = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
  out[static_cast<size_t>(t) * kDraftQDim + h * kDraftHeadDim + d] = __float2bfloat16_rn(y);
}

__global__ void quant_fp8_rowwise_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int M, int K) {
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
  float sc = red[0] / 240.0f;
  float inv_sc = 240.0f / red[0];
  if (threadIdx.x == 0) out_sc[m] = sc;
  for (int c = threadIdx.x; c < K; c += blockDim.x) {
    out_r[c] = __nv_fp8_e4m3(__bfloat162float(xr[c]) * inv_sc);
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

cudaError_t rmsnorm_bf16w(
    const __nv_bfloat16* x, const __nv_bfloat16* weight_bf16, __nv_bfloat16* out,
    int M, int K, float eps, cudaStream_t stream) {
  if (!x || !weight_bf16 || !out || M <= 0) return cudaErrorInvalidValue;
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

cudaError_t add_inplace_bf16(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
  if (!dst || !src || numel <= 0) return cudaErrorInvalidValue;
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
  dim3 grid((kDraftDim + 255) / 256, static_cast<unsigned>(M));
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
  dim3 grid(kDraftKvHeads, static_cast<unsigned>(n_new));
  dflash_k_norm_rope_write_kernel<<<grid, kDraftHeadDim, 0, stream>>>(
      k_in, v_in, k_norm_w, inv_freq, ctx_start, cache_cap, k_cache, v_cache, n_new);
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
  dim3 grid(kDraftHeads + kDraftKvHeads, static_cast<unsigned>(T));
  dflash_blk_qk_norm_rope_kernel<<<grid, kDraftHeadDim, 0, stream>>>(
      q_in, k_in, q_norm_w, k_norm_w, inv_freq, total_ctx, q_out, k_out, T);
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
  dim3 grid(kDraftHeads, static_cast<unsigned>(T));
  dflash_sdpa_noncausal_bf16_kernel<<<grid, kDraftHeadDim, 0, stream>>>(
      q_blk, k_cache, v_cache, k_blk, v_blk, total_ctx, cache_cap, window_size, out, T);
  return cudaGetLastError();
}

cudaError_t quant_fp8_rowwise_bf16(
    const __nv_bfloat16* x, __nv_fp8_e4m3* out_fp8, float* out_sc,
    int M, int K, cudaStream_t stream) {
  if (!x || !out_fp8 || !out_sc || M <= 0 || K <= 0) return cudaErrorInvalidValue;
  quant_fp8_rowwise_bf16_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(x, out_fp8, out_sc, M, K);
  return cudaGetLastError();
}

cudaError_t bf16_linear_nt_small(
    const __nv_bfloat16* x, const __nv_bfloat16* w, float* out_f32,
    int M, int N, int K, cudaStream_t stream) {
  if (!x || !w || !out_f32 || M <= 0 || (N % 4) != 0 || (K % 8) != 0) return cudaErrorInvalidValue;
  dim3 grid(static_cast<unsigned>(N / 4), static_cast<unsigned>(M));
  bf16_linear_nt_small_kernel<<<grid, 128, 0, stream>>>(x, w, out_f32, M, N, K);
  return cudaGetLastError();
}

__global__ void topk16_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int M, int V, int stride_v,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  // 1 block per row (256 threads = 8 warps). Each thread keeps local top-16?
  // Faster: each thread keeps local top-4 (usually covers global top-16 across 256 threads),
  // wait — for exact top-16 even when all top-16 cluster in 1 thread's stripe, do 16-pass masked
  // warp argmax? No: 16 passes over 202K*2B = 400KB (L2 hot!) is super fast (<40 us!), OR keep
  // local top-16 in registers? Let's do exact per-warp top-16 merge (256 threads keep top-2? No,
  // 16 rounds of max-reduction over 202K would read L2 16x; better: each thread tracks top-16
  // in registers (only 16 floats + 16 ints) — 1 single pass over V, then warp-merge via smem!).
  // Actually simplest exact & fast: 1 thread/lane maintains top-4 (rarely collides) OR 256-thread
  // single-pass top-16 in local arrays -> 8-warp tree merge in smem!
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * stride_v;

  // Store each thread's local top-16 in shared memory directly so registers stay tiny?
  // 256 * 16 * 8B = 32 KB smem! Fits easily, 1 pass over global memory, 100% EXACT top-16!
  constexpr int K = 16;
  float lv[K];
  int32_t li[K];
  #pragma unroll
  for (int k = 0; k < K; ++k) { lv[k] = -1e30f; li[k] = 0; }
  float min_v = -1e30f;
  int min_k = 0;

  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = __bfloat162float(row[i]);
    if (v > min_v) {
      lv[min_k] = v;
      li[min_k] = i;
      min_v = lv[0];
      min_k = 0;
      #pragma unroll
      for (int k = 1; k < K; ++k) {
        if (lv[k] < min_v) { min_v = lv[k]; min_k = k; }
      }
    }
  }

  // Merge within each warp via shared memory (16 KB vals + 16 KB ids = 32 KB).
  __shared__ float s_val[256 * K];
  __shared__ int32_t s_id[256 * K];
  int tid = threadIdx.x;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    s_val[tid * K + k] = lv[k];
    s_id[tid * K + k] = li[k];
  }
  __syncthreads();

  // Tree reduction: 256 -> 32 -> 4 -> 1 (each active thread merges its partner's K entries).
  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      int other = tid + stride;
      for (int k = 0; k < K; ++k) {
        float ov = s_val[other * K + k];
        int32_t oi = s_id[other * K + k];
        if (ov > min_v) {
          lv[min_k] = ov;
          li[min_k] = oi;
          min_v = lv[0];
          min_k = 0;
          #pragma unroll
          for (int j = 1; j < K; ++j) {
            if (lv[j] < min_v) { min_v = lv[j]; min_k = j; }
          }
        }
      }
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        s_val[tid * K + k] = lv[k];
        s_id[tid * K + k] = li[k];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int k = 0; k < K; ++k) {
      out_vals[m * K + k] = s_val[k];
      out_ids[m * K + k] = s_id[k];
    }
  }
}

cudaError_t topk16_bf16(
    const __nv_bfloat16* logits, int M, int V, int stride_v,
    float* out_vals, int32_t* out_ids, cudaStream_t stream) {
  if (!logits || !out_vals || !out_ids || M <= 0 || V < 16) return cudaErrorInvalidValue;
  topk16_bf16_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      logits, M, V, stride_v, out_vals, out_ids);
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
