#include "glimmer/ops_sm120.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace glimmer::cuda {

namespace {

__device__ __forceinline__ float decode_e2m1(uint8_t nibble) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0x0Fu];
}

__device__ __forceinline__ float decode_ue4m3(uint8_t b) {
  __nv_fp8_e4m3 f;
  f.__x = b;
  return static_cast<float>(f);
}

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

__global__ void embed_nvfp4_gather_rmsnorm_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ qdata,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ w_pts_opt,
    __nv_bfloat16* __restrict__ out,
    int M, int K, float eps) {
  int m = blockIdx.x;
  if (m >= M) return;
  int tok = token_ids[m];
  float w_pts = w_pts_opt ? w_pts_opt[0] : 1.0f;
  const uint8_t* qr = qdata + static_cast<size_t>(tok) * (K >> 1);
  const uint8_t* sr = scale + static_cast<size_t>(tok) * (K >> 4);
  __nv_bfloat16* orow = out + static_cast<size_t>(m) * K;

  extern __shared__ float smem_vals[];
  __shared__ float red[8];

  float sq = 0.0f;
  for (int col = threadIdx.x; col < K; col += blockDim.x) {
    uint8_t byte = qr[col >> 1];
    uint8_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0Fu);
    float sc = decode_ue4m3(sr[col >> 4]);
    float val = decode_e2m1(nib) * sc * w_pts;
    smem_vals[col] = val;
    sq += val * val;
  }
  float total_sq = block_sum_256(sq, red);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
  for (int col = threadIdx.x; col < K; col += blockDim.x) {
    orow[col] = __float2bfloat16_rn(smem_vals[col] * inv_rms);
  }
}

__global__ void post_norm_res_add_fp32w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ res_out,
    int M, int K, float eps) {
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  const __nv_bfloat16* rr = res_in + static_cast<size_t>(m) * K;
  __nv_bfloat16* orow = res_out + static_cast<size_t>(m) * K;

  __shared__ float red[8];
  float sq = 0.0f;
  for (int col = threadIdx.x; col < K; col += blockDim.x) {
    float v = __bfloat162float(xr[col]);
    sq += v * v;
  }
  float total_sq = block_sum_256(sq, red);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
  for (int col = threadIdx.x; col < K; col += blockDim.x) {
    float normed = __bfloat162float(xr[col]) * inv_rms * w[col];
    float nbf = __bfloat162float(__float2bfloat16_rn(normed));
    orow[col] = __float2bfloat16_rn(__bfloat162float(rr[col]) + nbf);
  }
}

__global__ void qk_norm_rope_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int M) {
  // Grid: x = Hq + 2*Hkv (36), y = M. Block = 128 (one thread per D element).
  int h_idx = blockIdx.x;
  int m = blockIdx.y;
  int d = threadIdx.x;
  if (m >= M) return;

  const __nv_bfloat16* row = qkv + static_cast<size_t>(m) * kTargetQkvOut;
  int pos = positions[m];
  int slot = is_ring ? (pos % cache_cap) : pos;

  __shared__ float smem4[4];
  __shared__ float sh_vals[kTargetHeadDim];

  if (h_idx < kTargetHeads) {
    // Q head
    float x = __bfloat162float(row[h_idx * kTargetHeadDim + d]);
    float sq = block_sum_128(x * x, smem4);
    float inv_rms = rsqrtf(sq / static_cast<float>(kTargetHeadDim) + kTargetNormEps);
    // Match model.py: q_norm -> scale_query (FP32) -> round to BF16 -> RoPE (FP32) -> BF16.
    float q_scaled = __bfloat162float(__float2bfloat16_rn(x * inv_rms * kTargetQScale));
    if (use_rope) {
      sh_vals[d] = q_scaled;
      __syncthreads();
      int pair = d >> 1;
      float freq = static_cast<float>(pos) * inv_freq[pair];
      float cs = cosf(freq), sn = sinf(freq);
      float x0 = sh_vals[pair * 2];
      float x1 = sh_vals[pair * 2 + 1];
      q_scaled = (d & 1) ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
    }
    q_out[(static_cast<size_t>(m) * kTargetHeads + h_idx) * kTargetHeadDim + d] =
        __float2bfloat16_rn(q_scaled);
  } else if (h_idx < kTargetHeads + kTargetKvHeads) {
    // K head
    int kvh = h_idx - kTargetHeads;
    float x = __bfloat162float(row[kTargetQDim + kvh * kTargetHeadDim + d]);
    float sq = block_sum_128(x * x, smem4);
    float inv_rms = rsqrtf(sq / static_cast<float>(kTargetHeadDim) + kTargetNormEps);
    float kn = __bfloat162float(__float2bfloat16_rn(x * inv_rms));
    if (use_rope) {
      sh_vals[d] = kn;
      __syncthreads();
      int pair = d >> 1;
      float freq = static_cast<float>(pos) * inv_freq[pair];
      float cs = cosf(freq), sn = sinf(freq);
      float x0 = sh_vals[pair * 2];
      float x1 = sh_vals[pair * 2 + 1];
      kn = (d & 1) ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
    }
    k_cache[(static_cast<size_t>(kvh) * cache_cap + slot) * kTargetHeadDim + d] =
        __float2bfloat16_rn(kn);
  } else {
    // V head
    int kvh = h_idx - (kTargetHeads + kTargetKvHeads);
    v_cache[(static_cast<size_t>(kvh) * cache_cap + slot) * kTargetHeadDim + d] =
        row[kTargetQDim + kTargetKvDim + kvh * kTargetHeadDim + d];
  }
}

__global__ void sdpa_dense_og_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    __nv_bfloat16* __restrict__ out,
    int M) {
  int h = blockIdx.x;
  int m = blockIdx.y;
  int d = threadIdx.x;
  if (h >= kTargetHeads || m >= M) return;

  int kvh = h / (kTargetHeads / kTargetKvHeads);  // GQA 16:1
  int q_pos = positions[m];
  int start_pos = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;

  float qd = __bfloat162float(q[(static_cast<size_t>(m) * kTargetHeads + h) * kTargetHeadDim + d]);
  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kTargetHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kTargetHeadDim;

  __shared__ float smem4[4];
  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc = 0.0f;

  for (int p = start_pos; p <= q_pos; ++p) {
    int slot = is_ring ? (p % cache_cap) : p;
    float kd = __bfloat162float(kh_base[static_cast<size_t>(slot) * kTargetHeadDim + d]);
    float score = block_sum_128(qd * kd, smem4) * kTargetAttnScale;
    float m_new = fmaxf(m_i, score);
    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    float beta = expf(score - m_new);
    float vd = __bfloat162float(vh_base[static_cast<size_t>(slot) * kTargetHeadDim + d]);
    acc = acc * alpha + beta * vd;
    l_i = l_i * alpha + beta;
    m_i = m_new;
  }

  float y = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
  // Fuse sigmoid(OG) * attn_output. OG starts at offset Q + 2*KV = 4608.
  float og = __bfloat162float(
      qkv_out[static_cast<size_t>(m) * kTargetQkvOut + kTargetQDim + 2 * kTargetKvDim +
              h * kTargetHeadDim + d]);
  float gate = 1.0f / (1.0f + expf(-og));
  out[static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d] =
      __float2bfloat16_rn(y * gate);
}

__global__ void softcap_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V,
    float mult,
    float cap,
    int32_t* __restrict__ out_token_id) {
  // Single block of 256 threads for Phase 0 argmax (tanh is strictly monotonic,
  // so argmax of softcap(logits * mult) == argmax of logits when mult > 0).
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float raw = __bfloat162float(logits[i]);
    float sc = tanhf(raw * mult / cap) * cap;
    if (sc > best_v) {
      best_v = sc;
      best_i = i;
    }
  }
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) { bv[wid] = best_v; bi[wid] = best_i; }
  __syncthreads();
  if (wid == 0) {
    float fv = (lane < 8) ? bv[lane] : -INFINITY;
    int32_t fi = (lane < 8) ? bi[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
      int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
      if (ov > fv || (ov == fv && oi < fi)) {
        fv = ov;
        fi = oi;
      }
    }
    if (lane == 0) out_token_id[0] = fi;
  }
}

}  // namespace

cudaError_t embed_nvfp4_gather_rmsnorm(
    const int32_t* token_ids,
    const uint8_t* embed_qdata,
    const uint8_t* embed_scale,
    const float* embed_w_pts_opt,
    __nv_bfloat16* out_bf16,
    int M, int K, float eps, cudaStream_t stream) {
  if (!token_ids || !embed_qdata || !embed_scale || !out_bf16 || M <= 0) {
    return cudaErrorInvalidValue;
  }
  size_t smem = static_cast<size_t>(K) * sizeof(float);
  embed_nvfp4_gather_rmsnorm_kernel<<<static_cast<unsigned>(M), 256, smem, stream>>>(
      token_ids, embed_qdata, embed_scale, embed_w_pts_opt, out_bf16, M, K, eps);
  return cudaGetLastError();
}

cudaError_t post_norm_res_add_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* weight_fp32,
    __nv_bfloat16* residual_out,
    int M, int K, float eps, cudaStream_t stream) {
  if (!x || !residual_in || !weight_fp32 || !residual_out || M <= 0) {
    return cudaErrorInvalidValue;
  }
  post_norm_res_add_fp32w_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      x, residual_in, weight_fp32, residual_out, M, K, eps);
  return cudaGetLastError();
}

cudaError_t qk_norm_rope_kv_write_bf16(
    const __nv_bfloat16* qkv_out,
    const int32_t* positions,
    const float* inv_freq_opt,
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int M, cudaStream_t stream) {
  if (!qkv_out || !positions || !q_out || !k_cache || !v_cache || M <= 0) {
    return cudaErrorInvalidValue;
  }
  if (use_rope && !inv_freq_opt) return cudaErrorInvalidValue;
  dim3 grid(kTargetHeads + 2 * kTargetKvHeads, static_cast<unsigned>(M));
  qk_norm_rope_kv_write_bf16_kernel<<<grid, kTargetHeadDim, 0, stream>>>(
      qkv_out, positions, inv_freq_opt, use_rope, is_ring, cache_cap,
      q_out, k_cache, v_cache, M);
  return cudaGetLastError();
}

cudaError_t sdpa_dense_og_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    __nv_bfloat16* out,
    int M, cudaStream_t stream) {
  if (!q || !qkv_out || !k_cache || !v_cache || !positions || !out || M <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(kTargetHeads, static_cast<unsigned>(M));
  sdpa_dense_og_bf16_kernel<<<grid, kTargetHeadDim, 0, stream>>>(
      q, qkv_out, k_cache, v_cache, positions, is_ring, cache_cap, window_size, out, M);
  return cudaGetLastError();
}

cudaError_t softcap_argmax_bf16(
    const __nv_bfloat16* logits,
    int V,
    float mult,
    float cap,
    int32_t* out_token_id,
    cudaStream_t stream) {
  if (!logits || !out_token_id || V <= 0) return cudaErrorInvalidValue;
  softcap_argmax_bf16_kernel<<<1, 256, 0, stream>>>(logits, V, mult, cap, out_token_id);
  return cudaGetLastError();
}

}  // namespace glimmer::cuda
