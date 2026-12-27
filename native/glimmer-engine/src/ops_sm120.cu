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

__device__ __forceinline__ float block_sum_512(float v, float* smem16) {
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

__device__ __forceinline__ float block_max_512(float v, float* smem16) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  if (lane == 0) smem16[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 16) ? smem16[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, off));
    if (lane == 0) smem16[0] = x;
  }
  __syncthreads();
  return smem16[0];
}

__device__ __forceinline__ uint8_t ops_cvt_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t out;
  asm volatile(
      "{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\ncvt.u32.u8 %0, r;\n}\n"
      : "=r"(out)
      : "f"(a), "f"(b));
  return static_cast<uint8_t>(out & 0xFFu);
#else
  (void)a; (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ uint8_t ops_f32_to_ue4m3(float x) {
  __nv_fp8_e4m3 f(fminf(fmaxf(x, 0.0f), 448.0f));
  return static_cast<uint8_t>(f.__x & 0x7Fu);
}

__device__ __forceinline__ float ops_ue4m3_to_f32(uint8_t u) {
  __nv_fp8_e4m3 f;
  f.__x = static_cast<uint8_t>(u & 0x7Fu);
  return static_cast<float>(f);
}

__global__ void post_norm_res_add_rmsnorm_to_fp8_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ tap_out,
    int tap_stride_elems,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    float post_eps,
    float next_eps) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  constexpr int K = kTargetDim;
  constexpr int n_blocks16 = K >> 4;  // 416 <= 512
  __shared__ float red[16];

  float vals[16];
  float sq1 = 0.0f;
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
      sq1 += f0.x * f0.x + f0.y * f0.y;
      float2 f1 = __bfloat1622float2(xb1[j]);
      vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
      sq1 += f1.x * f1.x + f1.y * f1.y;
    }
  }
  float inv_post = rsqrtf(block_sum_512(sq1, red) / static_cast<float>(K) + post_eps);

  float sq2 = 0.0f;
  if (b < n_blocks16) {
    const __nv_bfloat16* rr = res_in + static_cast<size_t>(m) * K + col;
    uint4 rv0 = *reinterpret_cast<const uint4*>(rr);
    uint4 rv1 = *reinterpret_cast<const uint4*>(rr + 8);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
    float4 pw0 = *reinterpret_cast<const float4*>(post_w + col);
    float4 pw1 = *reinterpret_cast<const float4*>(post_w + col + 4);
    float4 pw2 = *reinterpret_cast<const float4*>(post_w + col + 8);
    float4 pw3 = *reinterpret_cast<const float4*>(post_w + col + 12);
    float pw[16] = {
        pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
        pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w,
    };
    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 r0 = __bfloat1622float2(rb0[j]);
      float n0x = __bfloat162float(__float2bfloat16_rn(vals[j * 2 + 0] * inv_post * pw[j * 2 + 0]));
      float n0y = __bfloat162float(__float2bfloat16_rn(vals[j * 2 + 1] * inv_post * pw[j * 2 + 1]));
      ob0[j] = __floats2bfloat162_rn(r0.x + n0x, r0.y + n0y);
      float2 h0 = __bfloat1622float2(ob0[j]);
      vals[j * 2 + 0] = h0.x; vals[j * 2 + 1] = h0.y;
      sq2 += h0.x * h0.x + h0.y * h0.y;

      float2 r1 = __bfloat1622float2(rb1[j]);
      float n1x = __bfloat162float(__float2bfloat16_rn(vals[8 + j * 2 + 0] * inv_post * pw[8 + j * 2 + 0]));
      float n1y = __bfloat162float(__float2bfloat16_rn(vals[8 + j * 2 + 1] * inv_post * pw[8 + j * 2 + 1]));
      ob1[j] = __floats2bfloat162_rn(r1.x + n1x, r1.y + n1y);
      float2 h1 = __bfloat1622float2(ob1[j]);
      vals[8 + j * 2 + 0] = h1.x; vals[8 + j * 2 + 1] = h1.y;
      sq2 += h1.x * h1.x + h1.y * h1.y;
    }
    uint4 out0 = *reinterpret_cast<const uint4*>(ob0);
    uint4 out1 = *reinterpret_cast<const uint4*>(ob1);
    __nv_bfloat16* orow = res_out + static_cast<size_t>(m) * K + col;
    *reinterpret_cast<uint4*>(orow) = out0;
    *reinterpret_cast<uint4*>(orow + 8) = out1;
    if (tap_out) {
      __nv_bfloat16* trow = tap_out + static_cast<size_t>(m) * tap_stride_elems + col;
      *reinterpret_cast<uint4*>(trow) = out0;
      *reinterpret_cast<uint4*>(trow + 8) = out1;
    }
  }
  float inv_next = rsqrtf(block_sum_512(sq2, red) / static_cast<float>(K) + next_eps);

  float amax = 0.0f;
  if (b < n_blocks16) {
    float4 nw0 = *reinterpret_cast<const float4*>(next_w + col);
    float4 nw1 = *reinterpret_cast<const float4*>(next_w + col + 4);
    float4 nw2 = *reinterpret_cast<const float4*>(next_w + col + 8);
    float4 nw3 = *reinterpret_cast<const float4*>(next_w + col + 12);
    float nw[16] = {
        nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w,
        nw2.x, nw2.y, nw2.z, nw2.w, nw3.x, nw3.y, nw3.z, nw3.w,
    };
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      vals[j] = vals[j] * inv_next * nw[j];
      amax = fmaxf(amax, fabsf(vals[j]));
    }
  }
  float row_max = fmaxf(block_max_512(amax, red), 1e-12f);
  float inv_sc = 240.0f / row_max;
  if (b == 0) out_sc[m] = row_max / 240.0f;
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

__global__ void post_norm_res_add_rmsnorm_to_nvfp4_k6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ act_gs_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    float post_eps,
    float next_eps) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  constexpr int K = kTargetDim;
  constexpr int n_blocks16 = K >> 4;  // 416 <= 512
  __shared__ float red[16];
  float act_gs = act_gs_ptr ? act_gs_ptr[0] : 1.0f;

  float vals[16];
  float sq1 = 0.0f;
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
      sq1 += f0.x * f0.x + f0.y * f0.y;
      float2 f1 = __bfloat1622float2(xb1[j]);
      vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
      sq1 += f1.x * f1.x + f1.y * f1.y;
    }
  }
  float inv_post = rsqrtf(block_sum_512(sq1, red) / static_cast<float>(K) + post_eps);

  float sq2 = 0.0f;
  if (b < n_blocks16) {
    const __nv_bfloat16* rr = res_in + static_cast<size_t>(m) * K + col;
    uint4 rv0 = *reinterpret_cast<const uint4*>(rr);
    uint4 rv1 = *reinterpret_cast<const uint4*>(rr + 8);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
    float4 pw0 = *reinterpret_cast<const float4*>(post_w + col);
    float4 pw1 = *reinterpret_cast<const float4*>(post_w + col + 4);
    float4 pw2 = *reinterpret_cast<const float4*>(post_w + col + 8);
    float4 pw3 = *reinterpret_cast<const float4*>(post_w + col + 12);
    float pw[16] = {
        pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
        pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w,
    };
    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 r0 = __bfloat1622float2(rb0[j]);
      float n0x = __bfloat162float(__float2bfloat16_rn(vals[j * 2 + 0] * inv_post * pw[j * 2 + 0]));
      float n0y = __bfloat162float(__float2bfloat16_rn(vals[j * 2 + 1] * inv_post * pw[j * 2 + 1]));
      ob0[j] = __floats2bfloat162_rn(r0.x + n0x, r0.y + n0y);
      float2 h0 = __bfloat1622float2(ob0[j]);
      vals[j * 2 + 0] = h0.x; vals[j * 2 + 1] = h0.y;
      sq2 += h0.x * h0.x + h0.y * h0.y;

      float2 r1 = __bfloat1622float2(rb1[j]);
      float n1x = __bfloat162float(__float2bfloat16_rn(vals[8 + j * 2 + 0] * inv_post * pw[8 + j * 2 + 0]));
      float n1y = __bfloat162float(__float2bfloat16_rn(vals[8 + j * 2 + 1] * inv_post * pw[8 + j * 2 + 1]));
      ob1[j] = __floats2bfloat162_rn(r1.x + n1x, r1.y + n1y);
      float2 h1 = __bfloat1622float2(ob1[j]);
      vals[8 + j * 2 + 0] = h1.x; vals[8 + j * 2 + 1] = h1.y;
      sq2 += h1.x * h1.x + h1.y * h1.y;
    }
    __nv_bfloat16* orow = res_out + static_cast<size_t>(m) * K + col;
    *reinterpret_cast<uint4*>(orow) = *reinterpret_cast<const uint4*>(ob0);
    *reinterpret_cast<uint4*>(orow + 8) = *reinterpret_cast<const uint4*>(ob1);
  }
  float inv_next = rsqrtf(block_sum_512(sq2, red) / static_cast<float>(K) + next_eps);

  if (b < n_blocks16) {
    float4 nw0 = *reinterpret_cast<const float4*>(next_w + col);
    float4 nw1 = *reinterpret_cast<const float4*>(next_w + col + 4);
    float4 nw2 = *reinterpret_cast<const float4*>(next_w + col + 8);
    float4 nw3 = *reinterpret_cast<const float4*>(next_w + col + 12);
    float nw[16] = {
        nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w,
        nw2.x, nw2.y, nw2.z, nw2.w, nw3.x, nw3.y, nw3.z, nw3.w,
    };
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      vals[j] = vals[j] * inv_next * nw[j];
      amax = fmaxf(amax, fabsf(vals[j]));
    }
    uint8_t sc_u8 = ops_f32_to_ue4m3((amax * (1.0f / 6.0f)) * act_gs);
    float sc_f = ops_ue4m3_to_f32(sc_u8);
    float inv_sc = (sc_f > 0.0f) ? (act_gs / sc_f) : 0.0f;
    uint8_t p8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      p8[j] = ops_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
    }
    *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (b << 3)) =
        *reinterpret_cast<const uint2*>(p8);
    out_sc[static_cast<size_t>(m) * n_blocks16 + b] = sc_u8;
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
  // 4 warps per block = 4 heads/block; zero __syncthreads(), pure warp shuffle, 4 BF16/lane.
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int h_idx = blockIdx.x * 4 + wid;
  int m = blockIdx.y;
  if (h_idx >= kTargetHeads + 2 * kTargetKvHeads || m >= M) return;

  const __nv_bfloat16* row = qkv + static_cast<size_t>(m) * kTargetQkvOut;
  int pos = positions[m];
  int slot = is_ring ? (pos % cache_cap) : pos;
  int d0 = lane * 4;

  if (h_idx < kTargetHeads) {
    uint2 raw = *reinterpret_cast<const uint2*>(row + h_idx * kTargetHeadDim + d0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    float inv_rms = rsqrtf(sq / static_cast<float>(kTargetHeadDim) + kTargetNormEps);
    __nv_bfloat162 s0 = __floats2bfloat162_rn(f0.x * inv_rms * kTargetQScale, f0.y * inv_rms * kTargetQScale);
    __nv_bfloat162 s1 = __floats2bfloat162_rn(f1.x * inv_rms * kTargetQScale, f1.y * inv_rms * kTargetQScale);
    if (use_rope) {
      f0 = __bfloat1622float2(s0);
      f1 = __bfloat1622float2(s1);
      float sn0, cs0, sn1, cs1;
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 0], &sn0, &cs0);
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 1], &sn1, &cs1);
      s0 = __floats2bfloat162_rn(f0.x * cs0 - f0.y * sn0, f0.x * sn0 + f0.y * cs0);
      s1 = __floats2bfloat162_rn(f1.x * cs1 - f1.y * sn1, f1.x * sn1 + f1.y * cs1);
    }
    __nv_bfloat162 out2[2] = {s0, s1};
    *reinterpret_cast<uint2*>(
        q_out + (static_cast<size_t>(m) * kTargetHeads + h_idx) * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  } else if (h_idx < kTargetHeads + kTargetKvHeads) {
    int kvh = h_idx - kTargetHeads;
    uint2 raw = *reinterpret_cast<const uint2*>(row + kTargetQDim + kvh * kTargetHeadDim + d0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    float inv_rms = rsqrtf(sq / static_cast<float>(kTargetHeadDim) + kTargetNormEps);
    __nv_bfloat162 s0 = __floats2bfloat162_rn(f0.x * inv_rms, f0.y * inv_rms);
    __nv_bfloat162 s1 = __floats2bfloat162_rn(f1.x * inv_rms, f1.y * inv_rms);
    if (use_rope) {
      f0 = __bfloat1622float2(s0);
      f1 = __bfloat1622float2(s1);
      float sn0, cs0, sn1, cs1;
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 0], &sn0, &cs0);
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 1], &sn1, &cs1);
      s0 = __floats2bfloat162_rn(f0.x * cs0 - f0.y * sn0, f0.x * sn0 + f0.y * cs0);
      s1 = __floats2bfloat162_rn(f1.x * cs1 - f1.y * sn1, f1.x * sn1 + f1.y * cs1);
    }
    __nv_bfloat162 out2[2] = {s0, s1};
    *reinterpret_cast<uint2*>(
        k_cache + (static_cast<size_t>(kvh) * cache_cap + slot) * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  } else {
    int kvh = h_idx - (kTargetHeads + kTargetKvHeads);
    *reinterpret_cast<uint2*>(
        v_cache + (static_cast<size_t>(kvh) * cache_cap + slot) * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(row + kTargetQDim + kTargetKvDim + kvh * kTargetHeadDim + d0);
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
  // Warp-cooperative GQA SDPA:
  //   Grid: x = 4 (2 KV heads * 2 groups of 8 Q heads), y = M -> 64 blocks at M=16 (1 wave on 84 SMs).
  //   Block: 256 threads (8 warps, 1 warp per Q head sharing the same KV tile in smem!).
  constexpr int TILE_K = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  int grp = blockIdx.x;
  int m = blockIdx.y;
  if (m >= M) return;
  int kvh = grp >> 1;
  int h_half = grp & 1;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int h = kvh * 16 + h_half * 8 + wid;
  int d0 = lane * 4;

  int q_pos = positions[m];
  int start_pos = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;

  uint2 qr = *reinterpret_cast<const uint2*>(
      q + (static_cast<size_t>(m) * kTargetHeads + h) * kTargetHeadDim + d0);
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
  float2 qf0 = __bfloat1622float2(qb[0]);
  float2 qf1 = __bfloat1622float2(qb[1]);
  const float q_scale = kTargetAttnScale * kLog2E;
  float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale, q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  const __nv_bfloat16* kh_base = k_cache + static_cast<size_t>(kvh) * cache_cap * kTargetHeadDim;
  const __nv_bfloat16* vh_base = v_cache + static_cast<size_t>(kvh) * cache_cap * kTargetHeadDim;

  __shared__ __nv_bfloat16 sK[TILE_K][kTargetHeadDim];
  __shared__ __nv_bfloat16 sV[TILE_K][kTargetHeadDim];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int tile_start = start_pos; tile_start <= q_pos; tile_start += TILE_K) {
    int tile_len = min(TILE_K, q_pos - tile_start + 1);
    // Cooperative uint4 loads: 16 uint4s per row (128 BF16), 256 threads load 16 rows/iter.
    for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
      int t = idx >> 4;
      int c8 = (idx & 15) << 3;
      int p = tile_start + t;
      int slot = is_ring ? (p % cache_cap) : p;
      *reinterpret_cast<uint4*>(&sK[t][c8]) =
          *reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(slot) * kTargetHeadDim + c8);
      *reinterpret_cast<uint4*>(&sV[t][c8]) =
          *reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(slot) * kTargetHeadDim + c8);
    }
    __syncthreads();

    for (int t = 0; t < tile_len; ++t) {
      uint2 kv = *reinterpret_cast<const uint2*>(&sK[t][d0]);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      float2 kf0 = __bfloat1622float2(kb[0]);
      float2 kf1 = __bfloat1622float2(kb[1]);
      float score = warp_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
      float m_new = fmaxf(m_i, score);
      float alpha = exp2f(m_i - m_new);
      float beta = exp2f(score - m_new);
      uint2 vv = *reinterpret_cast<const uint2*>(&sV[t][d0]);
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
    __syncthreads();
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  uint2 ogv = *reinterpret_cast<const uint2*>(
      qkv_out + static_cast<size_t>(m) * kTargetQkvOut + kTargetQDim + 2 * kTargetKvDim +
      h * kTargetHeadDim + d0);
  const __nv_bfloat162* ogb = reinterpret_cast<const __nv_bfloat162*>(&ogv);
  float2 og0 = __bfloat1622float2(ogb[0]);
  float2 og1 = __bfloat1622float2(ogb[1]);
  __nv_bfloat162 out2[2] = {
      __floats2bfloat162_rn(acc0 * inv_l / (1.0f + expf(-og0.x)),
                            acc1 * inv_l / (1.0f + expf(-og0.y))),
      __floats2bfloat162_rn(acc2 * inv_l / (1.0f + expf(-og1.x)),
                            acc3 * inv_l / (1.0f + expf(-og1.y))),
  };
  *reinterpret_cast<uint2*>(
      out + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
      *reinterpret_cast<const uint2*>(out2);
}

__global__ void argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int M, int V, int stride_v,
    int32_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* row = logits + static_cast<size_t>(m) * stride_v;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  int n_vec = V >> 3;
  for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
    int col = i << 3;
    uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b2[j]);
      if (f.x > best_v) { best_v = f.x; best_i = col + j * 2; }
      if (f.y > best_v) { best_v = f.y; best_i = col + j * 2 + 1; }
    }
  }
  for (int col = (n_vec << 3) + threadIdx.x; col < V; col += blockDim.x) {
    float f = __bfloat162float(row[col]);
    if (f > best_v) { best_v = f; best_i = col; }
  }
  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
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
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) out_ids[m] = fi;
  }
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

cudaError_t post_norm_res_add_rmsnorm_to_fp8_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* post_weight_fp32,
    const float* next_weight_fp32,
    __nv_bfloat16* residual_out,
    __nv_bfloat16* tap_out_opt,
    int tap_stride_elems,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M, int K, float post_eps, float next_eps, cudaStream_t stream) {
  if (!x || !residual_in || !post_weight_fp32 || !next_weight_fp32 || !residual_out ||
      !out_fp8 || !out_sc || M <= 0 || K != kTargetDim) {
    return cudaErrorInvalidValue;
  }
  post_norm_res_add_rmsnorm_to_fp8_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, residual_in, post_weight_fp32, next_weight_fp32, residual_out,
      tap_out_opt, tap_stride_elems, out_fp8, out_sc, post_eps, next_eps);
  return cudaGetLastError();
}

cudaError_t post_norm_res_add_rmsnorm_to_nvfp4_fp32w(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_in,
    const float* post_weight_fp32,
    const float* next_weight_fp32,
    __nv_bfloat16* residual_out,
    const float* act_gs_ptr,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M, int K, float post_eps, float next_eps, cudaStream_t stream) {
  if (!x || !residual_in || !post_weight_fp32 || !next_weight_fp32 || !residual_out ||
      !out_fp4 || !out_sc || M <= 0 || K != kTargetDim) {
    return cudaErrorInvalidValue;
  }
  post_norm_res_add_rmsnorm_to_nvfp4_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, residual_in, post_weight_fp32, next_weight_fp32, residual_out,
      act_gs_ptr, out_fp4, out_sc, post_eps, next_eps);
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
  dim3 grid((kTargetHeads + 2 * kTargetKvHeads + 3) / 4, static_cast<unsigned>(M));
  qk_norm_rope_kv_write_bf16_kernel<<<grid, 128, 0, stream>>>(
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
  dim3 grid(kTargetKvHeads * 2, static_cast<unsigned>(M));
  sdpa_dense_og_bf16_kernel<<<grid, 256, 0, stream>>>(
      q, qkv_out, k_cache, v_cache, positions, is_ring, cache_cap, window_size, out, M);
  return cudaGetLastError();
}

cudaError_t argmax_bf16(
    const __nv_bfloat16* logits, int M, int V, int stride_v,
    int32_t* out_ids, cudaStream_t stream) {
  if (!logits || !out_ids || M <= 0 || V <= 0) return cudaErrorInvalidValue;
  argmax_bf16_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      logits, M, V, stride_v, out_ids);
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
