#include "smiddy/ops_sm120.h"
#include "smiddy/marlin_sm120.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdlib>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace smiddy::cuda {

namespace {

__device__ __forceinline__ float decode_e2m1(uint8_t nibble) {
  uint32_t b = static_cast<uint32_t>(nibble & 0x0Fu);
  uint32_t h_lo = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 0x07u) << 4)) | ((b & 0x08u) << 12);
  __half h = *reinterpret_cast<const __half*>(&h_lo);
  return __half2float(h);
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
  auto enc = [](float x) -> uint8_t {
    uint8_t s = signbit(x) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t m = (ax <= 0.25f) ? 0u : ((ax < 0.75f) ? 1u : ((ax <= 1.25f) ? 2u :
                ((ax < 1.75f) ? 3u : ((ax <= 2.5f) ? 4u : ((ax < 3.5f) ? 5u :
                ((ax <= 5.0f) ? 6u : 7u))))));
    return s | m;
  };
  return static_cast<uint8_t>(enc(a) | (enc(b) << 4));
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

__device__ __forceinline__ uint32_t ops_cvt_e2m1x2_to_f16x2_u32(uint8_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t h2;
  asm(
      "{ .reg .b8 x; cvt.u8.u32 x, %1; cvt.rn.f16x2.e2m1x2 %0, x; }\n"
      : "=r"(h2)
      : "r"(static_cast<uint32_t>(b)));
  return h2;
#else
  // Bit-exact register-only E2M1x2 -> FP16x2 via prmt.b32 (zero .global LUT loads, zero FTZ hazard).
  uint32_t bu = static_cast<uint32_t>(b);
  uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((bu & 0x07u) << 4) | ((bu & 0x70u) << 8));
  uint32_t sgn = ((bu & 0x08u) << 12) | ((bu & 0x80u) << 24);
  return mag | sgn;
#endif
}

static constexpr float kK8Scale = 16.0f;
static constexpr float kK8InvScale = 1.0f / 16.0f;

__device__ __forceinline__ uint16_t ops_cvt_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out;
  asm volatile(
      "{\n.reg .b16 r;\ncvt.rn.satfinite.e4m3x2.f32 r, %2, %1;\ncvt.u32.u16 %0, r;\n}\n"
      : "=r"(out)
      : "f"(a), "f"(b));
  return static_cast<uint16_t>(out & 0xFFFFu);
#else
  __nv_fp8_e4m3 fa(fminf(fmaxf(a, -448.0f), 448.0f));
  __nv_fp8_e4m3 fb(fminf(fmaxf(b, -448.0f), 448.0f));
  return static_cast<uint16_t>(fa.__x) | (static_cast<uint16_t>(fb.__x) << 8);
#endif
}

__device__ __forceinline__ uint32_t ops_cvt_e4m3x2_to_f16x2_u32(uint32_t b2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2;
  asm(
      "{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }\n"
      : "=r"(h2)
      : "r"(b2));
  return h2;
#else
  // Exact branchless E4M3x2 -> FP16x2 (all normals + subnormals; 39 PTX vs 121 in __nv_cvt_fp8x2_to_halfraw2).
  uint32_t u0 = b2 & 0x7Fu, u1 = (b2 >> 8) & 0x7Fu;
  uint32_t m0 = (u0 >= 8u), m1 = (u1 >= 8u);
  uint32_t x = ((u0 << 7) + (m0 ? 0x2000u : 0x2400u)) | (((u1 << 7) + (m1 ? 0x2000u : 0x2400u)) << 16);
  uint32_t s = (m0 ? 0u : 0x2400u) | ((m1 ? 0u : 0x2400u) << 16);
  __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&x), *reinterpret_cast<const __half2*>(&s));
  uint32_t sgn = ((b2 & 0x80u) << 8) | ((b2 & 0x8000u) << 16);
  return (*reinterpret_cast<const uint32_t*>(&r)) | sgn;
#endif
}

__device__ __forceinline__ void ops_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ops_mma_f16_m16n8k16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ops_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ops_ldm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ops_ldm_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ float2 ops_cvt_e2m1x2_to_f2(uint8_t b) {
  uint32_t h2 = ops_cvt_e2m1x2_to_f16x2_u32(b);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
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
    float next_eps,
    float fp8_max,
    int K) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  const int n_blocks16 = K >> 4;  // <= 512 for K <= 8192
  __shared__ float red1[16];
  __shared__ float red2[16];
  __shared__ float red3[16];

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
  float inv_post = rsqrtf(block_sum_512(sq1, red1) / static_cast<float>(K) + post_eps);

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
  float inv_next = rsqrtf(block_sum_512(sq2, red2) / static_cast<float>(K) + next_eps);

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
  float row_max = fmaxf(block_max_512(amax, red3), 1e-12f);
  float inv_sc = fp8_max / row_max;
  if (b == 0) out_sc[m] = row_max / fp8_max;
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
    float next_eps,
    int K) {
  int m = blockIdx.x;
  int b = threadIdx.x;
  const int n_blocks16 = K >> 4;  // <= 512 for K <= 8192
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
    int M,
    bool out_f16 = false) {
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
  float og_x = acc0 * inv_l / (1.0f + expf(-og0.x));
  float og_y = acc1 * inv_l / (1.0f + expf(-og0.y));
  float og_z = acc2 * inv_l / (1.0f + expf(-og1.x));
  float og_w = acc3 * inv_l / (1.0f + expf(-og1.y));
  if (out_f16) {
    __half2 h2[2] = {
        __floats2half2_rn(fminf(fmaxf(og_x, -65504.0f), 65504.0f),
                          fminf(fmaxf(og_y, -65504.0f), 65504.0f)),
        __floats2half2_rn(fminf(fmaxf(og_z, -65504.0f), 65504.0f),
                          fminf(fmaxf(og_w, -65504.0f), 65504.0f)),
    };
    *reinterpret_cast<uint2*>(
        reinterpret_cast<__half*>(out) + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(h2);
  } else {
    __nv_bfloat162 out2[2] = {
        __floats2bfloat162_rn(og_x, og_y),
        __floats2bfloat162_rn(og_z, og_w),
    };
    *reinterpret_cast<uint2*>(
        out + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  }
}

template <bool K_FP8 = false>
__global__ void qk_norm_rope_kv_write_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* __restrict__ q_out,
    uint8_t* __restrict__ k_q_cache,
    uint8_t* __restrict__ k_s_cache,
    uint8_t* __restrict__ v_q_cache,
    uint8_t* __restrict__ v_s_cache,
    int M,
    int kv_slot_base,
    const int32_t* d_kv_slot_base = nullptr) {
  // 4 warps/block = 4 heads/block; zero smem, zero __syncthreads().
  // 4 adjacent lanes (lane & ~3) hold exactly 16 elements = 1 NVFP4 scale block!
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int h_idx = blockIdx.x * 4 + wid;
  int m = blockIdx.y;
  if (h_idx >= kTargetHeads + 2 * kTargetKvHeads || m >= M) return;

  const __nv_bfloat16* row = qkv + static_cast<size_t>(m) * kTargetQkvOut;
  int pos = positions[m];
  int slot_base = d_kv_slot_base ? *d_kv_slot_base : kv_slot_base;
  int raw_slot = (slot_base >= 0) ? (slot_base + m) : pos;
  int slot = is_ring ? (raw_slot % cache_cap) : raw_slot;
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
    f0 = __bfloat1622float2(s0);
    f1 = __bfloat1622float2(s1);
    if (use_rope) {
      float sn0, cs0, sn1, cs1;
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 0], &sn0, &cs0);
      __sincosf(static_cast<float>(pos) * inv_freq[lane * 2 + 1], &sn1, &cs1);
      float x0 = f0.x * cs0 - f0.y * sn0, y0 = f0.x * sn0 + f0.y * cs0;
      float x1 = f1.x * cs1 - f1.y * sn1, y1 = f1.x * sn1 + f1.y * cs1;
      f0 = make_float2(x0, y0);
      f1 = make_float2(x1, y1);
    }
    if constexpr (K_FP8) {
      uint16_t p0 = ops_cvt_f32x2_to_e4m3x2(f0.x * kK8Scale, f0.y * kK8Scale);
      uint16_t p1 = ops_cvt_f32x2_to_e4m3x2(f1.x * kK8Scale, f1.y * kK8Scale);
      size_t k_base = (static_cast<size_t>(kvh) * cache_cap + slot) * 128;
      *reinterpret_cast<uint32_t*>(k_q_cache + k_base + lane * 4) =
          static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    } else {
      float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      uint8_t sc_u8 = ops_f32_to_ue4m3(amax * (1.0f / 6.0f));
      float sc_f = ops_ue4m3_to_f32(sc_u8);
      float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      uint8_t p0 = ops_cvt_f32x2_to_e2m1x2(f0.x * inv_sc, f0.y * inv_sc);
      uint8_t p1 = ops_cvt_f32x2_to_e2m1x2(f1.x * inv_sc, f1.y * inv_sc);
      size_t q_base = (static_cast<size_t>(kvh) * cache_cap + slot) * 64;
      size_t s_base = (static_cast<size_t>(kvh) * cache_cap + slot) * 8;
      *reinterpret_cast<uint16_t*>(k_q_cache + q_base + lane * 2) =
          static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);
      if ((lane & 3) == 0) k_s_cache[s_base + (lane >> 2)] = sc_u8;
    }
  } else {
    int kvh = h_idx - (kTargetHeads + kTargetKvHeads);
    uint2 raw = *reinterpret_cast<const uint2*>(row + kTargetQDim + kTargetKvDim + kvh * kTargetHeadDim + d0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t sc_u8 = ops_f32_to_ue4m3(amax * (1.0f / 6.0f));
    float sc_f = ops_ue4m3_to_f32(sc_u8);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    uint8_t p0 = ops_cvt_f32x2_to_e2m1x2(f0.x * inv_sc, f0.y * inv_sc);
    uint8_t p1 = ops_cvt_f32x2_to_e2m1x2(f1.x * inv_sc, f1.y * inv_sc);
    size_t q_base = (static_cast<size_t>(kvh) * cache_cap + slot) * 64;
    size_t s_base = (static_cast<size_t>(kvh) * cache_cap + slot) * 8;
    *reinterpret_cast<uint16_t*>(v_q_cache + q_base + lane * 2) =
        static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);
    if ((lane & 3) == 0) v_s_cache[s_base + (lane >> 2)] = sc_u8;
  }
}

// Single-pass warp-cooperative NVFP4 GQA SDPA (TILE_K=64, 9 KB smem, 8 warps = 8 Q heads/block).
template <bool K_FP8 = false>
__global__ void sdpa_dense_og_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_q_cache,
    const uint8_t* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache,
    const uint8_t* __restrict__ v_s_cache,
    const int32_t* __restrict__ positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    __nv_bfloat16* __restrict__ out,
    int M,
    bool out_f16 = false) {
  constexpr int TILE_K = 64;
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
  int s_idx = lane >> 2;

  int q_pos = positions[m];
  int start_pos = (window_size > 0) ? max(0, q_pos - window_size + 1) : 0;

  uint2 qr = *reinterpret_cast<const uint2*>(
      q + (static_cast<size_t>(m) * kTargetHeads + h) * kTargetHeadDim + d0);
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
  float2 qf0 = __bfloat1622float2(qb[0]);
  float2 qf1 = __bfloat1622float2(qb[1]);
  const float q_scale = kTargetAttnScale * kLog2E * (K_FP8 ? kK8InvScale : 1.0f);
  float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale, q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  const uint8_t* kq_base = k_q_cache + static_cast<size_t>(kvh) * cache_cap * (K_FP8 ? 128 : 64);
  const uint8_t* ks_base = k_s_cache ? (k_s_cache + static_cast<size_t>(kvh) * cache_cap * 8) : nullptr;
  const uint8_t* vq_base = v_q_cache + static_cast<size_t>(kvh) * cache_cap * 64;
  const uint8_t* vs_base = v_s_cache + static_cast<size_t>(kvh) * cache_cap * 8;

  __shared__ uint8_t sKq[TILE_K][K_FP8 ? 128 : 64];
  __shared__ uint8_t sKs[TILE_K][8];
  __shared__ uint8_t sVq[TILE_K][64];
  __shared__ uint8_t sVs[TILE_K][8];

  float m_i = -1e30f, l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int tile_start = start_pos; tile_start <= q_pos; tile_start += TILE_K) {
    int tile_len = min(TILE_K, q_pos - tile_start + 1);
    // Cooperative uint4 loads: 4 uint4s = 64B per row -> 256 threads load 64 rows in 1 iter!
    int idx = threadIdx.x;
    int t = idx >> 2;
    if (t < tile_len) {
      int c16 = (idx & 3) << 4;
      int p = tile_start + t;
      int slot = is_ring ? (p % cache_cap) : p;
      if constexpr (K_FP8) {
        *reinterpret_cast<uint4*>(&sKq[t][c16]) =
            *reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 128 + c16);
        *reinterpret_cast<uint4*>(&sKq[t][c16 + 64]) =
            *reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 128 + c16 + 64);
      } else {
        *reinterpret_cast<uint4*>(&sKq[t][c16]) =
            *reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 64 + c16);
      }
      *reinterpret_cast<uint4*>(&sVq[t][c16]) =
          *reinterpret_cast<const uint4*>(vq_base + static_cast<size_t>(slot) * 64 + c16);
      if ((idx & 3) == 0) {
        if constexpr (!K_FP8) {
          *reinterpret_cast<uint2*>(&sKs[t][0]) =
              *reinterpret_cast<const uint2*>(ks_base + static_cast<size_t>(slot) * 8);
        }
        *reinterpret_cast<uint2*>(&sVs[t][0]) =
            *reinterpret_cast<const uint2*>(vs_base + static_cast<size_t>(slot) * 8);
      }
    }
    __syncthreads();

    for (int tk = 0; tk < tile_len; ++tk) {
      float score;
      if constexpr (K_FP8) {
        uint32_t k32 = *reinterpret_cast<const uint32_t*>(&sKq[tk][lane * 4]);
        uint32_t kh0 = ops_cvt_e4m3x2_to_f16x2_u32(k32 & 0xFFFFu);
        uint32_t kh1 = ops_cvt_e4m3x2_to_f16x2_u32(k32 >> 16);
        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
        score = warp_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
      } else {
        uint16_t k16 = *reinterpret_cast<const uint16_t*>(&sKq[tk][lane * 2]);
        float ksc = ops_ue4m3_to_f32(sKs[tk][s_idx]);
        float2 kf0 = ops_cvt_e2m1x2_to_f2(static_cast<uint8_t>(k16 & 0xFFu));
        float2 kf1 = ops_cvt_e2m1x2_to_f2(static_cast<uint8_t>(k16 >> 8));
        score = warp_sum((q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y) * ksc);
      }
      float m_new = fmaxf(m_i, score);
      float alpha = exp2f(m_i - m_new);
      float beta = exp2f(score - m_new);
      uint16_t v16 = *reinterpret_cast<const uint16_t*>(&sVq[tk][lane * 2]);
      float vsc = ops_ue4m3_to_f32(sVs[tk][s_idx]) * beta;
      float2 vf0 = ops_cvt_e2m1x2_to_f2(static_cast<uint8_t>(v16 & 0xFFu));
      float2 vf1 = ops_cvt_e2m1x2_to_f2(static_cast<uint8_t>(v16 >> 8));
      acc0 = acc0 * alpha + vf0.x * vsc;
      acc1 = acc1 * alpha + vf0.y * vsc;
      acc2 = acc2 * alpha + vf1.x * vsc;
      acc3 = acc3 * alpha + vf1.y * vsc;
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
  float og_x = acc0 * inv_l / (1.0f + expf(-og0.x));
  float og_y = acc1 * inv_l / (1.0f + expf(-og0.y));
  float og_z = acc2 * inv_l / (1.0f + expf(-og1.x));
  float og_w = acc3 * inv_l / (1.0f + expf(-og1.y));
  if (out_f16) {
    __half2 h2[2] = {
        __floats2half2_rn(fminf(fmaxf(og_x, -65504.0f), 65504.0f),
                          fminf(fmaxf(og_y, -65504.0f), 65504.0f)),
        __floats2half2_rn(fminf(fmaxf(og_z, -65504.0f), 65504.0f),
                          fminf(fmaxf(og_w, -65504.0f), 65504.0f)),
    };
    *reinterpret_cast<uint2*>(
        reinterpret_cast<__half*>(out) + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(h2);
  } else {
    __nv_bfloat162 out2[2] = {
        __floats2bfloat162_rn(og_x, og_y),
        __floats2bfloat162_rn(og_z, og_w),
    };
    *reinterpret_cast<uint2*>(
        out + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  }
}

__device__ __forceinline__ int32_t float_to_ordered_int(float f) {
  int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
  int32_t* iaddr = reinterpret_cast<int32_t*>(addr);
  int32_t old = *iaddr, assumed;
  int32_t nval = float_to_ordered_int(val);
  while (nval > old) {
    assumed = old;
    old = atomicCAS(iaddr, assumed, nval);
    if (assumed == old) break;
  }
}

__device__ __forceinline__ void ops_cp_async_16B(void* dst, const void* src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void ops_cp_async_8B(void* dst, const void* src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void ops_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void ops_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Tensor-Core NVFP4 FlashAttention prefill (11.7x faster than scalar dense @ 120K, exact rms_err ~8e-5).
// Uses portable mma.m16n8k16.f16 + vectorized 16B KV loads + Q kept in registers (18.5 KB smem, no attr needed).
// Optional TidalPrefill-3L: anchor layers pass `block_scores_out != nullptr`; follower layers pass `sel_blocks != nullptr`.
// Grid: (kTargetKvHeads * (16 / WARPS), ceil(M / 16)), Block: WARPS * 32.
template <int WARPS, int TILE_K, bool F16_ACC = true, bool K_FP8 = false>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 4) ? (F16_ACC ? 4 : 3) : ((WARPS == 8) ? 2 : 1))
sdpa_prefill_og_nvfp4_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_q_cache,
    const uint8_t* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache,
    const uint8_t* __restrict__ v_s_cache,
    const int32_t* __restrict__ positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    float* __restrict__ block_scores_out,
    int max_blocks,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    int max_sel,
    __nv_bfloat16* __restrict__ out,
    int M,
    bool out_f16) {
  static_assert((WARPS == 4 || WARPS == 8 || WARPS == 16) && TILE_K == 32, "sdpa_prefill_og_nvfp4_mma_kernel tuned for WARPS=4/8/16, TILE_K=32");
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float qs = kTargetAttnScale * kLog2E * (K_FP8 ? kK8InvScale : 1.0f);
  constexpr int GROUPS_PER_KV = 16 / WARPS;
  constexpr int N_TILES_K = TILE_K / 8;
  constexpr int K_STEPS_PV = TILE_K / 16;
  int grp = blockIdx.x;
  int m_base = blockIdx.y * 16;
  int kvh = grp / GROUPS_PER_KV;
  int h_grp = grp % GROUPS_PER_KV;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int h = kvh * 16 + h_grp * WARPS + wid;

  // Row-major sK/sV with +8 pad (17.0 KB total, 0 bank conflicts for ldmatrix.x4(.trans)).
  // 1-stage raw NVFP4 prefetch buffer (4.5 KB) overlaps global KV loads with MMA while keeping 4 CTAs/SM.
  constexpr int RAW_K = K_FP8 ? 1 : TILE_K;
  __shared__ __half sK[TILE_K][kTargetHeadDim + 8];
  __shared__ __half sV[TILE_K][kTargetHeadDim + 8];
  __shared__ uint4 sKq[RAW_K][4];
  __shared__ uint4 sVq[RAW_K][4];
  __shared__ uint64_t sKs[RAW_K];
  __shared__ uint64_t sVs[RAW_K];

  int blk_min = 0x7FFFFFFF, blk_max = -1;
  for (int rm = 0; rm < 16; ++rm) {
    if (m_base + rm < M) {
      int p = positions[m_base + rm];
      int s = (window_size > 0) ? max(0, p - window_size + 1) : 0;
      if (s < blk_min) blk_min = s;
      if (p > blk_max) blk_max = p;
    }
  }
  if (blk_max < 0) return;

  auto ld_f16x2 = [&](int m, int col) -> uint32_t {
    if (m >= M) return 0u;
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(
        q + (static_cast<size_t>(m) * kTargetHeads + h) * kTargetHeadDim + col);
    float2 f = __bfloat1622float2(b);
    f.x = fminf(fmaxf(f.x * qs, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y * qs, -65504.0f), 65504.0f);
    __half2 hh = __float22half2_rn(f);
    return *reinterpret_cast<uint32_t*>(&hh);
  };
  int r0 = m_base + group, r1 = r0 + 8;
  int qp0 = (r0 < M) ? positions[r0] : -1;
  int qp1 = (r1 < M) ? positions[r1] : -1;
  int st0 = (window_size > 0 && qp0 >= 0) ? max(0, qp0 - window_size + 1) : 0;
  int st1 = (window_size > 0 && qp1 >= 0) ? max(0, qp1 - window_size + 1) : 0;
  uint32_t a_reg[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = ld_f16x2(r0, col);
    a_reg[ks][1] = ld_f16x2(r1, col);
    a_reg[ks][2] = ld_f16x2(r0, col + 8);
    a_reg[ks][3] = ld_f16x2(r1, col + 8);
  }

  const uint8_t* kq_base = k_q_cache + static_cast<size_t>(kvh) * cache_cap * (K_FP8 ? 128 : 64);
  const uint8_t* ks_base = k_s_cache ? (k_s_cache + static_cast<size_t>(kvh) * cache_cap * 8) : nullptr;
  const uint8_t* vq_base = v_q_cache + static_cast<size_t>(kvh) * cache_cap * 64;
  const uint8_t* vs_base = v_s_cache + static_cast<size_t>(kvh) * cache_cap * 8;

  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  int rn = lane & 7;
  int tile_id = lane >> 3;
  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  int vk0 = (tile_id & 1) * 8 + rn;
  int vc0 = (tile_id >> 1) * 8;

  auto stage_raw = [&](int tile_start) {
    if constexpr (!K_FP8) {
      if (threadIdx.x < 128) {
        int tile_len = min(TILE_K, blk_max - tile_start + 1);
        int tk = threadIdx.x >> 2;
        int g4 = threadIdx.x & 3;
        if (tk < tile_len) {
          int p = tile_start + tk;
          int slot = is_ring ? (p % cache_cap) : p;
          ops_cp_async_16B(&sKq[tk][g4], kq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
          ops_cp_async_16B(&sVq[tk][g4], vq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
          if (g4 == 0) {
            ops_cp_async_8B(&sKs[tk], ks_base + static_cast<size_t>(slot) * 8);
            ops_cp_async_8B(&sVs[tk], vs_base + static_cast<size_t>(slot) * 8);
          }
        }
        ops_cp_async_commit();
      }
    }
  };

  auto run_tile = [&](int tile_start, int next_tile_start) {
    int tile_len = min(TILE_K, blk_max - tile_start + 1);
    if constexpr (!K_FP8) {
      if (threadIdx.x < 128) ops_cp_async_wait<0>();
      __syncthreads();
    }
    if constexpr (WARPS == 4) {
      int tk = threadIdx.x >> 2;
      int g4 = threadIdx.x & 3;
      int d_base = g4 << 5;
      if (tk < tile_len) {
        uint4 vvec;
        uint16_t vsc2;
        if constexpr (K_FP8) {
          int p = tile_start + tk;
          int slot = is_ring ? (p % cache_cap) : p;
          vvec = *reinterpret_cast<const uint4*>(vq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
          vsc2 = *reinterpret_cast<const uint16_t*>(vs_base + static_cast<size_t>(slot) * 8 + (g4 << 1));
        } else {
          vvec = sVq[tk][g4];
          vsc2 = reinterpret_cast<const uint16_t*>(&sVs[tk])[g4];
        }
        uint32_t vh_sc = ops_cvt_e4m3x2_to_f16x2_u32(vsc2);
        __half2 v_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&vh_sc));
        __half2 v_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&vh_sc));
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vvec);
        if constexpr (K_FP8) {
          int p = tile_start + tk;
          int slot = is_ring ? (p % cache_cap) : p;
          const uint4* ksrc = reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 128 + d_base);
          uint4 k0 = ksrc[0];
          uint4 k1 = ksrc[1];
          uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
          #pragma unroll
          for (int g = 0; g < 4; ++g) {
            uint32_t kh[4];
            kh[0] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] & 0xFFFFu);
            kh[1] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] >> 16);
            kh[2] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] & 0xFFFFu);
            kh[3] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] >> 16);
            *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = make_uint4(kh[0], kh[1], kh[2], kh[3]);
          }
        } else {
          uint4 kvec = sKq[tk][g4];
          uint16_t ksc2 = reinterpret_cast<const uint16_t*>(&sKs[tk])[g4];
          uint32_t kh_sc = ops_cvt_e4m3x2_to_f16x2_u32(ksc2);
          __half2 k_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&kh_sc));
          __half2 k_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&kh_sc));
          const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kvec);
          __half2 dtmp[4];
          #pragma unroll
          for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int i = g * 4 + j;
              uint32_t kh2 = ops_cvt_e2m1x2_to_f16x2_u32(kb[i]);
              dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&kh2), (i < 8) ? k_sc0 : k_sc1);
            }
            *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
          }
        }
        __half2 dtmp[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            int i = g * 4 + j;
            uint32_t vh2 = ops_cvt_e2m1x2_to_f16x2_u32(vb[i]);
            dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&vh2), (i < 8) ? v_sc0 : v_sc1);
          }
          *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
        }
      } else {
        // Zero unused sK/sV tail lanes so uninitialized smem NaNs cannot poison QK^T or PV.
        uint4 z = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = z;
          *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = z;
        }
      }
    } else {
      // WARPS >= 8: parallelize V dequant (threads 0..127) and K dequant (threads 128..255).
      int t128 = threadIdx.x & 127;
      int tk = t128 >> 2;
      int g4 = t128 & 3;
      int d_base = g4 << 5;
      if (threadIdx.x < 128) {
        if (tk < tile_len) {
          uint4 vvec;
          uint16_t vsc2;
          if constexpr (K_FP8) {
            int p = tile_start + tk;
            int slot = is_ring ? (p % cache_cap) : p;
            vvec = *reinterpret_cast<const uint4*>(vq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
            vsc2 = *reinterpret_cast<const uint16_t*>(vs_base + static_cast<size_t>(slot) * 8 + (g4 << 1));
          } else {
            vvec = sVq[tk][g4];
            vsc2 = reinterpret_cast<const uint16_t*>(&sVs[tk])[g4];
          }
          uint32_t vh_sc = ops_cvt_e4m3x2_to_f16x2_u32(vsc2);
          __half2 v_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&vh_sc));
          __half2 v_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&vh_sc));
          const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vvec);
          __half2 dtmp[4];
          #pragma unroll
          for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int i = g * 4 + j;
              uint32_t vh2 = ops_cvt_e2m1x2_to_f16x2_u32(vb[i]);
              dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&vh2), (i < 8) ? v_sc0 : v_sc1);
            }
            *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
          }
        } else {
          uint4 z = make_uint4(0, 0, 0, 0);
          #pragma unroll
          for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = z;
        }
      } else if (threadIdx.x < 256) {
        if (tk < tile_len) {
          if constexpr (K_FP8) {
            int p = tile_start + tk;
            int slot = is_ring ? (p % cache_cap) : p;
            const uint4* ksrc = reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 128 + d_base);
            uint4 k0 = ksrc[0];
            uint4 k1 = ksrc[1];
            uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
              uint32_t kh[4];
              kh[0] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] & 0xFFFFu);
              kh[1] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] >> 16);
              kh[2] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] & 0xFFFFu);
              kh[3] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] >> 16);
              *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            }
          } else {
            uint4 kvec = sKq[tk][g4];
            uint16_t ksc2 = reinterpret_cast<const uint16_t*>(&sKs[tk])[g4];
            uint32_t kh_sc = ops_cvt_e4m3x2_to_f16x2_u32(ksc2);
            __half2 k_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&kh_sc));
            __half2 k_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&kh_sc));
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kvec);
            __half2 dtmp[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                int i = g * 4 + j;
                uint32_t kh2 = ops_cvt_e2m1x2_to_f16x2_u32(kb[i]);
                dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&kh2), (i < 8) ? k_sc0 : k_sc1);
              }
              *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
            }
          }
        } else {
          uint4 z = make_uint4(0, 0, 0, 0);
          #pragma unroll
          for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = z;
        }
      }
    }
    __syncthreads();
    if constexpr (!K_FP8) {
      if (next_tile_start >= 0) stage_raw(next_tile_start);
    }

    float s_acc[N_TILES_K][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    uint32_t s_h[N_TILES_K][2] = {};

    uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
    ops_ldm_x4(b00, b01, b02, b03, &sK[kr0][kc0]);
    ops_ldm_x4(b10, b11, b12, b13, &sK[16 + kr0][kc0]);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t n00, n01, n02, n03, n10, n11, n12, n13;
      if (ks + 1 < 8) {
        ops_ldm_x4(n00, n01, n02, n03, &sK[kr0][(ks + 1) * 16 + kc0]);
        ops_ldm_x4(n10, n11, n12, n13, &sK[16 + kr0][(ks + 1) * 16 + kc0]);
      }
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      if constexpr (F16_ACC) {
        ops_mma_f16_m16n8k16_f16acc(s_h[0][0], s_h[0][1], a0, a1, a2, a3, b00, b01);
        ops_mma_f16_m16n8k16_f16acc(s_h[1][0], s_h[1][1], a0, a1, a2, a3, b02, b03);
        ops_mma_f16_m16n8k16_f16acc(s_h[2][0], s_h[2][1], a0, a1, a2, a3, b10, b11);
        ops_mma_f16_m16n8k16_f16acc(s_h[3][0], s_h[3][1], a0, a1, a2, a3, b12, b13);
      } else {
        ops_mma_f16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
        ops_mma_f16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
        ops_mma_f16_m16n8k16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b10, b11);
        ops_mma_f16_m16n8k16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b12, b13);
      }
      if (ks + 1 < 8) {
        b00 = n00; b01 = n01; b02 = n02; b03 = n03;
        b10 = n10; b11 = n11; b12 = n12; b13 = n13;
      }
    }
    if constexpr (F16_ACC) {
      #pragma unroll
      for (int nt = 0; nt < N_TILES_K; ++nt) {
        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_h[nt][0]));
        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_h[nt][1]));
        s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y; s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
      }
    }

    bool need_mask = (tile_len < TILE_K) || (tile_start + TILE_K - 1 > qp0) || (tile_start + TILE_K - 1 > qp1) ||
                     (tile_start < st0) || (tile_start < st1);
    float rmax0 = -1e30f, rmax1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES_K; ++nt) {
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
    if (block_scores_out) {
      float wbm = fmaxf(rmax0, rmax1);
      wbm = fmaxf(wbm, __shfl_xor_sync(0xFFFFFFFFu, wbm, 4));
      wbm = fmaxf(wbm, __shfl_xor_sync(0xFFFFFFFFu, wbm, 8));
      wbm = fmaxf(wbm, __shfl_xor_sync(0xFFFFFFFFu, wbm, 16));
      if (lane == 0 && wbm > -1e29f) {
        int blk_id = tile_start >> 6;
        if (blk_id >= 0 && blk_id < max_blocks) {
          atomicMaxFloat(&block_scores_out[static_cast<size_t>(kvh) * max_blocks + blk_id], wbm);
        }
      }
    }
    float mn0 = fmaxf(m0, rmax0), mn1 = fmaxf(m1, rmax1);
    float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
    float al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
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
      psum0 += p0 + p1; psum1 += p2 + p3;
      __half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
      int kt = nt >> 1, hi = nt & 1;
      p_reg[kt][hi * 2 + 0] = *reinterpret_cast<uint32_t*>(&h01);
      p_reg[kt][hi * 2 + 1] = *reinterpret_cast<uint32_t*>(&h23);
    }
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
    psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
    psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
    l0 = l0 * al0 + psum0; m0 = mn0;
    l1 = l1 * al1 + psum1; m1 = mn1;

    if constexpr (F16_ACC) {
      #pragma unroll
      for (int dh = 0; dh < 8; dh += 2) {
        uint32_t pv[4][2] = {};
        #pragma unroll
        for (int kt = 0; kt < K_STEPS_PV; ++kt) {
          int kb = kt * 16 + vk0;
          uint32_t v00, v01, v02, v03, v10, v11, v12, v13;
          ops_ldm_x4_trans(v00, v01, v02, v03, &sV[kb][(dh + 0) * 16 + vc0]);
          ops_ldm_x4_trans(v10, v11, v12, v13, &sV[kb][(dh + 1) * 16 + vc0]);
          ops_mma_f16_m16n8k16_f16acc(pv[0][0], pv[0][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v00, v01);
          ops_mma_f16_m16n8k16_f16acc(pv[1][0], pv[1][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v02, v03);
          ops_mma_f16_m16n8k16_f16acc(pv[2][0], pv[2][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v10, v11);
          ops_mma_f16_m16n8k16_f16acc(pv[3][0], pv[3][1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v12, v13);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&pv[j][0]));
          float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&pv[j][1]));
          o_acc[dh * 2 + j][0] += f0.x; o_acc[dh * 2 + j][1] += f0.y;
          o_acc[dh * 2 + j][2] += f1.x; o_acc[dh * 2 + j][3] += f1.y;
        }
      }
    } else {
      #pragma unroll
      for (int kt = 0; kt < K_STEPS_PV; ++kt) {
        int kb = kt * 16 + vk0;
        uint32_t v00, v01, v02, v03, v10, v11, v12, v13;
        ops_ldm_x4_trans(v00, v01, v02, v03, &sV[kb][0 + vc0]);
        ops_ldm_x4_trans(v10, v11, v12, v13, &sV[kb][16 + vc0]);
        #pragma unroll
        for (int dh = 0; dh < 8; dh += 2) {
          uint32_t n00, n01, n02, n03, n10, n11, n12, n13;
          if (dh + 2 < 8) {
            ops_ldm_x4_trans(n00, n01, n02, n03, &sV[kb][(dh + 2) * 16 + vc0]);
            ops_ldm_x4_trans(n10, n11, n12, n13, &sV[kb][(dh + 3) * 16 + vc0]);
          }
          ops_mma_f16_m16n8k16(o_acc[(dh + 0) * 2 + 0][0], o_acc[(dh + 0) * 2 + 0][1], o_acc[(dh + 0) * 2 + 0][2], o_acc[(dh + 0) * 2 + 0][3],
                               p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v00, v01);
          ops_mma_f16_m16n8k16(o_acc[(dh + 0) * 2 + 1][0], o_acc[(dh + 0) * 2 + 1][1], o_acc[(dh + 0) * 2 + 1][2], o_acc[(dh + 0) * 2 + 1][3],
                               p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v02, v03);
          ops_mma_f16_m16n8k16(o_acc[(dh + 1) * 2 + 0][0], o_acc[(dh + 1) * 2 + 0][1], o_acc[(dh + 1) * 2 + 0][2], o_acc[(dh + 1) * 2 + 0][3],
                               p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v10, v11);
          ops_mma_f16_m16n8k16(o_acc[(dh + 1) * 2 + 1][0], o_acc[(dh + 1) * 2 + 1][1], o_acc[(dh + 1) * 2 + 1][2], o_acc[(dh + 1) * 2 + 1][3],
                               p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], v12, v13);
          if (dh + 2 < 8) {
            v00 = n00; v01 = n01; v02 = n02; v03 = n03;
            v10 = n10; v11 = n11; v12 = n12; v13 = n13;
          }
        }
      }
    }
    __syncthreads();
  };

  if (sel_blocks) {
    int n_sel = sel_counts[kvh];
    const int32_t* sel_row = sel_blocks + static_cast<size_t>(kvh) * max_sel;
    auto find_next_valid = [&](int start_si) -> int {
      for (int k = start_si; k < n_sel; ++k) {
        int bp = sel_row[k] << 6;
        if (bp <= blk_max) return bp;
      }
      return -1;
    };
    int first_bp = find_next_valid(0);
    if (first_bp >= 0) stage_raw(first_bp);
    for (int si = 0; si < n_sel; ++si) {
      int base_p = sel_row[si] << 6;
      if (base_p > blk_max) continue;
      int next_blk = find_next_valid(si + 1);
      if (base_p + TILE_K <= blk_max) {
        run_tile(base_p, base_p + TILE_K);
        run_tile(base_p + TILE_K, next_blk);
      } else {
        run_tile(base_p, next_blk);
      }
    }
  } else {
    if (blk_min <= blk_max) stage_raw(blk_min);
    for (int tile_start = blk_min; tile_start <= blk_max; tile_start += TILE_K) {
      int next_t = (tile_start + TILE_K <= blk_max) ? (tile_start + TILE_K) : -1;
      run_tile(tile_start, next_t);
    }
  }

  float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  __half* out_h = reinterpret_cast<__half*>(out);
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    int c = dt * 8 + tid * 2;
    if (r0 < M) {
      float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          qkv_out + static_cast<size_t>(r0) * kTargetQkvOut + kTargetQDim + 2 * kTargetKvDim + h * kTargetHeadDim + c));
      float ox = o_acc[dt][0] * il0 / (1.0f + expf(-g.x));
      float oy = o_acc[dt][1] * il0 / (1.0f + expf(-g.y));
      if (out_f16) {
        *reinterpret_cast<__half2*>(out_h + static_cast<size_t>(r0) * kTargetQDim + h * kTargetHeadDim + c) =
            __floats2half2_rn(fminf(fmaxf(ox, -65504.0f), 65504.0f), fminf(fmaxf(oy, -65504.0f), 65504.0f));
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * kTargetQDim + h * kTargetHeadDim + c) =
            __floats2bfloat162_rn(ox, oy);
      }
    }
    if (r1 < M) {
      float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
          qkv_out + static_cast<size_t>(r1) * kTargetQkvOut + kTargetQDim + 2 * kTargetKvDim + h * kTargetHeadDim + c));
      float ox = o_acc[dt][2] * il1 / (1.0f + expf(-g.x));
      float oy = o_acc[dt][3] * il1 / (1.0f + expf(-g.y));
      if (out_f16) {
        *reinterpret_cast<__half2*>(out_h + static_cast<size_t>(r1) * kTargetQDim + h * kTargetHeadDim + c) =
            __floats2half2_rn(fminf(fmaxf(ox, -65504.0f), 65504.0f), fminf(fmaxf(oy, -65504.0f), 65504.0f));
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * kTargetQDim + h * kTargetHeadDim + c) =
            __floats2bfloat162_rn(ox, oy);
      }
    }
  }
}

__device__ __forceinline__ float ordered_int_to_float(int32_t i) {
  int32_t bits = (i >= 0) ? i : (i ^ 0x7FFFFFFF);
  return __int_as_float(bits);
}

__global__ void tidal_clear_scores_kernel(int32_t* __restrict__ scores_i, int total) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total) scores_i[idx] = float_to_ordered_int(-1e30f);
}

__global__ void tidal_select_blocks_kernel(
    const int32_t* __restrict__ block_scores_i,
    int n_blocks, int max_blocks,
    int sink_blocks, int local_blocks, int topk_blocks,
    int32_t* __restrict__ sel_blocks,
    int32_t* __restrict__ sel_counts,
    int max_sel,
    const int32_t* __restrict__ d_n_blocks = nullptr) {
  // 1 block per KV head (256 threads). Keeps up to 8192 blocks (512K ctx) 100% in registers!
  if (d_n_blocks) n_blocks = *d_n_blocks;
  int kvh = blockIdx.x;
  int tid = threadIdx.x;
  const int32_t* row = block_scores_i + static_cast<size_t>(kvh) * max_blocks;
  int32_t* out_b = sel_blocks + static_cast<size_t>(kvh) * max_sel;

  constexpr int MAX_ITEMS = 32;  // 256 * 32 = 8192 blocks = 524,288 tokens
  float vals[MAX_ITEMS];
  int local_start = max(0, n_blocks - local_blocks);

  int out_n = 0;
  if (tid == 0) {
    for (int b = 0; b < min(sink_blocks, n_blocks) && out_n < max_sel; ++b) out_b[out_n++] = b;
    for (int b = max(sink_blocks, local_start); b < n_blocks && out_n < max_sel; ++b) out_b[out_n++] = b;
  }
  __shared__ int s_out_n;
  if (tid == 0) s_out_n = out_n;
  __syncthreads();
  out_n = s_out_n;

  #pragma unroll
  for (int j = 0; j < MAX_ITEMS; ++j) {
    int b = tid + j * 256;
    if (b >= sink_blocks && b < local_start && b < n_blocks) {
      vals[j] = ordered_int_to_float(row[b]);
    } else {
      vals[j] = -1e30f;
    }
  }

  __shared__ float bv[8];
  __shared__ int32_t bi[8];
  int lane = tid & 31, wid = tid >> 5;
  int limit = min(topk_blocks, max_sel - out_n);
  for (int k = 0; k < limit; ++k) {
    float my_v = -1e30f;
    int32_t my_b = -1;
    #pragma unroll
    for (int j = 0; j < MAX_ITEMS; ++j) {
      int b = tid + j * 256;
      if (vals[j] > my_v) { my_v = vals[j]; my_b = b; }
    }
    float rv = my_v; int32_t rb = my_b;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
      int32_t ob = __shfl_xor_sync(0xFFFFFFFFu, rb, off);
      if (ov > rv || (ov == rv && ob < rb)) { rv = ov; rb = ob; }
    }
    if (lane == 0) { bv[wid] = rv; bi[wid] = rb; }
    __syncthreads();
    if (wid == 0) {
      float fv = (lane < 8) ? bv[lane] : -1e30f;
      int32_t fb = (lane < 8) ? bi[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
        int32_t ob = __shfl_xor_sync(0xFFFFFFFFu, fb, off);
        if (ov > fv || (ov == fv && ob < fb)) { fv = ov; fb = ob; }
      }
      if (lane == 0) { bv[0] = fv; bi[0] = fb; }
    }
    __syncthreads();
    int32_t wb = bi[0];
    float wv = bv[0];
    if (wb < 0 || wv <= -1e29f) break;
    if (tid == 0) out_b[out_n] = wb;
    ++out_n;
    if (my_b == wb) {
      #pragma unroll
      for (int j = 0; j < MAX_ITEMS; ++j) {
        if (tid + j * 256 == wb) vals[j] = -1e30f;
      }
    }
  }
  if (tid == 0) sel_counts[kvh] = out_n;
}

// Tensor-Core Split-KV FlashDecoding NVFP4 GQA SDPA (mma.f16.m16n8k16):
//   Handles BOTH dense (with optional TidalDecode anchor block scoring) AND sparse follower mode!
//   When `sel_blocks != nullptr`, iterates `bi = sp; bi < n_sel; bi += n_splits` (each block = 64 tokens = 2x32 tiles).
template <bool K_FP8 = false>
__global__ void __launch_bounds__(128, 3)
sdpa_splitkv_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q_cache,
    const uint8_t* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache,
    const uint8_t* __restrict__ v_s_cache,
    const int32_t* __restrict__ positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    int n_splits,
    float* __restrict__ tmp_acc,
    float* __restrict__ tmp_ml,
    int M,
    float* __restrict__ block_scores_out,
    int max_blocks,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    int max_sel,
    const uint64_t* __restrict__ tree_mask = nullptr,
    int tree_base_pos = 0,
    const int32_t* __restrict__ d_tree_base_pos = nullptr) {
  constexpr int TILE_K = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  if (d_tree_base_pos) tree_base_pos = *d_tree_base_pos;
  int grp = blockIdx.x;
  int sp = blockIdx.y;
  int m_off = blockIdx.z * 16;
  int m_rem = min(16, M - m_off);
  int kvh = grp >> 2;
  int h_sub = grp & 3;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;  // 0..7
  int tid = lane & 3;     // 0..3
  int h = kvh * 16 + h_sub * 4 + wid;

  // Keep Q in registers (cuts smem 34.8 KB -> 17.4 KB => 3 CTAs/SM across sm_86/89/120a).
  __shared__ __half sK[TILE_K][kTargetHeadDim + 8];
  __shared__ __half sV[TILE_K][kTargetHeadDim + 8];

  int q_pos[16], st_pos[16];
  uint64_t tmask[16];
  int g_start = 1 << 30, g_end = -1;
  for (int i = 0; i < 16; ++i) {
    if (i < m_rem) {
      int gm = m_off + i;
      int p = positions[gm];
      q_pos[i] = p;
      st_pos[i] = (window_size > 0) ? max(0, p - window_size + 1) : 0;
      tmask[i] = tree_mask ? tree_mask[gm] : 0ULL;
      g_start = min(g_start, st_pos[i]);
      g_end = max(g_end, p);
    } else {
      q_pos[i] = -1;
      st_pos[i] = 1 << 30;
      tmask[i] = 0ULL;
    }
  }
  if (tree_mask) {
    g_end = tree_base_pos + M - 1;
  }

  bool is_sparse = (sel_blocks != nullptr);
  int n_sel = is_sparse ? sel_counts[kvh] : 0;
  int total_span = max(0, g_end - g_start + 1);
  int per_split = ((total_span + n_splits - 1) / n_splits + TILE_K - 1) & ~(TILE_K - 1);
  int sp_start = g_start + sp * per_split;
  int sp_end = min(g_end + 1, sp_start + per_split);
  bool has_work = is_sparse ? (sp < n_sel) : (sp_start < sp_end);

  if (!has_work) {
    if (lane < m_rem) {
      size_t ml_off = ((static_cast<size_t>(m_off + lane) * kTargetHeads + h) * n_splits + sp) * 2;
      tmp_ml[ml_off + 0] = -1e30f;
      tmp_ml[ml_off + 1] = 0.0f;
    }
    return;
  }

  constexpr float q_scale = kTargetAttnScale * kLog2E * (K_FP8 ? kK8InvScale : 1.0f);
  int r0 = group;
  int r1 = group + 8;
  auto ld_f16x2 = [&](int r, int col) -> uint32_t {
    if (r >= m_rem) return 0u;
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(
        q + (static_cast<size_t>(m_off + r) * kTargetHeads + h) * kTargetHeadDim + col);
    float2 f = __bfloat1622float2(b);
    f.x = fminf(fmaxf(f.x * q_scale, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y * q_scale, -65504.0f), 65504.0f);
    __half2 hh = __float22half2_rn(f);
    return *reinterpret_cast<uint32_t*>(&hh);
  };
  uint32_t a_reg[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int col = ks * 16 + tid * 2;
    a_reg[ks][0] = ld_f16x2(r0, col);
    a_reg[ks][1] = ld_f16x2(r1, col);
    a_reg[ks][2] = ld_f16x2(r0, col + 8);
    a_reg[ks][3] = ld_f16x2(r1, col + 8);
  }

  const uint8_t* kq_base = k_q_cache + static_cast<size_t>(kvh) * cache_cap * (K_FP8 ? 128 : 64);
  const uint8_t* ks_base = k_s_cache ? (k_s_cache + static_cast<size_t>(kvh) * cache_cap * 8) : nullptr;
  const uint8_t* vq_base = v_q_cache + static_cast<size_t>(kvh) * cache_cap * 64;
  const uint8_t* vs_base = v_s_cache + static_cast<size_t>(kvh) * cache_cap * 8;

  int q0 = q_pos[r0], s0 = st_pos[r0];
  int q1 = q_pos[r1], s1 = st_pos[r1];
  uint64_t tm0_mask = tmask[r0], tm1_mask = tmask[r1];

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o_acc[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
  }

  int rn = lane & 7;
  int tile_id = lane >> 3;
  int kr0 = (tile_id >> 1) * 8 + rn;
  int kc0 = (tile_id & 1) * 8;
  int vk0 = (tile_id & 1) * 8 + rn;
  int vc0 = (tile_id >> 1) * 8;

  auto process_tile = [&](int tile_start, int tile_len) {
    int tk = threadIdx.x >> 2;
    int g4 = threadIdx.x & 3;
    int d_base = g4 << 5;
    if (tk < tile_len) {
      int p = tile_start + tk;
      int slot = is_ring ? (p % cache_cap) : p;
      uint4 vvec = *reinterpret_cast<const uint4*>(vq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
      uint16_t vsc2 = *reinterpret_cast<const uint16_t*>(vs_base + static_cast<size_t>(slot) * 8 + (g4 << 1));
      uint32_t vh_sc = ops_cvt_e4m3x2_to_f16x2_u32(vsc2);
      __half2 v_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&vh_sc));
      __half2 v_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&vh_sc));
      const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vvec);
      if constexpr (K_FP8) {
        const uint4* ksrc = reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 128 + d_base);
        uint4 k0 = ksrc[0];
        uint4 k1 = ksrc[1];
        uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t kh[4];
          kh[0] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] & 0xFFFFu);
          kh[1] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 0] >> 16);
          kh[2] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] & 0xFFFFu);
          kh[3] = ops_cvt_e4m3x2_to_f16x2_u32(kw[g * 2 + 1] >> 16);
          *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = make_uint4(kh[0], kh[1], kh[2], kh[3]);
        }
      } else {
        uint4 kvec = *reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(slot) * 64 + (g4 << 4));
        uint16_t ksc2 = *reinterpret_cast<const uint16_t*>(ks_base + static_cast<size_t>(slot) * 8 + (g4 << 1));
        uint32_t kh_sc = ops_cvt_e4m3x2_to_f16x2_u32(ksc2);
        __half2 k_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&kh_sc));
        __half2 k_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&kh_sc));
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kvec);
        __half2 dtmp[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            int i = g * 4 + j;
            uint32_t kh2 = ops_cvt_e2m1x2_to_f16x2_u32(kb[i]);
            dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&kh2), (i < 8) ? k_sc0 : k_sc1);
          }
          *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
        }
      }
      __half2 dtmp[4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int i = g * 4 + j;
          uint32_t vh2 = ops_cvt_e2m1x2_to_f16x2_u32(vb[i]);
          dtmp[j] = __hmul2(*reinterpret_cast<const __half2*>(&vh2), (i < 8) ? v_sc0 : v_sc1);
        }
        *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = *reinterpret_cast<const uint4*>(&dtmp[0]);
      }
    } else {
      uint4 z = make_uint4(0, 0, 0, 0);
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sK[tk][d_base + g * 8]) = z;
        *reinterpret_cast<uint4*>(&sV[tk][d_base + g * 8]) = z;
      }
    }
    __syncthreads();

    float s_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
    uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
    ops_ldm_x4(b00, b01, b02, b03, &sK[kr0][kc0]);
    ops_ldm_x4(b10, b11, b12, b13, &sK[16 + kr0][kc0]);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t n00, n01, n02, n03, n10, n11, n12, n13;
      if (ks + 1 < 8) {
        ops_ldm_x4(n00, n01, n02, n03, &sK[kr0][(ks + 1) * 16 + kc0]);
        ops_ldm_x4(n10, n11, n12, n13, &sK[16 + kr0][(ks + 1) * 16 + kc0]);
      }
      uint32_t a0 = a_reg[ks][0], a1 = a_reg[ks][1], a2 = a_reg[ks][2], a3 = a_reg[ks][3];
      ops_mma_f16_m16n8k16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b00, b01);
      ops_mma_f16_m16n8k16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b02, b03);
      ops_mma_f16_m16n8k16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b10, b11);
      ops_mma_f16_m16n8k16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b12, b13);
      if (ks + 1 < 8) {
        b00 = n00; b01 = n01; b02 = n02; b03 = n03;
        b10 = n10; b11 = n11; b12 = n12; b13 = n13;
      }
    }

    bool hits_tree = (tree_mask != nullptr) && (tile_start + tile_len > tree_base_pos);
    bool all_valid = !hits_tree &&
                     (tile_start >= s0 && tile_start + tile_len - 1 <= (tree_mask ? (tree_base_pos - 1) : q0) &&
                      tile_start >= s1 && tile_start + tile_len - 1 <= (tree_mask ? (tree_base_pos - 1) : q1) &&
                      tile_len == TILE_K);
    float tm0 = -1e30f, tm1 = -1e30f;
    if (!all_valid) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col0 = nt * 8 + tid * 2;
        int p0 = tile_start + col0;
        int p1 = p0 + 1;
        bool v00, v01, v10, v11;
        if (tree_mask) {
          v00 = (col0 < tile_len) && (p0 >= s0) && (p0 < tree_base_pos || ((p0 - tree_base_pos < M) && ((tm0_mask >> (p0 - tree_base_pos)) & 1ULL)));
          v01 = (col0 + 1 < tile_len) && (p1 >= s0) && (p1 < tree_base_pos || ((p1 - tree_base_pos < M) && ((tm0_mask >> (p1 - tree_base_pos)) & 1ULL)));
          v10 = (col0 < tile_len) && (p0 >= s1) && (p0 < tree_base_pos || ((p0 - tree_base_pos < M) && ((tm1_mask >> (p0 - tree_base_pos)) & 1ULL)));
          v11 = (col0 + 1 < tile_len) && (p1 >= s1) && (p1 < tree_base_pos || ((p1 - tree_base_pos < M) && ((tm1_mask >> (p1 - tree_base_pos)) & 1ULL)));
        } else {
          v00 = (col0 < tile_len) && (p0 >= s0) && (p0 <= q0);
          v01 = (col0 + 1 < tile_len) && (p1 >= s0) && (p1 <= q0);
          v10 = (col0 < tile_len) && (p0 >= s1) && (p0 <= q1);
          v11 = (col0 + 1 < tile_len) && (p1 >= s1) && (p1 <= q1);
        }
        if (!v00) s_acc[nt][0] = -1e30f;
        if (!v01) s_acc[nt][1] = -1e30f;
        if (!v10) s_acc[nt][2] = -1e30f;
        if (!v11) s_acc[nt][3] = -1e30f;
      }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      tm0 = fmaxf(tm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

    // Anchor layers record peak score per 64-token KV block (zero extra global reads!).
    if (block_scores_out && tid == 0) {
      int blk_id = tile_start >> 6;
      if (blk_id >= 0 && blk_id < max_blocks) {
        float bm = fmaxf(tm0, tm1);
        if (bm > -1e29f) {
          atomicMaxFloat(&block_scores_out[static_cast<size_t>(kvh) * max_blocks + blk_id], bm);
        }
      }
    }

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
      __half2 h0 = __floats2half2_rn(p00, p01);
      __half2 h1 = __floats2half2_rn(p10, p11);
      int kp = nt >> 1;
      if ((nt & 1) == 0) {
        pa[kp][0] = *reinterpret_cast<const uint32_t*>(&h0);
        pa[kp][1] = *reinterpret_cast<const uint32_t*>(&h1);
      } else {
        pa[kp][2] = *reinterpret_cast<const uint32_t*>(&h0);
        pa[kp][3] = *reinterpret_cast<const uint32_t*>(&h1);
      }
    }
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
    }
    #pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      int kb = kp * 16 + vk0;
      uint32_t v00, v01, v02, v03, v10, v11, v12, v13;
      ops_ldm_x4_trans(v00, v01, v02, v03, &sV[kb][0 + vc0]);
      ops_ldm_x4_trans(v10, v11, v12, v13, &sV[kb][16 + vc0]);
      #pragma unroll
      for (int dh = 0; dh < 8; dh += 2) {
        uint32_t n00, n01, n02, n03, n10, n11, n12, n13;
        if (dh + 2 < 8) {
          ops_ldm_x4_trans(n00, n01, n02, n03, &sV[kb][(dh + 2) * 16 + vc0]);
          ops_ldm_x4_trans(n10, n11, n12, n13, &sV[kb][(dh + 3) * 16 + vc0]);
        }
        ops_mma_f16_m16n8k16(o_acc[(dh + 0) * 2 + 0][0], o_acc[(dh + 0) * 2 + 0][1], o_acc[(dh + 0) * 2 + 0][2], o_acc[(dh + 0) * 2 + 0][3],
                             pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3], v00, v01);
        ops_mma_f16_m16n8k16(o_acc[(dh + 0) * 2 + 1][0], o_acc[(dh + 0) * 2 + 1][1], o_acc[(dh + 0) * 2 + 1][2], o_acc[(dh + 0) * 2 + 1][3],
                             pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3], v02, v03);
        ops_mma_f16_m16n8k16(o_acc[(dh + 1) * 2 + 0][0], o_acc[(dh + 1) * 2 + 0][1], o_acc[(dh + 1) * 2 + 0][2], o_acc[(dh + 1) * 2 + 0][3],
                             pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3], v10, v11);
        ops_mma_f16_m16n8k16(o_acc[(dh + 1) * 2 + 1][0], o_acc[(dh + 1) * 2 + 1][1], o_acc[(dh + 1) * 2 + 1][2], o_acc[(dh + 1) * 2 + 1][3],
                             pa[kp][0], pa[kp][1], pa[kp][2], pa[kp][3], v12, v13);
        if (dh + 2 < 8) {
          v00 = n00; v01 = n01; v02 = n02; v03 = n03;
          v10 = n10; v11 = n11; v12 = n12; v13 = n13;
        }
      }
    }
    __syncthreads();
  };

  if (is_sparse) {
    const int32_t* sb = sel_blocks + static_cast<size_t>(kvh) * max_sel;
    for (int bi = sp; bi < n_sel; bi += n_splits) {
      int blk_id = sb[bi];
      int b0 = blk_id << 6;
      if (b0 <= g_end) {
        int len0 = min(TILE_K, g_end + 1 - b0);
        if (len0 > 0) process_tile(b0, len0);
        int b1 = b0 + TILE_K;
        if (b1 <= g_end) {
          int len1 = min(TILE_K, g_end + 1 - b1);
          if (len1 > 0) process_tile(b1, len1);
        }
      }
    }
  } else {
    for (int tile_start = sp_start; tile_start < sp_end; tile_start += TILE_K) {
      process_tile(tile_start, min(TILE_K, sp_end - tile_start));
    }
  }

  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    int c = dt * 8 + tid * 2;
    if (r0 < m_rem) {
      size_t off = (static_cast<size_t>(m_off + r0) * kTargetHeads + h) * n_splits + sp;
      *reinterpret_cast<float2*>(tmp_acc + off * kTargetHeadDim + c) = make_float2(o_acc[dt][0], o_acc[dt][1]);
    }
    if (r1 < m_rem) {
      size_t off = (static_cast<size_t>(m_off + r1) * kTargetHeads + h) * n_splits + sp;
      *reinterpret_cast<float2*>(tmp_acc + off * kTargetHeadDim + c) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
  }
  if (tid == 0) {
    if (r0 < m_rem) {
      size_t off = ((static_cast<size_t>(m_off + r0) * kTargetHeads + h) * n_splits + sp) * 2;
      tmp_ml[off + 0] = m0; tmp_ml[off + 1] = l0;
    }
    if (r1 < m_rem) {
      size_t off = ((static_cast<size_t>(m_off + r1) * kTargetHeads + h) * n_splits + sp) * 2;
      tmp_ml[off + 0] = m1; tmp_ml[off + 1] = l1;
    }
  }
}

__global__ void sdpa_splitkv_combine_og_kernel(
    const float* __restrict__ tmp_acc,
    const float* __restrict__ tmp_ml,
    const __nv_bfloat16* __restrict__ qkv_out,
    int n_splits,
    __nv_bfloat16* __restrict__ out,
    int M,
    bool out_f16 = false) {
  int h = blockIdx.x;
  int m = blockIdx.y;
  int lane = threadIdx.x;  // 32 lanes, 4 dims/lane
  if (h >= kTargetHeads || m >= M) return;
  int d0 = lane * 4;
  size_t base = (static_cast<size_t>(m) * kTargetHeads + h) * n_splits;

  float m_max = -1e30f;
  for (int sp = 0; sp < n_splits; ++sp) {
    float l = tmp_ml[(base + sp) * 2 + 1];
    if (l > 0.0f) m_max = fmaxf(m_max, tmp_ml[(base + sp) * 2 + 0]);
  }
  float l_tot = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int sp = 0; sp < n_splits; ++sp) {
    float l = tmp_ml[(base + sp) * 2 + 1];
    if (l > 0.0f) {
      float mp = tmp_ml[(base + sp) * 2 + 0];
      float w = exp2f(mp - m_max);
      l_tot += l * w;
      float4 p = *reinterpret_cast<const float4*>(tmp_acc + (base + sp) * kTargetHeadDim + d0);
      acc.x += p.x * w; acc.y += p.y * w; acc.z += p.z * w; acc.w += p.w * w;
    }
  }
  float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  uint2 ogv = *reinterpret_cast<const uint2*>(
      qkv_out + static_cast<size_t>(m) * kTargetQkvOut + kTargetQDim + 2 * kTargetKvDim +
      h * kTargetHeadDim + d0);
  const __nv_bfloat162* ogb = reinterpret_cast<const __nv_bfloat162*>(&ogv);
  float2 og0 = __bfloat1622float2(ogb[0]);
  float2 og1 = __bfloat1622float2(ogb[1]);
  float ox = acc.x * inv_l / (1.0f + expf(-og0.x));
  float oy = acc.y * inv_l / (1.0f + expf(-og0.y));
  float oz = acc.z * inv_l / (1.0f + expf(-og1.x));
  float ow = acc.w * inv_l / (1.0f + expf(-og1.y));
  if (out_f16) {
    __half2 h2[2] = {
        __floats2half2_rn(fminf(fmaxf(ox, -65504.0f), 65504.0f),
                          fminf(fmaxf(oy, -65504.0f), 65504.0f)),
        __floats2half2_rn(fminf(fmaxf(oz, -65504.0f), 65504.0f),
                          fminf(fmaxf(ow, -65504.0f), 65504.0f)),
    };
    *reinterpret_cast<uint2*>(
        reinterpret_cast<__half*>(out) + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(h2);
  } else {
    __nv_bfloat162 out2[2] = {
        __floats2bfloat162_rn(ox, oy),
        __floats2bfloat162_rn(oz, ow),
    };
    *reinterpret_cast<uint2*>(
        out + static_cast<size_t>(m) * kTargetQDim + h * kTargetHeadDim + d0) =
        *reinterpret_cast<const uint2*>(out2);
  }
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

__global__ void argmax_bf16_pair_mapped_kernel(
    const __nv_bfloat16* __restrict__ logits_hi,
    int V_hi, int stride_hi,
    const __nv_bfloat16* __restrict__ logits_lo,
    int V_lo, int stride_lo,
    const int32_t* __restrict__ d_perm,
    int M,
    int32_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  if (m >= M) return;
  float best_v = -INFINITY;
  int32_t best_i = 0x7FFFFFFF;
  auto scan = [&](const __nv_bfloat16* row, int V, int perm_off) {
    int n_vec = V >> 3;
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
      int col = i << 3;
      uint4 v4 = *reinterpret_cast<const uint4*>(row + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        if (f.x >= best_v) {
          int32_t oi = d_perm[perm_off + col + j * 2];
          if (f.x > best_v || oi < best_i) { best_v = f.x; best_i = oi; }
        }
        if (f.y >= best_v) {
          int32_t oi = d_perm[perm_off + col + j * 2 + 1];
          if (f.y > best_v || oi < best_i) { best_v = f.y; best_i = oi; }
        }
      }
    }
    for (int col = (n_vec << 3) + threadIdx.x; col < V; col += blockDim.x) {
      float f = __bfloat162float(row[col]);
      if (f >= best_v) {
        int32_t oi = d_perm[perm_off + col];
        if (f > best_v || oi < best_i) { best_v = f; best_i = oi; }
      }
    }
  };
  scan(logits_hi + static_cast<size_t>(m) * stride_hi, V_hi, 0);
  scan(logits_lo + static_cast<size_t>(m) * stride_lo, V_lo, stride_hi);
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
    int32_t fi = (lane < 8) ? bi[lane] : 0x7FFFFFFF;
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
      !out_fp8 || !out_sc || M <= 0 || K <= 0 || K > 8192 || (K & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  float fp8_max = (M >= 128 && get_marlin_prefill_f16acc_enabled()) ? 16.0f : 240.0f;
  post_norm_res_add_rmsnorm_to_fp8_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, residual_in, post_weight_fp32, next_weight_fp32, residual_out,
      tap_out_opt, tap_stride_elems, out_fp8, out_sc, post_eps, next_eps, fp8_max, K);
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
      !out_fp4 || !out_sc || M <= 0 || K <= 0 || K > 8192 || (K & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  post_norm_res_add_rmsnorm_to_nvfp4_k6656_kernel<<<static_cast<unsigned>(M), 512, 0, stream>>>(
      x, residual_in, post_weight_fp32, next_weight_fp32, residual_out,
      act_gs_ptr, out_fp4, out_sc, post_eps, next_eps, K);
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

cudaError_t qk_norm_rope_kv_write_nvfp4(
    const __nv_bfloat16* qkv_out,
    const int32_t* positions,
    const float* inv_freq_opt,
    bool use_rope,
    bool is_ring,
    int cache_cap,
    __nv_bfloat16* q_out,
    uint8_t* k_q_cache,
    uint8_t* k_s_cache,
    uint8_t* v_q_cache,
    uint8_t* v_s_cache,
    int M,
    cudaStream_t stream,
    int kv_slot_base,
    const int32_t* d_kv_slot_base) {
  if (!qkv_out || !positions || !q_out || !k_q_cache ||
      !v_q_cache || !v_s_cache || M <= 0) {
    return cudaErrorInvalidValue;
  }
  if (use_rope && !inv_freq_opt) return cudaErrorInvalidValue;
  dim3 grid((kTargetHeads + 2 * kTargetKvHeads + 3) / 4, static_cast<unsigned>(M));
  if (k_s_cache == nullptr) {
    qk_norm_rope_kv_write_nvfp4_kernel<true><<<grid, 128, 0, stream>>>(
        qkv_out, positions, inv_freq_opt, use_rope, is_ring, cache_cap,
        q_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, M, kv_slot_base, d_kv_slot_base);
  } else {
    qk_norm_rope_kv_write_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        qkv_out, positions, inv_freq_opt, use_rope, is_ring, cache_cap,
        q_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, M, kv_slot_base, d_kv_slot_base);
  }
  return cudaGetLastError();
}

static int get_sdpa_prefill_warps(int M, int default_w = 4) {
  static int env_w = -1;
  if (env_w < 0) {
    if (const char* s = (std::getenv("SMIDDY_SDPA_PREFILL_WARPS") ? std::getenv("SMIDDY_SDPA_PREFILL_WARPS") : std::getenv("GLIMMER_SDPA_PREFILL_WARPS"))) {
      int v = std::atoi(s);
      env_w = (v == 8 || v == 16 || v == 4) ? v : 0;
    } else {
      env_w = 0;
    }
  }
  int w = (env_w > 0) ? env_w : default_w;
  return (M >= 256) ? w : 4;
}

template <bool F16_ACC, bool K_FP8>
static void launch_sdpa_prefill_w(
    int warps,
    const __nv_bfloat16* q, const __nv_bfloat16* qkv_out,
    const uint8_t* kq, const uint8_t* ks, const uint8_t* vq, const uint8_t* vs,
    const int32_t* pos, bool is_ring, int cache_cap, int window_size,
    float* bs, int max_b, const int32_t* sel, const int32_t* cnt, int max_sel,
    __nv_bfloat16* out, int M, bool out_f16, cudaStream_t stream) {
  if (warps == 16) {
    dim3 g(kTargetKvHeads, static_cast<unsigned>((M + 15) / 16));
    sdpa_prefill_og_nvfp4_mma_kernel<16, 32, F16_ACC, K_FP8><<<g, 512, 0, stream>>>(
        q, qkv_out, kq, ks, vq, vs, pos, is_ring, cache_cap, window_size, bs, max_b, sel, cnt, max_sel, out, M, out_f16);
  } else if (warps == 8) {
    dim3 g(kTargetKvHeads * 2, static_cast<unsigned>((M + 15) / 16));
    sdpa_prefill_og_nvfp4_mma_kernel<8, 32, F16_ACC, K_FP8><<<g, 256, 0, stream>>>(
        q, qkv_out, kq, ks, vq, vs, pos, is_ring, cache_cap, window_size, bs, max_b, sel, cnt, max_sel, out, M, out_f16);
  } else {
    dim3 g(kTargetKvHeads * 4, static_cast<unsigned>((M + 15) / 16));
    sdpa_prefill_og_nvfp4_mma_kernel<4, 32, F16_ACC, K_FP8><<<g, 128, 0, stream>>>(
        q, qkv_out, kq, ks, vq, vs, pos, is_ring, cache_cap, window_size, bs, max_b, sel, cnt, max_sel, out, M, out_f16);
  }
}

cudaError_t sdpa_og_nvfp4(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    bool is_ring,
    int cache_cap,
    int window_size,
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,
    float* tmp_ml,
    __nv_bfloat16* out,
    int M, cudaStream_t stream,
    bool out_f16) {
  if (!q || !qkv_out || !k_q_cache || !v_q_cache || !v_s_cache ||
      !positions || !out || M <= 0) {
    return cudaErrorInvalidValue;
  }
  bool k_fp8 = (k_s_cache == nullptr);
  int span = max_pos_hint - min_pos_hint + 1;
  if (M > 16) {
    int warps = get_sdpa_prefill_warps(M, 4);
    bool f16a = get_marlin_prefill_f16acc_enabled();
    if (k_fp8) {
      if (f16a) launch_sdpa_prefill_w<true, true>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, is_ring, cache_cap, window_size, nullptr, 0, nullptr, nullptr, 0, out, M, out_f16, stream);
      else launch_sdpa_prefill_w<false, true>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, is_ring, cache_cap, window_size, nullptr, 0, nullptr, nullptr, 0, out, M, out_f16, stream);
    } else if (f16a) {
      launch_sdpa_prefill_w<true, false>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, is_ring, cache_cap, window_size, nullptr, 0, nullptr, nullptr, 0, out, M, out_f16, stream);
    } else {
      launch_sdpa_prefill_w<false, false>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, is_ring, cache_cap, window_size, nullptr, 0, nullptr, nullptr, 0, out, M, out_f16, stream);
    }
    return cudaGetLastError();
  }
  if (!tmp_acc || !tmp_ml) {
    dim3 grid(kTargetKvHeads * 2, static_cast<unsigned>(M));
    if (k_fp8) {
      sdpa_dense_og_nvfp4_kernel<true><<<grid, 256, 0, stream>>>(
          q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
          positions, is_ring, cache_cap, window_size, out, M, out_f16);
    } else {
      sdpa_dense_og_nvfp4_kernel<false><<<grid, 256, 0, stream>>>(
          q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
          positions, is_ring, cache_cap, window_size, out, M, out_f16);
    }
    return cudaGetLastError();
  }
  // Tuned on RTX 5080 (saves -0.56 ms/step @ span=216, -0.39 ms @ 1024, -0.29 ms @ 2048 vs prior dispatch).
  int n_splits = (span <= 64) ? 2 : ((span <= 128) ? 4 : ((span <= 512) ? 8 : ((span <= 2048) ? 12 : 16)));
  dim3 grid(kTargetKvHeads * 4, static_cast<unsigned>(n_splits));
  if (k_fp8) {
    sdpa_splitkv_nvfp4_kernel<true><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, is_ring, cache_cap, window_size, n_splits, tmp_acc, tmp_ml, M,
        nullptr, 0, nullptr, nullptr, 0);
  } else {
    sdpa_splitkv_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, is_ring, cache_cap, window_size, n_splits, tmp_acc, tmp_ml, M,
        nullptr, 0, nullptr, nullptr, 0);
  }
  dim3 grid_c(kTargetHeads, static_cast<unsigned>(M));
  sdpa_splitkv_combine_og_kernel<<<grid_c, 32, 0, stream>>>(
      tmp_acc, tmp_ml, qkv_out, n_splits, out, M, out_f16);
  return cudaGetLastError();
}

cudaError_t tidal_clear_scores(float* block_scores, int total_entries, cudaStream_t stream) {
  if (!block_scores || total_entries <= 0) return cudaErrorInvalidValue;
  int blocks = (total_entries + 255) / 256;
  tidal_clear_scores_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<int32_t*>(block_scores), total_entries);
  return cudaGetLastError();
}

cudaError_t tidal_select_blocks(
    const float* block_scores, int n_blocks, int max_blocks,
    int sink_blocks, int local_blocks, int topk_blocks,
    int32_t* sel_blocks, int32_t* sel_counts, int max_sel, cudaStream_t stream,
    const int32_t* d_n_blocks) {
  if (!block_scores || !sel_blocks || !sel_counts || (n_blocks <= 0 && !d_n_blocks) || max_blocks > 8192) {
    return cudaErrorInvalidValue;
  }
  tidal_select_blocks_kernel<<<kTargetKvHeads, 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(block_scores), n_blocks, max_blocks,
      sink_blocks, local_blocks, topk_blocks, sel_blocks, sel_counts, max_sel, d_n_blocks);
  return cudaGetLastError();
}

cudaError_t sdpa_og_nvfp4_tidal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    int cache_cap,
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,
    float* tmp_ml,
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    bool out_f16) {
  if (!q || !qkv_out || !k_q_cache || !v_q_cache || !v_s_cache ||
      !positions || !tmp_acc || !tmp_ml || !out || M <= 0 || M > 16) {
    return cudaErrorInvalidValue;
  }
  int span = max_pos_hint - min_pos_hint + 1;
  int n_splits = sel_blocks ? 16 : ((span <= 8192) ? 16 : 32);
  dim3 grid(kTargetKvHeads * 4, static_cast<unsigned>(n_splits));
  if (k_s_cache == nullptr) {
    sdpa_splitkv_nvfp4_kernel<true><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, false, cache_cap, 0, n_splits, tmp_acc, tmp_ml, M,
        block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel);
  } else {
    sdpa_splitkv_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, false, cache_cap, 0, n_splits, tmp_acc, tmp_ml, M,
        block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel);
  }
  dim3 grid_c(kTargetHeads, static_cast<unsigned>(M));
  sdpa_splitkv_combine_og_kernel<<<grid_c, 32, 0, stream>>>(
      tmp_acc, tmp_ml, qkv_out, n_splits, out, M, out_f16);
  return cudaGetLastError();
}

// K-only stride-4 (16 sampled keys/block-64) BF16 Tensor-Core pre-scorer for long-context prefill.
// Grid: (kTargetKvHeads, ceil(n_score_blks / 4)), Block: 128 (4 warps).
// Loads each sampled K block ONCE; streams L2-resident raw BF16 Q; zero V reads, zero exp2f, zero atomics.
template <bool K_FP8 = false>
__global__ void __launch_bounds__(128)
tidal_prescore_nvfp4_stride4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_q_cache,
    const uint8_t* __restrict__ k_s_cache,
    int cache_cap,
    int n_score_blks,
    int32_t* __restrict__ block_scores_i,
    int max_blocks,
    int M) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float qs = kTargetAttnScale * kLog2E * (K_FP8 ? kK8InvScale : 1.0f);
  int kvh = blockIdx.x;
  int b0 = blockIdx.y * 4;
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;

  __shared__ __nv_bfloat16 sK[64][kTargetHeadDim + 8];
  __shared__ float s_wmax[4][4];

  const uint8_t* kq_base = k_q_cache + static_cast<size_t>(kvh) * cache_cap * (K_FP8 ? 128 : 64);
  const uint8_t* ks_base = k_s_cache ? (k_s_cache + static_cast<size_t>(kvh) * cache_cap * 8) : nullptr;

  for (int idx = threadIdx.x; idx < 64 * 4; idx += 128) {
    int tk = idx >> 2;
    int g4 = idx & 3;
    int blk_loc = tk >> 4;
    int j = tk & 15;
    int b = b0 + blk_loc;
    int d_base = g4 << 5;
    if (b < n_score_blks) {
      int p = (b << 6) + (j << 2);
      __nv_bfloat162 dk[16];
      if constexpr (K_FP8) {
        const uint4* ksrc = reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(p) * 128 + d_base);
        uint4 k0 = ksrc[0];
        uint4 k1 = ksrc[1];
        uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t kh0 = ops_cvt_e4m3x2_to_f16x2_u32(kw[i] & 0xFFFFu);
          uint32_t kh1 = ops_cvt_e4m3x2_to_f16x2_u32(kw[i] >> 16);
          dk[i * 2 + 0] = __float22bfloat162_rn(__half22float2(*reinterpret_cast<const __half2*>(&kh0)));
          dk[i * 2 + 1] = __float22bfloat162_rn(__half22float2(*reinterpret_cast<const __half2*>(&kh1)));
        }
      } else {
        uint4 kvec = *reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(p) * 64 + (g4 << 4));
        uint16_t ksc2 = *reinterpret_cast<const uint16_t*>(ks_base + static_cast<size_t>(p) * 8 + (g4 << 1));
        uint32_t kh_sc = ops_cvt_e4m3x2_to_f16x2_u32(ksc2);
        __half2 k_sc0 = __low2half2(*reinterpret_cast<const __half2*>(&kh_sc));
        __half2 k_sc1 = __high2half2(*reinterpret_cast<const __half2*>(&kh_sc));
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kvec);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          __half2 ks_cur = (i < 8) ? k_sc0 : k_sc1;
          uint32_t kh2 = ops_cvt_e2m1x2_to_f16x2_u32(kb[i]);
          __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&kh2), ks_cur);
          float2 f = __half22float2(h2);
          dk[i] = __float22bfloat162_rn(f);
        }
      }
      *reinterpret_cast<uint4*>(&sK[tk][d_base +  0]) = *reinterpret_cast<const uint4*>(&dk[0]);
      *reinterpret_cast<uint4*>(&sK[tk][d_base +  8]) = *reinterpret_cast<const uint4*>(&dk[4]);
      *reinterpret_cast<uint4*>(&sK[tk][d_base + 16]) = *reinterpret_cast<const uint4*>(&dk[8]);
      *reinterpret_cast<uint4*>(&sK[tk][d_base + 24]) = *reinterpret_cast<const uint4*>(&dk[12]);
    } else {
      *reinterpret_cast<uint4*>(&sK[tk][d_base +  0]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sK[tk][d_base +  8]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sK[tk][d_base + 16]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sK[tk][d_base + 24]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  int n_m_tiles = (M + 15) / 16;
  int n_q_tiles = 16 * n_m_tiles;
  float bmax[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

  for (int qt = wid; qt < n_q_tiles; qt += 4) {
    int h = kvh * 16 + (qt & 15);
    int m_base = (qt >> 4) * 16;
    int r0 = m_base + group, r1 = r0 + 8;
    const __nv_bfloat16* qr0 = (r0 < M) ? (q + (static_cast<size_t>(r0) * kTargetHeads + h) * kTargetHeadDim) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < M) ? (q + (static_cast<size_t>(r1) * kTargetHeads + h) * kTargetHeadDim) : nullptr;
    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int col = ks * 16 + tid * 2;
      uint32_t a0 = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + col) : 0u;
      uint32_t a1 = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + col) : 0u;
      uint32_t a2 = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + col + 8) : 0u;
      uint32_t a3 = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + col + 8) : 0u;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int kn = nt * 8 + group;
        uint32_t b0v = *reinterpret_cast<const uint32_t*>(&sK[kn][col]);
        uint32_t b1v = *reinterpret_cast<const uint32_t*>(&sK[kn][col + 8]);
        ops_mma_bf16_m16n8k16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], a0, a1, a2, a3, b0v, b1v);
      }
    }
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      float m0 = fmaxf(fmaxf(s_acc[bi * 2][0], s_acc[bi * 2][1]),
                       fmaxf(s_acc[bi * 2 + 1][0], s_acc[bi * 2 + 1][1]));
      float m1 = fmaxf(fmaxf(s_acc[bi * 2][2], s_acc[bi * 2][3]),
                       fmaxf(s_acc[bi * 2 + 1][2], s_acc[bi * 2 + 1][3]));
      if (r0 < M) bmax[bi] = fmaxf(bmax[bi], m0);
      if (r1 < M) bmax[bi] = fmaxf(bmax[bi], m1);
    }
  }
  #pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    float v = bmax[bi];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_wmax[wid][bi] = v;
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    int bi = threadIdx.x;
    int b = b0 + bi;
    if (b < n_score_blks) {
      float v = fmaxf(fmaxf(s_wmax[0][bi], s_wmax[1][bi]), fmaxf(s_wmax[2][bi], s_wmax[3][bi]));
      block_scores_i[static_cast<size_t>(kvh) * max_blocks + b] = float_to_ordered_int(v * qs);
    }
  }
}

cudaError_t tidal_prescore_nvfp4_stride4(
    const __nv_bfloat16* q,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    int cache_cap,
    int n_score_blks,
    float* block_scores_out,
    int max_blocks,
    int M,
    cudaStream_t stream) {
  if (!q || !k_q_cache || !block_scores_out || n_score_blks <= 0 || M <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(kTargetKvHeads, static_cast<unsigned>((n_score_blks + 3) / 4));
  if (k_s_cache == nullptr) {
    tidal_prescore_nvfp4_stride4_kernel<true><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, cache_cap, n_score_blks,
        reinterpret_cast<int32_t*>(block_scores_out), max_blocks, M);
  } else {
    tidal_prescore_nvfp4_stride4_kernel<false><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, cache_cap, n_score_blks,
        reinterpret_cast<int32_t*>(block_scores_out), max_blocks, M);
  }
  return cudaGetLastError();
}

cudaError_t sdpa_prefill_og_nvfp4_tidal(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    int cache_cap,
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    bool out_f16) {
  if (!q || !qkv_out || !k_q_cache || !v_q_cache || !v_s_cache ||
      !positions || !out || M <= 0) {
    return cudaErrorInvalidValue;
  }
  int warps = get_sdpa_prefill_warps(M, (k_s_cache != nullptr) ? 16 : 4);
  bool f16a = get_marlin_prefill_f16acc_enabled();
  if (k_s_cache == nullptr) {
    if (f16a) launch_sdpa_prefill_w<true, true>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, false, cache_cap, 0, block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, out, M, out_f16, stream);
    else launch_sdpa_prefill_w<false, true>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, false, cache_cap, 0, block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, out, M, out_f16, stream);
  } else if (f16a) {
    launch_sdpa_prefill_w<true, false>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, false, cache_cap, 0, block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, out, M, out_f16, stream);
  } else {
    launch_sdpa_prefill_w<false, false>(warps, q, qkv_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, positions, false, cache_cap, 0, block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, out, M, out_f16, stream);
  }
  return cudaGetLastError();
}

__global__ void compact_kv_nvfp4_all_layers_kernel(
    const KvCompactLayerDesc* __restrict__ layers,
    int n_layers,
    int dst_base,
    const int32_t* __restrict__ win_nodes,
    int n_win) {
  int l = blockIdx.x;
  int kvh = blockIdx.y;
  int lane = threadIdx.x;
  if (l >= n_layers || kvh >= kTargetKvHeads) return;
  KvCompactLayerDesc d = layers[l];
  bool k_fp8 = (d.ks == nullptr);
  uint8_t* kq = d.kq + static_cast<size_t>(kvh) * d.cache_cap * (k_fp8 ? 128 : 64);
  uint8_t* ks = k_fp8 ? nullptr : (d.ks + static_cast<size_t>(kvh) * d.cache_cap * 8);
  uint8_t* vq = d.vq + static_cast<size_t>(kvh) * d.cache_cap * 64;
  uint8_t* vs = d.vs + static_cast<size_t>(kvh) * d.cache_cap * 8;
  for (int k = 0; k < n_win; ++k) {
    int src_node = win_nodes[k];
    if (src_node == k) continue;
    int s_pos = dst_base + src_node;
    int d_pos = dst_base + k;
    int s_slot = d.is_ring ? (s_pos % d.cache_cap) : s_pos;
    int d_slot = d.is_ring ? (d_pos % d.cache_cap) : d_pos;
    if (k_fp8) {
      if (lane < 8) {
        int o = lane * 16;
        *reinterpret_cast<uint4*>(kq + static_cast<size_t>(d_slot) * 128 + o) =
            *reinterpret_cast<const uint4*>(kq + static_cast<size_t>(s_slot) * 128 + o);
      }
      if (lane < 4) {
        int o = lane * 16;
        *reinterpret_cast<uint4*>(vq + static_cast<size_t>(d_slot) * 64 + o) =
            *reinterpret_cast<const uint4*>(vq + static_cast<size_t>(s_slot) * 64 + o);
      }
      if (lane == 0) {
        *reinterpret_cast<uint2*>(vs + static_cast<size_t>(d_slot) * 8) =
            *reinterpret_cast<const uint2*>(vs + static_cast<size_t>(s_slot) * 8);
      }
    } else {
      if (lane < 4) {
        int o = lane * 16;
        *reinterpret_cast<uint4*>(kq + static_cast<size_t>(d_slot) * 64 + o) =
            *reinterpret_cast<const uint4*>(kq + static_cast<size_t>(s_slot) * 64 + o);
        *reinterpret_cast<uint4*>(vq + static_cast<size_t>(d_slot) * 64 + o) =
            *reinterpret_cast<const uint4*>(vq + static_cast<size_t>(s_slot) * 64 + o);
      }
      if (lane == 0) {
        *reinterpret_cast<uint2*>(ks + static_cast<size_t>(d_slot) * 8) =
            *reinterpret_cast<const uint2*>(ks + static_cast<size_t>(s_slot) * 8);
        *reinterpret_cast<uint2*>(vs + static_cast<size_t>(d_slot) * 8) =
            *reinterpret_cast<const uint2*>(vs + static_cast<size_t>(s_slot) * 8);
      }
    }
  }
}

__global__ void compact_rows_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ buf,
    int row_elems,
    const int32_t* __restrict__ win_nodes,
    int n_win) {
  int n_u4 = row_elems >> 3;
  for (int k = 0; k < n_win; ++k) {
    int src_node = win_nodes[k];
    if (src_node == k) continue;
    uint4* dst = reinterpret_cast<uint4*>(buf + static_cast<size_t>(k) * row_elems);
    const uint4* src = reinterpret_cast<const uint4*>(buf + static_cast<size_t>(src_node) * row_elems);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += gridDim.x * blockDim.x) {
      dst[i] = src[i];
    }
    __syncthreads();
  }
}

cudaError_t sdpa_og_nvfp4_tree(
    const __nv_bfloat16* q,
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_q_cache,
    const uint8_t* k_s_cache,
    const uint8_t* v_q_cache,
    const uint8_t* v_s_cache,
    const int32_t* positions,
    const uint64_t* tree_mask,
    int tree_base_pos,
    bool is_ring,
    int cache_cap,
    int window_size,
    int min_pos_hint,
    int max_pos_hint,
    float* tmp_acc,
    float* tmp_ml,
    float* block_scores_out,
    int max_blocks,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int max_sel,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream,
    const int32_t* d_tree_base_pos,
    bool out_f16) {
  if (!q || !qkv_out || !k_q_cache || !v_q_cache || !v_s_cache ||
      !positions || !tree_mask || !tmp_acc || !tmp_ml || !out || M <= 0 || M > 64) {
    return cudaErrorInvalidValue;
  }
  int span = max_pos_hint - min_pos_hint + 1;
  int n_splits = (M > 16)
      ? (sel_blocks ? 8 : ((span <= 64) ? 2 : ((span <= 256) ? 4 : ((span <= 2048) ? 6 : 8))))
      : (sel_blocks ? 16 : ((span <= 64) ? 2 : ((span <= 128) ? 4 : ((span <= 512) ? 8 : ((span <= 2048) ? 12 : 16)))));
  // 128-thread grid.z=(M+15)/16 beats 256-thread 52KB-smem kernel by 0.4-0.9ms on sm_120
  // because higher CTA occupancy hides KV latency while L2 serves the shared KV tiles.
  dim3 grid(kTargetKvHeads * 4, static_cast<unsigned>(n_splits), static_cast<unsigned>((M + 15) / 16));
  if (k_s_cache == nullptr) {
    sdpa_splitkv_nvfp4_kernel<true><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, is_ring, cache_cap, window_size, n_splits, tmp_acc, tmp_ml, M,
        block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, tree_mask, tree_base_pos, d_tree_base_pos);
  } else {
    sdpa_splitkv_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        q, k_q_cache, k_s_cache, v_q_cache, v_s_cache,
        positions, is_ring, cache_cap, window_size, n_splits, tmp_acc, tmp_ml, M,
        block_scores_out, max_blocks, sel_blocks, sel_counts, max_sel, tree_mask, tree_base_pos, d_tree_base_pos);
  }
  dim3 grid_c(kTargetHeads, static_cast<unsigned>(M));
  sdpa_splitkv_combine_og_kernel<<<grid_c, 32, 0, stream>>>(
      tmp_acc, tmp_ml, qkv_out, n_splits, out, M, out_f16);
  return cudaGetLastError();
}

cudaError_t compact_kv_nvfp4_all_layers(
    const KvCompactLayerDesc* d_layers,
    int n_layers,
    int dst_base,
    const int32_t* d_win_nodes,
    int n_win,
    cudaStream_t stream) {
  if (!d_layers || !d_win_nodes || n_layers <= 0 || n_win <= 1) return cudaSuccess;
  dim3 grid(static_cast<unsigned>(n_layers), kTargetKvHeads);
  compact_kv_nvfp4_all_layers_kernel<<<grid, 32, 0, stream>>>(
      d_layers, n_layers, dst_base, d_win_nodes, n_win);
  return cudaGetLastError();
}

cudaError_t compact_rows_bf16_inplace(
    __nv_bfloat16* buf,
    int row_elems,
    const int32_t* d_win_nodes,
    int n_win,
    cudaStream_t stream) {
  if (!buf || !d_win_nodes || n_win <= 1) return cudaSuccess;
  compact_rows_bf16_inplace_kernel<<<1, 256, 0, stream>>>(buf, row_elems, d_win_nodes, n_win);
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

cudaError_t argmax_bf16_pair_mapped(
    const __nv_bfloat16* logits_hi, int V_hi, int stride_hi,
    const __nv_bfloat16* logits_lo, int V_lo, int stride_lo,
    const int32_t* d_perm, int M, int32_t* out_ids, cudaStream_t stream) {
  if (!logits_hi || !logits_lo || !d_perm || !out_ids || M <= 0 || V_hi <= 0 || V_lo <= 0) {
    return cudaErrorInvalidValue;
  }
  argmax_bf16_pair_mapped_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      logits_hi, V_hi, stride_hi, logits_lo, V_lo, stride_lo, d_perm, M, out_ids);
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

__global__ void quant_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ act_gs_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int M, int K) {
  int n_blocks16 = K >> 4;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * n_blocks16;
  if (idx >= total) return;
  int m = idx / n_blocks16;
  int b = idx - m * n_blocks16;
  int col = b << 4;
  float act_gs = act_gs_ptr ? act_gs_ptr[0] : 1.0f;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K + col;
  uint4 xv0 = *reinterpret_cast<const uint4*>(xr);
  uint4 xv1 = *reinterpret_cast<const uint4*>(xr + 8);
  const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
  const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
  float vals[16];
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f0 = __bfloat1622float2(xb0[j]);
    float2 f1 = __bfloat1622float2(xb1[j]);
    vals[j * 2 + 0] = f0.x; vals[j * 2 + 1] = f0.y;
    vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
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

cudaError_t quant_bf16_to_nvfp4(
    const __nv_bfloat16* x,
    const float* act_gs_ptr,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
  if (!x || !out_fp4 || !out_sc || M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
  int total = M * (K >> 4);
  int blocks = (total + 255) / 256;
  quant_bf16_to_nvfp4_kernel<<<blocks, 256, 0, stream>>>(x, act_gs_ptr, out_fp4, out_sc, M, K);
  return cudaGetLastError();
}

}  // namespace smiddy::cuda
