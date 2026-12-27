/*
 * Marlin-Sm120 Pro AOTI CUDA C shims for Blackwell (sm_120a).
 *
 * Compiled directly inside `aoti_cuda_shims` (`libaoti_cuda_shims.so`) with
 * `sm_120a` codegen enabled so `mxf4nvf4` PTX compiles cleanly with zero
 * register spills while non-Blackwell targets remain safely guarded.
 */

#include "marlin_sm120_shims.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <executorch/backends/aoti/slim/cuda/guard.h>
#include <executorch/backends/aoti/utils.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/runtime/platform/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace executorch::backends::cuda {

namespace {

// Persistent per-device L2 Split-K scratch (allocated once before CUDA graph capture).
// Covers max split-K workspace: 256 N-tiles * 8 splits * 32 rows * 64 cols * 4B = 16 MB.
constexpr size_t kWorkspaceBytes = 20ULL * 1024ULL * 1024ULL;
constexpr size_t kLocksBytes = 256ULL * 1024ULL;

template <typename KernelFn>
inline void ensure_max_smem(KernelFn kernel, size_t smem) {
  if (smem > 49152ULL) {
    (void)cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
  }
}

template <typename WeightT>
__device__ __forceinline__ void load_w8(const WeightT* p, float out[8]) {
  if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
    uint4 wv = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(wb[j]);
      out[j * 2 + 0] = wf.x;
      out[j * 2 + 1] = wf.y;
    }
  } else {
    float4 w0 = *reinterpret_cast<const float4*>(p);
    float4 w1 = *reinterpret_cast<const float4*>(p + 4);
    out[0] = w0.x; out[1] = w0.y; out[2] = w0.z; out[3] = w0.w;
    out[4] = w1.x; out[5] = w1.y; out[6] = w1.z; out[7] = w1.w;
  }
}

struct MarlinScratch {
  float* workspace = nullptr;
  int* locks = nullptr;
  bool ready = false;
};

MarlinScratch* get_or_init_scratch(int device, cudaStream_t stream) {
  static auto* mu = new std::mutex();
  static auto* table = new std::unordered_map<int, MarlinScratch>();

  {
    std::lock_guard<std::mutex> lock(*mu);
    auto it = table->find(device);
    if (it != table->end() && it->second.ready) {
      return &it->second;
    }
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    ET_LOG(
        Error,
        "marlin_sm120: Split-K scratch not initialized before CUDA graph capture (device %d)",
        device);
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(*mu);
  MarlinScratch& sc = (*table)[device];
  if (sc.ready) {
    return &sc;
  }
  void* ws_ptr = nullptr;
  void* lk_ptr = nullptr;
  if (cudaMalloc(&ws_ptr, kWorkspaceBytes) != cudaSuccess ||
      cudaMalloc(&lk_ptr, kLocksBytes) != cudaSuccess) {
    if (ws_ptr) {
      cudaFree(ws_ptr);
    }
    if (lk_ptr) {
      cudaFree(lk_ptr);
    }
    (void)cudaGetLastError();
    ET_LOG(Error, "marlin_sm120: failed to allocate persistent Split-K scratch");
    return nullptr;
  }
  if (cudaMemsetAsync(lk_ptr, 0, kLocksBytes, stream) != cudaSuccess) {
    cudaFree(ws_ptr);
    cudaFree(lk_ptr);
    (void)cudaGetLastError();
    return nullptr;
  }
  sc.workspace = static_cast<float*>(ws_ptr);
  sc.locks = static_cast<int*>(lk_ptr);
  sc.ready = true;
  return &sc;
}

// ---------------- PTX helpers (sm_120a guarded) ----------------
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2_u32(uint32_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t h2;
  asm volatile(
      "{ .reg .b8 x; cvt.u8.u32 x, %1; cvt.rn.f16x2.e2m1x2 %0, x; }\n"
      : "=r"(h2)
      : "r"(b));
  return h2;
#else
  (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_u32(uint32_t b2) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t h2;
  asm volatile(
      "{ .reg .b16 x; cvt.u16.u32 x, %1; cvt.rn.f16x2.e4m3x2 %0, x; }\n"
      : "=r"(h2)
      : "r"(b2));
  return h2;
#else
  (void)b2;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
  return out;
#else
  (void)h2;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t out;
  asm volatile(
      "{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\ncvt.u32.u8 %0, r;\n}\n"
      : "=r"(out)
      : "f"(a), "f"(b));
  return static_cast<uint8_t>(out & 0xFFu);
#else
  (void)a;
  (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
  __nv_fp8_e4m3 f(fminf(fmaxf(x, 0.0f), 448.0f));
  return static_cast<uint8_t>(f.__x & 0x7Fu);
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
  __nv_fp8_e4m3 f;
  f.__x = static_cast<uint8_t>(u & 0x7Fu);
  return static_cast<float>(f);
}

__device__ __forceinline__ __half2 h2_mul(uint32_t a, __half2 b) {
  return __hmul2(*reinterpret_cast<const __half2*>(&a), b);
}

__device__ __forceinline__ void cp_async_16B_L2(void* smem_dst, const void* gmem_src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(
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
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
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

// GROUP_M=8 CTA L2 swizzling (keeps 96 MB L2 hot during prefill M >= 512).
__device__ __forceinline__ void swizzle_mn(
    int& n_tile_idx, int& m_tile_idx, int grid_n, int grid_m, bool enable) {
  if (!enable || grid_m < 8) {
    n_tile_idx = blockIdx.x;
    m_tile_idx = blockIdx.z;
    return;
  }
  constexpr int kGroupM = 8;
  int pid = blockIdx.z * grid_n + blockIdx.x;
  int num_pid_in_group = kGroupM * grid_n;
  int group_id = pid / num_pid_in_group;
  int first_pid_m = group_id * kGroupM;
  int group_size_m = min(grid_m - first_pid_m, kGroupM);
  int pid_in_group = pid - group_id * num_pid_in_group;
  m_tile_idx = first_pid_m + (pid_in_group % group_size_m);
  n_tile_idx = pid_in_group / group_size_m;
}

// ---------------- Fused Residual + RMSNorm + Quant kernels ----------------
template <typename WeightT>
__global__ void res_rmsnorm_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res,
    const WeightT* __restrict__ w,
    __nv_bfloat16* __restrict__ out_res,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    const float* __restrict__ act_gs_ptr,
    float eps,
    int M, int K) {
  int m = blockIdx.x;
  if (m >= M) return;
  float act_gs = act_gs_ptr ? act_gs_ptr[0] : 1.0f;
  const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * K;
  const __nv_bfloat16* r_row = res ? (res + static_cast<size_t>(m) * K) : nullptr;
  __nv_bfloat16* or_row = out_res ? (out_res + static_cast<size_t>(m) * K) : nullptr;

  extern __shared__ float smem_h[];
  int n_blocks16 = K >> 4;
  float sum_sq = 0.0f;
  for (int b = threadIdx.x; b < n_blocks16; b += blockDim.x) {
    int col = b << 4;
    uint4 xv0 = *reinterpret_cast<const uint4*>(x_row + col);
    uint4 xv1 = *reinterpret_cast<const uint4*>(x_row + col + 8);
    __nv_bfloat162* xb0 = reinterpret_cast<__nv_bfloat162*>(&xv0);
    __nv_bfloat162* xb1 = reinterpret_cast<__nv_bfloat162*>(&xv1);
    if (r_row) {
      uint4 rv0 = *reinterpret_cast<const uint4*>(r_row + col);
      uint4 rv1 = *reinterpret_cast<const uint4*>(r_row + col + 8);
      __nv_bfloat162* rb0 = reinterpret_cast<__nv_bfloat162*>(&rv0);
      __nv_bfloat162* rb1 = reinterpret_cast<__nv_bfloat162*>(&rv1);
      __nv_bfloat162 ob0[4], ob1[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(xb0[j]);
        float2 g0 = __bfloat1622float2(rb0[j]);
        float h0x = f0.x + g0.x, h0y = f0.y + g0.y;
        smem_h[col + j * 2 + 0] = h0x; smem_h[col + j * 2 + 1] = h0y;
        ob0[j] = __floats2bfloat162_rn(h0x, h0y);
        sum_sq += h0x * h0x + h0y * h0y;

        float2 f1 = __bfloat1622float2(xb1[j]);
        float2 g1 = __bfloat1622float2(rb1[j]);
        float h1x = f1.x + g1.x, h1y = f1.y + g1.y;
        smem_h[col + 8 + j * 2 + 0] = h1x; smem_h[col + 8 + j * 2 + 1] = h1y;
        ob1[j] = __floats2bfloat162_rn(h1x, h1y);
        sum_sq += h1x * h1x + h1y * h1y;
      }
      if (or_row) {
        *reinterpret_cast<uint4*>(or_row + col) = *reinterpret_cast<const uint4*>(ob0);
        *reinterpret_cast<uint4*>(or_row + col + 8) = *reinterpret_cast<const uint4*>(ob1);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(xb0[j]);
        smem_h[col + j * 2 + 0] = f0.x; smem_h[col + j * 2 + 1] = f0.y;
        sum_sq += f0.x * f0.x + f0.y * f0.y;
        float2 f1 = __bfloat1622float2(xb1[j]);
        smem_h[col + 8 + j * 2 + 0] = f1.x; smem_h[col + 8 + j * 2 + 1] = f1.y;
        sum_sq += f1.x * f1.x + f1.y * f1.y;
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  __shared__ float red[8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) red[wid] = sum_sq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) red[0] = rsqrtf(v / static_cast<float>(K) + eps);
  }
  __syncthreads();
  float inv_rms = red[0];

  uint8_t* fp4_row = out_fp4 + static_cast<size_t>(m) * (K >> 1);
  uint8_t* sc_row = out_sc + static_cast<size_t>(m) * n_blocks16;
  for (int b = threadIdx.x; b < n_blocks16; b += blockDim.x) {
    int col = b << 4;
    float wf0[8], wf1[8];
    load_w8(w + col, wf0);
    load_w8(w + col + 8, wf1);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float y0 = smem_h[col + j] * inv_rms * wf0[j];
      vals[j] = y0;
      amax = fmaxf(amax, fabsf(y0));
      float y1 = smem_h[col + 8 + j] * inv_rms * wf1[j];
      vals[8 + j] = y1;
      amax = fmaxf(amax, fabsf(y1));
    }
    uint8_t sc_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * act_gs);
    float sc_f = ue4m3_to_f32(sc_u8);
    float inv_sc = (sc_f > 0.0f) ? (act_gs / sc_f) : 0.0f;
    uint8_t p8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      p8[j] = cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
    }
    *reinterpret_cast<uint2*>(fp4_row + (b << 3)) = *reinterpret_cast<const uint2*>(p8);
    sc_row[b] = sc_u8;
  }
}

template <typename WeightT>
__global__ void res_rmsnorm_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res,
    const WeightT* __restrict__ w,
    __nv_bfloat16* __restrict__ out_res,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    float eps,
    int M, int K) {
  int m = blockIdx.x;
  if (m >= M) return;
  const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * K;
  const __nv_bfloat16* r_row = res ? (res + static_cast<size_t>(m) * K) : nullptr;
  __nv_bfloat16* or_row = out_res ? (out_res + static_cast<size_t>(m) * K) : nullptr;
  extern __shared__ float smem_h[];
  int n_vec = K >> 3;
  float sum_sq = 0.0f;
  for (int idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
    int col = idx << 3;
    uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    if (r_row) {
      uint4 rv = *reinterpret_cast<const uint4*>(r_row + col);
      const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
      __nv_bfloat162 ob[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(xb[j]);
        float2 g = __bfloat1622float2(rb[j]);
        float hx = f.x + g.x, hy = f.y + g.y;
        smem_h[col + j * 2 + 0] = hx; smem_h[col + j * 2 + 1] = hy;
        ob[j] = __floats2bfloat162_rn(hx, hy);
        sum_sq += hx * hx + hy * hy;
      }
      if (or_row) *reinterpret_cast<uint4*>(or_row + col) = *reinterpret_cast<const uint4*>(ob);
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(xb[j]);
        smem_h[col + j * 2 + 0] = f.x; smem_h[col + j * 2 + 1] = f.y;
        sum_sq += f.x * f.x + f.y * f.y;
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  __shared__ float red[8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) red[wid] = sum_sq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) red[0] = rsqrtf(v / static_cast<float>(K) + eps);
  }
  __syncthreads();
  float inv_rms = red[0];

  float amax = 0.0f;
  for (int idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
    int col = idx << 3;
    float wf[8];
    load_w8(w + col, wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float y = smem_h[col + j] * inv_rms * wf[j];
      smem_h[col + j] = y;
      amax = fmaxf(amax, fabsf(y));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float sc = red[0] / 240.0f;
  float inv_sc = 240.0f / red[0];
  if (threadIdx.x == 0) out_sc[m] = sc;

  __nv_fp8_e4m3* fp8_row = out_fp8 + static_cast<size_t>(m) * K;
  for (int idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
    int col = idx << 3;
    uint8_t p8[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      __nv_fp8x2_e4m3 q(make_float2(smem_h[col + j * 2 + 0] * inv_sc, smem_h[col + j * 2 + 1] * inv_sc));
      uint16_t raw = q.__x;
      p8[j * 2 + 0] = static_cast<uint8_t>(raw & 0xFFu);
      p8[j * 2 + 1] = static_cast<uint8_t>(raw >> 8);
    }
    *reinterpret_cast<uint2*>(fp8_row + col) = *reinterpret_cast<const uint2*>(p8);
  }
}

// ---------------- Vectorized L2 Split-K epilogue ----------------
template <int M_TILES, int WARPS, int N_REPS, int SPLIT_K>
__device__ __forceinline__ void marlin_epilogue_f4(
    float acc[N_REPS][2][M_TILES][4],
    const float* __restrict__ A_sc,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int m_tile_idx, int n_tile_idx, int k_split_idx,
    int M, int N,
    const float* __restrict__ w_pts,
    bool w_pts_per_row,
    float inv_a_gs,
    int warp_id, int lane) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN = WARPS * N_REPS * 16;
  int group = lane >> 2;
  int tid = lane & 3;
  int m_base = m_tile_idx * M_MAX;
  int n_base = n_tile_idx * BN;
  int tile_linear = m_tile_idx * gridDim.x + n_tile_idx;

  if constexpr (SPLIT_K == 1) {
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int col = n_base + (warp_id * N_REPS + nr) * 16 + nt * 8 + tid * 2;
        if (col < N) {
          float wp0 = w_pts ? (w_pts_per_row ? w_pts[col] : w_pts[0]) : 1.0f;
          float wp1 = w_pts ? (w_pts_per_row ? w_pts[col + 1] : w_pts[0]) : 1.0f;
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = m_base + mt * 16 + group;
            int r1 = r0 + 8;
            float s0 = (A_sc && r0 < M ? A_sc[r0] : 1.0f) * inv_a_gs;
            float s1 = (A_sc && r1 < M ? A_sc[r1] : 1.0f) * inv_a_gs;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(r0) * N + col) = __floats2bfloat162_rn(acc[nr][nt][mt][0] * (s0 * wp0), acc[nr][nt][mt][1] * (s0 * wp1));
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + static_cast<size_t>(r1) * N + col) = __floats2bfloat162_rn(acc[nr][nt][mt][2] * (s1 * wp0), acc[nr][nt][mt][3] * (s1 * wp1));
          }
        }
      }
    }
  } else {
    float* ws_base = workspace + static_cast<size_t>(tile_linear) * SPLIT_K * M_MAX * BN;
    float* ws_slice = ws_base + static_cast<size_t>(k_split_idx) * M_MAX * BN;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int c_loc = (warp_id * N_REPS + nr) * 16 + nt * 8 + tid * 2;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          int r0 = mt * 16 + group;
          int r1 = r0 + 8;
          *reinterpret_cast<float2*>(ws_slice + r0 * BN + c_loc) = make_float2(acc[nr][nt][mt][0], acc[nr][nt][mt][1]);
          *reinterpret_cast<float2*>(ws_slice + r1 * BN + c_loc) = make_float2(acc[nr][nt][mt][2], acc[nr][nt][mt][3]);
        }
      }
    }
    __syncthreads();
    __threadfence();

    __shared__ int is_last;
    if (threadIdx.x == 0) {
      int old = atomicAdd(&locks[tile_linear * 32], 1);
      is_last = (old == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    int total_f4 = (M_MAX * BN) >> 2;
    for (int idx = threadIdx.x; idx < total_f4; idx += WARPS * 32) {
      int elem = idx << 2;
      int r_loc = elem / BN;
      int c_loc = elem - r_loc * BN;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int sk = 0; sk < SPLIT_K; ++sk) {
        float4 p = *reinterpret_cast<const float4*>(ws_base + static_cast<size_t>(sk) * M_MAX * BN + elem);
        sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
      }
      int r = m_base + r_loc;
      int col = n_base + c_loc;
      if (r < M && col < N) {
        float sc = (A_sc ? A_sc[r] : 1.0f) * inv_a_gs;
        float4 wp = w_pts
            ? (w_pts_per_row ? *reinterpret_cast<const float4*>(w_pts + col)
                             : make_float4(w_pts[0], w_pts[0], w_pts[0], w_pts[0]))
            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        __nv_bfloat162 v0 = __floats2bfloat162_rn(sum.x * sc * wp.x, sum.y * sc * wp.y);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(sum.z * sc * wp.z, sum.w * sc * wp.w);
        uint2 packed{*reinterpret_cast<uint32_t*>(&v0), *reinterpret_cast<uint32_t*>(&v1)};
        *reinterpret_cast<uint2*>(C_out + static_cast<size_t>(r) * N + col) = packed;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) locks[tile_linear * 32] = 0;
  }
}

// ---------------- Kernel 1: Marlin-Sm120 W4A4 ----------------
template <int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const float* __restrict__ a_gs_ptr,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K, bool swizzle) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int A_VEC_K64 = (M_MAX * 32) / 16;
  constexpr int AS_VEC_K64 = (M_MAX * 4 + 15) / 16;
  constexpr int B_VEC_K64 = BN_WARPS * 32;
  constexpr int S_VEC_K64 = BN_WARPS * 4;
  constexpr int A_VEC_STG = A_VEC_K64 * BK_STEPS;
  constexpr int AS_VEC_STG = AS_VEC_K64 * BK_STEPS;
  constexpr int B_VEC_STG = B_VEC_K64 * BK_STEPS;
  constexpr int S_VEC_STG = S_VEC_K64 * BK_STEPS;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * A_VEC_STG;
  uint4* sB = sAS + STAGES * AS_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, swizzle);
  int k_split_idx = blockIdx.y;
  int m_base = m_tile_idx * M_MAX;

  int k64_total = K >> 6;
  int k_groups = (k64_total + BK_STEPS - 1) / BK_STEPS;
  int kg_per_split = (k_groups + SPLIT_K - 1) / SPLIT_K;
  int kg_start = k_split_idx * kg_per_split;
  int kg_end = min(k_groups, kg_start + kg_per_split);

  // Unified [k_tiles, N_chunks, 32] layout (N_chunks = N / 16) serves all BN_WARPS.
  int n_chunks = N >> 4;
  int a_row_bytes = K >> 1;
  int as_row_bytes = K >> 4;

  auto issue_stage = [&](int kg, int st) {
    if (kg >= kg_end) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstAS = sAS + st * AS_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    #pragma unroll
    for (int bks = 0; bks < BK_STEPS; ++bks) {
      int kt = kg * BK_STEPS + bks;
      if (kt >= k64_total) continue;
      uint4* dA = dstA + bks * A_VEC_K64;
      uint32_t* dAS = reinterpret_cast<uint32_t*>(dstAS + bks * AS_VEC_K64);
      uint4* dB = dstB + bks * B_VEC_K64;
      uint4* dS = dstS + bks * S_VEC_K64;
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_K64; idx += WARPS * 32) {
        int r = m_base + (idx >> 1);
        int half = (idx & 1) << 4;
        if (r < M) cp_async_16B(dA + idx, A_fp4 + static_cast<size_t>(r) * a_row_bytes + kt * 32 + half);
      }
      if (threadIdx.x < M_MAX) {
        int r = m_base + threadIdx.x;
        dAS[threadIdx.x] = (r < M) ? *reinterpret_cast<const uint32_t*>(A_sc + static_cast<size_t>(r) * as_row_bytes + kt * 4) : 0u;
      }
      const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int idx = (warp_id * N_REPS + nr) * 32 + lane;
        cp_async_16B_L2(dB + idx, gB + idx);
      }
      const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 4;
      if (threadIdx.x < S_VEC_K64) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
    }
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

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(kg_start + s, s);
    cp_async_commit();
  }
  int n_iters = kg_end - kg_start;
  for (int it = 0; it < n_iters; ++it) {
    int cur_s = it % STAGES;
    issue_stage(kg_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    #pragma unroll
    for (int bks = 0; bks < BK_STEPS; ++bks) {
      int kt = (kg_start + it) * BK_STEPS + bks;
      if (kt >= k64_total) continue;
      const uint32_t* curA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG + bks * A_VEC_K64);
      const uint32_t* curAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG + bks * AS_VEC_K64);
      const uint4* curB = sB + cur_s * B_VEC_STG + bks * B_VEC_K64;
      const uint32_t* curS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG + bks * S_VEC_K64);

      uint32_t a_f[M_TILES][4];
      uint32_t sfa[M_TILES];
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        a_f[mt][0] = curA[r0 * 8 + tid];
        a_f[mt][1] = curA[r1 * 8 + tid];
        a_f[mt][2] = curA[r0 * 8 + tid + 4];
        a_f[mt][3] = curA[r1 * 8 + tid + 4];
        sfa[mt] = curAS[(tid & 1) ? r1 : r0];
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int wc = warp_id * N_REPS + nr;
        uint4 bv = curB[wc * 32 + lane];
        uint32_t sfb0 = curS[wc * 16 + group];
        uint32_t sfb1 = curS[wc * 16 + 8 + group];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          mma_nvfp4_m16n8k64(
              acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3],
              a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.x, bv.y, sfa[mt], sfb0);
          mma_nvfp4_m16n8k64(
              acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3],
              a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.z, bv.w, sfa[mt], sfb1);
        }
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  float inv_a_gs = a_gs_ptr ? (1.0f / a_gs_ptr[0]) : 1.0f;
  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
      acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N,
      w_pts_ptr, w_pts_per_row, inv_a_gs, warp_id, lane);
}

// ---------------- Kernel 2: Fused W4A4 gate_up + SwiGLU -> NVFP4 ----------------
template <int M_TILES, int WARPS, int STAGES>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a4_gate_up_swiglu_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const float* __restrict__ a_gs_ptr,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    const float* __restrict__ act_gs_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int M, int N_OUT, int K, bool swizzle) {
  constexpr int N_REPS = 2;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int A_VEC_STG = (M_MAX * 32) / 16;
  constexpr int AS_VEC_STG = (M_MAX * 4 + 15) / 16;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * 4;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * A_VEC_STG;
  uint4* sB = sAS + STAGES * AS_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int d_tile_idx, m_tile_idx;
  swizzle_mn(d_tile_idx, m_tile_idx, gridDim.x, gridDim.z, swizzle);
  int m_base = m_tile_idx * M_MAX;

  int k64_total = K >> 6;
  // Unified [k_tiles, 2*(N_OUT/16), 32] layout (interleaved gate/up per 16-col chunk).
  int n_chunks = N_OUT >> 3;
  int a_row_bytes = K >> 1;
  int as_row_bytes = K >> 4;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k64_total) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint32_t* dstAS = reinterpret_cast<uint32_t*>(sAS + st * AS_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
      int r = m_base + (idx >> 1);
      int half = (idx & 1) << 4;
      if (r < M) cp_async_16B(dstA + idx, A_fp4 + static_cast<size_t>(r) * a_row_bytes + kt * 32 + half);
    }
    if (threadIdx.x < M_MAX) {
      int r = m_base + threadIdx.x;
      dstAS[threadIdx.x] = (r < M) ? *reinterpret_cast<const uint32_t*>(A_sc + static_cast<size_t>(r) * as_row_bytes + kt * 4) : 0u;
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + d_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dstB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + d_tile_idx * BN_WARPS) * 4;
    if (threadIdx.x < S_VEC_STG) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[2][2][M_TILES][4];
  #pragma unroll
  for (int nr = 0; nr < 2; ++nr)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nr][nt][mt][i] = 0.0f;

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(s, s);
    cp_async_commit();
  }
  for (int it = 0; it < k64_total; ++it) {
    int cur_s = it % STAGES;
    issue_stage(it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    const uint32_t* curA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG);
    const uint32_t* curAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint32_t* curS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][4];
    uint32_t sfa[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
      a_f[mt][0] = curA[r0 * 8 + tid];
      a_f[mt][1] = curA[r1 * 8 + tid];
      a_f[mt][2] = curA[r0 * 8 + tid + 4];
      a_f[mt][3] = curA[r1 * 8 + tid + 4];
      sfa[mt] = curAS[(tid & 1) ? r1 : r0];
    }
    #pragma unroll
    for (int nr = 0; nr < 2; ++nr) {
      int wc = warp_id * 2 + nr;
      uint4 bv = curB[wc * 32 + lane];
      uint32_t sfb0 = curS[wc * 16 + group];
      uint32_t sfb1 = curS[wc * 16 + 8 + group];
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        mma_nvfp4_m16n8k64(
            acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3],
            a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.x, bv.y, sfa[mt], sfb0);
        mma_nvfp4_m16n8k64(
            acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3],
            a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.z, bv.w, sfa[mt], sfb1);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  float inv_a_gs = a_gs_ptr ? (1.0f / a_gs_ptr[0]) : 1.0f;
  float act_gs = act_gs_ptr ? act_gs_ptr[0] : 1.0f;
  int d_base = (d_tile_idx * WARPS + warp_id) * 16;
  int d0 = d_base + tid * 2;
  int d1 = d_base + 8 + tid * 2;
  float gs_g0 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[d0] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_g1 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[d0 + 1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_g2 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[d1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_g3 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[d1 + 1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_u0 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[N_OUT + d0] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_u1 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[N_OUT + d0 + 1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_u2 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[N_OUT + d1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  float gs_u3 = (w_pts_ptr ? (w_pts_per_row ? w_pts_ptr[N_OUT + d1 + 1] : w_pts_ptr[0]) : 1.0f) * inv_a_gs;
  int out_fp4_stride = N_OUT >> 1;
  int out_sc_stride = N_OUT >> 4;
  auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      int r = m_base + mt * 16 + group + rh * 8;
      float v0 = silu(acc[0][0][mt][rh * 2 + 0] * gs_g0) * (acc[1][0][mt][rh * 2 + 0] * gs_u0);
      float v1 = silu(acc[0][0][mt][rh * 2 + 1] * gs_g1) * (acc[1][0][mt][rh * 2 + 1] * gs_u1);
      float v2 = silu(acc[0][1][mt][rh * 2 + 0] * gs_g2) * (acc[1][1][mt][rh * 2 + 0] * gs_u2);
      float v3 = silu(acc[0][1][mt][rh * 2 + 1] * gs_g3) * (acc[1][1][mt][rh * 2 + 1] * gs_u3);
      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      uint8_t sc_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * act_gs);
      float sc_f = ue4m3_to_f32(sc_u8);
      float inv_sc = (sc_f > 0.0f) ? (act_gs / sc_f) : 0.0f;
      if (r < M) {
        out_fp4[static_cast<size_t>(r) * out_fp4_stride + (d_base >> 1) + tid] = cvt_f32x2_to_e2m1x2(v0 * inv_sc, v1 * inv_sc);
        out_fp4[static_cast<size_t>(r) * out_fp4_stride + (d_base >> 1) + 4 + tid] = cvt_f32x2_to_e2m1x2(v2 * inv_sc, v3 * inv_sc);
        if (tid == 0) out_sc[static_cast<size_t>(r) * out_sc_stride + (d_base >> 4)] = sc_u8;
      }
    }
  }
}

// ---------------- Kernel 3: Marlin-Sm120 W4A8 ----------------
template <int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a8_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K, bool swizzle) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int A_VEC_K64 = (M_MAX * 64) / 16;
  constexpr int B_VEC_K64 = BN_WARPS * 32;
  constexpr int S_VEC_K64 = BN_WARPS * 4;
  constexpr int A_VEC_STG = A_VEC_K64 * BK_STEPS;
  constexpr int B_VEC_STG = B_VEC_K64 * BK_STEPS;
  constexpr int S_VEC_STG = S_VEC_K64 * BK_STEPS;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, swizzle);
  int k_split_idx = blockIdx.y;
  int m_base = m_tile_idx * M_MAX;

  int k64_total = K >> 6;
  int k_groups = (k64_total + BK_STEPS - 1) / BK_STEPS;
  int kg_per_split = (k_groups + SPLIT_K - 1) / SPLIT_K;
  int kg_start = k_split_idx * kg_per_split;
  int kg_end = min(k_groups, kg_start + kg_per_split);

  // Unified [k_tiles, N_chunks, 32] layout (N_chunks = N / 16).
  int n_chunks = N >> 4;

  auto issue_stage = [&](int kg, int st) {
    if (kg >= kg_end) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    #pragma unroll
    for (int bks = 0; bks < BK_STEPS; ++bks) {
      int kt = kg * BK_STEPS + bks;
      if (kt >= k64_total) continue;
      uint4* dA = dstA + bks * A_VEC_K64;
      uint4* dB = dstB + bks * B_VEC_K64;
      uint4* dS = dstS + bks * S_VEC_K64;
      int k0 = kt * 64;
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_K64; idx += WARPS * 32) {
        int r = m_base + (idx >> 2);
        int c = (idx & 3) << 4;
        if (r < M) cp_async_16B(dA + idx, A_fp8 + static_cast<size_t>(r) * K + k0 + c);
      }
      const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int idx = (warp_id * N_REPS + nr) * 32 + lane;
        cp_async_16B_L2(dB + idx, gB + idx);
      }
      const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 4;
      if (threadIdx.x < S_VEC_K64) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
    }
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

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(kg_start + s, s);
    cp_async_commit();
  }
  int n_iters = kg_end - kg_start;
  for (int it = 0; it < n_iters; ++it) {
    int cur_s = it % STAGES;
    issue_stage(kg_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    #pragma unroll
    for (int bks = 0; bks < BK_STEPS; ++bks) {
      int kt = (kg_start + it) * BK_STEPS + bks;
      if (kt >= k64_total) continue;
      const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_STG + bks * A_VEC_K64);
      const uint4* curB = sB + cur_s * B_VEC_STG + bks * B_VEC_K64;
      const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG + bks * S_VEC_K64);

      uint32_t a_f[M_TILES][2][4];
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          int col = ks * 32 + tid * 4;
          a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col);
          a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col);
          a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col + 16);
          a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col + 16);
        }
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int wc = warp_id * N_REPS + nr;
        uint4 bv = curB[wc * 32 + lane];
        uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32 = sw[nt * 8 + group];
          uint32_t sh01 = cvt_e4m3x2_to_f16x2_u32(sc_u32 & 0xFFFFu);
          uint32_t sh23 = cvt_e4m3x2_to_f16x2_u32(sc_u32 >> 16);
          __half2 hsc[4] = {
              __low2half2(*reinterpret_cast<const __half2*>(&sh01)),
              __high2half2(*reinterpret_cast<const __half2*>(&sh01)),
              __low2half2(*reinterpret_cast<const __half2*>(&sh23)),
              __high2half2(*reinterpret_cast<const __half2*>(&sh23)),
          };
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t w32 = bwords[nt * 2 + ks];
            __half2 h0 = h2_mul(cvt_e2m1x2_to_f16x2_u32(w32 & 0xFFu), hsc[ks * 2 + 0]);
            __half2 h1 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 8) & 0xFFu), hsc[ks * 2 + 0]);
            __half2 h2 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 16) & 0xFFu), hsc[ks * 2 + 1]);
            __half2 h3 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 24) & 0xFFu), hsc[ks * 2 + 1]);
            uint32_t b0 = static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0)))
                        | (static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1))) << 16);
            uint32_t b1 = static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2)))
                        | (static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3))) << 16);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              mma_e4m3_m16n8k32(
                  acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3],
                  a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
            }
          }
        }
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
      acc, A_sc, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N,
      w_pts_ptr, w_pts_per_row, 1.0f, warp_id, lane);
}

// ---------------- Kernel 4: Marlin-Sm120 W4A16 (BF16 -> clamped FP16 in smem) ----------------
template <int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a16_bf16_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * 4;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx = blockIdx.x;
  int k_split_idx = blockIdx.y;
  int m_tile_idx = blockIdx.z;
  int m_base = m_tile_idx * M_MAX;

  int k_tiles = K >> 6;
  int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
  int kt_start = k_split_idx * kt_per_split;
  int kt_end = min(k_tiles, kt_start + kt_per_split);

  // Unified [k_tiles, N_chunks, 32] layout (N_chunks = N / 16).
  int n_chunks = N >> 4;

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    __half* dstA = reinterpret_cast<__half*>(sA + st * A_VEC_STG);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    // Direct clamped BF16 -> FP16 conversion into smem (prevents Inf/NaN overflow > 65504).
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
      int r_loc = idx >> 3;
      int c = (idx & 7) << 3;
      int r = m_base + r_loc;
      if (r < M) {
        uint4 raw = *reinterpret_cast<const uint4*>(A_bf16 + static_cast<size_t>(r) * K + k0 + c);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 hf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f2 = __bfloat1622float2(bf[j]);
          f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
          f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
          hf[j] = __float22half2_rn(f2);
        }
        *reinterpret_cast<uint4*>(dstA + idx * 8) = *reinterpret_cast<const uint4*>(hf);
      }
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dstB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 4;
    if (threadIdx.x < S_VEC_STG) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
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

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(kt_start + s, s);
    cp_async_commit();
  }
  int n_iters = kt_end - kt_start;
  for (int it = 0; it < n_iters; ++it) {
    int cur_s = it % STAGES;
    issue_stage(kt_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);

    uint32_t a_f[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int r0 = mt * 16 + group;
      int r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col);
        a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col);
        a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col + 8);
        a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col + 8);
      }
    }
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = curB[wc * 32 + lane];
      uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t sc_u32 = sw[nt * 8 + group];
        uint32_t sh01 = cvt_e4m3x2_to_f16x2_u32(sc_u32 & 0xFFFFu);
        uint32_t sh23 = cvt_e4m3x2_to_f16x2_u32(sc_u32 >> 16);
        __half2 hsc[4] = {
            __low2half2(*reinterpret_cast<const __half2*>(&sh01)),
            __high2half2(*reinterpret_cast<const __half2*>(&sh01)),
            __low2half2(*reinterpret_cast<const __half2*>(&sh23)),
            __high2half2(*reinterpret_cast<const __half2*>(&sh23)),
        };
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t packed16 = (bwords[nt * 2 + (ks >> 1)] >> ((ks & 1) * 16)) & 0xFFFFu;
          __half2 h0 = h2_mul(cvt_e2m1x2_to_f16x2_u32(packed16 & 0xFFu), hsc[ks]);
          __half2 h1 = h2_mul(cvt_e2m1x2_to_f16x2_u32(packed16 >> 8), hsc[ks]);
          uint32_t b0 = *reinterpret_cast<uint32_t*>(&h0);
          uint32_t b1 = *reinterpret_cast<uint32_t*>(&h1);
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            mma_f16_m16n8k16(
                acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3],
                a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
      acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N,
      w_pts_ptr, w_pts_per_row, 1.0f, warp_id, lane);
}

inline int cur_device_stream(cudaStream_t* out_stream, int* out_dev) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  auto sr = getCurrentCUDAStream(dev);
  if (!sr.ok()) return -1;
  *out_dev = dev;
  *out_stream = sr.get();
  return 0;
}

inline Tensor* unwrap_opt(Tensor** opt) {
  return (opt && *opt) ? *opt : nullptr;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

AOTITorchError aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4(
    Tensor* x,
    Tensor** residual_opt,
    Tensor* weight,
    double eps,
    Tensor* act_gs,
    Tensor** out_residual_opt,
    Tensor* out_fp4,
    Tensor* out_sc,
    Tensor** /*ret_unused*/) {
  using executorch::backends::aoti::slim::c10::ScalarType;
  ET_CHECK_OR_RETURN_ERROR(x && weight && out_fp4 && out_sc, InvalidArgument, "res_rmsnorm_to_nvfp4: null tensor");
  int64_t M = x->size(0), K = x->size(1);
  ET_CHECK_OR_RETURN_ERROR((K % 16) == 0 && K <= 8192, InvalidArgument, "res_rmsnorm_to_nvfp4: K must be %%16==0 and <=8192");
  auto w_dt = weight->dtype();
  ET_CHECK_OR_RETURN_ERROR(w_dt == ScalarType::BFloat16 || w_dt == ScalarType::Float, InvalidArgument, "res_rmsnorm_to_nvfp4: weight must be bf16 or fp32");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "res_rmsnorm_to_nvfp4: stream error");
  if (M == 0) return Error::Ok;
  Tensor* res_t = unwrap_opt(residual_opt);
  Tensor* out_res_t = unwrap_opt(out_residual_opt);
  size_t smem = static_cast<size_t>(K) * sizeof(float);
  if (w_dt == ScalarType::BFloat16) {
    ensure_max_smem(res_rmsnorm_to_nvfp4_kernel<__nv_bfloat16>, smem);
    res_rmsnorm_to_nvfp4_kernel<__nv_bfloat16><<<static_cast<unsigned>(M), 256, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x->data_ptr()),
        res_t ? static_cast<const __nv_bfloat16*>(res_t->data_ptr()) : nullptr,
        static_cast<const __nv_bfloat16*>(weight->data_ptr()),
        out_res_t ? static_cast<__nv_bfloat16*>(out_res_t->data_ptr()) : nullptr,
        static_cast<uint8_t*>(out_fp4->data_ptr()),
        static_cast<uint8_t*>(out_sc->data_ptr()),
        act_gs ? static_cast<const float*>(act_gs->data_ptr()) : nullptr,
        static_cast<float>(eps),
        static_cast<int>(M),
        static_cast<int>(K));
  } else {
    ensure_max_smem(res_rmsnorm_to_nvfp4_kernel<float>, smem);
    res_rmsnorm_to_nvfp4_kernel<float><<<static_cast<unsigned>(M), 256, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x->data_ptr()),
        res_t ? static_cast<const __nv_bfloat16*>(res_t->data_ptr()) : nullptr,
        static_cast<const float*>(weight->data_ptr()),
        out_res_t ? static_cast<__nv_bfloat16*>(out_res_t->data_ptr()) : nullptr,
        static_cast<uint8_t*>(out_fp4->data_ptr()),
        static_cast<uint8_t*>(out_sc->data_ptr()),
        act_gs ? static_cast<const float*>(act_gs->data_ptr()) : nullptr,
        static_cast<float>(eps),
        static_cast<int>(M),
        static_cast<int>(K));
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

AOTITorchError aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8(
    Tensor* x,
    Tensor** residual_opt,
    Tensor* weight,
    double eps,
    Tensor** out_residual_opt,
    Tensor* out_fp8,
    Tensor* out_sc,
    Tensor** /*ret_unused*/) {
  using executorch::backends::aoti::slim::c10::ScalarType;
  ET_CHECK_OR_RETURN_ERROR(x && weight && out_fp8 && out_sc, InvalidArgument, "res_rmsnorm_to_fp8: null tensor");
  int64_t M = x->size(0), K = x->size(1);
  ET_CHECK_OR_RETURN_ERROR((K % 8) == 0 && K <= 8192, InvalidArgument, "res_rmsnorm_to_fp8: K must be %%8==0 and <=8192");
  auto w_dt = weight->dtype();
  ET_CHECK_OR_RETURN_ERROR(w_dt == ScalarType::BFloat16 || w_dt == ScalarType::Float, InvalidArgument, "res_rmsnorm_to_fp8: weight must be bf16 or fp32");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "res_rmsnorm_to_fp8: stream error");
  if (M == 0) return Error::Ok;
  Tensor* res_t = unwrap_opt(residual_opt);
  Tensor* out_res_t = unwrap_opt(out_residual_opt);
  size_t smem = static_cast<size_t>(K) * sizeof(float);
  if (w_dt == ScalarType::BFloat16) {
    ensure_max_smem(res_rmsnorm_to_fp8_kernel<__nv_bfloat16>, smem);
    res_rmsnorm_to_fp8_kernel<__nv_bfloat16><<<static_cast<unsigned>(M), 256, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x->data_ptr()),
        res_t ? static_cast<const __nv_bfloat16*>(res_t->data_ptr()) : nullptr,
        static_cast<const __nv_bfloat16*>(weight->data_ptr()),
        out_res_t ? static_cast<__nv_bfloat16*>(out_res_t->data_ptr()) : nullptr,
        static_cast<__nv_fp8_e4m3*>(out_fp8->data_ptr()),
        static_cast<float*>(out_sc->data_ptr()),
        static_cast<float>(eps),
        static_cast<int>(M),
        static_cast<int>(K));
  } else {
    ensure_max_smem(res_rmsnorm_to_fp8_kernel<float>, smem);
    res_rmsnorm_to_fp8_kernel<float><<<static_cast<unsigned>(M), 256, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x->data_ptr()),
        res_t ? static_cast<const __nv_bfloat16*>(res_t->data_ptr()) : nullptr,
        static_cast<const float*>(weight->data_ptr()),
        out_res_t ? static_cast<__nv_bfloat16*>(out_res_t->data_ptr()) : nullptr,
        static_cast<__nv_fp8_e4m3*>(out_fp8->data_ptr()),
        static_cast<float*>(out_sc->data_ptr()),
        static_cast<float>(eps),
        static_cast<int>(M),
        static_cast<int>(K));
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

AOTITorchError aoti_torch_cuda_marlin_sm120_w4a4_linear(
    Tensor* a_fp4,
    Tensor* a_sc,
    Tensor* a_gs,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** /*ret_unused*/) {
  ET_CHECK_OR_RETURN_ERROR(a_fp4 && a_sc && b_pack && s_pack && out, InvalidArgument, "w4a4_linear: null tensor");
  int M = static_cast<int>(a_fp4->size(0));
  int K = static_cast<int>(a_fp4->size(1) * 2);
  int N = static_cast<int>(out->size(1));
  ET_CHECK_OR_RETURN_ERROR((N % 128) == 0 && (K % 64) == 0, InvalidArgument, "w4a4_linear: N%%128==0 and K%%64==0 required");
  bool w_pts_per_row = (w_pts && w_pts->numel() > 1);
  ET_CHECK_OR_RETURN_ERROR(!w_pts_per_row || w_pts->numel() == N, InvalidArgument, "w4a4_linear: per-row w_pts must have N elements");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "w4a4_linear: stream error");
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  ET_CHECK_OR_RETURN_ERROR(sc != nullptr, Internal, "w4a4_linear: scratch unavailable");

  auto a_p = static_cast<const uint8_t*>(a_fp4->data_ptr());
  auto as_p = static_cast<const uint8_t*>(a_sc->data_ptr());
  auto ag_p = a_gs ? static_cast<const float*>(a_gs->data_ptr()) : nullptr;
  auto b_p = static_cast<const uint4*>(b_pack->data_ptr());
  auto s_p = static_cast<const uint4*>(s_pack->data_ptr());
  auto wp_p = w_pts ? static_cast<const float*>(w_pts->data_ptr()) : nullptr;
  auto o_p = static_cast<__nv_bfloat16*>(out->data_ptr());

  if (M <= 16) {
    if (N <= 16384) {
      int gn = N / 64;
      size_t smem = 6ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 4 * 32 + 4 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<1, 4, 1, 1, 6, 4>, smem);
      marlin_w4a4_kernel<1, 4, 1, 1, 6, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    } else {
      int gn = N / 128;
      size_t smem = 6ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<1, 4, 2, 1, 6, 1>, smem);
      marlin_w4a4_kernel<1, 4, 2, 1, 6, 1><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    }
  } else if (M <= 32) {
    if (N <= 16384) {
      int gn = N / 64;
      size_t smem = 4ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 4 * 32 + 4 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<2, 4, 1, 1, 4, 4>, smem);
      marlin_w4a4_kernel<2, 4, 1, 1, 4, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    } else {
      int gn = N / 128;
      size_t smem = 6ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<2, 4, 2, 1, 6, 1>, smem);
      marlin_w4a4_kernel<2, 4, 2, 1, 6, 1><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    }
  } else {
    int gn = N / 256, gm = (M + 63) / 64;
    size_t smem = 3ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 16 * 32 + 16 * 4) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_kernel<4, 4, 4, 1, 3, 1>, smem);
    marlin_w4a4_kernel<4, 4, 4, 1, 3, 1><<<dim3(gn, 1, gm), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, M >= 512);
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

AOTITorchError aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4(
    Tensor* a_fp4,
    Tensor* a_sc,
    Tensor* a_gs,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* act_gs,
    Tensor* out_fp4,
    Tensor* out_sc,
    Tensor** /*ret_unused*/) {
  ET_CHECK_OR_RETURN_ERROR(a_fp4 && a_sc && b_pack && s_pack && out_fp4 && out_sc, InvalidArgument, "gate_up_swiglu_nvfp4: null tensor");
  int M = static_cast<int>(a_fp4->size(0));
  int K = static_cast<int>(a_fp4->size(1) * 2);
  int N_OUT = static_cast<int>(out_fp4->size(1) * 2);
  ET_CHECK_OR_RETURN_ERROR((N_OUT % 64) == 0 && (K % 64) == 0, InvalidArgument, "gate_up_swiglu_nvfp4: N_OUT%%64==0 and K%%64==0 required");
  bool w_pts_per_row = (w_pts && w_pts->numel() > 1);
  ET_CHECK_OR_RETURN_ERROR(!w_pts_per_row || w_pts->numel() == 2 * N_OUT, InvalidArgument, "gate_up_swiglu_nvfp4: per-row w_pts must have 2*N_OUT elements");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "gate_up_swiglu_nvfp4: stream error");

  auto a_p = static_cast<const uint8_t*>(a_fp4->data_ptr());
  auto as_p = static_cast<const uint8_t*>(a_sc->data_ptr());
  auto ag_p = a_gs ? static_cast<const float*>(a_gs->data_ptr()) : nullptr;
  auto b_p = static_cast<const uint4*>(b_pack->data_ptr());
  auto s_p = static_cast<const uint4*>(s_pack->data_ptr());
  auto wp_p = w_pts ? static_cast<const float*>(w_pts->data_ptr()) : nullptr;
  auto ogs_p = act_gs ? static_cast<const float*>(act_gs->data_ptr()) : nullptr;
  auto of_p = static_cast<uint8_t*>(out_fp4->data_ptr());
  auto os_p = static_cast<uint8_t*>(out_sc->data_ptr());
  int gn = N_OUT / 64;

  if (M <= 16) {
    size_t smem = 3ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1, 4, 3>, smem);
    marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1, 4, 3><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, ogs_p, of_p, os_p, M, N_OUT, K, false);
  } else if (M <= 32) {
    size_t smem = 3ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2, 4, 3>, smem);
    marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2, 4, 3><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, ogs_p, of_p, os_p, M, N_OUT, K, false);
  } else {
    int gm = (M + 63) / 64;
    size_t smem = 4ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 4>, smem);
    marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 4><<<dim3(gn, 1, gm), 128, smem, stream>>>(a_p, as_p, ag_p, b_p, s_p, wp_p, w_pts_per_row, ogs_p, of_p, os_p, M, N_OUT, K, M >= 512);
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

AOTITorchError aoti_torch_cuda_marlin_sm120_w4a8_linear(
    Tensor* a_fp8,
    Tensor* a_sc,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** /*ret_unused*/) {
  ET_CHECK_OR_RETURN_ERROR(a_fp8 && a_sc && b_pack && s_pack && out, InvalidArgument, "w4a8_linear: null tensor");
  int M = static_cast<int>(a_fp8->size(0));
  int K = static_cast<int>(a_fp8->size(1));
  int N = static_cast<int>(out->size(1));
  ET_CHECK_OR_RETURN_ERROR((N % 128) == 0 && (K % 64) == 0, InvalidArgument, "w4a8_linear: N%%128==0 and K%%64==0 required");
  bool w_pts_per_row = (w_pts && w_pts->numel() > 1);
  ET_CHECK_OR_RETURN_ERROR(!w_pts_per_row || w_pts->numel() == N, InvalidArgument, "w4a8_linear: per-row w_pts must have N elements");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "w4a8_linear: stream error");
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  ET_CHECK_OR_RETURN_ERROR(sc != nullptr, Internal, "w4a8_linear: scratch unavailable");

  auto a_p = static_cast<const __nv_fp8_e4m3*>(a_fp8->data_ptr());
  auto as_p = static_cast<const float*>(a_sc->data_ptr());
  auto b_p = static_cast<const uint4*>(b_pack->data_ptr());
  auto s_p = static_cast<const uint4*>(s_pack->data_ptr());
  auto wp_p = w_pts ? static_cast<const float*>(w_pts->data_ptr()) : nullptr;
  auto o_p = static_cast<__nv_bfloat16*>(out->data_ptr());

  if (M <= 16) {
    if (N <= 16384) {
      int gn = N / 64;
      size_t smem = 2ULL * (((16 * 64) / 16) + 4 * 32 + 4 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<1, 4, 1, 1, 2, 4>, smem);
      marlin_w4a8_kernel<1, 4, 1, 1, 2, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, as_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    } else {
      int gn = N / 128;
      size_t smem = 4ULL * (((16 * 64) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<1, 4, 2, 1, 4, 1>, smem);
      marlin_w4a8_kernel<1, 4, 2, 1, 4, 1><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    }
  } else if (M <= 32) {
    if (N <= 16384) {
      int gn = N / 64;
      size_t smem = 2ULL * (((32 * 64) / 16) + 4 * 32 + 4 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<2, 4, 1, 1, 2, 4>, smem);
      marlin_w4a8_kernel<2, 4, 1, 1, 2, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, as_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    } else {
      int gn = N / 128;
      size_t smem = 6ULL * (((32 * 64) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<2, 4, 2, 1, 6, 1>, smem);
      marlin_w4a8_kernel<2, 4, 2, 1, 6, 1><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, as_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, false);
    }
  } else {
    int gn = N / 128, gm = (M + 63) / 64;
    size_t smem = 3ULL * (((64 * 64) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
    ensure_max_smem(marlin_w4a8_kernel<4, 4, 2, 1, 3, 1>, smem);
    marlin_w4a8_kernel<4, 4, 2, 1, 3, 1><<<dim3(gn, 1, gm), 128, smem, stream>>>(a_p, as_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K, M >= 512);
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

AOTITorchError aoti_torch_cuda_marlin_sm120_w4a16_linear(
    Tensor* a_bf16,
    Tensor* b_pack,
    Tensor* s_pack,
    Tensor* w_pts,
    Tensor* out,
    Tensor** /*ret_unused*/) {
  ET_CHECK_OR_RETURN_ERROR(a_bf16 && b_pack && s_pack && out, InvalidArgument, "w4a16_linear: null tensor");
  int M = static_cast<int>(a_bf16->size(0));
  int K = static_cast<int>(a_bf16->size(1));
  int N = static_cast<int>(out->size(1));
  ET_CHECK_OR_RETURN_ERROR((N % 64) == 0 && (K % 64) == 0, InvalidArgument, "w4a16_linear: N%%64==0 and K%%64==0 required");
  bool w_pts_per_row = (w_pts && w_pts->numel() > 1);
  ET_CHECK_OR_RETURN_ERROR(!w_pts_per_row || w_pts->numel() == N, InvalidArgument, "w4a16_linear: per-row w_pts must have N elements");
  cudaStream_t stream; int dev;
  ET_CHECK_OR_RETURN_ERROR(cur_device_stream(&stream, &dev) == 0, Internal, "w4a16_linear: stream error");
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  ET_CHECK_OR_RETURN_ERROR(sc != nullptr, Internal, "w4a16_linear: scratch unavailable");

  auto a_p = static_cast<const __nv_bfloat16*>(a_bf16->data_ptr());
  auto b_p = static_cast<const uint4*>(b_pack->data_ptr());
  auto s_p = static_cast<const uint4*>(s_pack->data_ptr());
  auto wp_p = w_pts ? static_cast<const float*>(w_pts->data_ptr()) : nullptr;
  auto o_p = static_cast<__nv_bfloat16*>(out->data_ptr());

  if (M <= 16) {
    int gn = N / 64;
    size_t smem = 2ULL * (((16 * 64) / 8) + 4 * 32 + 4 * 4) * sizeof(uint4);
    if (N <= 16384) {
      ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 4>, smem);
      marlin_w4a16_bf16_kernel<1, 4, 1, 2, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K);
    } else {
      ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1>, smem);
      marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1><<<dim3(gn, 1, 1), 128, smem, stream>>>(a_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K);
    }
  } else {
    int gn = N / 64, gm = (M + 31) / 32;
    size_t smem = 2ULL * (((32 * 64) / 8) + 4 * 32 + 4 * 4) * sizeof(uint4);
    if (N <= 16384 && gm == 1) {
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4>, smem);
      marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4><<<dim3(gn, 4, 1), 128, smem, stream>>>(a_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K);
    } else {
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 1>, smem);
      marlin_w4a16_bf16_kernel<2, 4, 1, 2, 1><<<dim3(gn, 1, gm), 128, smem, stream>>>(a_p, b_p, s_p, wp_p, w_pts_per_row, sc->workspace, sc->locks, o_p, M, N, K);
    }
  }
  ET_CUDA_KERNEL_LAUNCH_CHECK_OR_RETURN_ERROR();
  return Error::Ok;
}

#ifdef __cplusplus
}
#endif

} // namespace executorch::backends::cuda
