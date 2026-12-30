/*
 * Standalone cross-platform Marlin-Sm120 Pro CUDA kernels for Blackwell (sm_120a).
 * Derived from scripts/marlin_sm120_shims.cu with zero ExecuTorch/PyTorch deps
 * and optional Hopper/Blackwell Programmatic Dependent Launch (PDL).
 */

#include "smiddy/marlin_sm120.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace smiddy::cuda {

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


static bool g_marlin_pdl_enabled = false;
static bool g_marlin_prefill_f16acc_enabled = true;

__device__ __forceinline__ void pdl_wait() {
#if defined(SMIDDY_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(SMIDDY_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_marlin_kernel(
    KernelFn fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#if defined(SMIDDY_ENABLE_PDL)
  if (g_marlin_pdl_enabled) {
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
  __half* a_f16 = nullptr;
  size_t a_f16_bytes = 0;
  bool ready = false;
};

static std::mutex* scratch_mutex() {
  static auto* mu = new std::mutex();
  return mu;
}

static std::unordered_map<int, MarlinScratch>* scratch_table() {
  static auto* table = new std::unordered_map<int, MarlinScratch>();
  return table;
}

MarlinScratch* get_or_init_scratch(int device, cudaStream_t stream) {
  auto* mu = scratch_mutex();
  auto* table = scratch_table();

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
    std::fprintf(stderr, "marlin_sm120: Split-K scratch not initialized before CUDA graph capture (device %d)\n", device);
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
    std::fprintf(stderr, "marlin_sm120: failed to allocate persistent Split-K scratch\n");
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

// ---------------- PTX helpers (sm_120a hardware, bit-exact fallback on sm_86/sm_89) ----------------
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2_u32(uint32_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t h2;
  asm(
      "{ .reg .b8 x; cvt.u8.u32 x, %1; cvt.rn.f16x2.e2m1x2 %0, x; }\n"
      : "=r"(h2)
      : "r"(b));
  return h2;
#else
  // Bit-exact register-only E2M1x2 -> FP16x2 via prmt.b32 (zero .global LUT loads, zero FTZ hazard).
  uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, ((b & 0x07u) << 4) | ((b & 0x70u) << 8));
  uint32_t sgn = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
  return mag | sgn;
#endif
}

__device__ __forceinline__ uint32_t cvt_ue4m3x2_div256_to_f16x2_u32(uint32_t b2) {
  // Exact IEEE-754 identity for all finite unsigned e4m3 (0..126, normals + subnormals):
  //   (u / 256) in FP16 == (u << 7). Cuts sm_86 scale conversion ~6x and drops __hmul2 on sm_89/sm_120a.
  return ((b2 & 0x7Fu) << 7) | ((b2 & 0x7F00u) << 15);
}

// Bit-exact for ALL 2032/2032 finite (ue4m3, e2m1) pairs (normals + subnormals, zero LUT, zero overflow).
// Given `sh16_div256 = cvt_ue4m3x2_div256_to_f16x2_u32(sc2)` (== {s0/256, s1/256}), folds 2^14
// into scale -> {s0*64, s1*64} (max 448*64 = 28672 <= 65504 FP16 max) and extracts 8 e2m1 nibbles
// directly as subnormal FP16 (== e2m1 * 2^-14). Cuts sm_86/sm_89 dequant SASS ~33% (57 -> 38 insns/8w).
__device__ __forceinline__ void dequant_e2m1x8_div256_to_f16x2(
    uint32_t w32, uint32_t sh16_div256, uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  __half2 shh = *reinterpret_cast<const __half2*>(&sh16_div256);
  __half2 hsc0 = __low2half2(shh), hsc1 = __high2half2(shh);
  uint32_t t0 = cvt_e2m1x2_to_f16x2_u32(w32 & 0xFFu);
  uint32_t t1 = cvt_e2m1x2_to_f16x2_u32((w32 >> 8) & 0xFFu);
  uint32_t t2 = cvt_e2m1x2_to_f16x2_u32((w32 >> 16) & 0xFFu);
  uint32_t t3 = cvt_e2m1x2_to_f16x2_u32((w32 >> 24) & 0xFFu);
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

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_u32(uint32_t b2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2;
  asm(
      "{ .reg .b16 x; cvt.u16.u32 x, %1; cvt.rn.f16x2.e4m3x2 %0, x; }\n"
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

__device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
  return out;
#else
  __half2_raw hr;
  std::memcpy(&hr, &h2, sizeof(hr));
  return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(hr, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  uint32_t out;
  asm(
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

__device__ __forceinline__ void cp_async_4B_z(void* smem_dst, const void* gmem_src, int valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int sz = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem_src), "r"(sz));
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

__device__ __forceinline__ void mma_f16_m16n8k16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_m16n8k32_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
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

// GROUP_M=8 CTA L2 swizzling (keeps L2 hot across M-tiles during prefill M >= 128).
__device__ __forceinline__ void swizzle_mn(
    int& n_tile_idx, int& m_tile_idx, int grid_n, int grid_m, bool enable) {
  if (!enable || grid_m < 2) {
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
  pdl_wait();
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
  pdl_trigger();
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
    int M, int K, float fp8_max) {
  int m = blockIdx.x;
  if (m >= M) return;
  pdl_wait();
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
  __shared__ float red_max[8];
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
  if (lane == 0) red_max[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? red_max[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red_max[0] = fmaxf(v, 1e-12f);
  }
  __syncthreads();
  float sc = red_max[0] / fp8_max;
  float inv_sc = fp8_max / red_max[0];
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
  pdl_trigger();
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
    __threadfence();
    __syncthreads();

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
        // Bypass L1 so the winning CTA never reads stale partial sums from an earlier kernel/CTA on the same SM.
        float4 p = __ldcg(reinterpret_cast<const float4*>(ws_base + static_cast<size_t>(sk) * M_MAX * BN + elem));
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
  pdl_trigger();
}

__device__ __forceinline__ uint32_t load_s6_word(
    const uint32_t* p, int r4, uint32_t base4) {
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

// Fast coalesced prefill W4A4 kernel specialized for M_TILES=4, WARPS=4, N_REPS=4, STAGES=3, SPLIT_K=1.
// Unlocks 702+ TF on RTX 5080 (vs 597 TF in generic 168-reg Split-K kernel) via coalesced gB + AS_CP + 206-reg scheduling.
template <bool S_6B = false>
__global__ void __launch_bounds__(128, 2)
marlin_w4a4_prefill_s3_kernel(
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
    int M, int N, int K, bool swizzle, uint32_t s_base4 = 0) {
  constexpr int M_TILES = 4, WARPS = 4, N_REPS = 4, STAGES = 3;
  constexpr int M_MAX = 64, BN_WARPS = 16;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int AV = 128, ASV = 16, BV = 512, SV = BN_WARPS * SV_PER_CHUNK;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sAS = sA + STAGES * AV;
  uint4* sB = sAS + STAGES * ASV;
  uint4* sS = sB + STAGES * BV;
  __shared__ uint32_t sS_u32[S_6B ? (BN_WARPS * 16) : 1];
  int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid = lane & 3;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, swizzle);
  int m_base = m_tile_idx * M_MAX;
  int kt_tot = K >> 6, n_chunks = N >> 4;
  int a_rb = K >> 1, as_rb = K >> 4;
  pdl_wait();
  auto issue = [&](int kt, int st) {
    if (kt >= kt_tot) return;
    uint4* dA = sA + st * AV;
    uint32_t* dAS = reinterpret_cast<uint32_t*>(sAS + st * ASV);
    uint4* dB = sB + st * BV;
    uint4* dS = sS + st * SV;
    int rl = threadIdx.x >> 1, h = threadIdx.x & 1, r = m_base + rl;
    if (r < M) cp_async_16B(dA + ((rl << 1) | (h ^ ((rl >> 2) & 1))), A_fp4 + static_cast<size_t>(r) * a_rb + kt * 32 + (h << 4));
    if (threadIdx.x < 64) {
      int r2 = m_base + threadIdx.x;
      cp_async_4B_z(dAS + threadIdx.x, (r2 < M) ? (A_sc + static_cast<size_t>(r2) * as_rb + kt * 4) : A_sc, r2 < M);
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < SV) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
  };
  float acc[N_REPS][2][M_TILES][4] = {};
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { issue(s, s); cp_async_commit(); }
  for (int it = 0; it < kt_tot; ++it) {
    int cs = it % STAGES;
    issue(it + STAGES - 1, (it + STAGES - 1) % STAGES);
    cp_async_commit(); cp_async_wait<STAGES - 1>(); __syncthreads();
    const uint32_t* cA = reinterpret_cast<const uint32_t*>(sA + cs * AV);
    const uint32_t* cAS = reinterpret_cast<const uint32_t*>(sAS + cs * ASV);
    const uint4* cB = sB + cs * BV;
    const uint32_t* cS = reinterpret_cast<const uint32_t*>(sS + cs * SV);
    if constexpr (S_6B) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < BN_WARPS * 16; idx += 128) {
        sS_u32[idx] = load_s6_word(cS + (idx >> 2) * 3, idx & 3, s_base4);
      }
      __syncthreads();
    }
    uint32_t af[M_TILES][4], sfa[M_TILES];
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    int rn = lane & 7, ti = lane >> 3;
#endif
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int r0 = mt * 16 + group, r1 = r0 + 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(cA + rm * 8 + ((ti >> 1) ^ ((rm >> 2) & 1)) * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(af[mt][0]), "=r"(af[mt][1]), "=r"(af[mt][2]), "=r"(af[mt][3]) : "r"(sp));
#else
      int swx = ((r0 >> 2) & 1) << 2;
      af[mt][0] = cA[r0 * 8 + (tid ^ swx)]; af[mt][1] = cA[r1 * 8 + (tid ^ swx)];
      af[mt][2] = cA[r0 * 8 + ((tid + 4) ^ swx)]; af[mt][3] = cA[r1 * 8 + ((tid + 4) ^ swx)];
#endif
      sfa[mt] = cAS[(tid & 1) ? r1 : r0];
    }
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = cB[wc * 32 + lane];
      uint32_t sf0, sf1;
      if constexpr (S_6B) {
        sf0 = sS_u32[wc * 16 + group];
        sf1 = sS_u32[wc * 16 + 8 + group];
      } else {
        sf0 = cS[wc * 16 + group];
        sf1 = cS[wc * 16 + 8 + group];
      }
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        mma_nvfp4_m16n8k64(acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.x, bv.y, sfa[mt], sf0);
        mma_nvfp4_m16n8k64(acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bv.z, bv.w, sfa[mt], sf1);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
  float inv_a_gs = a_gs_ptr ? (1.0f / a_gs_ptr[0]) : 1.0f;
  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, 1>(
      acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, 0, M, N,
      w_pts_ptr, w_pts_per_row, inv_a_gs, warp_id, lane);
}

// ---------------- Kernel 1: Marlin-Sm120 W4A4 ----------------
template <int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K, bool S_6B = false>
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
    int M, int N, int K, bool swizzle, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_K64 = (M_MAX * 32) / 16;
  constexpr int AS_VEC_K64 = (M_MAX * 4 + 15) / 16;
  constexpr int B_VEC_K64 = BN_WARPS * 32;
  constexpr int S_VEC_K64 = BN_WARPS * SV_PER_CHUNK;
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
  pdl_wait();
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
        int r_loc = idx >> 1;
        int half_idx = idx & 1;
        int r = m_base + r_loc;
        int swz_idx = (r_loc << 1) | (half_idx ^ ((r_loc >> 2) & 1));
        if (r < M) cp_async_16B(dA + swz_idx, A_fp4 + static_cast<size_t>(r) * a_row_bytes + kt * 32 + (half_idx << 4));
      }
      if (threadIdx.x < M_MAX) {
        int r = m_base + threadIdx.x;
        cp_async_4B_z(dAS + threadIdx.x, (r < M) ? (A_sc + static_cast<size_t>(r) * as_row_bytes + kt * 4) : A_sc, r < M);
      }
      const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int idx = (warp_id * N_REPS + nr) * 32 + lane;
        cp_async_16B_L2(dB + idx, gB + idx);
      }
      const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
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
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
        int rn = lane & 7, ti = lane >> 3;
        int rm = mt * 16 + (ti & 1) * 8 + rn;
        int h_swz = (ti >> 1) ^ ((rm >> 2) & 1);
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 8 + h_swz * 4));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_f[mt][0]), "=r"(a_f[mt][1]), "=r"(a_f[mt][2]), "=r"(a_f[mt][3]) : "r"(sp));
#else
        int swz_xor = ((r0 >> 2) & 1) << 2;
        a_f[mt][0] = curA[r0 * 8 + (tid ^ swz_xor)];
        a_f[mt][1] = curA[r1 * 8 + (tid ^ swz_xor)];
        a_f[mt][2] = curA[r0 * 8 + ((tid + 4) ^ swz_xor)];
        a_f[mt][3] = curA[r1 * 8 + ((tid + 4) ^ swz_xor)];
#endif
        sfa[mt] = curAS[(tid & 1) ? r1 : r0];
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int wc = warp_id * N_REPS + nr;
        uint4 bv = curB[wc * 32 + lane];
        uint32_t sfb0, sfb1;
        if constexpr (S_6B) {
          const uint32_t* sp = curS + wc * 12;
          sfb0 = load_s6_word(sp + (group >> 2) * 3, group & 3, s_base4);
          sfb1 = load_s6_word(sp + ((group >> 2) + 2) * 3, group & 3, s_base4);
        } else {
          sfb0 = curS[wc * 16 + group];
          sfb1 = curS[wc * 16 + 8 + group];
        }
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
template <int M_TILES, int WARPS, int STAGES, int OUT_REPS = 1, bool S_6B = false>
__global__ void __launch_bounds__(WARPS * 32, 2)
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
    int M, int N_OUT, int K, bool swizzle, uint32_t s_base4 = 0) {
  constexpr int N_REPS = 2 * OUT_REPS;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 32) / 16;
  constexpr int AS_VEC_STG = (M_MAX * 4 + 15) / 16;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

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
  pdl_wait();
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
      int r_loc = idx >> 1;
      int half_idx = idx & 1;
      int r = m_base + r_loc;
      int swz_idx = (r_loc << 1) | (half_idx ^ ((r_loc >> 2) & 1));
      if (r < M) cp_async_16B(dstA + swz_idx, A_fp4 + static_cast<size_t>(r) * a_row_bytes + kt * 32 + (half_idx << 4));
    }
    if (threadIdx.x < M_MAX) {
      int r = m_base + threadIdx.x;
      cp_async_4B_z(dstAS + threadIdx.x, (r < M) ? (A_sc + static_cast<size_t>(r) * as_row_bytes + kt * 4) : A_sc, r < M);
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + d_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dstB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + d_tile_idx * BN_WARPS) * SV_PER_CHUNK;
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
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
      int rn = lane & 7, ti = lane >> 3;
      int rm = mt * 16 + (ti & 1) * 8 + rn;
      int h_swz = (ti >> 1) ^ ((rm >> 2) & 1);
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 8 + h_swz * 4));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(a_f[mt][0]), "=r"(a_f[mt][1]), "=r"(a_f[mt][2]), "=r"(a_f[mt][3]) : "r"(sp));
#else
      int swz_xor = ((r0 >> 2) & 1) << 2;
      a_f[mt][0] = curA[r0 * 8 + (tid ^ swz_xor)];
      a_f[mt][1] = curA[r1 * 8 + (tid ^ swz_xor)];
      a_f[mt][2] = curA[r0 * 8 + ((tid + 4) ^ swz_xor)];
      a_f[mt][3] = curA[r1 * 8 + ((tid + 4) ^ swz_xor)];
#endif
      sfa[mt] = curAS[(tid & 1) ? r1 : r0];
    }
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = curB[wc * 32 + lane];
      uint32_t sfb0, sfb1;
      if constexpr (S_6B) {
        const uint32_t* sp = curS + wc * 12;
        sfb0 = load_s6_word(sp + (group >> 2) * 3, group & 3, s_base4);
        sfb1 = load_s6_word(sp + ((group >> 2) + 2) * 3, group & 3, s_base4);
      } else {
        sfb0 = curS[wc * 16 + group];
        sfb1 = curS[wc * 16 + 8 + group];
      }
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
  int out_fp4_stride = N_OUT >> 1;
  int out_sc_stride = N_OUT >> 4;
  auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

  #pragma unroll
  for (int or_i = 0; or_i < OUT_REPS; ++or_i) {
    int d_base = ((d_tile_idx * WARPS + warp_id) * OUT_REPS + or_i) * 16;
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
    int gr = or_i * 2;
    int ur = or_i * 2 + 1;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      #pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        int r = m_base + mt * 16 + group + rh * 8;
        float v0 = silu(acc[gr][0][mt][rh * 2 + 0] * gs_g0) * (acc[ur][0][mt][rh * 2 + 0] * gs_u0);
        float v1 = silu(acc[gr][0][mt][rh * 2 + 1] * gs_g1) * (acc[ur][0][mt][rh * 2 + 1] * gs_u1);
        float v2 = silu(acc[gr][1][mt][rh * 2 + 0] * gs_g2) * (acc[ur][1][mt][rh * 2 + 0] * gs_u2);
        float v3 = silu(acc[gr][1][mt][rh * 2 + 1] * gs_g3) * (acc[ur][1][mt][rh * 2 + 1] * gs_u3);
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
  pdl_trigger();
}

// Expand 2-bit Lloyd-Max packed Marlin tile ({0x4, 0x7, 0xC, 0xF} == {+2, +6, -2, -6}) back to uint4 b4 words.
__device__ __forceinline__ uint4 load_b2_as_b4(const uint4* curB, int wc, int lane) {
  const uint2 bv2 = reinterpret_cast<const uint2*>(curB + wc * 16)[lane];
  auto exp2 = [](uint32_t p, uint32_t& o0, uint32_t& o1) {
    uint32_t s0 = (p & 0x22222222u) << 2;
    uint32_t m0 = p & 0x11111111u;
    o0 = s0 | 0x44444444u | m0 | (m0 << 1);
    uint32_t q = p >> 2;
    uint32_t s1 = (q & 0x22222222u) << 2;
    uint32_t m1 = q & 0x11111111u;
    o1 = s1 | 0x44444444u | m1 | (m1 << 1);
  };
  uint4 out;
  exp2(bv2.x, out.x, out.y);
  exp2(bv2.y, out.z, out.w);
  return out;
}

// ---------------- Kernel 3: Marlin-Sm120 W4A8 ----------------
template <int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K, bool S_6B = false, bool B_2B = false>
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
    int M, int N, int K, bool swizzle, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int BV_PER_CHUNK = B_2B ? 16 : 32;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_K64 = (M_MAX * 64) / 16;
  constexpr int B_VEC_K64 = BN_WARPS * BV_PER_CHUNK;
  constexpr int S_VEC_K64 = BN_WARPS * SV_PER_CHUNK;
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
  pdl_wait();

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
        int r_loc = idx >> 2;
        int c16 = idx & 3;
        int r = m_base + r_loc;
        int swz_idx = (r_loc << 2) | (c16 ^ ((r_loc >> 1) & 3));
        if (r < M) cp_async_16B(dA + swz_idx, A_fp8 + static_cast<size_t>(r) * K + k0 + (c16 << 4));
      }
      const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * BV_PER_CHUNK;
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        if constexpr (B_2B) {
          if (lane < 16) {
            int idx = (warp_id * N_REPS + nr) * 16 + lane;
            cp_async_16B_L2(dB + idx, gB + idx);
          }
        } else {
          int idx = (warp_id * N_REPS + nr) * 32 + lane;
          cp_async_16B_L2(dB + idx, gB + idx);
        }
      }
      const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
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
        int rn = lane & 7, ti = lane >> 3;
        int rm = mt * 16 + (ti & 1) * 8 + rn;
        int swz_m = ((rm >> 1) & 3) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          int col_ld = (ks * 32 + (ti >> 1) * 16) ^ swz_m;
          uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 64 + col_ld));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a_f[mt][ks][0]), "=r"(a_f[mt][ks][1]), "=r"(a_f[mt][ks][2]), "=r"(a_f[mt][ks][3]) : "r"(sp));
        }
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        int wc = warp_id * N_REPS + nr;
        uint4 bv = B_2B ? load_b2_as_b4(curB, wc, lane) : curB[wc * 32 + lane];
        uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32;
          if constexpr (S_6B) {
            sc_u32 = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
          } else {
            sc_u32 = sw[nt * 8 + group];
          }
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

// ---------------- Kernel 3b: Marlin W4A8 FP16-accum (flushed to FP32 every FLUSH k64 steps) ----------------
template <int M_TILES, int WARPS, int N_REPS, int STAGES, int FLUSH, bool S_6B = false>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a8_f16acc_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K, bool swizzle, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_K64 = (M_MAX * 64) / 16;
  constexpr int B_VEC_K64 = BN_WARPS * 32;
  constexpr int S_VEC_K64 = BN_WARPS * SV_PER_CHUNK;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_K64;
  uint4* sS = sB + STAGES * B_VEC_K64;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, swizzle);
  int m_base = m_tile_idx * M_MAX;
  int k64_total = K >> 6;
  int n_chunks = N >> 4;
  pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k64_total) return;
    uint4* dA = sA + st * A_VEC_K64;
    uint4* dB = sB + st * B_VEC_K64;
    uint4* dS = sS + st * S_VEC_K64;
    int k0 = kt * 64;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_K64; idx += WARPS * 32) {
      int r_loc = idx >> 2, c16 = idx & 3, r = m_base + r_loc;
      int swz_idx = (r_loc << 2) | (c16 ^ ((r_loc >> 1) & 3));
      if (r < M) cp_async_16B(dA + swz_idx, A_fp8 + static_cast<size_t>(r) * K + k0 + (c16 << 4));
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_K64) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[N_REPS][2][M_TILES][4] = {};
  uint32_t acc16[N_REPS][2][M_TILES][2] = {};
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { issue_stage(s, s); cp_async_commit(); }
  for (int it = 0; it < k64_total; ++it) {
    int cur_s = it % STAGES;
    issue_stage(it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_K64);
    const uint4* curB = sB + cur_s * B_VEC_K64;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_K64);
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
                     : "=r"(a_f[mt][ks][0]), "=r"(a_f[mt][ks][1]), "=r"(a_f[mt][ks][2]), "=r"(a_f[mt][ks][3]) : "r"(sp));
      }
    }
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = curB[wc * 32 + lane];
      uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
          // Bit-exact on all 2032/2032 finite (ue4m3, e2m1) pairs (zero overflow for u in 0..126).
          // On sm_89: cvt_ue4m3x2_div256 + subnormal e2m1x8 + *16.0f16 drops ~136 insns/tile vs PRMT LUT.
          uint32_t sc_u32;
          if constexpr (S_6B) {
            sc_u32 = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
          } else {
            sc_u32 = sw[nt * 8 + group];
          }
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
          uint32_t sh01 = cvt_e4m3x2_to_f16x2_u32(sc_u32 & 0xFFFFu);
          uint32_t sh23 = cvt_e4m3x2_to_f16x2_u32(sc_u32 >> 16);
          const __half2 kBScale8 = __float2half2_rn(1.0f / 16.0f);
          __half2 sh01h = __hmul2(*reinterpret_cast<const __half2*>(&sh01), kBScale8);
          __half2 sh23h = __hmul2(*reinterpret_cast<const __half2*>(&sh23), kBScale8);
          __half2 hsc[4] = {__low2half2(sh01h), __high2half2(sh01h), __low2half2(sh23h), __high2half2(sh23h)};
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
              mma_e4m3_m16n8k32_f16acc(
                  acc16[nr][nt][mt][0], acc16[nr][nt][mt][1],
                  a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
            }
          }
#else
          constexpr uint32_t k16_f16x2 = 0x4C004C00u;
          const __half2 h16 = *reinterpret_cast<const __half2*>(&k16_f16x2);
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t sh16 = cvt_ue4m3x2_div256_to_f16x2_u32((ks == 0) ? (sc_u32 & 0xFFFFu) : (sc_u32 >> 16));
            uint32_t w32 = bwords[nt * 2 + ks];
            uint32_t u0, u1, u2, u3;
            dequant_e2m1x8_div256_to_f16x2(w32, sh16, u0, u1, u2, u3);
            __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), h16);
            __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), h16);
            __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&u2), h16);
            __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&u3), h16);
            uint32_t b0 = static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0)))
                        | (static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1))) << 16);
            uint32_t b1 = static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2)))
                        | (static_cast<uint32_t>(cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3))) << 16);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              mma_e4m3_m16n8k32_f16acc(
                  acc16[nr][nt][mt][0], acc16[nr][nt][mt][1],
                  a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
            }
          }
#endif
      }
    }
    if ((it + 1) % FLUSH == 0) {
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][0]));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][1]));
            acc[nr][nt][mt][0] += f0.x; acc[nr][nt][mt][1] += f0.y;
            acc[nr][nt][mt][2] += f1.x; acc[nr][nt][mt][3] += f1.y;
            acc16[nr][nt][mt][0] = 0; acc16[nr][nt][mt][1] = 0;
          }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
  #pragma unroll
  for (int nr = 0; nr < N_REPS; ++nr)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][0]));
        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][1]));
        acc[nr][nt][mt][0] += f0.x; acc[nr][nt][mt][1] += f0.y;
        acc[nr][nt][mt][2] += f1.x; acc[nr][nt][mt][3] += f1.y;
      }
  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, 1>(
      acc, A_sc, workspace, locks, C_out, m_tile_idx, n_tile_idx, 0, M, N,
      w_pts_ptr, w_pts_per_row, 16.0f, warp_id, lane);
}

// ---------------- Kernel 4b: Marlin W4A16 pre-clamped FP16 + cp.async + ldmatrix + FP16-accum ----------------
__global__ void bf16_to_f16_clamp_kernel(
    const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int n2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n2) return;
  float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(in)[i]);
  reinterpret_cast<__half2*>(out)[i] = __floats2half2_rn(
      fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
}

template <int M_TILES, int WARPS, int N_REPS, int STAGES, int FLUSH, bool S_6B = false>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a16_f16_f16acc_kernel(
    const __half* __restrict__ A_f16,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, gridDim.z >= 2);
  int m_base = m_tile_idx * M_MAX;
  int k_tiles = K >> 6;
  int n_chunks = N >> 4;
  pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= k_tiles) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
      int r_loc = idx >> 3, c8 = idx & 7, r = m_base + r_loc;
      int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
      if (r < M) cp_async_16B(dstA + swz_idx, A_f16 + static_cast<size_t>(r) * K + k0 + (c8 << 3));
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dstB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[N_REPS][2][M_TILES][4] = {};
  uint32_t acc16[N_REPS][2][M_TILES][2] = {};
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { issue_stage(s, s); cp_async_commit(); }
  for (int it = 0; it < k_tiles; ++it) {
    int cur_s = it % STAGES;
    issue_stage(it + (STAGES - 1), (it + STAGES - 1) % STAGES);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_STG);
    const uint4* curB = sB + cur_s * B_VEC_STG;
    const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG);
    int rn = lane & 7, ti = lane >> 3;
    uint4 bv_all[N_REPS];
    uint32_t sc_all[N_REPS][2];
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      bv_all[nr] = curB[wc * 32 + lane];
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if constexpr (S_6B) {
          sc_all[nr][nt] = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
        } else {
          sc_all[nr][nt] = sw[nt * 8 + group];
        }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_f[M_TILES][2][4];
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        int rm = mt * 16 + (ti & 1) * 8 + rn;
        int swm = (rm & 7) << 3;
        #pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 64 + (((ks * 2 + k2) * 16 + (ti >> 1) * 8) ^ swm)));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a_f[mt][k2][0]), "=r"(a_f[mt][k2][1]), "=r"(a_f[mt][k2][2]), "=r"(a_f[mt][k2][3]) : "r"(sp));
        }
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        uint4 bv = bv_all[nr];
        uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32 = sc_all[nr][nt];
          uint32_t sh16 = (ks == 0) ? cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu) : cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
          uint32_t w32 = bwords[nt * 2 + ks];
          uint32_t u0, u1, u2, u3;
          dequant_e2m1x8_div256_to_f16x2(w32, sh16, u0, u1, u2, u3);
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            mma_f16_m16n8k16_f16acc(acc16[nr][nt][mt][0], acc16[nr][nt][mt][1], a_f[mt][0][0], a_f[mt][0][1], a_f[mt][0][2], a_f[mt][0][3], u0, u1);
            mma_f16_m16n8k16_f16acc(acc16[nr][nt][mt][0], acc16[nr][nt][mt][1], a_f[mt][1][0], a_f[mt][1][1], a_f[mt][1][2], a_f[mt][1][3], u2, u3);
          }
        }
      }
    }
    if ((it + 1) % FLUSH == 0) {
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][0]));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][1]));
            acc[nr][nt][mt][0] += f0.x; acc[nr][nt][mt][1] += f0.y;
            acc[nr][nt][mt][2] += f1.x; acc[nr][nt][mt][3] += f1.y;
            acc16[nr][nt][mt][0] = 0; acc16[nr][nt][mt][1] = 0;
          }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
  #pragma unroll
  for (int nr = 0; nr < N_REPS; ++nr)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][0]));
        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&acc16[nr][nt][mt][1]));
        acc[nr][nt][mt][0] += f0.x; acc[nr][nt][mt][1] += f0.y;
        acc[nr][nt][mt][2] += f1.x; acc[nr][nt][mt][3] += f1.y;
      }
  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, 1>(
      acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, 0, M, N,
      w_pts_ptr, w_pts_per_row, 256.0f, warp_id, lane);
}

// ---------------- Kernel 4: Marlin-Sm120 W4A16 (BF16 -> clamped FP16 in smem) ----------------
template <int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K, bool ASYNC_A = false, bool S_6B = false, bool B_2B = false>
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
    int M, int N, int K, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int BV_PER_CHUNK = B_2B ? 16 : 32;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * BV_PER_CHUNK;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx, m_tile_idx;
  swizzle_mn(n_tile_idx, m_tile_idx, gridDim.x, gridDim.z, SPLIT_K == 1 && gridDim.z >= 2);
  int k_split_idx = blockIdx.y;
  int m_base = m_tile_idx * M_MAX;

  int k_tiles = K >> 6;
  int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
  int kt_start = k_split_idx * kt_per_split;
  int kt_end = min(k_tiles, kt_start + kt_per_split);

  // Unified [k_tiles, N_chunks, 32] layout (N_chunks = N / 16).
  int n_chunks = N >> 4;
  pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    uint4* dstA_u4 = sA + st * A_VEC_STG;
    __half* dstA = reinterpret_cast<__half*>(dstA_u4);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    if constexpr (ASYNC_A) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
        int r_loc = idx >> 3;
        int c8 = idx & 7;
        int r = m_base + r_loc;
        int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
        if (r < M) {
          cp_async_16B_L2(dstA_u4 + swz_idx, A_bf16 + static_cast<size_t>(r) * K + k0 + (c8 << 3));
        }
      }
    } else {
      // Direct clamped BF16 -> FP16 conversion into bank-conflict-free swizzled smem.
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
        int r_loc = idx >> 3;
        int c8 = idx & 7;
        int r = m_base + r_loc;
        int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
        if (r < M) {
          uint4 raw = *reinterpret_cast<const uint4*>(A_bf16 + static_cast<size_t>(r) * K + k0 + (c8 << 3));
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
        }
      }
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * BV_PER_CHUNK;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      if constexpr (B_2B) {
        if (lane < 16) {
          int idx = (warp_id * N_REPS + nr) * 16 + lane;
          cp_async_16B_L2(dstB + idx, gB + idx);
        }
      } else {
        int idx = (warp_id * N_REPS + nr) * 32 + lane;
        cp_async_16B_L2(dstB + idx, gB + idx);
      }
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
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
    if constexpr (ASYNC_A) {
      const __nv_bfloat16* curA_bf = reinterpret_cast<const __nv_bfloat16*>(sA + cur_s * A_VEC_STG);
      auto b2f16 = [](uint32_t u) -> uint32_t {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
        f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
        __half2 h = __float22half2_rn(f);
        return *reinterpret_cast<uint32_t*>(&h);
      };
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        int swz_x = (r0 & 7) << 3;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          int col = ks * 16 + tid * 2;
          a_f[mt][ks][0] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r0 * 64 + (col ^ swz_x)));
          a_f[mt][ks][1] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r1 * 64 + (col ^ swz_x)));
          a_f[mt][ks][2] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r0 * 64 + ((col + 8) ^ swz_x)));
          a_f[mt][ks][3] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r1 * 64 + ((col + 8) ^ swz_x)));
        }
      }
    } else {
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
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
    }
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      uint4 bv = B_2B ? load_b2_as_b4(curB, wc, lane) : curB[wc * 32 + lane];
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t sc_u32;
        if constexpr (S_6B) {
          sc_u32 = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
        } else {
          sc_u32 = sw[nt * 8 + group];
        }
        uint32_t sh01 = cvt_e4m3x2_to_f16x2_u32(sc_u32 & 0xFFFFu);
        uint32_t sh23 = cvt_e4m3x2_to_f16x2_u32(sc_u32 >> 16);
        __half2 hsc[4] = {
            __low2half2(*reinterpret_cast<const __half2*>(&sh01)),
            __high2half2(*reinterpret_cast<const __half2*>(&sh01)),
            __low2half2(*reinterpret_cast<const __half2*>(&sh23)),
            __high2half2(*reinterpret_cast<const __half2*>(&sh23)),
        };
        uint32_t bw_lo = (nt == 0) ? bv.x : bv.z;
        uint32_t bw_hi = (nt == 0) ? bv.y : bv.w;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t w32 = (ks < 2) ? bw_lo : bw_hi;
          uint32_t packed16 = (w32 >> ((ks & 1) * 16)) & 0xFFFFu;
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

}  // namespace

cudaError_t init_marlin_scratch(int device, cudaStream_t stream) {
  return get_or_init_scratch(device, stream) ? cudaSuccess : cudaErrorMemoryAllocation;
}

float* get_marlin_workspace(int device, size_t* out_bytes) {
  std::lock_guard<std::mutex> lock(*scratch_mutex());
  auto* table = scratch_table();
  auto it = table->find(device);
  if (it != table->end() && it->second.ready && it->second.workspace) {
    if (out_bytes) *out_bytes = kWorkspaceBytes;
    return it->second.workspace;
  }
  if (out_bytes) *out_bytes = 0;
  return nullptr;
}

void set_marlin_pdl_enabled(bool enabled) {
  g_marlin_pdl_enabled = enabled;
}

bool get_marlin_pdl_enabled() {
  return g_marlin_pdl_enabled;
}

void set_marlin_prefill_f16acc_enabled(bool enabled) {
  g_marlin_prefill_f16acc_enabled = enabled;
}

bool get_marlin_prefill_f16acc_enabled() {
  return g_marlin_prefill_f16acc_enabled;
}

cudaError_t marlin_res_rmsnorm_to_nvfp4(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_opt,
    const void* weight,
    bool weight_is_fp32,
    float eps,
    const float* act_gs_ptr,
    __nv_bfloat16* out_residual_opt,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
  if (!x || !weight || !out_fp4 || !out_sc || (K % 16) != 0 || K > 8192) {
    return cudaErrorInvalidValue;
  }
  if (M == 0) return cudaSuccess;
  size_t smem = static_cast<size_t>(K) * sizeof(float);
  if (!weight_is_fp32) {
    ensure_max_smem(res_rmsnorm_to_nvfp4_kernel<__nv_bfloat16>, smem);
    return launch_marlin_kernel(
        res_rmsnorm_to_nvfp4_kernel<__nv_bfloat16>,
        dim3(static_cast<unsigned>(M)), dim3(256), smem, stream,
        x, residual_opt, static_cast<const __nv_bfloat16*>(weight),
        out_residual_opt, out_fp4, out_sc, act_gs_ptr, eps, M, K);
  }
  ensure_max_smem(res_rmsnorm_to_nvfp4_kernel<float>, smem);
  return launch_marlin_kernel(
      res_rmsnorm_to_nvfp4_kernel<float>,
      dim3(static_cast<unsigned>(M)), dim3(256), smem, stream,
      x, residual_opt, static_cast<const float*>(weight),
      out_residual_opt, out_fp4, out_sc, act_gs_ptr, eps, M, K);
}

cudaError_t marlin_res_rmsnorm_to_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual_opt,
    const void* weight,
    bool weight_is_fp32,
    float eps,
    __nv_bfloat16* out_residual_opt,
    __nv_fp8_e4m3* out_fp8,
    float* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
  if (!x || !weight || !out_fp8 || !out_sc || (K % 8) != 0 || K > 8192) {
    return cudaErrorInvalidValue;
  }
  if (M == 0) return cudaSuccess;
  size_t smem = static_cast<size_t>(K) * sizeof(float);
  float fp8_max = (M >= 128 && g_marlin_prefill_f16acc_enabled) ? 16.0f : 240.0f;
  if (!weight_is_fp32) {
    ensure_max_smem(res_rmsnorm_to_fp8_kernel<__nv_bfloat16>, smem);
    return launch_marlin_kernel(
        res_rmsnorm_to_fp8_kernel<__nv_bfloat16>,
        dim3(static_cast<unsigned>(M)), dim3(256), smem, stream,
        x, residual_opt, static_cast<const __nv_bfloat16*>(weight),
        out_residual_opt, out_fp8, out_sc, eps, M, K, fp8_max);
  }
  ensure_max_smem(res_rmsnorm_to_fp8_kernel<float>, smem);
  return launch_marlin_kernel(
      res_rmsnorm_to_fp8_kernel<float>,
      dim3(static_cast<unsigned>(M)), dim3(256), smem, stream,
      x, residual_opt, static_cast<const float*>(weight),
      out_residual_opt, out_fp8, out_sc, eps, M, K, fp8_max);
}

cudaError_t marlin_w4a4_linear(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const float* a_gs,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base) {
  if (!a_fp4 || !a_sc || !b_pack || !s_pack || !out || (N % 128) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  if (!sc) return cudaErrorMemoryAllocation;

  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto dispatch = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    if (M <= 16) {
      if (N <= 16384) {
        int gn = N / 64;
        size_t smem = 4ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
        ensure_max_smem(marlin_w4a4_kernel<1, 4, 1, 1, 4, 4, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a4_kernel<1, 4, 1, 1, 4, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
      }
      int gn = N / 128;
      size_t smem = 6ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<1, 4, 2, 1, 6, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a4_kernel<1, 4, 2, 1, 6, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    if (M <= 32) {
      if (N <= 16384) {
        int gn = N / 64;
        size_t smem = 4ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
        ensure_max_smem(marlin_w4a4_kernel<2, 4, 1, 1, 4, 4, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a4_kernel<2, 4, 1, 1, 4, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
      }
      int gn = N / 128;
      size_t smem = 6ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<2, 4, 2, 1, 6, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a4_kernel<2, 4, 2, 1, 6, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    if (M <= 64 && N <= 16384) {
      // Tree64 decode (e.g. down_proj N=6656): SPLIT_K=4 fills all 84-170 SMs (416 CTAs vs 26!).
      int gn = N / 64;
      size_t smem = 4ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_kernel<4, 4, 1, 1, 4, 4, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a4_kernel<4, 4, 1, 1, 4, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    int gn = N / 256, gm = (M + 63) / 64;
    // STAGES=3 + ldmatrix.m8n8.x4 + async 4B A_sc + coalesced gB + 206 regs (702 TF vs 597 TF!).
    size_t smem = 3ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 16 * 32 + 16 * SVC) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_prefill_s3_kernel<S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a4_prefill_s3_kernel<S6>, dim3(gn, 1, gm), dim3(128), smem, stream,
        a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, M >= 128, s_base4);
  };
  return (s_base >= 0) ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

cudaError_t marlin_w4a4_gate_up_swiglu_nvfp4(
    const uint8_t* a_fp4,
    const uint8_t* a_sc,
    const float* a_gs,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    const float* act_gs,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int N_out,
    int K,
    cudaStream_t stream,
    int s_base) {
  if (!a_fp4 || !a_sc || !b_pack || !s_pack || !out_fp4 || !out_sc || (N_out % 64) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto dispatch = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    int gn = N_out / 64;
    if (M <= 16) {
      size_t smem = 3ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1, 4, 3, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1, 4, 3, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, act_gs, out_fp4, out_sc, M, N_out, K, false, s_base4);
    }
    if (M <= 32) {
      size_t smem = 4ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2, 4, 4, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2, 4, 4, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, act_gs, out_fp4, out_sc, M, N_out, K, false, s_base4);
    }
    int gm = (M + 63) / 64;
    if (M >= 128 && (N_out % 128) == 0) {
      // Wide prefill (BN_OUT=128, BN_TOTAL=256, STAGES=3 + ldmatrix.m8n8.x4, 33 KB smem): 532 -> 631 TF (+15.6%).
      size_t smem4 = 3ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 16 * 32 + 16 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 3, 2, S6>, smem4);
      return launch_marlin_kernel(
          marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 3, 2, S6>, dim3(N_out / 128, 1, gm), dim3(128), smem4, stream,
          a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, act_gs, out_fp4, out_sc, M, N_out, K, true, s_base4);
    }
    size_t smem = 4ULL * (((64 * 32) / 16) + ((64 * 4 + 15) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
    ensure_max_smem(marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 4, 1, S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a4_gate_up_swiglu_nvfp4_kernel<4, 4, 4, 1, S6>, dim3(gn, 1, gm), dim3(128), smem, stream,
        a_fp4, a_sc, a_gs, b_pack, s_pack, w_pts, w_pts_per_row, act_gs, out_fp4, out_sc, M, N_out, K, M >= 128, s_base4);
  };
  return (s_base >= 0) ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

cudaError_t marlin_w4a8_linear(
    const __nv_fp8_e4m3* a_fp8,
    const float* a_sc,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base,
    bool is_b2) {
  if (!a_fp8 || !a_sc || !b_pack || !s_pack || !out || (N % 128) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  if (is_b2 && M > 16) return cudaErrorInvalidValue;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  if (!sc) return cudaErrorMemoryAllocation;

  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto dispatch = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    if (is_b2) {
      constexpr int BVC = 16;
      if (N <= 16384) {
        int gn = N / 64;
        size_t smem = 2ULL * (((16 * 64) / 16) + 4 * BVC + 4 * SVC) * sizeof(uint4);
        ensure_max_smem(marlin_w4a8_kernel<1, 4, 1, 1, 2, 4, S6, true>, smem);
        return launch_marlin_kernel(
            marlin_w4a8_kernel<1, 4, 1, 1, 2, 4, S6, true>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
      }
      int gn = N / 128;
      size_t smem = 4ULL * (((16 * 64) / 16) + 8 * BVC + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<1, 4, 2, 1, 4, 1, S6, true>, smem);
      return launch_marlin_kernel(
          marlin_w4a8_kernel<1, 4, 2, 1, 4, 1, S6, true>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    if (M <= 16) {
      if (N <= 16384) {
        int gn = N / 64;
        size_t smem = 2ULL * (((16 * 64) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
        if (N >= 8192) {
          ensure_max_smem(marlin_w4a8_kernel<1, 4, 1, 1, 2, 2, S6>, smem);
          return launch_marlin_kernel(
              marlin_w4a8_kernel<1, 4, 1, 1, 2, 2, S6>, dim3(gn, 2, 1), dim3(128), smem, stream,
              a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
        }
        ensure_max_smem(marlin_w4a8_kernel<1, 4, 1, 1, 2, 4, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a8_kernel<1, 4, 1, 1, 2, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
      }
      int gn = N / 128;
      size_t smem = 4ULL * (((16 * 64) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<1, 4, 2, 1, 4, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a8_kernel<1, 4, 2, 1, 4, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    if (M <= 32) {
      if (N <= 16384) {
        int gn = N / 64;
        size_t smem = 2ULL * (((32 * 64) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
        if (N >= 8192) {
          ensure_max_smem(marlin_w4a8_kernel<2, 4, 1, 1, 2, 2, S6>, smem);
          return launch_marlin_kernel(
              marlin_w4a8_kernel<2, 4, 1, 1, 2, 2, S6>, dim3(gn, 2, 1), dim3(128), smem, stream,
              a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
        }
        ensure_max_smem(marlin_w4a8_kernel<2, 4, 1, 1, 2, 4, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a8_kernel<2, 4, 1, 1, 2, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
      }
      int gn = N / 128;
      size_t smem = 6ULL * (((32 * 64) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<2, 4, 2, 1, 6, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a8_kernel<2, 4, 2, 1, 6, 1, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    if (M <= 64 && N <= 16384) {
      // Tree64 decode (e.g. qkv_proj N=8704): SPLIT_K=4 fills all 84-170 SMs (544 CTAs vs 68!).
      int gn = N / 64;
      size_t smem = 2ULL * (((64 * 64) / 16) + 4 * 32 + 4 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<4, 4, 1, 1, 2, 4, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a8_kernel<4, 4, 1, 1, 2, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, false, s_base4);
    }
    int gn = N / 128, gm = (M + 63) / 64;
    if (M >= 128 && g_marlin_prefill_f16acc_enabled) {
      size_t smem = 2ULL * (((64 * 64) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_f16acc_kernel<4, 4, 2, 2, 1, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a8_f16acc_kernel<4, 4, 2, 2, 1, S6>, dim3(gn, 1, gm), dim3(128), smem, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, true, s_base4);
    }
    if (M >= 512 && N > 16384 && (N % 256) == 0) {
      size_t smem4 = 2ULL * (((64 * 64) / 16) + 16 * 32 + 16 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a8_kernel<4, 4, 4, 1, 2, 1, S6>, smem4);
      return launch_marlin_kernel(
          marlin_w4a8_kernel<4, 4, 4, 1, 2, 1, S6>, dim3(N / 256, 1, gm), dim3(128), smem4, stream,
          a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, true, s_base4);
    }
    // STAGES=2 (17 KB smem, 5 CTAs/SM vs 3 at S=3): qkv M=1024 0.550 -> 0.529 ms (+4.0%, 224 TF) on RTX 5080.
    size_t smem = 2ULL * (((64 * 64) / 16) + 8 * 32 + 8 * SVC) * sizeof(uint4);
    ensure_max_smem(marlin_w4a8_kernel<4, 4, 2, 1, 2, 1, S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a8_kernel<4, 4, 2, 1, 2, 1, S6>, dim3(gn, 1, gm), dim3(128), smem, stream,
        a_fp8, a_sc, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, M >= 128, s_base4);
  };
  return (s_base >= 0) ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

cudaError_t marlin_w4a16_linear(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base,
    bool is_b2) {
  if (!a_bf16 || !b_pack || !s_pack || !out || (N % 64) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  if (is_b2 && M > 16) return cudaErrorInvalidValue;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  if (!sc) return cudaErrorMemoryAllocation;

  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto dispatch = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    if (is_b2) {
      constexpr int BVC = 16;
      int gn = N / 64;
      size_t smem = 2ULL * (((16 * 64) / 8) + 4 * BVC + 4 * SVC) * sizeof(uint4);
      if (N <= 16384 && K >= 16384) {
        ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, false, S6, true>, smem);
        return launch_marlin_kernel(
            marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, false, S6, true>, dim3(gn, 8, 1), dim3(128), smem, stream,
            a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
      }
      ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1, false, S6, true>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1, false, S6, true>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    if (M <= 16) {
      int gn = N / 64;
      size_t smem = 2ULL * (((16 * 64) / 8) + 4 * 32 + 4 * SVC) * sizeof(uint4);
      if (N <= 2048) {
        // Narrow projections (fused draft KV N=2048): S=2 SPLIT_K=16 hits 20.8 us vs 36.2 us.
        ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 16, false, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a16_bf16_kernel<1, 4, 1, 2, 16, false, S6>, dim3(gn, 16, 1), dim3(128), smem, stream,
            a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
      }
      if (N <= 4096 && K <= 8192) {
        // Draft Q (N=4096, K=6656): cp.async raw BF16 + SPLIT_K=8 hits 31.8 us vs 48.5 us.
        ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, true, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, true, S6>, dim3(gn, 8, 1), dim3(128), smem, stream,
            a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
      }
      if (N <= 16384 && K >= 16384) {
        // Deep-K projections (e.g. draft fc K=33280, draft down K=19968): SPLIT_K=8 hits ~735-818 GB/s.
        ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, false, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a16_bf16_kernel<1, 4, 1, 2, 8, false, S6>, dim3(gn, 8, 1), dim3(128), smem, stream,
            a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
      }
      if (N <= 16384) {
        // Mid projections (target o / draft o N=6656, K=4096): cp.async raw BF16 + SPLIT_K=4 hits 29.4 us vs 38.7 us (-483 us/step!).
        ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 4, true, S6>, smem);
        return launch_marlin_kernel(
            marlin_w4a16_bf16_kernel<1, 4, 1, 2, 4, true, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
            a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
      }
      // Wide projections (e.g. draft gate_up N=39936, lm_head N=202112): SPLIT_K=1 avoids workspace/lock overflow.
      ensure_max_smem(marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1, false, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<1, 4, 1, 2, 1, false, S6>, dim3(gn, 1, 1), dim3(128), smem, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    int gn = N / 64, gm = (M + 31) / 32;
    size_t smem = 2ULL * (((32 * 64) / 8) + 4 * 32 + 4 * SVC) * sizeof(uint4);
    if (N <= 2048 && gm == 1) {
      // Narrow batched draft KV (M=17..32, N=2048): SPLIT_K=16 fills 512 CTAs (6.1 waves on 84 SMs).
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 16, false, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<2, 4, 1, 2, 16, false, S6>, dim3(gn, 16, 1), dim3(128), smem, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    if (N <= 16384 && gm == 1) {
      // M<=32 mid projections (tree32 target o): cp.async raw BF16 + SPLIT_K=4 hits 44.3 us vs 53.1 us (-458 us/step!).
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4, true, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4, true, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    if (M > 32 && M <= 64 && N <= 16384) {
      // Tree64 decode (e.g. target o N=6656): SPLIT_K=4 with MT=2 gm=2 avoids MT=4 register pressure (832 CTAs).
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4, true, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<2, 4, 1, 2, 4, true, S6>, dim3(gn, 4, 2), dim3(128), smem, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    if (M >= 128 && g_marlin_prefill_f16acc_enabled && (N % 128) == 0) {
      size_t need = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
      __half* a_f16_buf = nullptr;
      if (need <= kWorkspaceBytes) {
        // marlin_w4a16_linear_f16 always runs SPLIT_K=1 and never touches sc->workspace.
        a_f16_buf = reinterpret_cast<__half*>(sc->workspace);
      } else {
        if (sc->a_f16_bytes < need) {
          if (sc->a_f16) cudaFree(sc->a_f16);
          sc->a_f16 = nullptr; sc->a_f16_bytes = 0;
          if (cudaMalloc(reinterpret_cast<void**>(&sc->a_f16), need) != cudaSuccess) {
            return cudaErrorMemoryAllocation;
          }
          sc->a_f16_bytes = need;
        }
        a_f16_buf = sc->a_f16;
      }
      int n2 = (M * K) >> 1;
      bf16_to_f16_clamp_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(a_bf16, a_f16_buf, n2);
      return marlin_w4a16_linear_f16(a_f16_buf, b_pack, s_pack, w_pts, w_pts_per_row, out, M, N, K, stream, s_base);
    }
    if (M >= 512 && (N % 256) == 0) {
      // Wide prefill (target o / sm_86 M=512..1024): N_REPS=4 (BN=256) hits 104.7 TF (+11% vs NR=2).
      size_t smem4 = 2ULL * (((32 * 64) / 8) + 16 * 32 + 16 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 4, 2, 1, false, S6>, smem4);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<2, 4, 4, 2, 1, false, S6>, dim3(N / 256, 1, gm), dim3(128), smem4, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    if (M >= 64 && (N % 128) == 0) {
      // Prefill (e.g. target o M=256, N=6656): N_REPS=2 (BN=128) + L2 swizzle hits 0.155 ms vs 0.267 ms (-5.8 ms/chunk!).
      size_t smem2 = 2ULL * (((32 * 64) / 8) + 8 * 32 + 8 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 2, 2, 1, false, S6>, smem2);
      return launch_marlin_kernel(
          marlin_w4a16_bf16_kernel<2, 4, 2, 2, 1, false, S6>, dim3(N / 128, 1, gm), dim3(128), smem2, stream,
          a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    ensure_max_smem(marlin_w4a16_bf16_kernel<2, 4, 1, 2, 1, false, S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a16_bf16_kernel<2, 4, 1, 2, 1, false, S6>, dim3(gn, 1, gm), dim3(128), smem, stream,
        a_bf16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
  };
  return (s_base >= 0) ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

// ---------------- Kernel 4c: Marlin W4A16 pre-clamped FP16 decode (cp.async + ldmatrix + FP32 accum + Split-K) ----------------
template <int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K, bool S_6B = false>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a16_f16_decode_kernel(
    const __half* __restrict__ A_f16,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    const float* __restrict__ w_pts_ptr,
    bool w_pts_per_row,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K, uint32_t s_base4 = 0) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BN_WARPS = WARPS * N_REPS;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int n_tile_idx = blockIdx.x;
  int k_split_idx = blockIdx.y;
  int m_tile_idx = blockIdx.z;
  int m_base = m_tile_idx * M_MAX;
  int k_tiles = K >> 6;
  int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
  int kt_start = k_split_idx * kt_per_split;
  int kt_end = min(k_tiles, kt_start + kt_per_split);
  int n_chunks = N >> 4;
  pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    uint4* dstA = sA + st * A_VEC_STG;
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    #pragma unroll
    for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
      int r_loc = idx >> 3, c8 = idx & 7, r = m_base + r_loc;
      int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
      if (r < M) cp_async_16B_L2(dstA + swz_idx, A_f16 + static_cast<size_t>(r) * K + k0 + (c8 << 3));
    }
    const uint4* gB = B_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int idx = (warp_id * N_REPS + nr) * 32 + lane;
      cp_async_16B_L2(dstB + idx, gB + idx);
    }
    const uint4* gS = S_pack + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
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
  for (int s = 0; s < STAGES - 1; ++s) { issue_stage(kt_start + s, s); cp_async_commit(); }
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
    int rn = lane & 7, ti = lane >> 3;
    uint4 bv_all[N_REPS];
    uint32_t sc_all[N_REPS][2];
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr) {
      int wc = warp_id * N_REPS + nr;
      bv_all[nr] = curB[wc * 32 + lane];
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if constexpr (S_6B) {
          sc_all[nr][nt] = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
        } else {
          sc_all[nr][nt] = sw[nt * 8 + group];
        }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_f[M_TILES][2][4];
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        int rm = mt * 16 + (ti & 1) * 8 + rn;
        int swm = (rm & 7) << 3;
        #pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(curA + rm * 64 + (((ks * 2 + k2) * 16 + (ti >> 1) * 8) ^ swm)));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a_f[mt][k2][0]), "=r"(a_f[mt][k2][1]), "=r"(a_f[mt][k2][2]), "=r"(a_f[mt][k2][3]) : "r"(sp));
        }
      }
      #pragma unroll
      for (int nr = 0; nr < N_REPS; ++nr) {
        uint4 bv = bv_all[nr];
        uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t sc_u32 = sc_all[nr][nt];
          uint32_t sh16 = (ks == 0) ? cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu) : cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
          uint32_t w32 = bwords[nt * 2 + ks];
          uint32_t u0, u1, u2, u3;
          dequant_e2m1x8_div256_to_f16x2(w32, sh16, u0, u1, u2, u3);
          #pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            mma_f16_m16n8k16(acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3], a_f[mt][0][0], a_f[mt][0][1], a_f[mt][0][2], a_f[mt][0][3], u0, u1);
            mma_f16_m16n8k16(acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3], a_f[mt][1][0], a_f[mt][1][1], a_f[mt][1][2], a_f[mt][1][3], u2, u3);
          }
        }
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
  marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
      acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N,
      w_pts_ptr, w_pts_per_row, 256.0f, warp_id, lane);
}

cudaError_t marlin_w4a16_linear_f16(
    const __half* a_f16,
    const uint4* b_pack,
    const uint4* s_pack,
    const float* w_pts,
    bool w_pts_per_row,
    __nv_bfloat16* out,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int s_base) {
  if (!a_f16 || !b_pack || !s_pack || !out || (N % 128) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  if (!sc) return cudaErrorMemoryAllocation;
  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  auto dispatch_dec = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    int gn = N / 64;
    if (M <= 16) {
      size_t smem = 2ULL * (((16 * 64) / 8) + 4 * 32 + 4 * SVC) * sizeof(uint4);
      ensure_max_smem(marlin_w4a16_f16_decode_kernel<1, 4, 1, 2, 4, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_f16_decode_kernel<1, 4, 1, 2, 4, S6>, dim3(gn, 4, 1), dim3(128), smem, stream,
          a_f16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
    }
    int gm = (M + 31) / 32;
    size_t smem = 2ULL * (((32 * 64) / 8) + 4 * 32 + 4 * SVC) * sizeof(uint4);
    ensure_max_smem(marlin_w4a16_f16_decode_kernel<2, 4, 1, 2, 4, S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a16_f16_decode_kernel<2, 4, 1, 2, 4, S6>, dim3(gn, 4, gm), dim3(128), smem, stream,
        a_f16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
  };
  if (M <= 64 && N <= 16384) {
    return (s_base >= 0) ? dispatch_dec.template operator()<true>() : dispatch_dec.template operator()<false>();
  }
  int gn = N / 128, gm = (M + 63) / 64;
  if (s_base >= 0) {
    size_t smem = 2ULL * (((64 * 64) / 8) + 8 * 32 + 8 * 3) * sizeof(uint4);
    ensure_max_smem(marlin_w4a16_f16_f16acc_kernel<4, 4, 2, 2, 1, true>, smem);
    return launch_marlin_kernel(
        marlin_w4a16_f16_f16acc_kernel<4, 4, 2, 2, 1, true>, dim3(gn, 1, gm), dim3(128), smem, stream,
        a_f16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, s_base4);
  }
  size_t smem = 2ULL * (((64 * 64) / 8) + 8 * 32 + 8 * 4) * sizeof(uint4);
  ensure_max_smem(marlin_w4a16_f16_f16acc_kernel<4, 4, 2, 2, 1, false>, smem);
  return launch_marlin_kernel(
      marlin_w4a16_f16_f16acc_kernel<4, 4, 2, 2, 1, false>, dim3(gn, 1, gm), dim3(128), smem, stream,
      a_f16, b_pack, s_pack, w_pts, w_pts_per_row, sc->workspace, sc->locks, out, M, N, K, 0u);
}

// ---------------- Kernel 4c: Zero-sync batched MoE W4A16 M=1 decode ----------------
// Leaves marlin_w4a16_bf16_kernel / marlin_w4a16_linear completely untouched.
// Uses div256 subnormal FP16 dequant (-33% SASS vs PRMT LUT) and optional lossless s6b scales.
template <int SPLIT_K, bool ASYNC_A = true, bool S_6B = false>
__global__ void __launch_bounds__(128)
marlin_w4a16_moe_decode_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint4* __restrict__ B_pack_all,
    const uint4* __restrict__ S_pack_all,
    const float* __restrict__ w_pts_all,
    const int32_t* __restrict__ d_expert_ids,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int N,
    int K,
    uint32_t s_base4 = 0,
    int input_div = 1,
    const int32_t* __restrict__ d_cache_slots = nullptr,
    const int32_t* __restrict__ d_row_ids = nullptr,
    const int32_t* __restrict__ d_out_slots = nullptr) {
  constexpr int M_TILES = 1;
  constexpr int WARPS = 4;
  constexpr int N_REPS = 1;
  constexpr int STAGES = 2;
  constexpr int M_MAX = 16;
  constexpr int BN_WARPS = 4;
  constexpr int SV_PER_CHUNK = S_6B ? 3 : 4;
  constexpr int A_VEC_STG = (M_MAX * 64) / 8;
  constexpr int B_VEC_STG = BN_WARPS * 32;
  constexpr int S_VEC_STG = BN_WARPS * SV_PER_CHUNK;

  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sB = sA + STAGES * A_VEC_STG;
  uint4* sS = sB + STAGES * B_VEC_STG;

  int slot = blockIdx.z;
  int e = d_expert_ids[slot];
  int bs_idx = d_cache_slots ? d_cache_slots[slot] : e;
  int in_row = d_row_ids ? d_row_ids[slot] : (in_batched ? (slot / input_div) : 0);
  int out_row = d_out_slots ? d_out_slots[slot] : slot;
  const __nv_bfloat16* A_slot = A_bf16 + static_cast<size_t>(in_row) * K;
  const uint4* B_slot = B_pack_all + static_cast<size_t>(bs_idx) * b_stride_u4;
  const uint4* S_slot = S_pack_all + static_cast<size_t>(bs_idx) * s_stride_u4;
  const float* wp_slot = w_pts_all ? (w_pts_all + e) : nullptr;
  __nv_bfloat16* C_slot = C_out + static_cast<size_t>(out_row) * N;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int group = lane >> 2;
  int tid = lane & 3;
  int n_tile_idx = blockIdx.x;
  int k_split_idx = blockIdx.y;

  int k_tiles = K >> 6;
  int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
  int kt_start = k_split_idx * kt_per_split;
  int kt_end = min(k_tiles, kt_start + kt_per_split);
  int n_chunks = N >> 4;
  pdl_wait();

  auto issue_stage = [&](int kt, int st) {
    if (kt >= kt_end) return;
    uint4* dstA_u4 = sA + st * A_VEC_STG;
    __half* dstA = reinterpret_cast<__half*>(dstA_u4);
    uint4* dstB = sB + st * B_VEC_STG;
    uint4* dstS = sS + st * S_VEC_STG;
    int k0 = kt * 64;
    if constexpr (ASYNC_A) {
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
        int r_loc = idx >> 3;
        int c8 = idx & 7;
        int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
        if (r_loc < 1) {
          cp_async_16B_L2(dstA_u4 + swz_idx, A_slot + k0 + (c8 << 3));
        }
      }
    } else {
      #pragma unroll
      for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
        int r_loc = idx >> 3;
        int c8 = idx & 7;
        int swz_idx = (r_loc << 3) | (c8 ^ (r_loc & 7));
        if (r_loc < 1) {
          uint4 raw = *reinterpret_cast<const uint4*>(A_slot + k0 + (c8 << 3));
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
        }
      }
    }
    const uint4* gB = B_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * 32;
    int b_idx = warp_id * 32 + lane;
    cp_async_16B_L2(dstB + b_idx, gB + b_idx);
    const uint4* gS = S_slot + (static_cast<size_t>(kt) * n_chunks + n_tile_idx * BN_WARPS) * SV_PER_CHUNK;
    if (threadIdx.x < S_VEC_STG) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
  };

  float acc[N_REPS][2][M_TILES][4];
  #pragma unroll
  for (int nt = 0; nt < 2; ++nt)
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][nt][0][i] = 0.0f;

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

    uint32_t a_f[1][4][4];
    int r0 = group;
    int r1 = r0 + 8;
    int swz_x = (r0 & 7) << 3;
    if constexpr (ASYNC_A) {
      const __nv_bfloat16* curA_bf = reinterpret_cast<const __nv_bfloat16*>(sA + cur_s * A_VEC_STG);
      auto b2f16 = [](uint32_t u) -> uint32_t {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
        f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
        __half2 h = __float22half2_rn(f);
        return *reinterpret_cast<uint32_t*>(&h);
      };
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[0][ks][0] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r0 * 64 + (col ^ swz_x)));
        a_f[0][ks][1] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r1 * 64 + (col ^ swz_x)));
        a_f[0][ks][2] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r0 * 64 + ((col + 8) ^ swz_x)));
        a_f[0][ks][3] = b2f16(*reinterpret_cast<const uint32_t*>(curA_bf + r1 * 64 + ((col + 8) ^ swz_x)));
      }
    } else {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int col = ks * 16 + tid * 2;
        a_f[0][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + (col ^ swz_x));
        a_f[0][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + (col ^ swz_x));
        a_f[0][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + ((col + 8) ^ swz_x));
        a_f[0][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + ((col + 8) ^ swz_x));
      }
    }

    int wc = warp_id;
    uint4 bv = curB[wc * 32 + lane];
    uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(curS) + wc * 12;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t sc_u32;
      if constexpr (S_6B) {
        sc_u32 = load_s6_word(sp + ((group >> 2) + nt * 2) * 3, group & 3, s_base4);
      } else {
        sc_u32 = sw[nt * 8 + group];
      }
      uint32_t sh01 = cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 & 0xFFFFu);
      uint32_t sh23 = cvt_ue4m3x2_div256_to_f16x2_u32(sc_u32 >> 16);
      uint32_t u0, u1, u2, u3;
      dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 0], sh01, u0, u1, u2, u3);
      mma_f16_m16n8k16(
          acc[0][nt][0][0], acc[0][nt][0][1], acc[0][nt][0][2], acc[0][nt][0][3],
          a_f[0][0][0], a_f[0][0][1], a_f[0][0][2], a_f[0][0][3], u0, u1);
      mma_f16_m16n8k16(
          acc[0][nt][0][0], acc[0][nt][0][1], acc[0][nt][0][2], acc[0][nt][0][3],
          a_f[0][1][0], a_f[0][1][1], a_f[0][1][2], a_f[0][1][3], u2, u3);
      dequant_e2m1x8_div256_to_f16x2(bwords[nt * 2 + 1], sh23, u0, u1, u2, u3);
      mma_f16_m16n8k16(
          acc[0][nt][0][0], acc[0][nt][0][1], acc[0][nt][0][2], acc[0][nt][0][3],
          a_f[0][2][0], a_f[0][2][1], a_f[0][2][2], a_f[0][2][3], u0, u1);
      mma_f16_m16n8k16(
          acc[0][nt][0][0], acc[0][nt][0][1], acc[0][nt][0][2], acc[0][nt][0][3],
          a_f[0][3][0], a_f[0][3][1], a_f[0][3][2], a_f[0][3][3], u2, u3);
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  float* ws_slot = workspace + static_cast<size_t>(slot) * gridDim.x * SPLIT_K * 16 * 64;
  int* locks_slot = locks + static_cast<size_t>(slot) * gridDim.x * 32;
  marlin_epilogue_f4<1, 4, 1, SPLIT_K>(
      acc, nullptr, ws_slot, locks_slot, C_slot, 0, n_tile_idx, k_split_idx, 1, N,
      wp_slot, false, 256.0f, warp_id, lane);
}

cudaError_t marlin_w4a16_moe_decode(
    const __nv_bfloat16* a_bf16,
    const uint4* b_pack_all,
    const uint4* s_pack_all,
    const float* w_pts_all,
    const int32_t* d_expert_ids,
    int top_k,
    size_t b_stride_u4,
    size_t s_stride_u4,
    bool in_batched,
    __nv_bfloat16* out,
    int N,
    int K,
    cudaStream_t stream,
    int s_base,
    int input_div,
    const int32_t* d_cache_slots,
    const int32_t* d_row_ids,
    const int32_t* d_out_slots) {
  if (!a_bf16 || !b_pack_all || !s_pack_all || !d_expert_ids || !out ||
      top_k <= 0 || input_div <= 0 || (N % 64) != 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  MarlinScratch* sc = get_or_init_scratch(dev, stream);
  if (!sc) return cudaErrorMemoryAllocation;

  const uint32_t s_base4 = (s_base >= 0) ? (static_cast<uint32_t>(s_base & 0xFF) * 0x01010101u) : 0u;
  int gn = N / 64;
  int total_tiles = gn * top_k;
  int k_tiles = K >> 6;

  auto dispatch = [&]<bool S6>() -> cudaError_t {
    constexpr int SVC = S6 ? 3 : 4;
    size_t smem = 2ULL * (((16 * 64) / 8) + 4 * 32 + 4 * SVC) * sizeof(uint4);
    if (top_k <= 16 && total_tiles < 128 && k_tiles >= 8 && total_tiles <= 512) {
      ensure_max_smem(marlin_w4a16_moe_decode_kernel<4, true, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_moe_decode_kernel<4, true, S6>, dim3(gn, 4, top_k), dim3(128), smem, stream,
          a_bf16, b_pack_all, s_pack_all, w_pts_all, d_expert_ids,
          b_stride_u4, s_stride_u4, in_batched, sc->workspace, sc->locks, out, N, K, s_base4,
          input_div, d_cache_slots, d_row_ids, d_out_slots);
    }
    if (top_k <= 16 && total_tiles <= 256 && k_tiles >= 4) {
      ensure_max_smem(marlin_w4a16_moe_decode_kernel<2, true, S6>, smem);
      return launch_marlin_kernel(
          marlin_w4a16_moe_decode_kernel<2, true, S6>, dim3(gn, 2, top_k), dim3(128), smem, stream,
          a_bf16, b_pack_all, s_pack_all, w_pts_all, d_expert_ids,
          b_stride_u4, s_stride_u4, in_batched, sc->workspace, sc->locks, out, N, K, s_base4,
          input_div, d_cache_slots, d_row_ids, d_out_slots);
    }
    ensure_max_smem(marlin_w4a16_moe_decode_kernel<1, true, S6>, smem);
    return launch_marlin_kernel(
        marlin_w4a16_moe_decode_kernel<1, true, S6>, dim3(gn, 1, top_k), dim3(128), smem, stream,
        a_bf16, b_pack_all, s_pack_all, w_pts_all, d_expert_ids,
        b_stride_u4, s_stride_u4, in_batched, sc->workspace, sc->locks, out, N, K, s_base4,
        input_div, d_cache_slots, d_row_ids, d_out_slots);
  };
  return (s_base >= 0) ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

}  // namespace smiddy::cuda
