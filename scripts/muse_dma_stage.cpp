// [muse-opt C7] Async Double-Buffered DMA Staging Interposer (libmuse_dma_stage.so)
//
// Zero-link-dependency LD_PRELOAD interposer on the CUDA Driver API that intercepts
// Triton NVFP4 GEMM launches (`cuLaunchKernel`), detects any kernel argument pointing
// to a host-mapped offloaded weight registered by `cuda_weight_cache.cpp`, copies
// the weight bundle ONCE over PCIe Gen5 into a 2 x 192 MiB double-buffered VRAM ring
// on a dedicated non-blocking DMA stream, and swaps the kernel argument pointer to the
// staged GDDR7 address.
//
// With interleaved MLP offloading (e.g. layers.3,7,11,...,47.mlp.) and sequence-learned
// lookahead prefetch (`MUSE_OPT_DMA_STAGE_PREFETCH=1`), bundle[k+1] transfers over PCIe
// simultaneously while on-GPU layers compute between bundle[k] and bundle[k+1].
//
// Env vars:
//   MUSE_OPT_DMA_STAGE=1                enable interposer (default OFF)
//   MUSE_OPT_DMA_STAGE_PREFETCH=1       enable lookahead prefetch on DMA stream (default 1)
//   MUSE_OPT_DMA_STAGE_GRAPH=1          stage inside CUDA Graph capture via fork/join (default 1)
//   MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 enable lookahead prefetch inside CUDA Graph capture (default 1)
//
// Build (inside Docker builder):
//   g++ -O3 -std=c++17 -shared -fPIC scripts/muse_dma_stage.cpp -o libmuse_dma_stage.so -ldl

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using CUresult = int;
using CUdeviceptr = uint64_t;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUgraph = void*;

constexpr CUresult kCudaSuccess = 0;
constexpr CUresult kCudaErrorInvalidValue = 1;
constexpr unsigned int kStreamNonBlocking = 1;
constexpr unsigned int kEventDisableTiming = 2;
constexpr int kCaptureStatusActive = 1;

struct MuseOptHostMappedEntry {
  uint64_t dev_ptr;
  const void* host_ptr;
  size_t nbytes;
  const char* fqn;
};

using FnGetWeights = size_t (*)(const MuseOptHostMappedEntry**);
using FnCuLaunchKernel = CUresult (*)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int,
    CUstream,
    void**,
    void**);
using FnCuStreamEndCapture = CUresult (*)(CUstream, CUgraph*);
using FnCudaStreamBeginCapture = int (*)(CUstream, int);
using FnCudaStreamEndCapture = int (*)(CUstream, CUgraph*);
using FnCuGetProcAddress = CUresult (*)(const char*, void**, int, uint64_t, int*);
using FnCuFuncGetParamInfo = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
using FnCuMemAllocV2 = CUresult (*)(CUdeviceptr*, size_t);
using FnCuStreamCreate = CUresult (*)(CUstream*, unsigned int);
using FnCuEventCreate = CUresult (*)(CUevent*, unsigned int);
using FnCuEventRecord = CUresult (*)(CUevent, CUstream);
using FnCuStreamWaitEvent = CUresult (*)(CUstream, CUevent, unsigned int);
using FnCuMemcpyHtoDAsyncV2 = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
using FnCuStreamIsCapturing = CUresult (*)(CUstream, int*);

constexpr size_t kSlotBytes = 144ULL * 1024ULL * 1024ULL;
constexpr size_t kAlign = 256ULL;
constexpr int kMaxParams = 64;

inline size_t align_up(size_t x) {
  return (x + (kAlign - 1)) & ~(kAlign - 1);
}

struct WeightInfo {
  const void* host_ptr;
  size_t nbytes;
};

struct MatchRef {
  int param_idx;
  uint64_t dev_ptr;
  const void* host_ptr;
  size_t nbytes;
  size_t offset;
};

struct Bundle {
  uint64_t key;
  size_t total_bytes;
  std::vector<MatchRef> items;
};

struct FuncParamInfo {
  size_t num_params = 0;
  std::vector<int> ptr_idxs;
};

struct DmaState {
  std::mutex mu;
  bool env_checked = false;
  bool enabled = false;
  bool prefetch_enabled = true;
  bool graph_enabled = true;
  bool graph_prefetch_enabled = true;
  bool init_attempted = false;
  bool init_ok = false;

  FnCuLaunchKernel real_launch = nullptr;
  FnCuStreamEndCapture real_end_capture = nullptr;
  FnCudaStreamBeginCapture real_cuda_begin_capture = nullptr;
  FnCudaStreamEndCapture real_cuda_end_capture = nullptr;
  FnCuGetProcAddress real_get_proc_v2 = nullptr;
  FnCuFuncGetParamInfo fn_param_info = nullptr;
  FnCuMemAllocV2 fn_mem_alloc = nullptr;
  FnCuStreamCreate fn_stream_create = nullptr;
  FnCuEventCreate fn_event_create = nullptr;
  FnCuEventRecord fn_event_record = nullptr;
  FnCuStreamWaitEvent fn_stream_wait = nullptr;
  FnCuMemcpyHtoDAsyncV2 fn_h2d_async = nullptr;
  FnCuStreamIsCapturing fn_is_capturing = nullptr;
  FnGetWeights fn_get_weights = nullptr;

  CUstream dma_stream = nullptr;
  CUdeviceptr slot_ptr[2] = {0, 0};
  CUevent ready_ev[2] = {nullptr, nullptr};
  CUevent done_ev[2] = {nullptr, nullptr};
  CUevent fork_ev = nullptr;
  CUevent join_ev = nullptr;
  bool slot_busy[2] = {false, false};
  int cur_slot = 0;

  // Capture tracking (ensures dma_stream is ALWAYS joined before cuStreamEndCapture)
  CUstream capture_stream = nullptr;
  bool capture_forked = false;
  std::unordered_set<uint64_t> capture_seen;

  // Registry snapshot
  size_t cached_reg_count = 0;
  std::unordered_map<uint64_t, WeightInfo> weights;

  // Per-CUfunction total param count + 8-byte pointer param indices
  std::unordered_map<CUfunction, FuncParamInfo> ptr_params_cache;

  // Sequence-learned lookahead prefetch table: bundle_key -> next Bundle
  std::unordered_map<uint64_t, Bundle> bundles;
  std::unordered_map<uint64_t, uint64_t> next_bundle;
  uint64_t last_bundle_key = 0;
  uint64_t prefetched_key = 0;
  int prefetched_slot = -1;

  // Counters
  uint64_t launches = 0;
  uint64_t hits = 0;
  uint64_t prefetch_hits = 0;
  uint64_t graph_prefetch_hits = 0;
  uint64_t graph_prefetch_queued = 0;
  uint64_t graph_captures = 0;
  uint64_t graph_skips = 0;
  uint64_t oversized_skips = 0;
  size_t oversized_max_bytes = 0;
  uint64_t bytes_staged = 0;
  uint64_t cap_hits_logged = 0;
  std::unordered_set<std::string> logged_proc_syms;
  bool atexit_registered = false;
  bool stats_dumped = false;
};

DmaState& state() {
  static DmaState s;
  return s;
}

void dump_stats() {
  DmaState& s = state();
  if (!s.enabled || s.stats_dumped) return;
  s.stats_dumped = true;
  std::fprintf(
      stderr,
      "[muse-opt DMA] summary launches=%llu hits=%llu prefetch_hits=%llu "
      "graph_pf_hits=%llu graph_pf_queued=%llu oversized_skips=%llu oversized_max_mb=%.1f "
      "bytes_staged_gb=%.2f graph_captures=%llu graph_skips=%llu\n",
      static_cast<unsigned long long>(s.launches),
      static_cast<unsigned long long>(s.hits),
      static_cast<unsigned long long>(s.prefetch_hits),
      static_cast<unsigned long long>(s.graph_prefetch_hits),
      static_cast<unsigned long long>(s.graph_prefetch_queued),
      static_cast<unsigned long long>(s.oversized_skips),
      static_cast<double>(s.oversized_max_bytes) / (1024.0 * 1024.0),
      static_cast<double>(s.bytes_staged) / 1e9,
      static_cast<unsigned long long>(s.graph_captures),
      static_cast<unsigned long long>(s.graph_skips));
  std::fflush(stderr);
}

void check_env_locked(DmaState& s) {
  if (s.env_checked) return;
  s.env_checked = true;
  const char* en = std::getenv("MUSE_OPT_DMA_STAGE");
  s.enabled = (en != nullptr && en[0] == '1');
  const char* pf = std::getenv("MUSE_OPT_DMA_STAGE_PREFETCH");
  s.prefetch_enabled = !(pf != nullptr && pf[0] == '0');
  const char* gr = std::getenv("MUSE_OPT_DMA_STAGE_GRAPH");
  s.graph_enabled = !(gr != nullptr && gr[0] == '0');
  const char* gpf = std::getenv("MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH");
  s.graph_prefetch_enabled = !(gpf != nullptr && gpf[0] == '0');
  if (s.enabled && !s.atexit_registered) {
    s.atexit_registered = true;
    std::atexit(dump_stats);
    std::fprintf(
        stderr,
        "[muse-opt DMA] enabled (prefetch=%d graph=%d graph_pf=%d slot_mb=%zu x2)\n",
        s.prefetch_enabled ? 1 : 0,
        s.graph_enabled ? 1 : 0,
        s.graph_prefetch_enabled ? 1 : 0,
        kSlotBytes / (1024 * 1024));
    std::fflush(stderr);
  }
}

void ensure_symbols_locked(DmaState& s);

}  // namespace

extern "C" {
CUresult cuLaunchKernel(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    CUstream, void**, void**);
CUresult cuLaunchKernel_ptsz(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    CUstream, void**, void**);
CUresult cuStreamEndCapture(CUstream, CUgraph*);
CUresult cuStreamEndCapture_ptsz(CUstream, CUgraph*);
CUresult cuGetProcAddress_v2(const char*, void**, int, uint64_t, int*);
int cudaStreamBeginCapture(CUstream, int);
int cudaStreamEndCapture(CUstream, CUgraph*);
}

__attribute__((destructor))
static void muse_dma_stage_fini() {
  dump_stats();
}

namespace {

void ensure_symbols_locked(DmaState& s) {
  auto resolve_sym = [](void* handle, const char* name, void* self_fn) -> void* {
    void* p = dlsym(RTLD_NEXT, name);
    if (!p || p == self_fn) {
      p = handle ? dlsym(handle, name) : nullptr;
    }
    return (p == self_fn) ? nullptr : p;
  };
  static void* libcuda = nullptr;
  static void* libcudart = nullptr;
  static bool logged_resolve = false;
  if (!libcuda) {
    libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  if (!libcudart) {
    libcudart = dlopen("libcudart.so.13", RTLD_NOW | RTLD_NOLOAD);
  }
  if (!s.real_launch) {
    s.real_launch = reinterpret_cast<FnCuLaunchKernel>(
        resolve_sym(libcuda, "cuLaunchKernel", reinterpret_cast<void*>(&cuLaunchKernel)));
  }
  if (!s.real_end_capture) {
    s.real_end_capture = reinterpret_cast<FnCuStreamEndCapture>(
        resolve_sym(libcuda, "cuStreamEndCapture", reinterpret_cast<void*>(&cuStreamEndCapture)));
  }
  if (!s.real_get_proc_v2) {
    s.real_get_proc_v2 = reinterpret_cast<FnCuGetProcAddress>(
        resolve_sym(libcuda, "cuGetProcAddress_v2", reinterpret_cast<void*>(&cuGetProcAddress_v2)));
  }
  if (!s.real_cuda_begin_capture) {
    s.real_cuda_begin_capture = reinterpret_cast<FnCudaStreamBeginCapture>(
        resolve_sym(libcudart, "cudaStreamBeginCapture", reinterpret_cast<void*>(&cudaStreamBeginCapture)));
  }
  if (!s.real_cuda_end_capture) {
    s.real_cuda_end_capture = reinterpret_cast<FnCudaStreamEndCapture>(
        resolve_sym(libcudart, "cudaStreamEndCapture", reinterpret_cast<void*>(&cudaStreamEndCapture)));
  }
  if (!logged_resolve) {
    logged_resolve = true;
    std::fprintf(
        stderr,
        "[muse-opt DMA] resolved real cuLaunchKernel=%p endCapture=%p getProcV2=%p cudaBeginCap=%p cudaEndCap=%p\n",
        reinterpret_cast<void*>(s.real_launch),
        reinterpret_cast<void*>(s.real_end_capture),
        reinterpret_cast<void*>(s.real_get_proc_v2),
        reinterpret_cast<void*>(s.real_cuda_begin_capture),
        reinterpret_cast<void*>(s.real_cuda_end_capture));
    std::fflush(stderr);
  }
}

bool ensure_runtime_locked(DmaState& s) {
  if (s.init_attempted) return s.init_ok;
  s.init_attempted = true;

  void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
  if (!libcuda) libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!libcuda) return false;

  s.fn_param_info = reinterpret_cast<FnCuFuncGetParamInfo>(dlsym(libcuda, "cuFuncGetParamInfo"));
  s.fn_mem_alloc = reinterpret_cast<FnCuMemAllocV2>(dlsym(libcuda, "cuMemAlloc_v2"));
  s.fn_stream_create = reinterpret_cast<FnCuStreamCreate>(dlsym(libcuda, "cuStreamCreate"));
  s.fn_event_create = reinterpret_cast<FnCuEventCreate>(dlsym(libcuda, "cuEventCreate"));
  s.fn_event_record = reinterpret_cast<FnCuEventRecord>(dlsym(libcuda, "cuEventRecord"));
  s.fn_stream_wait = reinterpret_cast<FnCuStreamWaitEvent>(dlsym(libcuda, "cuStreamWaitEvent"));
  s.fn_h2d_async = reinterpret_cast<FnCuMemcpyHtoDAsyncV2>(dlsym(libcuda, "cuMemcpyHtoDAsync_v2"));
  s.fn_is_capturing = reinterpret_cast<FnCuStreamIsCapturing>(dlsym(libcuda, "cuStreamIsCapturing"));

  if (!s.fn_param_info || !s.fn_mem_alloc || !s.fn_stream_create ||
      !s.fn_event_create || !s.fn_event_record || !s.fn_stream_wait ||
      !s.fn_h2d_async || !s.fn_is_capturing) {
    std::fprintf(stderr, "[muse-opt DMA] WARNING: missing required libcuda symbol(s); disabling\n");
    return false;
  }

  s.fn_get_weights = reinterpret_cast<FnGetWeights>(dlsym(RTLD_DEFAULT, "muse_opt_dma_get_weights"));
  if (!s.fn_get_weights) {
    std::fprintf(stderr, "[muse-opt DMA] WARNING: muse_opt_dma_get_weights not found; disabling\n");
    return false;
  }

  if (s.fn_stream_create(&s.dma_stream, kStreamNonBlocking) != kCudaSuccess ||
      s.fn_event_create(&s.fork_ev, kEventDisableTiming) != kCudaSuccess ||
      s.fn_event_create(&s.join_ev, kEventDisableTiming) != kCudaSuccess) {
    std::fprintf(stderr, "[muse-opt DMA] WARNING: failed to create DMA stream/events\n");
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    if (s.fn_event_create(&s.ready_ev[i], kEventDisableTiming) != kCudaSuccess ||
        s.fn_event_create(&s.done_ev[i], kEventDisableTiming) != kCudaSuccess) {
      std::fprintf(stderr, "[muse-opt DMA] WARNING: failed to create slot events\n");
      return false;
    }
  }
  s.init_ok = true;
  return true;
}

bool ensure_slots_locked(DmaState& s) {
  if (s.slot_ptr[0] != 0 && s.slot_ptr[1] != 0) return true;
  for (int i = 0; i < 2; ++i) {
    if (s.slot_ptr[i] == 0) {
      if (s.fn_mem_alloc(&s.slot_ptr[i], kSlotBytes) != kCudaSuccess) {
        std::fprintf(
            stderr,
            "[muse-opt DMA] WARNING: failed to allocate staging slot %d (%zu MiB); disabling\n",
            i,
            kSlotBytes / (1024 * 1024));
        s.init_ok = false;
        return false;
      }
    }
  }
  std::fprintf(
      stderr,
      "[muse-opt DMA] allocated 2 x %zu MiB VRAM staging ring\n",
      kSlotBytes / (1024 * 1024));
  std::fflush(stderr);
  return true;
}

void refresh_registry_locked(DmaState& s) {
  if (!s.fn_get_weights) return;
  const MuseOptHostMappedEntry* entries = nullptr;
  const size_t n = s.fn_get_weights(&entries);
  if (n == s.cached_reg_count) return;
  s.weights.clear();
  for (size_t i = 0; i < n; ++i) {
    s.weights[entries[i].dev_ptr] = WeightInfo{entries[i].host_ptr, entries[i].nbytes};
  }
  s.cached_reg_count = n;
  std::fprintf(stderr, "[muse-opt DMA] synced %zu host-mapped weights\n", n);
  std::fflush(stderr);
}

const FuncParamInfo& get_ptr_params_locked(DmaState& s, CUfunction f) {
  auto it = s.ptr_params_cache.find(f);
  if (it != s.ptr_params_cache.end()) return it->second;
  FuncParamInfo info;
  size_t i = 0;
  for (; i < static_cast<size_t>(kMaxParams); ++i) {
    size_t off = 0, sz = 0;
    const CUresult rc = s.fn_param_info(f, i, &off, &sz);
    if (rc == kCudaErrorInvalidValue || rc != kCudaSuccess) break;
    if (sz == sizeof(uint64_t)) {
      info.ptr_idxs.push_back(static_cast<int>(i));
    }
  }
  info.num_params = i;
  return s.ptr_params_cache.emplace(f, std::move(info)).first->second;
}

void copy_bundle_to_slot_locked(DmaState& s, const Bundle& b, int slot) {
  if (s.slot_busy[slot]) {
    s.fn_stream_wait(s.dma_stream, s.done_ev[slot], 0);
  }
  const CUdeviceptr base = s.slot_ptr[slot];
  for (const auto& m : b.items) {
    s.fn_h2d_async(base + m.offset, m.host_ptr, m.nbytes, s.dma_stream);
    s.bytes_staged += m.nbytes;
  }
  s.fn_event_record(s.ready_ev[slot], s.dma_stream);
  s.slot_busy[slot] = true;
}

CUresult intercept_launch(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra);

void reset_capture_state_locked(DmaState& s);
void finish_capture_join_locked(DmaState& s, CUstream hStream, const char* via);
CUresult intercept_end_capture(CUstream hStream, CUgraph* phGraph);

}  // namespace

extern "C" {

__attribute__((visibility("default")))
CUresult cuLaunchKernel(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra) {
  return intercept_launch(
      f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
      sharedMemBytes, hStream, kernelParams, extra);
}

__attribute__((visibility("default")))
CUresult cuLaunchKernel_ptsz(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra) {
  return intercept_launch(
      f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
      sharedMemBytes, hStream, kernelParams, extra);
}

__attribute__((visibility("default")))
CUresult cuStreamEndCapture(CUstream hStream, CUgraph* phGraph) {
  return intercept_end_capture(hStream, phGraph);
}

__attribute__((visibility("default")))
CUresult cuStreamEndCapture_ptsz(CUstream hStream, CUgraph* phGraph) {
  return intercept_end_capture(hStream, phGraph);
}

__attribute__((visibility("default")))
CUresult cuGetProcAddress_v2(
    const char* symbol,
    void** pfn,
    int cudaVersion,
    uint64_t flags,
    int* symbolStatus) {
  DmaState& s = state();
  {
    std::lock_guard<std::mutex> lock(s.mu);
    check_env_locked(s);
    ensure_symbols_locked(s);
    if (s.enabled && symbol && s.logged_proc_syms.size() < 20 &&
        (std::strstr(symbol, "LaunchKernel") != nullptr ||
         std::strstr(symbol, "EndCapture") != nullptr)) {
      if (s.logged_proc_syms.emplace(symbol).second) {
        std::fprintf(stderr, "[muse-opt DMA] procaddr sym=%s cudaVer=%d flags=%llu\n",
                     symbol, cudaVersion, static_cast<unsigned long long>(flags));
        std::fflush(stderr);
      }
    }
  }
  if (!s.real_get_proc_v2) return kCudaErrorInvalidValue;
  const CUresult rc = s.real_get_proc_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
  if (rc == kCudaSuccess && symbol && pfn && *pfn && s.enabled) {
    if (std::strcmp(symbol, "cuLaunchKernel") == 0) {
      *pfn = reinterpret_cast<void*>(&cuLaunchKernel);
    } else if (std::strcmp(symbol, "cuLaunchKernel_ptsz") == 0) {
      *pfn = reinterpret_cast<void*>(&cuLaunchKernel_ptsz);
    } else if (std::strcmp(symbol, "cuStreamEndCapture") == 0) {
      *pfn = reinterpret_cast<void*>(&cuStreamEndCapture);
    } else if (std::strcmp(symbol, "cuStreamEndCapture_ptsz") == 0) {
      *pfn = reinterpret_cast<void*>(&cuStreamEndCapture_ptsz);
    }
  }
  return rc;
}

__attribute__((visibility("default")))
int cudaStreamBeginCapture(CUstream stream, int mode) {
  DmaState& s = state();
  FnCudaStreamBeginCapture real_fn = nullptr;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    check_env_locked(s);
    ensure_symbols_locked(s);
    real_fn = s.real_cuda_begin_capture;
    if (s.enabled && s.capture_forked) {
      reset_capture_state_locked(s);
    }
  }
  return real_fn ? real_fn(stream, mode) : kCudaErrorInvalidValue;
}

__attribute__((visibility("default")))
int cudaStreamEndCapture(CUstream stream, CUgraph* pGraph) {
  DmaState& s = state();
  FnCudaStreamEndCapture real_fn = nullptr;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    check_env_locked(s);
    ensure_symbols_locked(s);
    real_fn = s.real_cuda_end_capture;
    if (s.enabled && s.init_ok && s.capture_forked) {
      finish_capture_join_locked(s, stream, "cudart");
    }
  }
  return real_fn ? real_fn(stream, pGraph) : kCudaErrorInvalidValue;
}

}  // extern "C"

namespace {

void reset_capture_state_locked(DmaState& s) {
  s.capture_forked = false;
  s.capture_stream = nullptr;
  s.capture_seen.clear();
  s.slot_busy[0] = false;
  s.slot_busy[1] = false;
  s.prefetched_key = 0;
  s.prefetched_slot = -1;
}

void finish_capture_join_locked(DmaState& s, CUstream hStream, const char* via) {
  if (!(s.enabled && s.init_ok && s.capture_forked)) return;
  CUstream target = hStream ? hStream : s.capture_stream;
  s.fn_event_record(s.join_ev, s.dma_stream);
  s.fn_stream_wait(target, s.join_ev, 0);
  const size_t seen_n = s.capture_seen.size();
  reset_capture_state_locked(s);
  ++s.graph_captures;
  if (s.graph_captures <= 6) {
    std::fprintf(
        stderr,
        "[muse-opt DMA] graph capture #%llu done via=%s (bundles=%zu graph_pf_hits=%llu graph_pf_queued=%llu)\n",
        static_cast<unsigned long long>(s.graph_captures),
        via,
        seen_n,
        static_cast<unsigned long long>(s.graph_prefetch_hits),
        static_cast<unsigned long long>(s.graph_prefetch_queued));
    std::fflush(stderr);
  }
}

CUresult intercept_end_capture(CUstream hStream, CUgraph* phGraph) {
  DmaState& s = state();
  FnCuStreamEndCapture real_end = nullptr;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    ensure_symbols_locked(s);
    real_end = s.real_end_capture;
    if (s.enabled && s.init_ok && s.capture_forked && s.capture_stream == hStream) {
      finish_capture_join_locked(s, hStream, "cu");
    }
  }
  return real_end ? real_end(hStream, phGraph) : kCudaErrorInvalidValue;
}

CUresult intercept_launch(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra) {
  DmaState& s = state();
  FnCuLaunchKernel real_fn = nullptr;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    check_env_locked(s);
    ensure_symbols_locked(s);
    real_fn = s.real_launch;
    if (!real_fn) {
      std::fprintf(stderr, "[muse-opt DMA] ERROR: real cuLaunchKernel is NULL\n");
      std::fflush(stderr);
      return kCudaErrorInvalidValue;
    }
    if (!s.enabled || !kernelParams) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }
    ++s.launches;
    if (!ensure_runtime_locked(s)) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }
    refresh_registry_locked(s);
    if (s.weights.empty()) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    const auto& pinfo = get_ptr_params_locked(s, f);
    Bundle bundle;
    bundle.key = 0;
    bundle.total_bytes = 0;
    for (int pi : pinfo.ptr_idxs) {
      if (!kernelParams[pi]) continue;
      uint64_t val = 0;
      std::memcpy(&val, kernelParams[pi], sizeof(val));
      auto wit = s.weights.find(val);
      if (wit != s.weights.end()) {
        if (bundle.items.empty()) bundle.key = val;
        const size_t off = align_up(bundle.total_bytes);
        bundle.items.push_back(MatchRef{pi, val, wit->second.host_ptr, wit->second.nbytes, off});
        bundle.total_bytes = off + wit->second.nbytes;
      }
    }

    if (bundle.items.empty()) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }
    if (bundle.total_bytes > kSlotBytes) {
      ++s.oversized_skips;
      if (bundle.total_bytes > s.oversized_max_bytes) {
        s.oversized_max_bytes = bundle.total_bytes;
      }
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    // Check CUDA Graph capture status
    int cap_status = 0;
    s.fn_is_capturing(hStream, &cap_status);
    const bool capturing = (cap_status == kCaptureStatusActive);
    if (capturing && !s.graph_enabled) {
      ++s.graph_skips;
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    // Never call cuMemAlloc during graph capture — lazily allocate before capture only.
    if (capturing && (s.slot_ptr[0] == 0 || s.slot_ptr[1] == 0)) {
      ++s.graph_skips;
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }
    if (!ensure_slots_locked(s)) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    if (!capturing && s.capture_forked) {
      reset_capture_state_locked(s);
    }
    if (capturing && !s.capture_forked) {
      s.fn_event_record(s.fork_ev, hStream);
      s.fn_stream_wait(s.dma_stream, s.fork_ev, 0);
      s.capture_stream = hStream;
      s.capture_forked = true;
      s.capture_seen.clear();
      s.slot_busy[0] = false;
      s.slot_busy[1] = false;
      s.prefetched_key = 0;
      s.prefetched_slot = -1;
    }
    if (capturing) {
      s.capture_seen.insert(bundle.key);
    }

    // Record deterministic bundle sequence for lookahead prefetching
    if (s.last_bundle_key != 0 && s.last_bundle_key != bundle.key) {
      s.next_bundle[s.last_bundle_key] = bundle.key;
    }
    s.bundles[bundle.key] = bundle;
    s.last_bundle_key = bundle.key;

    const bool allow_pf = s.prefetch_enabled && (!capturing || s.graph_prefetch_enabled);
    int use_slot = s.cur_slot;
    bool hit_prefetch = false;
    if (allow_pf && s.prefetched_key == bundle.key && s.prefetched_slot >= 0) {
      use_slot = s.prefetched_slot;
      hit_prefetch = true;
      ++s.prefetch_hits;
      if (capturing) ++s.graph_prefetch_hits;
    } else {
      copy_bundle_to_slot_locked(s, bundle, use_slot);
    }
    s.prefetched_key = 0;
    s.prefetched_slot = -1;

    // Wait on ready_ev[use_slot] before launching kernel on hStream
    s.fn_stream_wait(hStream, s.ready_ev[use_slot], 0);

    // Build patched parameter table on stack (preserve ALL num_params incl. trailing scalars!)
    size_t max_pi = 0;
    for (const auto& m : bundle.items) {
      if (static_cast<size_t>(m.param_idx) > max_pi) max_pi = static_cast<size_t>(m.param_idx);
    }
    void* patched_params[kMaxParams];
    CUdeviceptr staged_ptrs[16];
    const size_t n_copy = std::max(max_pi + 1, pinfo.num_params);
    if (n_copy > kMaxParams || bundle.items.size() > 16) {
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }
    for (size_t i = 0; i < n_copy; ++i) {
      patched_params[i] = kernelParams[i];
    }
    const CUdeviceptr base = s.slot_ptr[use_slot];
    for (size_t j = 0; j < bundle.items.size(); ++j) {
      staged_ptrs[j] = base + bundle.items[j].offset;
      patched_params[bundle.items[j].param_idx] = &staged_ptrs[j];
    }

    const CUresult launch_rc = real_fn(
        f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, hStream, patched_params, extra);

    s.fn_event_record(s.done_ev[use_slot], hStream);
    s.cur_slot = 1 - use_slot;
    ++s.hits;

    if (s.hits <= 3 || (capturing && s.cap_hits_logged < 3)) {
      if (capturing) ++s.cap_hits_logged;
      std::fprintf(
          stderr,
          "[muse-opt DMA] hit #%llu key=0x%llx items=%zu bytes=%.2f MiB slot=%d cap=%d pf=%d\n",
          static_cast<unsigned long long>(s.hits),
          static_cast<unsigned long long>(bundle.key),
          bundle.items.size(),
          static_cast<double>(bundle.total_bytes) / (1024.0 * 1024.0),
          use_slot,
          capturing ? 1 : 0,
          hit_prefetch ? 1 : 0);
      std::fflush(stderr);
    }

    // Schedule lookahead prefetch of next predicted bundle into alternate slot
    if (allow_pf) {
      auto nit = s.next_bundle.find(bundle.key);
      if (nit != s.next_bundle.end()) {
        const uint64_t next_key = nit->second;
        const bool skip_wrap = capturing && (s.capture_seen.find(next_key) != s.capture_seen.end());
        if (!skip_wrap) {
          auto bit = s.bundles.find(next_key);
          if (bit != s.bundles.end() && bit->second.total_bytes <= kSlotBytes) {
            const int pf_slot = s.cur_slot;
            copy_bundle_to_slot_locked(s, bit->second, pf_slot);
            s.prefetched_key = bit->first;
            s.prefetched_slot = pf_slot;
            if (capturing) ++s.graph_prefetch_queued;
          }
        }
      }
    }

    return launch_rc;
  }
}

}  // namespace
