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
//   MUSE_OPT_DMA_STAGE_EARLY_FORK=1     fork dma_stream & prefetch bundle #0 at graph start (default 1)
//   MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=0 start bundle #0 H2D DMA during DFlash draft() (default 0)
//   MUSE_OPT_DMA_STAGE_SLOT_MB=144      uniform staging slot size in MiB, clamped [32, 256] (default 144)
//   MUSE_OPT_DMA_STAGE_SLOT_MBS=144,72  asymmetric per-slot MiB list (overrides SLOT_MB & RING_SLOTS)
//   MUSE_OPT_DMA_STAGE_RING_SLOTS=2     number of staging ring slots: 2 or 3 (default 2)
//   MUSE_OPT_DMA_STAGE_PROFILE=0        print CUDA event H2D timing summary on exit (default 0)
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

constexpr size_t kDefaultSlotBytes = 144ULL * 1024ULL * 1024ULL;
constexpr int kMaxRingSlots = 3;
constexpr size_t kAlign = 256ULL;
constexpr int kMaxParams = 64;

inline size_t align_up(size_t x) {
  return (x + (kAlign - 1)) & ~(kAlign - 1);
}

struct PrefetchEntry {
  uint64_t key = 0;
  int slot = -1;
};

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
  bool early_fork_enabled = true;
  bool draft_prefetch_enabled = false;
  bool in_tree_verify = false;
  bool draft_tree_captured = false;
  bool pre_armed = false;
  uint64_t draft_first_bundle_key = 0;
  uint64_t capture_preloaded_key = 0;
  int capture_preloaded_slot = -1;
  size_t slot_bytes[kMaxRingSlots] = {kDefaultSlotBytes, kDefaultSlotBytes, kDefaultSlotBytes};
  size_t max_slot_bytes = kDefaultSlotBytes;
  int ring_slots = 2;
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
  CUdeviceptr slot_ptr[kMaxRingSlots] = {0, 0, 0};
  CUevent ready_ev[kMaxRingSlots] = {nullptr, nullptr, nullptr};
  CUevent done_ev[kMaxRingSlots] = {nullptr, nullptr, nullptr};
  CUevent fork_ev = nullptr;
  CUevent join_ev = nullptr;
  CUevent pre_fork_ev = nullptr;
  CUevent pre_ready_ev = nullptr;
  bool slot_busy[kMaxRingSlots] = {false, false, false};
  int cur_slot = 0;

  // Capture tracking (ensures dma_stream is ALWAYS joined before cuStreamEndCapture)
  CUstream capture_stream = nullptr;
  bool capture_forked = false;
  bool capture_saw_kernel = false;
  bool capture_recorded_first = false;
  CUfunction capture_entry_fn = nullptr;
  std::unordered_map<CUfunction, uint64_t> cap_entry_bundle;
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
  PrefetchEntry pf_queue[4];
  int pf_head = 0;
  int pf_tail = 0;
  int pf_count = 0;

  // Counters
  uint64_t launches = 0;
  uint64_t hits = 0;
  uint64_t prefetch_hits = 0;
  uint64_t graph_prefetch_hits = 0;
  uint64_t graph_prefetch_queued = 0;
  uint64_t early_forks = 0;
  uint64_t draft_prefetches = 0;
  uint64_t draft_prefetch_hits = 0;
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
      "graph_pf_hits=%llu graph_pf_queued=%llu early_forks=%llu draft_pf=%llu draft_pf_hits=%llu oversized_skips=%llu oversized_max_mb=%.1f "
      "bytes_staged_gb=%.2f graph_captures=%llu graph_skips=%llu\n",
      static_cast<unsigned long long>(s.launches),
      static_cast<unsigned long long>(s.hits),
      static_cast<unsigned long long>(s.prefetch_hits),
      static_cast<unsigned long long>(s.graph_prefetch_hits),
      static_cast<unsigned long long>(s.graph_prefetch_queued),
      static_cast<unsigned long long>(s.early_forks),
      static_cast<unsigned long long>(s.draft_prefetches),
      static_cast<unsigned long long>(s.draft_prefetch_hits),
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
  const char* ef = std::getenv("MUSE_OPT_DMA_STAGE_EARLY_FORK");
  s.early_fork_enabled = !(ef != nullptr && ef[0] == '0');
  const char* dpf = std::getenv("MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH");
  s.draft_prefetch_enabled = (dpf != nullptr && dpf[0] == '1');
  if (const char* smb = std::getenv("MUSE_OPT_DMA_STAGE_SLOT_MB")) {
    const long long v = std::strtoll(smb, nullptr, 10);
    if (v >= 32 && v <= 256) {
      const size_t b = static_cast<size_t>(v) * 1024ULL * 1024ULL;
      for (int i = 0; i < kMaxRingSlots; ++i) s.slot_bytes[i] = b;
      s.max_slot_bytes = b;
    }
  }
  if (const char* rs = std::getenv("MUSE_OPT_DMA_STAGE_RING_SLOTS")) {
    const long long v = std::strtoll(rs, nullptr, 10);
    if (v >= 2 && v <= kMaxRingSlots) {
      s.ring_slots = static_cast<int>(v);
    }
  }
  if (const char* smbs = std::getenv("MUSE_OPT_DMA_STAGE_SLOT_MBS")) {
    if (smbs[0] != '\0') {
      int n = 0;
      size_t mx = 0;
      const char* p = smbs;
      while (*p != '\0' && n < kMaxRingSlots) {
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) break;
        if (v >= 32 && v <= 256) {
          const size_t b = static_cast<size_t>(v) * 1024ULL * 1024ULL;
          s.slot_bytes[n++] = b;
          if (b > mx) mx = b;
        }
        p = end;
        while (*p == ',' || *p == ' ') ++p;
      }
      if (n >= 2) {
        s.ring_slots = n;
        s.max_slot_bytes = mx;
      }
    }
  }
  if (s.enabled && !s.atexit_registered) {
    s.atexit_registered = true;
    std::atexit(dump_stats);
    std::fprintf(
        stderr,
        "[muse-opt DMA] enabled (prefetch=%d graph=%d graph_pf=%d early_fork=%d draft_pf=%d slots_mb=[%zu,%zu,%zu] n=%d)\n",
        s.prefetch_enabled ? 1 : 0,
        s.graph_enabled ? 1 : 0,
        s.graph_prefetch_enabled ? 1 : 0,
        s.early_fork_enabled ? 1 : 0,
        s.draft_prefetch_enabled ? 1 : 0,
        s.slot_bytes[0] / (1024 * 1024),
        s.ring_slots > 1 ? s.slot_bytes[1] / (1024 * 1024) : 0,
        s.ring_slots > 2 ? s.slot_bytes[2] / (1024 * 1024) : 0,
        s.ring_slots);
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
      s.fn_event_create(&s.join_ev, kEventDisableTiming) != kCudaSuccess ||
      s.fn_event_create(&s.pre_fork_ev, kEventDisableTiming) != kCudaSuccess ||
      s.fn_event_create(&s.pre_ready_ev, kEventDisableTiming) != kCudaSuccess) {
    std::fprintf(stderr, "[muse-opt DMA] WARNING: failed to create DMA stream/events\n");
    return false;
  }
  for (int i = 0; i < s.ring_slots; ++i) {
    if (s.fn_event_create(&s.ready_ev[i], kEventDisableTiming) != kCudaSuccess ||
        s.fn_event_create(&s.done_ev[i], kEventDisableTiming) != kCudaSuccess) {
      std::fprintf(stderr, "[muse-opt DMA] WARNING: failed to create slot events\n");
      return false;
    }
  }
  s.init_ok = true;
  return true;
}

bool slots_ready_locked(const DmaState& s) {
  for (int i = 0; i < s.ring_slots; ++i) {
    if (s.slot_ptr[i] == 0) return false;
  }
  return true;
}

bool ensure_slots_locked(DmaState& s) {
  if (slots_ready_locked(s)) return true;
  size_t total_ring_mb = 0;
  for (int i = 0; i < s.ring_slots; ++i) {
    if (s.slot_ptr[i] == 0) {
      if (s.fn_mem_alloc(&s.slot_ptr[i], s.slot_bytes[i]) != kCudaSuccess) {
        std::fprintf(
            stderr,
            "[muse-opt DMA] WARNING: failed to allocate staging slot %d (%zu MiB); disabling\n",
            i,
            s.slot_bytes[i] / (1024 * 1024));
        s.init_ok = false;
        return false;
      }
    }
    total_ring_mb += s.slot_bytes[i] / (1024 * 1024);
  }
  std::fprintf(
      stderr,
      "[muse-opt DMA] allocated %d-slot VRAM staging ring (total=%zu MiB)\n",
      s.ring_slots,
      total_ring_mb);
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
  if (slot == 0) s.pre_armed = false;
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

void copy_bundle_to_slot_locked(DmaState& s, const Bundle& b, int slot);

void enqueue_pre_bundle0_locked(DmaState& s, CUstream compute_stream, const Bundle& b) {
  s.fn_event_record(s.pre_fork_ev, compute_stream);
  s.fn_stream_wait(s.dma_stream, s.pre_fork_ev, 0);
  const CUdeviceptr base = s.slot_ptr[0];
  for (const auto& m : b.items) {
    s.fn_h2d_async(base + m.offset, m.host_ptr, m.nbytes, s.dma_stream);
    s.bytes_staged += m.nbytes;
  }
  s.fn_event_record(s.pre_ready_ev, s.dma_stream);
  s.pre_armed = true;
}

extern "C" {

// [muse-opt C16] Draft-overlapped early DMA prefetch hooks (dlsym'd by worker).
__attribute__((visibility("default")))
void muse_opt_dma_prefetch_first(void* compute_stream) {
  DmaState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  check_env_locked(s);
  if (!s.enabled || !s.draft_prefetch_enabled || !s.init_ok ||
      !slots_ready_locked(s) || !s.draft_tree_captured ||
      s.draft_first_bundle_key == 0 || s.in_tree_verify || s.pre_armed) {
    return;
  }
  int cap_status = 0;
  s.fn_is_capturing(compute_stream, &cap_status);
  if (cap_status == kCaptureStatusActive) {
    return;
  }
  const auto bit = s.bundles.find(s.draft_first_bundle_key);
  if (bit == s.bundles.end() || bit->second.total_bytes > s.slot_bytes[0]) {
    return;
  }
  enqueue_pre_bundle0_locked(s, compute_stream, bit->second);
  ++s.draft_prefetches;
}

__attribute__((visibility("default")))
void muse_opt_dma_begin_tree_verify(void* compute_stream) {
  DmaState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  check_env_locked(s);
  s.in_tree_verify = true;
  if (!s.enabled || !s.draft_prefetch_enabled || !s.init_ok ||
      !slots_ready_locked(s) || !s.draft_tree_captured ||
      s.draft_first_bundle_key == 0) {
    return;
  }
  int cap_status = 0;
  s.fn_is_capturing(compute_stream, &cap_status);
  if (cap_status == kCaptureStatusActive) {
    return;
  }
  const auto bit = s.bundles.find(s.draft_first_bundle_key);
  if (bit == s.bundles.end() || bit->second.total_bytes > s.slot_bytes[0]) {
    return;
  }
  if (!s.pre_armed) {
    enqueue_pre_bundle0_locked(s, compute_stream, bit->second);
  }
  s.fn_stream_wait(compute_stream, s.pre_ready_ev, 0);
  s.pre_armed = false;
  ++s.draft_prefetch_hits;
}

__attribute__((visibility("default")))
void muse_opt_dma_end_tree_verify() {
  DmaState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.in_tree_verify = false;
}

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

void clear_prefetch_queue_locked(DmaState& s) {
  s.pf_head = 0;
  s.pf_tail = 0;
  s.pf_count = 0;
}

bool key_in_prefetch_queue_locked(const DmaState& s, uint64_t key) {
  for (int i = 0; i < s.pf_count; ++i) {
    if (s.pf_queue[(s.pf_head + i) & 3].key == key) return true;
  }
  return false;
}

int find_fitting_slot_locked(const DmaState& s, size_t nbytes, int start_slot, int avoid_slot) {
  for (int i = 0; i < s.ring_slots; ++i) {
    const int sl = (start_slot + i) % s.ring_slots;
    if (sl == avoid_slot) continue;
    if (s.slot_bytes[sl] >= nbytes) return sl;
  }
  return -1;
}

void fill_prefetch_queue_locked(DmaState& s, uint64_t anchor_key, int anchor_slot, bool capturing) {
  const int max_pf = s.ring_slots - 1;
  uint64_t prev_key = (s.pf_count > 0)
      ? s.pf_queue[(s.pf_tail + 3) & 3].key
      : anchor_key;
  int prev_slot = (s.pf_count > 0)
      ? s.pf_queue[(s.pf_tail + 3) & 3].slot
      : anchor_slot;
  while (s.pf_count < max_pf) {
    auto nit = s.next_bundle.find(prev_key);
    if (nit == s.next_bundle.end()) break;
    const uint64_t next_key = nit->second;
    if (next_key == 0) break;
    if (capturing &&
        (s.capture_seen.find(next_key) != s.capture_seen.end() ||
         key_in_prefetch_queue_locked(s, next_key))) {
      break;
    }
    if (!capturing && key_in_prefetch_queue_locked(s, next_key)) {
      break;
    }
    auto bit = s.bundles.find(next_key);
    if (bit == s.bundles.end() || bit->second.total_bytes > s.max_slot_bytes) break;
    int pf_slot = find_fitting_slot_locked(s, bit->second.total_bytes, (prev_slot + 1) % s.ring_slots, anchor_slot);
    if (pf_slot < 0) break;
    bool slot_taken = false;
    for (int qi = 0; qi < s.pf_count; ++qi) {
      if (s.pf_queue[(s.pf_head + qi) & 3].slot == pf_slot) {
        slot_taken = true;
        break;
      }
    }
    if (slot_taken) break;
    copy_bundle_to_slot_locked(s, bit->second, pf_slot);
    s.pf_queue[s.pf_tail] = PrefetchEntry{bit->first, pf_slot};
    s.pf_tail = (s.pf_tail + 1) & 3;
    ++s.pf_count;
    if (capturing) ++s.graph_prefetch_queued;
    prev_key = next_key;
    prev_slot = pf_slot;
  }
}

void reset_capture_state_locked(DmaState& s) {
  s.capture_forked = false;
  s.capture_saw_kernel = false;
  s.capture_recorded_first = false;
  s.capture_entry_fn = nullptr;
  s.capture_stream = nullptr;
  s.capture_preloaded_key = 0;
  s.capture_preloaded_slot = -1;
  s.capture_seen.clear();
  for (int i = 0; i < kMaxRingSlots; ++i) s.slot_busy[i] = false;
  s.cur_slot = 0;
  clear_prefetch_queue_locked(s);
}

void finish_capture_join_locked(DmaState& s, CUstream hStream, const char* via) {
  if (!(s.enabled && s.init_ok && s.capture_forked)) {
    s.capture_saw_kernel = false;
    s.capture_recorded_first = false;
    s.capture_entry_fn = nullptr;
    return;
  }
  CUstream target = hStream ? hStream : s.capture_stream;
  s.fn_event_record(s.join_ev, s.dma_stream);
  s.fn_stream_wait(target, s.join_ev, 0);
  const size_t seen_n = s.capture_seen.size();
  if (s.in_tree_verify && s.draft_prefetch_enabled &&
      s.draft_first_bundle_key != 0 && seen_n > 0) {
    s.draft_tree_captured = true;
    std::fprintf(
        stderr,
        "[muse-opt DMA] armed draft_prefetch for tree_verify bundle_0=0x%llx (bundles=%zu)\n",
        static_cast<unsigned long long>(s.draft_first_bundle_key),
        seen_n);
    std::fflush(stderr);
  }
  reset_capture_state_locked(s);
  ++s.graph_captures;
  if (s.graph_captures <= 6) {
    std::fprintf(
        stderr,
        "[muse-opt DMA] graph capture #%llu done via=%s (bundles=%zu graph_pf_hits=%llu graph_pf_queued=%llu early_forks=%llu)\n",
        static_cast<unsigned long long>(s.graph_captures),
        via,
        seen_n,
        static_cast<unsigned long long>(s.graph_prefetch_hits),
        static_cast<unsigned long long>(s.graph_prefetch_queued),
        static_cast<unsigned long long>(s.early_forks));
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

    // Check CUDA Graph capture status early so we can fork & prefetch bundle #0
    // on the very first kernel of a known graph capture (overlapping layers 0..k!).
    int cap_status = 0;
    s.fn_is_capturing(hStream, &cap_status);
    const bool capturing = (cap_status == kCaptureStatusActive);
    if (!capturing && (s.capture_forked || s.capture_saw_kernel)) {
      reset_capture_state_locked(s);
    }
    if (capturing && s.graph_enabled && !s.capture_saw_kernel) {
      s.capture_saw_kernel = true;
      s.capture_entry_fn = f;
      s.capture_recorded_first = false;
      // [muse-opt C16] During tree_verify capture, assume bundle_0 is preloaded into slot 0
      // before graph replay (by muse_opt_dma_prefetch_first/begin_tree_verify) and start
      // prefetching bundle_1 into slot 1 immediately at graph start!
      if (!s.capture_forked && s.in_tree_verify && s.draft_prefetch_enabled &&
          s.prefetch_enabled && s.graph_prefetch_enabled &&
          s.draft_first_bundle_key != 0 && slots_ready_locked(s)) {
        auto bit = s.bundles.find(s.draft_first_bundle_key);
        if (bit != s.bundles.end() && bit->second.total_bytes <= s.slot_bytes[0]) {
          s.fn_event_record(s.fork_ev, hStream);
          s.fn_stream_wait(s.dma_stream, s.fork_ev, 0);
          s.capture_stream = hStream;
          s.capture_forked = true;
          s.capture_seen.clear();
          for (int i = 0; i < kMaxRingSlots; ++i) s.slot_busy[i] = false;
          s.slot_busy[0] = true;
          clear_prefetch_queue_locked(s);
          s.capture_preloaded_key = s.draft_first_bundle_key;
          s.capture_preloaded_slot = 0;
          s.cur_slot = 1 % s.ring_slots;
          fill_prefetch_queue_locked(s, s.draft_first_bundle_key, 0, true);
        }
      }
      if (!s.capture_forked && s.early_fork_enabled && s.prefetch_enabled &&
          s.graph_prefetch_enabled && slots_ready_locked(s)) {
        auto eit = s.cap_entry_bundle.find(f);
        if (eit != s.cap_entry_bundle.end()) {
          auto bit = s.bundles.find(eit->second);
          if (bit != s.bundles.end() && bit->second.total_bytes <= s.max_slot_bytes) {
            const int ef_slot = find_fitting_slot_locked(s, bit->second.total_bytes, 0, -1);
            if (ef_slot >= 0) {
              s.fn_event_record(s.fork_ev, hStream);
              s.fn_stream_wait(s.dma_stream, s.fork_ev, 0);
              s.capture_stream = hStream;
              s.capture_forked = true;
              s.capture_seen.clear();
              for (int i = 0; i < kMaxRingSlots; ++i) s.slot_busy[i] = false;
              clear_prefetch_queue_locked(s);
              copy_bundle_to_slot_locked(s, bit->second, ef_slot);
              s.pf_queue[s.pf_tail] = PrefetchEntry{bit->first, ef_slot};
              s.pf_tail = (s.pf_tail + 1) & 3;
              ++s.pf_count;
              s.cur_slot = (ef_slot + 1) % s.ring_slots;
              ++s.graph_prefetch_queued;
              ++s.early_forks;
              if (s.ring_slots > 2) {
                fill_prefetch_queue_locked(s, bit->first, ef_slot, true);
              }
            }
          }
        }
      }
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
    if (bundle.total_bytes > s.max_slot_bytes) {
      ++s.oversized_skips;
      if (bundle.total_bytes > s.oversized_max_bytes) {
        s.oversized_max_bytes = bundle.total_bytes;
      }
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    if (capturing && !s.graph_enabled) {
      ++s.graph_skips;
      return real_fn(
          f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
          sharedMemBytes, hStream, kernelParams, extra);
    }

    // Never call cuMemAlloc during graph capture — lazily allocate before capture only.
    if (capturing && !slots_ready_locked(s)) {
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

    if (capturing && !s.capture_forked) {
      s.fn_event_record(s.fork_ev, hStream);
      s.fn_stream_wait(s.dma_stream, s.fork_ev, 0);
      s.capture_stream = hStream;
      s.capture_forked = true;
      s.capture_seen.clear();
      for (int i = 0; i < kMaxRingSlots; ++i) s.slot_busy[i] = false;
      s.cur_slot = 0;
      clear_prefetch_queue_locked(s);
    }
    if (capturing) {
      if (!s.capture_recorded_first && s.capture_entry_fn != nullptr) {
        s.cap_entry_bundle[s.capture_entry_fn] = bundle.key;
        s.capture_recorded_first = true;
      }
      s.capture_seen.insert(bundle.key);
    }

    // Record deterministic bundle sequence for lookahead prefetching
    if (!capturing && s.in_tree_verify && s.draft_prefetch_enabled &&
        s.draft_first_bundle_key == 0 && bundle.total_bytes <= s.slot_bytes[0]) {
      s.draft_first_bundle_key = bundle.key;
    }
    if (s.last_bundle_key != 0 && s.last_bundle_key != bundle.key) {
      s.next_bundle[s.last_bundle_key] = bundle.key;
    }
    s.bundles[bundle.key] = bundle;
    s.last_bundle_key = bundle.key;

    const bool allow_pf = s.prefetch_enabled && (!capturing || s.graph_prefetch_enabled);
    int use_slot = s.cur_slot;
    bool hit_prefetch = false;
    bool skip_ready_wait = false;
    if (capturing && s.capture_preloaded_key != 0 &&
        bundle.key == s.capture_preloaded_key && s.capture_preloaded_slot >= 0) {
      use_slot = s.capture_preloaded_slot;
      s.capture_preloaded_key = 0;
      s.capture_preloaded_slot = -1;
      hit_prefetch = true;
      skip_ready_wait = true;
      ++s.prefetch_hits;
      ++s.graph_prefetch_hits;
    } else if (allow_pf && s.pf_count > 0 && s.pf_queue[s.pf_head].key == bundle.key) {
      use_slot = s.pf_queue[s.pf_head].slot;
      s.pf_head = (s.pf_head + 1) & 3;
      --s.pf_count;
      hit_prefetch = true;
      ++s.prefetch_hits;
      if (capturing) ++s.graph_prefetch_hits;
    } else {
      // Stale prefetch queue — discard logical queue cleanly and stage into a fitting slot
      clear_prefetch_queue_locked(s);
      use_slot = find_fitting_slot_locked(s, bundle.total_bytes, s.cur_slot, -1);
      if (use_slot < 0) {
        return real_fn(
            f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
            sharedMemBytes, hStream, kernelParams, extra);
      }
      copy_bundle_to_slot_locked(s, bundle, use_slot);
    }
    s.cur_slot = (use_slot + 1) % s.ring_slots;

    // Wait on ready_ev[use_slot] before launching kernel on hStream
    // (unless preloaded outside graph via muse_opt_dma_begin_tree_verify).
    if (!skip_ready_wait) {
      s.fn_stream_wait(hStream, s.ready_ev[use_slot], 0);
    }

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

    // Schedule lookahead prefetch up to (ring_slots - 1) bundles ahead
    if (allow_pf) {
      fill_prefetch_queue_locked(s, bundle.key, use_slot, capturing);
    }

    return launch_rc;
  }
}

}  // namespace
