#!/usr/bin/env python3
"""Phase 2C runtime patcher (workers/c16):
Extends `scripts/patch_executorch_c15.py` with three orthogonal, zero-re-export
Blackwell / consumer-GPU optimizations (all default OFF):

  1. **Anchor-Pinned KV Tiering** (`backends/cuda/runtime/cuda_kv_pool.cpp` +
     `cuda_kv_cache.cpp` UVA-safe `cudaMemcpyDefault` in `compact_tree_slots`):
     - `MUSE_OPT_KV_HOST_LAYERS`: comma-separated global layer indices to place
       in Host-preferred managed memory (`cudaMemAdviseSetPreferredLocation=Host`,
       `cudaMemAdviseSetAccessedBy=GPU`) once logical rows >= min_rows.
       For TidalDecode-3L: `"7,11,15,23,27,31,39,43,47,51"` (77% of KV bytes!).
     - `MUSE_OPT_KV_HOST_MIN_ROWS`: threshold in logical rows (default `65536`).
     - `MUSE_OPT_KV_ANCHOR_LAYERS`: anchor layers allocated FIRST in VRAM during
       `grow()` (default `"3,19,35"` when `MUSE_OPT_KV_HOST_LAYERS` is set).
  2. **Hybrid SAM-inside-Tree** (`cuda_dflash_executor.{h,cpp}`):
     - `MUSE_OPT_SAM_IN_TREE=1`: grafts SAM's longest verbatim suffix match as a
       linear chain off root `0` inside the `tree=64` beam tree (instead of
       preempting `tree=64` with linear `forward_16/32`), reusing overlapping
       nodes when DFlash agrees.
     - `MUSE_OPT_SAM_TREE_BRANCH=N`: max grafted chain length (default `15`,
       clamped `[1, 31]`).
  3. **Draft-Overlapped Early DMA Prefetch** (`cuda_dflash_executor.cpp` hooks
     into `libmuse_dma_stage.so` via `dlsym(RTLD_DEFAULT, ...)`):
     - Enabled by `MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1` in `libmuse_dma_stage.so`.
     - Starts H2D DMA of `bundle_0` right before `draft()` on the non-blocking
       DMA stream, hiding the first offloaded MLP transfer behind the DFlash
       draft pass every decode cycle.

Usage:
  python3 scripts/patch_executorch_c16.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c15():
    p = pathlib.Path(__file__).with_name("patch_executorch_c15.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c15", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


C16_KV_POOL_HELPERS = """
// [muse-opt C16] Anchor-Pinned KV Tiering helpers (all default OFF).
static std::unordered_set<size_t> c16_parse_layer_set(const char* env_val) {
  std::unordered_set<size_t> out;
  if (env_val == nullptr || env_val[0] == '\\0') {
    return out;
  }
  const char* p = env_val;
  while (*p != '\\0') {
    while (*p == ' ' || *p == ',' || *p == ';') {
      ++p;
    }
    if (*p == '\\0') {
      break;
    }
    char* end = nullptr;
    const unsigned long long v = std::strtoull(p, &end, 10);
    if (end == p) {
      break;
    }
    out.insert(static_cast<size_t>(v));
    p = end;
  }
  return out;
}

static const std::unordered_set<size_t>& c16_kv_host_layers() {
  static const std::unordered_set<size_t> s =
      c16_parse_layer_set(std::getenv("MUSE_OPT_KV_HOST_LAYERS"));
  return s;
}

static int64_t c16_kv_host_min_rows() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("MUSE_OPT_KV_HOST_MIN_ROWS");
    if (e != nullptr && e[0] != '\\0') {
      return std::max<int64_t>(0, std::strtoll(e, nullptr, 10));
    }
    return 65536;
  }();
  return v;
}

static const std::unordered_set<size_t>& c16_kv_anchor_layers() {
  static const std::unordered_set<size_t> s = []() {
    if (c16_kv_host_layers().empty()) {
      return std::unordered_set<size_t>{};
    }
    const char* e = std::getenv("MUSE_OPT_KV_ANCHOR_LAYERS");
    if (e != nullptr && e[0] != '\\0') {
      return c16_parse_layer_set(e);
    }
    return c16_parse_layer_set("3,19,35");
  }();
  return s;
}

static bool c16_kv_layer_prefer_host(size_t index, int64_t logical_rows) {
  const auto& host_layers = c16_kv_host_layers();
  if (host_layers.empty() || logical_rows < c16_kv_host_min_rows()) {
    return false;
  }
  return host_layers.count(index) > 0;
}

static thread_local bool g_c16_kv_prefer_host = false;

struct C16ScopedKvPreferHost {
  bool prev;
  explicit C16ScopedKvPreferHost(bool v) : prev(g_c16_kv_prefer_host) {
    g_c16_kv_prefer_host = v;
  }
  ~C16ScopedKvPreferHost() {
    g_c16_kv_prefer_host = prev;
  }
};

static cudaError_t c16_alloc_host_preferred_managed(
    void** ptr,
    size_t bytes,
    int device) {
#if !defined(EXECUTORCH_USE_HIP)
  const cudaError_t error = cudaMallocManaged(ptr, bytes);
  if (error != cudaSuccess) {
    return error;
  }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  cudaMemLocation host_loc{};
  host_loc.type = cudaMemLocationTypeHost;
  host_loc.id = 0;
  cudaMemLocation dev_loc{};
  dev_loc.type = cudaMemLocationTypeDevice;
  dev_loc.id = device;
  if (cudaMemAdvise(
          *ptr, bytes, cudaMemAdviseSetPreferredLocation, host_loc) !=
      cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (cudaMemAdvise(
          *ptr, bytes, cudaMemAdviseSetAccessedBy, dev_loc) != cudaSuccess) {
    (void)cudaGetLastError();
  }
#else
  if (cudaMemAdvise(
          *ptr, bytes, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId) !=
      cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (cudaMemAdvise(
          *ptr, bytes, cudaMemAdviseSetAccessedBy, device) != cudaSuccess) {
    (void)cudaGetLastError();
  }
#endif
  return cudaSuccess;
#else
  (void)ptr;
  (void)bytes;
  (void)device;
  return cudaErrorNotSupported;
#endif
}
"""


def patch_cuda_kv_pool_c16(src: str) -> str:
    marker = "// [muse-opt C16] Anchor-Pinned KV Tiering helpers"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <algorithm>",
            "#include <algorithm>\n#include <cstdlib>",
            "cuda_kv_pool.c16_include_cstdlib",
        )

    src = _replace_exact(
        src,
        """static bool kv_single_col_enabled() {""",
        C16_KV_POOL_HELPERS + "\nstatic bool kv_single_col_enabled() {",
        "cuda_kv_pool.c16_helpers",
    )

    src = _replace_exact(
        src,
        """runtime::Result<void*> CudaKVPool::allocate_storage(
    size_t bytes,
    cudaStream_t stream) {
#if !defined(EXECUTORCH_USE_HIP)
  if (cudaMemPool_t pool = storage_pool()) {
    void* ptr = nullptr;""",
        """runtime::Result<void*> CudaKVPool::allocate_storage(
    size_t bytes,
    cudaStream_t stream) {
#if !defined(EXECUTORCH_USE_HIP)
  if (cudaMemPool_t pool = storage_pool()) {
    void* ptr = nullptr;
    if (g_c16_kv_prefer_host) {
      const cudaError_t host_err =
          c16_alloc_host_preferred_managed(&ptr, bytes, device_);
      if (host_err == cudaSuccess) {
        static std::uint64_t c16_host_kv_allocs = 0;
        const std::uint64_t n = ++c16_host_kv_allocs;
        if (n <= 5 || (n % 20) == 0) {
          ET_LOG(
              Error,
              "[muse-opt C16] offgraph_kv anchor-tiered host alloc #%llu (%zu bytes)",
              static_cast<unsigned long long>(n),
              bytes);
        }
        return ptr;
      }
      ET_LOG(
          Error,
          "[muse-opt C16] anchor-tiered host alloc failed (%zu bytes): %s; falling back to VRAM pool",
          bytes,
          cudaGetErrorString(host_err));
      (void)cudaGetLastError();
      ptr = nullptr;
    }""",
        "cuda_kv_pool.c16_alloc_storage",
    )

    src = _replace_exact(
        src,
        """    // [muse-opt C5] free managed KV fallback blocks via cudaFree
    const char* fb_env = std::getenv("MUSE_OPT_KV_MANAGED_FALLBACK");
    if (fb_env != nullptr && fb_env[0] == '1') {""",
        """    // [muse-opt C5/C16] free managed KV fallback & anchor-tiered blocks via cudaFree
    const char* fb_env = std::getenv("MUSE_OPT_KV_MANAGED_FALLBACK");
    if ((fb_env != nullptr && fb_env[0] == '1') ||
        !c16_kv_host_layers().empty()) {""",
        "cuda_kv_pool.c16_release_storage",
    )

    src = _replace_exact(
        src,
        """  auto allocate = [&](int width) -> Error {
    for (const Layer& layer : layers_) {
      const int64_t rows = layer.growable
          ? std::min(rows_at(width), physical_limit(layer, width))
          : layer.declared_rows;
      Allocation allocation;
      const Error error = allocate_layer(layer, rows, stream, allocation);""",
        """  auto allocate = [&](int width) -> Error {
    for (size_t index = 0; index < layers_.size(); ++index) {
      const Layer& layer = layers_[index];
      const int64_t rows = layer.growable
          ? std::min(rows_at(width), physical_limit(layer, width))
          : layer.declared_rows;
      const int64_t logical_rows = width > 0 ? (rows / width) : rows;
      C16ScopedKvPreferHost c16_guard(
          layer.growable && c16_kv_layer_prefer_host(index, logical_rows));
      Allocation allocation;
      const Error error = allocate_layer(layer, rows, stream, allocation);""",
        "cuda_kv_pool.c16_allocate_initial",
    )

    src = _replace_exact(
        src,
        """  for (size_t index = 0; index < layers_.size(); ++index) {
    const Layer& layer = layers_[index];
    const int64_t rows = std::min(new_rows, physical_limit(layer, columns_));
    if (!layer.growable || rows <= allocations_.at(index).rows) {
      continue;
    }
    Allocation replacement;
    const Error error = allocate_layer(layer, rows, stream, replacement);""",
        """  // [muse-opt C16] Allocate anchor layers first, middle layers next, host-tiered last.
  std::vector<size_t> c16_order;
  c16_order.reserve(layers_.size());
  const auto& c16_anchors = c16_kv_anchor_layers();
  const auto& c16_hosts = c16_kv_host_layers();
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (c16_anchors.count(i) > 0) {
      c16_order.push_back(i);
    }
  }
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (c16_anchors.count(i) == 0 && c16_hosts.count(i) == 0) {
      c16_order.push_back(i);
    }
  }
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (c16_hosts.count(i) > 0 && c16_anchors.count(i) == 0) {
      c16_order.push_back(i);
    }
  }
  for (const size_t index : c16_order) {
    const Layer& layer = layers_[index];
    const int64_t rows = std::min(new_rows, physical_limit(layer, columns_));
    if (!layer.growable || rows <= allocations_.at(index).rows) {
      continue;
    }
    const int64_t logical_rows = columns_ > 0 ? (rows / columns_) : rows;
    C16ScopedKvPreferHost c16_guard(
        layer.growable && c16_kv_layer_prefer_host(index, logical_rows));
    Allocation replacement;
    const Error error = allocate_layer(layer, rows, stream, replacement);""",
        "cuda_kv_pool.c16_grow_order",
    )

    src = _replace_exact(
        src,
        """  auto allocate = [&](int width) -> Error {
    for (size_t index = 0; index < layers_.size(); ++index) {
      const Layer& layer = layers_[index];
      const int64_t rows =
          std::min(rows_ / old_columns * width, physical_limit(layer, width));
      Allocation replacement;
      const Error error = allocate_layer(layer, rows, stream, replacement);""",
        """  auto allocate = [&](int width) -> Error {
    for (size_t index = 0; index < layers_.size(); ++index) {
      const Layer& layer = layers_[index];
      const int64_t rows =
          std::min(rows_ / old_columns * width, physical_limit(layer, width));
      const int64_t logical_rows = width > 0 ? (rows / width) : rows;
      C16ScopedKvPreferHost c16_guard(
          layer.growable && c16_kv_layer_prefer_host(index, logical_rows));
      Allocation replacement;
      const Error error = allocate_layer(layer, rows, stream, replacement);""",
        "cuda_kv_pool.c16_resize_alloc",
    )

    src = _replace_exact(
        src,
        """            logical_rows,
            cudaMemcpyDeviceToDevice,
            stream);""",
        """            logical_rows,
            // [muse-opt C16] UVA-safe copy for device<->managed column resizing.
            cudaMemcpyDefault,
            stream);""",
        "cuda_kv_pool.c16_resize_memcpy_default",
    )
    return src


def patch_cuda_kv_cache_c16(src: str) -> str:
    marker = "// [muse-opt C16] UVA-safe compact_tree_slots"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """          const cudaError_t err = cudaMemcpyAsync(
              base + static_cast<size_t>(dst_row) * pitch + static_cast<size_t>(col) * slot,
              base + static_cast<size_t>(src_row) * pitch + static_cast<size_t>(col) * slot,
              run * slot,
              cudaMemcpyDeviceToDevice,
              stream);""",
        f"""          {marker}
          const cudaError_t err = cudaMemcpyAsync(
              base + static_cast<size_t>(dst_row) * pitch + static_cast<size_t>(col) * slot,
              base + static_cast<size_t>(src_row) * pitch + static_cast<size_t>(col) * slot,
              run * slot,
              cudaMemcpyDefault,
              stream);""",
        "cuda_kv_cache.c16_compact_memcpy_default",
    )


def patch_dflash_header_c16(src: str) -> str:
    marker = "// [muse-opt C16] SAM-in-Tree controls"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """  SuffixAutomaton shared_sam_{131072};""",
        f"""  SuffixAutomaton shared_sam_{{131072}};
  {marker}
  bool sam_in_tree_ = false;
  int sam_tree_branch_ = 15;
  std::uint64_t sam_tree_grafts_ = 0;
  std::uint64_t sam_tree_accepted_ = 0;""",
        "dflash_header.c16_fields",
    )


C16_DMA_HOOKS_CPP = """
// [muse-opt C16] Optional weak dlsym hooks into libmuse_dma_stage.so for
// draft-overlapped early DMA prefetch of bundle_0 during DFlash draft().
namespace {
using C16DmaPrefetchFirstFn = void (*)(void*);
using C16DmaBeginTreeVerifyFn = void (*)(void*);
using C16DmaEndTreeVerifyFn = void (*)();

struct C16DmaHooks {
  C16DmaPrefetchFirstFn prefetch_first = nullptr;
  C16DmaBeginTreeVerifyFn begin_tree_verify = nullptr;
  C16DmaEndTreeVerifyFn end_tree_verify = nullptr;
};

const C16DmaHooks& c16_dma_hooks() {
  static const C16DmaHooks h = []() {
    C16DmaHooks out;
    out.prefetch_first = reinterpret_cast<C16DmaPrefetchFirstFn>(
        dlsym(RTLD_DEFAULT, "muse_opt_dma_prefetch_first"));
    out.begin_tree_verify = reinterpret_cast<C16DmaBeginTreeVerifyFn>(
        dlsym(RTLD_DEFAULT, "muse_opt_dma_begin_tree_verify"));
    out.end_tree_verify = reinterpret_cast<C16DmaEndTreeVerifyFn>(
        dlsym(RTLD_DEFAULT, "muse_opt_dma_end_tree_verify"));
    return out;
  }();
  return h;
}

struct C16ScopedTreeVerifyDma {
  C16DmaEndTreeVerifyFn end_fn = nullptr;
  C16ScopedTreeVerifyDma(const C16DmaHooks& h, void* stream)
      : end_fn(h.end_tree_verify) {
    if (h.begin_tree_verify != nullptr) {
      h.begin_tree_verify(stream);
    }
  }
  ~C16ScopedTreeVerifyDma() {
    if (end_fn != nullptr) {
      end_fn();
    }
  }
};
}  // namespace
"""


def patch_dflash_cpp_c16(src: str) -> str:
    marker = "// [muse-opt C16] Optional weak dlsym hooks"
    if marker in src:
        return src

    if "#include <dlfcn.h>" not in src:
        src = _replace_exact(
            src,
            "#include <queue>",
            "#include <dlfcn.h>\n#include <queue>",
            "dflash_cpp.c16_include_dlfcn",
        )

    src = _replace_exact(
        src,
        """namespace {
struct TreePlan {""",
        C16_DMA_HOOKS_CPP + "\nnamespace {\nstruct TreePlan {",
        "dflash_cpp.c16_dma_hooks",
    )

    # 1. Extend build_beam_tree with optional SAM chain grafting + node reuse
    src = _replace_exact(
        src,
        """bool build_beam_tree(
    std::int64_t anchor,
    const std::vector<std::int64_t>& first_host,
    const std::vector<float>& scores_host,
    int steps,
    int k_dim,
    int budget,
    float temp,
    std::int32_t vocab_size,
    TreePlan& out) {""",
        """bool build_beam_tree(
    std::int64_t anchor,
    const std::vector<std::int64_t>& first_host,
    const std::vector<float>& scores_host,
    int steps,
    int k_dim,
    int budget,
    float temp,
    std::int32_t vocab_size,
    TreePlan& out,
    const std::vector<std::int64_t>* sam_branch = nullptr) {""",
        "dflash_cpp.c16_build_beam_sig",
    )

    src = _replace_exact(
        src,
        """  std::priority_queue<BeamCand> pq;
  for (int k = 0; k < k_dim; ++k) {
    pq.push({log_p[k], 0, 0, k});
  }
  int next_id = 1;
  while (!pq.empty() && next_id < budget) {
    const BeamCand c = pq.top();
    pq.pop();
    const std::int64_t tok =
        first_host[static_cast<std::size_t>(c.depth) * k_dim + c.k_idx];
    if (tok < 0 || tok >= vocab_size) {
      continue;
    }
    auto& cmap = out.children[static_cast<std::size_t>(c.parent)];
    if (cmap.find(tok) != cmap.end()) {
      continue;
    }
    const int nid = next_id++;
    cmap.emplace(tok, nid);
    out.tokens[static_cast<std::size_t>(nid)] = tok;
    out.depths[static_cast<std::size_t>(nid)] = c.depth + 1;
    out.parents[static_cast<std::size_t>(nid)] = c.parent;
    const int nd = c.depth + 1;
    if (nd < steps && next_id < budget) {
      const std::size_t roff = (static_cast<std::size_t>(nd) * k_dim + c.k_idx) * k_dim;
      for (int nk = 0; nk < k_dim; ++nk) {
        pq.push({c.score + log_p[roff + nk], nd, nid, nk});
      }
    }
  }""",
        """  int next_id = 1;
  // [muse-opt C16] Graft optional SAM verbatim chain off root 0 before DFlash beam fill.
  if (sam_branch != nullptr && !sam_branch->empty()) {
    int sam_parent = 0;
    for (std::size_t si = 0; si < sam_branch->size() && next_id < budget; ++si) {
      const std::int64_t stok = (*sam_branch)[si];
      if (stok < 0 || stok >= vocab_size) {
        break;
      }
      const int nid = next_id++;
      out.children[static_cast<std::size_t>(sam_parent)].emplace(stok, nid);
      out.tokens[static_cast<std::size_t>(nid)] = stok;
      out.depths[static_cast<std::size_t>(nid)] = static_cast<int>(si + 1);
      out.parents[static_cast<std::size_t>(nid)] = sam_parent;
      sam_parent = nid;
    }
  }

  std::vector<std::uint8_t> expanded(static_cast<std::size_t>(budget), 0);
  std::priority_queue<BeamCand> pq;
  for (int k = 0; k < k_dim; ++k) {
    pq.push({log_p[k], 0, 0, k});
  }
  while (!pq.empty() && (next_id < budget || sam_branch != nullptr)) {
    const BeamCand c = pq.top();
    pq.pop();
    const std::int64_t tok =
        first_host[static_cast<std::size_t>(c.depth) * k_dim + c.k_idx];
    if (tok < 0 || tok >= vocab_size) {
      continue;
    }
    auto& cmap = out.children[static_cast<std::size_t>(c.parent)];
    const auto exist = cmap.find(tok);
    int nid = -1;
    if (exist != cmap.end()) {
      // Reuse existing grafted SAM node so DFlash can branch off it too.
      nid = exist->second;
      if (expanded[static_cast<std::size_t>(nid)]) {
        continue;
      }
    } else {
      if (next_id >= budget) {
        continue;
      }
      nid = next_id++;
      cmap.emplace(tok, nid);
      out.tokens[static_cast<std::size_t>(nid)] = tok;
      out.depths[static_cast<std::size_t>(nid)] = c.depth + 1;
      out.parents[static_cast<std::size_t>(nid)] = c.parent;
    }
    expanded[static_cast<std::size_t>(nid)] = 1;
    const int nd = c.depth + 1;
    if (nd < steps && next_id < budget) {
      const std::size_t roff = (static_cast<std::size_t>(nd) * k_dim + c.k_idx) * k_dim;
      for (int nk = 0; nk < k_dim; ++nk) {
        pq.push({c.score + log_p[roff + nk], nd, nid, nk});
      }
    }
  }""",
        "dflash_cpp.c16_build_beam_body",
    )

    # 2. Constructor: MUSE_OPT_SAM_IN_TREE + MUSE_OPT_SAM_TREE_BRANCH
    src = _replace_exact(
        src,
        """  const char* sd = std::getenv("MUSE_OPT_SAM_DECODING");
  sam_decoding_ = (sd && sd[0] == '1');
  if (sam_decoding_) {""",
        """  const char* sit = std::getenv("MUSE_OPT_SAM_IN_TREE");
  sam_in_tree_ = (sit && sit[0] == '1');
  const char* stb = std::getenv("MUSE_OPT_SAM_TREE_BRANCH");
  if (stb && stb[0] != '\\0') {
    sam_tree_branch_ = std::max(1, std::min(31, std::atoi(stb)));
  }
  const char* sd = std::getenv("MUSE_OPT_SAM_DECODING");
  sam_decoding_ = sam_in_tree_ || (sd && sd[0] == '1');
  if (sam_decoding_) {""",
        "dflash_cpp.c16_ctor_env",
    )

    src = _replace_exact(
        src,
        """    ET_LOG(
        Error,
        "[muse-opt C14] SAM-Decoding ENABLED (shared_pool=%d, min_match=%d, explicit=%d, tree_gate=%d, max_proposals=%d)",
        sam_shared_pool_ ? 1 : 0,
        sam_min_match_,
        sam_min_match_explicit_ ? 1 : 0,
        sam_tree_gate_,
        sam_max_proposals_);
  }""",
        """    ET_LOG(
        Error,
        "[muse-opt C14] SAM-Decoding ENABLED (shared_pool=%d, min_match=%d, explicit=%d, tree_gate=%d, max_proposals=%d)",
        sam_shared_pool_ ? 1 : 0,
        sam_min_match_,
        sam_min_match_explicit_ ? 1 : 0,
        sam_tree_gate_,
        sam_max_proposals_);
    if (sam_in_tree_) {
      ET_LOG(
          Error,
          "[muse-opt C16] SAM-in-Tree ENABLED (branch=%d, min_match=%d, shared_pool=%d)",
          sam_tree_branch_,
          sam_min_match_,
          sam_shared_pool_ ? 1 : 0);
    }
  }""",
        "dflash_cpp.c16_ctor_log",
    )

    # 3. Destructor summary log
    src = _replace_exact(
        src,
        """  if (sam_decoding_) {
    ET_LOG(
        Error,
        "[muse-opt C14] sam_decoding summary hits=%llu shared_hits=%llu misses=%llu shared_pool_tokens=%zu",
        static_cast<unsigned long long>(sam_hits_),
        static_cast<unsigned long long>(sam_shared_hits_),
        static_cast<unsigned long long>(sam_misses_),
        shared_sam_.tokens.size());
  }""",
        """  if (sam_decoding_) {
    ET_LOG(
        Error,
        "[muse-opt C14] sam_decoding summary hits=%llu shared_hits=%llu misses=%llu shared_pool_tokens=%zu",
        static_cast<unsigned long long>(sam_hits_),
        static_cast<unsigned long long>(sam_shared_hits_),
        static_cast<unsigned long long>(sam_misses_),
        shared_sam_.tokens.size());
    if (sam_in_tree_) {
      ET_LOG(
          Error,
          "[muse-opt C16] sam_in_tree summary grafts=%llu accepted_from_sam=%llu",
          static_cast<unsigned long long>(sam_tree_grafts_),
          static_cast<unsigned long long>(sam_tree_accepted_));
    }
  }""",
        "dflash_cpp.c16_dtor",
    )

    # 4. Graft SAM chain into tree verify instead of preempting tree=64
    src = _replace_exact(
        src,
        """    bool used_lookup = false;
    if (sam_decoding_ && owners.size() == 1) {""",
        """    bool used_lookup = false;
    std::vector<std::int64_t> sam_tree_chain;
    const int c16_tree_w = target_->tree_verify_width();
    const bool c16_under_gate =
        (tree_max_frontier_ == 0) ||
        (tree_max_frontier_ < 0
             ? (owners.size() == 1 &&
                sessions_.at(owners[0]).frontier <= ((c16_tree_w <= 64) ? 160000 : 80000))
             : (owners.size() == 1 &&
                sessions_.at(owners[0]).frontier <= tree_max_frontier_));
    const bool c16_will_use_tree =
        c16_tree_w > 1 && owners.size() == 1 && c16_under_gate &&
        selector_top_k_ > 0 &&
        sessions_.at(owners[0]).frontier + c16_tree_w <= max_context_ &&
        sessions_.at(owners[0]).sampling &&
        (sessions_.at(owners[0]).sampling->temperature == 0.0f ||
         coupled_temperature(sessions_.at(owners[0])) > 0.0f);
    if (sam_decoding_ && owners.size() == 1) {""",
        "dflash_cpp.c16_sam_precheck",
    )

    src = _replace_exact(
        src,
        """        if (best_src != nullptr) {
          const std::size_t avail = best_src_len - static_cast<std::size_t>(best_end + 1);
          int pcount = 0;
          // Strictly snap to CUDA graph buckets: 31 (forward_32) or 15 (forward_16).
          if (sam_max_proposals_ >= 31 && best_len >= 8 &&
              avail >= 31 && room >= 31) {
            pcount = 31;
          } else if (avail >= 15 && room >= 15) {
            pcount = 15;
          }
          if (pcount > 0) {""",
        """        if (best_src != nullptr) {
          const std::size_t avail = best_src_len - static_cast<std::size_t>(best_end + 1);
          int pcount = 0;
          if (sam_in_tree_ && c16_will_use_tree) {
            const int blen = std::min<int>({
                sam_tree_branch_,
                c16_tree_w - 1,
                static_cast<int>(avail),
                static_cast<int>(room)});
            if (blen >= 1) {
              sam_tree_chain.reserve(static_cast<std::size_t>(blen));
              for (int pj = 0; pj < blen; ++pj) {
                sam_tree_chain.push_back(static_cast<std::int64_t>(
                    (*best_src)[static_cast<std::size_t>(best_end + 1 + pj)]));
              }
              ++sam_tree_grafts_;
              ++sam_hits_;
              if (best_name[1] == 'h') {
                ++sam_shared_hits_;
              }
              if (sam_tree_grafts_ <= 5 || (sam_tree_grafts_ % 25) == 0) {
                ET_LOG(
                    Error,
                    "[muse-opt C16] sam_tree_graft #%llu (src=%s, match_len=%d, branch=%d, frontier=%d)",
                    static_cast<unsigned long long>(sam_tree_grafts_),
                    best_name,
                    best_len,
                    blen,
                    st.frontier);
              }
            }
          } else if (sam_max_proposals_ >= 31 && best_len >= 8 &&
                     avail >= 31 && room >= 31) {
            // Strictly snap linear fallback to CUDA graph buckets: 31 (forward_32) or 15 (forward_16).
            pcount = 31;
          } else if (avail >= 15 && room >= 15) {
            pcount = 15;
          }
          if (pcount > 0) {""",
        "dflash_cpp.c16_sam_graft_branch",
    )

    # Suppress false sam_misses increment when we grafted into the tree.
    src = _replace_exact(
        src,
        """      if (!used_lookup) {
        ++sam_misses_;""",
        """      if (!used_lookup && sam_tree_chain.empty()) {
        ++sam_misses_;""",
        "dflash_cpp.c16_sam_miss_guard",
    )

    # 5. Draft-overlapped early DMA prefetch right before draft() inside tree_eligible
    src = _replace_exact(
        src,
        """    if (tree_eligible) {
      std::vector<std::int64_t> first_host;
      std::vector<float> scores_host;
      int steps_out = 0;
      const auto dstatus = draft(
          owners, anchors, fresh_context_, nullptr, hidden,
          &first_host, &scores_host, &steps_out);""",
        """    if (tree_eligible) {
      const auto& c16_dma = c16_dma_hooks();
      cudaStream_t c16_stream =
          ::executorch::extension::cuda::getCallerStream().value_or(
              cudaStreamPerThread);
      if (c16_dma.prefetch_first != nullptr) {
        c16_dma.prefetch_first(reinterpret_cast<void*>(c16_stream));
      }
      std::vector<std::int64_t> first_host;
      std::vector<float> scores_host;
      int steps_out = 0;
      const auto dstatus = draft(
          owners, anchors, fresh_context_, nullptr, hidden,
          &first_host, &scores_host, &steps_out);""",
        "dflash_cpp.c16_dma_prefetch_call",
    )

    # 6. Pass sam_tree_chain into build_beam_tree
    src = _replace_exact(
        src,
        """      if (!build_beam_tree(
              anchors[0], first_host, scores_host, steps_out,
              selector_top_k_, tree_w, tree_temp_,
              target_->vocab_size(), plan)) {""",
        """      if (!build_beam_tree(
              anchors[0], first_host, scores_host, steps_out,
              selector_top_k_, tree_w, tree_temp_,
              target_->vocab_size(), plan,
              sam_tree_chain.empty() ? nullptr : &sam_tree_chain)) {""",
        "dflash_cpp.c16_build_beam_call",
    )

    # 7. Wrap execute_tree_raw with begin/end tree verify DMA guards
    src = _replace_exact(
        src,
        """      ++stats_.target_verify_calls;
      const bool ok_tree = target_->execute_tree_raw(""",
        """      ++stats_.target_verify_calls;
      C16ScopedTreeVerifyDma c16_tv_dma(
          c16_dma, reinterpret_cast<void*>(c16_stream));
      const bool ok_tree = target_->execute_tree_raw(""",
        "dflash_cpp.c16_dma_begin_end",
    )

    # 8. Count accepted tokens matching sam_tree_chain for telemetry
    src = _replace_exact(
        src,
        """      ++tree_verify_cycles_;
      tree_verify_accepted_ += static_cast<std::uint64_t>(k_committed - 1);""",
        """      if (!sam_tree_chain.empty()) {
        std::size_t matched = 0;
        const std::size_t max_m = std::min(
            sam_tree_chain.size(),
            static_cast<std::size_t>(std::max(0, k_committed - 1)));
        while (matched < max_m &&
               static_cast<std::int64_t>(accepted_tokens[matched]) == sam_tree_chain[matched]) {
          ++matched;
        }
        sam_tree_accepted_ += static_cast<std::uint64_t>(matched);
      }
      ++tree_verify_cycles_;
      tree_verify_accepted_ += static_cast<std::uint64_t>(k_committed - 1);""",
        "dflash_cpp.c16_sam_accepted_telemetry",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c15 = _load_c15()
    modified = list(c15.apply_all(root))

    patches = [
        ("backends/cuda/runtime/cuda_kv_pool.cpp", patch_cuda_kv_pool_c16),
        ("backends/cuda/runtime/cuda_kv_cache.cpp", patch_cuda_kv_cache_c16),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_c16),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_c16),
    ]
    for rel, fn in patches:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            p.write_text(upd, encoding="utf-8")
            if p not in modified:
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c16] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
