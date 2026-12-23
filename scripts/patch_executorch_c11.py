#!/usr/bin/env python3
"""Wave 8 lossless VRAM + Host-RAM patcher (workers/c11):
Extends patch_executorch_c10 with three opt-in, 100%-lossless runtime optimizations:

1. `MUSE_OPT_KV_SINGLE_COL=1` (`cuda_kv_pool.cpp` + `cuda_kv_cache.cpp`):
   Lazy scratch column for single-user serving (`columns=1` instead of `2` when
   `live_sequences <= 1` and `tokens == write_length`). Automatically promotes
   `1 -> 2` inside `prepare_step` before any padded forward or 2nd sequence.
   Cuts target KV VRAM by 50% (zero quality loss, zero data overwrite risk).

2. `MUSE_OPT_MEMPOOL_RELEASE_MB=<MB>` (`extension/cuda/cuda_allocator.cpp`):
   Overrides the hardcoded `UINT64_MAX` stream-ordered `cudaMemPoolAttrReleaseThreshold`
   (which retains dead Turn-1 prefill activation scratch forever). Setting e.g. `128`
   or `256` MiB keeps hot decode scratch resident while returning dead prefill scratch.

3. `MUSE_OPT_MANAGED_HOST_PREFERRED=1` (`backends/cuda/runtime/cuda_weight_cache.cpp`):
   In the `MUSE_OPT_MANAGED_PATTERNS` branch, advises `cudaMemAdviseSetPreferredLocation(Host)`
   + `cudaMemAdviseSetAccessedBy(device)` instead of `SetReadMostly`, so tiny-bandwidth
   tables like `embed_tokens` (`661-721 MiB`) stay in pageable host RAM (`0 MiB` VmPin
   locked RAM) without migrating pages into VRAM.

Usage:
  python3 scripts/patch_executorch_c11.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c10():
    p = pathlib.Path(__file__).with_name("patch_executorch_c10.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c10", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_kv_pool(src: str) -> str:
    marker = "// [muse-opt C11] MUSE_OPT_KV_SINGLE_COL"
    if marker in src:
        return src

    helper = f"""{marker}
static bool kv_single_col_enabled() {{
  static const bool enabled = []() {{
    const char* e = std::getenv("MUSE_OPT_KV_SINGLE_COL");
    return (e != nullptr && e[0] == '1');
  }}();
  return enabled;
}}

size_t CudaKVPool::row_bytes"""
    src = _replace_exact(src, "size_t CudaKVPool::row_bytes", helper, "kv_pool.c11_helper")

    src = _replace_exact(
        src,
        "        min_columns >= 2 && declared_columns_ > 1 &&",
        "        min_columns >= (kv_single_col_enabled() ? 1 : 2) && declared_columns_ > 1 &&",
        "kv_pool.c11_alloc_initial",
    )

    src = _replace_exact(
        src,
        """  ET_CHECK_OR_RETURN_ERROR(
      declared_columns_ > 1 && columns >= 2 && columns <= declared_columns_ &&
          min_columns >= 2 && min_columns <= columns && live_rows >= 0,""",
        """  const int c11_min_col = kv_single_col_enabled() ? 1 : 2;
  ET_CHECK_OR_RETURN_ERROR(
      declared_columns_ > 1 && columns >= c11_min_col && columns <= declared_columns_ &&
          min_columns >= c11_min_col && min_columns <= columns && live_rows >= 0,""",
        "kv_pool.c11_resize_bounds",
    )

    src = _replace_exact(
        src,
        """    ET_CHECK_OR_RETURN_ERROR(
        from >= 0 && from < columns_ - 1 && to >= 0 && to < min_columns - 1 &&""",
        """    const int c11_from_lim = (kv_single_col_enabled() && columns_ == 1) ? 1 : (columns_ - 1);
    const int c11_to_lim = (kv_single_col_enabled() && min_columns == 1) ? 1 : (min_columns - 1);
    ET_CHECK_OR_RETURN_ERROR(
        from >= 0 && from < c11_from_lim && to >= 0 && to < c11_to_lim &&""",
        "kv_pool.c11_retained_bounds",
    )
    return src


def patch_cuda_kv_cache(src: str) -> str:
    marker = "// [muse-opt C11] MUSE_OPT_KV_SINGLE_COL"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "constexpr int kInitialSequenceColumns = 2;",
        f"""constexpr int kInitialSequenceColumns = 2;

{marker}
static bool kv_single_col_enabled() {{
  static const bool enabled = []() {{
    const char* e = std::getenv("MUSE_OPT_KV_SINGLE_COL");
    if (e != nullptr && e[0] == '1') {{
      ET_LOG(Error, "[muse-opt C11] lazy single-column KV ENABLED (columns=1)");
      return true;
    }}
    return false;
  }}();
  return enabled;
}}

static int initial_sequence_columns(int max_seqs) {{
  return (kv_single_col_enabled() && max_seqs > 1) ? 1 : kInitialSequenceColumns;
}}""",
        "kv_cache.c11_helper",
    )

    src = _replace_exact(
        src,
        """        columns_(kInitialSequenceColumns),
        pool_(
            pool_layers(geometry, cfg, rows, declared_capacity),
            {{kSeqColsFqn, slimc10::ScalarType::Long, {*cfg.max_write}},
             {kSeqInfoFqn,
              slimc10::ScalarType::Int,
              {batched_sequence_max_segments(*cfg.max_seqs),
               kSequenceInfoFields}}},
            static_cast<int64_t>(cfg.initial_capacity) * (*cfg.max_seqs + 1),
            *cfg.max_seqs + 1,
            kInitialSequenceColumns) {""",
        """        columns_(initial_sequence_columns(*cfg.max_seqs)),
        pool_(
            pool_layers(geometry, cfg, rows, declared_capacity),
            {{kSeqColsFqn, slimc10::ScalarType::Long, {*cfg.max_write}},
             {kSeqInfoFqn,
              slimc10::ScalarType::Int,
              {batched_sequence_max_segments(*cfg.max_seqs),
               kSequenceInfoFields}}},
            static_cast<int64_t>(cfg.initial_capacity) * (*cfg.max_seqs + 1),
            *cfg.max_seqs + 1,
            initial_sequence_columns(*cfg.max_seqs)) {""",
        "kv_cache.c11_ctor",
    )

    src = _replace_exact(
        src,
        """    ET_CHECK_OR_RETURN_ERROR(
        static_cast<int>(seqs_.size()) < columns_,
        InvalidState,
        "offgraph_kv: admission must provide every owner a column");
    bool prepared = false;
    aoti::ScopeGuard fence_failed_prepare([&]() noexcept {
      if (!prepared && pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        poisoned_ = true;
      }
    });
    // First allocation may fall back to the width needed by live owners and
    // scratch, unless the program addresses every declared column.
    int min_columns =
        info_fields_ == kFixedWidthSequenceInfoFields ? columns_ : 0;
    for (const auto& [seq_id, sequence] : seqs_) {
      min_columns = std::max(min_columns, sequence.column + 2);
    }""",
        """    // [muse-opt C11] promote lazy columns=1 -> 2 before any padded forward or 2nd owner
    const bool c11_need_scratch =
        (tokens < write_length) || (static_cast<int>(seqs_.size()) > 1);
    if (kv_single_col_enabled() && columns_ == 1 && c11_need_scratch) {
      ET_LOG(
          Error,
          "[muse-opt C11] offgraph_kv: promoting columns 1 -> 2 (tokens=%d write_length=%lld live=%zu)",
          tokens,
          static_cast<long long>(write_length),
          seqs_.size());
      ET_CHECK_OK_OR_RETURN_ERROR(resize_columns(2, 2, stream));
    }
    const bool c11_single_ok =
        kv_single_col_enabled() && columns_ == 1 && !c11_need_scratch &&
        static_cast<int>(seqs_.size()) <= 1;
    ET_CHECK_OR_RETURN_ERROR(
        c11_single_ok || static_cast<int>(seqs_.size()) < columns_,
        InvalidState,
        "offgraph_kv: admission must provide every owner a column");
    bool prepared = false;
    aoti::ScopeGuard fence_failed_prepare([&]() noexcept {
      if (!prepared && pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        poisoned_ = true;
      }
    });
    // First allocation may fall back to the width needed by live owners and
    // scratch, unless the program addresses every declared column.
    int min_columns =
        info_fields_ == kFixedWidthSequenceInfoFields ? columns_ : 0;
    for (const auto& [seq_id, sequence] : seqs_) {
      min_columns = std::max(min_columns, sequence.column + (c11_single_ok ? 1 : 2));
    }""",
        "kv_cache.c11_prepare_step",
    )

    src = _replace_exact(
        src,
        """  Error ensure_columns(cudaStream_t stream) {
    const int live = static_cast<int>(seqs_.size());
    int target = live + 1 <= columns_
        ? columns_
        : static_cast<int>(std::min<int64_t>(
              max_seqs_ + 1LL,
              std::max<int64_t>(live + 1LL, 2LL * (columns_ - 1) + 1)));""",
        """  Error ensure_columns(cudaStream_t stream) {
    const int live = static_cast<int>(seqs_.size());
    if (kv_single_col_enabled() && columns_ == 1 && live <= 1) {
      return resize_columns(1, 1, stream);
    }
    int target = live + 1 <= columns_
        ? columns_
        : static_cast<int>(std::min<int64_t>(
              max_seqs_ + 1LL,
              std::max<int64_t>(live + 1LL, 2LL * (columns_ - 1) + 1)));""",
        "kv_cache.c11_ensure_columns",
    )

    src = _replace_exact(
        src,
        """    std::map<int32_t, int> next;
    std::unordered_set<int> used;
    for (const auto& [id, sequence] : seqs_) {
      if (sequence.column < 0) {
        continue;
      }
      // Every valid state maps owners below the current scratch column, in
      // the grow, shrink and same-width paths alike.
      ET_CHECK_OR_RETURN_ERROR(
          sequence.column < columns_ - 1,
          InvalidState,
          "offgraph_kv: invalid physical owner mapping");
      if (sequence.column < min_target - 1) {
        ET_CHECK_OR_RETURN_ERROR(
            used.insert(sequence.column).second,
            InvalidState,
            "offgraph_kv: invalid physical owner mapping");
        next.emplace(id, sequence.column);
      }
    }
    for (const auto& [id, sequence] : seqs_) {
      if (next.count(id) != 0) {
        continue;
      }
      int column = 0;
      while (used.count(column) != 0) {
        ++column;
      }
      ET_CHECK_OR_RETURN_ERROR(
          column < min_target - 1,
          InvalidState,
          "offgraph_kv: missing physical column");
      next.emplace(id, column);
      used.insert(column);
    }""",
        """    const int c11_old_lim =
        (kv_single_col_enabled() && columns_ == 1) ? 1 : (columns_ - 1);
    const int c11_new_lim =
        (kv_single_col_enabled() && min_target == 1) ? 1 : (min_target - 1);
    std::map<int32_t, int> next;
    std::unordered_set<int> used;
    for (const auto& [id, sequence] : seqs_) {
      if (sequence.column < 0) {
        continue;
      }
      // Every valid state maps owners below the current scratch column, in
      // the grow, shrink and same-width paths alike (or col 0 in lazy single-col).
      ET_CHECK_OR_RETURN_ERROR(
          sequence.column < c11_old_lim,
          InvalidState,
          "offgraph_kv: invalid physical owner mapping");
      if (sequence.column < c11_new_lim) {
        ET_CHECK_OR_RETURN_ERROR(
            used.insert(sequence.column).second,
            InvalidState,
            "offgraph_kv: invalid physical owner mapping");
        next.emplace(id, sequence.column);
      }
    }
    for (const auto& [id, sequence] : seqs_) {
      if (next.count(id) != 0) {
        continue;
      }
      int column = 0;
      while (used.count(column) != 0) {
        ++column;
      }
      ET_CHECK_OR_RETURN_ERROR(
          column < c11_new_lim,
          InvalidState,
          "offgraph_kv: missing physical column");
      next.emplace(id, column);
      used.insert(column);
    }""",
        "kv_cache.c11_resize_columns",
    )
    return src


def patch_cuda_allocator(src: str) -> str:
    marker = "// [muse-opt C11] MUSE_OPT_MEMPOOL_RELEASE_MB"
    if marker in src:
        return src

    old = "  uint64_t threshold = kMemPoolReleaseThreshold;"
    new = f"""  {marker}
  uint64_t threshold = kMemPoolReleaseThreshold;
  if (const char* env_rel = std::getenv("MUSE_OPT_MEMPOOL_RELEASE_MB")) {{
    if (env_rel[0] != '\\0') {{
      const long long mb = std::strtoll(env_rel, nullptr, 10);
      if (mb >= 0) {{
        threshold = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        ET_LOG(
            Error,
            "[muse-opt C11] cudaMemPool release threshold -> %lld MiB (device %d)",
            mb,
            device);
      }}
    }}
  }}"""
    return _replace_exact(src, old, new, "cuda_allocator.c11_mempool_release")


def patch_weight_cache_managed_host(src: str) -> str:
    marker = "// [muse-opt C11] MUSE_OPT_MANAGED_HOST_PREFERRED"
    if marker in src:
        return src

    old = """    } else if (is_managed) {
      std::memcpy(
          storage_data,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
      cudaMemLocation host_loc{};
      host_loc.type = cudaMemLocationTypeHost;
      host_loc.id = 0;
      (void)cudaMemAdvise(
          storage_data, allocation_size, cudaMemAdviseSetReadMostly, host_loc);
#else
      (void)cudaMemAdvise(
          storage_data,
          allocation_size,
          cudaMemAdviseSetReadMostly,
          cudaCpuDeviceId);
#endif
    } else if (is_cuda_storage) {"""

    new = f"""    }} else if (is_managed) {{
      std::memcpy(
          storage_data,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes));
      {marker}
      static const bool host_pref = []() {{
        const char* e = std::getenv("MUSE_OPT_MANAGED_HOST_PREFERRED");
        if (e != nullptr && e[0] == '1') {{
          ET_LOG(
              Error,
              "[muse-opt C11] managed weights advised PreferredLocation=Host + AccessedBy=GPU");
          return true;
        }}
        return false;
      }}();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
      cudaMemLocation host_loc{{}};
      host_loc.type = cudaMemLocationTypeHost;
      host_loc.id = 0;
      cudaMemLocation dev_loc{{}};
      dev_loc.type = cudaMemLocationTypeDevice;
      dev_loc.id = storage_device_index;
      if (host_pref) {{
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetPreferredLocation,
            host_loc);
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetAccessedBy,
            dev_loc);
      }} else {{
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetReadMostly,
            host_loc);
      }}
#else
      if (host_pref) {{
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetPreferredLocation,
            cudaCpuDeviceId);
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetAccessedBy,
            storage_device_index);
      }} else {{
        (void)cudaMemAdvise(
            storage_data,
            allocation_size,
            cudaMemAdviseSetReadMostly,
            cudaCpuDeviceId);
      }}
#endif
    }} else if (is_cuda_storage) {{"""
    return _replace_exact(src, old, new, "cuda_weight_cache.c11_managed_host")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c10 = _load_c10()
    modified = list(c10.apply_all(root))

    patches = [
        ("backends/cuda/runtime/cuda_kv_pool.cpp", patch_cuda_kv_pool),
        ("backends/cuda/runtime/cuda_kv_cache.cpp", patch_cuda_kv_cache),
        ("extension/cuda/cuda_allocator.cpp", patch_cuda_allocator),
        ("backends/cuda/runtime/cuda_weight_cache.cpp", patch_weight_cache_managed_host),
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
    print(f"[patch_executorch_c11] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
