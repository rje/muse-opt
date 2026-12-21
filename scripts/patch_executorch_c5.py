#!/usr/bin/env python3
"""Track C5 patcher (long-context 16 GB support): extends patch_executorch_c4 with
three fixes verified from exp-16gb-c4-v2 logs and ExecuTorch runtime source:

1. `backends/cuda/batching/cuda_executor.cpp` — `MUSE_OPT_MAX_PREFILL_CHUNK`:
   Clamps the dynamic `forward_others` method's `max_tokens` (stock 4096) down to
   `max(*static_widths.rbegin() + 1, req_chunk)` (e.g. 512 or 1024). Shrinks prefill
   activation scratch ~4x-8x (from ~600-800 MiB down to ~100-180 MiB) to eliminate
   managed-memory page-fault thrashing during `med_code` / 16k / 32k prefill on
   16 GB GPUs, with zero impact on decode `verify_step_ms`.

2. `backends/cuda/runtime/cuda_weight_cache.cpp` — hoist `MUSE_OPT_HOST_MAPPED_MIN_MB`:
   Applies `min_hm_mb` to `MUSE_OPT_HOST_MAPPED_PATTERNS` as well as reserve-fallback,
   so matching a full layer prefix (e.g. `layers.46.`) never spills tiny <1 MiB norms,
   scales, or `inv_freq` vectors over PCIe zero-copy.

3. `backends/cuda/runtime/cuda_kv_pool.cpp` — `MUSE_OPT_KV_MANAGED_FALLBACK=1`:
   Extends `CudaKVPool::allocate_storage` with pool-trim retry + `cudaMallocManaged`
   fallback on OOM (e.g. avoiding the 3 MiB KV allocation crash seen in `c4v2a`
   `med_code`), and updates `CudaKVPool::release_storage` to free managed blocks via
   `cudaFree` instead of `cudaFreeAsync`.

Usage:
  python3 scripts/patch_executorch_c5.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c4():
    p = pathlib.Path(__file__).with_name("patch_executorch_c4.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c4", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_executor_prefill_chunk(src: str) -> str:
    marker = "// [muse-opt C5] MUSE_OPT_MAX_PREFILL_CHUNK dynamic forward_others clamp"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <algorithm>\n",
            "#include <algorithm>\n#include <cstdlib>\n",
            "cuda_executor.include_cstdlib",
        )

    old_anchor = """  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(options, methods));"""
    new_anchor = f"""  {marker}
  if (dynamic != methods.end()) {{
    const char* chunk_env = std::getenv("MUSE_OPT_MAX_PREFILL_CHUNK");
    if (chunk_env != nullptr && chunk_env[0] != '\\0') {{
      const long long req_chunk = std::strtoll(chunk_env, nullptr, 10);
      if (req_chunk > 0 && req_chunk < dynamic->max_tokens) {{
        const int min_allowed = std::max<int>(
            *static_widths.rbegin() + 1, min_selected_rows);
        const int old_max = dynamic->max_tokens;
        dynamic->max_tokens = std::max<int>(min_allowed, static_cast<int>(req_chunk));
        ET_LOG(
            Error,
            "[muse-opt C5] clamped prefill chunk %d -> %d (kv max_write stays %d)",
            old_max,
            dynamic->max_tokens,
            max_step_tokens);
      }}
    }}
  }}
  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(options, methods));"""

    return _replace_exact(src, old_anchor, new_anchor, "cuda_executor.c5_prefill_chunk")


def patch_cuda_weight_cache_min_mb_patterns(src: str) -> str:
    marker = "// [muse-opt C5] apply MUSE_OPT_HOST_MAPPED_MIN_MB to explicit patterns too"
    if marker in src:
        return src

    old_top = """    const size_t reserve_bytes = parse_env_mb_bytes("MUSE_OPT_VRAM_RESERVE_MB");
    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn);"""

    new_top = f"""    const size_t reserve_bytes = parse_env_mb_bytes("MUSE_OPT_VRAM_RESERVE_MB");
    {marker}
    double min_hm_mb = 0.0;
    const char* min_hm_env = std::getenv("MUSE_OPT_HOST_MAPPED_MIN_MB");
    if (min_hm_env != nullptr && min_hm_env[0] != '\\0') {{
      const double parsed_min = std::strtod(min_hm_env, nullptr);
      if (parsed_min > 0.0) {{
        min_hm_mb = parsed_min;
      }}
    }}
    const bool too_small_for_hm = (min_hm_mb > 0.0 && size_mb < min_hm_mb);
    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn) && !too_small_for_hm;"""

    src = _replace_exact(src, old_top, new_top, "cuda_weight_cache.c5_hoist_min_hm")

    old_dup = """      double min_hm_mb = 0.0;
      const char* min_hm_env = std::getenv("MUSE_OPT_HOST_MAPPED_MIN_MB");
      if (min_hm_env != nullptr && min_hm_env[0] != '\\0') {
        const double parsed_min = std::strtod(min_hm_env, nullptr);
        if (parsed_min > 0.0) {
          min_hm_mb = parsed_min;
        }
      }
      const bool too_small_for_hm = (min_hm_mb > 0.0 && size_mb < min_hm_mb);
      if (reserve_bytes > 0 && !keep_in_vram && !too_small_for_hm) {"""

    new_dup = """      if (reserve_bytes > 0 && !keep_in_vram && !too_small_for_hm) {"""

    return _replace_exact(src, old_dup, new_dup, "cuda_weight_cache.c5_dedup_min_hm")


def patch_cuda_kv_pool_managed_fallback(src: str) -> str:
    marker = "// [muse-opt C5] MUSE_OPT_KV_MANAGED_FALLBACK pool-trim + managed fallback"
    if marker in src:
        return src

    old_alloc = """    if (error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      if (release_shared_cache(stream)) {
        error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
      }
    }
    if (error != cudaSuccess) {"""

    new_alloc = f"""    if (error == cudaErrorMemoryAllocation) {{
      (void)cudaGetLastError();
      if (release_shared_cache(stream)) {{
        error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
      }}
      {marker}
      if (error == cudaErrorMemoryAllocation) {{
        const char* fb_env = std::getenv("MUSE_OPT_KV_MANAGED_FALLBACK");
        if (fb_env != nullptr && fb_env[0] == '1') {{
          (void)cudaGetLastError();
          (void)cudaStreamSynchronize(stream);
          (void)cudaMemPoolTrimTo(pool, 0);
          error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
          if (error != cudaSuccess) {{
            (void)cudaGetLastError();
            error = cudaMallocManaged(&ptr, bytes);
            if (error == cudaSuccess) {{
              ET_LOG(
                  Error,
                  "[muse-opt C5] offgraph_kv managed fallback (%zu bytes)",
                  bytes);
            }}
          }}
        }}
      }}
    }}
    if (error != cudaSuccess) {{"""

    src = _replace_exact(src, old_alloc, new_alloc, "cuda_kv_pool.c5_managed_alloc")

    old_release = """  if (storage_pool_ != nullptr && ptr != nullptr) {
    const cudaError_t error = cudaFreeAsync(ptr, stream);"""

    new_release = """  if (storage_pool_ != nullptr && ptr != nullptr) {
    // [muse-opt C5] free managed KV fallback blocks via cudaFree
    const char* fb_env = std::getenv("MUSE_OPT_KV_MANAGED_FALLBACK");
    if (fb_env != nullptr && fb_env[0] == '1') {
      cudaPointerAttributes fb_attrs{};
      if (cudaPointerGetAttributes(&fb_attrs, ptr) == cudaSuccess) {
        if (fb_attrs.type == cudaMemoryTypeManaged) {
          (void)cudaStreamSynchronize(stream);
          (void)cudaFree(ptr);
          return;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
    const cudaError_t error = cudaFreeAsync(ptr, stream);"""

    return _replace_exact(src, old_release, new_release, "cuda_kv_pool.c5_managed_release")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c4().apply_all(root))

    exec_path = root / "backends/cuda/batching/cuda_executor.cpp"
    if not exec_path.is_file():
        raise FileNotFoundError(f"Missing target file: {exec_path}")
    orig_exec = exec_path.read_text(encoding="utf-8")
    upd_exec = patch_cuda_executor_prefill_chunk(orig_exec)
    if upd_exec != orig_exec:
        exec_path.write_text(upd_exec, encoding="utf-8")
        if exec_path not in modified:
            modified.append(exec_path)

    wc_path = root / "backends/cuda/runtime/cuda_weight_cache.cpp"
    if not wc_path.is_file():
        raise FileNotFoundError(f"Missing target file: {wc_path}")
    orig_wc = wc_path.read_text(encoding="utf-8")
    upd_wc = patch_cuda_weight_cache_min_mb_patterns(orig_wc)
    if upd_wc != orig_wc:
        wc_path.write_text(upd_wc, encoding="utf-8")
        if wc_path not in modified:
            modified.append(wc_path)

    kv_path = root / "backends/cuda/runtime/cuda_kv_pool.cpp"
    if not kv_path.is_file():
        raise FileNotFoundError(f"Missing target file: {kv_path}")
    orig_kv = kv_path.read_text(encoding="utf-8")
    upd_kv = patch_cuda_kv_pool_managed_fallback(orig_kv)
    if upd_kv != orig_kv:
        kv_path.write_text(upd_kv, encoding="utf-8")
        if kv_path not in modified:
            modified.append(kv_path)

    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c5] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
