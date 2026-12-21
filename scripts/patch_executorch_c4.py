#!/usr/bin/env python3
"""Track C4 patcher (KV chunked growth + smart 16 GB VRAM placement): extends
patch_executorch_c3 with two targeted fixes discovered from overnight logs:

1. `cuda_kv_pool.cpp` — chunked growth under `MUSE_OPT_KV_VRAM_BUDGET_MB`:
   In C2/C3/b2-kv, once `required_rows > budget_rows`, clamping `target_rows =
   max(required_rows, budget_rows)` caused a full 640 MiB KV realloc+copy on
   every verify step (+2 to +14 rows; 148+ reallocs in a single 16k request
   on `exp-16gb-c3-gen5`, `40.78 ms` vs `28.83 ms` on RTX 3090 `b2-kv`, and
   `cudaGraphLaunch out of memory` in `c3v2b`).
   Fix: quantize `required_rows` upward to a multiple of `MUSE_OPT_KV_GROW_STEP_MB`
   (default `64` MiB when unset/<=0, aligned to `columns_`), still bounded by
   `rows_ * 2` and `max_rows_`.

2. `cuda_weight_cache.cpp` — keep tiny metadata & pinned sub-models in VRAM:
   Under `MUSE_OPT_VRAM_RESERVE_MB`, C2/C3 spilled ~600+ tiny (<1 MiB) scalar
   scales, `inv_freq`, norms, `_lifted_tensor_constant*`, and all 5 `draft.*`
   layers to host-mapped PCIe zero-copy (freeing <1 MiB for tiny tensors while
   stalling kernel launches across PCIe).
   Adds two opt-in env vars (defaults unset = stock C2/C3 behavior):
     - `MUSE_OPT_HOST_MAPPED_MIN_MB`: minimum tensor size (float MiB) eligible
       for reserve-triggered host-mapped fallback (e.g. `1.0`).
     - `MUSE_OPT_KEEP_VRAM_PATTERNS`: comma-separated FQN substrings kept in VRAM
       during reserve-triggered fallback (e.g. `draft.`).
   True `cudaErrorMemoryAllocation` still falls back to host-mapped for safety.

Usage:
  python3 scripts/patch_executorch_c4.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c3():
    p = pathlib.Path(__file__).with_name("patch_executorch_c3.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c3", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_kv_pool_chunked(src: str) -> str:
    marker = "// [muse-opt C4] chunked KV growth step under budget clamp"
    if marker in src:
        return src

    old_clamp = """          if (target_rows > budget_rows) {
            const int64_t clamped = std::max<int64_t>(required_rows, budget_rows);
            ET_LOG(
                Error,
                "offgraph_kv: clamping speculative growth %lld -> %lld rows (budget=%lld MiB, required=%lld)",
                static_cast<long long>(target_rows),
                static_cast<long long>(clamped),
                budget_mb,
                static_cast<long long>(required_rows));
            target_rows = clamped;
          }"""

    new_clamp = f"""          if (target_rows > budget_rows) {{
            {marker}
            long long step_mb = 64;
            const char* step_env = std::getenv("MUSE_OPT_KV_GROW_STEP_MB");
            if (step_env != nullptr && step_env[0] != '\\0') {{
              const long long parsed_step = std::strtoll(step_env, nullptr, 10);
              if (parsed_step > 0) {{
                step_mb = parsed_step;
              }}
            }}
            const int64_t step_bytes = step_mb * 1024LL * 1024LL;
            const int64_t raw_step_rows = std::max<int64_t>(
                columns_, step_bytes / static_cast<int64_t>(bytes_per_row));
            const int64_t step_rows =
                std::max<int64_t>(1, raw_step_rows / columns_) * columns_;
            const int64_t quantized_req =
                ((required_rows + step_rows - 1) / step_rows) * step_rows;
            const int64_t clamped = std::min<int64_t>(
                target_rows, std::max<int64_t>(quantized_req, budget_rows));
            ET_LOG(
                Error,
                "offgraph_kv: clamping speculative growth %lld -> %lld rows (budget=%lld MiB, step=%lld MiB, required=%lld)",
                static_cast<long long>(target_rows),
                static_cast<long long>(clamped),
                budget_mb,
                step_mb,
                static_cast<long long>(required_rows));
            target_rows = clamped;
          }}"""

    return _replace_exact(src, old_clamp, new_clamp, "cuda_kv_pool.c4_chunked_growth")


def patch_cuda_weight_cache_smart_reserve(src: str) -> str:
    marker = "// [muse-opt C4] skip reserve-fallback for tiny tensors and keep patterns"
    if marker in src:
        return src

    old_reserve = """      if (reserve_bytes > 0) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
          if (free_bytes < reserve_bytes ||
              free_bytes - reserve_bytes < allocation_size) {"""

    new_reserve = f"""      {marker}
      const char* keep_vram_env = std::getenv("MUSE_OPT_KEEP_VRAM_PATTERNS");
      const bool keep_in_vram =
          matches_csv_patterns(keep_vram_env, entry.fqn);
      double min_hm_mb = 0.0;
      const char* min_hm_env = std::getenv("MUSE_OPT_HOST_MAPPED_MIN_MB");
      if (min_hm_env != nullptr && min_hm_env[0] != '\\0') {{
        const double parsed_min = std::strtod(min_hm_env, nullptr);
        if (parsed_min > 0.0) {{
          min_hm_mb = parsed_min;
        }}
      }}
      const bool too_small_for_hm = (min_hm_mb > 0.0 && size_mb < min_hm_mb);
      if (reserve_bytes > 0 && !keep_in_vram && !too_small_for_hm) {{
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {{
          if (free_bytes < reserve_bytes ||
              free_bytes - reserve_bytes < allocation_size) {{"""

    return _replace_exact(src, old_reserve, new_reserve, "cuda_weight_cache.c4_smart_reserve")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c3().apply_all(root))

    kv_path = root / "backends/cuda/runtime/cuda_kv_pool.cpp"
    if not kv_path.is_file():
        raise FileNotFoundError(f"Missing target file: {kv_path}")
    orig_kv = kv_path.read_text(encoding="utf-8")
    upd_kv = patch_cuda_kv_pool_chunked(orig_kv)
    if upd_kv != orig_kv:
        kv_path.write_text(upd_kv, encoding="utf-8")
        if kv_path not in modified:
            modified.append(kv_path)

    wc_path = root / "backends/cuda/runtime/cuda_weight_cache.cpp"
    if not wc_path.is_file():
        raise FileNotFoundError(f"Missing target file: {wc_path}")
    orig_wc = wc_path.read_text(encoding="utf-8")
    upd_wc = patch_cuda_weight_cache_smart_reserve(orig_wc)
    if upd_wc != orig_wc:
        wc_path.write_text(upd_wc, encoding="utf-8")
        if wc_path not in modified:
            modified.append(wc_path)

    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c4] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
