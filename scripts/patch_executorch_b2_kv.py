#!/usr/bin/env python3
"""Track B2-2 patcher: extends patch_executorch_b2 with VRAM-budgeted offgraph_kv
speculative-doubling clamping in `backends/cuda/runtime/cuda_kv_pool.cpp`.

Controlled by env var `MUSE_OPT_KV_VRAM_BUDGET_MB` (default unset/0 = stock behavior).
When set to a positive integer MB value, `CudaKVPool::prepare()` clamps speculative
`rows_ * 2` doubling to `max(required_rows, min(rows_ * 2, budget_rows))` so the KV
pool never speculatively doubles past the configured VRAM budget while still allowing
exact `required_rows` growth.

Usage:
  python3 scripts/patch_executorch_b2_kv.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_b2():
    p = pathlib.Path(__file__).with_name("patch_executorch_b2.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_b2", p)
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
    marker = "// [muse-opt B2-2] MUSE_OPT_KV_VRAM_BUDGET_MB speculative growth clamp"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <algorithm>\n",
            "#include <algorithm>\n#include <cstdlib>\n",
            "cuda_kv_pool.include_cstdlib",
        )

    old_grow = """  if (required_rows > rows_ && rows_ < max_rows_) {
    const int64_t next = std::min<int64_t>(
        max_rows_, std::max<int64_t>(required_rows, rows_ * 2));
    ET_CHECK_OK_OR_RETURN_ERROR(grow(next, live_rows, stream));
  }"""

    new_grow = f"""  if (required_rows > rows_ && rows_ < max_rows_) {{
    int64_t target_rows = std::max<int64_t>(required_rows, rows_ * 2);
    {marker}
    const char* budget_env = std::getenv("MUSE_OPT_KV_VRAM_BUDGET_MB");
    if (budget_env != nullptr && budget_env[0] != '\\0') {{
      const long long budget_mb = std::strtoll(budget_env, nullptr, 10);
      if (budget_mb > 0) {{
        size_t bytes_per_row = 0;
        for (const Layer& layer : layers_) {{
          if (layer.growable) {{
            bytes_per_row += 2 * row_bytes(layer);
          }}
        }}
        if (bytes_per_row > 0) {{
          const int64_t budget_bytes = budget_mb * 1024LL * 1024LL;
          const int64_t raw_budget_rows =
              budget_bytes / static_cast<int64_t>(bytes_per_row);
          const int64_t budget_rows =
              std::max<int64_t>(1, raw_budget_rows / columns_) * columns_;
          if (target_rows > budget_rows) {{
            const int64_t clamped = std::max<int64_t>(required_rows, budget_rows);
            ET_LOG(
                Error,
                "offgraph_kv: clamping speculative growth %lld -> %lld rows (budget=%lld MiB, required=%lld)",
                static_cast<long long>(target_rows),
                static_cast<long long>(clamped),
                budget_mb,
                static_cast<long long>(required_rows));
            target_rows = clamped;
          }}
        }}
      }}
    }}
    const int64_t next = std::min<int64_t>(max_rows_, target_rows);
    ET_CHECK_OK_OR_RETURN_ERROR(grow(next, live_rows, stream));
  }}"""
    return _replace_exact(src, old_grow, new_grow, "cuda_kv_pool.prepare")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_b2().apply_all(root))
    kv_path = root / "backends/cuda/runtime/cuda_kv_pool.cpp"
    if not kv_path.is_file():
        raise FileNotFoundError(f"Missing target file: {kv_path}")
    orig = kv_path.read_text(encoding="utf-8")
    updated = patch_cuda_kv_pool(orig)
    if updated != orig:
        kv_path.write_text(updated, encoding="utf-8")
        modified.append(kv_path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_b2_kv] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
