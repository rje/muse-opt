#!/usr/bin/env python3
"""workers/c20 — Honor MUSE_OPT_SAM_PREEMPT_LEN on linear SAM fallback too.

Extends `scripts/patch_executorch_c19.py`:
  1. Parse `MUSE_OPT_SAM_PREEMPT_LEN` whenever `sam_decoding_` is enabled
     (outside `if (sam_in_tree_)`), keeping default `8` for backwards
     compatibility.
  2. In the linear fallback branch (`frontier > tree_max_frontier_`), trigger
     `SAM-31` (`forward_32`) when `best_len >= std::max(4, sam_preempt_len_)`
     instead of hardcoded `best_len >= 8`.

Usage:
  python3 scripts/patch_executorch_c20.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c19():
    p = pathlib.Path(__file__).with_name("patch_executorch_c19.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c19", p)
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


def patch_dflash_cpp_c20(src: str) -> str:
    marker = "// [muse-opt C20] honor MUSE_OPT_SAM_PREEMPT_LEN on linear SAM fallback"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """    if (sam_in_tree_) {
      const char* spl = std::getenv("MUSE_OPT_SAM_PREEMPT_LEN");
      if (spl && spl[0] != '\\0') {
        sam_preempt_len_ = std::max(0, std::atoi(spl));
      } else {
        sam_preempt_len_ = 8;
      }
      ET_LOG(
          Error,
          "[muse-opt C16] SAM-in-Tree ENABLED (branch=%d, min_match=%d, shared_pool=%d, preempt_len=%d)",
          sam_tree_branch_,
          sam_min_match_,
          sam_shared_pool_ ? 1 : 0,
          sam_preempt_len_);
    }""",
        f"""    {marker}
    {{
      const char* spl = std::getenv("MUSE_OPT_SAM_PREEMPT_LEN");
      if (spl && spl[0] != '\\0') {{
        sam_preempt_len_ = std::max(0, std::atoi(spl));
      }} else {{
        sam_preempt_len_ = 8;
      }}
    }}
    if (sam_in_tree_) {{
      ET_LOG(
          Error,
          "[muse-opt C16] SAM-in-Tree ENABLED (branch=%d, min_match=%d, shared_pool=%d, preempt_len=%d)",
          sam_tree_branch_,
          sam_min_match_,
          sam_shared_pool_ ? 1 : 0,
          sam_preempt_len_);
    }}""",
        "dflash_cpp.c20_parse_preempt_len",
    )

    src = _replace_exact(
        src,
        """          } else if (sam_max_proposals_ >= 31 && best_len >= 8 &&
                     avail >= 31 && room >= 31) {""",
        """          } else if (sam_max_proposals_ >= 31 &&
                     best_len >= std::max(4, sam_preempt_len_) &&
                     avail >= 31 && room >= 31) {""",
        "dflash_cpp.c20_linear_preempt_len",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c19 = _load_c19()
    modified: list[pathlib.Path] = list(c19.apply_all(root))

    for rel in (
        "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
        "src/executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
    ):
        p = root / rel
        if not p.exists():
            continue
        orig = p.read_text(encoding="utf-8")
        upd = patch_dflash_cpp_c20(orig)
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
    print(f"[patch_executorch_c20] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
