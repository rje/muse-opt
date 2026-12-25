#!/usr/bin/env python3
"""Ada / Ampere (sm_89 / sm_86) F3 Frontier Export Patcher.

Composes:
  1. `scripts/patch_executorch_export_f2_sm89.py` (arch-agnostic across sm_86/sm_89:
     QAT 8da4w target, fq4_w4a16 drafter, folded post_attn_norm + residual + mlp.norm +
     INT8 per-token act quant, and INT8 W8A16 DFlashGroupedConv kernel_projection).
  2. The 6 arch-agnostic tree-verify patchers from `scripts/patch_executorch_export_f2_tree_sm120.py`
     (`forward_tree_{M}`, `sdpa_varlen_tree` with native `q4_gs32_zpf16` & BF16 `_load_kv_tile`).
  3. The 6 arch-agnostic F3 patchers from `scripts/patch_executorch_export_f3_frontier_sm120.py`
     (widened DFlash verifiers max width 32 for SAM-Decoding, TidalDecode-3L sparse global
     decode, and XAttention antidiagonal stride-8 sparse global prefill).

Usage:
  python3 scripts/patch_executorch_export_f3_frontier_sm89.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f2_sm89 = _load_sibling("patch_executorch_export_f2_sm89")
    f2_tree = _load_sibling("patch_executorch_export_f2_tree_sm120")
    f3_sm120 = _load_sibling("patch_executorch_export_f3_frontier_sm120")

    modified: list[pathlib.Path] = list(f2_sm89.apply_all(root))

    steps = [
        ("extension/llm/cache/update_and_attend.py", f2_tree.patch_update_and_attend),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", f2_tree.patch_sdpa_varlen),
        ("backends/cuda/passes/lower_offgraph_kv.py", f2_tree.patch_lower_offgraph_kv),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", f2_tree.patch_muse_cuda_source_transforms),
        ("examples/models/muse-glimmer/export/export_solo.py", f2_tree.patch_export_solo),
        ("examples/models/muse-glimmer/export/export_dflash.py", f2_tree.patch_export_dflash),
        ("extension/llm/cache/update_and_attend.py", f3_sm120.patch_update_and_attend_f3),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", f3_sm120.patch_sdpa_varlen_f3),
        ("backends/cuda/passes/lower_offgraph_kv.py", f3_sm120.patch_lower_offgraph_kv_f3),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", f3_sm120.patch_muse_cuda_source_transforms_f3),
        ("examples/models/muse-glimmer/export/export_solo.py", f3_sm120.patch_export_solo_f3),
        ("examples/models/muse-glimmer/export/export_dflash.py", f3_sm120.patch_export_dflash_f3),
    ]
    for rel, fn in steps:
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
    print(f"[patch_executorch_export_f3_frontier_sm89] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
