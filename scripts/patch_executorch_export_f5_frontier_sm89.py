#!/usr/bin/env python3
"""Ada / Ampere (sm_89 / sm_86) F5 Frontier Export Patcher (`v1.3-frontier`).

Composes `scripts/patch_executorch_export_f3_frontier_sm89.py` with the 3
arch-agnostic `f4`/`f5` attention and export upgrades:
  1. `backends/cuda/triton/kernels/sdpa_varlen.py`:
     - `f4`: `TOP_B=192`, all-`m_tile` scoring, vectorized `TidalDecode-3L`
       select, vectorized `XAttention` select (`22.5x`), parallel sliding-window
       `sdpa_varlen_tree` (`num_splits=8` for `M <= 32`, `4` for `M > 32`).
     - `f5`: high-occupancy `SUB_M=8` `_sdpa_varlen_tree_merge_kernel`,
       `num_splits=64` on anchor layers (`M <= 32`), `32` sparse `M <= 16`,
       `16` sparse `M >= 32`, and `num_stages=3` on sliding-window BF16
       `sdpa_varlen_tree` (keeping `num_warps=4`).
  2. `examples/models/muse-glimmer/export/export_solo.py`:
     - `f4`: `TOP_B=192` initial TidalDecode block tensor.

Keeps Blackwell-only PTX (`quant_kv.py` `cvt.rn.f16x2.e2m1x2` and
`nvfp4_mxfp8` `lm_head`) completely excluded so `sm_89` and `sm_86` stay clean.

Usage:
  python3 scripts/patch_executorch_export_f5_frontier_sm89.py /opt/executorch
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
    f3_sm89 = _load_sibling("patch_executorch_export_f3_frontier_sm89")
    f4_sm120 = _load_sibling("patch_executorch_export_f4_frontier_sm120")
    f5_sm120 = _load_sibling("patch_executorch_export_f5_frontier_sm120")

    modified: list[pathlib.Path] = list(f3_sm89.apply_all(root))

    steps = [
        ("backends/cuda/triton/kernels/sdpa_varlen.py", f4_sm120.patch_sdpa_varlen_f4),
        ("examples/models/muse-glimmer/export/export_solo.py", f4_sm120.patch_export_solo_f4),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", f5_sm120.patch_sdpa_varlen_f5),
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
    print(f"[patch_executorch_export_f5_frontier_sm89] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
