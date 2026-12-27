#!/usr/bin/env python3
"""Phase 4 Blackwell (sm_120) F6 Frontier Export Patcher (`v1.4` staging).

Extends `scripts/patch_executorch_export_f5_frontier_sm120.py` with the ONLY
verified same-host Triton 3.9 winner from `exp-5090-f6-val` +
`exp-5090-f5-vs-f6-ab`:

  - `backends/cuda/triton/kernels/sdpa_varlen.py` (`sdpa_varlen_tree` `W=2048`):
    Use `block_m = 32` (`M > 16`) / `16` (`M <= 16`) and `num_splits = 4` for
    sliding-window (`window > 0`), replacing `f4`'s `block_m = 64, num_splits = 8`.
    Measured on RTX 5090 (`nsys` `mid80`):
      - `_sdpa_varlen_tree_split_kernel`: `55.05 ms (37.3 us med)` -> `35.35 ms (23.8 us med)` (`-19.7 ms`, `1.57x` faster raw even on a throttled host!)
      - `_sdpa_varlen_tree_merge_kernel`: `10.28 ms (3.4 us med)` -> `9.78 ms (2.5 us med)` (`-0.50 ms`)
      - Same-host locked-clock RTX 5090 A/B (`400W / 2515 MHz`): `tree32` `-0.37 to -0.55 ms/step`.

Note on reverted GEMM pins:
  The earlier Triton 3.6 cold-L2 tile overrides for `_gate_up_to_nvfp4`,
  `down_proj` `_w4a4`, `_w4a16_permute`, and `lm_head` `_mxfp8_gemm` were
  intentionally REMOVED after the same-host RTX 5090 A/B showed the `M=16`
  pins regressed `lin16` by `+0.53 to +0.57 ms/step` under Triton 3.9 AOTI
  export. Pure Triton tile-pinning has hit diminishing returns on RTX 5090;
  the next major short-window jump requires a custom CUTLASS `tcgen05` op.

Usage:
  python3 scripts/patch_executorch_export_f6_frontier_sm120.py /opt/executorch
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


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_sdpa_varlen_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] sliding-window W=2048 split=4 + BM=32/16 (1.57x raw / -0.50 ms/step)"
    if marker in src:
        return src

    return _replace_exact(
        src,
        """    block_m = 64
    block_n = 64 if D <= 128 else 32
    # [muse-opt F4.1-SM120] parallelize sliding-window tree attention (fixes +7ms at M=32/64 >2K!)
    num_splits = (8 if M <= 32 else 4) if window > 0 else 8""",
        f"""    {marker}
    block_m = (32 if M > 16 else 16) if (window > 0 and M <= 32) else 64
    block_n = 64 if D <= 128 else 32
    num_splits = 4 if window > 0 else 8""",
        "sdpa_varlen.f6_sw_splits",
    )


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f5 = _load_sibling("patch_executorch_export_f5_frontier_sm120")
    modified: list[pathlib.Path] = list(f5.apply_all(root))

    p = root / "backends/cuda/triton/kernels/sdpa_varlen.py"
    orig = p.read_text(encoding="utf-8")
    upd = patch_sdpa_varlen_f6(orig)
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
    print(f"[patch_executorch_export_f6_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
