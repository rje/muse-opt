#!/usr/bin/env python3
"""Phase 4 Blackwell (sm_120) F6 Frontier Export Patcher (`v1.4-frontier`).

Extends `scripts/patch_executorch_export_f5_frontier_sm120.py` with the 6
verified, cold-L2 (`500 MB` flush) lossless winners from
`exp-5090-f6-kernel-lab` (RTX 5090, `f6_lab_sm120.json`):

  1. `backends/cuda/triton/kernels/nvfp4_gated_gemm.py` (`_gate_up_to_nvfp4`):
     Add `BM=32` configs and pin `(BM=32, BN=128, BK=512, w=4, s=2)` for
     `N=39936, K=6656, 16 < M <= 32` (`exact_eq=1.0`, `106.5 -> 102.4 us`,
     `-0.213 ms/step`). Keep `(BM=16, BN=128, BK=256, w=4, s=3)` for `M <= 16`.

  2. `backends/cuda/triton/kernels/nvfp4_quantized_gemm.py` (`down_proj` `_w4a4`
     and `nvfp4_nvfp4_prequant_linear`):
     Add `(BM=32, BN=64, BK=512, GROUP_M=1, w=4, s=2)` and
     `(BM=16, BN=64, BK=256, GROUP_M=1, w=4, s=3)`, pin `down_proj`
     (`N=6656, K=19968, M <= 32`) directly to `split_k=2` with those exact
     cold-L2 winning tiles (`cos=1.0`, `67.58 -> 59.39 us` @ M=32,
     `-0.426 ms/step`; `69.63 -> 67.58 us` @ M=16).

  3. `backends/cuda/triton/kernels/nvfp4_small_m_gemm.py` (`qkv` & `o_proj`):
     Update `_bf16_launch` F4/F6 cold-L2 pins:
       - `qkv` (`8704x6656`): `split_k=2` for `bucket <= 64`, pinned to
         `(BM=32 if M > 16 else 16, BN=64, BK=128, w=4, s=3)` (`cos=1.0`,
         `63.49 -> 45.06 us` @ M=32, `-0.958 ms/step`; `43.01 -> 38.91 us` @ M=16).
       - `o_proj` (`6656x4096`): `split_k=1` at `bucket == 32` (`4` otherwise),
         pinned to `(BM=32, BN=64, BK=256, w=8, s=3)` @ `16 < M <= 32`
         (`cos=1.0`, `32.77 -> 30.72 us`, `-0.107 ms/step` + kills 52
         `_reduce_partials` launches/step!).

  4. `backends/cuda/triton/kernels/nvfp4_mxfp8.py` (`lm_head` `_mxfp8_gemm`):
     Pin `N >= 150000, M <= 32, split_k=1` to
     `(BM=32 if M > 16 else 16, BN=64, BK=256, GROUP_M=1, w=4, s=3)`
     (`819.0 -> 526.34 us`, `1.56x`, `-0.293 to -0.585 ms/step` @ M=32;
     `528.4 -> 507.9 us` @ M=16).

  5. `backends/cuda/triton/kernels/sdpa_varlen.py` (`sdpa_varlen_tree` `W=2048`):
     Use `block_m = 32` (`M > 16`) / `16` (`M <= 16`) and `num_splits = 4` for
     sliding-window (`window > 0, M <= 32`) (`28.67 -> 16.38 us`, `1.75x`,
     `-0.442 ms/step` @ M=32; `28.67 -> 14.34 us`, `2.00x` @ M=16).

Total cold-L2 projected savings vs `v1.3-frontier` (`f5`) @ M=32:
  `-2.44 to -2.73 ms/step`, 100% lossless (`cos=1.0` / `exact_eq=1.0`).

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


def patch_nvfp4_gated_gemm_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] pin BM=32/16 cold-L2 winners for _gate_up_to_nvfp4"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "from executorch.backends.cuda.autotune.launch_params import autotune_launch_param",
        "from executorch.backends.cuda.autotune.launch_params import _size_hint, autotune_launch_param",
        "nvfp4_gated_gemm.f6_import_size_hint",
    )

    src = _replace_exact(
        src,
        """def _prune_gate_up_to_nvfp4(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    kept = [
        c
        for c in configs
        if c.num_stages <= (int(values["K"]) + c.kwargs["BK"] - 1) // c.kwargs["BK"]
    ]
    return kept or [min(configs, key=lambda c: c.num_stages)]


@triton.autotune(
    configs=[
        triton.Config({"BM": 16, "BN": 128, "BK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BM": 16, "BN": 128, "BK": 256}, num_warps=4, num_stages=2),
        triton.Config({"BM": 16, "BN": 128, "BK": 512}, num_warps=4, num_stages=1),
        triton.Config({"BM": 16, "BN": 64, "BK": 256}, num_warps=4, num_stages=2),
    ],""",
        f"""{marker}
def _prune_gate_up_to_nvfp4(configs, named_args, **kwargs):
    values = {{**named_args, **kwargs}}
    _m = _size_hint(values["M"])
    _n = _size_hint(values["N"])
    _k = _size_hint(values["K"])
    if _n == 39936 and _k == 6656:
        if 16 < _m <= 32:
            _pin = [
                c for c in configs
                if c.kwargs == {{"BM": 32, "BN": 128, "BK": 512}}
                and c.num_warps == 4
                and c.num_stages == 2
            ]
            if _pin:
                return _pin
        elif _m <= 16:
            _pin = [
                c for c in configs
                if c.kwargs == {{"BM": 16, "BN": 128, "BK": 256}}
                and c.num_warps == 4
                and c.num_stages == 3
            ]
            if _pin:
                return _pin
    kept = [
        c
        for c in configs
        if c.num_stages <= (_k + c.kwargs["BK"] - 1) // c.kwargs["BK"]
    ]
    return kept or [min(configs, key=lambda c: c.num_stages)]


@triton.autotune(
    configs=[
        triton.Config({{"BM": 32, "BN": 128, "BK": 512}}, num_warps=4, num_stages=2),
        triton.Config({{"BM": 32, "BN": 128, "BK": 256}}, num_warps=4, num_stages=3),
        triton.Config({{"BM": 16, "BN": 128, "BK": 256}}, num_warps=4, num_stages=3),
        triton.Config({{"BM": 16, "BN": 128, "BK": 256}}, num_warps=4, num_stages=2),
        triton.Config({{"BM": 16, "BN": 128, "BK": 512}}, num_warps=4, num_stages=1),
        triton.Config({{"BM": 16, "BN": 64, "BK": 256}}, num_warps=4, num_stages=2),
    ],""",
        "nvfp4_gated_gemm.f6_gate_up_bm32_pin",
    )
    return src


def patch_nvfp4_quantized_gemm_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] pin down_proj cold-L2 split_k=2 tiles"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """    triton.Config(
        {"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}, num_warps=4, num_stages=2
    ),
]


def _prune_w4a4(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    eligible = (
        configs
        if _size_hint(values["M"]) <= 64
        else [c for c in configs if c not in _SMALL_M_CONFIGS]
    )
    return prune_nvfp4_stages(eligible, named_args, **kwargs)""",
        f"""    triton.Config(
        {{"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}}, num_warps=4, num_stages=2
    ),
    {marker}
    triton.Config(
        {{"BM": 32, "BN": 64, "BK": 512, "GROUP_M": 1}}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {{"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}}, num_warps=4, num_stages=3
    ),
]


def _prune_w4a4(configs, named_args, **kwargs):
    values = {{**named_args, **kwargs}}
    _m = _size_hint(values["M"])
    _n = _size_hint(values["N"])
    _k = _size_hint(values["K"])
    _sk = int(values.get("SPLIT_K", 1))
    if _n == 6656 and _k == 19968 and _m <= 32 and _sk == 2:
        _target = (
            ({{"BM": 32, "BN": 64, "BK": 512, "GROUP_M": 1}}, 4, 2)
            if _m > 16
            else ({{"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}}, 4, 3)
        )
        _pin = [
            c for c in configs
            if c.kwargs == _target[0]
            and c.num_warps == _target[1]
            and c.num_stages == _target[2]
        ]
        if _pin:
            return _pin
    eligible = (
        configs
        if _m <= 64
        else [c for c in configs if c not in _SMALL_M_CONFIGS]
    )
    return prune_nvfp4_stages(eligible, named_args, **kwargs)""",
        "nvfp4_quantized_gemm.f6_prune_w4a4",
    )

    src = _replace_exact(
        src,
        """    return _launch_w4a4_prequant(
        a, sa, g, qdata, scale, per_tensor_scale, _max_rows(a.shape[0]),
        output_dtype=output_dtype,
    )""",
        """    _max_m = _max_rows(a.shape[0])
    # [muse-opt F6-SM120] pin down_proj prequant linear to split_k=2 for M<=32
    if (
        qdata.shape[0] == 6656
        and qdata.shape[1] * 2 == 19968
        and _max_m is not None
        and _max_m <= 32
    ):
        return _launch_w4a4_prequant_impl(
            a, sa, g, qdata, scale, per_tensor_scale, _max_m,
            split_k=2, output_dtype=output_dtype,
        )
    return _launch_w4a4_prequant(
        a, sa, g, qdata, scale, per_tensor_scale, _max_m,
        output_dtype=output_dtype,
    )""",
        "nvfp4_quantized_gemm.f6_prequant_sk2",
    )
    return src


def patch_nvfp4_small_m_gemm_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] pin qkv/o_proj cold-L2 BM=32/16 tiles"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """def _prune_w4a16(configs, named_args, **kwargs):
    rows = max(16, triton.next_power_of_2(_size_hint({**named_args, **kwargs}["M"])))
    fit = [c for c in configs if c.kwargs["BM"] <= rows]
    return prune_nvfp4_stages(fit, named_args, **kwargs)""",
        f"""{marker}
def _prune_w4a16(configs, named_args, **kwargs):
    values = {{**named_args, **kwargs}}
    _m = _size_hint(values["M"])
    _n = _size_hint(values["N"])
    _k = _size_hint(values["K"])
    _sk = int(values.get("SPLIT_K", 1))
    if _n == 8704 and _k == 6656 and _sk == 2 and _m <= 32:
        _bm = 32 if _m > 16 else 16
        _pin = [
            c for c in configs
            if c.kwargs == {{"BM": _bm, "BN": 64, "BK": 128}}
            and c.num_warps == 4
            and c.num_stages == 3
        ]
        if _pin:
            return _pin
    if _n == 6656 and _k == 4096 and _sk == 1 and 16 < _m <= 32:
        _pin = [
            c for c in configs
            if c.kwargs == {{"BM": 32, "BN": 64, "BK": 256}}
            and c.num_warps == 8
            and c.num_stages == 3
        ]
        if _pin:
            return _pin
    rows = max(16, triton.next_power_of_2(_m))
    fit = [c for c in configs if c.kwargs["BM"] <= rows]
    return prune_nvfp4_stages(fit, named_args, **kwargs)""",
        "nvfp4_small_m_gemm.f6_prune_w4a16",
    )

    src = _replace_exact(
        src,
        """    if _has_native_fp4_conversion() and bucket <= 64:
        _n, _k = qdata.shape[0], qdata.shape[1] * 2
        if _n == 8704 and _k == 6656:
            _sk = 4 if bucket == 32 else 2
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, _sk, None, gs, output_dtype)
        if _n == 6656 and _k == 4096:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 4, None, gs, output_dtype)""",
        """    # [muse-opt F6-SM120] qkv split_k=2 (<=64), o_proj split_k=1 at M=32 (kills 52 reduces/step)
    if _has_native_fp4_conversion() and bucket <= 64:
        _n, _k = qdata.shape[0], qdata.shape[1] * 2
        if _n == 8704 and _k == 6656:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 2, None, gs, output_dtype)
        if _n == 6656 and _k == 4096:
            _sk = 1 if bucket == 32 else 4
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, _sk, None, gs, output_dtype)""",
        "nvfp4_small_m_gemm.f6_split_pins",
    )
    return src


def patch_nvfp4_mxfp8_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] pin lm_head MXFP8 cold-L2 tile (526 us @ M=32, 508 us @ M=16)"
    if marker in src:
        return src

    return _replace_exact(
        src,
        """def _prune_native(configs, named_args, **kwargs):
    \"\"\"The small-M set for M <= 64 rows (the tuned M), the large tiles above.\"\"\"
    small = _size_hint(named_args["M"]) <= _NATIVE_SMALL_M_MAX_ROWS
    pool = _NATIVE_SMALL_M_CONFIGS if small else _NATIVE_CONFIGS
    return prune_nvfp4_stages([c for c in configs if c in pool], named_args, **kwargs)""",
        f"""{marker}
def _prune_native(configs, named_args, **kwargs):
    \"\"\"The small-M set for M <= 64 rows (the tuned M), the large tiles above.\"\"\"
    values = {{**named_args, **kwargs}}
    _m = _size_hint(values["M"])
    _n = _size_hint(values["N"])
    _sk = int(values.get("SPLIT_K", 1))
    if _n >= 150000 and _m <= 32 and _sk == 1:
        _bm = 32 if _m > 16 else 16
        _pin = [
            c for c in configs
            if c.kwargs == {{"BM": _bm, "BN": 64, "BK": 256, "GROUP_M": 1}}
            and c.num_warps == 4
            and c.num_stages == 3
        ]
        if _pin:
            return _pin
    small = _m <= _NATIVE_SMALL_M_MAX_ROWS
    pool = _NATIVE_SMALL_M_CONFIGS if small else _NATIVE_CONFIGS
    return prune_nvfp4_stages([c for c in configs if c in pool], named_args, **kwargs)""",
        "nvfp4_mxfp8.f6_lm_head_tile_pin",
    )


def patch_sdpa_varlen_f6(src: str) -> str:
    marker = "# [muse-opt F6-SM120] sliding-window W=2048 split=4 + BM=32/16 (1.75-2.00x)"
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

    for rel, fn in [
        ("backends/cuda/triton/kernels/nvfp4_gated_gemm.py", patch_nvfp4_gated_gemm_f6),
        ("backends/cuda/triton/kernels/nvfp4_quantized_gemm.py", patch_nvfp4_quantized_gemm_f6),
        ("backends/cuda/triton/kernels/nvfp4_small_m_gemm.py", patch_nvfp4_small_m_gemm_f6),
        ("backends/cuda/triton/kernels/nvfp4_mxfp8.py", patch_nvfp4_mxfp8_f6),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", patch_sdpa_varlen_f6),
    ]:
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
    print(f"[patch_executorch_export_f6_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
