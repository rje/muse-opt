#!/usr/bin/env python3
"""Phase 3 Blackwell (sm_120) F5 Frontier Export Patcher (`v1.3-frontier`).

Extends `scripts/patch_executorch_export_f4_frontier_sm120.py` with the verified
exact-shape (`D=128`, `H_q=32`, `H_kv=2`, `lm_head N=201088, K=6656`) winners
from local RTX 5080 microbenchmarking (`bench_f5_exact_shapes_sm120.py`):

  1. `backends/cuda/triton/kernels/quant_kv.py`:
     Bit-exact (`0` value / `0` bit mismatches across all 256 bytes x 127 E4M3
     scales and inside `D=128` SDPA) fused Blackwell PTX `_load_nvfp4_tile`
     (`cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` + `cvt.rn.bf16.f16`) preserving
     `tl.reduce(q[:, :, None], 2, _first)` MMA layout invariance. Gated behind
     `_NATIVE_FP4_KV` (`sm >= 10`, non-HIP) so older GPUs stay untouched.
     Speeds up 480K anchor SDPA by `1.41-1.45x` and 12K sparse SDPA by `1.24x`.

  2. `backends/cuda/triton/kernels/sdpa_varlen.py`:
     - High-occupancy `_sdpa_varlen_tree_merge_kernel` (`SUB_M=8`, grid
       `(n_m_tiles * (block_m // 8), Hkv)`, `1.62-2.29x` faster on `D=128`,
       `max_abs = 0.000000`).
     - `sdpa_varlen_tidal`: `num_splits=64` for anchor layers (`tidal_mode == 1`,
       `M <= 32`), `32` for sparse `M <= 16`, `16` for sparse `M == 32` / `M > 32`;
       keeps `num_warps=4` (45% faster than `nw=8` on `D=128`) and `num_stages=2`.
     - `sdpa_varlen_tree`: `num_stages=3` (keeping `num_warps=4`) for faster
       sliding-window BF16 `W=2048` attention (`1.15x` on `D=128, M=32`).

  3. `backends/cuda/triton/kernels/nvfp4_mxfp8.py` + `nvfp4_dispatch.py`:
     - Fold `mult = c * (p * 0.5)` inside `_nvfp4_to_mxfp8` (1 FP32 mul/elem
       instead of 3 when `not GS`, bit-exact `max=0.00000`, `1.27-1.32x` faster
       on `lm_head M=32`, `1.06x` on `M=16`).
     - Pin `split_k=1` on `MUSE_OPT_LM_HEAD_MXFP8=1` (`w.shape[0] >= 150000`)
       so `lm_head` never picks `split_k > 1` on warm L2 (`528-551 us` roofline
       on RTX 5090 vs `612-855 us` in `v1.2-frontier`).

Note: Dynamic-W4A4 `DFlashMLP` `gate_up` was evaluated and intentionally
EXCLUDED (`cos=0.99095 < 0.992` threshold); `f4`'s clamped-FP16 kernel stays.

Usage:
  python3 scripts/patch_executorch_export_f5_frontier_sm120.py /opt/executorch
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


def patch_quant_kv_f5(src: str) -> str:
    marker = "# [muse-opt F5-SM120] fused PTX NVFP4 KV decode"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """_BF16 = tl.constexpr(KV_FORMAT_BF16)
_Q4_GS32_ZPF16 = tl.constexpr(KV_FORMAT_Q4_GS32_ZPF16)
_NVFP4 = tl.constexpr(KV_FORMAT_NVFP4)""",
        f"""_BF16 = tl.constexpr(KV_FORMAT_BF16)
_Q4_GS32_ZPF16 = tl.constexpr(KV_FORMAT_Q4_GS32_ZPF16)
_NVFP4 = tl.constexpr(KV_FORMAT_NVFP4)
{marker}
_NATIVE_FP4_KV = tl.constexpr(
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 10
)""",
        "quant_kv.f5_native_flag",
    )

    src = _replace_exact(
        src,
        """    s = tl.load(
        rows + D // 2 + tl.arange(0, D // 16)[None, :],
        mask=n_valid[:, None],
        other=0,
    ).to(tl.uint32)
    # Non-negative E4M3 bytes below 0x7F (the store clamps at 448) to fp32.
    normal = (((s & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    scale = tl.where(((s >> 3) & 15) == 0, (s & 7).to(tl.float32) * 2.0**-9, normal)
    # [BLOCK_N, D/16] -> [BLOCK_N, D/2]: each scale spans 8 code bytes.
    scale = tl.broadcast_to(scale[:, :, None], (BLOCK_N, D // 16, 8))
    scale = scale.reshape((BLOCK_N, D // 2))
    # The identity reduction keeps the MMA operand layout of a BF16 tile, as
    # in _load_q4_gs32_zpf16_tile.
    qi = tl.reduce(q[:, :, None], 2, _first).to(tl.uint32)
    lo = (_e2m1_bf16_bits(qi & 15) << 16).to(tl.float32, bitcast=True)
    hi = (_e2m1_bf16_bits(qi >> 4) << 16).to(tl.float32, bitcast=True)
    lo = (lo * scale).to(tl.bfloat16)
    hi = (hi * scale).to(tl.bfloat16)
    return tl.join(lo, hi).reshape((BLOCK_N, D))""",
        """    s_raw = tl.load(
        rows + D // 2 + tl.arange(0, D // 16)[None, :],
        mask=n_valid[:, None],
        other=0,
    )
    # The identity reduction keeps the MMA operand layout of a BF16 tile, as
    # in _load_q4_gs32_zpf16_tile.
    qi = tl.reduce(q[:, :, None], 2, _first).to(tl.uint32)
    if _NATIVE_FP4_KV:
        # Fused Blackwell PTX: E2M1x2 -> F16x2 -> mul E4M3(F16) -> BF16x2.
        # Avoids Triton 3.6 inline_asm->fp16 bitcast layout bug; bit-exact (0 diffs).
        sf_h = s_raw.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        sf = tl.broadcast_to(sf_h[:, :, None], (BLOCK_N, D // 16, 8)).reshape(
            (BLOCK_N, D // 2)
        )
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; .reg .b32 f16p, sfp; .reg .b16 h0, h1, b0, b1; "
            "mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 f16p, tmp; "
            "mov.b32 sfp, {$2, $2}; mul.rn.f16x2 f16p, f16p, sfp; "
            "mov.b32 {h0, h1}, f16p; cvt.rn.bf16.f16 b0, h0; cvt.rn.bf16.f16 b1, h1; "
            "mov.b32 $0, {b0, b1}; }",
            constraints="=r,r,h",
            args=[qi, sf],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        lo = (packed & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = (packed >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        return tl.join(lo, hi).reshape((BLOCK_N, D))
    else:
        s = s_raw.to(tl.uint32)
        # Non-negative E4M3 bytes below 0x7F (the store clamps at 448) to fp32.
        normal = (((s & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
        scale = tl.where(((s >> 3) & 15) == 0, (s & 7).to(tl.float32) * 2.0**-9, normal)
        # [BLOCK_N, D/16] -> [BLOCK_N, D/2]: each scale spans 8 code bytes.
        scale = tl.broadcast_to(scale[:, :, None], (BLOCK_N, D // 16, 8))
        scale = scale.reshape((BLOCK_N, D // 2))
        lo = (_e2m1_bf16_bits(qi & 15) << 16).to(tl.float32, bitcast=True)
        hi = (_e2m1_bf16_bits(qi >> 4) << 16).to(tl.float32, bitcast=True)
        lo = (lo * scale).to(tl.bfloat16)
        hi = (hi * scale).to(tl.bfloat16)
        return tl.join(lo, hi).reshape((BLOCK_N, D))""",
        "quant_kv.f5_load_nvfp4_tile",
    )
    return src


def patch_sdpa_varlen_f5(src: str) -> str:
    marker = "# [muse-opt F5-SM120] high-occupancy SUB_M=8 tree merge"
    if marker in src:
        return src

    # 1. Sub-tile _sdpa_varlen_tree_merge_kernel with SUB_M=8 (1.62-2.29x on D=128).
    src = _replace_exact(
        src,
        """@triton.jit
def _sdpa_varlen_tree_merge_kernel(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    O_ptr,
    stride_oh,
    stride_ot,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    m_tile = tl.program_id(0)
    h_kv = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)""",
        f"""{marker}
@triton.jit
def _sdpa_varlen_tree_merge_kernel(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    O_ptr,
    stride_oh,
    stride_ot,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    SUB_M: tl.constexpr = 8,
):
    N_SUB_M: tl.constexpr = BLOCK_M // SUB_M
    pid0 = tl.program_id(0)
    m_tile = pid0 // N_SUB_M
    sub_m = pid0 % N_SUB_M
    h_kv = tl.program_id(1)
    offs_m = sub_m * SUB_M + tl.arange(0, SUB_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.full([SUB_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([SUB_M], dtype=tl.float32)
    acc = tl.zeros([SUB_M, HEAD_DIM], dtype=tl.float32)""",
        "sdpa_varlen.f5_merge_kernel",
    )

    # 2. Update sdpa_varlen_tree split kernel to num_stages=3 (keep num_warps=4) and SUB_M=8 merge launch.
    src = _replace_exact(
        src,
        """        ROW_WIDTH=row_width,
        num_warps=4,
    )
    if num_splits > 1:
        wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles, Hkv)](
            o_part,
            m_part,
            l_part,
            out,
            out.stride(1),
            out.stride(2),
            M_TOKENS=M,
            NUM_SPLITS=num_splits,
            BLOCK_M=block_m,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            num_warps=4,
        )""",
        """        ROW_WIDTH=row_width,
        num_warps=4,
        num_stages=3,
    )
    if num_splits > 1:
        wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles * (block_m // 8), Hkv)](
            o_part,
            m_part,
            l_part,
            out,
            out.stride(1),
            out.stride(2),
            M_TOKENS=M,
            NUM_SPLITS=num_splits,
            BLOCK_M=block_m,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            SUB_M=8,
            num_warps=4,
        )""",
        "sdpa_varlen.f5_tree_launches",
    )

    # 3. sdpa_varlen_tidal: split policy (anchor=64, sparse M<=16=32, M=32=16, M>32=16).
    src = _replace_exact(
        src,
        "    num_splits = 32 if M <= 32 else 16",
        """    # [muse-opt F5-SM120] anchor=64 splits (1.41-1.45x at 480K), sparse=32 (M<=16) / 16 (M>=32)
    num_splits = (64 if tidal_mode == 1 else (32 if M <= 16 else 16)) if M <= 32 else 16""",
        "sdpa_varlen.f5_tidal_splits",
    )

    # 4. Update sdpa_varlen_tidal split num_stages=2 (num_warps=4) and SUB_M=8 merge launch.
    src = _replace_exact(
        src,
        """        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        num_warps=4,
    )
    wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles, Hkv)](
        o_part,
        m_part,
        l_part,
        out,
        out.stride(1),
        out.stride(2),
        M_TOKENS=M,
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        num_warps=4,
    )""",
        """        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        num_warps=4,
        num_stages=2,
    )
    wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles * (block_m // 8), Hkv)](
        o_part,
        m_part,
        l_part,
        out,
        out.stride(1),
        out.stride(2),
        M_TOKENS=M,
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        SUB_M=8,
        num_warps=4,
    )""",
        "sdpa_varlen.f5_tidal_launches",
    )
    return src


def patch_nvfp4_mxfp8_f5(src: str) -> str:
    marker = "# [muse-opt F5-SM120] fold scale * (p * 0.5) inside _nvfp4_to_mxfp8"
    if marker in src:
        return src

    return _replace_exact(
        src,
        """    c, p, e = _block_factors(s, gs, BN, BK, GS)
    lo = lo * c[:, :, None]
    hi = hi * c[:, :, None]
    if GS:
        lo = lo.to(tl.bfloat16).to(tl.float32)
        hi = hi.to(tl.bfloat16).to(tl.float32)
    # 2**-e in two factors, as for the activations.
    lo = lo * p[:, :, None] * 0.5
    hi = hi * p[:, :, None] * 0.5
    return tl.join(lo, hi).reshape((BN, BK)), e""",
        f"""    {marker}
    c, p, e = _block_factors(s, gs, BN, BK, GS)
    # 2**-e in two factors, as for the activations; fold when GS is off (bit-exact).
    p_half = p * 0.5
    if GS:
        lo = (lo * c[:, :, None]).to(tl.bfloat16).to(tl.float32) * p_half[:, :, None]
        hi = (hi * c[:, :, None]).to(tl.bfloat16).to(tl.float32) * p_half[:, :, None]
    else:
        mult = c * p_half
        lo = lo * mult[:, :, None]
        hi = hi * mult[:, :, None]
    return tl.join(lo, hi).reshape((BN, BK)), e""",
        "nvfp4_mxfp8.f5_fold_mult",
    )


def patch_nvfp4_dispatch_f5(src: str) -> str:
    marker = "# [muse-opt F5-SM120] pin split_k=1 for lm_head MXFP8"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """def _mxfp8_linear(flat, w, output_dtype):
    \"\"\"``flat @ w.T`` of an ``mxfp8`` weight: one op for every M, the
    CPU reference of the same grid on real CPU tensors.\"\"\"
    if not can_launch_triton(flat):
        return _reference_linear(flat, w, output_dtype)
    from executorch.backends.cuda.triton.kernels.nvfp4_mxfp8 import nvfp4_mxfp8

    return nvfp4_mxfp8(
        flat,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.global_scale,
        output_dtype=output_dtype,
    )""",
        """def _mxfp8_linear(flat, w, output_dtype, split_k: int = -1):
    \"\"\"``flat @ w.T`` of an ``mxfp8`` weight: one op for every M, the
    CPU reference of the same grid on real CPU tensors.\"\"\"
    if not can_launch_triton(flat):
        return _reference_linear(flat, w, output_dtype)
    from executorch.backends.cuda.triton.kernels.nvfp4_mxfp8 import nvfp4_mxfp8

    return nvfp4_mxfp8(
        flat,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.global_scale,
        output_dtype=output_dtype,
        split_k=split_k,
    )""",
        "nvfp4_dispatch.f5_mxfp8_split_k_sig",
    )

    src = _replace_exact(
        src,
        """    if (
        _os_f4.environ.get("MUSE_OPT_LM_HEAD_MXFP8") == "1"
        and _has_native_fp4()
        and w.shape[0] >= 150000
        and flat.dtype in (torch.bfloat16, torch.float32)
        and can_launch_triton(flat)
    ):
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype)""",
        f"""    {marker}
    if (
        _os_f4.environ.get("MUSE_OPT_LM_HEAD_MXFP8") == "1"
        and _has_native_fp4()
        and w.shape[0] >= 150000
        and flat.dtype in (torch.bfloat16, torch.float32)
        and can_launch_triton(flat)
    ):
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype, split_k=1)""",
        "nvfp4_dispatch.f5_lm_head_split_k_1",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f4 = _load_sibling("patch_executorch_export_f4_frontier_sm120")
    modified: list[pathlib.Path] = list(f4.apply_all(root))

    for rel, fn in [
        ("backends/cuda/triton/kernels/quant_kv.py", patch_quant_kv_f5),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", patch_sdpa_varlen_f5),
        ("backends/cuda/triton/kernels/nvfp4_mxfp8.py", patch_nvfp4_mxfp8_f5),
        ("backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py", patch_nvfp4_dispatch_f5),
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
    print(f"[patch_executorch_export_f5_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
