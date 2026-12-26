#!/usr/bin/env python3
"""Phase 2 Blackwell (sm_120) F4 Frontier Export Patcher.

Extends `scripts/patch_executorch_export_f3_frontier_sm120.py` with the 5
verified, precision-safe winners from Phase 1 (`exp-5090-f4-roofline`):
  1. Fix `_prune_w4a4` (`M <= 64`) + add Phase-1 winning `BM=16` tiles to
     `nvfp4_quantized_gemm.py` + `triton::nvfp4_nvfp4_prequant_linear`.
  2. Fused SwiGLU -> static-scale NVFP4 activation quant epilogue
     (`_gate_up_to_nvfp4`, `q_eq=1.0, s_eq=1.0` bit-exact to unfused BF16
     pipeline; eliminates ALL 52 `_fused_activation` launches/step!).
  3. Clamped-FP16 native `cvt.rn.f16x2.e2m1x2` in `_w4a16_permute` and
     `_nvfp4_bf16_gate_up_kernel` + extend F2 `split_k` pins to `M=32`/`M=64`
     (`cos=0.999994`, `-426 us/step` @ M=16, `-1.17 ms/step` @ M=32).
  4. Route `lm_head` (`N >= 150000`) to built-in `nvfp4_mxfp8` when
     `MUSE_OPT_LM_HEAD_MXFP8=1` (`cos=1.00000`, `528 us` @ M=16, `551 us` @ M=32).
     Keeps `lm_head.weight.act_dtype == "bf16"` so weight sharing is untouched.
  5. 480K vectorized `TidalDecode` (`_TIDAL_TOP_B = 192`, `NUM_SPLITS = 32` for
     `M <= 32`, all-`m_tile` scoring, `VEC=1024, nw=8`, `7.55x` select, `2.48x`
     anchor SDPA!) + vectorized `XAttention` (`VEC=512, nw=8`, `22.54x` select!).

Usage:
  python3 scripts/patch_executorch_export_f4_frontier_sm120.py /opt/executorch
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


F4_PREQUANT_LINEAR_APPENDIX = '''

# [muse-opt F4-SM120] Pre-quantized NVFP4 linear (consumes fused gate_up output).
def _launch_w4a4_prequant_impl(
    a, sa, g, qdata, scale, pts, max_rows, *, split_k, output_dtype=None
):
    m = a.shape[0]
    n = qdata.shape[0]
    k = qdata.shape[1] * 2
    _check_split(k, split_k, m=max_rows, n=n)
    out = torch.empty((m, n), device=a.device, dtype=output_dtype or torch.bfloat16)
    partial = (
        torch.empty((split_k, m, n), device=a.device, dtype=torch.float32)
        if split_k > 1
        else out
    )

    def grid(meta):
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split_k)

    launch_nvfp4_kernel(
        _w4a4,
        grid,
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split_k),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            g,
            pts,
            out,
            m,
            n,
            split_k,
            2,
            256,
            ROW_PTS=pts.numel() != 1,
        )
    return out


_launch_w4a4_prequant = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a4_prequant_impl)


@triton_op("triton::nvfp4_nvfp4_prequant_linear", mutates_args={})
def nvfp4_nvfp4_prequant_linear(
    a: torch.Tensor,
    sa: torch.Tensor,
    g: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _launch_w4a4_prequant(
        a, sa, g, qdata, scale, per_tensor_scale, _max_rows(a.shape[0]),
        output_dtype=output_dtype,
    )


@nvfp4_nvfp4_prequant_linear.register_fake
def _nvfp4_nvfp4_prequant_linear_fake(
    a, sa, g, qdata, scale, per_tensor_scale, output_dtype=None
):
    return a.new_empty(
        (a.shape[0], qdata.shape[0]), dtype=output_dtype or torch.bfloat16
    )
'''


def patch_nvfp4_quantized_gemm_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] BM=16 small-M tiles up to M<=64"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """    triton.Config(
        {"BM": 32, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
]


def _prune_w4a4(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    eligible = (
        configs
        if _size_hint(values["M"]) <= 4
        else [c for c in configs if c not in _SMALL_M_CONFIGS]
    )
    return prune_nvfp4_stages(eligible, named_args, **kwargs)""",
        f"""    triton.Config(
        {{"BM": 32, "BN": 32, "BK": 512, "GROUP_M": 1}}, num_warps=2, num_stages=1
    ),
    {marker}
    triton.Config(
        {{"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}}, num_warps=4, num_stages=3
    ),
    triton.Config(
        {{"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {{"BM": 16, "BN": 128, "BK": 512, "GROUP_M": 1}}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {{"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}}, num_warps=4, num_stages=2
    ),
]


def _prune_w4a4(configs, named_args, **kwargs):
    values = {{**named_args, **kwargs}}
    eligible = (
        configs
        if _size_hint(values["M"]) <= 64
        else [c for c in configs if c not in _SMALL_M_CONFIGS]
    )
    return prune_nvfp4_stages(eligible, named_args, **kwargs)""",
        "nvfp4_quantized_gemm.f4_prune_w4a4",
    )
    return src + F4_PREQUANT_LINEAR_APPENDIX


F4_GATE_UP_TO_NVFP4_APPENDIX = '''

# [muse-opt F4-SM120] Fused SwiGLU -> static-scale NVFP4 activation quant epilogue.
def _prune_gate_up_to_nvfp4(configs, named_args, **kwargs):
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
    ],
    key=["M", "N", "K", "ROW_PTS"],
    prune_configs_by={"early_config_prune": _prune_gate_up_to_nvfp4},
    do_bench=autotune_do_bench,
)
@triton.jit
def _gate_up_to_nvfp4(
    A,
    AS,
    AG,
    B,
    BS,
    PTS,
    STATIC_OUT,
    Q_OUT,
    S_OUT,
    G_OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROW_PTS: tl.constexpr,
    TRAINING: tl.constexpr,
):
    pid = tl.program_id(0)
    n_half: tl.constexpr = N // 2
    nn = tl.cdiv(n_half, BN // 2)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    tile = pid % nn
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    n = (column + (lane // (BN // 2)) * n_half).to(tl.int64)
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK)
    for block in range(chunk):
        k = block * (BK // 2) + kp
        s = block * (BK // 16) + sp
        a = tl.load(
            A + m[:, None] * (K // 2) + k[None, :],
            (m[:, None] < M) & (k[None, :] < K // 2),
            0,
        )
        b = tl.load(
            B + n[None, :] * (K // 2) + k[:, None],
            (column[None, :] < n_half) & (k[:, None] < K // 2),
            0,
        )
        sa = tl.load(
            AS + m[:, None] * (K // 16) + s[None, :],
            (m[:, None] < M) & (s[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        sb = tl.load(
            BS + n[:, None] * (K // 16) + s[None, :],
            (column[:, None] < n_half) & (s[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    g = tl.load(AG + m, m < M, 0)
    pts = tl.load(PTS + n, column < n_half, 0)[None, :] if ROW_PTS else tl.load(PTS)
    value = _global_scale(acc, g[:, None], pts)
    gate, up = tl.split(tl.reshape(value, (BM, 2, BN // 2)).trans(0, 2, 1))
    # Match unfused BF16 intermediate rounding bit-for-bit (q_eq=1.0, s_eq=1.0).
    result = _silu_mul(gate, up).to(tl.bfloat16).to(tl.float32)
    result = tl.where(result == result, result, 0.0)
    gs = tl.div_rn(1.0, tl.load(STATIC_OUT))
    G_COUNT: tl.constexpr = (BN // 2) // 16
    r3 = tl.reshape(result, (BM, G_COUNT, 16))
    bmax = tl.max(tl.abs(r3), 2)
    if TRAINING:
        raw = tl.maximum((bmax * gs) * 0.1666666716337204, 0.001953125)
    else:
        raw = tl.maximum((bmax * 0.1666666716337204) * gs, 0.0)
    sf = tl.minimum(raw, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    sff = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, :, None] != 0, r3 * tl.div_rn(gs, safe)[:, :, None], 0.0)
    lo, hi = tl.split(tl.reshape(v, (BM, G_COUNT, 8, 2)))
    lo = tl.where(lo == lo, lo, 0.0)
    hi = tl.where(hi == hi, hi, 0.0)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    q_cols = tile * ((BN // 2) // 2) + tl.arange(0, (BN // 2) // 2)
    s_cols = tile * G_COUNT + tl.arange(0, G_COUNT)
    tl.store(
        Q_OUT + m[:, None] * (n_half // 2) + q_cols[None, :],
        tl.reshape(packed, (BM, (BN // 2) // 2)),
        (m[:, None] < M) & (q_cols[None, :] < n_half // 2),
    )
    tl.store(
        S_OUT + m[:, None] * (n_half // 16) + s_cols[None, :],
        sf,
        (m[:, None] < M) & (s_cols[None, :] < n_half // 16),
    )
    if tile == 0:
        tl.store(G_OUT + m, tl.div_rn(1.0, gs), m < M)


@triton_op("triton::nvfp4_nvfp4_gate_up_prequant_to_nvfp4", mutates_args={})
def nvfp4_nvfp4_gate_up_prequant_to_nvfp4(
    a: torch.Tensor,
    sa: torch.Tensor,
    g: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    static_out_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = a.shape[0]
    n = qdata.shape[0]
    k = qdata.shape[1] * 2
    n_half = n // 2
    if n % 2 or n_half % 64:
        raise ValueError("NVFP4 gate_up_to_nvfp4 requires N even and N/2 % 64 == 0")
    q_out = torch.empty((m, n_half // 2), device=a.device, dtype=torch.uint8)
    s_out = torch.empty((m, n_half // 16), device=a.device, dtype=torch.uint8)
    g_out = torch.empty((m,), device=a.device, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n_half, meta["BN"] // 2),)

    launch_nvfp4_kernel(
        _gate_up_to_nvfp4,
        grid,
        (a, sa, g, qdata, scale, per_tensor_scale, static_out_scale, q_out, s_out, g_out, m, n, k),
        10,
        ROW_PTS=per_tensor_scale.numel() != 1,
        TRAINING=_nvfp4_training_scale_convention(),
    )
    return q_out, s_out, g_out


@nvfp4_nvfp4_gate_up_prequant_to_nvfp4.register_fake
def _nvfp4_nvfp4_gate_up_prequant_to_nvfp4_fake(
    a, sa, g, qdata, scale, per_tensor_scale, static_out_scale
):
    m = a.shape[0]
    n_half = qdata.shape[0] // 2
    return (
        a.new_empty((m, n_half // 2), dtype=torch.uint8),
        a.new_empty((m, n_half // 16), dtype=torch.uint8),
        a.new_empty((m,), dtype=torch.float32),
    )
'''


def patch_nvfp4_gated_gemm_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] Fused SwiGLU -> static-scale NVFP4 activation quant epilogue."
    if marker in src:
        return src
    return src + F4_GATE_UP_TO_NVFP4_APPENDIX


F4_NVFP4_DISPATCH_APPENDIX = '''

# [muse-opt F4-SM120] Fully fused postnorm + res + rmsnorm + gate_up + NVFP4 quant + down_proj.
@torch.library.custom_op("triton::nvfp4_postnorm_res_rmsnorm_mlp_fused", mutates_args={})
def nvfp4_postnorm_res_rmsnorm_mlp_fused(
    attn_out: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual: torch.Tensor,
    mlp_norm_weight: torch.Tensor,
    post_norm_eps: float,
    mlp_norm_eps: float,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    fp32_prefill_output: bool,
    small_m: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise TypeError("NVFP4 postnorm_res_rmsnorm_mlp_fused requires CudaNVFP4Tensor weights")


@nvfp4_postnorm_res_rmsnorm_mlp_fused.register_fake
def _fake_postnorm_res_rmsnorm_mlp_fused(
    attn_out, post_norm_weight, residual, mlp_norm_weight,
    post_norm_eps, mlp_norm_eps, gate_up_weight, down_weight, *policy
):
    raise TypeError("NVFP4 postnorm_res_rmsnorm_mlp_fused requires CudaNVFP4Tensor weights")


@CudaNVFP4Tensor.implements([torch.ops.triton.nvfp4_postnorm_res_rmsnorm_mlp_fused.default])
def _postnorm_res_rmsnorm_mlp_fused(func, types, args, kwargs):
    attn_out, post_w, residual, mlp_w, eps1, eps2, gate_up_w, down_w, *fields = args
    policy = NVFP4Policy(*fields)
    if gate_up_w.shape[0] % 2 or attn_out.shape[-1] != gate_up_w.shape[1]:
        raise ValueError("NVFP4 postnorm_res_rmsnorm_mlp_fused requires even N and matching K")
    gu_routed = _mxfp8_prefill_route(attn_out, gate_up_w)
    orig_shape = attn_out.shape
    k = orig_shape[-1]
    x_flat = attn_out.reshape(-1, k).contiguous()
    r_flat = residual.reshape(-1, k).contiguous()
    output_dtype = nvfp4_prefill_output_dtype(x_flat, policy.fp32_prefill_output)
    if (
        can_launch_triton(x_flat)
        and _fused_gate_up(x_flat, gu_routed, output_dtype)
        and statically_known_true(x_flat.shape[0] <= 64)
        and isinstance(down_w, CudaNVFP4Tensor)
        and down_w.act_dtype == "nvfp4"
        and down_w.act_per_tensor_scale is not None
        and output_dtype is None
        and (gu_routed.shape[0] // 2) % 64 == 0
    ):
        from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
            nvfp4_nvfp4_gate_up_prequant_to_nvfp4,
            postnorm_res_rmsnorm_nvfp4_quant,
        )
        from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
            nvfp4_nvfp4_prequant_linear,
        )

        h_flat, a1, sa1, g1 = postnorm_res_rmsnorm_nvfp4_quant(
            x_flat, post_w, r_flat, mlp_w, eps1, eps2, gu_routed.act_per_tensor_scale
        )
        a2, sa2, g2 = nvfp4_nvfp4_gate_up_prequant_to_nvfp4(
            a1, sa1, g1, gu_routed.qdata, gu_routed.scale, gu_routed.per_tensor_scale,
            down_w.act_per_tensor_scale,
        )
        out = nvfp4_nvfp4_prequant_linear(
            a2, sa2, g2, down_w.qdata, down_w.scale, down_w.per_tensor_scale,
            output_dtype=x_flat.dtype,
        )
        return h_flat.reshape(orig_shape), out.reshape(orig_shape)
    h, act = _postnorm_res_rmsnorm_gated_linear(
        func, types, (attn_out, post_w, residual, mlp_w, eps1, eps2, gate_up_w, *fields), {}
    )
    return h, F.linear(act, down_w)
'''


def patch_nvfp4_dispatch_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] route lm_head (N >= 150000) to built-in nvfp4_mxfp8"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """    if w.act_dtype == "mxfp8":
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype)""",
        f"""    if w.act_dtype == "mxfp8":
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype)
    {marker}
    import os as _os_f4
    if (
        _os_f4.environ.get("MUSE_OPT_LM_HEAD_MXFP8") == "1"
        and _has_native_fp4()
        and w.shape[0] >= 150000
        and flat.dtype in (torch.bfloat16, torch.float32)
        and can_launch_triton(flat)
    ):
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype)""",
        "nvfp4_dispatch.f4_lm_head_mxfp8",
    )
    return src + F4_NVFP4_DISPATCH_APPENDIX


def patch_nvfp4_mlp_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] use nvfp4_postnorm_res_rmsnorm_mlp_fused"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """        if (
            attn_out.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and getattr(post_norm, "out_dtype", None) in (None, torch.bfloat16)
            and getattr(self.norm, "out_dtype", None) in (None, torch.bfloat16)
        ):
            h, act = torch.ops.triton.nvfp4_postnorm_res_rmsnorm_gated_linear.default(
                attn_out, post_norm.weight, residual, self.norm.weight,
                post_norm.eps, self.norm.eps, self.gate_up_proj.weight, *nvfp4_policy()
            )
            return h, self.down_proj(act)""",
        f"""        {marker}
        if (
            attn_out.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and getattr(post_norm, "out_dtype", None) in (None, torch.bfloat16)
            and getattr(self.norm, "out_dtype", None) in (None, torch.bfloat16)
        ):
            if isinstance(self.down_proj.weight, CudaNVFP4Tensor):
                return torch.ops.triton.nvfp4_postnorm_res_rmsnorm_mlp_fused.default(
                    attn_out, post_norm.weight, residual, self.norm.weight,
                    post_norm.eps, self.norm.eps,
                    self.gate_up_proj.weight, self.down_proj.weight, *nvfp4_policy()
                )
            h, act = torch.ops.triton.nvfp4_postnorm_res_rmsnorm_gated_linear.default(
                attn_out, post_norm.weight, residual, self.norm.weight,
                post_norm.eps, self.norm.eps, self.gate_up_proj.weight, *nvfp4_policy()
            )
            return h, self.down_proj(act)""",
        "nvfp4.CudaNVFP4MLP.f4",
    )


def patch_nvfp4_small_m_gemm_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] clamped-FP16 native cvt.rn.f16x2.e2m1x2 dot"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """        # [muse-opt D1-SM120] native cvt.rn.f16x2.e2m1x2 in _w4a16_permute
        if NATIVE_FP4:
            if UNIT_SCALE:
                sf_raw = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            else:
                sf_raw = _block_factor(_e4m3_f16(b) * 256.0, pts, DIV_PTS).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], (BN, G, 8)), (BN, BK // 2))
            packed = tl.inline_asm_elementwise(
                "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
                constraints="=r,r",
                args=[q.to(tl.uint32)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf
            hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf""",
        f"""        # [muse-opt D1-SM120] native cvt.rn.f16x2.e2m1x2 in _w4a16_permute
        {marker}
        if NATIVE_FP4:
            packed = tl.inline_asm_elementwise(
                "{{ .reg .b8 tmp,z1,z2,z3; mov.b32 {{tmp,z1,z2,z3}}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }}",
                constraints="=r,r",
                args=[q.to(tl.uint32)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            if X.dtype.element_ty == tl.bfloat16:
                a_f32 = a.to(tl.float32)
                a = tl.minimum(tl.maximum(a_f32, -65504.0), 65504.0).to(tl.float16)
                if UNIT_SCALE:
                    sf_f32 = _e4m3_f16(b) * 256.0
                else:
                    sf_f32 = _block_factor(_e4m3_f16(b) * 256.0, pts, DIV_PTS)
                sf_raw = tl.minimum(tl.maximum(sf_f32, -65504.0), 65504.0).to(tl.float16)
                sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], (BN, G, 8)), (BN, BK // 2))
                lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sf
                hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sf
            else:
                if UNIT_SCALE:
                    sf_raw = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
                else:
                    sf_raw = _block_factor(_e4m3_f16(b) * 256.0, pts, DIV_PTS).to(X.dtype.element_ty)
                sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], (BN, G, 8)), (BN, BK // 2))
                lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf
                hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf""",
        "nvfp4_small_m_gemm.f4_fp16_fast",
    )

    src = _replace_exact(
        src,
        """    # [muse-opt F2-SM120] pin optimal cold-L2 split_k on SM120 decode
    if _has_native_fp4_conversion() and bucket <= 32:
        _n, _k = qdata.shape[0], qdata.shape[1] * 2
        if _n == 8704 and _k == 6656:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 2, None, gs, output_dtype)
        if _n == 6656 and _k == 4096:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 4, None, gs, output_dtype)""",
        """    # [muse-opt F2-SM120] pin optimal cold-L2 split_k on SM120 decode
    # [muse-opt F4-SM120] extend cold-L2 split_k pins to M=32/64 on SM120
    if _has_native_fp4_conversion() and bucket <= 64:
        _n, _k = qdata.shape[0], qdata.shape[1] * 2
        if _n == 8704 and _k == 6656:
            _sk = 4 if bucket == 32 else 2
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, _sk, None, gs, output_dtype)
        if _n == 6656 and _k == 4096:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 4, None, gs, output_dtype)""",
        "nvfp4_small_m_gemm.f4_pins",
    )
    return src


def patch_nvfp4_bf16_gated_gemm_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] clamped-FP16 dot in DFlashMLP gate_up"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        qg = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bg = tl.load(S + n[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfg_raw = (_e4m3_f16(bg) * 256.0) if UNIT_G else _block_factor(_e4m3_f16(bg) * 256.0, pts_g, DIV_G)
        sfg = tl.reshape(tl.broadcast_to(sfg_raw.to(tl.bfloat16)[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pg = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r", args=[qg.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        log_ = (pg & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sfg
        hig_ = (pg >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sfg
        acc_g = tl.dot(a, tl.trans(tl.join(log_, hig_).reshape((BN, BK))), acc_g)

        qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bu = tl.load(S + nu[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfu_raw = (_e4m3_f16(bu) * 256.0) if UNIT_U else _block_factor(_e4m3_f16(bu) * 256.0, pts_u, DIV_U)
        sfu = tl.reshape(tl.broadcast_to(sfu_raw.to(tl.bfloat16)[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pu = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r", args=[qu.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        lou_ = (pu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sfu
        hiu_ = (pu >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sfu
        acc_u = tl.dot(a, tl.trans(tl.join(lou_, hiu_).reshape((BN, BK))), acc_u)""",
        f"""        {marker}
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        a_f16 = tl.minimum(tl.maximum(a.to(tl.float32), -65504.0), 65504.0).to(tl.float16)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        qg = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bg = tl.load(S + n[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfg_raw = (_e4m3_f16(bg) * 256.0) if UNIT_G else _block_factor(_e4m3_f16(bg) * 256.0, pts_g, DIV_G)
        sfg_h = tl.minimum(tl.maximum(sfg_raw, -65504.0), 65504.0).to(tl.float16)
        sfg = tl.reshape(tl.broadcast_to(sfg_h[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pg = tl.inline_asm_elementwise(
            "{{ .reg .b8 tmp,z1,z2,z3; mov.b32 {{tmp,z1,z2,z3}}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }}",
            constraints="=r,r", args=[qg.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        log_ = (pg & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sfg
        hig_ = (pg >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sfg
        acc_g = tl.dot(a_f16, tl.trans(tl.join(log_, hig_).reshape((BN, BK))), acc_g)

        qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bu = tl.load(S + nu[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfu_raw = (_e4m3_f16(bu) * 256.0) if UNIT_U else _block_factor(_e4m3_f16(bu) * 256.0, pts_u, DIV_U)
        sfu_h = tl.minimum(tl.maximum(sfu_raw, -65504.0), 65504.0).to(tl.float16)
        sfu = tl.reshape(tl.broadcast_to(sfu_h[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pu = tl.inline_asm_elementwise(
            "{{ .reg .b8 tmp,z1,z2,z3; mov.b32 {{tmp,z1,z2,z3}}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }}",
            constraints="=r,r", args=[qu.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        lou_ = (pu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sfu
        hiu_ = (pu >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sfu
        acc_u = tl.dot(a_f16, tl.trans(tl.join(lou_, hiu_).reshape((BN, BK))), acc_u)""",
        "nvfp4_bf16_gated_gemm.f4_fp16_fast",
    )


def patch_nvfp4_mxfp8_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] Phase-1 winning lm_head MXFP8 small-M configs"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """        (64, 128, 128, 1, 4, 3),
    ]
]""",
        f"""        (64, 128, 128, 1, 4, 3),
        {marker}
        (16, 64, 256, 1, 4, 2),
        (32, 64, 256, 1, 4, 2),
        (64, 64, 256, 1, 4, 2),
    ]
]""",
        "nvfp4_mxfp8.f4_configs",
    )


def patch_sdpa_varlen_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] vectorized TidalDecode (TOP_B=192, NS=32, all m_tile) + vectorized XAttention"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "_TIDAL_TOP_B = 128            # 128 * 64 = 8,192 tokens",
        f"{marker}\n_TIDAL_TOP_B = 192            # 192 * 64 = 12,288 tokens",
        "sdpa_varlen.f4_top_b",
    )

    src = _replace_exact(
        src,
        """@triton.jit
def _tidal_select_topb_kernel(
    Scores_ptr,
    TidalOut_ptr,
    Info_ptr,
    M_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_B: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    h_kv = tl.program_id(0)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    prefix_len = tl.maximum(kv_end - M_TOKENS, 0)
    n_blk = tl.minimum(tl.cdiv(prefix_len, BLOCK_N), MAX_BLOCKS)
    sc_base = h_kv * MAX_BLOCKS
    out_base = h_kv * TOP_B

    if n_blk <= TOP_B:
        for bi in range(0, TOP_B):
            tl.store(TidalOut_ptr + out_base + bi, tl.where(bi < n_blk, bi, -1).to(tl.int32))
    else:
        mid_start = SINK_BLOCKS
        mid_end = n_blk - LOCAL_BLOCKS
        target_keep = TOP_B - SINK_BLOCKS - LOCAL_BLOCKS
        offs_v = tl.arange(0, 256)

        # Pass 1: vectorized [s_min, s_max] over middle blocks.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for b0 in range(mid_start, mid_end, 256):
            idx = b0 + offs_v
            m = idx < mid_end
            v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=0.0)
            s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), axis=0))
            s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), axis=0))

        # 12-iteration vectorized binary search for exact ~target_keep threshold.
        lo = s_min
        hi = s_max
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for b0 in range(mid_start, mid_end, 256):
                idx = b0 + offs_v
                m = idx < mid_end
                v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=-1.0e9)
                cnt = cnt + tl.sum((m & (v >= mid)).to(tl.int32), axis=0)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        # Count blocks strictly above hi to budget exact ties.
        n_above = tl.zeros([], dtype=tl.int32)
        for b0 in range(mid_start, mid_end, 256):
            idx = b0 + offs_v
            m = idx < mid_end
            v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=-1.0e9)
            n_above = n_above + tl.sum((m & (v > hi)).to(tl.int32), axis=0)
        tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: branchless masked compaction (sink + top middle + local).
        out_n = tl.zeros([], dtype=tl.int32)
        for bi in range(0, SINK_BLOCKS):
            tl.store(TidalOut_ptr + out_base + out_n, bi)
            out_n = out_n + 1

        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + sc_base + bi)
            strict = sc > hi
            tie = (~strict) & (sc >= lo) & (tie_budget > 0)
            take = strict | tie
            tl.store(TidalOut_ptr + out_base + out_n, bi, mask=take)
            out_n = out_n + take.to(tl.int32)
            tie_budget = tie_budget - tie.to(tl.int32)

        for bi in range(mid_end, n_blk):
            tl.store(TidalOut_ptr + out_base + out_n, bi)
            out_n = out_n + 1""",
        """@triton.jit
def _tidal_select_topb_kernel(
    Scores_ptr,
    TidalOut_ptr,
    Info_ptr,
    M_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_B: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    N_M_TILES: tl.constexpr,
    VEC: tl.constexpr,
):
    h_kv = tl.program_id(0)
    n_h = tl.num_programs(0)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    prefix_len = tl.maximum(kv_end - M_TOKENS, 0)
    n_blk = tl.minimum(tl.cdiv(prefix_len, BLOCK_N), MAX_BLOCKS)
    out_base = h_kv * TOP_B

    if n_blk <= TOP_B:
        for bi in range(0, TOP_B):
            tl.store(TidalOut_ptr + out_base + bi, tl.where(bi < n_blk, bi, -1).to(tl.int32))
    else:
        mid_start = SINK_BLOCKS
        mid_end = n_blk - LOCAL_BLOCKS
        target_keep = TOP_B - SINK_BLOCKS - LOCAL_BLOCKS
        offs = tl.arange(0, VEC)

        # Pass 1: vectorized [s_min, s_max] max-reduced across ALL m_tiles.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for b0 in range(mid_start, mid_end, VEC):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.full([VEC], -1.0e9, dtype=tl.float32)
            for mt in tl.static_range(N_M_TILES):
                vv = tl.load(Scores_ptr + (mt * n_h + h_kv) * MAX_BLOCKS + idx, mask=m, other=-1.0e9)
                v = tl.maximum(v, vv)
            s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), axis=0))
            s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), axis=0))

        # 12-iteration vectorized binary search for exact ~target_keep threshold.
        lo = s_min
        hi = s_max
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for b0 in range(mid_start, mid_end, VEC):
                idx = b0 + offs
                m = idx < mid_end
                v = tl.full([VEC], -1.0e9, dtype=tl.float32)
                for mt in tl.static_range(N_M_TILES):
                    vv = tl.load(Scores_ptr + (mt * n_h + h_kv) * MAX_BLOCKS + idx, mask=m, other=-1.0e9)
                    v = tl.maximum(v, vv)
                cnt = cnt + tl.sum((m & (v >= mid)).to(tl.int32), axis=0)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        # Count blocks strictly above hi to budget exact ties.
        n_above = tl.zeros([], dtype=tl.int32)
        for b0 in range(mid_start, mid_end, VEC):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.full([VEC], -1.0e9, dtype=tl.float32)
            for mt in tl.static_range(N_M_TILES):
                vv = tl.load(Scores_ptr + (mt * n_h + h_kv) * MAX_BLOCKS + idx, mask=m, other=-1.0e9)
                v = tl.maximum(v, vv)
            n_above = n_above + tl.sum((m & (v > hi)).to(tl.int32), axis=0)
        tie_rem = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: vectorized sink + prefix-sum masked scatter + local (7.55x faster).
        sink_i = tl.arange(0, SINK_BLOCKS)
        tl.store(TidalOut_ptr + out_base + sink_i, sink_i)
        out_n = SINK_BLOCKS
        for b0 in range(mid_start, mid_end, VEC):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.full([VEC], -1.0e9, dtype=tl.float32)
            for mt in tl.static_range(N_M_TILES):
                vv = tl.load(Scores_ptr + (mt * n_h + h_kv) * MAX_BLOCKS + idx, mask=m, other=-1.0e9)
                v = tl.maximum(v, vv)
            strict = m & (v > hi)
            is_tie = m & (~strict) & (v >= lo)
            tie_cs = tl.cumsum(is_tie.to(tl.int32), axis=0)
            take_tie = is_tie & (tie_cs <= tie_rem)
            take = strict | take_tie
            pos = out_n + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(TidalOut_ptr + out_base + pos, idx, mask=take & (pos < TOP_B - LOCAL_BLOCKS))
            out_n = out_n + tl.sum(take.to(tl.int32), axis=0)
            tie_rem = tl.maximum(tie_rem - tl.sum(take_tie.to(tl.int32), axis=0), 0)
        loc_i = tl.arange(0, LOCAL_BLOCKS)
        tl.store(TidalOut_ptr + out_base + (TOP_B - LOCAL_BLOCKS) + loc_i, (mid_end + loc_i).to(tl.int32))""",
        "sdpa_varlen.f4_tidal_select",
    )

    src = _replace_exact(
        src,
        """                if TIDAL_MODE == 1 and m_tile == 0:
                    blk_id = n0 // BLOCK_N
                    if blk_id < MAX_BLOCKS and n0 < prefix_len:
                        # Race-free: each split covers a disjoint range of BLOCK_N-aligned blocks.
                        b_sc = tl.max(tl.max(tl.where(n_valid[None, :], qk, -1.0e9), axis=1), axis=0)
                        tl.store(BlockScores_ptr + h_kv * MAX_BLOCKS + blk_id, b_sc)""",
        """                if TIDAL_MODE == 1:
                    blk_id = n0 // BLOCK_N
                    if blk_id < MAX_BLOCKS and n0 < prefix_len:
                        # Race-free: each (m_tile, split) writes its own disjoint slot.
                        b_sc = tl.max(tl.max(tl.where(n_valid[None, :], qk, -1.0e9), axis=1), axis=0)
                        tl.store(BlockScores_ptr + (m_tile * tl.num_programs(1) + h_kv) * MAX_BLOCKS + blk_id, b_sc)""",
        "sdpa_varlen.f4_score_all_tiles",
    )

    src = _replace_exact(
        src,
        """    num_splits = 8
    n_m_tiles = triton.cdiv(M * groups, block_m)
    use_tree = tree_mask is not None
    if use_tree:
        tmask_arg = tree_mask.contiguous()
    else:
        tmask_arg = torch.empty((1, 1), device=query.device, dtype=torch.uint8)

    out = torch.empty_like(query)
    slots = n_m_tiles * num_splits * Hkv * block_m
    o_part = torch.empty((slots, D), device=query.device, dtype=torch.float32)
    m_part = torch.empty((slots,), device=query.device, dtype=torch.float32)
    l_part = torch.empty((slots,), device=query.device, dtype=torch.float32)

    if tidal_mode == 1:
        block_scores = torch.empty((Hkv, _TIDAL_MAX_BLOCKS), device=query.device, dtype=torch.float32)
    else:
        block_scores = torch.empty((1, 1), device=query.device, dtype=torch.float32)""",
        """    num_splits = 32 if M <= 32 else 16
    n_m_tiles = triton.cdiv(M * groups, block_m)
    use_tree = tree_mask is not None
    if use_tree:
        tmask_arg = tree_mask.contiguous()
    else:
        tmask_arg = torch.empty((1, 1), device=query.device, dtype=torch.uint8)

    out = torch.empty_like(query)
    slots = n_m_tiles * num_splits * Hkv * block_m
    o_part = torch.empty((slots, D), device=query.device, dtype=torch.float32)
    m_part = torch.empty((slots,), device=query.device, dtype=torch.float32)
    l_part = torch.empty((slots,), device=query.device, dtype=torch.float32)

    if tidal_mode == 1:
        block_scores = torch.empty((n_m_tiles, Hkv, _TIDAL_MAX_BLOCKS), device=query.device, dtype=torch.float32)
    else:
        block_scores = torch.empty((1, 1, 1), device=query.device, dtype=torch.float32)""",
        "sdpa_varlen.f4_num_splits",
    )

    src = _replace_exact(
        src,
        """    if tidal_mode == 1:
        tidal_out = torch.empty((Hkv, _TIDAL_TOP_B), device=query.device, dtype=torch.int32)
        wrap_triton(_tidal_select_topb_kernel)[(Hkv,)](
            block_scores,
            tidal_out,
            seq_info,
            M_TOKENS=M,
            BLOCK_N=block_n,
            TOP_B=_TIDAL_TOP_B,
            MAX_BLOCKS=_TIDAL_MAX_BLOCKS,
            SINK_BLOCKS=_TIDAL_SINK_BLOCKS,
            LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            num_warps=4,
        )""",
        """    if tidal_mode == 1:
        tidal_out = torch.full((Hkv, _TIDAL_TOP_B), -1, device=query.device, dtype=torch.int32)
        wrap_triton(_tidal_select_topb_kernel)[(Hkv,)](
            block_scores,
            tidal_out,
            seq_info,
            M_TOKENS=M,
            BLOCK_N=block_n,
            TOP_B=_TIDAL_TOP_B,
            MAX_BLOCKS=_TIDAL_MAX_BLOCKS,
            SINK_BLOCKS=_TIDAL_SINK_BLOCKS,
            LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            N_M_TILES=n_m_tiles,
            VEC=1024,
            num_warps=8,
        )""",
        "sdpa_varlen.f4_tidal_select_launch",
    )

    src = _replace_exact(
        src,
        """        mid_start = SINK_BLOCKS
        mid_end = n_causal - LOCAL_BLOCKS
        n_mid = mid_end - mid_start
        target_keep = tl.maximum(1, n_mid // 4)  # sp = 0.75

        # Pass 1: find [s_min, s_max] over middle blocks.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + row_base + bi)
            s_min = tl.minimum(s_min, sc)
            s_max = tl.maximum(s_max, sc)

        # 8-step binary search refinement over [s_min, s_max] -> exact ~25% quantile.
        lo = s_min
        hi = s_max
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for bi in range(mid_start, mid_end):
                cnt = cnt + (tl.load(Scores_ptr + row_base + bi) >= mid).to(tl.int32)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        # Count blocks strictly above hi (guaranteed <= target_keep) to budget exact ties.
        n_above = tl.zeros([], dtype=tl.int32)
        for bi in range(mid_start, mid_end):
            n_above = n_above + (tl.load(Scores_ptr + row_base + bi) > hi).to(tl.int32)
        tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: branchless masked store (sink + selected middle + local).
        out_n = tl.zeros([], dtype=tl.int32)
        for bi in range(0, SINK_BLOCKS):
            tl.store(SelIdx_ptr + row_base + out_n, bi)
            out_n = out_n + 1

        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + row_base + bi)
            strict = sc > hi
            tie = (~strict) & (sc >= lo) & (tie_budget > 0)
            take = strict | tie
            tl.store(SelIdx_ptr + row_base + out_n, bi, mask=take)
            out_n = out_n + take.to(tl.int32)
            tie_budget = tie_budget - tie.to(tl.int32)

        for bi in range(mid_end, n_causal):
            tl.store(SelIdx_ptr + row_base + out_n, bi)
            out_n = out_n + 1

        tl.store(SelCount_ptr + h_kv * tl.num_programs(0) + pid_q, out_n)""",
        """        mid_start = SINK_BLOCKS
        mid_end = n_causal - LOCAL_BLOCKS
        n_mid = mid_end - mid_start
        target_keep = tl.maximum(1, n_mid // 4)  # sp = 0.75
        offs = tl.arange(0, 512)

        # Pass 1: vectorized [s_min, s_max] over middle blocks.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for b0 in range(mid_start, mid_end, 512):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.load(Scores_ptr + row_base + idx, mask=m, other=0.0)
            s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), axis=0))
            s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), axis=0))

        # 10-step vectorized binary search refinement -> ~25% quantile.
        lo = s_min
        hi = s_max
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for b0 in range(mid_start, mid_end, 512):
                idx = b0 + offs
                m = idx < mid_end
                v = tl.load(Scores_ptr + row_base + idx, mask=m, other=-1.0e9)
                cnt = cnt + tl.sum((m & (v >= mid)).to(tl.int32), axis=0)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        n_above = tl.zeros([], dtype=tl.int32)
        for b0 in range(mid_start, mid_end, 512):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.load(Scores_ptr + row_base + idx, mask=m, other=-1.0e9)
            n_above = n_above + tl.sum((m & (v > hi)).to(tl.int32), axis=0)
        tie_rem = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: vectorized sink + tl.cumsum masked scatter + local (22.5x faster).
        si = tl.arange(0, SINK_BLOCKS)
        tl.store(SelIdx_ptr + row_base + si, si)
        out_n = SINK_BLOCKS
        for b0 in range(mid_start, mid_end, 512):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.load(Scores_ptr + row_base + idx, mask=m, other=-1.0e9)
            strict = m & (v > hi)
            is_tie = m & (~strict) & (v >= lo)
            tie_cs = tl.cumsum(is_tie.to(tl.int32), axis=0)
            take_tie = is_tie & (tie_cs <= tie_rem)
            take = strict | take_tie
            pos = out_n + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(SelIdx_ptr + row_base + pos, idx, mask=take)
            out_n = out_n + tl.sum(take.to(tl.int32), axis=0)
            tie_rem = tl.maximum(tie_rem - tl.sum(take_tie.to(tl.int32), axis=0), 0)
        li = tl.arange(0, LOCAL_BLOCKS)
        tl.store(SelIdx_ptr + row_base + out_n + li, (mid_end + li).to(tl.int32))
        tl.store(SelCount_ptr + h_kv * tl.num_programs(0) + pid_q, out_n + LOCAL_BLOCKS)""",
        "sdpa_varlen.f4_xattn_select",
    )

    src = _replace_exact(
        src,
        """        wrap_triton(_xattn_select_histogram_kernel)[(n_q_blks, Hkv)](
            scores, sel_idx, sel_count, seq_info, n_k_blks, T,
            BLOCK_N=64, SINK_BLOCKS=_TIDAL_SINK_BLOCKS, LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            DENSE_THRESHOLD=_TIDAL_DENSE_THRESHOLD,
            num_warps=1,
        )""",
        """        wrap_triton(_xattn_select_histogram_kernel)[(n_q_blks, Hkv)](
            scores, sel_idx, sel_count, seq_info, n_k_blks, T,
            BLOCK_N=64, SINK_BLOCKS=_TIDAL_SINK_BLOCKS, LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            DENSE_THRESHOLD=_TIDAL_DENSE_THRESHOLD,
            num_warps=8,
        )""",
        "sdpa_varlen.f4_xattn_select_warps",
    )

    src = _replace_exact(
        src,
        "    num_splits = 1 if window > 0 else 8",
        """    # [muse-opt F4.1-SM120] parallelize sliding-window tree attention (fixes +7ms at M=32/64 >2K!)
    num_splits = (8 if M <= 32 else 4) if window > 0 else 8""",
        "sdpa_varlen.f4_tree_window_splits",
    )
    return src


def patch_export_solo_f4(src: str) -> str:
    marker = "# [muse-opt F4-SM120] TOP_B=192"
    if marker in src:
        return src
    return _replace_exact(
        src,
        '    state = {"blocks": torch.zeros((2, 128), dtype=torch.int32, device=device)}',
        f'    {marker}\n    state = {{"blocks": torch.zeros((2, 192), dtype=torch.int32, device=device)}}',
        "export_solo.f4_top_b_192",
    )


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f3 = _load_sibling("patch_executorch_export_f3_frontier_sm120")
    modified: list[pathlib.Path] = list(f3.apply_all(root))

    for rel, fn in [
        ("backends/cuda/triton/kernels/nvfp4_quantized_gemm.py", patch_nvfp4_quantized_gemm_f4),
        ("backends/cuda/triton/kernels/nvfp4_gated_gemm.py", patch_nvfp4_gated_gemm_f4),
        ("backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py", patch_nvfp4_dispatch_f4),
        ("examples/models/muse-glimmer/source_transformations/nvfp4.py", patch_nvfp4_mlp_f4),
        ("backends/cuda/triton/kernels/nvfp4_small_m_gemm.py", patch_nvfp4_small_m_gemm_f4),
        ("backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py", patch_nvfp4_bf16_gated_gemm_f4),
        ("backends/cuda/triton/kernels/nvfp4_mxfp8.py", patch_nvfp4_mxfp8_f4),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", patch_sdpa_varlen_f4),
        ("examples/models/muse-glimmer/export/export_solo.py", patch_export_solo_f4),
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
    print(f"[patch_executorch_export_f4_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
