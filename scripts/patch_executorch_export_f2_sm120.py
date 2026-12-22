#!/usr/bin/env python3
"""Wave 6A Blackwell (sm_120) F2 export patcher (extends f1_sm120).

Two high-confidence, 100% lossless, multilingual-safe improvements on top of f1-v3:
  1. Pin optimal cold-L2 split_k in `nvfp4_small_m_gemm.py::_bf16_launch`:
     - `qkv_proj` (8704 x 6656, bucket <= 32): `split_k = 2` (restores g=(136,2) ~27.5 us vs
       drifted sk=1 35.2 us = ~-407 us/step!)
     - `o_proj` (6656 x 4096, bucket <= 32): `split_k = 4` (restores g=(104,4) 15.0 us vs
       drifted sk=1 21.6 us = ~-342 us/step!)
  2. Fold `post_attn_norm` into single-pass `postnorm_res_rmsnorm_nvfp4_quant` (100% self-contained
     inline Triton math — zero cross-module JIT aliases, `M <= 64` guard so `forward_others` uses
     stock `_gated_linear`). Eliminates ALL 52 `triton_red_fused_9` (`post_attn_norm`, 96.2 us/s)
     launches/step (`1,079 -> ~1,027 launches/step`!).

Usage:
  python3 scripts/patch_executorch_export_f2_sm120.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_pin_sm120_splits(src: str) -> str:
    marker = "# [muse-opt F2-SM120] pin optimal cold-L2 split_k on SM120 decode"
    if marker in src:
        return src
    old = """    _check_options(qdata, gs, output_dtype)
    return _launch(bucket, x, qdata, scale, pts, unit_scale, None, gs, output_dtype)"""
    new = f"""    _check_options(qdata, gs, output_dtype)
    {marker}
    if _has_native_fp4_conversion() and bucket <= 32:
        _n, _k = qdata.shape[0], qdata.shape[1] * 2
        if _n == 8704 and _k == 6656:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 2, None, gs, output_dtype)
        if _n == 6656 and _k == 4096:
            return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 4, None, gs, output_dtype)
    return _launch(bucket, x, qdata, scale, pts, unit_scale, None, gs, output_dtype)"""
    return _replace_exact(src, old, new, "nvfp4_small_m_gemm.pin_splits")


F2_POSTNORM_NVFP4_APPENDIX = '''

# [muse-opt F2-SM120] Single-pass post_attn_norm + residual + mlp.norm + native NVFP4 act quant.
@triton.jit
def _fused_postnorm_res_rmsnorm_nvfp4_quant_1pass(
    X,
    PW,
    R,
    MW,
    H,
    Q,
    S,
    G,
    STATIC,
    eps1,
    eps2,
    K: tl.constexpr,
    BK: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    TRAINING: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    pw = tl.load(PW + idx, mask, 0).to(tl.float32)
    ss1 = tl.sum(tl.where(mask, x * x, 0.0))
    rstd1 = tl.rsqrt(ss1 / K + eps1)
    pa = (x * rstd1 * pw).to(tl.bfloat16).to(tl.float32)
    res = tl.load(R + row * K + idx, mask, 0).to(tl.float32)
    h = (pa + res).to(tl.bfloat16)
    tl.store(H + row * K + idx, h, mask)
    hf = h.to(tl.float32)
    mw = tl.load(MW + idx, mask, 0).to(tl.float32)
    ss2 = tl.sum(tl.where(mask, hf * hf, 0.0))
    rstd2 = tl.rsqrt(ss2 / K + eps2)
    y = (hf * rstd2 * mw).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask & (y == y), y, 0.0)
    bmax = tl.max(tl.abs(y), 1)
    if HAS_STATIC:
        gs = tl.div_rn(1.0, tl.load(STATIC))
    else:
        amax = tl.minimum(tl.max(bmax, 0), 3.4028234663852886e38)
        gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
    if TRAINING:
        raw = tl.maximum((bmax * gs) * 0.1666666716337204, 0.001953125)
    else:
        raw = tl.maximum((bmax * 0.1666666716337204) * gs, 0.0)
    sf = tl.minimum(raw, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    sff = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, None] != 0, y * tl.div_rn(gs, safe)[:, None], 0.0)
    lo, hi = tl.split(tl.reshape(v, (v.shape[0], v.shape[1] // 2, 2)))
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
    tl.store(
        Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :],
        packed,
        group[:, None] < K // 16,
    )
    tl.store(S + row * (K // 16) + group, sf, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


@triton_op("triton::postnorm_res_rmsnorm_nvfp4_quant", mutates_args={})
def postnorm_res_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    post_weight: torch.Tensor,
    residual: torch.Tensor,
    mlp_weight: torch.Tensor,
    eps1: float,
    eps2: float,
    static_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    x_c = x.contiguous()
    r_c = residual.contiguous()
    if (
        k <= 8192
        and _statically_known_true(m <= 64)
        and x.dtype == torch.bfloat16
        and _has_native_fp4_conversion()
    ):
        bk = triton.next_power_of_2(k)
        h = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
        q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
        s = torch.empty((m, k // 16), device=x.device, dtype=torch.uint8)
        g = torch.empty((m,), device=x.device, dtype=torch.float32)
        dummy = static_scale if static_scale is not None else g
        wrap_triton(_fused_postnorm_res_rmsnorm_nvfp4_quant_1pass)[(m,)](
            x_c, post_weight, r_c, mlp_weight, h, q, s, g, dummy, eps1, eps2,
            k, bk, static_scale is not None,
            _nvfp4_training_scale_convention(),
            num_warps=8,
        )
        return h, q, s, g
    pa = torch.nn.functional.rms_norm(x_c.float(), (k,), post_weight.float(), eps1).to(x.dtype)
    h = (pa.float() + r_c.float()).to(x.dtype)
    y = torch.nn.functional.rms_norm(h.float(), (k,), mlp_weight.float(), eps2).to(x.dtype)
    q, s, g = _quantize_activation(y.contiguous(), static_scale)
    return h, q, s, g


@postnorm_res_rmsnorm_nvfp4_quant.register_fake
def _postnorm_res_rmsnorm_nvfp4_quant_fake(
    x, post_weight, residual, mlp_weight, eps1, eps2, static_scale=None
):
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=x.dtype),
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty((m, k // 16), dtype=torch.uint8),
        x.new_empty((m,), dtype=torch.float32),
    )
'''


def patch_nvfp4_gated_gemm_f2(src: str) -> str:
    marker = "# [muse-opt F2-SM120] Single-pass post_attn_norm + residual + mlp.norm + native NVFP4 act quant."
    if marker in src:
        return src
    return src + F2_POSTNORM_NVFP4_APPENDIX


F2_NVFP4_DISPATCH_APPENDIX = '''

# [muse-opt F2-SM120] Custom op folding post_attn_norm + residual + mlp.norm + NVFP4 quant.
@torch.library.custom_op("triton::nvfp4_postnorm_res_rmsnorm_gated_linear", mutates_args={})
def nvfp4_postnorm_res_rmsnorm_gated_linear(
    attn_out: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual: torch.Tensor,
    mlp_norm_weight: torch.Tensor,
    post_norm_eps: float,
    mlp_norm_eps: float,
    weight: torch.Tensor,
    fp32_prefill_output: bool,
    small_m: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise TypeError("NVFP4 postnorm_res_rmsnorm_gated_linear requires a CudaNVFP4Tensor weight")


@nvfp4_postnorm_res_rmsnorm_gated_linear.register_fake
def _fake_postnorm_res_rmsnorm_gated_linear(
    attn_out, post_norm_weight, residual, mlp_norm_weight,
    post_norm_eps, mlp_norm_eps, weight, *policy
):
    raise TypeError("NVFP4 postnorm_res_rmsnorm_gated_linear requires a CudaNVFP4Tensor weight")


@CudaNVFP4Tensor.implements([torch.ops.triton.nvfp4_postnorm_res_rmsnorm_gated_linear.default])
def _postnorm_res_rmsnorm_gated_linear(func, types, args, kwargs):
    attn_out, post_w, residual, mlp_w, eps1, eps2, weight, *fields = args
    policy = NVFP4Policy(*fields)
    if weight.shape[0] % 2 or attn_out.shape[-1] != weight.shape[1]:
        raise ValueError("NVFP4 postnorm_res_rmsnorm_gated_linear requires even N and matching K")
    weight = _mxfp8_prefill_route(attn_out, weight)
    orig_shape = attn_out.shape
    k = orig_shape[-1]
    x_flat = attn_out.reshape(-1, k).contiguous()
    r_flat = residual.reshape(-1, k).contiguous()
    output_dtype = nvfp4_prefill_output_dtype(x_flat, policy.fp32_prefill_output)
    out_shape = (*orig_shape[:-1], weight.shape[0] // 2)
    if (
        can_launch_triton(x_flat)
        and _fused_gate_up(x_flat, weight, output_dtype)
        and statically_known_true(x_flat.shape[0] <= 64)
    ):
        from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
            nvfp4_nvfp4_gate_up_prequant,
            postnorm_res_rmsnorm_nvfp4_quant,
        )

        h_flat, a, sa, g = postnorm_res_rmsnorm_nvfp4_quant(
            x_flat, post_w, r_flat, mlp_w, eps1, eps2, weight.act_per_tensor_scale
        )
        out = nvfp4_nvfp4_gate_up_prequant(
            a, sa, g, weight.qdata, weight.scale, weight.per_tensor_scale,
            output_dtype=output_dtype,
        )
        return h_flat.reshape(orig_shape), out.reshape(out_shape)
    pa = F.rms_norm(attn_out.float(), (k,), post_w.float(), eps1).to(attn_out.dtype)
    h = (pa.float() + residual.float()).to(residual.dtype)
    y = F.rms_norm(h.float(), (k,), mlp_w.float(), eps2).to(h.dtype)
    out = _gated_linear(func, types, (y, weight, *fields), {})
    return h, out
'''


def patch_nvfp4_dispatch_f2(src: str) -> str:
    marker = "# [muse-opt F2-SM120] Custom op folding post_attn_norm + residual + mlp.norm + NVFP4 quant."
    if marker in src:
        return src
    return src + F2_NVFP4_DISPATCH_APPENDIX


def patch_nvfp4_mlp_f2(src: str) -> str:
    marker = "# [muse-opt F2-SM120] forward_with_post_norm_residual on CudaNVFP4MLP"
    if marker in src:
        return src
    anchor = """        h = (x.float() + residual.float()).to(residual.dtype)
        return h, self.forward(h)"""
    addition = f"""        h = (x.float() + residual.float()).to(residual.dtype)
        return h, self.forward(h)

    {marker}
    def forward_with_post_norm_residual(self, attn_out, post_norm, residual):
        if (
            attn_out.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and getattr(post_norm, "out_dtype", None) in (None, torch.bfloat16)
            and getattr(self.norm, "out_dtype", None) in (None, torch.bfloat16)
        ):
            h, act = torch.ops.triton.nvfp4_postnorm_res_rmsnorm_gated_linear.default(
                attn_out, post_norm.weight, residual, self.norm.weight,
                post_norm.eps, self.norm.eps, self.gate_up_proj.weight, *nvfp4_policy()
            )
            return h, self.down_proj(act)
        pa = post_norm(attn_out)
        h = (pa.float() + residual.float()).to(residual.dtype)
        return h, self.forward(h)"""
    return _replace_exact(src, anchor, addition, "nvfp4.CudaNVFP4MLP.f2")


def patch_model_decoder_layer_f2(src: str) -> str:
    marker = "# [muse-opt F2] fused post_attn_norm + residual + mlp.norm + act quant"
    if marker in src:
        return src
    old_block = """        if hasattr(self.mlp, "forward_with_residual"):
            x, ffn_out = self.mlp.forward_with_residual(
                self.post_attn_norm(attn_out), x
            )
        else:
            x = x + self.post_attn_norm(attn_out)
            ffn_out = self.mlp(x)"""
    new_block = f"""        {marker}
        if hasattr(self.mlp, "forward_with_post_norm_residual"):
            x, ffn_out = self.mlp.forward_with_post_norm_residual(
                attn_out, self.post_attn_norm, x
            )
        elif hasattr(self.mlp, "forward_with_residual"):
            x, ffn_out = self.mlp.forward_with_residual(
                self.post_attn_norm(attn_out), x
            )
        else:
            x = x + self.post_attn_norm(attn_out)
            ffn_out = self.mlp(x)"""
    return _replace_exact(src, old_block, new_block, "model.MuseGlimmerDecoderLayer.f2")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f1 = _load_sibling("patch_executorch_export_f1_sm120")
    modified: list[pathlib.Path] = list(f1.apply_all(root))

    for rel, fn in [
        ("backends/cuda/triton/kernels/nvfp4_small_m_gemm.py", patch_pin_sm120_splits),
        ("backends/cuda/triton/kernels/nvfp4_gated_gemm.py", patch_nvfp4_gated_gemm_f2),
        ("backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py", patch_nvfp4_dispatch_f2),
        ("examples/models/muse-glimmer/source_transformations/nvfp4.py", patch_nvfp4_mlp_f2),
        ("examples/models/muse-glimmer/model/model.py", patch_model_decoder_layer_f2),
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
    print(f"[patch_executorch_export_f2_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
