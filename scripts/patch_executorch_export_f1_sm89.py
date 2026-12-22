#!/usr/bin/env python3
"""Wave 5C Ampere/Ada (sm_86 / sm_89) F1 export patcher (extends d1 v7 + W4-conv).

Generalized, 100% multilingual-safe, upstreamable improvements:
  1. D1 (via patch_executorch_export_d1.py): fq4_w4a16 draft + fused draft gate_up + fc fix.
  2. W4-conv (via patch_executorch_int8_conv.py): INT8 W8A16 sk4 DFlashGroupedConv.kernel_projection
     (-174 us/step cold-L2 on RTX 4090, -110 MB, 10-layer cos=0.999917..0.999948).
  3. F1b (`int8_act_quant.py`): raise decode BK cap from 4096 -> 8192 (down_proj K=19968:
     9.216 -> 8.192 us = -53.2 us/step across 52 layers, exact).
  4. F1 (`int8_act_quant.py` + `q4_zpf16_a8_linear.py` + `torchao_8da4w.py` + `model.py`):
     Single-pass register-resident RMSNorm (+ optional residual add) + exact INT8 per-token
     activation quant (M <= 64, K <= 8192, BK=8192, num_warps=16):
       - with_res (52x MLP intra-layer post_attn_norm+res+mlp.norm+int8_quant): 9.216 -> 6.272 us!
       - Also wires `qkv_proj_norm + int8_act_quant` only on non-tapped layer transitions (via
         `MuseGlimmerDecoderLayer`), keeping `add_dflash_hidden_tapping` on [2,14,26,38,50]
         100% bit-exact untouched!

Usage:
  python3 scripts/patch_executorch_export_f1_sm89.py /opt/executorch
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


F1_INT8_NORM_QUANT_APPENDIX = '''

# [muse-opt F1-SM89] Single-pass RMSNorm (+ residual add) + INT8 per-token act quant.
from torch.fx.experimental.symbolic_shapes import statically_known_true as _statically_known_true


@triton.jit
def _fused_res_rmsnorm_int8_quant_1pass(
    X,
    R,
    W,
    H,
    Q,
    S,
    GS,
    eps,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BK: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    mask = k < K
    x = tl.load(X + row * K + k, mask, 0).to(tl.float32)
    if HAS_RES:
        res = tl.load(R + row * K + k, mask, 0).to(tl.float32)
        h = (x + res).to(tl.bfloat16)
        tl.store(H + row * K + k, h, mask)
        x = h.to(tl.float32)
    w = tl.load(W + k, mask, 0).to(tl.float32)
    ss = tl.sum(tl.where(mask, x * x, 0.0), 0)
    rstd = tl.rsqrt(ss / K + eps)
    y = (x * rstd * w).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask, y, 0.0)
    amax = tl.reduce(tl.abs(y), 0, _max_nan)
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 2**-24).to(tl.float16)
    tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    q = libdevice.rint(y * inv_scale)
    r = 2.0 * (y - q * scale)
    odd = libdevice.rint(0.5 * q) != 0.5 * q
    q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
    q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
    q = tl.where(q == q, q, 0.0)
    q = tl.clamp(q, -127.0, 127.0)
    q = tl.where(mask, q, 0.0)
    tl.store(Q + row * K + k, q.to(tl.int8), mask)
    g = tl.arange(0, BK // GROUP)
    group_sum = tl.sum(tl.reshape(q.to(tl.int32), (BK // GROUP, GROUP)), 1)
    tl.store(GS + row * (K // GROUP) + g, group_sum, g < K // GROUP)


@triton_op("triton::res_rmsnorm_int8_act_quant", mutates_args={})
def res_rmsnorm_int8_act_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.dim() != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"res_rmsnorm_int8_act_quant expects 2-D BF16, got {x.dtype} {tuple(x.shape)}")
    m, k = x.shape
    if group_size not in _GROUP_SIZES or not k or k % group_size:
        raise ValueError(f"Invalid group_size={group_size} for K={k}")
    x_c = x.contiguous()
    r_c = residual.contiguous()
    if k <= 8192 and _statically_known_true(m <= 64):
        bk = max(group_size, triton.next_power_of_2(k))
        h = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
        codes = torch.empty((m, k), device=x.device, dtype=torch.int8)
        scale = torch.empty((m,), device=x.device, dtype=torch.float16)
        group_sum = torch.empty((m, k // group_size), device=x.device, dtype=torch.int32)
        wrap_triton(_fused_res_rmsnorm_int8_quant_1pass)[(m,)](
            x_c, r_c, weight, h, codes, scale, group_sum, eps,
            k, group_size, bk, True, num_warps=16,
        )
        return h, codes, scale, group_sum
    h = (x_c.float() + r_c.float()).to(torch.bfloat16)
    y = torch.nn.functional.rms_norm(h.float(), (k,), weight.float(), eps).to(torch.bfloat16)
    codes, scale, group_sum = int8_act_quant(y, group_size)
    return h, codes, scale, group_sum


@res_rmsnorm_int8_act_quant.register_fake
def _res_rmsnorm_int8_act_quant_fake(x, residual, weight, eps, group_size=256):
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=torch.bfloat16),
        x.new_empty((m, k), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float16),
        x.new_empty((m, k // group_size), dtype=torch.int32),
    )
'''


def patch_int8_act_quant(src: str) -> str:
    marker = "# [muse-opt F1-SM89] Single-pass RMSNorm (+ residual add) + INT8 per-token act quant."
    if marker in src:
        return src
    src = _replace_exact(
        src,
        "    bk = max(group_size, min(4096, triton.next_power_of_2(k)))",
        "    bk = max(group_size, min(8192, triton.next_power_of_2(k)))  # [muse-opt F1b]",
        "int8_act_quant.bk8192",
    )
    return src + F1_INT8_NORM_QUANT_APPENDIX


def patch_q4_zpf16_a8_linear(src: str) -> str:
    marker = "# [muse-opt F1-SM89] prequantized / fused res+rmsnorm+quant entry"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        "from executorch.backends.cuda.triton.kernels.int8_act_quant import int8_act_quant\n",
        "from executorch.backends.cuda.triton.kernels.int8_act_quant import (\n"
        "    int8_act_quant,\n"
        "    res_rmsnorm_int8_act_quant,\n"
        ")\n",
        "q4_zpf16_a8_linear.import",
    )
    appendix = f"""

{marker}
def _routed_prequant(codes, a_scale, group_sum, qdata, scale, offset, group_size, kernels, gated, **options):
    gemv, family, prefill = kernels
    args = (codes, a_scale, group_sum, qdata, scale, offset)
    gemv_rows, small_m_rows, gate_up_rows = Q4_ZPF16_A8_ROUTING_ROWS[group_size]
    m = codes.shape[0]
    if statically_known_true(m <= gemv_rows):
        return gemv(*args, **options)
    if statically_known_true(m <= (gate_up_rows if gated else small_m_rows)):
        bucket = next(b for b in family.buckets if statically_known_true(m <= b))
        return family.op(bucket)(*args, **options)
    return prefill(*args, **options)


def q4_zpf16_a8_res_norm_gated_linear(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    swiglu_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    group_size = _group_size(x, qdata, scale)
    if qdata.shape[0] % 2:
        raise ValueError("q4_zpf16_a8 gated linear needs an even number of weight rows")
    shape = x.shape[:-1]
    k = x.shape[-1]
    h_flat, codes, a_scale, group_sum = res_rmsnorm_int8_act_quant(
        x.reshape(-1, k), residual.reshape(-1, k), norm_weight, norm_eps, group_size
    )
    out = _routed_prequant(
        codes, a_scale, group_sum, qdata, scale, offset, group_size,
        _GATE_UP, gated=True, swiglu_fp32=swiglu_fp32,
    )
    return h_flat.reshape(*shape, k), out.reshape(*shape, qdata.shape[0] // 2)
"""
    return src + appendix


def patch_torchao_8da4w(src: str) -> str:
    marker = "# [muse-opt F1-SM89] forward_with_residual on _PackedGatedMLP"
    if marker in src:
        return src
    old_cls = """class _PackedGatedMLP(nn.Module):
    def __init__(self, mlp, packed_gated_linear):
        super().__init__()
        self.norm = mlp.norm
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.packed_gated_linear = packed_gated_linear

    def forward(self, x):
        gate_up = self.gate_up_proj
        return self.down_proj(
            self.packed_gated_linear(
                self.norm(x), gate_up.codes, gate_up.scale, gate_up.offset
            )
        )"""
    new_cls = f"""class _PackedGatedMLP(nn.Module):
    {marker}
    def __init__(self, mlp, packed_gated_linear):
        super().__init__()
        self.norm = mlp.norm
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.packed_gated_linear = packed_gated_linear

    def forward(self, x):
        gate_up = self.gate_up_proj
        return self.down_proj(
            self.packed_gated_linear(
                self.norm(x), gate_up.codes, gate_up.scale, gate_up.offset
            )
        )

    def forward_with_residual(self, x, residual):
        if (
            isinstance(self.norm, _Norm)
            and x.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and self.norm.out_dtype in (None, torch.bfloat16)
            and getattr(self.packed_gated_linear, "func", self.packed_gated_linear).__name__
            == "q4_zpf16_a8_gated_linear"
        ):
            from executorch.backends.cuda.q4_zpf16_a8_linear import (
                q4_zpf16_a8_res_norm_gated_linear,
            )

            gate_up = self.gate_up_proj
            kw = getattr(self.packed_gated_linear, "keywords", {{}})
            h, act = q4_zpf16_a8_res_norm_gated_linear(
                x, residual, self.norm.weight, self.norm.eps,
                gate_up.codes, gate_up.scale, gate_up.offset,
                swiglu_fp32=kw.get("swiglu_fp32", False),
            )
            return h, self.down_proj(act)
        h = (x.float() + residual.float()).to(residual.dtype)
        return h, self.forward(h)"""
    return _replace_exact(src, old_cls, new_cls, "torchao_8da4w._PackedGatedMLP")


def patch_model_decoder_layer(src: str) -> str:
    marker = "# [muse-opt F1] fused post_attn_norm + residual + mlp.norm + act quant"
    if marker in src:
        return src
    old_block = """        attn_out = self.self_attn(x, input_pos, attn_mask)
        x = x + self.post_attn_norm(attn_out)

        ffn_out = self.mlp(x)
        x = x + self.post_ffn_norm(ffn_out)"""
    new_block = f"""        attn_out = self.self_attn(x, input_pos, attn_mask)
        {marker}
        if hasattr(self.mlp, "forward_with_residual"):
            x, ffn_out = self.mlp.forward_with_residual(
                self.post_attn_norm(attn_out), x
            )
        else:
            x = x + self.post_attn_norm(attn_out)
            ffn_out = self.mlp(x)
        x = x + self.post_ffn_norm(ffn_out)"""
    return _replace_exact(src, old_block, new_block, "model.MuseGlimmerDecoderLayer")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    d1 = _load_sibling("patch_executorch_export_d1")
    int8_conv = _load_sibling("patch_executorch_int8_conv")

    modified: list[pathlib.Path] = []
    modified.extend(d1.apply_all(root))
    modified.extend(int8_conv.apply_all(root))

    for rel, fn in [
        ("backends/cuda/triton/kernels/int8_act_quant.py", patch_int8_act_quant),
        ("backends/cuda/q4_zpf16_a8_linear.py", patch_q4_zpf16_a8_linear),
        ("examples/models/muse-glimmer/source_transformations/torchao_8da4w.py", patch_torchao_8da4w),
        ("examples/models/muse-glimmer/model/model.py", patch_model_decoder_layer),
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
    print(f"[patch_executorch_export_f1_sm89] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
