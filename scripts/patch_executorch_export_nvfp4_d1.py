#!/usr/bin/env python3
"""Wave 3B Blackwell (sm_120) native NVFP4 export patcher (K1a + K1b).

Two surgical, verified cold-L2 wins from Wave 1A-v2 (RTX 5090, cos=0.999997):

1. K1a — `backends/cuda/triton/kernels/nvfp4_small_m_gemm.py`:
   Replaces the ~24-instruction software PRMT/LOP3/FMA E2M1 decode inside
   `_w4a16_permute` with Blackwell's native hardware `cvt.rn.f16x2.e2m1x2` PTX
   instruction (gated by `NATIVE_FP4 = _has_native_fp4_conversion()` so
   non-Blackwell GPUs stay 100% unchanged).
   Speeds up ALL 12 target & draft `_w4a16_permute` shapes by 1.10-2.01x cold-L2:
     - target_q_proj (52x): 74.8 -> 66.8 us (1.12x)
     - target_o_proj (52x): 38.9 -> 30.7 us (1.27x)
     - lm_head (target+draft): 644-649 -> 559-565 us (1.15x, 1,353 GB/s)
     - draft_fc: 170.0 -> 114.7 us (1.48x)
     - draft_down: 103.4 -> 67.6 us (1.53x)
     - draft_k/v: 20.5 -> 10.2 us (2.01x)

2. K1b — `backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py` + `export_dflash.py`:
   Fuses ModelOpt NVFP4 `DFlashMLP` `[gate_proj; up_proj]` + FP32 `silu(gate) * up`
   using hardware `cvt.rn.f16x2.e2m1x2` (112.7 us = 1,327 GB/s, 74.1% GDDR7 peak,
   +36.3% faster than unfused stock ET + eliminates 10 epilogue launches/step!).

Usage:
  python3 scripts/patch_executorch_export_nvfp4_d1.py /opt/executorch
"""

from __future__ import annotations

import pathlib
import sys


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_nvfp4_small_m_gemm(src: str) -> str:
    marker = "# [muse-opt D1-SM120] native cvt.rn.f16x2.e2m1x2 in _w4a16_permute"
    if marker in src:
        return src

    old_sig = """    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):"""
    new_sig = """    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
    NATIVE_FP4: tl.constexpr = False,
):"""
    # Check count carefully (appears in _gemv_rows and _w4a16_permute)
    if src.count(old_sig) != 2:
        raise RuntimeError(f"[nvfp4_small_m_gemm.sig] expected 2 matches, got {src.count(old_sig)}")
    # Only patch the second occurrence (_w4a16_permute)
    idx = src.rfind(old_sig)
    src = src[:idx] + new_sig + src[idx + len(old_sig):]

    old_decode = """        if PERMUTE and UNIT_SCALE:
            sf = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_permute(q, sf)"""

    new_decode = f"""        {marker}
        if NATIVE_FP4:
            if UNIT_SCALE:
                sf_raw = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            else:
                sf_raw = _block_factor(_e4m3_f16(b) * 256.0, pts, DIV_PTS).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], (BN, G, 8)), (BN, BK // 2))
            packed = tl.inline_asm_elementwise(
                "{{ .reg .b8 tmp,z1,z2,z3; mov.b32 {{tmp,z1,z2,z3}}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }}",
                constraints="=r,r",
                args=[q.to(tl.uint32)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf
            hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(X.dtype.element_ty) * sf
        elif PERMUTE and UNIT_SCALE:
            sf = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_permute(q, sf)"""

    src = _replace_exact(src, old_decode, new_decode, "nvfp4_small_m_gemm.decode")

    old_launch = """        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )"""
    new_launch = """        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
        NATIVE_FP4=_has_native_fp4_conversion(),
    )"""
    if src.count(old_launch) != 2:
        raise RuntimeError(f"[nvfp4_small_m_gemm.launch] expected 2 matches, got {src.count(old_launch)}")
    idx_l = src.rfind(old_launch)
    return src[:idx_l] + new_launch + src[idx_l + len(old_launch):]


NVFP4_BF16_GATED_MODULE = '''# [muse-opt D1-SM120 K1b] Fused NVFP4 BF16-act gate_up + FP32 SwiGLU using cvt.rn.f16x2.e2m1x2.
# Wave 1A-v2 RTX 5090 cold-L2: 112.7 us (1,327 GB/s, 74.1% GDDR7 peak, +36.3% vs unfused ET).

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _block_factor,
    _e4m3_f16,
)


@triton.jit
def _nvfp4_bf16_gate_up_kernel(
    X,
    Q,
    S,
    PTS_G,
    PTS_U,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UNIT_G: tl.constexpr,
    UNIT_U: tl.constexpr,
    DIV_G: tl.constexpr,
    DIV_U: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out: tl.constexpr = N // 2
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    nu = n + n_out
    G: tl.constexpr = BK // 16
    pts_g = 1.0 if UNIT_G else tl.load(PTS_G)
    pts_u = 1.0 if UNIT_U else tl.load(PTS_U)
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK)
    for block in range(chunk):
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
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
        acc_u = tl.dot(a, tl.trans(tl.join(lou_, hiu_).reshape((BN, BK))), acc_u)

    out = (acc_g / (1.0 + tl.exp(-acc_g))) * acc_u
    tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))


@triton_op("triton::nvfp4_bf16_gate_up", mutates_args={})
def nvfp4_bf16_gate_up(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    pts_g: torch.Tensor,
    pts_u: torch.Tensor,
    unit_g: bool,
    unit_u: bool,
    div_g: bool,
    div_u: bool,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.contiguous().reshape(-1, orig_shape[-1])
    m, k = x2.shape[0], int(qdata.shape[1]) * 2
    n = int(qdata.shape[0])
    n_out = n // 2
    bm, bn, bk = 16, 64, 256
    out = torch.empty((m, n_out), device=x2.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n_out, bn),)
    wrap_triton(_nvfp4_bf16_gate_up_kernel)[grid](
        x2, qdata, scale, pts_g, pts_u, out,
        m, n, k, bm, bn, bk, unit_g, unit_u, div_g, div_u,
        num_warps=4, num_stages=3,
    )
    return out.reshape(*orig_shape[:-1], n_out)


@nvfp4_bf16_gate_up.register_fake
def _nvfp4_bf16_gate_up_fake(x, qdata, scale, pts_g, pts_u, unit_g, unit_u, div_g, div_u):
    return x.new_empty((*x.shape[:-1], qdata.shape[0] // 2), dtype=torch.bfloat16)
'''


def patch_export_dflash_nvfp4_fuse(src: str) -> str:
    marker = "# [muse-opt D1-SM120 K1b] fuse ModelOpt NVFP4 DFlashMLP gate_up"
    if marker in src:
        return src

    old_pack = """    convert_quantized_tensors_for_cuda(draft_model)
    draft_model.to(torch.bfloat16)"""

    new_pack = f"""    convert_quantized_tensors_for_cuda(draft_model)
    draft_model.to(torch.bfloat16)
    {marker}
    if backend == "cuda" and os.environ.get("MUSE_OPT_FUSE_DRAFT_MLP", "1") == "1":
        from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
        from executorch.backends.cuda.triton.kernels.nvfp4_bf16_gated_gemm import (
            nvfp4_bf16_gate_up,
        )

        class _Nvfp4Bf16GatedDFlashMLP(torch.nn.Module):
            def __init__(self, mlp):
                super().__init__()
                wg, wu = mlp.gate_proj.weight, mlp.up_proj.weight
                q = torch.cat([wg.qdata.detach(), wu.qdata.detach()], dim=0).contiguous()
                s = torch.cat([wg.scale.detach(), wu.scale.detach()], dim=0).contiguous()
                self.register_buffer("gate_up_q", q)
                self.register_buffer("gate_up_s", s)
                self.unit_g = wg.per_tensor_scale is None or (wg.global_scale is None and float(wg.per_tensor_scale.item()) == 1.0)
                self.unit_u = wu.per_tensor_scale is None or (wu.global_scale is None and float(wu.per_tensor_scale.item()) == 1.0)
                self.div_g = wg.global_scale is not None
                self.div_u = wu.global_scale is not None
                pg = (wg.global_scale if self.div_g else wg.per_tensor_scale).detach().reshape(1).to(torch.float32).contiguous()
                pu = (wu.global_scale if self.div_u else wu.per_tensor_scale).detach().reshape(1).to(torch.float32).contiguous()
                self.register_buffer("pts_g", pg)
                self.register_buffer("pts_u", pu)
                self.down_proj = mlp.down_proj

            def forward(self, x):
                return self.down_proj(
                    nvfp4_bf16_gate_up(
                        x, self.gate_up_q, self.gate_up_s, self.pts_g, self.pts_u,
                        self.unit_g, self.unit_u, self.div_g, self.div_u,
                    )
                )

        n_fused = 0
        for _name, _child in list(draft_model.named_modules()):
            if (
                hasattr(_child, "gate_proj")
                and hasattr(_child, "up_proj")
                and hasattr(_child, "down_proj")
                and isinstance(getattr(_child.gate_proj, "weight", None), CudaNVFP4Tensor)
                and isinstance(getattr(_child.up_proj, "weight", None), CudaNVFP4Tensor)
            ):
                _wg, _wu = _child.gate_proj.weight, _child.up_proj.weight
                if (
                    _wg.per_tensor_scale is not None
                    and _wu.per_tensor_scale is not None
                    and _wg.per_tensor_scale.numel() == 1
                    and _wu.per_tensor_scale.numel() == 1
                ):
                    draft_model.set_submodule(_name, _Nvfp4Bf16GatedDFlashMLP(_child))
                    n_fused += 1
        if n_fused:
            print(f"[muse-opt D1-SM120] fused {{n_fused}} NVFP4 DFlashMLP gate_up blocks")"""

    if "import os" not in src:
        src = _replace_exact(src, "import json\n", "import json\nimport os\n", "export_dflash.os_import")
    return _replace_exact(src, old_pack, new_pack, "export_dflash.nvfp4_fuse_mlp")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified: list[pathlib.Path] = []
    sm_path = root / "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py"
    orig = sm_path.read_text(encoding="utf-8")
    upd = patch_nvfp4_small_m_gemm(orig)
    if upd != orig:
        sm_path.write_text(upd, encoding="utf-8")
        modified.append(sm_path)

    gated_path = root / "backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py"
    if not gated_path.exists() or gated_path.read_text(encoding="utf-8") != NVFP4_BF16_GATED_MODULE:
        gated_path.write_text(NVFP4_BF16_GATED_MODULE, encoding="utf-8")
        modified.append(gated_path)

    exp_path = root / "examples/models/muse-glimmer/export/export_dflash.py"
    orig_e = exp_path.read_text(encoding="utf-8")
    upd_e = patch_export_dflash_nvfp4_fuse(orig_e)
    if upd_e != orig_e:
        exp_path.write_text(upd_e, encoding="utf-8")
        modified.append(exp_path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_export_nvfp4_d1] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
