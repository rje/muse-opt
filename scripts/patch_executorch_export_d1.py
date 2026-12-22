#!/usr/bin/env python3
"""Wave 3 Ampere/Ada (sm_86 / sm_89) DFlash-2 v7 export patcher.

Extends `patch_executorch_export_b2.py` with a dedicated `fractional_q4` (gs=256)
W4A16 Triton kernel family (`fq4_w4a16_gemm.py`) that:
  1. Reads `codes [N, K/2]`, `scale [N, K/256]`, `offset [N, K/256]` directly —
     eliminating the 8x redundant `scale_code=1, zero_code=1` uint8 metadata loads
     of `CudaCoalescedInt4Tensor`.
  2. Works for ANY `M` (static or dynamic, including `draft.fc` Linear(33280, 6656)!),
     completely eliminating the 9x-BW-wasting `_dequant_matmul` fallback
     (`1,130 us -> 187.4 us` cold-L2 on RTX 4090 = 6.03x faster!).
  3. Uses exact FP32 dequant `(q + offset) * scale` rounded once to BF16
     (`cos=0.999997, rel_l2=0.0025` — zero speed penalty vs BF16 dequant in Wave 1B-v2!).
  4. Fuses `DFlashMLP` `[gate_proj; up_proj]` + FP32 `silu(gate) * up` into a single
     `triton::fq4_w4a16_gated_linear` launch (cold-L2 winner on RTX 4090: `217.1 us`,
     631.4 GB/s vs unfused `231.4 us` + epilogue and stock ET `255.0 us` + epilogue).

Enabled when `MUSE_OPT_DRAFT_QUANT=fq4_w4a16` (default remains `w4a16` in b2 patcher
so existing v6 exports stay untouched unless opted in).

Usage:
  python3 scripts/patch_executorch_export_d1.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_b2():
    p = pathlib.Path(__file__).with_name("patch_executorch_export_b2.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_export_b2", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


FQ4_KERNEL_MODULE = '''# Copyright (c) Meta Platforms, Inc. and affiliates.
# [muse-opt D1] Dedicated fractional_q4 (group_size=256) W4A16 Triton kernels.
# Eliminates 8x redundant uint8 metadata loads AND eliminates draft.fc dynamic-M fallback.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _fq4_w4a16_gemm_kernel(
    X,
    Q,
    S,
    O,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FUSED_GATE_UP: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_out: tl.constexpr = (N // 2) if FUSED_GATE_UP else N
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32) if FUSED_GATE_UP else acc
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    G: tl.constexpr = BK // 256
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(
            X + m[:, None] * K + kk[None, :],
            (m[:, None] < M) & (kk[None, :] < K),
            0,
        )
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        q = tl.load(
            Q + n[:, None] * (K // 2) + pair[None, :],
            (n[:, None] < n_out) & (pair[None, :] < K // 2),
            0,
        )
        s = tl.load(
            S + n[:, None] * (K // 256) + g[None, :],
            (n[:, None] < n_out) & (g[None, :] < K // 256),
            0,
        ).to(tl.float32)
        o = tl.load(
            O + n[:, None] * (K // 256) + g[None, :],
            (n[:, None] < n_out) & (g[None, :] < K // 256),
            0,
        ).to(tl.float32)
        # Exact FP32 dequant rounded once to BF16 (cos=0.999997, zero speed cost vs BF16!)
        sb = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, G, 128)), (BN, BK // 2))
        ob = tl.reshape(tl.broadcast_to(o[:, :, None], (BN, G, 128)), (BN, BK // 2))
        lo = (((q & 0x0F).to(tl.float32) + ob) * sb).to(tl.bfloat16)
        hi = (((q >> 4).to(tl.float32) + ob) * sb).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(tl.join(lo, hi).reshape((BN, BK))), acc)
        if FUSED_GATE_UP:
            nu = n + n_out
            qu = tl.load(
                Q + nu[:, None] * (K // 2) + pair[None, :],
                (n[:, None] < n_out) & (pair[None, :] < K // 2),
                0,
            )
            su = tl.load(
                S + nu[:, None] * (K // 256) + g[None, :],
                (n[:, None] < n_out) & (g[None, :] < K // 256),
                0,
            ).to(tl.float32)
            ou = tl.load(
                O + nu[:, None] * (K // 256) + g[None, :],
                (n[:, None] < n_out) & (g[None, :] < K // 256),
                0,
            ).to(tl.float32)
            sbu = tl.reshape(tl.broadcast_to(su[:, :, None], (BN, G, 128)), (BN, BK // 2))
            obu = tl.reshape(tl.broadcast_to(ou[:, :, None], (BN, G, 128)), (BN, BK // 2))
            lou = (((qu & 0x0F).to(tl.float32) + obu) * sbu).to(tl.bfloat16)
            hiu = (((qu >> 4).to(tl.float32) + obu) * sbu).to(tl.bfloat16)
            acc_u = tl.dot(a, tl.trans(tl.join(lou, hiu).reshape((BN, BK))), acc_u)
    if FUSED_GATE_UP:
        out = (acc / (1.0 + tl.exp(-acc))) * acc_u
        tl.store(
            Y + m[:, None] * n_out + n[None, :],
            out.to(tl.bfloat16),
            (m[:, None] < M) & (n[None, :] < n_out),
        )
    elif SPLIT_K == 1:
        tl.store(
            Y + m[:, None] * N + n[None, :],
            acc.to(tl.bfloat16),
            (m[:, None] < M) & (n[None, :] < N),
        )
    else:
        tl.store(
            Y + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
            acc,
            (m[:, None] < M) & (n[None, :] < N),
        )


@triton.jit
def _fq4_splitk_reduce_kernel(
    P,
    Y,
    total,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    acc = tl.zeros((BLOCK,), tl.float32)
    stride = tl.cast(M, tl.int64) * N
    for sp in tl.static_range(SPLIT_K):
        acc += tl.load(P + sp * stride + idx, mask, 0.0)
    tl.store(Y + idx, acc.to(tl.bfloat16), mask)


def _pick_split_k(n: int, k: int) -> int:
    # Tuned from Wave 1B-v2 cold-L2 sweep on RTX 4090 (128 SMs):
    #   draft_fc (6656, 33280) -> sk2 (187.4 us vs 250.9 us sk1)
    #   down_proj (6656, 19968) -> sk2 (120.8 us vs 155.7 us sk1)
    #   q_proj (4096, 6656) -> sk4 / sk2
    #   k/v_proj (1024, 6656) -> sk4
    #   o_proj (6656, 4096) -> sk2
    if n <= 1024 and k % 1024 == 0:
        return 4
    if n <= 4096 and k % 1024 == 0:
        return 4
    if k >= 19968 and k % 512 == 0:
        return 2
    if n <= 6656 and k % 512 == 0:
        return 2
    return 1


@triton_op("triton::fq4_w4a16_linear", mutates_args={})
def fq4_w4a16_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.contiguous().reshape(-1, orig_shape[-1])
    m, k = x2.shape[0], int(qdata.shape[1]) * 2
    n = int(qdata.shape[0])
    sk = _pick_split_k(n, k)
    bm, bn, bk = 16, 64, 256
    out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    partial = (
        torch.empty((sk, m, n), device=x2.device, dtype=torch.float32)
        if sk > 1
        else out
    )
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
    wrap_triton(_fq4_w4a16_gemm_kernel)[grid](
        x2,
        qdata,
        scale,
        offset,
        partial,
        m,
        n,
        k,
        sk,
        bm,
        bn,
        bk,
        False,
        num_warps=4,
        num_stages=2,
    )
    if sk > 1:
        total = m * n
        wrap_triton(_fq4_splitk_reduce_kernel)[(triton.cdiv(total, 256),)](
            partial, out, total, m, n, sk, 256
        )
    return out.reshape(*orig_shape[:-1], n)


@fq4_w4a16_linear.register_fake
def _fq4_w4a16_linear_fake(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qdata.shape[0]), dtype=torch.bfloat16)


@triton_op("triton::fq4_w4a16_gated_linear", mutates_args={})
def fq4_w4a16_gated_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.contiguous().reshape(-1, orig_shape[-1])
    m, k = x2.shape[0], int(qdata.shape[1]) * 2
    n = int(qdata.shape[0])
    n_out = n // 2
    bm, bn, bk = 16, 64, 256
    out = torch.empty((m, n_out), device=x2.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n_out, bn), 1)
    wrap_triton(_fq4_w4a16_gemm_kernel)[grid](
        x2,
        qdata,
        scale,
        offset,
        out,
        m,
        n,
        k,
        1,
        bm,
        bn,
        bk,
        True,
        num_warps=4,
        num_stages=2,
    )
    return out.reshape(*orig_shape[:-1], n_out)


@fq4_w4a16_gated_linear.register_fake
def _fq4_w4a16_gated_linear_fake(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qdata.shape[0] // 2), dtype=torch.bfloat16)
'''


def patch_source_transformations_cuda_d1(src: str) -> str:
    marker = "# [muse-opt D1] fq4_w4a16 dedicated gs=256 + fused gate_up DFlashMLP"
    if marker in src:
        return src

    old_modes = '''    quant_mode = (mode or os.environ.get("MUSE_OPT_DRAFT_QUANT", "w4a16")).strip().lower()
    if quant_mode not in ("w4a16", "w4a8"):
        raise ValueError(f"Unsupported MUSE_OPT_DRAFT_QUANT={quant_mode!r}; expected 'w4a16' or 'w4a8'")'''

    new_modes = f'''    {marker}
    quant_mode = (mode or os.environ.get("MUSE_OPT_DRAFT_QUANT", "w4a16")).strip().lower()
    if quant_mode not in ("w4a16", "w4a8", "fq4_w4a16"):
        raise ValueError(f"Unsupported MUSE_OPT_DRAFT_QUANT={{quant_mode!r}}; expected 'w4a16', 'w4a8', or 'fq4_w4a16'")

    if quant_mode == "fq4_w4a16":
        from executorch.backends.cuda.triton.kernels.fq4_w4a16_gemm import (
            fq4_w4a16_gated_linear,
            fq4_w4a16_linear,
        )

        class _Fq4Linear(nn.Module):
            def __init__(self, w):
                super().__init__()
                self.register_buffer("qdata", w.codes.detach().contiguous())
                self.register_buffer("scale", w.scale.detach().to(torch.float16).contiguous())
                self.register_buffer("offset", w.offset.detach().to(torch.float16).contiguous())

            def forward(self, x):
                return fq4_w4a16_linear(x, self.qdata, self.scale, self.offset)

        class _Fq4GatedDFlashMLP(nn.Module):
            def __init__(self, mlp):
                super().__init__()
                wg, wu = mlp.gate_proj.weight, mlp.up_proj.weight
                q = torch.cat([wg.codes.detach(), wu.codes.detach()], dim=0).contiguous()
                s = torch.cat([wg.scale.detach(), wu.scale.detach()], dim=0).to(torch.float16).contiguous()
                o = torch.cat([wg.offset.detach(), wu.offset.detach()], dim=0).to(torch.float16).contiguous()
                self.register_buffer("gate_up_q", q)
                self.register_buffer("gate_up_s", s)
                self.register_buffer("gate_up_o", o)
                self.down_proj = _Fq4Linear(mlp.down_proj.weight)

            def forward(self, x):
                return self.down_proj(
                    fq4_w4a16_gated_linear(x, self.gate_up_q, self.gate_up_s, self.gate_up_o)
                )

        replaced = 0
        # 1. Fuse DFlashMLP gate_proj + up_proj -> _Fq4GatedDFlashMLP
        for name, child in list(model.named_modules()):
            if (
                hasattr(child, "gate_proj")
                and hasattr(child, "up_proj")
                and hasattr(child, "down_proj")
                and isinstance(getattr(child.gate_proj, "weight", None), Int4WeightInt8ActTensor)
                and isinstance(getattr(child.up_proj, "weight", None), Int4WeightInt8ActTensor)
                and isinstance(getattr(child.down_proj, "weight", None), Int4WeightInt8ActTensor)
            ):
                model.set_submodule(name, _Fq4GatedDFlashMLP(child))
                replaced += 3
        # 2. Replace remaining quantized linears (fc, q_proj, k_proj, v_proj, o_proj)
        for name, child in list(model.named_modules()):
            if isinstance(child, nn.Linear) and isinstance(child.weight, Int4WeightInt8ActTensor):
                if child.bias is not None:
                    raise ValueError(f"Expected bias-free draft projection for {{name}}")
                model.set_submodule(name, _Fq4Linear(child.weight))
                replaced += 1
        model.requires_grad_(False)
        return replaced'''

    return _replace_exact(src, old_modes, new_modes, "source_transformations.cuda.d1")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_b2().apply_all(root))
    fq4_path = root / "backends/cuda/triton/kernels/fq4_w4a16_gemm.py"
    if not fq4_path.exists() or fq4_path.read_text(encoding="utf-8") != FQ4_KERNEL_MODULE:
        fq4_path.write_text(FQ4_KERNEL_MODULE, encoding="utf-8")
        modified.append(fq4_path)
    cuda_py = root / "examples/models/muse-glimmer/source_transformations/cuda.py"
    orig = cuda_py.read_text(encoding="utf-8")
    upd = patch_source_transformations_cuda_d1(orig)
    if upd != orig:
        cuda_py.write_text(upd, encoding="utf-8")
        if cuda_py not in modified:
            modified.append(cuda_py)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_export_d1] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
