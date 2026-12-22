#!/usr/bin/env python3
"""Reusable ExecuTorch patcher: INT8 W8A16 sk4 for DFlashGroupedConv.kernel_projection.

Wave 4B (RTX 4090 cold-L2 + 10 real layers of meta-models/Muse-Glimmer-1.5-30B-INT4-assistant):
  - BF16 stock Triton: 41.98 us/call (419.8 us/step, 22.1 MB/layer -> 221 MB/step)
  - INT8 W8A16 sk4:   24.58 us/call (245.8 us/step, 11.1 MB/layer -> -110 MB!)
  - Speedup: -174.0 us/step (-41.4%), real-weight 10-layer cos = 0.999917..0.999948!

Enabled when `MUSE_OPT_INT8_CONV=1` (default `1`). Safe for both `sm_86`/`sm_89`
and `sm_120`, and for both decode (M <= 64, SK=4) and prefill (M > 64, SK=1).

Usage (standalone or imported by f1 patchers):
  python3 scripts/patch_executorch_int8_conv.py /opt/executorch
"""

from __future__ import annotations

import pathlib
import sys


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


W8A16_CONV_MODULE = '''# [muse-opt W4-conv] Per-row symmetric INT8 W8A16 Triton kernel for DFlashGroupedConv.kernel_projection.
# Wave 4B cold-L2 + 10 real layers: -174 us/step on RTX 4090, -110 MB, cos=0.999917..0.999948.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.library import triton_op, wrap_triton


@triton.jit
def _w8a16_conv_mm_kernel(
    X,
    Q,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    sf = tl.load(S + n, n < N, 0.0).to(tl.bfloat16)[:, None]
    k_per_split = tl.cdiv(tl.cdiv(K, SK), BK) * BK
    k0 = sp * k_per_split
    k1 = tl.minimum(K, k0 + k_per_split)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(k0, k1, BK):
        kk = k + tl.arange(0, BK)
        a = tl.load(
            X + m[:, None] * K + kk[None, :],
            (m[:, None] < M) & (kk[None, :] < K),
            0,
        )
        q = tl.load(
            Q + n[:, None] * K + kk[None, :],
            (n[:, None] < N) & (kk[None, :] < K),
            0,
        )
        b = q.to(tl.bfloat16) * sf
        acc = tl.dot(a, tl.trans(b), acc)
    if SK == 1:
        tl.store(
            Y + m[:, None] * N + n[None, :],
            acc.to(tl.bfloat16),
            (m[:, None] < M) & (n[None, :] < N),
        )
    else:
        tl.store(
            Y + sp.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
            acc,
            (m[:, None] < M) & (n[None, :] < N),
        )


@triton.jit
def _reduce_f32_bf16(P, Y, total, SK: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    acc = tl.zeros((BLOCK,), tl.float32)
    for sp in tl.static_range(SK):
        acc += tl.load(P + sp * total + idx, mask, 0.0)
    tl.store(Y + idx, acc.to(tl.bfloat16), mask)


@triton_op("triton::w8a16_conv_proj", mutates_args={})
def w8a16_conv_proj(
    x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.contiguous().reshape(-1, orig_shape[-1])
    m = x2.shape[0]
    n = int(q.shape[0])
    k = int(q.shape[1])
    out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    if statically_known_true(m <= 64):
        bm, bn, bk, sk, nw, st = 16, 32, 128, 4, 4, 3
        part = torch.empty((sk, m, n), device=x2.device, dtype=torch.float32)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
        wrap_triton(_w8a16_conv_mm_kernel)[grid](
            x2, q, scale, part, m, n, k, sk, bm, bn, bk, num_warps=nw, num_stages=st
        )
        total = m * n
        wrap_triton(_reduce_f32_bf16)[(triton.cdiv(total, 1024),)](
            part, out, total, sk, 1024, num_warps=4
        )
    else:
        bm, bn, bk, sk, nw, st = 64, 64, 128, 1, 4, 3
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1)
        wrap_triton(_w8a16_conv_mm_kernel)[grid](
            x2, q, scale, out, m, n, k, sk, bm, bn, bk, num_warps=nw, num_stages=st
        )
    return out.reshape(*orig_shape[:-1], n)


@w8a16_conv_proj.register_fake
def _w8a16_conv_proj_fake(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor):
    return x.new_empty((*x.shape[:-1], q.shape[0]), dtype=torch.bfloat16)
'''


def patch_export_dflash_int8_conv(src: str) -> str:
    marker = "# [muse-opt W4-conv] INT8 W8A16 sk4 for DFlashGroupedConv.kernel_projection"
    if marker in src:
        return src

    if "import os\n" not in src:
        src = _replace_exact(src, "import json\n", "import json\nimport os\n", "export_dflash.os_import")

    anchor = "    single_manifest = enable_dflash_offgraph_kv_cache(draft_model, max_write)\n"
    replacement = f"""    {marker}
    if os.environ.get("MUSE_OPT_INT8_CONV", "1") == "1":
        from executorch.backends.cuda.triton.kernels.w8a16_conv_proj import (
            w8a16_conv_proj,
        )

        class _Int8ConvProj(torch.nn.Module):
            def __init__(self, linear: torch.nn.Linear):
                super().__init__()
                w_f = linear.weight.detach().float()
                sc = (w_f.abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
                q = torch.clamp((w_f / sc[:, None]).round(), -127, 127).to(torch.int8).contiguous()
                self.q = torch.nn.Parameter(q, requires_grad=False)
                self.scale = torch.nn.Parameter(sc.to(torch.bfloat16).contiguous(), requires_grad=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return w8a16_conv_proj(x, self.q, self.scale)

        _n_conv = 0
        for _name, _child in list(draft_model.named_modules()):
            if (
                _name.endswith(".kernel_projection")
                and isinstance(_child, torch.nn.Linear)
                and _child.bias is None
                and _child.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            ):
                draft_model.set_submodule(_name, _Int8ConvProj(_child))
                _n_conv += 1
        if _n_conv:
            print(f"[muse-opt W4-conv] quantized {{_n_conv}} DFlashGroupedConv.kernel_projection linears to INT8 W8A16 sk4")
    single_manifest = enable_dflash_offgraph_kv_cache(draft_model, max_write)
"""
    return _replace_exact(src, anchor, replacement, "export_dflash.int8_conv")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified: list[pathlib.Path] = []
    kern_path = root / "backends/cuda/triton/kernels/w8a16_conv_proj.py"
    if not kern_path.exists() or kern_path.read_text(encoding="utf-8") != W8A16_CONV_MODULE:
        kern_path.write_text(W8A16_CONV_MODULE, encoding="utf-8")
        modified.append(kern_path)

    exp_path = root / "examples/models/muse-glimmer/export/export_dflash.py"
    orig_e = exp_path.read_text(encoding="utf-8")
    upd_e = patch_export_dflash_int8_conv(orig_e)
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
    print(f"[patch_executorch_int8_conv] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
