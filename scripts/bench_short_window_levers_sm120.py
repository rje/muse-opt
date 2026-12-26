#!/usr/bin/env python3
"""RTX 5090 (sm_120) short-window kernel lever microbenchmark for v1.4 planning.

Compares Blackwell native cuBLASLt / torch._scaled_mm NVFP4 (W4A4) and FP8 (MXFP8/FP8)
against BF16 cuBLAS and the measured v1.3-frontier (f5) Triton kernel timings from
`exp-5090-f5-val` nsys profiles across exact Muse Glimmer 1.5 shapes.

No local GPU usage: intended to run on a Vast.ai RTX 5090 with CUDA >= 13.2.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
from typing import Any

import torch
import triton
import triton.language as tl

# Exact Muse Glimmer 1.5 shapes (hidden=6656, inter=19968, q=4096, kv=256*2=512, vocab=201088)
SHAPES: list[tuple[str, int, int, int]] = [
    ("gate_up", 6656, 39936, 52),
    ("down_proj", 19968, 6656, 52),
    ("qkv", 6656, 5120, 52),
    ("o_proj", 4096, 6656, 52),
    ("lm_head", 6656, 201088, 1),
    ("draft_gate_up", 6656, 39936, 5),
    ("draft_qkv", 6656, 5120, 5),
]

# Reference measured median/avg kernel times from RTX 5090 `exp-5090-f5-val` nsys
# (used purely for delta reporting alongside live measurements).
V13_NSYS_US = {
    "gate_up_nvfp4_m32": 107.0,
    "down_w4a4_avg": 71.2,
    "w4a16_qkv_o_avg": 35.5,
    "lm_head_mxfp8_m16": 528.4,
    "lm_head_mxfp8_m32": 819.8,
}


def bench_us(fn, *, warmup: int = 12, iters: int = 60, flush_buf: torch.Tensor | None = None) -> float:
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


# E2M1 positive magnitudes: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def pack_nvfp4_swizzled(x: torch.Tensor, block_size: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference NVFP4 quantizer returning packed uint8/e2m1x2, blocked e4m3 scales, and dequant bf16."""
    assert x.ndim == 2
    M, K = x.shape
    assert K % block_size == 0
    device = x.device
    lut = _E2M1_POS.to(device)

    # Quantize in row chunks so huge matrices like lm_head (N=201088) stay well within VRAM.
    chunk_rows = 8192
    sb_k = K // block_size
    packed_u8 = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
    sf_e4m3 = torch.empty((M, sb_k), dtype=torch.float8_e4m3fn, device=device)
    deq = torch.empty((M, K), dtype=torch.bfloat16, device=device)

    max_abs = torch.zeros((), dtype=torch.float32, device=device)
    for r0 in range(0, M, chunk_rows):
        r1 = min(r0 + chunk_rows, M)
        max_abs = torch.maximum(max_abs, x[r0:r1].float().abs().max())
    global_scale = max_abs.clamp_min(1e-12) / (6.0 * 448.0)

    for r0 in range(0, M, chunk_rows):
        r1 = min(r0 + chunk_rows, M)
        xb = x[r0:r1].float().view(r1 - r0, sb_k, block_size)
        blk_max = xb.abs().amax(dim=-1)
        sf_f32 = (blk_max / (6.0 * global_scale)).clamp(min=0.0, max=448.0)
        sf_c = sf_f32.to(torch.float8_e4m3fn)
        sf_e4m3[r0:r1] = sf_c
        sf_dec = sf_c.float().clamp_min(1e-12) * global_scale

        norm = xb / sf_dec.unsqueeze(-1)
        signs = (norm < 0).to(torch.uint8) << 3
        mags = norm.abs().unsqueeze(-1)
        idx = (mags - lut).abs().argmin(dim=-1).to(torch.uint8)
        codes = (signs | idx).view(r1 - r0, K)

        packed_u8[r0:r1] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        dec_mag = lut[idx.long()]
        dec_sgn = torch.where((signs >> 3) == 1, -1.0, 1.0)
        deq[r0:r1] = (dec_mag * dec_sgn * sf_dec.unsqueeze(-1)).view(r1 - r0, K).to(torch.bfloat16)

    # Pad/swizzle scales into cuBLASLt 128x4 blocked layout
    rm = round_up(M, 128)
    rk = round_up(sb_k, 4)
    sf_pad = torch.zeros((rm, rk), dtype=torch.float8_e4m3fn, device=device)
    sf_pad[:M, :sb_k] = sf_e4m3
    # [rm/128, 4, 32, rk/4, 4] -> permute [rm/128, rk/4, 32, 4, 4]
    sf_blocked = (
        sf_pad.view(rm // 128, 4, 32, rk // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return packed_u8, sf_blocked, global_scale.to(torch.float32), deq


def probe_scaled_mm_capabilities() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "has_float4_e2m1fn_x2": hasattr(torch, "float4_e2m1fn_x2"),
        "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
        "has_scaled_mm": hasattr(torch, "_scaled_mm"),
        "has_torchao": False,
        "has_cutlass": False,
        "has_flashinfer": False,
    }
    try:
        info["scaled_mm_sig"] = str(inspect.signature(torch._scaled_mm))
    except Exception as exc:
        info["scaled_mm_sig"] = f"err: {exc}"
    for pkg, key in [("torchao", "has_torchao"), ("cutlass", "has_cutlass"), ("flashinfer", "has_flashinfer")]:
        try:
            __import__(pkg)
            info[key] = True
        except Exception:
            pass
    # Also inspect torch.ops for any fp4/nvfp4/mxfp8 ops
    fp4_ops = []
    for ns_name in ("aten", "torchao", "cutlass", "triton"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is None:
            continue
        for attr in dir(ns):
            low = attr.lower()
            if any(tok in low for tok in ("fp4", "nvfp4", "mxfp", "scaled_mm")):
                fp4_ops.append(f"{ns_name}.{attr}")
    info["matching_torch_ops"] = sorted(fp4_ops)[:60]
    return info


@triton.jit
def _rmsnorm_triton_kernel(X, W, Y, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(ms + eps) * w
    tl.store(Y + row * N + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_nvfp4_quant_kernel(
    X, W, Q_out, S_out, inv_gs, eps,
    N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(ms + eps) * w
    # Reshape into [N/16, 16] blocks for scale computation
    y_blk = tl.reshape(tl.where(mask, y, 0.0), [BLOCK_K // 16, 16])
    amax = tl.max(tl.abs(y_blk), axis=1)
    sf = tl.clamp(amax * (inv_gs / 6.0), 0.0, 448.0).to(tl.float8e4nv)
    tl.store(S_out + row * (N // 16) + tl.arange(0, BLOCK_K // 16), sf, mask=tl.arange(0, BLOCK_K // 16) < (N // 16))
    # Simple placeholder pack into uint8 (even/odd nibble) to measure fused memory traffic
    sf_f = tl.maximum(sf.to(tl.float32), 1e-12) * (1.0 / inv_gs)
    yn = tl.clamp(y_blk / sf_f[:, None], -6.0, 6.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(tl.abs(yn)), 0.0, 7.0).to(tl.uint8)
    sgn = tl.where(yn < 0.0, 8, 0).to(tl.uint8)
    c = q | sgn
    c_pair = tl.reshape(c, [BLOCK_K // 2, 2])
    lo, hi = tl.split(c_pair)
    packed = lo | (hi << 4)
    tl.store(Q_out + row * (N // 2) + tl.arange(0, BLOCK_K // 2), packed, mask=tl.arange(0, BLOCK_K // 2) < (N // 2))


def try_bench_nvfp4_scaled_mm(
    a_p: torch.Tensor, b_p: torch.Tensor,
    sa: torch.Tensor, sb: torch.Tensor,
    ga: torch.Tensor, gb: torch.Tensor,
    flush_buf: torch.Tensor,
) -> dict[str, Any]:
    """Attempt Blackwell NVFP4 torch._scaled_mm across PyTorch 2.10/CU13 API variants."""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return {"ok": False, "error": "torch.float4_e2m1fn_x2 missing"}
    a_fp4 = a_p.view(torch.float4_e2m1fn_x2)
    b_fp4_t = b_p.view(torch.float4_e2m1fn_x2).t()  # [K//2, N] column-major
    attempts = [
        ("nvfp4_scale_ab", lambda: torch._scaled_mm(a_fp4, b_fp4_t, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)),
        ("nvfp4_scale_ab_gs", lambda: torch._scaled_mm(a_fp4, b_fp4_t, scale_a=sa, scale_b=sb, scale_result=(ga * gb), out_dtype=torch.bfloat16)),
        ("nvfp4_positional", lambda: torch._scaled_mm(a_fp4, b_fp4_t, sa, sb, None, None, torch.bfloat16)),
    ]
    errors = []
    for name, call in attempts:
        try:
            out = call()
            if isinstance(out, tuple):
                out = out[0]
            us = bench_us(call, flush_buf=flush_buf)
            return {"ok": True, "variant": name, "us": round(us, 2), "out": out}
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return {"ok": False, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    # 128 MiB L2 flush buffer (RTX 5090 L2 is 96 MiB)
    flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

    caps = probe_scaled_mm_capabilities()
    print("[caps]", json.dumps(caps, indent=2), flush=True)

    results: dict[str, Any] = {
        "capabilities": caps,
        "gemms": {},
        "fused_rmsnorm_quant": {},
        "lm_head_argmax": {},
        "projected_savings_ms": {},
    }

    for shape_name, K, N, n_layers in SHAPES:
        m_list = [16] if shape_name.startswith("draft_") else [16, 32]
        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(K))
        w_p, w_sb, w_gs, w_deq = pack_nvfp4_swizzled(w_bf16)
        w_fp8 = w_bf16.to(torch.float8_e4m3fn)
        w_fp8_s = torch.ones((), dtype=torch.float32, device=device)

        for M in m_list:
            key = f"{shape_name}_M{M}"
            x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            ref = x_bf16 @ w_bf16.t()
            bf16_us = bench_us(lambda: x_bf16 @ w_bf16.t(), flush_buf=flush_buf)

            # Weight-only FP4 byte lower bound (3.1 TB/s vs 1.79 TB/s HBM3p? RTX 5090 is 1.792 TB/s)
            bytes_nvfp4 = N * K * 0.5 + N * (K // 16)
            hbm_floor_us = bytes_nvfp4 / 1.792e12 * 1e6

            entry: dict[str, Any] = {
                "K": K,
                "N": N,
                "M": M,
                "layers": n_layers,
                "bf16_cublas_us": round(bf16_us, 2),
                "nvfp4_hbm_floor_us": round(hbm_floor_us, 2),
                "nvfp4_bytes_mb": round(bytes_nvfp4 / 1e6, 2),
            }

            # FP8 scaled_mm (baseline Blackwell cuBLASLt path)
            x_fp8 = x_bf16.to(torch.float8_e4m3fn)
            x_fp8_s = torch.ones((), dtype=torch.float32, device=device)
            try:
                fp8_out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_fp8_s, scale_b=w_fp8_s, out_dtype=torch.bfloat16)
                if isinstance(fp8_out, tuple):
                    fp8_out = fp8_out[0]
                fp8_us = bench_us(
                    lambda: torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_fp8_s, scale_b=w_fp8_s, out_dtype=torch.bfloat16),
                    flush_buf=flush_buf,
                )
                entry["fp8_scaled_mm_us"] = round(fp8_us, 2)
                entry["fp8_cos"] = round(cos_sim(fp8_out, ref), 6)
            except Exception as exc:
                entry["fp8_scaled_mm_err"] = f"{type(exc).__name__}: {exc}"

            # NVFP4 W4A4 scaled_mm
            x_p, x_sb, x_gs, x_deq = pack_nvfp4_swizzled(x_bf16)
            nv = try_bench_nvfp4_scaled_mm(x_p, w_p, x_sb, w_sb, x_gs, w_gs, flush_buf)
            if nv.get("ok"):
                out_nv = nv.pop("out")
                # Check accuracy against true BF16 ref and deq*deq ref
                deq_ref = x_deq @ w_deq.t()
                nv["cos_vs_bf16"] = round(cos_sim(out_nv, ref), 6)
                nv["max_abs_vs_bf16"] = round(float((out_nv.float() - ref.float()).abs().max().item()), 4)
                nv["cos_vs_deq"] = round(cos_sim(out_nv, deq_ref), 6)
                nv["bw_gb_s"] = round(bytes_nvfp4 / (nv["us"] * 1e-6) / 1e9, 1)
            else:
                # Still compute exact simulated W4A4 accuracy for qkv/o_proj/lm_head Go/No-Go!
                deq_ref = x_deq @ w_deq.t()
                nv["sim_w4a4_cos_vs_bf16"] = round(cos_sim(deq_ref, ref), 6)
                nv["sim_w4a4_max_abs_vs_bf16"] = round(float((deq_ref.float() - ref.float()).abs().max().item()), 4)
            entry["nvfp4_scaled_mm"] = nv

            # Explicit simulated W4A4 accuracy for easy reading
            deq_ref = x_deq @ w_deq.t()
            entry["sim_w4a4_cos"] = round(cos_sim(deq_ref, ref), 6)
            entry["sim_w4a4_max_abs"] = round(float((deq_ref.float() - ref.float()).abs().max().item()), 4)

            results["gemms"][key] = entry
            print(f"[gemm] {key:20s} bf16={bf16_us:7.1f}us hbm_floor={hbm_floor_us:6.1f}us "
                  f"fp8={entry.get('fp8_scaled_mm_us')}us nvfp4={nv.get('us', 'ERR')}us "
                  f"sim_w4a4_cos={entry['sim_w4a4_cos']}", flush=True)

            # Free large tensors quickly
            del x_bf16, ref, x_fp8, x_p, x_sb, x_gs, x_deq, deq_ref
        del w_bf16, w_p, w_sb, w_gs, w_deq, w_fp8

    # 2. Fused RMSNorm + NVFP4 quant vs unfused (K=6656, M=16, 32)
    for M in (16, 32):
        x = torch.randn((M, 6656), dtype=torch.bfloat16, device=device)
        w = torch.ones((6656,), dtype=torch.bfloat16, device=device)
        y_tmp = torch.empty_like(x)
        q_out = torch.empty((M, 6656 // 2), dtype=torch.uint8, device=device)
        s_out = torch.empty((M, 6656 // 16), dtype=torch.float8_e4m3fn, device=device)

        def unfused_rmsnorm():
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (xf * rms * w.float()).to(torch.bfloat16)

        unfused_us = bench_us(unfused_rmsnorm, flush_buf=flush_buf)
        triton_norm_us = bench_us(
            lambda: _rmsnorm_triton_kernel[(M,)](x, w, y_tmp, 1e-6, N=6656, BLOCK=8192, num_warps=4),
            flush_buf=flush_buf,
        )
        fused_nq_us = bench_us(
            lambda: _rmsnorm_nvfp4_quant_kernel[(M,)](x, w, q_out, s_out, 1.0, 1e-6, N=6656, BLOCK_K=8192, num_warps=4),
            flush_buf=flush_buf,
        )
        results["fused_rmsnorm_quant"][f"M{M}"] = {
            "unfused_pytorch_rmsnorm_us": round(unfused_us, 2),
            "triton_rmsnorm_us": round(triton_norm_us, 2),
            "fused_rmsnorm_nvfp4_quant_us": round(fused_nq_us, 2),
            "est_saved_per_step_ms_104_calls": round((triton_norm_us * 1.5 - fused_nq_us) * 104 / 1000.0, 3),
        }
        print(f"[rmsnorm] M={M}: unfused={unfused_us:.2f}us triton_norm={triton_norm_us:.2f}us fused_nq={fused_nq_us:.2f}us", flush=True)

    # 3. lm_head + argmax overhead (M=15 draft, M=16/32 verify, N=201088)
    for M in (15, 16, 32):
        logits = torch.randn((M, 201088), dtype=torch.bfloat16, device=device)
        am_us = bench_us(lambda: logits.argmax(dim=-1), flush_buf=flush_buf)
        bytes_mb = M * 201088 * 2 / 1e6
        results["lm_head_argmax"][f"M{M}"] = {
            "argmax_us": round(am_us, 2),
            "logits_mb": round(bytes_mb, 2),
            "bw_gb_s": round(bytes_mb / 1e3 / (am_us * 1e-6), 1),
        }
        print(f"[argmax] M={M}: {am_us:.2f}us ({bytes_mb:.2f} MB)", flush=True)

    # 4. Projected per-step delta summary (52 target layers + 1 lm_head)
    g32 = results["gemms"].get("gate_up_M32", {})
    d32 = results["gemms"].get("down_proj_M32", {})
    q32 = results["gemms"].get("qkv_M32", {})
    o32 = results["gemms"].get("o_proj_M32", {})
    lh32 = results["gemms"].get("lm_head_M32", {})
    lh16 = results["gemms"].get("lm_head_M16", {})

    def _nv_us(e):
        return e.get("nvfp4_scaled_mm", {}).get("us")

    proj = {
        "v13_nsys_ref_us": V13_NSYS_US,
        "gate_up_52x_M32_saved_ms": round(52 * (V13_NSYS_US["gate_up_nvfp4_m32"] - _nv_us(g32)) / 1000.0, 3) if _nv_us(g32) else None,
        "down_52x_M32_saved_ms": round(52 * (V13_NSYS_US["down_w4a4_avg"] - _nv_us(d32)) / 1000.0, 3) if _nv_us(d32) else None,
        "qkv_52x_M32_saved_ms": round(52 * (V13_NSYS_US["w4a16_qkv_o_avg"] - _nv_us(q32)) / 1000.0, 3) if _nv_us(q32) else None,
        "o_proj_52x_M32_saved_ms": round(52 * (V13_NSYS_US["w4a16_qkv_o_avg"] - _nv_us(o32)) / 1000.0, 3) if _nv_us(o32) else None,
        "lm_head_M32_hbm_floor_saved_ms": round((V13_NSYS_US["lm_head_mxfp8_m32"] - lh32["nvfp4_hbm_floor_us"]) / 1000.0, 3) if lh32 else None,
        "lm_head_M16_hbm_floor_saved_ms": round((V13_NSYS_US["lm_head_mxfp8_m16"] - lh16["nvfp4_hbm_floor_us"]) / 1000.0, 3) if lh16 else None,
    }
    results["projected_savings_ms"] = proj
    print("[projected_savings_ms]", json.dumps(proj, indent=2), flush=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[done] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
