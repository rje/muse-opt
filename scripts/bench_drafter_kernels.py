#!/usr/bin/env python3
"""Standalone RTX 3090 Triton microbenchmark for DFlash-2 5-layer drafter GEMMs (M=16).

Compares exact Muse Glimmer 1.5 DFlash-2 linear shapes on the target GPU:
  1. Baseline `int4_quantized_gemm._launch_w4a16` (Q4_K -> _int4_w4a16_splitk_kernel)
  2. `q4_zpf16_a8_small_m_gemm` (M=16 INT8 tensor cores -- what --draft-torchao 8da4w unlocks)
  3. `q4_zpf16_a8_gated_gemm` (fused gate_up [39936, 6656] + SwiGLU at M=16)
  4. `torch.nn.functional.linear` BF16 dense reference
  5. Theoretical 4-bit weight-read bandwidth floor at GPU peak bandwidth

Each kernel benchmark runs in its own try/except so a signature mismatch on one candidate
does not prevent measuring the others.

Usage:
  PYTHONPATH=/opt/executorch python3 scripts/bench_drafter_kernels.py --out drafter_kernel_microbench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import types

import torch


# DFlash-2 5-layer drafter config (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)
# hidden=6656, heads=32, kv_heads=8, head_dim=128, intermediate=19968, num_layers=5, block=16
DRAFTER_SHAPES = [
    ("q_proj", 4096, 6656),
    ("k_proj", 1024, 6656),
    ("v_proj", 1024, 6656),
    ("o_proj", 6656, 4096),
    ("gate_proj", 19968, 6656),
    ("up_proj", 19968, 6656),
    ("down_proj", 6656, 19968),
]
NUM_LAYERS = 5
M_BATCH = 16


def bench_cuda_ms(fn, warmup: int = 15, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def make_w4a16_inputs(M: int, N: int, K: int, device="cuda"):
    # Superblock = 256 (8 groups of 32). qdata: [N, K//2] uint8; scale/zero: [N, K//32] uint8; steps: [N, K//256] fp16.
    x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    qdata = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=device)
    scale = torch.randint(1, 32, (N, K // 32), dtype=torch.uint8, device=device)
    scale_step = torch.full((N, K // 256), 0.01, dtype=torch.float16, device=device)
    zero = torch.randint(0, 16, (N, K // 32), dtype=torch.uint8, device=device)
    zero_step = torch.full((N, K // 256), 0.01, dtype=torch.float16, device=device)
    return x, qdata, scale, scale_step, zero, zero_step


def make_q4_zpf16_inputs(M: int, N: int, K: int, device="cuda"):
    # Per-token INT8 activations + group-256 packed INT4 weights.
    codes = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=device)
    a_scale = torch.full((M,), 0.01, dtype=torch.float32, device=device)
    group_sum = torch.randint(-1000, 1000, (M, K // 256), dtype=torch.int32, device=device)
    qdata = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=device)
    scale = torch.full((N, K // 256), 0.02, dtype=torch.float16, device=device)
    offset = torch.full((N, K // 256), -8.0, dtype=torch.float16, device=device)
    return codes, a_scale, group_sum, qdata, scale, offset


def _install_lightweight_executorch_ns(et_root: str) -> None:
    """Register lightweight namespace packages so importing pure-Python Triton kernels
    under executorch/backends/cuda/triton/kernels never triggers heavy top-level __init__.py."""
    pkgs = [
        ("executorch", et_root),
        ("executorch.backends", os.path.join(et_root, "backends")),
        ("executorch.backends.cuda", os.path.join(et_root, "backends", "cuda")),
        ("executorch.backends.cuda.autotune", os.path.join(et_root, "backends", "cuda", "autotune")),
        ("executorch.backends.cuda.triton", os.path.join(et_root, "backends", "cuda", "triton")),
        ("executorch.backends.cuda.triton.kernels", os.path.join(et_root, "backends", "cuda", "triton", "kernels")),
    ]
    for mod_name, path in pkgs:
        if os.path.isdir(path) and mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = [path]
            sys.modules[mod_name] = m


def run_benchmark(executorch_root: str | None) -> dict:
    if executorch_root:
        _install_lightweight_executorch_ns(executorch_root)

    props = torch.cuda.get_device_properties(0)
    # Approximate peak memory bandwidth for known consumer GPUs if not reported.
    peak_gbps = 936.0 if "3090" in props.name else (1008.0 if "4090" in props.name else (1792.0 if "5090" in props.name else 936.0))
    bytes_per_layer_4bit = sum(N * K * 0.5 for _, N, K in DRAFTER_SHAPES)
    roofline_ms_per_step = (bytes_per_layer_4bit * NUM_LAYERS) / (peak_gbps * 1e6)

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": props.name,
        "cc": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "num_layers": NUM_LAYERS,
        "m_batch": M_BATCH,
        "bytes_per_step_4bit_gb": round(bytes_per_layer_4bit * NUM_LAYERS / 1e9, 4),
        "roofline_peak_gbps": peak_gbps,
        "roofline_4bit_ms_per_step": round(roofline_ms_per_step, 3),
        "candidates": {},
    }

    # 1. BF16 torch.nn.functional.linear reference
    try:
        per_shape = {}
        total_layer_ms = 0.0
        for name, N, K in DRAFTER_SHAPES:
            x = torch.randn((M_BATCH, K), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
            ms = bench_cuda_ms(lambda: torch.nn.functional.linear(x, w), warmup=10, iters=40)
            per_shape[name] = round(ms, 4)
            total_layer_ms += ms
        report["candidates"]["bf16_cublas"] = {
            "per_shape_ms": per_shape,
            "per_layer_ms": round(total_layer_ms, 4),
            "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
        }
        print(f"[microbench] bf16_cublas: {total_layer_ms * NUM_LAYERS:.3f} ms/step")
    except Exception as exc:
        report["candidates"]["bf16_cublas"] = {"error": repr(exc), "trace": traceback.format_exc()[-800:]}

    # 2. Baseline int4_quantized_gemm (_int4_w4a16_splitk_kernel)
    try:
        from executorch.backends.cuda.triton.kernels import int4_quantized_gemm as iq  # type: ignore

        splitk_sweep = {}
        for sk in (1, 2, 4, 8):
            per_shape = {}
            total_layer_ms = 0.0
            for name, N, K in DRAFTER_SHAPES:
                x, qdata, scale, scale_step, zero, zero_step = make_w4a16_inputs(M_BATCH, N, K)
                ms = bench_cuda_ms(
                    lambda: iq._launch_w4a16(16, x, qdata, scale, scale_step, zero, zero_step, 32, split_k=sk),
                    warmup=10,
                    iters=40,
                )
                per_shape[name] = round(ms, 4)
                total_layer_ms += ms
            splitk_sweep[f"split_k_{sk}"] = {
                "per_shape_ms": per_shape,
                "per_layer_ms": round(total_layer_ms, 4),
                "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
            }
            print(f"[microbench] w4a16_splitk (sk={sk}): {total_layer_ms * NUM_LAYERS:.3f} ms/step")
        report["candidates"]["int4_w4a16_splitk"] = splitk_sweep
    except Exception as exc:
        print(f"[microbench] int4_w4a16_splitk FAILED: {exc!r}")
        report["candidates"]["int4_w4a16_splitk"] = {"error": repr(exc), "trace": traceback.format_exc()[-1000:]}

    # 3. q4_zpf16_a8_small_m_gemm (M=16 INT8 tensor cores)
    try:
        from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_small_m_gemm as qsm  # type: ignore

        per_shape = {}
        total_layer_ms = 0.0
        for name, N, K in DRAFTER_SHAPES:
            codes, a_scale, gsum, qdata, scale, offset = make_q4_zpf16_inputs(M_BATCH, N, K)
            ms = bench_cuda_ms(
                lambda: qsm._launch(16, codes, a_scale, gsum, qdata, scale, offset),
                warmup=10,
                iters=40,
            )
            per_shape[name] = round(ms, 4)
            total_layer_ms += ms
        report["candidates"]["q4_zpf16_a8_small_m_16"] = {
            "per_shape_ms": per_shape,
            "per_layer_ms": round(total_layer_ms, 4),
            "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
        }
        print(f"[microbench] q4_zpf16_a8_small_m_16: {total_layer_ms * NUM_LAYERS:.3f} ms/step")
    except Exception as exc:
        print(f"[microbench] q4_zpf16_a8_small_m_16 FAILED: {exc!r}")
        report["candidates"]["q4_zpf16_a8_small_m_16"] = {"error": repr(exc), "trace": traceback.format_exc()[-1000:]}

    # 4. q4_zpf16_a8_gated_gemm (fused gate_up + SwiGLU at M=16)
    try:
        from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_gated_gemm as qgg  # type: ignore
        from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_small_m_gemm as qsm  # type: ignore

        per_shape = {}
        total_layer_ms = 0.0
        for name, N, K in [("q_proj", 4096, 6656), ("k_proj", 1024, 6656), ("v_proj", 1024, 6656), ("o_proj", 6656, 4096), ("down_proj", 6656, 19968)]:
            codes, a_scale, gsum, qdata, scale, offset = make_q4_zpf16_inputs(M_BATCH, N, K)
            ms = bench_cuda_ms(lambda: qsm._launch(16, codes, a_scale, gsum, qdata, scale, offset), warmup=10, iters=40)
            per_shape[name] = round(ms, 4)
            total_layer_ms += ms
        # Fused gate_up [39936, 6656]
        codes, a_scale, gsum, qdata, scale, offset = make_q4_zpf16_inputs(M_BATCH, 39936, 6656)
        ms_gu = bench_cuda_ms(lambda: qgg._launch(16, codes, a_scale, gsum, qdata, scale, offset, swiglu_fp32=False), warmup=10, iters=40)
        per_shape["fused_gate_up"] = round(ms_gu, 4)
        total_layer_ms += ms_gu
        report["candidates"]["q4_zpf16_a8_fused_gate_up_16"] = {
            "per_shape_ms": per_shape,
            "per_layer_ms": round(total_layer_ms, 4),
            "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
        }
        print(f"[microbench] q4_zpf16_a8_fused_gate_up_16: {total_layer_ms * NUM_LAYERS:.3f} ms/step")
    except Exception as exc:
        print(f"[microbench] q4_zpf16_a8_fused_gate_up_16 FAILED: {exc!r}")
        report["candidates"]["q4_zpf16_a8_fused_gate_up_16"] = {"error": repr(exc), "trace": traceback.format_exc()[-1000:]}

    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executorch-root", default="/opt/executorch")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    et_root = os.path.abspath(args.executorch_root)
    report = run_benchmark(et_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[microbench] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
