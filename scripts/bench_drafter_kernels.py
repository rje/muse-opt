#!/usr/bin/env python3
"""Standalone RTX 3090 Triton microbenchmark for DFlash-2 5-layer drafter GEMMs (M=16).

Compares exact Muse Glimmer 1.5 DFlash-2 linear shapes on the target GPU without
triggering Triton re-autotuning inside timed loops:
  1. `torch.nn.functional.linear` BF16 dense reference
  2. Baseline `int4_quantized_gemm` (Q4_K -> `_int4_w4a16_splitk_kernel`, each split_k isolated)
  3. `q4_zpf16_a8_small_m_gemm` (M=16 INT8 tensor cores -- unlocked by `--draft-torchao 8da4w`)
  4. `q4_zpf16_a8_gated_gemm` (fused gate_up [39936, 6656] + SwiGLU at M=16)
  5. Theoretical 4-bit weight-read bandwidth floor at GPU peak bandwidth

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
SANITY_MAX_MS_PER_STEP = 50.0


def bench_cuda_ms(fn, warmup: int = 10, iters: int = 40) -> float:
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
    # `q4_zpf16_a8_small_m_gemm` expects `a_scale` in float16.
    codes = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=device)
    a_scale = torch.full((M,), 0.01, dtype=torch.float16, device=device)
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
        ("executorch.backends.cuda.utils", os.path.join(et_root, "backends", "cuda", "utils")),
        ("executorch.backends.cuda.triton", os.path.join(et_root, "backends", "cuda", "triton")),
        ("executorch.backends.cuda.triton.kernels", os.path.join(et_root, "backends", "cuda", "triton", "kernels")),
    ]
    for mod_name, path in pkgs:
        if os.path.isdir(path) and mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = [path]
            sys.modules[mod_name] = m


def _annotate_sanity(entry: dict, label: str) -> dict:
    ms = entry.get("five_layer_ms_per_step")
    if isinstance(ms, (int, float)) and ms > SANITY_MAX_MS_PER_STEP:
        msg = f"exceeds {SANITY_MAX_MS_PER_STEP:.0f}ms/step — suspect autotune/compile inside timed loop"
        entry["sanity_warning"] = msg
        print(f"[microbench] WARNING ({label}): {ms:.3f} ms/step {msg}")
    return entry


def run_benchmark(executorch_root: str | None) -> dict:
    if executorch_root:
        _install_lightweight_executorch_ns(executorch_root)

    props = torch.cuda.get_device_properties(0)
    peak_gbps = (
        936.0
        if "3090" in props.name
        else (1008.0 if "4090" in props.name else (1792.0 if "5090" in props.name else 936.0))
    )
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
        report["candidates"]["bf16_cublas"] = _annotate_sanity(
            {
                "per_shape_ms": per_shape,
                "per_layer_ms": round(total_layer_ms, 4),
                "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
            },
            "bf16_cublas",
        )
        print(f"[microbench] bf16_cublas: {total_layer_ms * NUM_LAYERS:.3f} ms/step")
    except Exception as exc:
        report["candidates"]["bf16_cublas"] = {"error": repr(exc), "trace": traceback.format_exc()[-800:]}

    # 2. Baseline int4_quantized_gemm (_int4_w4a16_splitk_kernel / direct), each split_k isolated
    try:
        import triton
        from executorch.backends.cuda.triton.kernels import int4_quantized_gemm as iq  # type: ignore
        from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (  # type: ignore
            check_split_k,
            splitk_reduce,
        )

        splitk_sweep: dict = {}
        tile_cfgs = iq.int4_autotune_configs(16)
        for sk in (1, 2, 4, 8):
            try:
                per_shape = {}
                best_cfgs = {}
                total_layer_ms = 0.0
                for name, N, K in DRAFTER_SHAPES:
                    check_split_k(sk, K, 256)
                    x, qdata, scale, scale_step, zero, zero_step = make_w4a16_inputs(M_BATCH, N, K)
                    out = torch.empty((M_BATCH, N), dtype=torch.bfloat16, device="cuda")
                    partial = (
                        torch.empty((sk, M_BATCH, N), dtype=torch.float32, device="cuda")
                        if sk > 1
                        else out
                    )
                    stride_os = partial.stride(0) if sk > 1 else 0
                    kernel = iq._int4_w4a16_direct_kernel if sk == 1 else iq._int4_w4a16_splitk_kernel
                    best_ms = None
                    best_meta = None
                    last_err = None
                    for cfg in tile_cfgs:
                        bm = cfg.kwargs["BLOCK_M"]
                        bn = cfg.kwargs["BLOCK_N"]
                        ps = cfg.kwargs["PIPELINE_STAGES"]
                        n_tiles = triton.cdiv(N, bn)
                        m_tiles = triton.cdiv(M_BATCH, bm)
                        if sk > 1:
                            grid = (n_tiles, sk, m_tiles) if m_tiles > 1 else (n_tiles, sk)
                        else:
                            grid = (n_tiles, m_tiles) if m_tiles > 1 else (n_tiles,)

                        def _run_w4a16():
                            kernel[grid](
                                x, qdata, scale, scale_step, zero, zero_step,
                                partial, M_BATCH, N, K,
                                x.stride(0), x.stride(1),
                                qdata.stride(0), qdata.stride(1),
                                scale.stride(0), scale.stride(1),
                                scale_step.stride(0), scale_step.stride(1),
                                zero.stride(0), zero.stride(1),
                                zero_step.stride(0), zero_step.stride(1),
                                stride_os, partial.stride(-2), partial.stride(-1),
                                STATIC_M=0, BUCKET=16,
                                BLOCK_M=bm, BLOCK_N=bn,
                                SPLIT_K=sk, PIPELINE_STAGES=ps,
                                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                            )
                            if sk > 1:
                                splitk_reduce(partial, out, 16, 64)

                        try:
                            ms = bench_cuda_ms(_run_w4a16, warmup=5, iters=25)
                            if best_ms is None or ms < best_ms:
                                best_ms = ms
                                best_meta = {
                                    "BLOCK_M": bm, "BLOCK_N": bn,
                                    "warps": cfg.num_warps, "stages": cfg.num_stages,
                                }
                        except Exception as cfg_exc:
                            last_err = cfg_exc
                    if best_ms is None:
                        raise RuntimeError(f"all configs failed for {name} (sk={sk}): {last_err!r}")
                    per_shape[name] = round(best_ms, 4)
                    best_cfgs[name] = best_meta
                    total_layer_ms += best_ms
                entry = _annotate_sanity(
                    {
                        "per_shape_ms": per_shape,
                        "best_configs": best_cfgs,
                        "per_layer_ms": round(total_layer_ms, 4),
                        "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
                    },
                    f"w4a16_splitk_sk{sk}",
                )
                splitk_sweep[f"split_k_{sk}"] = entry
                print(f"[microbench] w4a16_splitk (sk={sk}): {total_layer_ms * NUM_LAYERS:.3f} ms/step")
            except Exception as sk_exc:
                print(f"[microbench] w4a16_splitk (sk={sk}) FAILED: {sk_exc!r}")
                splitk_sweep[f"split_k_{sk}"] = {"error": repr(sk_exc), "trace": traceback.format_exc()[-800:]}
        report["candidates"]["int4_w4a16_splitk"] = splitk_sweep
    except Exception as exc:
        print(f"[microbench] int4_w4a16_splitk IMPORT/SETUP FAILED: {exc!r}")
        report["candidates"]["int4_w4a16_splitk"] = {"error": repr(exc), "trace": traceback.format_exc()[-1000:]}

    # 3. q4_zpf16_a8_small_m_gemm (M=16 INT8 tensor cores, direct kernel launch — no autotuner loop)
    small_m_best_ms: dict[str, float] = {}
    small_m_best_cfg: dict[str, dict] = {}
    try:
        import triton
        from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_small_m_gemm as qsm  # type: ignore
        from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (  # type: ignore
            check_split_k,
            splitk_reduce,
        )

        tiles = qsm._TILE_SPACE[16]
        total_layer_ms = 0.0
        for name, N, K in DRAFTER_SHAPES:
            codes, a_scale, gsum, qdata, scale, offset = make_q4_zpf16_inputs(M_BATCH, N, K)
            out = torch.empty((M_BATCH, N), dtype=torch.bfloat16, device="cuda")
            best_ms = None
            best_meta = None
            last_err = None
            for sk in (1, 2, 4, 8):
                try:
                    check_split_k(sk, K, 256)
                except Exception:
                    continue
                partial = (
                    torch.empty((sk, M_BATCH, N), dtype=torch.float32, device="cuda")
                    if sk > 1
                    else out
                )
                stride_os = partial.stride(0) if sk > 1 else 0
                for bm, bn, warps, stages in tiles:
                    trips = triton.cdiv(K // 256, sk)
                    if stages > max(1, trips):
                        continue
                    grid = (triton.cdiv(N, bn), triton.cdiv(M_BATCH, bm), sk)

                    def _run_qsm():
                        qsm._q4_zpf16_a8_kernel[grid](
                            codes, a_scale, gsum, qdata, scale, offset,
                            partial, M_BATCH, N, K,
                            stride_os, partial.stride(-2), partial.stride(-1),
                            MIN_M=0, MAX_M=16, GROUP_SIZE=256,
                            BLOCK_M=bm, BLOCK_N=bn,
                            SPLIT_K=sk, PIPELINE_STAGES=stages,
                            num_warps=warps, num_stages=stages,
                        )
                        if sk > 1:
                            splitk_reduce(partial, out, 16, 64)

                    try:
                        ms = bench_cuda_ms(_run_qsm, warmup=8, iters=35)
                        if best_ms is None or ms < best_ms:
                            best_ms = ms
                            best_meta = {
                                "split_k": sk, "BLOCK_M": bm, "BLOCK_N": bn,
                                "warps": warps, "stages": stages,
                            }
                    except Exception as cfg_exc:
                        last_err = cfg_exc
            if best_ms is None:
                raise RuntimeError(f"all configs failed for {name}: {last_err!r}")
            small_m_best_ms[name] = round(best_ms, 4)
            small_m_best_cfg[name] = best_meta
            total_layer_ms += best_ms
        report["candidates"]["q4_zpf16_a8_small_m_16"] = _annotate_sanity(
            {
                "per_shape_ms": small_m_best_ms,
                "best_configs": small_m_best_cfg,
                "per_layer_ms": round(total_layer_ms, 4),
                "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
            },
            "q4_zpf16_a8_small_m_16",
        )
        print(f"[microbench] q4_zpf16_a8_small_m_16: {total_layer_ms * NUM_LAYERS:.3f} ms/step")
    except Exception as exc:
        print(f"[microbench] q4_zpf16_a8_small_m_16 FAILED: {exc!r}")
        report["candidates"]["q4_zpf16_a8_small_m_16"] = {"error": repr(exc), "trace": traceback.format_exc()[-1000:]}

    # 4. q4_zpf16_a8_gated_gemm (fused gate_up [39936, 6656] + SwiGLU at M=16)
    try:
        import triton
        from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_gated_gemm as qgg  # type: ignore
        from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import check_split_k  # type: ignore

        needed = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")
        per_shape = {k: small_m_best_ms[k] for k in needed if k in small_m_best_ms}
        best_cfgs = {k: small_m_best_cfg[k] for k in needed if k in small_m_best_cfg}
        if len(per_shape) != len(needed):
            raise RuntimeError("missing q4_zpf16_a8_small_m_16 timings for non-gated layers")

        N_gu, K_gu = 39936, 6656
        codes, a_scale, gsum, qdata, scale, offset = make_q4_zpf16_inputs(M_BATCH, N_gu, K_gu)
        out = torch.empty((M_BATCH, N_gu // 2), dtype=torch.bfloat16, device="cuda")
        tiles_gu = qgg._TILE_SPACE[16]
        best_ms = None
        best_meta = None
        last_err = None
        for sk in (1, 2, 4, 8):
            try:
                check_split_k(sk, K_gu, 256)
            except Exception:
                continue
            partial = (
                torch.empty((sk, M_BATCH, N_gu), dtype=torch.float32, device="cuda")
                if sk > 1
                else out
            )
            stride_os = partial.stride(0) if sk > 1 else 0
            for bm, bn, warps, stages in tiles_gu:
                trips = triton.cdiv(K_gu // 256, sk)
                if stages > max(1, trips):
                    continue
                grid = (triton.cdiv(N_gu, bn), triton.cdiv(M_BATCH, bm), sk)

                def _run_gu():
                    qgg._q4_zpf16_a8_gate_up_kernel[grid](
                        codes, a_scale, gsum, qdata, scale, offset,
                        partial, M_BATCH, N_gu, K_gu,
                        stride_os, partial.stride(-2), partial.stride(-1),
                        MIN_M=0, MAX_M=16, GROUP_SIZE=256,
                        BLOCK_M=bm, BLOCK_N=bn,
                        SPLIT_K=sk, PIPELINE_STAGES=stages,
                        SWIGLU_FP32=False,
                        num_warps=warps, num_stages=stages,
                    )
                    if sk > 1:
                        qgg._reduce(partial, a_scale, out, scale=False, swiglu_fp32=False)

                try:
                    ms = bench_cuda_ms(_run_gu, warmup=8, iters=35)
                    if best_ms is None or ms < best_ms:
                        best_ms = ms
                        best_meta = {
                            "split_k": sk, "BLOCK_M": bm, "BLOCK_N": bn,
                            "warps": warps, "stages": stages,
                        }
                except Exception as cfg_exc:
                    last_err = cfg_exc
        if best_ms is None:
            raise RuntimeError(f"all configs failed for fused_gate_up: {last_err!r}")
        per_shape["fused_gate_up"] = round(best_ms, 4)
        best_cfgs["fused_gate_up"] = best_meta
        total_layer_ms = sum(per_shape.values())
        report["candidates"]["q4_zpf16_a8_fused_gate_up_16"] = _annotate_sanity(
            {
                "per_shape_ms": per_shape,
                "best_configs": best_cfgs,
                "per_layer_ms": round(total_layer_ms, 4),
                "five_layer_ms_per_step": round(total_layer_ms * NUM_LAYERS, 3),
            },
            "q4_zpf16_a8_fused_gate_up_16",
        )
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
