#!/usr/bin/env python3
"""Track C1 16 GB consumer GPU PCIe roofline, DMA/compute overlap, and GGUF memory breakdown.

Measures:
  1. Hardware metadata (GPU name, cc, total/free VRAM, PCIe gen/width, CPU/RAM)
  2. H2D & D2H bandwidth (GB/s) for pinned vs pageable buffers (1, 16, 64, 256, 512 MiB)
  3. DMA-vs-compute overlap on a `cudaStreamNonBlocking` copy stream concurrent with
     a BF16 GEMM (M=16, 6656x6656) on the default stream
  4. Exact tensor byte breakdown of target + DFlash-2 GGUFs (using lightweight pure-Python
     GGUF header parser — zero heavy deps) + analytical KV cache sizes (FP16 vs Q4) at
     4k, 16k, 32k + VRAM deficit relative to the GPU's total memory.

Usage:
  python scripts/bench_pcie_roofline.py --model-gguf ... --draft-gguf ... --out c1_roofline.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import time
from pathlib import Path

import torch


# GGUF GGML tensor type block sizes (elements per block) and bytes per block
_GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),     # F32
    1: (1, 2),     # F16
    2: (32, 18),   # Q4_0
    3: (32, 20),   # Q4_1
    6: (32, 22),   # Q5_0
    7: (32, 24),   # Q5_1
    8: (32, 34),   # Q8_0
    9: (32, 36),   # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

_GGUF_VALUE_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_value(f, vtype: int) -> None:
    if vtype == 8:  # string
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # array
        atype, count = struct.unpack("<IQ", f.read(12))
        if atype in _GGUF_VALUE_SIZES:
            f.seek(count * _GGUF_VALUE_SIZES[atype], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_value(f, atype)
    else:
        f.seek(_GGUF_VALUE_SIZES[vtype], os.SEEK_CUR)


def summarize_gguf_bytes(path: str) -> dict:
    """Parse a GGUF header and sum tensor bytes by component (embed, lm_head, layers, other)."""
    if not path or not os.path.isfile(path):
        return {"error": f"missing file: {path}"}
    file_bytes = os.path.getsize(path)
    embed_bytes = 0
    lm_head_bytes = 0
    layer_bytes: dict[int, int] = {}
    other_bytes = 0
    unknown_types: set[int] = set()
    tensor_count = 0

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {"error": f"invalid magic: {magic!r}"}
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        for _ in range(kv_count):
            _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_gguf_value(f, vtype)

        for _ in range(tensor_count):
            name = _read_gguf_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            numel = 1
            for d in dims:
                numel *= d
            if ttype in _GGML_TYPE_INFO:
                blck, tbytes = _GGML_TYPE_INFO[ttype]
                nbytes = (numel // blck) * tbytes
            else:
                unknown_types.add(ttype)
                nbytes = 0

            lname = name.lower()
            m = re.search(r"blk\.(\d+)\.", lname)
            if m:
                idx = int(m.group(1))
                layer_bytes[idx] = layer_bytes.get(idx, 0) + nbytes
            elif "token_embd" in lname or "embed_tokens" in lname:
                embed_bytes += nbytes
            elif "output.weight" in lname or "lm_head" in lname:
                lm_head_bytes += nbytes
            else:
                other_bytes += nbytes

    total_tensor_bytes = embed_bytes + lm_head_bytes + sum(layer_bytes.values()) + other_bytes
    per_layer_vals = list(layer_bytes.values())
    return {
        "file": os.path.basename(path),
        "file_gib": round(file_bytes / (1024**3), 4),
        "tensor_count": tensor_count,
        "num_layers": len(layer_bytes),
        "total_tensor_gib": round(total_tensor_bytes / (1024**3), 4),
        "embed_gib": round(embed_bytes / (1024**3), 4),
        "lm_head_gib": round(lm_head_bytes / (1024**3), 4),
        "layers_total_gib": round(sum(per_layer_vals) / (1024**3), 4),
        "layer_avg_mib": round((sum(per_layer_vals) / len(per_layer_vals)) / (1024**2), 2) if per_layer_vals else 0.0,
        "layer_min_mib": round(min(per_layer_vals) / (1024**2), 2) if per_layer_vals else 0.0,
        "layer_max_mib": round(max(per_layer_vals) / (1024**2), 2) if per_layer_vals else 0.0,
        "other_gib": round(other_bytes / (1024**3), 4),
        "unknown_types": sorted(unknown_types),
    }


def _query_system_info() -> dict:
    info: dict = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
        info["nvidia_smi"] = out
    except Exception as exc:
        info["nvidia_smi_error"] = repr(exc)
    try:
        meminfo = Path("/proc/meminfo").read_text()
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                info["ram_gib"] = round(kb / (1024**2), 2)
                break
    except Exception:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        for line in cpuinfo.splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return info


def bench_pcie_bandwidth(sizes_mib=(1, 16, 64, 256, 512), iters=8) -> dict:
    results = {}
    for pinned in (True, False):
        key = "pinned" if pinned else "pageable"
        results[key] = {}
        for mib in sizes_mib:
            nbytes = mib * 1024 * 1024
            try:
                host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
                dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
                # Warmup
                dev.copy_(host, non_blocking=pinned)
                host.copy_(dev, non_blocking=pinned)
                torch.cuda.synchronize()

                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters):
                    dev.copy_(host, non_blocking=pinned)
                e.record()
                torch.cuda.synchronize()
                h2d_ms = s.elapsed_time(e) / iters

                s.record()
                for _ in range(iters):
                    host.copy_(dev, non_blocking=pinned)
                e.record()
                torch.cuda.synchronize()
                d2h_ms = s.elapsed_time(e) / iters

                results[key][f"{mib}MiB"] = {
                    "h2d_gbps": round((nbytes / 1e9) / (h2d_ms / 1e3), 3),
                    "d2h_gbps": round((nbytes / 1e9) / (d2h_ms / 1e3), 3),
                    "h2d_ms": round(h2d_ms, 3),
                    "d2h_ms": round(d2h_ms, 3),
                }
                del host, dev
            except Exception as exc:
                results[key][f"{mib}MiB"] = {"error": repr(exc)}
    return results


def bench_dma_compute_overlap(copy_mib: int = 256, gemm_m: int = 16, gemm_iters: int = 12) -> dict:
    """Measure overlap between pinned H2D DMA on non-blocking copy stream and BF16 GEMM on default stream."""
    nbytes = copy_mib * 1024 * 1024
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    a = torch.randn((gemm_m, 6656), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((6656, 6656), dtype=torch.bfloat16, device="cuda")
    copy_stream = torch.cuda.Stream(priority=0)
    default_stream = torch.cuda.default_stream()

    # Warmup
    with torch.cuda.stream(copy_stream):
        dev.copy_(host, non_blocking=True)
    for _ in range(5):
        torch.matmul(a, b.t())
    torch.cuda.synchronize()

    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Standalone copy
    s.record(copy_stream)
    with torch.cuda.stream(copy_stream):
        dev.copy_(host, non_blocking=True)
    e.record(copy_stream)
    torch.cuda.synchronize()
    copy_ms = s.elapsed_time(e)

    # Standalone compute burst
    s.record(default_stream)
    for _ in range(gemm_iters):
        torch.matmul(a, b.t())
    e.record(default_stream)
    torch.cuda.synchronize()
    compute_ms = s.elapsed_time(e)

    # Concurrent overlap (wall clock via host perf_counter after sync)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(copy_stream):
        dev.copy_(host, non_blocking=True)
    for _ in range(gemm_iters):
        torch.matmul(a, b.t())
    torch.cuda.synchronize()
    concurrent_ms = (time.perf_counter() - t0) * 1e3

    serial_ms = copy_ms + compute_ms
    ideal_ms = max(copy_ms, compute_ms)
    denom = serial_ms - ideal_ms
    overlap_pct = round(100.0 * max(0.0, serial_ms - concurrent_ms) / denom, 1) if denom > 0 else 0.0
    return {
        "copy_mib": copy_mib,
        "gemm_shape": [gemm_m, 6656, 6656],
        "gemm_iters": gemm_iters,
        "standalone_copy_ms": round(copy_ms, 3),
        "standalone_compute_ms": round(compute_ms, 3),
        "serial_sum_ms": round(serial_ms, 3),
        "concurrent_wall_ms": round(concurrent_ms, 3),
        "overlap_efficiency_pct": overlap_pct,
    }


def analytical_kv_gib(ctx_tokens: int, num_layers: int = 52, kv_heads: int = 8, head_dim: int = 128) -> dict:
    # 2 tensors (K, V) per layer
    f16_bytes = 2 * num_layers * kv_heads * head_dim * ctx_tokens * 2
    # Q4 (4-bit payload + FP16 scale/offset per group of 32 -> ~4.5 bits/elem ~ 0.5625 B/elem)
    q4_bytes = int(2 * num_layers * kv_heads * head_dim * ctx_tokens * 0.5625)
    return {
        "ctx_tokens": ctx_tokens,
        "fp16_kv_gib": round(f16_bytes / (1024**3), 4),
        "q4_kv_gib": round(q4_bytes / (1024**3), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-gguf", default="")
    ap.add_argument("--draft-gguf", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    total_vram_gib = props.total_memory / (1024**3)

    target_summary = summarize_gguf_bytes(args.model_gguf) if args.model_gguf else {}
    draft_summary = summarize_gguf_bytes(args.draft_gguf) if args.draft_gguf else {}
    kv_table = [analytical_kv_gib(c) for c in (4096, 16384, 32768)]

    target_gib = float(target_summary.get("total_tensor_gib", 0.0) or 0.0)
    draft_gib = float(draft_summary.get("total_tensor_gib", 0.0) or 0.0)
    runtime_overhead_gib = 1.2  # CUDA context + activation/scratch + CUDA graphs
    deficit = {}
    for kv in kv_table:
        c = kv["ctx_tokens"]
        deficit[f"ctx_{c}_f16_kv"] = round((target_gib + draft_gib + kv["fp16_kv_gib"] + runtime_overhead_gib) - total_vram_gib, 3)
        deficit[f"ctx_{c}_q4_kv"] = round((target_gib + draft_gib + kv["q4_kv_gib"] + runtime_overhead_gib) - total_vram_gib, 3)

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": props.name,
        "cc": f"{props.major}.{props.minor}",
        "total_vram_gib": round(total_vram_gib, 3),
        "torch": torch.__version__,
        "system": _query_system_info(),
        "pcie_bandwidth": bench_pcie_bandwidth(),
        "dma_compute_overlap": bench_dma_compute_overlap(),
        "gguf_target": target_summary,
        "gguf_draft": draft_summary,
        "kv_analytical": kv_table,
        "estimated_vram_deficit_gib": deficit,
        "assumed_runtime_overhead_gib": runtime_overhead_gib,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[c1_roofline] wrote {args.out}")
    print(f"[c1_roofline] GPU={props.name} VRAM={total_vram_gib:.2f} GiB")
    p512 = report["pcie_bandwidth"]["pinned"].get("512MiB", {})
    print(f"[c1_roofline] pinned 512MiB H2D={p512.get('h2d_gbps')} GB/s D2H={p512.get('d2h_gbps')} GB/s")
    ov = report["dma_compute_overlap"]
    print(f"[c1_roofline] overlap={ov['overlap_efficiency_pct']}% (serial={ov['serial_sum_ms']}ms, concurrent={ov['concurrent_wall_ms']}ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
