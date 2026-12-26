#!/usr/bin/env python3
"""Local RTX 5080 (sm_120) microbenchmark for v1.3 (f5) kernel candidates:
  1. Standalone bit-exact parity check: hardware PTX NVFP4 KV decode
     (cvt.rn.f16x2.e2m1x2 + float8e4nv -> fp16 -> bf16) vs upstream software
     bit-ops (_e2m1_bf16_bits + software E4M3 decode) across ALL 256 q bytes x
     ALL valid non-negative E4M3 scales (0..126).
  2. 480K anchor SDPA microbench (H_q=32, H_kv=2, D=256, kv_len=480_000):
     sw_bf16 vs hw_bf16 vs hw_fp16dot across M={16,32}, NUM_SPLITS={32,64},
     BLOCK_N={64,128}, num_warps={4,8}.
  3. Sliding-window tree=32 SDPA microbench (window=4096, ring=4096, M=32, NS=8).
  4. High-occupancy _sdpa_varlen_tree_merge_kernel microbench:
     baseline (n_m_tiles, Hkv) vs sub_m16 vs sub_m16_d128 across M={16,32}, NS={8,32,64}.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Helpers: timing (CUDA events with L2 flush for realistic HBM latency)
# ---------------------------------------------------------------------------
def bench_us(fn, *, warmup: int = 8, iters: int = 40, flush_buf: torch.Tensor | None = None) -> float:
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    times = []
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


# ---------------------------------------------------------------------------
# Suite 1A: Standalone NVFP4 KV decode exact parity
# ---------------------------------------------------------------------------
@triton.jit
def _e2m1_bf16_bits(c):
    e = (c >> 1) & 3
    m = c & 1
    mag = tl.where(e == 0, m * 0x3F00, ((e + 126) << 7) | (m << 6))
    return mag | ((c & 8) << 12)


@triton.jit
def _decode_sw_bf16(q_u8, s_u8, BLOCK_N: tl.constexpr, D: tl.constexpr):
    s = s_u8.to(tl.uint32)
    normal = (((s & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    scale = tl.where(((s >> 3) & 15) == 0, (s & 7).to(tl.float32) * 2.0**-9, normal)
    scale = tl.broadcast_to(scale[:, :, None], (BLOCK_N, D // 16, 8)).reshape((BLOCK_N, D // 2))
    qi = q_u8.to(tl.uint32)
    lo = (_e2m1_bf16_bits(qi & 15) << 16).to(tl.float32, bitcast=True)
    hi = (_e2m1_bf16_bits(qi >> 4) << 16).to(tl.float32, bitcast=True)
    lo = (lo * scale).to(tl.bfloat16)
    hi = (hi * scale).to(tl.bfloat16)
    return tl.join(lo, hi).reshape((BLOCK_N, D))


@triton.jit
def _decode_hw_fp16(q_u8, s_u8, BLOCK_N: tl.constexpr, D: tl.constexpr):
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,r",
        args=[q_u8.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    sf_h = s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    sf = tl.broadcast_to(sf_h[:, :, None], (BLOCK_N, D // 16, 8)).reshape((BLOCK_N, D // 2))
    lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sf
    hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sf
    return tl.join(lo, hi).reshape((BLOCK_N, D))


@triton.jit
def _parity_dequant_kernel(Q_ptr, S_ptr, Out_sw_ptr, Out_hw_ptr, N_ROWS: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    offs_q = tl.arange(0, D // 2)
    offs_s = tl.arange(0, D // 16)
    offs_d = tl.arange(0, D)
    row = pid * 16 + tl.arange(0, 16)
    q = tl.load(Q_ptr + row[:, None] * (D // 2) + offs_q[None, :])
    s = tl.load(S_ptr + row[:, None] * (D // 16) + offs_s[None, :])
    sw = _decode_sw_bf16(q, s, 16, D)
    hw = _decode_hw_fp16(q, s, 16, D).to(tl.bfloat16)
    tl.store(Out_sw_ptr + row[:, None] * D + offs_d[None, :], sw)
    tl.store(Out_hw_ptr + row[:, None] * D + offs_d[None, :], hw)


def run_dequant_parity() -> dict[str, Any]:
    # Test all 256 possible byte values x all 127 valid non-negative E4M3 scales (0..126)
    D = 256
    n_pairs = 256 * 127
    n_rows = triton.cdiv(n_pairs, D // 2)
    n_rows = triton.cdiv(n_rows, 16) * 16
    idx = torch.arange(n_rows * (D // 2), device="cuda", dtype=torch.int64) % n_pairs
    q = (idx % 256).to(torch.uint8).reshape(n_rows, D // 2).contiguous()
    # Every 8 code bytes share one scale: make every scale 0..126 appear with every byte 0..255!
    s_idx = torch.arange(n_rows * (D // 16), device="cuda", dtype=torch.int64) % 127
    s = s_idx.to(torch.uint8).reshape(n_rows, D // 16).contiguous()
    # Also do an exhaustive 2D grid where row r has constant scale s = r % 127 and cols cover all 256 bytes!
    n_rows2 = 128
    q2 = torch.arange(256, device="cuda", dtype=torch.uint8).reshape(2, 128).repeat(n_rows2 // 2, 1).contiguous()
    s2 = (torch.arange(n_rows2, device="cuda", dtype=torch.int64) % 127).to(torch.uint8)[:, None].repeat(1, D // 16).contiguous()
    out_sw = torch.empty((n_rows2, D), device="cuda", dtype=torch.bfloat16)
    out_hw = torch.empty((n_rows2, D), device="cuda", dtype=torch.bfloat16)
    _parity_dequant_kernel[(n_rows2 // 16,)](q2, s2, out_sw, out_hw, N_ROWS=n_rows2, D=D, num_warps=4)
    # Note: compare values (treat +0.0 == -0.0)
    diff = (out_sw.float() - out_hw.float()).abs()
    max_abs = float(diff.max().item())
    n_mismatch = int((diff > 0).sum().item())
    bit_sw = out_sw.view(torch.uint16)
    bit_hw = out_hw.view(torch.uint16)
    n_bit_mismatch = int((bit_sw != bit_hw).sum().item())
    # Also check with 2nd byte half (128..255) paired with all scales using offset
    s3 = ((torch.arange(n_rows2, device="cuda", dtype=torch.int64) // 2) % 127).to(torch.uint8)[:, None].repeat(1, D // 16).contiguous()
    _parity_dequant_kernel[(n_rows2 // 16,)](q2, s3, out_sw, out_hw, N_ROWS=n_rows2, D=D, num_warps=4)
    diff3 = (out_sw.float() - out_hw.float()).abs()
    # Exhaustive sweep across scales 0..126 for all 256 byte codes
    all_max = max(max_abs, float(diff3.max().item()))
    for s_off in (0, 64):
        s_test = ((torch.arange(n_rows2, device="cuda", dtype=torch.int64) // 2 + s_off) % 127).to(torch.uint8)[:, None].repeat(1, D // 16).contiguous()
        _parity_dequant_kernel[(n_rows2 // 16,)](q2, s_test, out_sw, out_hw, N_ROWS=n_rows2, D=D, num_warps=4)
        all_max = max(all_max, float((out_sw.float() - out_hw.float()).abs().max().item()))
    return {
        "max_abs_value_diff": all_max,
        "n_value_mismatch": n_mismatch,
        "n_bit_mismatch": n_bit_mismatch,
    }


# ---------------------------------------------------------------------------
# Suite 1B: 480K Anchor SDPA & Sliding-Window tree=32 SDPA
# ---------------------------------------------------------------------------
@triton.jit
def _sdpa_nvfp4_split_kernel(
    Q_ptr, K_ptr, V_ptr, O_part_ptr, M_part_ptr, L_part_ptr,
    KV_LEN, sm_scale,
    stride_qh, stride_qt,
    stride_kr, stride_kh,
    stride_vr, stride_vh,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    DECODE_MODE: tl.constexpr,  # 0=sw_bf16, 1=hw_bf16, 2=hw_fp16dot
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
):
    m_tile = tl.program_id(0)
    h_kv = tl.program_id(1)
    split = tl.program_id(2)

    offs_m = tl.arange(0, BLOCK_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)

    q_bf16 = tl.load(
        Q_ptr + h_q[:, None] * stride_qh + r[:, None] * stride_qt + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if DECODE_MODE == 2:
        q = q_bf16.to(tl.float16)
    else:
        q = q_bf16

    if WINDOW > 0:
        lo_total = tl.maximum(0, KV_LEN - WINDOW)
    else:
        lo_total = 0
    total_len = KV_LEN - lo_total
    n_blks = tl.cdiv(total_len, BLOCK_N)
    blks_per_split = tl.cdiv(n_blks, NUM_SPLITS)
    blk_lo = split * blks_per_split
    blk_hi = tl.minimum(blk_lo + blks_per_split, n_blks)

    k_base = K_ptr + h_kv * stride_kh
    v_base = V_ptr + h_kv * stride_vh
    offs_qbytes = tl.arange(0, HEAD_DIM // 2)
    offs_sbytes = tl.arange(0, HEAD_DIM // 16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for b in range(blk_lo, blk_hi):
        n0 = lo_total + b * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < KV_LEN
        rows = (offs_n % RING) if RING > 0 else offs_n

        kr = k_base + rows[:, None] * stride_kr
        kq = tl.load(kr + offs_qbytes[None, :], mask=n_valid[:, None], other=0)
        ks = tl.load(kr + (HEAD_DIM // 2) + offs_sbytes[None, :], mask=n_valid[:, None], other=0)
        if DECODE_MODE == 0:
            k = _decode_sw_bf16(kq, ks, BLOCK_N, HEAD_DIM)
        elif DECODE_MODE == 1:
            k = _decode_hw_fp16(kq, ks, BLOCK_N, HEAD_DIM).to(tl.bfloat16)
        else:
            k = _decode_hw_fp16(kq, ks, BLOCK_N, HEAD_DIM)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        qk = tl.where(n_valid[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.exp(qk - safe_m[:, None])
        alpha = tl.exp(m_i - safe_m)

        vr = v_base + rows[:, None] * stride_vr
        vq = tl.load(vr + offs_qbytes[None, :], mask=n_valid[:, None], other=0)
        vs = tl.load(vr + (HEAD_DIM // 2) + offs_sbytes[None, :], mask=n_valid[:, None], other=0)
        if DECODE_MODE == 0:
            v = _decode_sw_bf16(vq, vs, BLOCK_N, HEAD_DIM)
        elif DECODE_MODE == 1:
            v = _decode_hw_fp16(vq, vs, BLOCK_N, HEAD_DIM).to(tl.bfloat16)
        else:
            v = _decode_hw_fp16(vq, vs, BLOCK_N, HEAD_DIM)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    slot = ((m_tile * NUM_SPLITS + split) * tl.num_programs(1) + h_kv) * BLOCK_M + offs_m
    tl.store(O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :], acc, mask=(m_i > -float("inf"))[:, None])
    tl.store(M_part_ptr + slot, m_i)
    tl.store(L_part_ptr + slot, l_i)


# ---------------------------------------------------------------------------
# Suite 2: High-Occupancy _sdpa_varlen_tree_merge_kernel
# ---------------------------------------------------------------------------
@triton.jit
def _merge_baseline_kernel(
    O_part_ptr, M_part_ptr, L_part_ptr, O_ptr,
    stride_oh, stride_ot,
    M_TOKENS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_GROUPS: tl.constexpr,
):
    m_tile = tl.program_id(0)
    h_kv = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    n_h = tl.num_programs(1)
    for s in range(0, NUM_SPLITS):
        slot = ((m_tile * NUM_SPLITS + s) * n_h + h_kv) * BLOCK_M + offs_m
        m_s = tl.load(M_part_ptr + slot)
        l_s = tl.load(L_part_ptr + slot)
        valid = m_s > -float("inf")
        o_s = tl.load(O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :], mask=valid[:, None], other=0.0)
        m_ij = tl.maximum(m_i, m_s)
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        beta = tl.where(valid, tl.exp(m_s - safe_m), 0.0)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_i = l_i * alpha + l_s * beta
        m_i = m_ij
    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(O_ptr + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :], out.to(O_ptr.dtype.element_ty), mask=row_valid[:, None])


@triton.jit
def _merge_subtile_kernel(
    O_part_ptr, M_part_ptr, L_part_ptr, O_ptr,
    stride_oh, stride_ot,
    H_KV: tl.constexpr,
    M_TOKENS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr, SUB_M: tl.constexpr,
    HEAD_DIM: tl.constexpr, SUB_D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    N_SUB_M: tl.constexpr = BLOCK_M // SUB_M
    N_SUB_D: tl.constexpr = HEAD_DIM // SUB_D
    pid0 = tl.program_id(0)
    m_tile = pid0 // N_SUB_M
    sub_m = pid0 % N_SUB_M
    h_kv = tl.program_id(1)
    sub_d = tl.program_id(2)

    offs_m = sub_m * SUB_M + tl.arange(0, SUB_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = sub_d * SUB_D + tl.arange(0, SUB_D)

    m_i = tl.full([SUB_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([SUB_M], dtype=tl.float32)
    acc = tl.zeros([SUB_M, SUB_D], dtype=tl.float32)
    for s in range(0, NUM_SPLITS):
        slot = ((m_tile * NUM_SPLITS + s) * H_KV + h_kv) * BLOCK_M + offs_m
        m_s = tl.load(M_part_ptr + slot)
        l_s = tl.load(L_part_ptr + slot)
        valid = m_s > -float("inf")
        o_s = tl.load(O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :], mask=valid[:, None], other=0.0)
        m_ij = tl.maximum(m_i, m_s)
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        beta = tl.where(valid, tl.exp(m_s - safe_m), 0.0)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_i = l_i * alpha + l_s * beta
        m_i = m_ij
    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(O_ptr + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :], out.to(O_ptr.dtype.element_ty), mask=row_valid[:, None])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/data/muse-opt/runs/local-5080/f5_kernels_sm120.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    flush_buf = torch.empty(128 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)  # 128 MB > L2
    results: dict[str, Any] = {
        "gpu": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sms": props.multi_processor_count,
        "torch": torch.__version__,
        "triton": triton.__version__,
    }

    print("=== Suite 1A: NVFP4 KV Dequant Parity ===", flush=True)
    parity = run_dequant_parity()
    results["dequant_parity"] = parity
    print(" ", parity, flush=True)

    print("=== Suite 1B: 480K Anchor SDPA ===", flush=True)
    H_q, H_kv, D = 32, 2, 256
    groups = H_q // H_kv
    row_w = D // 2 + D // 16  # 144 B
    kv_len_480k = 480_000
    k_buf = torch.randint(0, 127, (kv_len_480k, H_kv, row_w), device="cuda", dtype=torch.uint8)
    v_buf = torch.randint(0, 127, (kv_len_480k, H_kv, row_w), device="cuda", dtype=torch.uint8)
    # Clamp scale bytes to <= 0x60 so fp16 dot doesn't overflow random uint8 garbage
    k_buf[:, :, D // 2 :] = torch.randint(0x28, 0x48, (kv_len_480k, H_kv, D // 16), device="cuda", dtype=torch.uint8)
    v_buf[:, :, D // 2 :] = torch.randint(0x28, 0x48, (kv_len_480k, H_kv, D // 16), device="cuda", dtype=torch.uint8)

    anchor_bytes = 2 * kv_len_480k * H_kv * row_w  # K + V bytes
    anchor_results = {}
    for M in (16, 32):
        q = torch.randn((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        block_m = 64
        n_m_tiles = triton.cdiv(M * groups, block_m)
        key = f"M{M}"
        anchor_results[key] = {}
        ref_out = None
        for ns in (32, 64):
            slots = n_m_tiles * ns * H_kv * block_m
            o_part = torch.empty((slots, D), device="cuda", dtype=torch.float32)
            m_part = torch.empty((slots,), device="cuda", dtype=torch.float32)
            l_part = torch.empty((slots,), device="cuda", dtype=torch.float32)
            out_buf = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
            for bn, nw, nst, mode, mname in [
                (64, 4, 2, 0, "sw_bf16"),
                (64, 4, 2, 1, "hw_bf16"),
                (64, 4, 2, 2, "hw_fp16dot"),
                (64, 8, 2, 1, "hw_bf16"),
                (64, 8, 2, 2, "hw_fp16dot"),
                (32, 4, 2, 0, "sw_bf16"),
                (32, 4, 2, 1, "hw_bf16"),
                (32, 4, 2, 2, "hw_fp16dot"),
                (32, 4, 3, 1, "hw_bf16_s3"),
                (128, 8, 1, 1, "hw_bf16_s1"),
                (128, 8, 1, 2, "hw_fp16dot_s1"),
            ]:
                tag = f"ns{ns}_bn{bn}_nw{nw}_{mname}"
                try:
                    fn = lambda: _sdpa_nvfp4_split_kernel[(n_m_tiles, H_kv, ns)](
                        q, k_buf, v_buf, o_part, m_part, l_part,
                        kv_len_480k, 1.0 / math.sqrt(D),
                        q.stride(0), q.stride(1),
                        k_buf.stride(0), k_buf.stride(1),
                        v_buf.stride(0), v_buf.stride(1),
                        M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=block_m, BLOCK_N=bn,
                        HEAD_DIM=D, NUM_GROUPS=groups, DECODE_MODE=mode, WINDOW=0, RING=0,
                        num_warps=nw, num_stages=nst,
                    )
                    us = bench_us(fn, warmup=3, iters=12, flush_buf=None)
                except Exception as exc:
                    print(f"  {key} {tag:28s}: SKIP ({type(exc).__name__}: {str(exc)[:60]})", flush=True)
                    continue
                gbs = (anchor_bytes / (us * 1e-6)) / 1e9
                # Quick parity vs first sw_bf16 run of same ns
                _merge_baseline_kernel[(n_m_tiles, H_kv)](
                    o_part, m_part, l_part, out_buf,
                    out_buf.stride(0), out_buf.stride(1),
                    M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=block_m, HEAD_DIM=D, NUM_GROUPS=groups,
                    num_warps=4,
                )
                if ref_out is None and mode == 0:
                    ref_out = out_buf.float().clone()
                cos = float(torch.nn.functional.cosine_similarity(out_buf.float().flatten(), ref_out.flatten(), dim=0).item()) if ref_out is not None else 1.0
                max_abs = float((out_buf.float() - ref_out).abs().max().item()) if ref_out is not None else 0.0
                anchor_results[key][tag] = {
                    "med_us": round(us, 1),
                    "gb_s": round(gbs, 1),
                    "cos": round(cos, 6),
                    "max_abs": round(max_abs, 5),
                }
                print(f"  {key} {tag:28s}: {us:7.1f} us  ({gbs:6.1f} GB/s)  cos={cos:.6f}  max={max_abs:.5f}", flush=True)
    results["anchor_480k"] = anchor_results

    print("=== Suite 1C: Sliding-Window tree=32 SDPA (W=4096) ===", flush=True)
    win = 4096
    kw = k_buf[:win].contiguous()
    vw = v_buf[:win].contiguous()
    win_bytes = 2 * win * H_kv * row_w
    sw_results = {}
    M = 32
    q32 = torch.randn((H_q, M, D), device="cuda", dtype=torch.bfloat16)
    block_m = 64
    n_m_tiles = triton.cdiv(M * groups, block_m)
    ns = 8
    slots = n_m_tiles * ns * H_kv * block_m
    o_part = torch.empty((slots, D), device="cuda", dtype=torch.float32)
    m_part = torch.empty((slots,), device="cuda", dtype=torch.float32)
    l_part = torch.empty((slots,), device="cuda", dtype=torch.float32)
    for bn, nw, nst, mode, mname in [
        (64, 4, 2, 0, "sw_bf16"),
        (64, 4, 2, 1, "hw_bf16"),
        (64, 4, 2, 2, "hw_fp16dot"),
        (64, 8, 2, 1, "hw_bf16"),
        (64, 8, 2, 2, "hw_fp16dot"),
        (32, 4, 2, 0, "sw_bf16"),
        (32, 4, 2, 1, "hw_bf16"),
        (32, 4, 2, 2, "hw_fp16dot"),
    ]:
        tag = f"ns8_bn{bn}_nw{nw}_{mname}"
        try:
            fn = lambda: _sdpa_nvfp4_split_kernel[(n_m_tiles, H_kv, ns)](
                q32, kw, vw, o_part, m_part, l_part,
                win, 1.0 / math.sqrt(D),
                q32.stride(0), q32.stride(1),
                kw.stride(0), kw.stride(1),
                vw.stride(0), vw.stride(1),
                M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=block_m, BLOCK_N=bn,
                HEAD_DIM=D, NUM_GROUPS=groups, DECODE_MODE=mode, WINDOW=win, RING=win,
                num_warps=nw, num_stages=nst,
            )
            us = bench_us(fn, warmup=10, iters=60, flush_buf=flush_buf)
        except Exception as exc:
            print(f"  W4096 {tag:26s}: SKIP ({type(exc).__name__})", flush=True)
            continue
        gbs = (win_bytes / (us * 1e-6)) / 1e9
        sw_results[tag] = {"med_us": round(us, 2), "gb_s": round(gbs, 1)}
        print(f"  W4096 {tag:26s}: {us:6.2f} us  ({gbs:6.1f} GB/s)", flush=True)
    results["window_4k_m32"] = sw_results

    print("=== Suite 2: High-Occupancy tree_merge Kernel ===", flush=True)
    merge_results = {}
    for M, ns in [(16, 8), (16, 32), (32, 8), (32, 32), (32, 64)]:
        n_m_tiles = triton.cdiv(M * groups, 64)
        slots = n_m_tiles * ns * H_kv * 64
        op = torch.randn((slots, D), device="cuda", dtype=torch.float32)
        mp = torch.randn((slots,), device="cuda", dtype=torch.float32)
        lp = torch.rand((slots,), device="cuda", dtype=torch.float32) + 0.5
        out_base = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        out_sub = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        key = f"M{M}_ns{ns}"
        merge_results[key] = {}

        fn_b = lambda: _merge_baseline_kernel[(n_m_tiles, H_kv)](
            op, mp, lp, out_base, out_base.stride(0), out_base.stride(1),
            M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, HEAD_DIM=D, NUM_GROUPS=groups, num_warps=4,
        )
        us_b = bench_us(fn_b, warmup=10, iters=60, flush_buf=flush_buf)
        merge_results[key]["baseline"] = {"ctas": n_m_tiles * H_kv, "med_us": round(us_b, 2)}
        print(f"  {key:9s} baseline (ctas={n_m_tiles*H_kv:3d}): {us_b:5.2f} us", flush=True)

        for sub_m, sub_d, nw, lbl in [
            (16, 256, 4, "sub_m16_d256"),
            (16, 128, 4, "sub_m16_d128"),
            (8, 256, 4, "sub_m8_d256"),
            (8, 128, 2, "sub_m8_d128_nw2"),
        ]:
            grid = (n_m_tiles * (64 // sub_m), H_kv, D // sub_d)
            fn_s = lambda: _merge_subtile_kernel[grid](
                op, mp, lp, out_sub, out_sub.stride(0), out_sub.stride(1),
                H_KV=H_kv, M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, SUB_M=sub_m,
                HEAD_DIM=D, SUB_D=sub_d, NUM_GROUPS=groups, num_warps=nw,
            )
            us_s = bench_us(fn_s, warmup=10, iters=60, flush_buf=flush_buf)
            max_diff = float((out_sub.float() - out_base.float()).abs().max().item())
            ctas = grid[0] * grid[1] * grid[2]
            merge_results[key][lbl] = {
                "ctas": ctas,
                "med_us": round(us_s, 2),
                "speedup": round(us_b / us_s, 2),
                "max_abs": round(max_diff, 6),
            }
            print(f"  {key:9s} {lbl:16s} (ctas={ctas:3d}): {us_s:5.2f} us  ({us_b/us_s:.2f}x)  max={max_diff:.6f}", flush=True)
    results["tree_merge"] = merge_results

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
