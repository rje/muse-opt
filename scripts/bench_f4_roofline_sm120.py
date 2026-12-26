#!/usr/bin/env python3
"""Phase 1 (sm_120 / RTX 5090): Cold-L2 roofline & kernel microbench for f4-frontier.

Four suites (256 MB L2 flush between reps, CUDA events, 10 warmup / 30 timed):
  - Suite A: Target _gate_up (N=39936, K=6656) & _w4a4 down_proj (N=6656, K=19968)
             at M=16,32: BM=16 tile/split-K sweep + fused SwiGLU->NVFP4 static-scale
             epilogue quant (eliminates 52 _fused_activation launches & BF16 intermediates).
  - Suite B: All 6 slow W4A16 shapes (target_qkv, target_o, lm_head, draft_gate_up,
             draft_down, draft_fc): compare K1a BF16 vs FP16-fast W4A16 vs native W4A4
             (tl.dot_scaled e2m1xe2m1) vs native W4A8 MXFP8 (tl.dot_scaled e4m3xe4m3).
             Includes lm_head BF16 vs FP32 vs fused per-tile (max_val, argmax_idx).
  - Suite C: 1-pass post_mlp_norm + residual + input_layernorm (M=16,32, K=6656).
  - Suite D: 480K vectorized _tidal_select_topb (TOP_B=128,192), vectorized
             _xattn_select_histogram, and sdpa_varlen_tidal dense anchor NUM_SPLITS
             sweep (8,16,32,64) + m_tile==0 vs all-m_tile block scoring.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_SIXTH = tl.constexpr(0.1666666716337204)


def bench_cold_l2(fn, flush_buf, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    times.sort()
    n = len(times)
    return times[n // 2], times[max(0, int(n * 0.1))]


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0:
        return 1.0
    return float(torch.dot(af, bf).div(denom).item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def weight_bytes(n: int, k: int) -> int:
    return n * (k // 2 + k // 16)


def make_nvfp4_weight(n: int, k: int, device: torch.device, pts_val: float = 0.05):
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
    s = torch.randint(0x28, 0x44, (n, k // 16), dtype=torch.uint8, device=device)
    pts = torch.tensor([pts_val], dtype=torch.float32, device=device)
    return q, s, pts


# =====================================================================
# Shared PTX / Triton helpers
# =====================================================================
@triton.jit
def _silu_mul(gate, up):
    return tl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up


@triton.jit
def _e4m3_to_f32_native(code):
    return code.to(tl.float8e4nv, bitcast=True).to(tl.float32)


@triton.jit
def _e4m3_encode_nonneg(x):
    return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _e2m1_round_native(v):
    lo, hi = tl.split(tl.reshape(v, (v.shape[0], v.shape[1] // 2, 2)))
    lo = tl.where(lo == lo, lo, 0.0)
    hi = tl.where(hi == hi, hi, 0.0)
    return tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _cvt_e2m1_pair_f16(packed):
    p = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,r",
        args=[packed.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (p & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (p >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo, hi


@triton.jit
def _ceil_log2(r):
    bits = r.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 255
    e = ex - 127 + ((bits & 8388607) != 0).to(tl.int32)
    e = tl.where(ex == 0, -126, e)
    return tl.minimum(tl.maximum(e, -126), 127)


@triton.jit
def _pow2(e):
    return ((tl.minimum(tl.maximum(e, -126), 127) + 127) << 23).to(tl.float32, bitcast=True)


# =====================================================================
# Activation quant kernels
# =====================================================================
@triton.jit
def _fused_act_nvfp4_kernel(
    X, Q, S, G, STATIC, K: tl.constexpr, BK: tl.constexpr, HAS_STATIC: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if K <= BK:
        group = tl.arange(0, BK // 16)
        idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
        mask = idx < K
        x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
        x = tl.where(mask & (x == x), x, 0.0)
        bmax = tl.max(tl.abs(x), 1)
        if HAS_STATIC:
            gs = tl.div_rn(1.0, tl.load(STATIC))
        else:
            amax = tl.minimum(tl.max(bmax, 0), 3.4028234663852886e38)
            gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
        raw = tl.minimum(tl.maximum((bmax * _SIXTH) * gs, 0.0), 448.0)
        sf = _e4m3_encode_nonneg(raw)
        sff = _e4m3_to_f32_native(sf)
        safe = tl.where(sff != 0, sff, 1.0)
        v = tl.where(sff[:, None] != 0, x * tl.div_rn(gs, safe)[:, None], 0.0)
        packed = _e2m1_round_native(v)
        tl.store(Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :], packed, group[:, None] < K // 16)
        tl.store(S + row * (K // 16) + group, sf, group < K // 16)
        tl.store(G + row, tl.div_rn(1.0, gs))
    else:
        g_off = tl.arange(0, BK // 16)
        c_off = tl.arange(0, 16)[None, :]
        if HAS_STATIC:
            gs = tl.div_rn(1.0, tl.load(STATIC))
        else:
            amax = tl.zeros([], dtype=tl.float32)
            for k0 in range(0, K, BK):
                idx = k0 + g_off[:, None] * 16 + c_off
                mask = idx < K
                x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
                x = tl.where(mask & (x == x), tl.abs(x), 0.0)
                amax = tl.maximum(amax, tl.max(tl.max(x, 1), 0))
            amax = tl.minimum(amax, 3.4028234663852886e38)
            gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
        for k0 in range(0, K, BK):
            group = (k0 // 16) + g_off
            idx = k0 + g_off[:, None] * 16 + c_off
            mask = idx < K
            x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
            x = tl.where(mask & (x == x), x, 0.0)
            bmax = tl.max(tl.abs(x), 1)
            raw = tl.minimum(tl.maximum((bmax * _SIXTH) * gs, 0.0), 448.0)
            sf = _e4m3_encode_nonneg(raw)
            sff = _e4m3_to_f32_native(sf)
            safe = tl.where(sff != 0, sff, 1.0)
            v = tl.where(sff[:, None] != 0, x * tl.div_rn(gs, safe)[:, None], 0.0)
            packed = _e2m1_round_native(v)
            tl.store(Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :], packed, group[:, None] < K // 16)
            tl.store(S + row * (K // 16) + group, sf, group < K // 16)
        tl.store(G + row, tl.div_rn(1.0, gs))


@triton.jit
def _mxfp8_codes_kernel(X, Q, S, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g_off = tl.arange(0, BK // 32)
    c_off = tl.arange(0, 32)[None, :]
    for k0 in range(0, K, BK):
        group = (k0 // 32) + g_off
        idx = k0 + g_off[:, None] * 32 + c_off
        mask = idx < K
        x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
        amax = tl.max(tl.where(mask & (x == x), tl.abs(x), 0.0), 1)
        e = _ceil_log2(tl.div_rn(amax, 448.0))
        v = x * _pow2(1 - e)[:, None] * 0.5
        mag = tl.minimum(tl.abs(v), 448.0)
        code_abs = _e4m3_encode_nonneg(mag)
        sign = ((v.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
        tl.store(Q + row * K + idx, code_abs | sign, mask)
        tl.store(S + row * (K // 32) + group, (e + 127).to(tl.uint8), group < K // 32)


# =====================================================================
# Suite A & B: W4A4 gate_up (+ fused NVFP4 epilogue), W4A4 linear, W4A16, W4A8
# =====================================================================
@triton.jit
def _gate_up_w4a4_kernel(
    A, AS, AG, B, BS, PTS, C, STATIC_OUT, Q_OUT, S_OUT, G_OUT,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FUSE_QUANT: tl.constexpr,
    ROUND_BF16_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_half: tl.constexpr = N // 2
    nn = tl.cdiv(n_half, BN // 2)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    tile = pid % nn
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    n = (column + (lane // (BN // 2)) * n_half).to(tl.int64)
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for offset in range(chunk):
        block = split * chunk + offset
        k = block * (BK // 2) + kp
        s = block * (BK // 16) + sp
        a = tl.load(A + m[:, None] * (K // 2) + k[None, :], (m[:, None] < M) & (k[None, :] < K // 2), 0)
        b = tl.load(B + n[None, :] * (K // 2) + k[:, None], (column[None, :] < n_half) & (k[:, None] < K // 2), 0)
        sa = tl.load(AS + m[:, None] * (K // 16) + s[None, :], (m[:, None] < M) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        sb = tl.load(BS + n[:, None] * (K // 16) + s[None, :], (column[:, None] < n_half) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    if SPLIT_K > 1:
        tl.store(
            C + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
            acc,
            (m[:, None] < M) & (column[None, :] < n_half),
        )
    else:
        g = tl.load(AG + m, m < M, 0)
        pts = tl.load(PTS)
        val = acc * (g[:, None] * pts)
        gate, up = tl.split(tl.reshape(val, (BM, 2, BN // 2)).trans(0, 2, 1))
        result = _silu_mul(gate, up)
        if FUSE_QUANT:
            # Round to BF16 first if matching unfused BF16 pipeline bit-for-bit.
            if ROUND_BF16_FIRST:
                result = result.to(tl.bfloat16).to(tl.float32)
            result = tl.where(result == result, result, 0.0)
            gs = tl.div_rn(1.0, tl.load(STATIC_OUT))
            G_COUNT: tl.constexpr = (BN // 2) // 16
            r3 = tl.reshape(result, (BM, G_COUNT, 16))
            bmax = tl.max(tl.abs(r3), 2)
            raw = tl.minimum(tl.maximum((bmax * _SIXTH) * gs, 0.0), 448.0)
            sf = _e4m3_encode_nonneg(raw)
            sff = _e4m3_to_f32_native(sf)
            safe = tl.where(sff != 0, sff, 1.0)
            v = tl.where(sff[:, :, None] != 0, r3 * tl.div_rn(gs, safe)[:, :, None], 0.0)
            lo, hi = tl.split(tl.reshape(v, (BM, G_COUNT, 8, 2)))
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
            q_cols = tile * ((BN // 2) // 2) + tl.arange(0, (BN // 2) // 2)
            s_cols = tile * G_COUNT + tl.arange(0, G_COUNT)
            tl.store(
                Q_OUT + m[:, None] * (n_half // 2) + q_cols[None, :],
                tl.reshape(packed, (BM, (BN // 2) // 2)),
                (m[:, None] < M) & (q_cols[None, :] < n_half // 2),
            )
            tl.store(
                S_OUT + m[:, None] * (n_half // 16) + s_cols[None, :],
                sf,
                (m[:, None] < M) & (s_cols[None, :] < n_half // 16),
            )
            if tile == 0:
                tl.store(G_OUT + m, tl.div_rn(1.0, gs), m < M)
        else:
            out_n = tile * (BN // 2) + tl.arange(0, BN // 2)
            tl.store(
                C + m[:, None] * n_half + out_n[None, :],
                result.to(tl.bfloat16),
                (m[:, None] < M) & (out_n[None, :] < n_half),
            )


@triton.jit
def _reduce_gate_up_kernel(P, G, PTS, Y, M, N: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    n_half: tl.constexpr = N // 2
    row, col = index // n_half, index % n_half
    mask = index < tl.cast(M, tl.int64) * n_half
    split = tl.arange(0, SPLIT_K)
    off = split[:, None].to(tl.int64) * M * N + row[None, :] * N + col[None, :]
    gate = tl.sum(tl.load(P + off, mask[None, :], 0), 0)
    up = tl.sum(tl.load(P + off + n_half, mask[None, :], 0), 0)
    g = tl.load(G + row, mask, 0)
    pts = tl.load(PTS)
    res = _silu_mul(gate * (g * pts), up * (g * pts))
    tl.store(Y + index, res.to(tl.bfloat16), mask)


@triton.jit
def _w4a4_linear_kernel(
    A, AS, AG, B, BS, PTS, Y, MAX_VAL, MAX_IDX,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    OUT_FP32: tl.constexpr,
    FUSE_ARGMAX: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    tile_n = pid % nn
    n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        k = block * (BK // 2) + kp
        s = block * (BK // 16) + sp
        a = tl.load(A + m[:, None] * (K // 2) + k[None, :], (m[:, None] < M) & (k[None, :] < K // 2), 0)
        b = tl.load(B + n[None, :] * (K // 2) + k[:, None], (n[None, :] < N) & (k[:, None] < K // 2), 0)
        sa = tl.load(AS + m[:, None] * (K // 16) + s[None, :], (m[:, None] < M) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        sb = tl.load(BS + n[:, None] * (K // 16) + s[None, :], (n[:, None] < N) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    if SPLIT_K > 1:
        plane = tl.cast(M, tl.int64) * N
        tl.store(Y + split.to(tl.int64) * plane + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))
    else:
        g = tl.load(AG + m, m < M, 0)
        pts = tl.load(PTS)
        val = acc * (g[:, None] * pts)
        if FUSE_ARGMAX:
            masked = tl.where(n[None, :] < N, val, -float("inf"))
            mv, mi = tl.max(masked, axis=1, return_indices=True)
            tl.store(MAX_VAL + m * nn + tile_n, mv, m < M)
            tl.store(MAX_IDX + m * nn + tile_n, (tile_n * BN + mi).to(tl.int32), m < M)
        elif OUT_FP32:
            tl.store(Y + m[:, None] * N + n[None, :], val, (m[:, None] < M) & (n[None, :] < N))
        else:
            tl.store(Y + m[:, None] * N + n[None, :], val.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _reduce_partials_scaled(P, G, PTS, Y, M, N: tl.constexpr, SPLIT_K: tl.constexpr, SCALE_MODE: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.cast(M, tl.int64) * N
    mask = idx < plane
    splits = tl.arange(0, SPLIT_K)
    val = tl.sum(tl.load(P + splits[:, None].to(tl.int64) * plane + idx[None, :], mask[None, :], 0), 0)
    if SCALE_MODE == 2:
        g = tl.load(G + idx // N, mask, 0)
        val = val * (g * tl.load(PTS))
    elif SCALE_MODE == 1:
        val = val * tl.load(PTS)
    tl.store(Y + idx, val.to(tl.bfloat16), mask)


@triton.jit
def _w4a16_native_kernel(
    X, Q, S, PTS, Y, MAX_VAL, MAX_IDX,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    USE_FP16: tl.constexpr,
    OUT_FP32: tl.constexpr,
    FUSE_ARGMAX: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    tile_n = pid % nn
    n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
    pts = tl.load(PTS)
    G: tl.constexpr = BK // 16
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + tl.arange(0, BK)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        grp = block * G + tl.arange(0, G)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        q = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < N) & (pair[None, :] < K // 2), 0)
        bs = tl.load(S + n[:, None] * (K // 16) + grp[None, :], (n[:, None] < N) & (grp[None, :] < K // 16), 0)
        lo, hi = _cvt_e2m1_pair_f16(q)
        if USE_FP16:
            a = a.to(tl.float16)
            sf = (_e4m3_to_f32_native(bs) * pts).to(tl.float16)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo = lo * sf
            hi = hi * sf
        else:
            sf = (_e4m3_to_f32_native(bs) * pts).to(tl.bfloat16)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo = lo.to(tl.bfloat16) * sf
            hi = hi.to(tl.bfloat16) * sf
        acc = tl.dot(a, tl.trans(tl.reshape(tl.join(lo, hi), (BN, BK))), acc)
    if SPLIT_K > 1:
        plane = tl.cast(M, tl.int64) * N
        tl.store(Y + split.to(tl.int64) * plane + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))
    elif FUSE_ARGMAX:
        masked = tl.where(n[None, :] < N, acc, -float("inf"))
        mv, mi = tl.max(masked, axis=1, return_indices=True)
        tl.store(MAX_VAL + m * nn + tile_n, mv, m < M)
        tl.store(MAX_IDX + m * nn + tile_n, (tile_n * BN + mi).to(tl.int32), m < M)
    elif OUT_FP32:
        tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))
    else:
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _draft_gate_up_bf16_kernel(
    X, Q, S, PTS, Y, M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out: tl.constexpr = N // 2
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    nu = n + n_out
    G: tl.constexpr = BK // 16
    pts = tl.load(PTS)
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        qg = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bg = tl.load(S + n[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfg = tl.reshape(tl.broadcast_to((_e4m3_to_f32_native(bg) * pts).to(tl.bfloat16)[:, :, None], (BN, G, 8)), (BN, BK // 2))
        log_, hig_ = _cvt_e2m1_pair_f16(qg)
        acc_g = tl.dot(a, tl.trans(tl.reshape(tl.join(log_.to(tl.bfloat16) * sfg, hig_.to(tl.bfloat16) * sfg), (BN, BK))), acc_g)

        qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bu = tl.load(S + nu[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfu = tl.reshape(tl.broadcast_to((_e4m3_to_f32_native(bu) * pts).to(tl.bfloat16)[:, :, None], (BN, G, 8)), (BN, BK // 2))
        lou_, hiu_ = _cvt_e2m1_pair_f16(qu)
        acc_u = tl.dot(a, tl.trans(tl.reshape(tl.join(lou_.to(tl.bfloat16) * sfu, hiu_.to(tl.bfloat16) * sfu), (BN, BK))), acc_u)
    out = _silu_mul(acc_g, acc_u)
    tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))


@triton.jit
def _mxfp8_linear_kernel(
    A, AS, B, BS, PTS, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    ki = tl.arange(0, BK)
    si = tl.arange(0, BK // 32)
    pi = tl.arange(0, BK // 2)
    sbi = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + ki
        ss = block * (BK // 32) + si
        pp = block * (BK // 2) + pi
        sb_idx = block * (BK // 16) + sbi
        a = tl.load(A + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0).to(tl.float8e4nv, bitcast=True)
        sa = tl.load(AS + m[:, None] * (K // 32) + ss[None, :], (m[:, None] < M) & (ss[None, :] < K // 32), 0)
        q = tl.load(B + n[:, None] * (K // 2) + pp[None, :], (n[:, None] < N) & (pp[None, :] < K // 2), 0)
        bs = tl.load(BS + n[:, None] * (K // 16) + sb_idx[None, :], (n[:, None] < N) & (sb_idx[None, :] < K // 16), 0)
        s = bs.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        cmax = tl.max(tl.abs(tl.reshape(s, (BN, BK // 32, 2))), 2)
        e = _ceil_log2(tl.div_rn(cmax * 6.0, 448.0))
        p2 = tl.reshape(tl.broadcast_to(_pow2(1 - e)[:, :, None], (BN, BK // 32, 2)), (BN, BK // 16))
        mult = s * p2 * 0.5
        lo, hi = _cvt_e2m1_pair_f16(q)
        lo_f = lo.to(tl.float32).reshape((BN, BK // 16, 8)) * mult[:, :, None]
        hi_f = hi.to(tl.float32).reshape((BN, BK // 16, 8)) * mult[:, :, None]
        w8 = tl.reshape(tl.join(lo_f, hi_f), (BN, BK)).to(tl.float8e4nv)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w8), (e + 127).to(tl.uint8), "e4m3", acc)
    if SPLIT_K == 1:
        acc = acc * tl.load(PTS)
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))
    else:
        plane = tl.cast(M, tl.int64) * N
        tl.store(Y + split.to(tl.int64) * plane + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


# =====================================================================
# Suite C: 1-pass post_mlp_norm + residual + input_layernorm
# =====================================================================
@triton.jit
def _fused_post_mlp_res_in_norm_1pass(
    X, PW, R, IW, H, Y, eps1, eps2, K: tl.constexpr, BK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, BK)
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    pw = tl.load(PW + idx, mask, 0).to(tl.float32)
    ss1 = tl.sum(tl.where(mask, x * x, 0.0), 0)
    rstd1 = tl.rsqrt(ss1 / K + eps1)
    pm = (x * rstd1 * pw).to(tl.bfloat16).to(tl.float32)
    res = tl.load(R + row * K + idx, mask, 0).to(tl.float32)
    h = (pm + res).to(tl.bfloat16)
    tl.store(H + row * K + idx, h, mask)
    hf = h.to(tl.float32)
    iw = tl.load(IW + idx, mask, 0).to(tl.float32)
    ss2 = tl.sum(tl.where(mask, hf * hf, 0.0), 0)
    rstd2 = tl.rsqrt(ss2 / K + eps2)
    y = (hf * rstd2 * iw).to(tl.bfloat16)
    tl.store(Y + row * K + idx, y, mask)


# =====================================================================
# Suite D: 480K Vectorized TidalDecode / XAttention Select + Anchor SDPA
# =====================================================================
@triton.jit
def _tidal_select_serial_kernel(
    Scores, Out, n_blk,
    TOP_B: tl.constexpr, MAX_BLOCKS: tl.constexpr,
    SINK: tl.constexpr, LOCAL: tl.constexpr,
):
    h = tl.program_id(0)
    sc_base = h * MAX_BLOCKS
    out_base = h * TOP_B
    mid_start = SINK
    mid_end = n_blk - LOCAL
    target_keep = TOP_B - SINK - LOCAL
    offs_v = tl.arange(0, 256)
    s_min = tl.full([], 1.0e9, tl.float32)
    s_max = tl.full([], -1.0e9, tl.float32)
    for b0 in range(mid_start, mid_end, 256):
        idx = b0 + offs_v
        m = idx < mid_end
        v = tl.load(Scores + sc_base + idx, m, 0.0)
        s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), 0))
        s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), 0))
    lo = s_min
    hi = s_max
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        cnt = tl.zeros([], tl.int32)
        for b0 in range(mid_start, mid_end, 256):
            idx = b0 + offs_v
            m = idx < mid_end
            v = tl.load(Scores + sc_base + idx, m, -1.0e9)
            cnt += tl.sum((m & (v >= mid)).to(tl.int32), 0)
        lo = tl.where(cnt > target_keep, mid, lo)
        hi = tl.where(cnt > target_keep, hi, mid)
    n_above = tl.zeros([], tl.int32)
    for b0 in range(mid_start, mid_end, 256):
        idx = b0 + offs_v
        m = idx < mid_end
        v = tl.load(Scores + sc_base + idx, m, -1.0e9)
        n_above += tl.sum((m & (v > hi)).to(tl.int32), 0)
    tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)
    out_n = tl.zeros([], tl.int32)
    for bi in range(0, SINK):
        tl.store(Out + out_base + out_n, bi)
        out_n += 1
    for bi in range(mid_start, mid_end):
        sc = tl.load(Scores + sc_base + bi)
        strict = sc > hi
        tie = (~strict) & (sc >= lo) & (tie_budget > 0)
        take = strict | tie
        tl.store(Out + out_base + out_n, bi, mask=take)
        out_n += take.to(tl.int32)
        tie_budget -= tie.to(tl.int32)
    for bi in range(mid_end, n_blk):
        tl.store(Out + out_base + out_n, bi)
        out_n += 1


@triton.jit
def _tidal_select_vec_kernel(
    Scores, Out, n_blk,
    N_TILES: tl.constexpr,
    TOP_B: tl.constexpr, MAX_BLOCKS: tl.constexpr,
    SINK: tl.constexpr, LOCAL: tl.constexpr,
    VEC: tl.constexpr,
):
    h = tl.program_id(0)
    out_base = h * TOP_B
    mid_start = SINK
    mid_end = n_blk - LOCAL
    target_keep = TOP_B - SINK - LOCAL
    offs = tl.arange(0, VEC)
    s_min = tl.full([], 1.0e9, tl.float32)
    s_max = tl.full([], -1.0e9, tl.float32)
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.full([VEC], -1.0e9, tl.float32)
        for mt in tl.static_range(N_TILES):
            vv = tl.load(Scores + (mt * tl.num_programs(0) + h) * MAX_BLOCKS + idx, m, -1.0e9)
            v = tl.maximum(v, vv)
        s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), 0))
        s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), 0))
    lo = s_min
    hi = s_max
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        cnt = tl.zeros([], tl.int32)
        for b0 in range(mid_start, mid_end, VEC):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.full([VEC], -1.0e9, tl.float32)
            for mt in tl.static_range(N_TILES):
                vv = tl.load(Scores + (mt * tl.num_programs(0) + h) * MAX_BLOCKS + idx, m, -1.0e9)
                v = tl.maximum(v, vv)
            cnt += tl.sum((m & (v >= mid)).to(tl.int32), 0)
        lo = tl.where(cnt > target_keep, mid, lo)
        hi = tl.where(cnt > target_keep, hi, mid)
    n_above = tl.zeros([], tl.int32)
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.full([VEC], -1.0e9, tl.float32)
        for mt in tl.static_range(N_TILES):
            vv = tl.load(Scores + (mt * tl.num_programs(0) + h) * MAX_BLOCKS + idx, m, -1.0e9)
            v = tl.maximum(v, vv)
        n_above += tl.sum((m & (v > hi)).to(tl.int32), 0)
    tie_rem = tl.maximum(target_keep - n_above, 0).to(tl.int32)
    # Vectorized sink write.
    sink_i = tl.arange(0, SINK)
    tl.store(Out + out_base + sink_i, sink_i)
    out_n = SINK
    # Vectorized prefix-sum masked scatter over middle blocks.
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.full([VEC], -1.0e9, tl.float32)
        for mt in tl.static_range(N_TILES):
            vv = tl.load(Scores + (mt * tl.num_programs(0) + h) * MAX_BLOCKS + idx, m, -1.0e9)
            v = tl.maximum(v, vv)
        strict = m & (v > hi)
        is_tie = m & (~strict) & (v >= lo)
        tie_cs = tl.cumsum(is_tie.to(tl.int32), axis=0)
        take_tie = is_tie & (tie_cs <= tie_rem)
        take = strict | take_tie
        pos = out_n + tl.cumsum(take.to(tl.int32), axis=0) - 1
        tl.store(Out + out_base + pos, idx, mask=take & (pos < TOP_B - LOCAL))
        out_n += tl.sum(take.to(tl.int32), 0)
        tie_rem = tl.maximum(tie_rem - tl.sum(take_tie.to(tl.int32), 0), 0)
    loc_i = tl.arange(0, LOCAL)
    tl.store(Out + out_base + (TOP_B - LOCAL) + loc_i, (mid_end + loc_i).to(tl.int32))


@triton.jit
def _xattn_select_serial_kernel(
    Scores, SelIdx, SelCount, n_k_blks,
    SINK: tl.constexpr, LOCAL: tl.constexpr,
):
    pid_q = tl.program_id(0)
    h_kv = tl.program_id(1)
    row_base = (h_kv * tl.num_programs(0) + pid_q) * n_k_blks
    mid_start = SINK
    mid_end = n_k_blks - LOCAL
    target_keep = tl.maximum(1, (mid_end - mid_start) // 4)
    s_min = tl.full([], 1.0e9, tl.float32)
    s_max = tl.full([], -1.0e9, tl.float32)
    for bi in range(mid_start, mid_end):
        sc = tl.load(Scores + row_base + bi)
        s_min = tl.minimum(s_min, sc)
        s_max = tl.maximum(s_max, sc)
    lo, hi = s_min, s_max
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        cnt = tl.zeros([], tl.int32)
        for bi in range(mid_start, mid_end):
            cnt += (tl.load(Scores + row_base + bi) >= mid).to(tl.int32)
        lo = tl.where(cnt > target_keep, mid, lo)
        hi = tl.where(cnt > target_keep, hi, mid)
    n_above = tl.zeros([], tl.int32)
    for bi in range(mid_start, mid_end):
        n_above += (tl.load(Scores + row_base + bi) > hi).to(tl.int32)
    tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)
    out_n = tl.zeros([], tl.int32)
    for bi in range(0, SINK):
        tl.store(SelIdx + row_base + out_n, bi)
        out_n += 1
    for bi in range(mid_start, mid_end):
        sc = tl.load(Scores + row_base + bi)
        strict = sc > hi
        tie = (~strict) & (sc >= lo) & (tie_budget > 0)
        take = strict | tie
        tl.store(SelIdx + row_base + out_n, bi, mask=take)
        out_n += take.to(tl.int32)
        tie_budget -= tie.to(tl.int32)
    for bi in range(mid_end, n_k_blks):
        tl.store(SelIdx + row_base + out_n, bi)
        out_n += 1
    tl.store(SelCount + h_kv * tl.num_programs(0) + pid_q, out_n)


@triton.jit
def _xattn_select_vec_kernel(
    Scores, SelIdx, SelCount, n_k_blks,
    SINK: tl.constexpr, LOCAL: tl.constexpr, VEC: tl.constexpr,
):
    pid_q = tl.program_id(0)
    h_kv = tl.program_id(1)
    row_base = (h_kv * tl.num_programs(0) + pid_q) * n_k_blks
    mid_start = SINK
    mid_end = n_k_blks - LOCAL
    target_keep = tl.maximum(1, (mid_end - mid_start) // 4)
    offs = tl.arange(0, VEC)
    s_min = tl.full([], 1.0e9, tl.float32)
    s_max = tl.full([], -1.0e9, tl.float32)
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.load(Scores + row_base + idx, m, 0.0)
        s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), 0))
        s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), 0))
    lo, hi = s_min, s_max
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cnt = tl.zeros([], tl.int32)
        for b0 in range(mid_start, mid_end, VEC):
            idx = b0 + offs
            m = idx < mid_end
            v = tl.load(Scores + row_base + idx, m, -1.0e9)
            cnt += tl.sum((m & (v >= mid)).to(tl.int32), 0)
        lo = tl.where(cnt > target_keep, mid, lo)
        hi = tl.where(cnt > target_keep, hi, mid)
    n_above = tl.zeros([], tl.int32)
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.load(Scores + row_base + idx, m, -1.0e9)
        n_above += tl.sum((m & (v > hi)).to(tl.int32), 0)
    tie_rem = tl.maximum(target_keep - n_above, 0).to(tl.int32)
    si = tl.arange(0, SINK)
    tl.store(SelIdx + row_base + si, si)
    out_n = SINK
    for b0 in range(mid_start, mid_end, VEC):
        idx = b0 + offs
        m = idx < mid_end
        v = tl.load(Scores + row_base + idx, m, -1.0e9)
        strict = m & (v > hi)
        is_tie = m & (~strict) & (v >= lo)
        tie_cs = tl.cumsum(is_tie.to(tl.int32), axis=0)
        take_tie = is_tie & (tie_cs <= tie_rem)
        take = strict | take_tie
        pos = out_n + tl.cumsum(take.to(tl.int32), axis=0) - 1
        tl.store(SelIdx + row_base + pos, idx, mask=take)
        out_n += tl.sum(take.to(tl.int32), 0)
        tie_rem = tl.maximum(tie_rem - tl.sum(take_tie.to(tl.int32), 0), 0)
    li = tl.arange(0, LOCAL)
    tl.store(SelIdx + row_base + out_n + li, (mid_end + li).to(tl.int32))
    tl.store(SelCount + h_kv * tl.num_programs(0) + pid_q, out_n + LOCAL)


@triton.jit
def _load_nvfp4_kv_tile(base, rows, n_valid, stride_r, BLOCK_N: tl.constexpr, D: tl.constexpr):
    # Packed NVFP4 KV row: D/2 E2M1 bytes + D/16 E4M3 scale bytes = 72 bytes (D=128).
    pair = tl.arange(0, D // 2)
    q = tl.load(base + rows[:, None].to(tl.int64) * stride_r + pair[None, :], n_valid[:, None], 0)
    gs = tl.load(base + rows[:, None].to(tl.int64) * stride_r + (D // 2) + (pair[None, :] // 8), n_valid[:, None], 0)
    sf = _e4m3_to_f32_native(gs).to(tl.float16)
    lo, hi = _cvt_e2m1_pair_f16(q)
    return tl.reshape(tl.join((lo * sf).to(tl.bfloat16), (hi * sf).to(tl.bfloat16)), (BLOCK_N, D))


@triton.jit
def _tidal_anchor_sdpa_split_kernel(
    Q, K, V, O_part, M_part, L_part, BlockScores,
    kv_end, sm_scale,
    M_TOKENS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    SCORE_ALL_TILES: tl.constexpr,
    MAX_BLOCKS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr, G: tl.constexpr, ROW_WIDTH: tl.constexpr,
):
    pid_ms = tl.program_id(0)
    h_kv = tl.program_id(1)
    m_tile = pid_ms // NUM_SPLITS
    split = pid_ms % NUM_SPLITS
    offs_p = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    r = offs_p // G
    h_q = h_kv * G + offs_p % G
    rv = r < M_TOKENS
    offs_d = tl.arange(0, D)
    q = tl.load(Q + h_q[:, None] * M_TOKENS * D + r[:, None] * D + offs_d[None, :], rv[:, None], 0)
    stride_r = 2 * ROW_WIDTH
    k_base = K + h_kv * ROW_WIDTH
    v_base = V + h_kv * ROW_WIDTH
    chunk = tl.cdiv(tl.cdiv(kv_end, NUM_SPLITS), BLOCK_N) * BLOCK_N
    s_start = split * chunk
    s_stop = tl.minimum(s_start + chunk, kv_end)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    offs_n0 = tl.arange(0, BLOCK_N)
    if s_start < s_stop:
        for n0 in tl.range(s_start, s_stop, BLOCK_N):
            offs_n = n0 + offs_n0
            nv = offs_n < s_stop
            k = _load_nvfp4_kv_tile(k_base, offs_n, nv, stride_r, BLOCK_N, D)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            if SCORE_ALL_TILES:
                blk_id = n0 // BLOCK_N
                b_sc = tl.max(tl.max(tl.where(nv[None, :], qk, -1.0e9), 1), 0)
                tl.store(BlockScores + (m_tile * tl.num_programs(1) + h_kv) * MAX_BLOCKS + blk_id, b_sc)
            elif m_tile == 0:
                blk_id = n0 // BLOCK_N
                b_sc = tl.max(tl.max(tl.where(nv[None, :], qk, -1.0e9), 1), 0)
                tl.store(BlockScores + h_kv * MAX_BLOCKS + blk_id, b_sc)
            qk = tl.where(nv[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
            v = _load_nvfp4_kv_tile(v_base, offs_n, nv, stride_r, BLOCK_N, D)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij
    slot = ((m_tile * NUM_SPLITS + split) * tl.num_programs(1) + h_kv) * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(O_part + slot[:, None] * D + offs_d[None, :], acc, (m_i > -float("inf"))[:, None])
    tl.store(M_part + slot, m_i)
    tl.store(L_part + slot, l_i)


# =====================================================================
# Suite runners
# =====================================================================
def run_suite_a(device, flush_buf):
    print("\n================ SUITE A: target gate_up & down_proj ================")
    res = {"gate_up": {}, "down_proj": {}}
    dummy = torch.empty((1,), dtype=torch.uint8, device=device)
    dummy_i = torch.empty((1,), dtype=torch.int32, device=device)
    dummy_f = torch.empty((1,), dtype=torch.float32, device=device)
    static_out = torch.tensor([0.04], dtype=torch.float32, device=device)

    N_GU, K_GU = 39936, 6656
    qg, sg, ptsg = make_nvfp4_weight(N_GU, K_GU, device)
    wb_gu = weight_bytes(N_GU, K_GU)

    for M in (16, 32):
        x = torch.randn((M, K_GU), dtype=torch.bfloat16, device=device)
        a = torch.empty((M, K_GU // 2), dtype=torch.uint8, device=device)
        sa = torch.empty((M, K_GU // 16), dtype=torch.uint8, device=device)
        ga = torch.empty((M,), dtype=torch.float32, device=device)
        _fused_act_nvfp4_kernel[(M,)](x, a, sa, ga, dummy_f, K_GU, 8192, False, num_warps=8)
        y_ref = torch.empty((M, N_GU // 2), dtype=torch.bfloat16, device=device)

        gu_list = []
        # Baseline configs (BM=32/64 forced by _prune_w4a4 when M>4) + BM=16 sweep
        cfgs = [
            (64, 128, 128, 1, 4, 3, "base_bm64"),
            (32, 128, 128, 1, 4, 3, "base_bm32"),
            (32, 128, 128, 1, 8, 3, "base_bm32_w8"),
        ]
        for bn in (64, 128):
            for bk in (128, 256, 512):
                for sk in (1, 2):
                    for nw in (4, 8):
                        sts = (1,) if bk == 512 else (2, 3)
                        for st in sts:
                            if st > math.ceil(K_GU / (bk * sk)):
                                continue
                            cfgs.append((16, bn, bk, sk, nw, st, f"bm16_bn{bn}_bk{bk}_sk{sk}_w{nw}_s{st}"))
        best_bf16 = None
        for bm, bn, bk, sk, nw, st, tag in cfgs:
            if bm > max(16, M) and not tag.startswith("base"):
                continue
            try:
                part = torch.empty((sk, M, N_GU), dtype=torch.float32, device=device) if sk > 1 else y_ref
                def fn(bm=bm, bn=bn, bk=bk, sk=sk, nw=nw, st=st, part=part):
                    grid = (triton.cdiv(M, bm) * triton.cdiv(N_GU // 2, bn // 2), sk)
                    _gate_up_w4a4_kernel[grid](
                        a, sa, ga, qg, sg, ptsg, part, static_out, dummy, dummy, dummy_f,
                        M, N_GU, K_GU, sk, bm, bn, bk, False, True, num_warps=nw, num_stages=st,
                    )
                    if sk > 1:
                        _reduce_gate_up_kernel[(triton.cdiv(M * (N_GU // 2), 256),)](
                            part, ga, ptsg, y_ref, M, N_GU, sk, 256, num_warps=4,
                        )
                med, p10 = bench_cold_l2(fn, flush_buf)
                bw = wb_gu / (med * 1e-6) / 1e9
                rec = {"tag": tag, "med_us": round(med, 2), "p10_us": round(p10, 2), "gb_s": round(bw, 1)}
                gu_list.append(rec)
                if not tag.startswith("base"):
                    if best_bf16 is None or med < best_bf16[0]:
                        best_bf16 = (med, (bm, bn, bk, sk, nw, st), tag)
            except Exception as exc:
                gu_list.append({"tag": tag, "error": str(exc)[:120]})

        gu_ok = sorted([r for r in gu_list if "med_us" in r], key=lambda r: r["med_us"])
        print(f"  [gate_up M={M}] top-5:")
        for r in gu_ok[:5]:
            print(f"    {r['tag']:34s}: {r['med_us']:6.2f} us ({r['gb_s']:6.1f} GB/s)")
        base_ok = [r for r in gu_ok if r["tag"].startswith("base")]
        for r in base_ok:
            print(f"    {r['tag']:34s}: {r['med_us']:6.2f} us ({r['gb_s']:6.1f} GB/s)")

        # Separate gate_up + _fused_activation_static vs fused SwiGLU->NVFP4 epilogue
        q_sep = torch.empty((M, (N_GU // 2) // 2), dtype=torch.uint8, device=device)
        s_sep = torch.empty((M, (N_GU // 2) // 16), dtype=torch.uint8, device=device)
        g_sep = torch.empty((M,), dtype=torch.float32, device=device)
        def fn_act_only():
            _fused_act_nvfp4_kernel[(M,)](y_ref, q_sep, s_sep, g_sep, static_out, N_GU // 2, 8192, True, num_warps=8)
        act_med, _ = bench_cold_l2(fn_act_only, flush_buf)
        print(f"    standalone _fused_act(M={M}, K=19968): {act_med:.2f} us")

        fused_recs = []
        if best_bf16 is not None:
            bm, bn, bk, sk, nw, st = best_bf16[1]
            # Test sk=1 top configs for fused epilogue
            f_cfgs = [(16, 128, 256, 4, 2), (16, 128, 128, 4, 3), (16, 64, 256, 4, 2), (16, 64, 512, 4, 1)]
            if sk == 1:
                f_cfgs.insert(0, (bm, bn, bk, nw, st))
            # Build exact reference via unfused sk=1 + _fused_act
            ref_bm, ref_bn, ref_bk, ref_nw, ref_st = f_cfgs[0]
            _gate_up_w4a4_kernel[(triton.cdiv(M, ref_bm) * triton.cdiv(N_GU // 2, ref_bn // 2), 1)](
                a, sa, ga, qg, sg, ptsg, y_ref, static_out, dummy, dummy, dummy_f,
                M, N_GU, K_GU, 1, ref_bm, ref_bn, ref_bk, False, True, num_warps=ref_nw, num_stages=ref_st,
            )
            _fused_act_nvfp4_kernel[(M,)](y_ref, q_sep, s_sep, g_sep, static_out, N_GU // 2, 8192, True, num_warps=8)
            def fn_sep():
                _gate_up_w4a4_kernel[(triton.cdiv(M, ref_bm) * triton.cdiv(N_GU // 2, ref_bn // 2), 1)](
                    a, sa, ga, qg, sg, ptsg, y_ref, static_out, dummy, dummy, dummy_f,
                    M, N_GU, K_GU, 1, ref_bm, ref_bn, ref_bk, False, True, num_warps=ref_nw, num_stages=ref_st,
                )
                _fused_act_nvfp4_kernel[(M,)](y_ref, q_sep, s_sep, g_sep, static_out, N_GU // 2, 8192, True, num_warps=8)
            sep_tot_med, _ = bench_cold_l2(fn_sep, flush_buf)
            print(f"    unfused (gu_sk1 + _fused_act)     : {sep_tot_med:6.2f} us")
            fused_recs.append({"tag": "unfused_total", "med_us": round(sep_tot_med, 2)})

            for fbm, fbn, fbk, fnw, fst in f_cfgs:
                qf = torch.empty_like(q_sep)
                sf = torch.empty_like(s_sep)
                gf = torch.empty_like(g_sep)
                for rb in (True, False):
                    try:
                        def fn_f(fbm=fbm, fbn=fbn, fbk=fbk, fnw=fnw, fst=fst, rb=rb, qf=qf, sf=sf, gf=gf):
                            grid = (triton.cdiv(M, fbm) * triton.cdiv(N_GU // 2, fbn // 2), 1)
                            _gate_up_w4a4_kernel[grid](
                                a, sa, ga, qg, sg, ptsg, y_ref, static_out, qf, sf, gf,
                                M, N_GU, K_GU, 1, fbm, fbn, fbk, True, rb, num_warps=fnw, num_stages=fst,
                            )
                        fn_f()
                        q_eq = float((qf == q_sep).float().mean().item())
                        s_eq = float((sf == s_sep).float().mean().item())
                        fmed, _ = bench_cold_l2(fn_f, flush_buf)
                        tag = f"fused_q_bn{fbn}_bk{fbk}_w{fnw}_s{fst}_{'bf16r' if rb else 'fp32'}"
                        print(f"    {tag:34s}: {fmed:6.2f} us (vs unfused {sep_tot_med - fmed:+.2f} us, 52x={(sep_tot_med - fmed)*52:+.0f} us) q_eq={q_eq:.5f} s_eq={s_eq:.5f}")
                        fused_recs.append({"tag": tag, "med_us": round(fmed, 2), "q_eq": q_eq, "s_eq": s_eq, "saved_us": round(sep_tot_med - fmed, 2)})
                    except Exception as exc:
                        fused_recs.append({"tag": f"fused_q_bn{fbn}_bk{fbk}_{rb}", "error": str(exc)[:120]})

        res["gate_up"][f"M{M}"] = {"top5": gu_ok[:8], "base": base_ok, "act_only_us": round(act_med, 2), "fused_quant": fused_recs}

    # --- down_proj W4A4 ---
    N_DN, K_DN = 6656, 19968
    qd, sd, ptsd = make_nvfp4_weight(N_DN, K_DN, device)
    wb_dn = weight_bytes(N_DN, K_DN)
    for M in (16, 32):
        ad = torch.randint(0, 256, (M, K_DN // 2), dtype=torch.uint8, device=device)
        sad = torch.randint(0x28, 0x44, (M, K_DN // 16), dtype=torch.uint8, device=device)
        gad = torch.full((M,), 0.04, dtype=torch.float32, device=device)
        yd = torch.empty((M, N_DN), dtype=torch.bfloat16, device=device)
        dn_list = []
        d_cfgs = [(16, 32, 512, 1, 2, 1, "base_bm16_bn32_bk512_sk1_w2_s1")]
        for bn, bk, sk, nw, st in [
            (32, 256, 1, 2, 2), (32, 256, 1, 4, 2), (32, 512, 1, 4, 1),
            (64, 128, 1, 4, 3), (64, 256, 1, 4, 2), (64, 256, 1, 4, 3),
            (64, 256, 1, 8, 2), (64, 512, 1, 4, 1), (64, 512, 1, 8, 1),
            (128, 128, 1, 4, 3), (128, 256, 1, 4, 2), (128, 256, 1, 8, 2),
            (32, 256, 2, 4, 2), (64, 256, 2, 4, 2), (64, 512, 2, 4, 1),
            (64, 256, 4, 4, 2), (128, 256, 2, 4, 2), (128, 256, 4, 4, 2),
        ]:
            if st <= math.ceil(K_DN / (bk * sk)):
                d_cfgs.append((16, bn, bk, sk, nw, st, f"bm16_bn{bn}_bk{bk}_sk{sk}_w{nw}_s{st}"))
        for bm, bn, bk, sk, nw, st, tag in d_cfgs:
            try:
                part = torch.empty((sk, M, N_DN), dtype=torch.float32, device=device) if sk > 1 else yd
                def fn(bm=bm, bn=bn, bk=bk, sk=sk, nw=nw, st=st, part=part):
                    grid = (triton.cdiv(M, bm) * triton.cdiv(N_DN, bn), sk)
                    _w4a4_linear_kernel[grid](
                        ad, sad, gad, qd, sd, ptsd, part, dummy_f, dummy_i,
                        M, N_DN, K_DN, sk, bm, bn, bk, False, False, num_warps=nw, num_stages=st,
                    )
                    if sk > 1:
                        _reduce_partials_scaled[(triton.cdiv(M * N_DN, 256),)](
                            part, gad, ptsd, yd, M, N_DN, sk, 2, 256, num_warps=4,
                        )
                med, p10 = bench_cold_l2(fn, flush_buf)
                bw = wb_dn / (med * 1e-6) / 1e9
                dn_list.append({"tag": tag, "med_us": round(med, 2), "p10_us": round(p10, 2), "gb_s": round(bw, 1)})
            except Exception as exc:
                dn_list.append({"tag": tag, "error": str(exc)[:100]})
        dn_ok = sorted([r for r in dn_list if "med_us" in r], key=lambda r: r["med_us"])
        print(f"  [down_proj M={M}] top-5:")
        for r in dn_ok[:5]:
            print(f"    {r['tag']:34s}: {r['med_us']:6.2f} us ({r['gb_s']:6.1f} GB/s)")
        base_d = [r for r in dn_ok if r["tag"].startswith("base")]
        for r in base_d:
            print(f"    {r['tag']:34s}: {r['med_us']:6.2f} us ({r['gb_s']:6.1f} GB/s)")
        res["down_proj"][f"M{M}"] = {"top5": dn_ok[:8], "base": base_d}
    return res


def run_suite_b(device, flush_buf):
    print("\n================ SUITE B: slow W4A16 shapes -> FP16 / W4A4 / MXFP8 ================")
    shapes = [
        ("target_qkv", 16, 8704, 6656, 2, 52),
        ("target_qkv", 32, 8704, 6656, 2, 52),
        ("target_o", 16, 6656, 4096, 4, 52),
        ("target_o", 32, 6656, 4096, 4, 52),
        ("lm_head", 16, 201088, 6656, 1, 2),
        ("lm_head", 32, 201088, 6656, 1, 2),
        ("draft_down", 16, 6656, 19968, 8, 5),
        ("draft_fc", 16, 6656, 33280, 16, 1),
    ]
    res = {}
    dummy_f = torch.empty((1,), dtype=torch.float32, device=device)
    dummy_i = torch.empty((1,), dtype=torch.int32, device=device)

    for name, M, N, K, base_sk, mult in shapes:
        key = f"{name}_M{M}"
        print(f"\n--- {key} (N={N}, K={K}, {mult}x/step, wb={weight_bytes(N,K)/1e6:.1f} MB) ---")
        q, s, pts = make_nvfp4_weight(N, K, device)
        wb = weight_bytes(N, K)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        bk_q = triton.next_power_of_2(K)
        bm_lin = 16 if M <= 16 else 32
        y_bf16 = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        y_ref = torch.empty((M, N), dtype=torch.bfloat16, device=device)

        # 1. baseline_k1a (BF16)
        p_base = torch.empty((base_sk, M, N), dtype=torch.float32, device=device) if base_sk > 1 else y_ref
        b_bn, b_bk = (64, 256) if N < 100000 else (64, 256)
        def fn_base():
            _w4a16_native_kernel[(triton.cdiv(M, 16) * triton.cdiv(N, b_bn), base_sk)](
                x, q, s, pts, p_base, dummy_f, dummy_i, M, N, K, base_sk, 16, b_bn, b_bk,
                False, False, False, num_warps=4, num_stages=2,
            )
            if base_sk > 1:
                _reduce_partials_scaled[(triton.cdiv(M * N, 256),)](
                    p_base, dummy_f, pts, y_ref, M, N, base_sk, 0, 256, num_warps=4,
                )
        base_med, _ = bench_cold_l2(fn_base, flush_buf, warmup=6, iters=25 if N > 100000 else 30)
        base_bw = wb / (base_med * 1e-6) / 1e9
        print(f"  baseline_k1a (bm=16 sk={base_sk:2d}) : {base_med:7.2f} us ({base_bw:6.1f} GB/s)  step={base_med*mult:7.1f} us")
        rec = {"baseline_k1a": {"med_us": round(base_med, 2), "gb_s": round(base_bw, 1), "step_us": round(base_med * mult, 1)}}

        # 2. w4a16_fp16_fast sweep (targeted Pareto configs)
        sk_pool = (1, 2) if N > 100000 else (1, 2, 4) if K <= 8192 else (4, 8, 16)
        fp16_cfgs = []
        for bn in (64, 128):
            for bk in (128, 256):
                for sk in sk_pool:
                    st = 2 if bk == 256 else 3
                    if st <= math.ceil(K / (bk * sk)):
                        fp16_cfgs.append((bm_lin, bn, bk, sk, 4, st))
                        if bn == 128 and bk == 256 and sk in (1, 2):
                            fp16_cfgs.append((bm_lin, bn, bk, sk, 8, st))
        best_f16 = None
        for bm, bn, bk, sk, nw, st in fp16_cfgs:
            try:
                p = torch.empty((sk, M, N), dtype=torch.float32, device=device) if sk > 1 else y_bf16
                def fn(bm=bm, bn=bn, bk=bk, sk=sk, nw=nw, st=st, p=p):
                    _w4a16_native_kernel[(triton.cdiv(M, bm) * triton.cdiv(N, bn), sk)](
                        x, q, s, pts, p, dummy_f, dummy_i, M, N, K, sk, bm, bn, bk,
                        True, False, False, num_warps=nw, num_stages=st,
                    )
                    if sk > 1:
                        _reduce_partials_scaled[(triton.cdiv(M * N, 256),)](
                            p, dummy_f, pts, y_bf16, M, N, sk, 0, 256, num_warps=4,
                        )
                med, _ = bench_cold_l2(fn, flush_buf, warmup=5, iters=20 if N > 100000 else 30)
                if best_f16 is None or med < best_f16["med_us"]:
                    fn()
                    best_f16 = {
                        "cfg": f"bm{bm}_bn{bn}_bk{bk}_sk{sk}_w{nw}_s{st}",
                        "med_us": round(med, 2),
                        "gb_s": round(wb / (med * 1e-6) / 1e9, 1),
                        "step_us": round(med * mult, 1),
                        "cos": round(cos_sim(y_bf16, y_ref), 6),
                        "max_abs": round(max_abs(y_bf16, y_ref), 5),
                    }
            except Exception:
                continue
        if best_f16:
            print(f"  w4a16_fp16_fast best      : {best_f16['med_us']:7.2f} us ({best_f16['gb_s']:6.1f} GB/s)  step={best_f16['step_us']:7.1f} us  cos={best_f16['cos']:.6f}  [{best_f16['cfg']}]")
            rec["w4a16_fp16_fast"] = best_f16

        # 3. w4a4_native (act quant + dot_scaled e2m1xe2m1 + reduce)
        aq = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
        as_ = torch.empty((M, K // 16), dtype=torch.uint8, device=device)
        ag = torch.empty((M,), dtype=torch.float32, device=device)
        q_bk = 8192 if K > 8192 else triton.next_power_of_2(K)
        def run_act_q():
            _fused_act_nvfp4_kernel[(M,)](x, aq, as_, ag, dummy_f, K, q_bk, False, num_warps=8)
        act_ok = True
        try:
            act_med, _ = bench_cold_l2(run_act_q, flush_buf, warmup=5, iters=20)
        except Exception:
            act_ok = False
            act_med = 0.0
        if act_ok:
            w4a4_sk_pool = (1, 2) if N > 100000 else (1, 2, 4) if K <= 8192 else (2, 4, 8)
            w4a4_tiles = [
                (32, 256, 2, 2), (32, 512, 2, 1), (32, 512, 4, 1),
                (64, 128, 4, 3), (64, 256, 4, 2), (64, 512, 4, 1),
                (128, 256, 4, 2), (128, 256, 8, 2), (128, 512, 8, 1),
            ]
            best_w4a4 = None
            for bn, bk, nw, st in w4a4_tiles:
                for sk in w4a4_sk_pool:
                    if st > math.ceil(K / (bk * sk)):
                        continue
                    try:
                        p = torch.empty((sk, M, N), dtype=torch.float32, device=device) if sk > 1 else y_bf16
                        def fn_g(bn=bn, bk=bk, sk=sk, nw=nw, st=st, p=p):
                            _w4a4_linear_kernel[(triton.cdiv(M, bm_lin) * triton.cdiv(N, bn), sk)](
                                aq, as_, ag, q, s, pts, p, dummy_f, dummy_i,
                                M, N, K, sk, bm_lin, bn, bk, False, False, num_warps=nw, num_stages=st,
                            )
                            if sk > 1:
                                _reduce_partials_scaled[(triton.cdiv(M * N, 256),)](
                                    p, ag, pts, y_bf16, M, N, sk, 2, 256, num_warps=4,
                                )
                        gmed, _ = bench_cold_l2(fn_g, flush_buf, warmup=5, iters=20 if N > 100000 else 30)
                        tot = gmed + act_med
                        if best_w4a4 is None or gmed < best_w4a4["gemm_us"]:
                            fn_g()
                            best_w4a4 = {
                                "cfg": f"bm{bm_lin}_bn{bn}_bk{bk}_sk{sk}_w{nw}_s{st}",
                                "gemm_us": round(gmed, 2),
                                "act_us": round(act_med, 2),
                                "med_us": round(tot, 2),
                                "gb_s": round(wb / (gmed * 1e-6) / 1e9, 1),
                                "step_us": round(tot * mult, 1),
                                "cos": round(cos_sim(y_bf16, y_ref), 6),
                            }
                    except Exception:
                        continue
            if best_w4a4:
                print(f"  w4a4_native best          : {best_w4a4['med_us']:7.2f} us (gemm={best_w4a4['gemm_us']:.1f} + q={best_w4a4['act_us']:.1f}, {best_w4a4['gb_s']:6.1f} GB/s)  step={best_w4a4['step_us']:7.1f} us  cos={best_w4a4['cos']:.5f}  [{best_w4a4['cfg']}]")
                rec["w4a4_native"] = best_w4a4

        # 4. w4a8_mxfp8 (mxfp8_codes + dot_scaled e4m3xe4m3)
        mxq = torch.empty((M, K), dtype=torch.uint8, device=device)
        mxs = torch.empty((M, K // 32), dtype=torch.uint8, device=device)
        def run_mx_q():
            _mxfp8_codes_kernel[(M,)](x, mxq, mxs, K, q_bk, num_warps=8)
        mx_ok = True
        try:
            mx_act_med, _ = bench_cold_l2(run_mx_q, flush_buf, warmup=5, iters=20)
        except Exception:
            mx_ok = False
            mx_act_med = 0.0
        if mx_ok:
            mx_sk_pool = (1, 2) if N > 100000 else (1, 2, 4) if K <= 8192 else (2, 4, 8)
            mx_tiles = [
                (32, 256, 4, 2), (64, 128, 4, 3), (64, 256, 4, 2),
                (128, 128, 4, 3), (128, 256, 8, 2),
            ]
            best_mx = None
            for bn, bk, nw, st in mx_tiles:
                for sk in mx_sk_pool:
                    if st > math.ceil(K / (bk * sk)):
                        continue
                    try:
                        p = torch.empty((sk, M, N), dtype=torch.float32, device=device) if sk > 1 else y_bf16
                        def fn_m(bn=bn, bk=bk, sk=sk, nw=nw, st=st, p=p):
                            _mxfp8_linear_kernel[(triton.cdiv(M, bm_lin) * triton.cdiv(N, bn), sk)](
                                mxq, mxs, q, s, pts, p, M, N, K, sk, bm_lin, bn, bk,
                                num_warps=nw, num_stages=st,
                            )
                            if sk > 1:
                                _reduce_partials_scaled[(triton.cdiv(M * N, 256),)](
                                    p, dummy_f, pts, y_bf16, M, N, sk, 1, 256, num_warps=4,
                                )
                        mmed, _ = bench_cold_l2(fn_m, flush_buf, warmup=5, iters=20 if N > 100000 else 30)
                        tot = mmed + mx_act_med
                        if best_mx is None or mmed < best_mx["gemm_us"]:
                            fn_m()
                            best_mx = {
                                "cfg": f"bm{bm_lin}_bn{bn}_bk{bk}_sk{sk}_w{nw}_s{st}",
                                "gemm_us": round(mmed, 2),
                                "act_us": round(mx_act_med, 2),
                                "med_us": round(tot, 2),
                                "gb_s": round(wb / (mmed * 1e-6) / 1e9, 1),
                                "step_us": round(tot * mult, 1),
                                "cos": round(cos_sim(y_bf16, y_ref), 6),
                            }
                    except Exception:
                        continue
            if best_mx:
                print(f"  w4a8_mxfp8 best           : {best_mx['med_us']:7.2f} us (gemm={best_mx['gemm_us']:.1f} + q={best_mx['act_us']:.1f}, {best_mx['gb_s']:6.1f} GB/s)  step={best_mx['step_us']:7.1f} us  cos={best_mx['cos']:.5f}  [{best_mx['cfg']}]")
                rec["w4a8_mxfp8"] = best_mx

        # Bonus: lm_head output writeback & fused argmax check (M=16)
        if name == "lm_head" and M == 16:
            y_fp32 = torch.empty((M, N), dtype=torch.float32, device=device)
            nn_128 = triton.cdiv(N, 128)
            mv = torch.empty((M, nn_128), dtype=torch.float32, device=device)
            mi = torch.empty((M, nn_128), dtype=torch.int32, device=device)
            lm_bonus = {}
            for label, fn_l in [
                ("w4a16_f16_bn128_bf16out", lambda: _w4a16_native_kernel[(nn_128, 1)](x, q, s, pts, y_bf16, dummy_f, dummy_i, M, N, K, 1, 16, 128, 256, True, False, False, num_warps=4, num_stages=2)),
                ("w4a16_f16_bn128_fp32out", lambda: _w4a16_native_kernel[(nn_128, 1)](x, q, s, pts, y_fp32, dummy_f, dummy_i, M, N, K, 1, 16, 128, 256, True, True, False, num_warps=4, num_stages=2)),
                ("w4a16_f16_bn128_argmax",  lambda: _w4a16_native_kernel[(nn_128, 1)](x, q, s, pts, y_bf16, mv, mi, M, N, K, 1, 16, 128, 256, True, False, True, num_warps=4, num_stages=2)),
                ("w4a4_bn128_bf16out",      lambda: _w4a4_linear_kernel[(nn_128, 1)](aq, as_, ag, q, s, pts, y_bf16, dummy_f, dummy_i, M, N, K, 1, 16, 128, 256, False, False, num_warps=4, num_stages=2)),
                ("w4a4_bn128_fp32out",      lambda: _w4a4_linear_kernel[(nn_128, 1)](aq, as_, ag, q, s, pts, y_fp32, dummy_f, dummy_i, M, N, K, 1, 16, 128, 256, True, False, num_warps=4, num_stages=2)),
                ("w4a4_bn128_argmax",       lambda: _w4a4_linear_kernel[(nn_128, 1)](aq, as_, ag, q, s, pts, y_bf16, mv, mi, M, N, K, 1, 16, 128, 256, False, True, num_warps=4, num_stages=2)),
            ]:
                try:
                    med, _ = bench_cold_l2(fn_l, flush_buf, warmup=5, iters=25)
                    bw = wb / (med * 1e-6) / 1e9
                    print(f"    [bonus] {label:28s}: {med:6.2f} us ({bw:6.1f} GB/s)")
                    lm_bonus[label] = {"med_us": round(med, 2), "gb_s": round(bw, 1)}
                except Exception as exc:
                    lm_bonus[label] = {"error": str(exc)[:100]}
            rec["lm_head_bonus"] = lm_bonus

        res[key] = rec

    # 5. draft_gate_up (M=16, N=39936, K=6656, 5x/step): BF16 fused vs W4A4 fused
    print("\n--- draft_gate_up_M16 (N=39936, K=6656, 5x/step) ---")
    M, N, K = 16, 39936, 6656
    q, s, pts = make_nvfp4_weight(N, K, device)
    x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    y_b = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
    y_4 = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
    def fn_dgu_bf16():
        _draft_gate_up_bf16_kernel[(triton.cdiv(N // 2, 64),)](x, q, s, pts, y_b, M, N, K, 16, 64, 256, num_warps=4, num_stages=2)
    b_med, _ = bench_cold_l2(fn_dgu_bf16, flush_buf)
    wb_dgu = weight_bytes(N, K)
    print(f"  baseline_dgu_bf16 (bn64 bk256): {b_med:6.2f} us ({wb_dgu/(b_med*1e-6)/1e9:6.1f} GB/s)  5x={b_med*5:.1f} us")
    aq = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
    as_ = torch.empty((M, K // 16), dtype=torch.uint8, device=device)
    ag = torch.empty((M,), dtype=torch.float32, device=device)
    def fn_aq():
        _fused_act_nvfp4_kernel[(M,)](x, aq, as_, ag, dummy_f, K, 8192, False, num_warps=8)
    aq_med, _ = bench_cold_l2(fn_aq, flush_buf)
    best_dgu4 = None
    for bn in (64, 128):
        for bk in (128, 256, 512):
            for nw in (4, 8):
                for st in (1, 2, 3):
                    if st > math.ceil(K / bk):
                        continue
                    try:
                        def fn_d4(bn=bn, bk=bk, nw=nw, st=st):
                            _gate_up_w4a4_kernel[(triton.cdiv(N // 2, bn // 2), 1)](
                                aq, as_, ag, q, s, pts, y_4, dummy_f, dummy_i, dummy_i, dummy_f,
                                M, N, K, 1, 16, bn, bk, False, True, num_warps=nw, num_stages=st,
                            )
                        gmed, _ = bench_cold_l2(fn_d4, flush_buf)
                        tot = gmed + aq_med
                        if best_dgu4 is None or gmed < best_dgu4["gemm_us"]:
                            fn_d4()
                            best_dgu4 = {
                                "cfg": f"bn{bn}_bk{bk}_w{nw}_s{st}",
                                "gemm_us": round(gmed, 2),
                                "act_us": round(aq_med, 2),
                                "med_us": round(tot, 2),
                                "gb_s": round(wb_dgu / (gmed * 1e-6) / 1e9, 1),
                                "step_us": round(tot * 5, 1),
                                "cos": round(cos_sim(y_4, y_b), 6),
                            }
                    except Exception:
                        continue
    if best_dgu4:
        print(f"  w4a4_dgu_fused best           : {best_dgu4['med_us']:6.2f} us (gemm={best_dgu4['gemm_us']:.1f} + q={best_dgu4['act_us']:.1f}, {best_dgu4['gb_s']:6.1f} GB/s)  5x={best_dgu4['step_us']:.1f} us  cos={best_dgu4['cos']:.5f}  [{best_dgu4['cfg']}]")
    res["draft_gate_up_M16"] = {"baseline_bf16": {"med_us": round(b_med, 2), "step_us": round(b_med * 5, 1)}, "w4a4_fused": best_dgu4}
    return res


def run_suite_c(device, flush_buf):
    print("\n================ SUITE C: 1-pass post_mlp_norm + res + input_norm ================")
    res = {}
    K, eps = 6656, 1e-5
    for M in (16, 32):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        r = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        pw = 1.0 + 0.1 * torch.randn((K,), dtype=torch.bfloat16, device=device)
        iw = 1.0 + 0.1 * torch.randn((K,), dtype=torch.bfloat16, device=device)
        h = torch.empty_like(x)
        y = torch.empty_like(x)

        def ref_fn():
            pa = torch.nn.functional.rms_norm(x.float(), (K,), pw.float(), eps).to(torch.bfloat16)
            hh = (pa.float() + r.float()).to(torch.bfloat16)
            yy = torch.nn.functional.rms_norm(hh.float(), (K,), iw.float(), eps).to(torch.bfloat16)
            return hh, yy
        h_ref, y_ref = ref_fn()
        ref_med, _ = bench_cold_l2(ref_fn, flush_buf)
        print(f"  [M={M}] eager_2pass   : {ref_med:6.2f} us (46x={ref_med*46:.0f} us)")
        rec = {"eager_2pass_us": round(ref_med, 2)}
        for nw in (4, 8, 16):
            def fn_1p(nw=nw):
                _fused_post_mlp_res_in_norm_1pass[(M,)](x, pw, r, iw, h, y, eps, eps, K, 8192, num_warps=nw)
            fn_1p()
            med, _ = bench_cold_l2(fn_1p, flush_buf)
            dh = max_abs(h, h_ref)
            dy = max_abs(y, y_ref)
            print(f"  [M={M}] 1pass nw={nw:2d}  : {med:6.2f} us (46x={med*46:.0f} us)  dh={dh:.2e} dy={dy:.2e}")
            rec[f"1pass_nw{nw}"] = {"med_us": round(med, 2), "dh": dh, "dy": dy}
        res[f"M{M}"] = rec
    return res


def run_suite_d(device, flush_buf):
    print("\n================ SUITE D: 480K Tidal/XAttn Selection & NUM_SPLITS ================")
    res = {"tidal_select": {}, "xattn_select": {}, "tidal_anchor_sdpa": {}}
    n_blk = 7500
    max_blk = 8192
    Hkv = 2
    scores = torch.randn((4, Hkv, max_blk), dtype=torch.float32, device=device)

    # D1: _tidal_select_topb
    for top_b in (128, 192):
        out_s = torch.empty((Hkv, top_b), dtype=torch.int32, device=device)
        out_v = torch.empty((Hkv, top_b), dtype=torch.int32, device=device)
        def fn_ser(top_b=top_b, out_s=out_s):
            _tidal_select_serial_kernel[(Hkv,)](scores[0], out_s, n_blk, top_b, max_blk, 4, 8, num_warps=4)
        ser_med, _ = bench_cold_l2(fn_ser, flush_buf, warmup=5, iters=25)
        rec = {"serial_us": round(ser_med, 2)}
        print(f"  [D1 tidal_select TOP_B={top_b}] serial: {ser_med:7.1f} us")
        # Exact torch.topk recall check on mid range [4, n_blk-8)
        ref_mid = set(torch.topk(scores[0, 0, 4:n_blk-8], top_b - 12).indices.add(4).tolist())
        for vec, nw in [(256, 4), (512, 8), (1024, 8)]:
            try:
                def fn_vec(vec=vec, nw=nw, top_b=top_b, out_v=out_v):
                    _tidal_select_vec_kernel[(Hkv,)](scores, out_v, n_blk, 1, top_b, max_blk, 4, 8, vec, num_warps=nw)
                fn_vec()
                got_mid = set(out_v[0, 4:top_b-8].tolist())
                recall = len(got_mid & ref_mid) / float(len(ref_mid))
                vmed, _ = bench_cold_l2(fn_vec, flush_buf, warmup=5, iters=25)
                print(f"    vec={vec:4d} nw={nw}: {vmed:6.1f} us ({ser_med/vmed:5.1f}x faster)  topk_recall={recall:.4f}")
                rec[f"vec{vec}_nw{nw}"] = {"med_us": round(vmed, 2), "speedup": round(ser_med / vmed, 2), "recall": recall}
            except Exception as exc:
                rec[f"vec{vec}_nw{nw}"] = {"error": str(exc)[:100]}
        res["tidal_select"][f"topb_{top_b}"] = rec

    # D2: _xattn_select_histogram (n_q_blks=64, Hkv=2, n_k_blks=7500 -> ~60 MB tensor)
    nq = 64
    x_scores = torch.randn((Hkv, nq, n_blk), dtype=torch.float32, device=device)
    sel_idx = torch.empty((Hkv, nq, n_blk), dtype=torch.int32, device=device)
    sel_cnt = torch.empty((Hkv, nq), dtype=torch.int32, device=device)
    def fn_xs():
        _xattn_select_serial_kernel[(nq, Hkv)](x_scores, sel_idx, sel_cnt, n_blk, 4, 8, num_warps=1)
    xs_med, _ = bench_cold_l2(fn_xs, flush_buf, warmup=3, iters=10)
    print(f"  [D2 xattn_select nq={nq} nk={n_blk}] serial (nw=1): {xs_med:7.1f} us")
    ref_x = set(torch.topk(x_scores[0, 0, 4:n_blk-8], (n_blk - 12) // 4).indices.add(4).tolist())
    xrec = {"serial_us": round(xs_med, 2)}
    for vec, nw in [(256, 4), (512, 8)]:
        try:
            def fn_xv(vec=vec, nw=nw):
                _xattn_select_vec_kernel[(nq, Hkv)](x_scores, sel_idx, sel_cnt, n_blk, 4, 8, vec, num_warps=nw)
            fn_xv()
            cnt0 = int(sel_cnt[0, 0].item())
            got_x = set(sel_idx[0, 0, 4:cnt0-8].tolist())
            rec_x = len(got_x & ref_x) / float(len(ref_x))
            xv_med, _ = bench_cold_l2(fn_xv, flush_buf, warmup=3, iters=15)
            print(f"    vec={vec:4d} nw={nw}: {xv_med:6.1f} us ({xs_med/xv_med:5.1f}x faster)  cnt={cnt0} recall={rec_x:.4f}")
            xrec[f"vec{vec}_nw{nw}"] = {"med_us": round(xv_med, 2), "speedup": round(xs_med / xv_med, 2), "cnt": cnt0, "recall": round(rec_x, 4)}
        except Exception as exc:
            xrec[f"vec{vec}_nw{nw}"] = {"error": str(exc)[:100]}
    res["xattn_select"] = xrec

    # D3: sdpa_varlen_tidal dense anchor @ 480K (NVFP4 KV, D=128, row_width=72)
    kv_end = 480000
    row_w = 72
    Hq, D = 32, 128
    G = Hq // Hkv
    K_kv = torch.randint(0, 256, (kv_end, Hkv, row_w), dtype=torch.uint8, device=device)
    V_kv = torch.randint(0, 256, (kv_end, Hkv, row_w), dtype=torch.uint8, device=device)
    for M in (16, 32):
        Q = torch.randn((1, Hq, M, D), dtype=torch.bfloat16, device=device)
        n_m_tiles = triton.cdiv(M * G, 64)
        bs_buf = torch.empty((n_m_tiles, Hkv, max_blk), dtype=torch.float32, device=device)
        mrec = {}
        print(f"  [D3 tidal_anchor_sdpa 480K M={M} n_m_tiles={n_m_tiles}]")
        for ns in (8, 16, 32, 64):
            slots = n_m_tiles * ns * Hkv * 64
            op = torch.empty((slots, D), dtype=torch.float32, device=device)
            mp = torch.empty((slots,), dtype=torch.float32, device=device)
            lp = torch.empty((slots,), dtype=torch.float32, device=device)
            for score_all in (False, True):
                try:
                    def fn_sdpa(ns=ns, score_all=score_all, op=op, mp=mp, lp=lp):
                        _tidal_anchor_sdpa_split_kernel[(n_m_tiles * ns, Hkv)](
                            Q, K_kv, V_kv, op, mp, lp, bs_buf, kv_end, 1.0 / math.sqrt(D),
                            M, ns, score_all, max_blk, 64, 64, D, G, row_w, num_warps=4,
                        )
                    med, _ = bench_cold_l2(fn_sdpa, flush_buf, warmup=5, iters=20)
                    tag = f"ns{ns}_{'all' if score_all else 'mt0'}"
                    print(f"    {tag:12s}: {med:7.1f} us (3x={med*3/1000:.3f} ms)")
                    mrec[tag] = round(med, 2)
                except Exception as exc:
                    mrec[f"ns{ns}_{'all' if score_all else 'mt0'}"] = {"error": str(exc)[:100]}
        res["tidal_anchor_sdpa"][f"M{M}"] = mrec
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"GPU: {prop.name} (SM {prop.major}.{prop.minor}, {prop.multi_processor_count} SMs)")
    flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    out = {
        "gpu": prop.name,
        "sm": f"{prop.major}.{prop.minor}",
        "sms": prop.multi_processor_count,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "suite_a": run_suite_a(device, flush_buf),
        "suite_b": run_suite_b(device, flush_buf),
        "suite_c": run_suite_c(device, flush_buf),
        "suite_d": run_suite_d(device, flush_buf),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
