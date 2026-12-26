#!/usr/bin/env python3
"""Exact-shape local RTX 5080 (sm_120) microbench for v1.3 (f5) decisions.

Shapes match Muse Glimmer 1.5 exactly:
  - Target attention: H_q=32, H_kv=2, D=128 (sliding W=2048 BF16, global NVFP4)
  - Target lm_head:   N=201088, K=6656, M={16, 32}
  - Draft gate_up:    N=39936, K=6656, M={16, 32} (5 layers/step)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

import torch
import triton
import triton.language as tl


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


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


# ---------------------------------------------------------------------------
# 1. Attention helpers (D=128, exact Muse Glimmer 1.5)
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
def _decode_hw_bf16(q_u8, s_u8, BLOCK_N: tl.constexpr, D: tl.constexpr):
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
    lo = ((packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sf).to(tl.bfloat16)
    hi = ((packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sf).to(tl.bfloat16)
    return tl.join(lo, hi).reshape((BLOCK_N, D))


@triton.jit
def _sdpa_split_d128(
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
    KV_MODE: tl.constexpr,  # 0=nvfp4_sw, 1=nvfp4_hw, 2=bf16
    WINDOW: tl.constexpr,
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

    q = tl.load(
        Q_ptr + h_q[:, None] * stride_qh + r[:, None] * stride_qt + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    lo_total = tl.maximum(0, KV_LEN - WINDOW) if WINDOW > 0 else 0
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
        if KV_MODE == 2:
            k = tl.load(k_base + offs_n[:, None] * stride_kr + offs_d[None, :], mask=n_valid[:, None], other=0.0)
        else:
            kr = k_base + offs_n[:, None] * stride_kr
            kq = tl.load(kr + offs_qbytes[None, :], mask=n_valid[:, None], other=0)
            ks = tl.load(kr + (HEAD_DIM // 2) + offs_sbytes[None, :], mask=n_valid[:, None], other=0)
            k = _decode_sw_bf16(kq, ks, BLOCK_N, HEAD_DIM) if KV_MODE == 0 else _decode_hw_bf16(kq, ks, BLOCK_N, HEAD_DIM)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        qk = tl.where(n_valid[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.exp(qk - safe_m[:, None])
        alpha = tl.exp(m_i - safe_m)

        if KV_MODE == 2:
            v = tl.load(v_base + offs_n[:, None] * stride_vr + offs_d[None, :], mask=n_valid[:, None], other=0.0)
        else:
            vr = v_base + offs_n[:, None] * stride_vr
            vq = tl.load(vr + offs_qbytes[None, :], mask=n_valid[:, None], other=0)
            vs = tl.load(vr + (HEAD_DIM // 2) + offs_sbytes[None, :], mask=n_valid[:, None], other=0)
            v = _decode_sw_bf16(vq, vs, BLOCK_N, HEAD_DIM) if KV_MODE == 0 else _decode_hw_bf16(vq, vs, BLOCK_N, HEAD_DIM)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    slot = ((m_tile * NUM_SPLITS + split) * tl.num_programs(1) + h_kv) * BLOCK_M + offs_m
    tl.store(O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :], acc, mask=(m_i > -float("inf"))[:, None])
    tl.store(M_part_ptr + slot, m_i)
    tl.store(L_part_ptr + slot, l_i)


@triton.jit
def _merge_base(O_part, M_part, L_part, O, stride_oh, stride_ot, M_TOKENS: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_GROUPS: tl.constexpr):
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
        m_s = tl.load(M_part + slot)
        l_s = tl.load(L_part + slot)
        valid = m_s > -float("inf")
        o_s = tl.load(O_part + slot[:, None] * HEAD_DIM + offs_d[None, :], mask=valid[:, None], other=0.0)
        m_ij = tl.maximum(m_i, m_s)
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        beta = tl.where(valid, tl.exp(m_s - safe_m), 0.0)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_i = l_i * alpha + l_s * beta
        m_i = m_ij
    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(O + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :], out.to(O.dtype.element_ty), mask=row_valid[:, None])


@triton.jit
def _merge_sub_m(O_part, M_part, L_part, O, stride_oh, stride_ot, M_TOKENS: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, SUB_M: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_GROUPS: tl.constexpr):
    N_SUB: tl.constexpr = BLOCK_M // SUB_M
    pid0 = tl.program_id(0)
    m_tile = pid0 // N_SUB
    sub_m = pid0 % N_SUB
    h_kv = tl.program_id(1)
    offs_m = sub_m * SUB_M + tl.arange(0, SUB_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)
    m_i = tl.full([SUB_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([SUB_M], dtype=tl.float32)
    acc = tl.zeros([SUB_M, HEAD_DIM], dtype=tl.float32)
    n_h = tl.num_programs(1)
    for s in range(0, NUM_SPLITS):
        slot = ((m_tile * NUM_SPLITS + s) * n_h + h_kv) * BLOCK_M + offs_m
        m_s = tl.load(M_part + slot)
        l_s = tl.load(L_part + slot)
        valid = m_s > -float("inf")
        o_s = tl.load(O_part + slot[:, None] * HEAD_DIM + offs_d[None, :], mask=valid[:, None], other=0.0)
        m_ij = tl.maximum(m_i, m_s)
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        beta = tl.where(valid, tl.exp(m_s - safe_m), 0.0)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_i = l_i * alpha + l_s * beta
        m_i = m_ij
    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(O + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :], out.to(O.dtype.element_ty), mask=row_valid[:, None])


# ---------------------------------------------------------------------------
# 2. lm_head _mxfp8_gemm (stock 3-mul vs folded 1-mul)
# ---------------------------------------------------------------------------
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


@triton.jit
def _mxfp8_codes_kernel(X, Q, S, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 32)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + row * K + idx, idx < K, 0).to(tl.float32)
    amax = tl.max(tl.where(x == x, tl.abs(x), 0.0), 1)
    e = _ceil_log2(tl.div_rn(amax, 448.0))
    scaled = x * _pow2(1 - e)[:, None] * 0.5
    q8 = scaled.to(tl.float8e4nv)
    tl.store(Q + row * K + idx, q8.to(tl.uint8, bitcast=True), idx < K)
    tl.store(S + row * (K // 32) + group, (e + 127).to(tl.uint8), group < K // 32)


@triton.jit
def _mxfp8_lm_head_kernel(
    A, AS, B, BS, PTS, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FOLDED: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    ki = tl.arange(0, BK)
    si = tl.arange(0, BK // 32)
    pi = tl.arange(0, BK // 2)
    sbi = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK)
    for block in range(chunk):
        kk = block * BK + ki
        ss = block * (BK // 32) + si
        pp = block * (BK // 2) + pi
        sb_idx = block * (BK // 16) + sbi
        a = tl.load(A + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0).to(tl.float8e4nv, bitcast=True)
        sa = tl.load(AS + m[:, None] * (K // 32) + ss[None, :], (m[:, None] < M) & (ss[None, :] < K // 32), 0)
        q = tl.load(B + n[:, None] * (K // 2) + pp[None, :], (n[:, None] < N) & (pp[None, :] < K // 2), 0)
        s = tl.load(BS + n[:, None] * (K // 16) + sb_idx[None, :], (n[:, None] < N) & (sb_idx[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r", args=[q.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        lo = (packed & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32).reshape((BN, BK // 16, 8))
        hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32).reshape((BN, BK // 16, 8))
        cmax = tl.max(tl.abs(s.reshape((BN, BK // 32, 2))), 2)
        e = _ceil_log2(tl.div_rn(cmax * 6.0, 448.0))
        p = tl.broadcast_to(_pow2(1 - e)[:, :, None], (BN, BK // 32, 2)).reshape((BN, BK // 16))
        if FOLDED:
            mult = s * (p * 0.5)
            lo = lo * mult[:, :, None]
            hi = hi * mult[:, :, None]
        else:
            lo = lo * s[:, :, None] * p[:, :, None] * 0.5
            hi = hi * s[:, :, None] * p[:, :, None] * 0.5
        w8 = tl.join(lo, hi).reshape((BN, BK)).to(tl.float8e4nv)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w8), (e + 127).to(tl.uint8), "e4m3", acc)
    acc = acc * tl.load(PTS)
    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))


# ---------------------------------------------------------------------------
# 3. DFlashMLP gate_up: f4 clamped-FP16 vs dynamic per-row W4A4
# ---------------------------------------------------------------------------
@triton.jit
def _e4m3_f16(b):
    return b.to(tl.float8e4nv, bitcast=True).to(tl.float32) * (1.0 / 256.0)


@triton.jit
def _draft_gate_up_f4_fp16(
    X, Q, S, PTS_G, PTS_U, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out: tl.constexpr = N // 2
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    nu = n + n_out
    G: tl.constexpr = BK // 16
    pts_g = tl.load(PTS_G)
    pts_u = tl.load(PTS_U)
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        a_f16 = tl.minimum(tl.maximum(a.to(tl.float32), -65504.0), 65504.0).to(tl.float16)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        qg = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bg = tl.load(S + n[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfg_h = tl.minimum(tl.maximum(_e4m3_f16(bg) * 256.0 * pts_g, -65504.0), 65504.0).to(tl.float16)
        sfg = tl.reshape(tl.broadcast_to(sfg_h[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pg = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r", args=[qg.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        log_ = (pg & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sfg
        hig_ = (pg >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sfg
        acc_g = tl.dot(a_f16, tl.trans(tl.join(log_, hig_).reshape((BN, BK))), acc_g)

        qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        bu = tl.load(S + nu[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sfu_h = tl.minimum(tl.maximum(_e4m3_f16(bu) * 256.0 * pts_u, -65504.0), 65504.0).to(tl.float16)
        sfu = tl.reshape(tl.broadcast_to(sfu_h[:, :, None], (BN, G, 8)), (BN, BK // 2))
        pu = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r", args=[qu.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
        )
        lou_ = (pu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * sfu
        hiu_ = (pu >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * sfu
        acc_u = tl.dot(a_f16, tl.trans(tl.join(lou_, hiu_).reshape((BN, BK))), acc_u)
    out = (acc_g / (1.0 + tl.exp(-acc_g))) * acc_u
    tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))


@triton.jit
def _dyn_nvfp4_quant_row(X, AQ, AS, AG, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, BK)
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    x = tl.where(x == x, x, 0.0)
    amax = tl.max(tl.where(mask, tl.abs(x), 0.0), 0)
    row_gs = tl.where(amax > 0.0, tl.div_rn(448.0 * 6.0, amax), 1.0)
    tl.store(AG + row, tl.div_rn(1.0, row_gs))
    G: tl.constexpr = BK // 16
    x3 = tl.reshape(x, (G, 16))
    bmax = tl.max(tl.abs(x3), 1)
    raw = tl.maximum((bmax * 0.1666666716337204) * row_gs, 0.0)
    sf = tl.minimum(raw, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    sff = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, None] != 0, x3 * tl.div_rn(row_gs, safe)[:, None], 0.0)
    lo, hi = tl.split(tl.reshape(v, (G, 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    g_mask = tl.arange(0, G) < (K // 16)
    p_mask = tl.arange(0, BK // 2) < (K // 2)
    tl.store(AQ + row * (K // 2) + tl.arange(0, BK // 2), tl.reshape(packed, (BK // 2,)), p_mask)
    tl.store(AS + row * (K // 16) + tl.arange(0, G), sf, g_mask)


@triton.jit
def _draft_gate_up_w4a4_dyn(
    A, AS, AG, Q, S, PTS_G, PTS_U, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out: tl.constexpr = N // 2
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    nu = n + n_out
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * (BK // 2) + kp
        s = block * (BK // 16) + sp
        a = tl.load(A + m[:, None] * (K // 2) + k[None, :], (m[:, None] < M) & (k[None, :] < K // 2), 0)
        sa = tl.load(AS + m[:, None] * (K // 16) + s[None, :], (m[:, None] < M) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        qg = tl.load(Q + n[None, :] * (K // 2) + k[:, None], (n[None, :] < n_out) & (k[:, None] < K // 2), 0)
        sg = tl.load(S + n[:, None] * (K // 16) + s[None, :], (n[:, None] < n_out) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        acc_g = tl.dot_scaled(a, sa, "e2m1", qg, sg, "e2m1", acc_g)
        qu = tl.load(Q + nu[None, :] * (K // 2) + k[:, None], (n[None, :] < n_out) & (k[:, None] < K // 2), 0)
        su = tl.load(S + nu[:, None] * (K // 16) + s[None, :], (n[:, None] < n_out) & (s[None, :] < K // 16), 0).to(tl.float8e4nv, bitcast=True)
        acc_u = tl.dot_scaled(a, sa, "e2m1", qu, su, "e2m1", acc_u)
    ag = tl.load(AG + m, m < M, 0)[:, None]
    gate = acc_g * ag * tl.load(PTS_G)
    up = acc_u * ag * tl.load(PTS_U)
    out = (gate / (1.0 + tl.exp(-gate))) * up
    tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/data/muse-opt/runs/local-5080/f5_exact_shapes_sm120.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    flush_buf = torch.empty(128 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)
    results: dict[str, Any] = {
        "gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count,
        "torch": torch.__version__, "triton": triton.__version__,
    }

    # --- 1A. Attention D=128 (H_q=32, H_kv=2) ---
    H_q, H_kv, D = 32, 2, 128
    groups = H_q // H_kv
    row_w = D // 2 + D // 16  # 72 B
    scale = 1.0 / math.sqrt(D)
    print("=== 1A. 480K Anchor NVFP4 (D=128) ===", flush=True)
    kv_480k = 480_000
    k480 = torch.randint(0, 127, (kv_480k, H_kv, row_w), device="cuda", dtype=torch.uint8)
    v480 = torch.randint(0, 127, (kv_480k, H_kv, row_w), device="cuda", dtype=torch.uint8)
    k480[:, :, D // 2:] = torch.randint(0x28, 0x44, (kv_480k, H_kv, D // 16), device="cuda", dtype=torch.uint8)
    v480[:, :, D // 2:] = torch.randint(0x28, 0x44, (kv_480k, H_kv, D // 16), device="cuda", dtype=torch.uint8)
    anchor_bytes = 2 * kv_480k * H_kv * row_w
    res_anc = {}
    for M in (16, 32):
        q = torch.randn((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        n_m_tiles = triton.cdiv(M * groups, 64)
        res_anc[f"M{M}"] = {}
        ref = None
        for ns, nw, st, mode, lbl in [
            (32, 4, 2, 0, "ns32_nw4_s2_sw"),
            (32, 4, 2, 1, "ns32_nw4_s2_hw"),
            (32, 8, 2, 1, "ns32_nw8_s2_hw"),
            (32, 4, 3, 1, "ns32_nw4_s3_hw"),
            (32, 8, 3, 1, "ns32_nw8_s3_hw"),
            (64, 4, 2, 1, "ns64_nw4_s2_hw"),
            (64, 8, 2, 1, "ns64_nw8_s2_hw"),
            (64, 8, 3, 1, "ns64_nw8_s3_hw"),
        ]:
            slots = n_m_tiles * ns * H_kv * 64
            op = torch.empty((slots, D), device="cuda", dtype=torch.float32)
            mp = torch.empty((slots,), device="cuda", dtype=torch.float32)
            lp = torch.empty((slots,), device="cuda", dtype=torch.float32)
            out = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
            try:
                fn = lambda: _sdpa_split_d128[(n_m_tiles, H_kv, ns)](
                    q, k480, v480, op, mp, lp, kv_480k, scale,
                    q.stride(0), q.stride(1), k480.stride(0), k480.stride(1), v480.stride(0), v480.stride(1),
                    M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, BLOCK_N=64, HEAD_DIM=D, NUM_GROUPS=groups,
                    KV_MODE=mode, WINDOW=0, num_warps=nw, num_stages=st,
                )
                us = bench_us(fn, warmup=4, iters=15)
            except Exception as e:
                print(f"  M{M} {lbl}: SKIP ({type(e).__name__}: {str(e)[:60]})", flush=True)
                continue
            _merge_base[(n_m_tiles, H_kv)](op, mp, lp, out, out.stride(0), out.stride(1), M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, HEAD_DIM=D, NUM_GROUPS=groups, num_warps=4)
            if ref is None:
                ref = out.clone()
            mx = float((out.float() - ref.float()).abs().max().item())
            gbs = anchor_bytes / (us * 1e-6) / 1e9
            res_anc[f"M{M}"][lbl] = {"med_us": round(us, 1), "gb_s": round(gbs, 1), "max_abs": round(mx, 5)}
            print(f"  M{M} {lbl:16s}: {us:6.1f} us  ({gbs:5.1f} GB/s)  max={mx:.5f}", flush=True)
    results["anchor_480k_d128"] = res_anc

    print("=== 1B. Sparse 12,288-tok NVFP4 (D=128) ===", flush=True)
    sp_len = 192 * 64
    ksp = k480[:sp_len].contiguous()
    vsp = v480[:sp_len].contiguous()
    res_sp = {}
    for M in (16, 32):
        q = torch.randn((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        n_m_tiles = triton.cdiv(M * groups, 64)
        res_sp[f"M{M}"] = {}
        for ns, nw, st, mode, lbl in [
            (16, 4, 2, 0, "ns16_nw4_s2_sw"),
            (16, 4, 2, 1, "ns16_nw4_s2_hw"),
            (16, 8, 2, 1, "ns16_nw8_s2_hw"),
            (16, 8, 3, 1, "ns16_nw8_s3_hw"),
            (32, 4, 2, 0, "ns32_nw4_s2_sw"),
            (32, 4, 2, 1, "ns32_nw4_s2_hw"),
            (32, 8, 2, 1, "ns32_nw8_s2_hw"),
            (32, 8, 3, 1, "ns32_nw8_s3_hw"),
        ]:
            slots = n_m_tiles * ns * H_kv * 64
            op = torch.empty((slots, D), device="cuda", dtype=torch.float32)
            mp = torch.empty((slots,), device="cuda", dtype=torch.float32)
            lp = torch.empty((slots,), device="cuda", dtype=torch.float32)
            try:
                fn = lambda: _sdpa_split_d128[(n_m_tiles, H_kv, ns)](
                    q, ksp, vsp, op, mp, lp, sp_len, scale,
                    q.stride(0), q.stride(1), ksp.stride(0), ksp.stride(1), vsp.stride(0), vsp.stride(1),
                    M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, BLOCK_N=64, HEAD_DIM=D, NUM_GROUPS=groups,
                    KV_MODE=mode, WINDOW=0, num_warps=nw, num_stages=st,
                )
                us = bench_us(fn, warmup=10, iters=50, flush_buf=flush_buf)
            except Exception as e:
                print(f"  M{M} {lbl}: SKIP ({type(e).__name__})", flush=True)
                continue
            res_sp[f"M{M}"][lbl] = {"med_us": round(us, 2)}
            print(f"  M{M} {lbl:16s}: {us:6.2f} us", flush=True)
    results["sparse_12k_d128"] = res_sp
    del k480, v480, ksp, vsp
    torch.cuda.empty_cache()

    print("=== 1C. Sliding-Window W=2048 BF16 (D=128, M=32, ns=8) ===", flush=True)
    win = 2048
    kbf = torch.randn((win, H_kv, D), device="cuda", dtype=torch.bfloat16)
    vbf = torch.randn((win, H_kv, D), device="cuda", dtype=torch.bfloat16)
    q32 = torch.randn((H_q, 32, D), device="cuda", dtype=torch.bfloat16)
    n_m_tiles = triton.cdiv(32 * groups, 64)
    slots = n_m_tiles * 8 * H_kv * 64
    op = torch.empty((slots, D), device="cuda", dtype=torch.float32)
    mp = torch.empty((slots,), device="cuda", dtype=torch.float32)
    lp = torch.empty((slots,), device="cuda", dtype=torch.float32)
    res_bf = {}
    for nw, st in [(4, 2), (4, 3), (8, 2), (8, 3)]:
        lbl = f"ns8_nw{nw}_s{st}_bf16"
        try:
            fn = lambda: _sdpa_split_d128[(n_m_tiles, H_kv, 8)](
                q32, kbf, vbf, op, mp, lp, win, scale,
                q32.stride(0), q32.stride(1), kbf.stride(0), kbf.stride(1), vbf.stride(0), vbf.stride(1),
                M_TOKENS=32, NUM_SPLITS=8, BLOCK_M=64, BLOCK_N=64, HEAD_DIM=D, NUM_GROUPS=groups,
                KV_MODE=2, WINDOW=win, num_warps=nw, num_stages=st,
            )
            us = bench_us(fn, warmup=10, iters=60, flush_buf=flush_buf)
        except Exception as e:
            print(f"  {lbl}: SKIP ({type(e).__name__})", flush=True)
            continue
        res_bf[lbl] = {"med_us": round(us, 2)}
        print(f"  {lbl:16s}: {us:6.2f} us", flush=True)
    results["window_2k_bf16_d128_m32"] = res_bf
    del kbf, vbf

    print("=== 1D. tree_merge (D=128) ===", flush=True)
    res_m = {}
    for M, ns in [(16, 8), (16, 32), (16, 64), (32, 8), (32, 16), (32, 32), (32, 64)]:
        nt = triton.cdiv(M * groups, 64)
        sl = nt * ns * H_kv * 64
        op = torch.randn((sl, D), device="cuda", dtype=torch.float32)
        mp = torch.randn((sl,), device="cuda", dtype=torch.float32)
        lp = torch.rand((sl,), device="cuda", dtype=torch.float32) + 0.5
        ob = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        osub = torch.empty((H_q, M, D), device="cuda", dtype=torch.bfloat16)
        us_b = bench_us(lambda: _merge_base[(nt, H_kv)](op, mp, lp, ob, ob.stride(0), ob.stride(1), M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, HEAD_DIM=D, NUM_GROUPS=groups, num_warps=4), warmup=10, iters=60, flush_buf=flush_buf)
        us_s = bench_us(lambda: _merge_sub_m[(nt * 8, H_kv)](op, mp, lp, osub, osub.stride(0), osub.stride(1), M_TOKENS=M, NUM_SPLITS=ns, BLOCK_M=64, SUB_M=8, HEAD_DIM=D, NUM_GROUPS=groups, num_warps=4), warmup=10, iters=60, flush_buf=flush_buf)
        mx = float((ob.float() - osub.float()).abs().max().item())
        res_m[f"M{M}_ns{ns}"] = {"base_us": round(us_b, 2), "sub_m8_us": round(us_s, 2), "speedup": round(us_b / us_s, 2), "max_abs": round(mx, 6)}
        print(f"  M{M}_ns{ns:<2d}: base={us_b:5.2f}us  sub_m8={us_s:5.2f}us  ({us_b/us_s:.2f}x)  max={mx:.6f}", flush=True)
    results["tree_merge_d128"] = res_m
    del op, mp, lp
    torch.cuda.empty_cache()

    # --- 2. lm_head _mxfp8_gemm (N=201088, K=6656) ---
    print("=== 2. lm_head _mxfp8_gemm (N=201088, K=6656) ===", flush=True)
    N_LM, K_LM = 201088, 6656
    qlm = torch.randint(0, 255, (N_LM, K_LM // 2), device="cuda", dtype=torch.uint8)
    slm = torch.randint(0x28, 0x42, (N_LM, K_LM // 16), device="cuda", dtype=torch.uint8)
    pts_lm = torch.tensor([0.05], device="cuda", dtype=torch.float32)
    lm_bytes = qlm.numel() + slm.numel()
    res_lm = {}
    for M in (16, 32):
        x = torch.randn((M, K_LM), device="cuda", dtype=torch.bfloat16)
        aq = torch.empty((M, K_LM), device="cuda", dtype=torch.uint8)
        asa = torch.empty((M, K_LM // 32), device="cuda", dtype=torch.uint8)
        _mxfp8_codes_kernel[(M,)](x, aq, asa, K_LM, triton.next_power_of_2(K_LM), num_warps=8)
        res_lm[f"M{M}"] = {}
        ref_y = None
        for bn, bk, nw, st in [(64, 256, 4, 2), (64, 256, 4, 3), (64, 128, 4, 3), (128, 256, 8, 2)]:
            for folded in (False, True):
                y = torch.empty((M, N_LM), device="cuda", dtype=torch.bfloat16)
                lbl = f"bn{bn}_bk{bk}_w{nw}_s{st}_{'fold' if folded else 'orig'}"
                try:
                    fn = lambda: _mxfp8_lm_head_kernel[(triton.cdiv(M, M) * triton.cdiv(N_LM, bn),)](
                        aq, asa, qlm, slm, pts_lm, y, M, N_LM, K_LM, M, bn, bk, FOLDED=folded, num_warps=nw, num_stages=st
                    )
                    us = bench_us(fn, warmup=6, iters=25, flush_buf=flush_buf)
                except Exception as e:
                    print(f"  M{M} {lbl}: SKIP ({type(e).__name__}: {str(e)[:50]})", flush=True)
                    continue
                if ref_y is None and not folded:
                    ref_y = y.clone()
                c = cos_sim(y, ref_y) if ref_y is not None else 1.0
                mx = float((y.float() - ref_y.float()).abs().max().item()) if ref_y is not None else 0.0
                gbs = lm_bytes / (us * 1e-6) / 1e9
                res_lm[f"M{M}"][lbl] = {"med_us": round(us, 1), "gb_s": round(gbs, 1), "cos": round(c, 7), "max_abs": round(mx, 5)}
                print(f"  M{M} {lbl:22s}: {us:6.1f} us  ({gbs:6.1f} GB/s)  cos={c:.7f}  max={mx:.5f}", flush=True)
    results["lm_head_mxfp8"] = res_lm
    del qlm, slm
    torch.cuda.empty_cache()

    # --- 3. DFlashMLP gate_up (N=39936, K=6656) ---
    print("=== 3. DFlashMLP gate_up (N=39936, K=6656) ===", flush=True)
    N_G, K_G = 39936, 6656
    qg = torch.randint(0, 255, (N_G, K_G // 2), device="cuda", dtype=torch.uint8)
    sg = torch.randint(0x28, 0x42, (N_G, K_G // 16), device="cuda", dtype=torch.uint8)
    pts_g = torch.tensor([0.05], device="cuda", dtype=torch.float32)
    pts_u = torch.tensor([0.05], device="cuda", dtype=torch.float32)
    gu_bytes = qg.numel() + sg.numel()
    res_gu = {}
    for M in (16, 32):
        x = torch.randn((M, K_G), device="cuda", dtype=torch.bfloat16)
        yf = torch.empty((M, N_G // 2), device="cuda", dtype=torch.bfloat16)
        yw = torch.empty((M, N_G // 2), device="cuda", dtype=torch.bfloat16)
        aq = torch.empty((M, K_G // 2), device="cuda", dtype=torch.uint8)
        asa = torch.empty((M, K_G // 16), device="cuda", dtype=torch.uint8)
        ag = torch.empty((M,), device="cuda", dtype=torch.float32)
        q_bk = triton.next_power_of_2(K_G)

        fn_fp16 = lambda: _draft_gate_up_f4_fp16[(triton.cdiv(M, 16) * triton.cdiv(N_G // 2, 64),)](
            x, qg, sg, pts_g, pts_u, yf, M, N_G, K_G, 16, 64, 256, num_warps=4, num_stages=3
        )
        us_fp16 = bench_us(fn_fp16, warmup=8, iters=40, flush_buf=flush_buf)
        res_gu[f"M{M}"] = {"f4_fp16_bm16_bn64": {"med_us": round(us_fp16, 1), "gb_s": round(gu_bytes / (us_fp16 * 1e-6) / 1e9, 1)}}
        print(f"  M{M} f4_fp16_bm16_bn64   : {us_fp16:6.1f} us  ({gu_bytes/(us_fp16*1e-6)/1e9:6.1f} GB/s)", flush=True)

        for bm, bn, bk, nw, st in [(16, 64, 256, 4, 2), (16, 64, 256, 4, 3), (16, 128, 256, 4, 2), (16, 128, 256, 4, 3), (16, 64, 512, 4, 1)]:
            lbl = f"w4a4_bm{bm}_bn{bn}_bk{bk}_w{nw}_s{st}"
            try:
                fn_w4 = lambda: (
                    _dyn_nvfp4_quant_row[(M,)](x, aq, asa, ag, K=K_G, BK=q_bk, num_warps=8),
                    _draft_gate_up_w4a4_dyn[(triton.cdiv(M, bm) * triton.cdiv(N_G // 2, bn),)](
                        aq, asa, ag, qg, sg, pts_g, pts_u, yw, M, N_G, K_G, bm, bn, bk, num_warps=nw, num_stages=st
                    ),
                )
                us_w4 = bench_us(fn_w4, warmup=8, iters=40, flush_buf=flush_buf)
            except Exception as e:
                print(f"  M{M} {lbl}: SKIP ({type(e).__name__}: {str(e)[:50]})", flush=True)
                continue
            c = cos_sim(yw, yf)
            sp = us_fp16 / us_w4
            res_gu[f"M{M}"][lbl] = {"med_us": round(us_w4, 1), "gb_s": round(gu_bytes / (us_w4 * 1e-6) / 1e9, 1), "speedup": round(sp, 3), "cos": round(c, 5)}
            print(f"  M{M} {lbl:26s}: {us_w4:6.1f} us  ({gu_bytes/(us_w4*1e-6)/1e9:6.1f} GB/s)  {sp:.3f}x  cos={c:.5f}", flush=True)
    results["draft_gate_up"] = res_gu

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
