#!/usr/bin/env python3
"""Wave 5B (sm_120 / RTX 5090): Cold-L2 microbench for generalized decode fusions.

Tests exact ExecuTorch sm_120 decode shapes from d1_sm120_decode.sqlite:
  - F1: Single-pass RMSNorm (+ residual add) vs Inductor 7.4us (50/s on qkv_proj)
        AND Fused RMSNorm (+ residual add) + NVFP4 _fused_activation (52/s on gate_up_proj).
  - F2: Fuse qko_proj (N=8448) + v_proj (N=256) -> qkv_proj (N=8704) with native
        Blackwell cvt.rn.f16x2.e2m1x2 (currently 1409 + 48 + 228 + 41 = 1727 us/step!).
  - F2b: Eliminate _reduce_partials (currently 180 us/step): compare sk>1 + reduce vs
        sk>1 atomicAdd vs sk=1 larger grid/smaller BN on qkv (N=8704,K=6656) & o_proj (N=6656,K=4096).
  - F3: Indexed-row NVFP4 draft lm_head shortlist (M=15, K=6656, N_full=202048 vs
        V_short in (65536, 98304, 123065), zero extra VRAM, native cvt.rn.f16x2.e2m1x2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

_SIXTH = tl.constexpr(0.1666666716337204)


@triton.jit
def _cvt_e4m3_nonneg(x):
    return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _e4m3_to_f32_native(code):
    return code.to(tl.float8e4nv, bitcast=True).to(tl.float32)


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
def _cvt_e2m1_pair_to_bf16(packed, scale_bf16):
    """Blackwell native cvt.rn.f16x2.e2m1x2 -> scale in BF16 -> (lo, hi) BF16."""
    p = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,r",
        args=[packed.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (p & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * scale_bf16
    hi = (p >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * scale_bf16
    return lo, hi


@triton.jit
def _res_rmsnorm_1pass(
    X, R, W, H, Y, eps, K: tl.constexpr, BK: tl.constexpr, HAS_RES: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    mask = k < K
    x = tl.load(X + row * K + k, mask, 0).to(tl.float32)
    if HAS_RES:
        h = (x + tl.load(R + row * K + k, mask, 0).to(tl.float32)).to(tl.bfloat16)
        tl.store(H + row * K + k, h, mask)
        x = h.to(tl.float32)
    w = tl.load(W + k, mask, 0).to(tl.float32)
    ss = tl.sum(tl.where(mask, x * x, 0.0), 0)
    rstd = tl.rsqrt(ss / K + eps)
    tl.store(Y + row * K + k, (x * rstd * w).to(tl.bfloat16), mask)


@triton.jit
def _fused_activation_stock(X, Q, S, G, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    x = tl.where(x == x, x, 0.0)
    bmax = tl.max(tl.abs(x), 1)
    amax = tl.minimum(tl.max(bmax, 0), 3.4028234663852886e38)
    gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
    raw = tl.minimum(tl.maximum((bmax * _SIXTH) * gs, 0.0), 448.0)
    sf = _cvt_e4m3_nonneg(raw)
    sff = _e4m3_to_f32_native(sf)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, None] != 0, x * tl.div_rn(gs, safe)[:, None], 0.0)
    packed = _e2m1_round_native(v)
    tl.store(Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :], packed, group[:, None] < K // 16)
    tl.store(S + row * (K // 16) + group, sf, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


@triton.jit
def _fused_res_rmsnorm_nvfp4_quant(
    X, R, W, H, Q, S, G, eps, K: tl.constexpr, BK: tl.constexpr, HAS_RES: tl.constexpr
):
    """Single-pass register-resident RMSNorm (+ residual add) + native NVFP4 act quant."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    if HAS_RES:
        h = (x + tl.load(R + row * K + idx, mask, 0).to(tl.float32)).to(tl.bfloat16)
        tl.store(H + row * K + idx, h, mask)
        x = h.to(tl.float32)
    w = tl.load(W + idx, mask, 0).to(tl.float32)
    ss = tl.sum(tl.where(mask, x * x, 0.0))
    rstd = tl.rsqrt(ss / K + eps)
    y = (x * rstd * w).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask & (y == y), y, 0.0)
    bmax = tl.max(tl.abs(y), 1)
    amax = tl.minimum(tl.max(bmax, 0), 3.4028234663852886e38)
    gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
    raw = tl.minimum(tl.maximum((bmax * _SIXTH) * gs, 0.0), 448.0)
    sf = _cvt_e4m3_nonneg(raw)
    sff = _e4m3_to_f32_native(sf)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, None] != 0, y * tl.div_rn(gs, safe)[:, None], 0.0)
    packed = _e2m1_round_native(v)
    tl.store(Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :], packed, group[:, None] < K // 16)
    tl.store(S + row * (K // 16) + group, sf, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


@triton.jit
def _nvfp4_w4a16_native_kernel(
    X, Q, S, PTS, VOCAB_IDS, Y, M,
    N_OUT: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    INDEXED: tl.constexpr,
    ATOMIC: tl.constexpr,
    ROW_PTS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    sp = tl.program_id(1)
    m = tl.arange(0, BM).to(tl.int64)
    local_n = pid_n * BN + tl.arange(0, BN)
    n_mask = local_n < N_OUT
    if INDEXED:
        n = tl.load(VOCAB_IDS + local_n, n_mask, 0).to(tl.int64)
    else:
        n = local_n.to(tl.int64)
    m_mask = m < M
    if ROW_PTS:
        pts = tl.load(PTS + n, n_mask, 0.0)[:, None]
    else:
        pts = tl.load(PTS)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K) * BK
    k_start = sp * chunk
    k_end = tl.minimum(K, k_start + chunk)
    acc = tl.zeros((BM, BN), tl.float32)
    K_half: tl.constexpr = K // 2
    K_grp: tl.constexpr = K // 16
    for k0 in range(k_start, k_end, BK):
        kk = k0 + tl.arange(0, BK)
        pair = k0 // 2 + tl.arange(0, BK // 2)
        grp = k0 // 16 + tl.arange(0, BK // 2) // 8
        a = tl.load(X + m[:, None] * K + kk[None, :], m_mask[:, None] & (kk[None, :] < K), 0)
        q = tl.load(Q + n[:, None] * K_half + pair[None, :], n_mask[:, None] & (pair[None, :] < K_half), 0)
        bs = tl.load(S + n[:, None] * K_grp + grp[None, :], n_mask[:, None] & (grp[None, :] < K_grp), 0)
        sf = (_e4m3_to_f32_native(bs) * pts).to(tl.bfloat16)
        lo, hi = _cvt_e2m1_pair_to_bf16(q, sf)
        b = tl.reshape(tl.join(lo, hi), (BN, BK))
        acc = tl.dot(a, tl.trans(b), acc)
    out_mask = m_mask[:, None] & n_mask[None, :]
    if SPLIT_K == 1:
        tl.store(Y + m[:, None] * N_OUT + local_n[None, :], acc.to(tl.bfloat16), out_mask)
    elif ATOMIC:
        tl.atomic_add(Y + m[:, None] * N_OUT + local_n[None, :], acc, out_mask)
    else:
        plane = tl.cast(M, tl.int64) * N_OUT
        tl.store(Y + sp.to(tl.int64) * plane + m[:, None] * N_OUT + local_n[None, :], acc, out_mask)


@triton.jit
def _reduce_partials(P, Y, M, N: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.cast(M, tl.int64) * N
    mask = idx < plane
    acc = tl.zeros((BLOCK,), tl.float32)
    for sp in tl.static_range(SPLIT_K):
        acc += tl.load(P + sp * plane + idx, mask, 0.0)
    tl.store(Y + idx, acc.to(tl.bfloat16), mask)


def bench_cold_l2(fn, flush_buf, warmup=10, iters=60):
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
    return times[len(times) // 2], times[int(len(times) * 0.1)], times[int(len(times) * 0.9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_wave5_fusions_sm120.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"GPU: {prop.name} (SM {prop.major}.{prop.minor}, {prop.multi_processor_count} SMs)")
    flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    results = {"gpu": prop.name, "sms": prop.multi_processor_count, "f1": {}, "f2": {}, "f2b": {}, "f3": {}}
    M, K = 16, 6656
    eps = 1e-5
    torch.manual_seed(0)

    # ---------- F1: Single-pass RMSNorm + fused RMSNorm+NVFP4 act quant ----------
    x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    res = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    w = (1.0 + 0.1 * torch.randn((K,), dtype=torch.bfloat16, device=device))
    h_buf = torch.empty_like(x)
    y_buf = torch.empty_like(x)
    q_buf = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
    s_buf = torch.empty((M, K // 16), dtype=torch.uint8, device=device)
    g_buf = torch.empty((M,), dtype=torch.float32, device=device)

    print("\n[F1a: Standalone 1-pass RMSNorm+res (replaces Inductor 7.4us on qkv_proj, 50x/step)]")
    for nw in (8, 16, 32):
        def run_rn(nw=nw):
            _res_rmsnorm_1pass[(M,)](x, res, w, h_buf, y_buf, eps, K, 8192, True, num_warps=nw)
        med, _, _ = bench_cold_l2(run_rn, flush_buf)
        print(f"  1pass res+rmsnorm nw={nw:2d}: med={med:.2f} us ({med*50:.1f} us/50x)")
        results["f1"][f"rmsnorm_1pass_nw{nw}"] = round(med, 3)

    print("\n[F1b: Fused RMSNorm+res+NVFP4 act quant vs separate (52x/step)]")
    def run_sep():
        _res_rmsnorm_1pass[(M,)](x, res, w, h_buf, y_buf, eps, K, 8192, True, num_warps=16)
        _fused_activation_stock[(M,)](y_buf, q_buf, s_buf, g_buf, K, 8192, num_warps=8)
    run_sep()
    q_ref, s_ref, g_ref = q_buf.clone(), s_buf.clone(), g_buf.clone()
    sep_med, _, _ = bench_cold_l2(run_sep, flush_buf)
    print(f"  separate (1pass norm + _fused_activation): med={sep_med:.2f} us ({sep_med*52:.1f} us/52x)")
    results["f1"]["sep_norm_nvfp4"] = round(sep_med, 3)

    for nw in (4, 8, 16):
        q_f = torch.empty_like(q_buf)
        s_f = torch.empty_like(s_buf)
        g_f = torch.empty_like(g_buf)
        def run_f(nw=nw):
            _fused_res_rmsnorm_nvfp4_quant[(M,)](x, res, w, h_buf, q_f, s_f, g_f, eps, K, 8192, True, num_warps=nw)
        run_f()
        qe = float((q_f == q_ref).float().mean().item())
        se = float((s_f == s_ref).float().mean().item())
        gd = float((g_f - g_ref).abs().max().item())
        med, _, _ = bench_cold_l2(run_f, flush_buf)
        print(f"  fused nw={nw:2d}: med={med:.2f} us (saved {sep_med-med:+.2f} us/call, {(sep_med-med)*52:+.1f} us/52x) q_eq={qe:.5f} s_eq={se:.5f} g_max={gd:.2e}")
        results["f1"][f"fused_norm_nvfp4_nw{nw}"] = {"med_us": round(med, 3), "q_eq": qe, "s_eq": se, "g_max": gd}

    # ---------- F2: qko (N=8448) + v (N=256) vs fused qkv (N=8704) + F2b reduce elimination ----------
    N_QKO, N_V, N_QKV = 8448, 256, 8704
    q_w = torch.randint(0, 256, (N_QKV, K // 2), dtype=torch.uint8, device=device)
    s_w = torch.randint(0x20, 0x48, (N_QKV, K // 16), dtype=torch.uint8, device=device)
    pts_1 = torch.tensor([0.05], dtype=torch.float32, device=device)
    dummy_ids = torch.empty((1,), dtype=torch.int32, device=device)
    p_qko = torch.empty((2, M, N_QKO), dtype=torch.float32, device=device)
    y_qko = torch.empty((M, N_QKO), dtype=torch.bfloat16, device=device)
    p_v = torch.empty((8, M, N_V), dtype=torch.float32, device=device)
    y_v = torch.empty((M, N_V), dtype=torch.bfloat16, device=device)

    def run_qko_v_stock():
        _nvfp4_w4a16_native_kernel[(triton.cdiv(N_QKO, 64), 2)](
            x, q_w[:N_QKO], s_w[:N_QKO], pts_1, dummy_ids, p_qko, M, N_QKO, K, 16, 64, 256, 2, False, False, False,
            num_warps=4, num_stages=2,
        )
        _reduce_partials[(triton.cdiv(M * N_QKO, 256),)](p_qko, y_qko, M, N_QKO, 2, 256, num_warps=4)
        _nvfp4_w4a16_native_kernel[(triton.cdiv(N_V, 32), 8)](
            x, q_w[N_QKO:], s_w[N_QKO:], pts_1, dummy_ids, p_v, M, N_V, K, 16, 32, 256, 8, False, False, False,
            num_warps=4, num_stages=2,
        )
        _reduce_partials[(triton.cdiv(M * N_V, 256),)](p_v, y_v, M, N_V, 8, 256, num_warps=4)

    qko_v_med, _, _ = bench_cold_l2(run_qko_v_stock, flush_buf)
    print(f"\n[F2: qko(8448,sk2)+v(256,sk8)+2x_reduce vs fused qkv(8704)] (52x/step)")
    print(f"  stock sep (qko+v+2*reduce): med={qko_v_med:.2f} us ({qko_v_med*52:.1f} us/52x)")
    results["f2"]["stock_sep"] = round(qko_v_med, 3)

    for bn, bk, sk, nw, st, atomic in [
        (64, 256, 2, 4, 2, False),
        (64, 256, 2, 4, 2, True),
        (64, 256, 1, 4, 3, False),
        (32, 256, 1, 4, 3, False),
        (32, 128, 2, 4, 3, True),
        (64, 128, 2, 4, 3, False),
    ]:
        p_qkv = torch.zeros((sk, M, N_QKV), dtype=torch.float32, device=device) if (sk > 1 and not atomic) else torch.zeros((M, N_QKV), dtype=torch.float32, device=device)
        y_qkv = torch.empty((M, N_QKV), dtype=torch.bfloat16, device=device)
        def run_qkv(bn=bn, bk=bk, sk=sk, nw=nw, st=st, atomic=atomic, p_qkv=p_qkv, y_qkv=y_qkv):
            if sk == 1:
                _nvfp4_w4a16_native_kernel[(triton.cdiv(N_QKV, bn), 1)](
                    x, q_w, s_w, pts_1, dummy_ids, y_qkv, M, N_QKV, K, 16, bn, bk, 1, False, False, False,
                    num_warps=nw, num_stages=st,
                )
            elif atomic:
                p_qkv.zero_()
                _nvfp4_w4a16_native_kernel[(triton.cdiv(N_QKV, bn), sk)](
                    x, q_w, s_w, pts_1, dummy_ids, p_qkv, M, N_QKV, K, 16, bn, bk, sk, False, True, False,
                    num_warps=nw, num_stages=st,
                )
                y_qkv.copy_(p_qkv)
            else:
                _nvfp4_w4a16_native_kernel[(triton.cdiv(N_QKV, bn), sk)](
                    x, q_w, s_w, pts_1, dummy_ids, p_qkv, M, N_QKV, K, 16, bn, bk, sk, False, False, False,
                    num_warps=nw, num_stages=st,
                )
                _reduce_partials[(triton.cdiv(M * N_QKV, 256),)](p_qkv, y_qkv, M, N_QKV, sk, 256, num_warps=4)
        med, _, _ = bench_cold_l2(run_qkv, flush_buf)
        saved = qko_v_med - med
        mode = "atom" if atomic else f"red "
        print(f"  qkv bn={bn:2d} bk={bk:3d} sk={sk} {mode} nw={nw} st={st}: med={med:.2f} us (saved {saved:+.2f} us/call, {saved*52:+.1f} us/52x)")
        results["f2"][f"qkv_bn{bn}_bk{bk}_sk{sk}_{mode.strip()}_st{st}"] = {"med_us": round(med, 3), "saved_52x_us": round(saved * 52, 1)}

    # ---------- F2b: o_proj (N=6656, K=4096, 52x/step) ----------
    N_O, K_O = 6656, 4096
    xo = torch.randn((M, K_O), dtype=torch.bfloat16, device=device)
    qo = torch.randint(0, 256, (N_O, K_O // 2), dtype=torch.uint8, device=device)
    so = torch.randint(0x20, 0x48, (N_O, K_O // 16), dtype=torch.uint8, device=device)
    print(f"\n[F2b: o_proj N={N_O} K={K_O} (52x/step)]")
    for bn, bk, sk, st in [(64, 256, 4, 2), (64, 256, 2, 2), (64, 256, 1, 3), (32, 256, 1, 3)]:
        p_o = torch.empty((sk, M, N_O), dtype=torch.float32, device=device)
        y_o = torch.empty((M, N_O), dtype=torch.bfloat16, device=device)
        def run_o(bn=bn, bk=bk, sk=sk, st=st, p_o=p_o, y_o=y_o):
            if sk == 1:
                _nvfp4_w4a16_native_kernel[(triton.cdiv(N_O, bn), 1)](
                    xo, qo, so, pts_1, dummy_ids, y_o, M, N_O, K_O, 16, bn, bk, 1, False, False, False,
                    num_warps=4, num_stages=st,
                )
            else:
                _nvfp4_w4a16_native_kernel[(triton.cdiv(N_O, bn), sk)](
                    xo, qo, so, pts_1, dummy_ids, p_o, M, N_O, K_O, 16, bn, bk, sk, False, False, False,
                    num_warps=4, num_stages=st,
                )
                _reduce_partials[(triton.cdiv(M * N_O, 256),)](p_o, y_o, M, N_O, sk, 256, num_warps=4)
        med, _, _ = bench_cold_l2(run_o, flush_buf)
        print(f"  o_proj bn={bn:2d} bk={bk:3d} sk={sk} st={st}: med={med:.2f} us ({med*52:.1f} us/52x)")
        results["f2b"][f"o_bn{bn}_bk{bk}_sk{sk}_st{st}"] = round(med, 3)

    # ---------- F3: Indexed-row NVFP4 draft lm_head (M=15, K=6656, N=202048) ----------
    M_d, N_FULL = 15, 202048
    xd = torch.randn((M_d, K), dtype=torch.bfloat16, device=device)
    ql = torch.randint(0, 256, (N_FULL, K // 2), dtype=torch.uint8, device=device)
    sl = torch.randint(0x20, 0x48, (N_FULL, K // 16), dtype=torch.uint8, device=device)
    out_full = torch.empty((M_d, N_FULL), dtype=torch.bfloat16, device=device)
    print(f"\n[F3: Draft lm_head NVFP4 native cvt, M={M_d}, K={K}, N_full={N_FULL}]")
    for bn, bk, st in [(32, 256, 3), (64, 256, 3), (64, 128, 3)]:
        def run_fl(bn=bn, bk=bk, st=st):
            _nvfp4_w4a16_native_kernel[(triton.cdiv(N_FULL, bn), 1)](
                xd, ql, sl, pts_1, dummy_ids, out_full, M_d, N_FULL, K, 16, bn, bk, 1, False, False, False,
                num_warps=4, num_stages=st,
            )
        med, _, _ = bench_cold_l2(run_fl, flush_buf, warmup=5, iters=30)
        bw = (N_FULL * (K // 2 + K // 16)) / (med * 1e-6) / 1e9
        print(f"  FULL N={N_FULL:6d} bn={bn:2d} bk={bk:3d}: med={med:7.1f} us ({bw:6.1f} GB/s)")
        results["f3"][f"full_bn{bn}_bk{bk}"] = {"med_us": round(med, 2), "gb_s": round(bw, 1)}

    ref_full = out_full.clone()
    for v_short in (65536, 98304, 123065):
        v_ids = torch.sort(torch.randperm(N_FULL, device=device)[:v_short])[0].to(torch.int32).contiguous()
        out_s = torch.empty((M_d, v_short), dtype=torch.bfloat16, device=device)
        for bn, bk, st in [(32, 256, 3), (64, 256, 3)]:
            def run_il(bn=bn, bk=bk, st=st, v_ids=v_ids, out_s=out_s, v_short=v_short):
                _nvfp4_w4a16_native_kernel[(triton.cdiv(v_short, bn), 1)](
                    xd, ql, sl, pts_1, v_ids, out_s, M_d, v_short, K, 16, bn, bk, 1, True, False, False,
                    num_warps=4, num_stages=st,
                )
            run_il()
            exact = float((out_s == ref_full[:, v_ids.long()]).float().mean().item())
            med, _, _ = bench_cold_l2(run_il, flush_buf, warmup=5, iters=30)
            bw = (v_short * (K // 2 + K // 16)) / (med * 1e-6) / 1e9
            print(f"  IDX  V={v_short:6d} bn={bn:2d} bk={bk:3d}: med={med:7.1f} us ({bw:6.1f} GB/s) exact={exact:.6f}")
            results["f3"][f"idx_{v_short}_bn{bn}_bk{bk}"] = {"med_us": round(med, 2), "gb_s": round(bw, 1), "exact": exact}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
