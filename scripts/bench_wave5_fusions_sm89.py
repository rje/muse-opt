#!/usr/bin/env python3
"""Wave 5B (sm_89 / RTX 4090): Cold-L2 microbench for generalized decode fusions.

Tests against exact ExecuTorch sm_89 decode shapes from r2_on_decode.sqlite:
  - F1: Fused RMSNorm (+ optional residual add) + INT8 per-token activation quant
        (105 calls/step at M=16, K=6656; currently ~5.2us norm + 2.8us quant = 8.0us/call).
  - F1b: Tuned int8_act_quant for down_proj (K=19968, 52/step) & o_proj (K=4096, 52/step).
  - F3: Indexed-row q4_zpf16_a8 draft lm_head shortlist (M=15, K=6656, N_full=202048
        vs V_short in (65536, 98304, 123065); zero extra VRAM, reads shared lm_head).

Note: F2 (qko+v -> qkv_proj) is SKIPPED on sm_89 because r2_on_decode.sqlite confirms
int4 sm_86/sm_89 already runs fused qkv_proj (N=8704, g=(136,1,1), 52/step).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_INV_127 = tl.constexpr(torch.tensor(1 / 127, dtype=torch.float32).item())


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _stock_rmsnorm_kernel(
    X, R, W, H, Y, stride_x, eps, K: tl.constexpr, BK: tl.constexpr, HAS_RES: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    ss = tl.zeros((), tl.float32)
    for k0 in tl.static_range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        mask = k < K
        x = tl.load(X + row * stride_x + k, mask, 0).to(tl.float32)
        if HAS_RES:
            x = x + tl.load(R + row * stride_x + k, mask, 0).to(tl.float32)
            tl.store(H + row * K + k, x.to(tl.bfloat16), mask)
        ss += tl.sum(x * x, 0)
    rstd = tl.rsqrt(ss / K + eps)
    for k0 in tl.static_range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        mask = k < K
        if HAS_RES:
            x = tl.load(H + row * K + k, mask, 0).to(tl.float32)
        else:
            x = tl.load(X + row * stride_x + k, mask, 0).to(tl.float32)
        w = tl.load(W + k, mask, 0).to(tl.float32)
        tl.store(Y + row * K + k, (x * rstd * w).to(tl.bfloat16), mask)


@triton.jit
def _int8_act_quant_kernel(
    X, Q, S, GS, stride_x, cols, K: tl.constexpr, GROUP: tl.constexpr, BK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    x_row = X + row * stride_x
    amax = tl.zeros((), tl.float32)
    for k0 in tl.static_range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(x_row + k, k < K, 0).to(tl.float32)
        amax = _max_nan(amax, tl.reduce(tl.abs(x), 0, _max_nan))
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 2**-24).to(tl.float16)
    if part == 0:
        tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    for k0 in range(0, cols, BK):
        k = part * cols + k0 + tl.arange(0, BK)
        x = tl.load(x_row + k, k < K, 0).to(tl.float32)
        q = libdevice.rint(x * inv_scale)
        r = 2.0 * (x - q * scale)
        odd = libdevice.rint(0.5 * q) != 0.5 * q
        q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
        q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
        q = tl.where(q == q, q, 0.0)
        q = tl.clamp(q, -127.0, 127.0)
        tl.store(Q + row * K + k, q.to(tl.int8), k < K)
        g = (part * cols + k0) // GROUP + tl.arange(0, BK // GROUP)
        group_sum = tl.sum(tl.reshape(q.to(tl.int32), (BK // GROUP, GROUP)), 1)
        tl.store(GS + row * (K // GROUP) + g, group_sum, g < K // GROUP)


@triton.jit
def _fused_res_rmsnorm_int8_quant_1pass(
    X, R, W, H, Q, S, GS, eps,
    K: tl.constexpr, GROUP: tl.constexpr, BK: tl.constexpr, HAS_RES: tl.constexpr,
):
    """Single-pass register-resident RMSNorm (+ residual add) + exact INT8 act quant.
    BK must be >= K (e.g. BK=8192 for K=6656)."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    mask = k < K
    x = tl.load(X + row * K + k, mask, 0).to(tl.float32)
    if HAS_RES:
        res = tl.load(R + row * K + k, mask, 0).to(tl.float32)
        h = (x + res).to(tl.bfloat16)
        tl.store(H + row * K + k, h, mask)
        x = h.to(tl.float32)
    w = tl.load(W + k, mask, 0).to(tl.float32)
    ss = tl.sum(tl.where(mask, x * x, 0.0), 0)
    rstd = tl.rsqrt(ss / K + eps)
    # Match ExecuTorch _Norm output rounding to BF16 before act quant
    y = (x * rstd * w).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask, y, 0.0)
    amax = tl.reduce(tl.abs(y), 0, _max_nan)
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 2**-24).to(tl.float16)
    tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    q = libdevice.rint(y * inv_scale)
    r = 2.0 * (y - q * scale)
    odd = libdevice.rint(0.5 * q) != 0.5 * q
    q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
    q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
    q = tl.where(q == q, q, 0.0)
    q = tl.clamp(q, -127.0, 127.0)
    q = tl.where(mask, q, 0.0)
    tl.store(Q + row * K + k, q.to(tl.int8), mask)
    g = tl.arange(0, BK // GROUP)
    group_sum = tl.sum(tl.reshape(q.to(tl.int32), (BK // GROUP, GROUP)), 1)
    tl.store(GS + row * (K // GROUP) + g, group_sum, g < K // GROUP)


@triton.jit
def _nibble_halves(packed):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; and.b32 $0, $2, 0x0F0F0F0F; shr.u32 t, $2, 4; "
        "and.b32 $1, t, 0x0F0F0F0F; }",
        "=r,=r,r",
        [packed],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _q4_zpf16_lm_head_kernel(
    A, AS, AG, B, WS, WO, VOCAB_IDS, out, M,
    N_OUT: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
    INDEXED: tl.constexpr,
):
    """Exact q4_zpf16_a8 (gs=256) GEMM with optional row-index gather for F3 draft lm_head."""
    pid_n = tl.program_id(0)
    m = tl.arange(0, BLOCK_M)
    local_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = local_n < N_OUT
    if INDEXED:
        n = tl.load(VOCAB_IDS + local_n, n_mask, 0).to(tl.int64)
    else:
        n = local_n.to(tl.int64)
    m_mask = m < M
    G: tl.constexpr = K // 256
    half = tl.arange(0, 128)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(0, G, num_stages=PIPELINE_STAGES):
        k = block * 256 + half
        a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
        a_hi = tl.load(A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0)
        packed = tl.load(
            B + n[:, None] * (K // 2) + (block * 128 + half)[None, :],
            n_mask[:, None],
            0,
        )
        lo, hi = _nibble_halves(packed)
        dot = tl.dot(a_lo, tl.trans(lo), out_dtype=tl.int32)
        dot = tl.dot(a_hi, tl.trans(hi), dot, out_dtype=tl.int32)
        asum = tl.load(AG + m * G + block, m_mask, 0).to(tl.float32)
        scale = tl.load(WS + n * G + block, n_mask, 0).to(tl.float32)
        offset = tl.load(WO + n * G + block, n_mask, 0).to(tl.float32)
        exact = (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
        acc += (exact + asum[:, None] * offset[None, :]) * scale[None, :]
    a_scale = tl.load(AS + m, m_mask, 0).to(tl.float32)
    y = (acc * a_scale[:, None]).to(tl.bfloat16)
    tl.store(out + m[:, None] * N_OUT + local_n[None, :], y, m_mask[:, None] & n_mask[None, :])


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
    ap.add_argument("--out", default="bench_wave5_fusions_sm89.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"GPU: {prop.name} (SM {prop.major}.{prop.minor}, {prop.multi_processor_count} SMs)")
    flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    results = {"gpu": prop.name, "sms": prop.multi_processor_count, "f1": {}, "f1b": {}, "f3": {}}

    # ---------- F1: RMSNorm (+ residual add) + int8_act_quant (M=16, K=6656, 105x/step) ----------
    M, K, G = 16, 6656, 256
    eps = 1e-5
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    res = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    w = (1.0 + 0.1 * torch.randn((K,), dtype=torch.bfloat16, device=device))
    h_ref = torch.empty_like(x)
    y_ref = torch.empty_like(x)
    q_ref = torch.empty((M, K), dtype=torch.int8, device=device)
    s_ref = torch.empty((M,), dtype=torch.float16, device=device)
    gs_ref = torch.empty((M, K // G), dtype=torch.int32, device=device)

    def stock_f1(has_res: bool):
        def run():
            _stock_rmsnorm_kernel[(M,)](x, res, w, h_ref, y_ref, K, eps, K, 4096, has_res, num_warps=16)
            _int8_act_quant_kernel[(M, 2)](y_ref, q_ref, s_ref, gs_ref, K, 4096, K, G, 4096, num_warps=16)
        return run

    for has_res in (True, False):
        tag = "with_res" if has_res else "no_res"
        stock_f1(has_res)()
        q_ref_c, s_ref_c, gs_ref_c, h_ref_c = q_ref.clone(), s_ref.clone(), gs_ref.clone(), h_ref.clone()
        med, p10, p90 = bench_cold_l2(stock_f1(has_res), flush_buf)
        print(f"\n[F1 {tag}] stock (norm + int8_quant): med={med:.2f} us (p10={p10:.2f}, p90={p90:.2f})")
        results["f1"][f"stock_{tag}"] = {"med_us": round(med, 3), "p10_us": round(p10, 3), "p90_us": round(p90, 3)}

        for nw in (8, 16, 32):
            h_f = torch.empty_like(x)
            q_f = torch.empty((M, K), dtype=torch.int8, device=device)
            s_f = torch.empty((M,), dtype=torch.float16, device=device)
            gs_f = torch.empty((M, K // G), dtype=torch.int32, device=device)

            def run_fused(nw=nw, has_res=has_res):
                _fused_res_rmsnorm_int8_quant_1pass[(M,)](
                    x, res, w, h_f, q_f, s_f, gs_f, eps, K, G, 8192, has_res, num_warps=nw
                )

            run_fused()
            q_exact = float((q_f == q_ref_c).float().mean().item())
            q_max = int((q_f.to(torch.int32) - q_ref_c.to(torch.int32)).abs().max().item())
            s_exact = float((s_f == s_ref_c).float().mean().item())
            gs_max = int((gs_f - gs_ref_c).abs().max().item())
            h_exact = float((h_f == h_ref_c).float().mean().item()) if has_res else 1.0
            fmed, fp10, fp90 = bench_cold_l2(run_fused, flush_buf)
            saved = med - fmed
            print(
                f"  fused nw={nw:2d}: med={fmed:.2f} us (saved {saved:+.2f} us/call, "
                f"{saved*52:+.1f} us/52x) | q_exact={q_exact:.5f} q_max={q_max} s_exact={s_exact:.4f} gs_max={gs_max}"
            )
            results["f1"][f"fused_{tag}_nw{nw}"] = {
                "med_us": round(fmed, 3), "saved_us": round(saved, 3),
                "q_exact": q_exact, "q_max": q_max, "s_exact": s_exact, "gs_max": gs_max, "h_exact": h_exact,
            }

    # ---------- F1b: Tuned int8_act_quant for K=4096 (o_proj) & K=19968 (down_proj) ----------
    for label, kk, bk_list in [
        ("o_proj_k4096", 4096, [(1, 4096, 4), (1, 4096, 8), (1, 4096, 16)]),
        ("down_proj_k19968", 19968, [(5, 4096, 16), (5, 4096, 8), (3, 8192, 16), (3, 8192, 8), (1, 4096, 16)]),
    ]:
        xk = torch.randn((M, kk), dtype=torch.bfloat16, device=device)
        qk = torch.empty((M, kk), dtype=torch.int8, device=device)
        sk = torch.empty((M,), dtype=torch.float16, device=device)
        gsk = torch.empty((M, kk // G), dtype=torch.int32, device=device)
        print(f"\n[F1b {label}]")
        for parts, bk, nw in bk_list:
            cols = bk * triton.cdiv(triton.cdiv(kk, bk), parts)
            def run_q(parts=parts, cols=cols, bk=bk, nw=nw):
                _int8_act_quant_kernel[(M, parts)](xk, qk, sk, gsk, kk, cols, kk, G, bk, num_warps=nw)
            med, _, _ = bench_cold_l2(run_q, flush_buf)
            print(f"  parts={parts} bk={bk} nw={nw:2d}: med={med:.2f} us ({med*52:.1f} us/52x)")
            results["f1b"][f"{label}_p{parts}_bk{bk}_nw{nw}"] = round(med, 3)

    # ---------- F3: Indexed-row q4_zpf16_a8 draft lm_head (M=15, K=6656, N=202048) ----------
    M_d = 15
    N_FULL = 202048
    aq = torch.randint(-127, 127, (M_d, K), dtype=torch.int8, device=device)
    a_sc = torch.full((M_d,), 0.01, dtype=torch.float16, device=device)
    a_gs = aq.view(M_d, K // G, G).to(torch.int32).sum(dim=-1).contiguous()
    w_codes = torch.randint(0, 256, (N_FULL, K // 2), dtype=torch.uint8, device=device)
    w_sc = (torch.rand((N_FULL, K // G), dtype=torch.float32, device=device) * 0.02).to(torch.float16)
    w_off = (torch.full((N_FULL, K // G), -7.5, dtype=torch.float16, device=device))
    print(f"\n[F3 Draft lm_head q4_zpf16_a8, M={M_d}, K={K}, N_full={N_FULL}]")
    out_full = torch.empty((M_d, N_FULL), dtype=torch.bfloat16, device=device)
    for bn, nw, st in [(64, 4, 3), (128, 8, 3), (128, 4, 2)]:
        grid = (triton.cdiv(N_FULL, bn),)
        dummy_ids = torch.empty((1,), dtype=torch.int32, device=device)
        def run_full(grid=grid, bn=bn, nw=nw, st=st):
            _q4_zpf16_lm_head_kernel[grid](
                aq, a_sc, a_gs, w_codes, w_sc, w_off, dummy_ids, out_full, M_d, N_FULL, K, 16, bn, st, False,
                num_warps=nw,
            )
        med, _, _ = bench_cold_l2(run_full, flush_buf, warmup=5, iters=30)
        bw = (N_FULL * (K // 2 + 2 * (K // G) * 2)) / (med * 1e-6) / 1e9
        print(f"  FULL N={N_FULL:6d} bn={bn:3d} nw={nw} st={st}: med={med:7.1f} us ({bw:6.1f} GB/s)")
        results["f3"][f"full_bn{bn}_nw{nw}_st{st}"] = {"med_us": round(med, 2), "gb_s": round(bw, 1)}

    ref_full_out = out_full.clone()
    # Realistic spread of row indices across [0..N_FULL) (simulating ASCII-first sorted order)
    perm = torch.arange(N_FULL, device=device, dtype=torch.int32)
    stride_ids = torch.sort(torch.randperm(N_FULL, device=device)[:123065])[0].to(torch.int32)
    for v_short in (65536, 98304, 123065):
        v_ids = stride_ids[:v_short].contiguous()
        # Evenly spread across full vocab to avoid cache-friendly contiguous-only bias
        v_ids = torch.sort(torch.randperm(N_FULL, device=device)[:v_short])[0].to(torch.int32).contiguous()
        out_s = torch.empty((M_d, v_short), dtype=torch.bfloat16, device=device)
        for bn, nw, st in [(64, 4, 3), (128, 8, 3)]:
            grid = (triton.cdiv(v_short, bn),)
            def run_idx(grid=grid, bn=bn, nw=nw, st=st, v_ids=v_ids, out_s=out_s, v_short=v_short):
                _q4_zpf16_lm_head_kernel[grid](
                    aq, a_sc, a_gs, w_codes, w_sc, w_off, v_ids, out_s, M_d, v_short, K, 16, bn, st, True,
                    num_warps=nw,
                )
            run_idx()
            exact = float((out_s == ref_full_out[:, v_ids.long()]).float().mean().item())
            med, _, _ = bench_cold_l2(run_idx, flush_buf, warmup=5, iters=30)
            bw = (v_short * (K // 2 + 2 * (K // G) * 2)) / (med * 1e-6) / 1e9
            print(f"  IDX  V={v_short:6d} bn={bn:3d} nw={nw} st={st}: med={med:7.1f} us ({bw:6.1f} GB/s) exact={exact:.6f}")
            results["f3"][f"idx_{v_short}_bn{bn}_nw{nw}_st{st}"] = {
                "med_us": round(med, 2), "gb_s": round(bw, 1), "exact": exact,
            }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
