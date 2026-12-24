#!/usr/bin/env python3
"""SM120 NVFP4 Triton & PCIe Gen5 Sparse Tile-DMA Benchmarks (RTX 5080 & RTX 5090).

Matches exact Glimmer 1.5 dimensions:
  - Attention: H_q=32, H_kv=2, D=128, G_SIZE=16, 13 global NoPE layers (3,7,...,51)
  - NVFP4 KV cache: 72 B/tok-head (64 B packed E2M1 nibbles + 8 B E4M3 K16 scales)
  - down_proj: K=12288 (96 tiles of BLOCK_K=128), N=4096 (72 MiB NVFP4 tile-major, 768 KiB/tile)

Benchmarks:
  1. TidalDecode & MOIRA/Quest NVFP4-KV decode inside CUDA Graph capture (M=16 & M=64).
  2. XAttention NVFP4-KV prefill (chunk=512 & 2048) INCLUDING real antidiagonal stride-8 scorer overhead.
  3. TEAL sparse-K-tile NVFP4 down_proj: on-VRAM GEMM + real 2-slot double-buffered PCIe DMA pipeline (24L).

Usage:
  python3 scripts/bench_frontier_kernels_sm120.py --out /workspace/run/frontier_kernels.json
  python3 scripts/bench_frontier_kernels_sm120.py --dry-run --out /tmp/fk_dry.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _e2m1_to_f32(nibble):
        # Exact E2M1 (FP4) decode in registers via branchless arithmetic:
        # 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
        sign = tl.where((nibble & 8) != 0, -1.0, 1.0)
        mag = nibble & 7
        val = tl.where(
            mag < 4,
            mag.to(tl.float32) * 0.5,
            tl.where(
                mag == 4,
                2.0,
                tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
            ),
        )
        return sign * val

    @triton.jit
    def _e4m3_to_f32(byte_val):
        # Exact FP8 E4M3FN decode (bias=7, 3 mantissa bits, no inf).
        s = tl.where((byte_val & 0x80) != 0, -1.0, 1.0)
        exp = ((byte_val >> 3) & 0x0F).to(tl.int32)
        mant = (byte_val & 0x07).to(tl.float32)
        is_sub = exp == 0
        sub_val = mant * (1.0 / 512.0)  # 2^-6 * (mant / 8)
        # Normal: (1 + mant/8) * 2^(exp - 7)
        bits = ((exp - 7 + 127) << 23).to(tl.uint32)
        pow2 = bits.to(tl.float32, bitcast=True)
        norm_val = (1.0 + mant * 0.125) * pow2
        return s * tl.where(is_sub, sub_val, norm_val)

    @triton.jit
    def _load_dequant_nvfp4_pair(
        C_ptr,
        S_ptr,
        offs_n,
        stride_cn,
        stride_sn,
        BLOCK_N: tl.constexpr,
        HALF_D: tl.constexpr,
        SCALE_D: tl.constexpr,
    ):
        offs_hd = tl.arange(0, HALF_D)
        offs_sc = offs_hd // 8  # 8 bytes = 16 elements per E4M3 scale
        packed = tl.load(C_ptr + offs_n[:, None] * stride_cn + offs_hd[None, :])
        scales = tl.load(S_ptr + offs_n[:, None] * stride_sn + offs_sc[None, :])
        sf = _e4m3_to_f32(scales)
        lo = (_e2m1_to_f32(packed & 0x0F) * sf).to(tl.bfloat16)
        hi = (_e2m1_to_f32((packed >> 4) & 0x0F) * sf).to(tl.bfloat16)
        return lo, hi

    @triton.jit
    def _moira_quest_score_kernel(
        Q_ptr,
        KMIN_ptr,
        KMAX_ptr,
        SCORE_ptr,
        n_blocks,
        stride_qh,
        stride_qm,
        stride_kh,
        stride_kb,
        stride_sh,
        G_SIZE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        h_kv = tl.program_id(1)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = offs_b < n_blocks
        offs_d = tl.arange(0, D)

        kmin = tl.load(
            KMIN_ptr + h_kv * stride_kh + offs_b[:, None] * stride_kb + offs_d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kmax = tl.load(
            KMAX_ptr + h_kv * stride_kh + offs_b[:, None] * stride_kb + offs_d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        best = tl.full([BLOCK_B], -float("inf"), dtype=tl.float32)
        # Representative anchor row (row 0 of speculative block; exact upper bound over all 16 Q heads).
        for g in range(G_SIZE):
            h_q = h_kv * G_SIZE + g
            q = tl.load(Q_ptr + h_q * stride_qh + offs_d).to(tl.float32)
            hi = tl.maximum(kmin * q[None, :], kmax * q[None, :])
            sc = tl.sum(hi, axis=1)
            best = tl.maximum(best, sc)

        tl.store(SCORE_ptr + h_kv * stride_sh + offs_b, best, mask=b_mask)

    @triton.jit
    def _nvfp4_sparse_decode_split_kernel(
        Q_even_ptr,
        Q_odd_ptr,
        KC_ptr,
        KS_ptr,
        VC_ptr,
        VS_ptr,
        BLK_IDX_ptr,
        PO_even_ptr,
        PO_odd_ptr,
        PL_ptr,
        PM_ptr,
        n_sel_blocks,
        stride_qh,
        stride_qm,
        stride_khc,
        stride_knc,
        stride_khs,
        stride_kns,
        stride_ih,
        stride_poh,
        stride_pos,
        stride_pom,
        stride_plh,
        stride_pls,
        sm_scale,
        G_SIZE: tl.constexpr,
        HALF_D: tl.constexpr,
        SCALE_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_ms = tl.program_id(0)
        h_kv = tl.program_id(1)
        split_id = pid_ms % NUM_SPLITS
        m_tile = pid_ms // NUM_SPLITS

        blocks_per_split = tl.cdiv(n_sel_blocks, NUM_SPLITS)
        b_start = split_id * blocks_per_split
        b_end = tl.minimum(b_start + blocks_per_split, n_sel_blocks)

        offs_hd = tl.arange(0, HALF_D)
        offs_n_loc = tl.arange(0, BLOCK_N)
        offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)

        kc_base = KC_ptr + h_kv * stride_khc
        ks_base = KS_ptr + h_kv * stride_khs
        vc_base = VC_ptr + h_kv * stride_khc
        vs_base = VS_ptr + h_kv * stride_khs
        idx_base = BLK_IDX_ptr + h_kv * stride_ih

        for g in range(G_SIZE):
            h_q = h_kv * G_SIZE + g
            q_e = tl.load(Q_even_ptr + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_hd[None, :])
            q_o = tl.load(Q_odd_ptr + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_hd[None, :])

            m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc_e = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)
            acc_o = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)

            for bi in range(b_start, b_end):
                blk = tl.load(idx_base + bi).to(tl.int32)
                offs_n = blk * BLOCK_N + offs_n_loc
                k_e, k_o = _load_dequant_nvfp4_pair(
                    kc_base, ks_base, offs_n, stride_knc, stride_kns, BLOCK_N, HALF_D, SCALE_D
                )
                qk = (tl.dot(q_e, tl.trans(k_e)) + tl.dot(q_o, tl.trans(k_o))).to(tl.float32) * sm_scale
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                p = tl.math.exp2((qk - m_ij[:, None]) * 1.44269504)
                alpha = tl.math.exp2((m_i - m_ij) * 1.44269504)
                v_e, v_o = _load_dequant_nvfp4_pair(
                    vc_base, vs_base, offs_n, stride_knc, stride_kns, BLOCK_N, HALF_D, SCALE_D
                )
                pb = p.to(tl.bfloat16)
                acc_e = acc_e * alpha[:, None] + tl.dot(pb, v_e)
                acc_o = acc_o * alpha[:, None] + tl.dot(pb, v_o)
                l_i = l_i * alpha + tl.sum(p, 1)
                m_i = m_ij

            po_off = h_q * stride_poh + split_id * stride_pos + offs_m[:, None] * stride_pom + offs_hd[None, :]
            tl.store(PO_even_ptr + po_off, acc_e)
            tl.store(PO_odd_ptr + po_off, acc_o)
            tl.store(PL_ptr + h_q * stride_plh + split_id * stride_pls + offs_m, l_i)
            tl.store(PM_ptr + h_q * stride_plh + split_id * stride_pls + offs_m, m_i)

    @triton.jit
    def _nvfp4_decode_merge_kernel(
        PO_even_ptr,
        PO_odd_ptr,
        PL_ptr,
        PM_ptr,
        O_even_ptr,
        O_odd_ptr,
        stride_poh,
        stride_pos,
        stride_pom,
        stride_plh,
        stride_pls,
        stride_oh,
        stride_om,
        HALF_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        m_tile = tl.program_id(0)
        h_q = tl.program_id(1)
        offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_hd = tl.arange(0, HALF_D)

        m_all = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_all = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_e = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)
        acc_o = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)

        for s in range(NUM_SPLITS):
            m_s = tl.load(PM_ptr + h_q * stride_plh + s * stride_pls + offs_m)
            l_s = tl.load(PL_ptr + h_q * stride_plh + s * stride_pls + offs_m)
            po_off = h_q * stride_poh + s * stride_pos + offs_m[:, None] * stride_pom + offs_hd[None, :]
            oe_s = tl.load(PO_even_ptr + po_off)
            oo_s = tl.load(PO_odd_ptr + po_off)
            m_new = tl.maximum(m_all, m_s)
            alpha = tl.math.exp2((m_all - m_new) * 1.44269504)
            beta = tl.math.exp2((m_s - m_new) * 1.44269504)
            acc_e = acc_e * alpha[:, None] + oe_s * beta[:, None]
            acc_o = acc_o * alpha[:, None] + oo_s * beta[:, None]
            l_all = l_all * alpha + l_s * beta
            m_all = m_new

        inv_l = 1.0 / tl.maximum(l_all[:, None], 1e-6)
        o_off = h_q * stride_oh + offs_m[:, None] * stride_om + offs_hd[None, :]
        tl.store(O_even_ptr + o_off, (acc_e * inv_l).to(tl.bfloat16))
        tl.store(O_odd_ptr + o_off, (acc_o * inv_l).to(tl.bfloat16))

    @triton.jit
    def _nvfp4_xattn_scorer_kernel(
        Q_even_ptr,
        Q_odd_ptr,
        KC_ptr,
        KS_ptr,
        SCORE_ptr,
        n_k_blocks,
        stride_qh,
        stride_qm,
        stride_khc,
        stride_knc,
        stride_khs,
        stride_kns,
        stride_sh,
        stride_sq,
        sm_scale,
        G_SIZE: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ANTI_STRIDE: tl.constexpr,
        N_ANTI: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_q = tl.program_id(1)
        h_kv = tl.program_id(2)

        offs_a = tl.arange(0, N_ANTI)
        q_rows = pid_q * BLOCK_N + offs_a * ANTI_STRIDE
        k_rows = pid_k * BLOCK_N + (BLOCK_N - 1 - offs_a * ANTI_STRIDE)
        offs_hd = tl.arange(0, HALF_D)
        offs_sc = offs_hd // 8

        packed = tl.load(KC_ptr + h_kv * stride_khc + k_rows[:, None] * stride_knc + offs_hd[None, :])
        scales = tl.load(KS_ptr + h_kv * stride_khs + k_rows[:, None] * stride_kns + offs_sc[None, :])
        sf = _e4m3_to_f32(scales)
        ke = _e2m1_to_f32(packed & 0x0F) * sf
        ko = _e2m1_to_f32((packed >> 4) & 0x0F) * sf

        total_sc = 0.0
        for g in range(G_SIZE):
            h_q = h_kv * G_SIZE + g
            qe = tl.load(Q_even_ptr + h_q * stride_qh + q_rows[:, None] * stride_qm + offs_hd[None, :]).to(tl.float32)
            qo = tl.load(Q_odd_ptr + h_q * stride_qh + q_rows[:, None] * stride_qm + offs_hd[None, :]).to(tl.float32)
            dots = (tl.sum(qe * ke + qo * ko, axis=1) * sm_scale)
            total_sc += tl.sum(tl.math.exp2(dots * 1.44269504), axis=0)

        tl.store(SCORE_ptr + h_kv * stride_sh + pid_q * stride_sq + pid_k, total_sc / G_SIZE)

    @triton.jit
    def _nvfp4_xattn_prefill_kernel(
        Q_even_ptr,
        Q_odd_ptr,
        KC_ptr,
        KS_ptr,
        VC_ptr,
        VS_ptr,
        IDX_ptr,
        O_even_ptr,
        O_odd_ptr,
        n_blocks_sel,
        stride_qh,
        stride_qm,
        stride_khc,
        stride_knc,
        stride_khs,
        stride_kns,
        stride_oh,
        stride_om,
        stride_ih,
        sm_scale,
        G_SIZE: tl.constexpr,
        HALF_D: tl.constexpr,
        SCALE_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_kv = pid_h // G_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_hd = tl.arange(0, HALF_D)
        q_e = tl.load(Q_even_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_hd[None, :])
        q_o = tl.load(Q_odd_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_hd[None, :])

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_e = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)
        acc_o = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)

        kc_base = KC_ptr + h_kv * stride_khc
        ks_base = KS_ptr + h_kv * stride_khs
        vc_base = VC_ptr + h_kv * stride_khc
        vs_base = VS_ptr + h_kv * stride_khs
        idx_base = IDX_ptr + h_kv * stride_ih
        offs_n_loc = tl.arange(0, BLOCK_N)

        for bi in range(n_blocks_sel):
            blk = tl.load(idx_base + bi).to(tl.int32)
            offs_n = blk * BLOCK_N + offs_n_loc
            k_e, k_o = _load_dequant_nvfp4_pair(
                kc_base, ks_base, offs_n, stride_knc, stride_kns, BLOCK_N, HALF_D, SCALE_D
            )
            qk = (tl.dot(q_e, tl.trans(k_e)) + tl.dot(q_o, tl.trans(k_o))).to(tl.float32) * sm_scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2((qk - m_ij[:, None]) * 1.44269504)
            alpha = tl.math.exp2((m_i - m_ij) * 1.44269504)
            v_e, v_o = _load_dequant_nvfp4_pair(
                vc_base, vs_base, offs_n, stride_knc, stride_kns, BLOCK_N, HALF_D, SCALE_D
            )
            pb = p.to(tl.bfloat16)
            acc_e = acc_e * alpha[:, None] + tl.dot(pb, v_e)
            acc_o = acc_o * alpha[:, None] + tl.dot(pb, v_o)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        inv_l = 1.0 / tl.maximum(l_i[:, None], 1e-6)
        o_off = pid_h * stride_oh + offs_m[:, None] * stride_om + offs_hd[None, :]
        tl.store(O_even_ptr + o_off, (acc_e * inv_l).to(tl.bfloat16))
        tl.store(O_odd_ptr + o_off, (acc_o * inv_l).to(tl.bfloat16))

    @triton.jit
    def _teal_sparse_ktile_nvfp4_gemm(
        X_even_ptr,
        X_odd_ptr,
        WC_ptr,
        WS_ptr,
        TILE_IDX_ptr,
        Y_ptr,
        n_active_tiles,
        M,
        N,
        stride_xm,
        stride_xt,
        stride_wt,
        stride_wn,
        stride_wst,
        stride_wsn,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HALF_KT: tl.constexpr,
    ):
        """Tile-major NVFP4 sparse-K-tile GEMM (down_proj: K=96*128, N=4096)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hk = tl.arange(0, HALF_KT)
        offs_sc = offs_hk // 8

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        m_mask = offs_m < M
        n_mask = offs_n < N

        for ti in range(n_active_tiles):
            t_id = tl.load(TILE_IDX_ptr + ti).to(tl.int32)
            xe = tl.load(X_even_ptr + offs_m[:, None] * stride_xm + t_id * stride_xt + offs_hk[None, :], mask=m_mask[:, None], other=0.0)
            xo = tl.load(X_odd_ptr + offs_m[:, None] * stride_xm + t_id * stride_xt + offs_hk[None, :], mask=m_mask[:, None], other=0.0)
            packed = tl.load(WC_ptr + t_id * stride_wt + offs_n[:, None] * stride_wn + offs_hk[None, :], mask=n_mask[:, None], other=0)
            scales = tl.load(WS_ptr + t_id * stride_wst + offs_n[:, None] * stride_wsn + offs_sc[None, :], mask=n_mask[:, None], other=0)
            sf = _e4m3_to_f32(scales)
            we = (_e2m1_to_f32(packed & 0x0F) * sf).to(tl.bfloat16)
            wo = (_e2m1_to_f32((packed >> 4) & 0x0F) * sf).to(tl.bfloat16)
            acc += tl.dot(xe, tl.trans(we)) + tl.dot(xo, tl.trans(wo))

        tl.store(Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def _time_cuda_graph(fn, warmup: int = 6, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e) / iters)


def _time_eager(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e) / iters)


def _bench_pcie_bw(device: torch.device) -> list[dict[str, Any]]:
    rows = []
    for mb in (64, 256):
        n = (mb * 1024 * 1024) // 4
        h = torch.empty(n, dtype=torch.float32, pin_memory=True)
        d = torch.empty(n, dtype=torch.float32, device=device)
        for _ in range(3):
            d.copy_(h, non_blocking=False)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 16 if mb == 64 else 8
        s.record()
        for _ in range(iters):
            d.copy_(h, non_blocking=False)
        e.record()
        torch.cuda.synchronize()
        gbps = (mb * 1024**2 * iters) / (s.elapsed_time(e) / 1000.0) / 1e9
        rows.append({"mib": mb, "h2d_gb_s": round(gbps, 2)})
        print(f"[pcie] {mb} MiB pinned H2D = {gbps:.2f} GB/s", flush=True)
        del h, d
    torch.cuda.empty_cache()
    return rows


def run_benchmark(out_path: Path) -> dict[str, Any]:
    assert HAS_TRITON and torch.cuda.is_available(), "Requires CUDA + Triton"
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    H_q, H_kv, D = 32, 2, 128
    HALF_D, SCALE_D = 64, 8
    G_SIZE = H_q // H_kv
    n_global = 13
    sm_scale = 1.0 / math.sqrt(D)
    BLOCK_N = 64

    out: dict[str, Any] = {
        "gpu": props.name,
        "vram_gib": round(vram_gib, 2),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "nvfp4_bytes_per_tok_head": 72,
        "pcie_h2d": _bench_pcie_bw(device),
        "bench1_nvfp4_tidal_moira_decode": [],
        "bench2_nvfp4_xattention_prefill": [],
        "bench3_teal_sparse_down_proj": [],
    }

    # --- Bench 1: NVFP4-KV TidalDecode & MOIRA CUDA-graph decode ---
    NUM_SPLITS = 8
    for kv_len in (131_072, 245_760, 491_520, 1_048_576):
        est_bytes = kv_len * H_kv * 72 * 2 + (kv_len // BLOCK_N) * H_kv * D * 4
        if est_bytes > vram_gib * 0.65 * 1024**3:
            continue
        n_blocks = kv_len // BLOCK_N
        kc = torch.randint(0, 255, (H_kv, kv_len, HALF_D), device=device, dtype=torch.uint8)
        ks = torch.full((H_kv, kv_len, SCALE_D), 0x38, device=device, dtype=torch.uint8)  # 1.0 in E4M3
        vc = torch.randint(0, 255, (H_kv, kv_len, HALF_D), device=device, dtype=torch.uint8)
        vs = torch.full((H_kv, kv_len, SCALE_D), 0x38, device=device, dtype=torch.uint8)
        kmin = torch.randn((H_kv, n_blocks, D), device=device, dtype=torch.bfloat16)
        kmax = kmin + 0.5
        block_scores = torch.empty((H_kv, n_blocks), device=device, dtype=torch.float32)

        for M_dec in (16, 64):
            BM = 16 if M_dec == 16 else 64
            qe = torch.randn((H_q, M_dec, HALF_D), device=device, dtype=torch.bfloat16)
            qo = torch.randn((H_q, M_dec, HALF_D), device=device, dtype=torch.bfloat16)
            q_full = torch.randn((H_q, M_dec, D), device=device, dtype=torch.bfloat16)
            oe = torch.empty_like(qe)
            oo = torch.empty_like(qo)
            poe = torch.empty((H_q, NUM_SPLITS, M_dec, HALF_D), device=device, dtype=torch.float32)
            poo = torch.empty((H_q, NUM_SPLITS, M_dec, HALF_D), device=device, dtype=torch.float32)
            pl = torch.empty((H_q, NUM_SPLITS, M_dec), device=device, dtype=torch.float32)
            pm = torch.empty((H_q, NUM_SPLITS, M_dec), device=device, dtype=torch.float32)

            # Dense NVFP4 baseline (all blocks sequential)
            all_idx = torch.arange(n_blocks, device=device, dtype=torch.int32).unsqueeze(0).expand(H_kv, -1).contiguous()

            def run_attn(idx_t, n_sel_b):
                _nvfp4_sparse_decode_split_kernel[((M_dec // BM) * NUM_SPLITS, H_kv)](
                    qe, qo, kc, ks, vc, vs, idx_t, poe, poo, pl, pm, n_sel_b,
                    qe.stride(0), qe.stride(1),
                    kc.stride(0), kc.stride(1),
                    ks.stride(0), ks.stride(1),
                    idx_t.stride(0),
                    poe.stride(0), poe.stride(1), poe.stride(2),
                    pl.stride(0), pl.stride(1),
                    sm_scale,
                    G_SIZE=G_SIZE, HALF_D=HALF_D, SCALE_D=SCALE_D,
                    BLOCK_M=BM, BLOCK_N=BLOCK_N, NUM_SPLITS=NUM_SPLITS,
                    num_warps=4, num_stages=2,
                )
                _nvfp4_decode_merge_kernel[(M_dec // BM, H_q)](
                    poe, poo, pl, pm, oe, oo,
                    poe.stride(0), poe.stride(1), poe.stride(2),
                    pl.stride(0), pl.stride(1),
                    oe.stride(0), oe.stride(1),
                    HALF_D=HALF_D, BLOCK_M=BM, NUM_SPLITS=NUM_SPLITS,
                    num_warps=4,
                )

            dense_ms = _time_cuda_graph(lambda: run_attn(all_idx, n_blocks), warmup=5, iters=25)
            for top_k in (2048, 4096, 8192):
                n_sel_b = max(1, top_k // BLOCK_N)
                sel_idx = torch.stack([torch.randperm(n_blocks, device=device, dtype=torch.int32)[:n_sel_b].sort().values for _ in range(H_kv)])

                def run_scorer():
                    _moira_quest_score_kernel[(triton.cdiv(n_blocks, 64), H_kv)](
                        q_full, kmin, kmax, block_scores, n_blocks,
                        q_full.stride(0), q_full.stride(1),
                        kmin.stride(0), kmin.stride(1),
                        block_scores.stride(0),
                        G_SIZE=G_SIZE, D=D, BLOCK_B=64, num_warps=4,
                    )
                    torch.topk(block_scores, n_sel_b, dim=-1)

                scorer_ms = _time_cuda_graph(run_scorer, warmup=5, iters=25)
                sparse_ms = _time_cuda_graph(lambda: run_attn(sel_idx, n_sel_b), warmup=5, iters=25)

                dense_13 = dense_ms * n_global
                tidal3_13 = 3 * dense_ms + 10 * sparse_ms
                tidal2_13 = 2 * dense_ms + 11 * sparse_ms
                moira_13 = n_global * (scorer_ms + sparse_ms)
                row = {
                    "kv_len": kv_len,
                    "M": M_dec,
                    "top_k": top_k,
                    "dense_ms": round(dense_ms, 4),
                    "sparse_ms": round(sparse_ms, 4),
                    "moira_scorer_topk_ms": round(scorer_ms, 4),
                    "dense_13L_ms": round(dense_13, 2),
                    "tidal_3L_13L_ms": round(tidal3_13, 2),
                    "tidal_3L_speedup": round(dense_13 / tidal3_13, 2),
                    "tidal_2L_13L_ms": round(tidal2_13, 2),
                    "tidal_2L_speedup": round(dense_13 / tidal2_13, 2),
                    "moira_full_13L_ms": round(moira_13, 2),
                    "moira_full_speedup": round(dense_13 / moira_13, 2),
                }
                out["bench1_nvfp4_tidal_moira_decode"].append(row)
                print(
                    f"[B1 NVFP4 dec] kv={kv_len:7d} M={M_dec:2d} k={top_k:4d} | "
                    f"dense13={dense_13:6.2f}ms tidal3L={tidal3_13:5.2f}ms ({dense_13/tidal3_13:.2f}x) "
                    f"moira={moira_13:5.2f}ms ({dense_13/moira_13:.2f}x) scorer={scorer_ms:.3f}ms",
                    flush=True,
                )
            del qe, qo, q_full, oe, oo, poe, poo, pl, pm, all_idx
        del kc, ks, vc, vs, kmin, kmax, block_scores
        torch.cuda.empty_cache()

    # --- Bench 2: NVFP4-KV XAttention Prefill (including real antidiagonal scorer) ---
    for ctx in (131_072, 245_760, 491_520):
        n_total_blocks = ctx // BLOCK_N
        kc = torch.randint(0, 255, (H_kv, ctx, HALF_D), device=device, dtype=torch.uint8)
        ks = torch.full((H_kv, ctx, SCALE_D), 0x38, device=device, dtype=torch.uint8)
        vc = torch.randint(0, 255, (H_kv, ctx, HALF_D), device=device, dtype=torch.uint8)
        vs = torch.full((H_kv, ctx, SCALE_D), 0x38, device=device, dtype=torch.uint8)
        for chunk in (512, 2048):
            qe = torch.randn((H_q, chunk, HALF_D), device=device, dtype=torch.bfloat16)
            qo = torch.randn((H_q, chunk, HALF_D), device=device, dtype=torch.bfloat16)
            oe = torch.empty_like(qe)
            oo = torch.empty_like(qo)
            n_q_blk = chunk // BLOCK_N
            scores_buf = torch.empty((H_kv, n_q_blk, n_total_blocks), device=device, dtype=torch.float32)

            def run_scorer():
                _nvfp4_xattn_scorer_kernel[(n_total_blocks, n_q_blk, H_kv)](
                    qe, qo, kc, ks, scores_buf, n_total_blocks,
                    qe.stride(0), qe.stride(1),
                    kc.stride(0), kc.stride(1),
                    ks.stride(0), ks.stride(1),
                    scores_buf.stride(0), scores_buf.stride(1),
                    sm_scale,
                    G_SIZE=G_SIZE, HALF_D=HALF_D, BLOCK_N=BLOCK_N, ANTI_STRIDE=8, N_ANTI=8,
                    num_warps=4,
                )

            scorer_ms = _time_eager(run_scorer, warmup=3, iters=10)
            dense_ms = None
            for sp in (0.0, 0.50, 0.75, 0.85):
                n_sel = max(1, int(round(n_total_blocks * (1.0 - sp))))
                idx = torch.stack([torch.randperm(n_total_blocks, device=device, dtype=torch.int32)[:n_sel].sort().values for _ in range(H_kv)])

                def run_pre():
                    _nvfp4_xattn_prefill_kernel[(chunk // 64, H_q)](
                        qe, qo, kc, ks, vc, vs, idx, oe, oo, n_sel,
                        qe.stride(0), qe.stride(1),
                        kc.stride(0), kc.stride(1),
                        ks.stride(0), ks.stride(1),
                        oe.stride(0), oe.stride(1),
                        idx.stride(0),
                        sm_scale,
                        G_SIZE=G_SIZE, HALF_D=HALF_D, SCALE_D=SCALE_D, BLOCK_M=64, BLOCK_N=BLOCK_N,
                        num_warps=4, num_stages=2,
                    )

                sdpa_ms = _time_eager(run_pre, warmup=3, iters=10)
                if dense_ms is None:
                    dense_ms = sdpa_ms
                eff_scorer = 0.0 if sp == 0.0 else scorer_ms
                tot_ms = sdpa_ms + eff_scorer
                n_chunks = ctx // chunk
                est_13_s = (tot_ms * 0.5 * n_chunks * n_global) / 1000.0
                row = {
                    "ctx": ctx,
                    "chunk": chunk,
                    "sparsity": sp,
                    "n_sel_blocks": n_sel,
                    "scorer_ms": round(eff_scorer, 3),
                    "sdpa_ms": round(sdpa_ms, 3),
                    "total_ms": round(tot_ms, 3),
                    "speedup_vs_dense": round(dense_ms / tot_ms, 2),
                    "proj_13L_cold_s": round(est_13_s, 2),
                }
                out["bench2_nvfp4_xattention_prefill"].append(row)
                print(
                    f"[B2 XAttn NVFP4] ctx={ctx:6d} ch={chunk:4d} sp={sp:.2f} | "
                    f"scorer={eff_scorer:5.2f}ms sdpa={sdpa_ms:6.2f}ms tot={tot_ms:6.2f}ms ({dense_ms/tot_ms:.2f}x) 13L={est_13_s:5.1f}s",
                    flush=True,
                )
            del qe, qo, oe, oo, scores_buf
        del kc, ks, vc, vs
        torch.cuda.empty_cache()

    # --- Bench 3: TEAL Sparse-K-Tile NVFP4 down_proj (VRAM + real 2-slot PCIe DMA pipeline) ---
    K_TILES = 96
    TILE_K = 128
    HALF_KT = 64
    N_OUT = 4096
    # Tile-major NVFP4 weights: 72 MiB codes+scales per layer (768 KiB per tile)
    wc_gpu = torch.randint(0, 255, (K_TILES, N_OUT, HALF_KT), device=device, dtype=torch.uint8)
    ws_gpu = torch.full((K_TILES, N_OUT, 8), 0x38, device=device, dtype=torch.uint8)
    # Pinned host weights for real PCIe Gen5 sparse tile-DMA
    wc_host = torch.randint(0, 255, (K_TILES, N_OUT, HALF_KT), dtype=torch.uint8, pin_memory=True)
    ws_host = torch.full((K_TILES, N_OUT, 8), 0x38, dtype=torch.uint8, pin_memory=True)
    # 2-slot staging ring on GPU
    ring_c = [torch.empty_like(wc_gpu) for _ in range(2)]
    ring_s = [torch.empty_like(ws_gpu) for _ in range(2)]
    dma_stream = torch.cuda.Stream(device=device)
    comp_stream = torch.cuda.current_stream(device=device)

    for M_d in (16, 64):
        BM = 16 if M_d == 16 else 64
        BN = 64
        xe = torch.randn((M_d, K_TILES, HALF_KT), device=device, dtype=torch.bfloat16)
        xo = torch.randn((M_d, K_TILES, HALF_KT), device=device, dtype=torch.bfloat16)
        y = torch.empty((M_d, N_OUT), device=device, dtype=torch.bfloat16)
        dense_vram_ms = None
        dense_dma_24l_ms = None
        for sp in (0.0, 0.30, 0.40, 0.50, 0.60):
            n_act = max(1, int(round(K_TILES * (1.0 - sp))))
            t_idx = torch.randperm(K_TILES, device=device, dtype=torch.int32)[:n_act].sort().values
            t_idx_cpu = t_idx.cpu().tolist()
            # Contiguous active-tile view for single-DMA-per-layer measurement (matches packed tile gather or scatter copy).
            act_c_host = wc_host[:n_act].contiguous()
            act_s_host = ws_host[:n_act].contiguous()

            def run_gemm(wc_buf, ws_buf):
                _teal_sparse_ktile_nvfp4_gemm[(N_OUT // BN, M_d // BM)](
                    xe, xo, wc_buf, ws_buf, t_idx, y, n_act, M_d, N_OUT,
                    xe.stride(0), xe.stride(1),
                    wc_buf.stride(0), wc_buf.stride(1),
                    ws_buf.stride(0), ws_buf.stride(1),
                    y.stride(0),
                    BLOCK_M=BM, BLOCK_N=BN, HALF_KT=HALF_KT,
                    num_warps=4, num_stages=2,
                )

            vram_ms = _time_cuda_graph(lambda: run_gemm(wc_gpu, ws_gpu), warmup=5, iters=25)
            if dense_vram_ms is None:
                dense_vram_ms = vram_ms

            # Real 24-layer double-buffered PCIe DMA pipeline (gather active tiles in 2-slot ring).
            def run_dma_24l():
                ev_dma = [torch.cuda.Event(), torch.cuda.Event()]
                ev_cmp = [torch.cuda.Event(), torch.cuda.Event()]
                # Prefetch layer 0
                with torch.cuda.stream(dma_stream):
                    dma_stream.wait_stream(comp_stream)
                    ring_c[0][:n_act].copy_(act_c_host, non_blocking=True)
                    ring_s[0][:n_act].copy_(act_s_host, non_blocking=True)
                    ev_dma[0].record(dma_stream)
                for li in range(24):
                    cur = li & 1
                    nxt = cur ^ 1
                    if li + 1 < 24:
                        with torch.cuda.stream(dma_stream):
                            if li >= 1:
                                dma_stream.wait_event(ev_cmp[nxt])
                            ring_c[nxt][:n_act].copy_(act_c_host, non_blocking=True)
                            ring_s[nxt][:n_act].copy_(act_s_host, non_blocking=True)
                            ev_dma[nxt].record(dma_stream)
                    comp_stream.wait_event(ev_dma[cur])
                    run_gemm(ring_c[cur], ring_s[cur])
                    ev_cmp[cur].record(comp_stream)
                comp_stream.synchronize()

            dma_24l_ms = _time_eager(run_dma_24l, warmup=2, iters=6)
            if dense_dma_24l_ms is None:
                dense_dma_24l_ms = dma_24l_ms

            row = {
                "M": M_d,
                "sparsity": sp,
                "active_tiles": n_act,
                "total_tiles": K_TILES,
                "active_mib_per_layer": round(n_act * 0.75, 2),
                "vram_gemm_ms": round(vram_ms, 4),
                "vram_speedup": round(dense_vram_ms / vram_ms, 2),
                "dma_24L_ms": round(dma_24l_ms, 2),
                "dma_24L_ms_per_layer": round(dma_24l_ms / 24.0, 3),
                "dma_speedup": round(dense_dma_24l_ms / dma_24l_ms, 2),
                "dma_24L_saved_ms": round(dense_dma_24l_ms - dma_24l_ms, 2),
            }
            out["bench3_teal_sparse_down_proj"].append(row)
            print(
                f"[B3 TEAL down_proj] M={M_d:2d} sp={sp:.2f} tiles={n_act:2d}/96 ({n_act*0.75:4.1f}MiB) | "
                f"vram={vram_ms:.3f}ms ({dense_vram_ms/vram_ms:.2f}x) | dma24L={dma_24l_ms:5.2f}ms ({dense_dma_24l_ms/dma_24l_ms:.2f}x, -{dense_dma_24l_ms - dma_24l_ms:5.2f}ms)",
                flush=True,
            )
            del act_c_host, act_s_host

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[bench_frontier_kernels_sm120] wrote {out_path}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dry_run": True, "has_triton": HAS_TRITON, "cuda_available": torch.cuda.is_available()}
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
        return 0
    run_benchmark(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
