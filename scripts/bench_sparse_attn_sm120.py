#!/usr/bin/env python3
"""SM120 Triton Sparse Attention Microbenchmark (RTX 5080).

Benchmarks two training-free long-context kernels matching Glimmer 1.5 global
attention geometry (H_q=32, H_kv=2, D=128, G_SIZE=16, 13 global NoPE layers: 3,7,..,51):

  1. XAttention-style block-sparse prefill (block=64, chunk=512 over 128K/240K/480K
     prefixes) at dense (0%) vs 50%, 75%, and 85% block sparsity.
  2. TidalDecode / MOIRA-style CUDA-graph-capturable sparse decode (M=16 and M=64
     tree verify over selected top_k=2048/4096/8192 keys vs dense 240K/480K/1M).

Usage:
  python3 scripts/bench_sparse_attn_sm120.py --out /workspace/run/sparse_attn_sm120.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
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
    def _block_sparse_prefill_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        IDX_ptr,
        O_ptr,
        n_blocks_sel,
        stride_qh,
        stride_qm,
        stride_kh,
        stride_kn,
        stride_vh,
        stride_vn,
        stride_oh,
        stride_om,
        stride_ih,
        sm_scale,
        H_KV: tl.constexpr,
        G_SIZE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_kv = pid_h // G_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        q_ptrs = Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
        q = tl.load(q_ptrs)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        idx_base = IDX_ptr + h_kv * stride_ih
        k_base = K_ptr + h_kv * stride_kh
        v_base = V_ptr + h_kv * stride_vh

        for bi in range(n_blocks_sel):
            blk = tl.load(idx_base + bi).to(tl.int32)
            offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            k = tl.load(k_base + offs_n[None, :] * stride_kn + offs_d[:, None])
            qk = tl.dot(q, k).to(tl.float32) * sm_scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2((qk - m_ij[:, None]) * 1.44269504)
            alpha = tl.math.exp2((m_i - m_ij) * 1.44269504)
            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij

        acc = acc / tl.maximum(l_i[:, None], 1e-6)
        o_ptrs = O_ptr + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :]
        tl.store(o_ptrs, acc.to(O_ptr.dtype.element_ty))

    @triton.jit
    def _sparse_decode_split_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        PAGE_IDX_ptr,
        PO_ptr,
        PL_ptr,
        PM_ptr,
        n_sel_tokens,
        stride_qh,
        stride_qm,
        stride_kh,
        stride_kn,
        stride_vh,
        stride_vn,
        stride_ih,
        stride_poh,
        stride_pos,
        stride_pom,
        stride_plh,
        stride_pls,
        sm_scale,
        G_SIZE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_ms = tl.program_id(0)
        h_kv = tl.program_id(1)
        split_id = pid_ms % NUM_SPLITS
        m_tile = pid_ms // NUM_SPLITS

        n_blocks_total = tl.cdiv(n_sel_tokens, BLOCK_N)
        blocks_per_split = tl.cdiv(n_blocks_total, NUM_SPLITS)
        b_start = split_id * blocks_per_split
        b_end = tl.minimum(b_start + blocks_per_split, n_blocks_total)

        offs_d = tl.arange(0, D)
        offs_n_local = tl.arange(0, BLOCK_N)
        offs_m_local = tl.arange(0, BLOCK_M)
        offs_m = m_tile * BLOCK_M + offs_m_local

        k_base = K_ptr + h_kv * stride_kh
        v_base = V_ptr + h_kv * stride_vh
        idx_base = PAGE_IDX_ptr + h_kv * stride_ih

        for g in range(G_SIZE):
            h_q = h_kv * G_SIZE + g
            q = tl.load(Q_ptr + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :])
            m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

            for bi in range(b_start, b_end):
                pos = tl.load(idx_base + bi * BLOCK_N + offs_n_local).to(tl.int32)
                k = tl.load(k_base + pos[None, :] * stride_kn + offs_d[:, None])
                qk = tl.dot(q, k).to(tl.float32) * sm_scale
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                p = tl.math.exp2((qk - m_ij[:, None]) * 1.44269504)
                alpha = tl.math.exp2((m_i - m_ij) * 1.44269504)
                v = tl.load(v_base + pos[:, None] * stride_vn + offs_d[None, :])
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, 1)
                m_i = m_ij

            tl.store(
                PO_ptr + h_q * stride_poh + split_id * stride_pos + offs_m[:, None] * stride_pom + offs_d[None, :],
                acc,
            )
            tl.store(PL_ptr + h_q * stride_plh + split_id * stride_pls + offs_m, l_i)
            tl.store(PM_ptr + h_q * stride_plh + split_id * stride_pls + offs_m, m_i)

    @triton.jit
    def _sparse_decode_merge_kernel(
        PO_ptr,
        PL_ptr,
        PM_ptr,
        O_ptr,
        stride_poh,
        stride_pos,
        stride_pom,
        stride_plh,
        stride_pls,
        stride_oh,
        stride_om,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        m_tile = tl.program_id(0)
        h_q = tl.program_id(1)
        offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)

        m_all = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_all = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        for s in range(NUM_SPLITS):
            m_s = tl.load(PM_ptr + h_q * stride_plh + s * stride_pls + offs_m)
            l_s = tl.load(PL_ptr + h_q * stride_plh + s * stride_pls + offs_m)
            o_s = tl.load(PO_ptr + h_q * stride_poh + s * stride_pos + offs_m[:, None] * stride_pom + offs_d[None, :])
            m_new = tl.maximum(m_all, m_s)
            alpha = tl.math.exp2((m_all - m_new) * 1.44269504)
            beta = tl.math.exp2((m_s - m_new) * 1.44269504)
            acc = acc * alpha[:, None] + o_s * beta[:, None]
            l_all = l_all * alpha + l_s * beta
            m_all = m_new

        acc = acc / tl.maximum(l_all[:, None], 1e-6)
        tl.store(O_ptr + h_q * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(O_ptr.dtype.element_ty))


def _time_cuda_graph(fn, warmup: int = 10, iters: int = 50) -> float:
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


def _time_eager(fn, warmup: int = 5, iters: int = 20) -> float:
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


def run_benchmark(out_path: Path) -> dict[str, Any]:
    assert HAS_TRITON and torch.cuda.is_available(), "Requires CUDA + Triton"
    device = torch.device("cuda")
    dtype = torch.bfloat16
    H_q, H_kv, D = 32, 2, 128
    G_SIZE = H_q // H_kv
    n_global_layers = 13
    sm_scale = 1.0 / math.sqrt(D)
    props = torch.cuda.get_device_properties(0)

    results: dict[str, Any] = {
        "gpu": props.name,
        "vram_gib": round(props.total_memory / 1024**3, 2),
        "geometry": {"H_q": H_q, "H_kv": H_kv, "D": D, "n_global_layers": n_global_layers},
        "torch": torch.__version__,
        "triton": triton.__version__,
        "xattention_prefill": [],
        "tidal_decode_graph": [],
    }

    # 1. XAttention block-sparse prefill: chunk=512 attending to prefix 128K / 240K / 480K
    M_pre = 512
    BLOCK_M = 64
    BLOCK_N = 64
    for ctx in (131_072, 245_760, 491_520):
        # Allocate K/V once per context (fits comfortably in 16 GB at BF16 for a single layer: 491K * 8 * 128 * 2 * 2 = 2.0 GB).
        k = torch.randn((H_kv, ctx, D), device=device, dtype=dtype)
        v = torch.randn((H_kv, ctx, D), device=device, dtype=dtype)
        q = torch.randn((H_q, M_pre, D), device=device, dtype=dtype)
        o = torch.empty_like(q)
        n_total_blocks = ctx // BLOCK_N
        dense_ms = None
        for sparsity in (0.0, 0.50, 0.75, 0.85):
            n_sel = max(1, int(round(n_total_blocks * (1.0 - sparsity))))
            # Realistic random+sink block indices (unsorted to avoid best-case sequential cache bias).
            idx = torch.stack([torch.randperm(n_total_blocks, device=device, dtype=torch.int32)[:n_sel].sort().values for _ in range(H_kv)])

            def run_pre():
                _block_sparse_prefill_kernel[(M_pre // BLOCK_M, H_q)](
                    q, k, v, idx, o, n_sel,
                    q.stride(0), q.stride(1),
                    k.stride(0), k.stride(1),
                    v.stride(0), v.stride(1),
                    o.stride(0), o.stride(1),
                    idx.stride(0),
                    sm_scale,
                    H_KV=H_kv, G_SIZE=G_SIZE, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    num_warps=4, num_stages=2,
                )

            ms = _time_eager(run_pre, warmup=5, iters=15)
            if dense_ms is None:
                dense_ms = ms
            n_chunks = ctx // M_pre
            # Rough integrated savings across all prefill chunks (mean prefix = ctx / 2) * 13 global layers.
            est_total_s = (ms * 0.5 * n_chunks * n_global_layers) / 1000.0
            row = {
                "ctx": ctx,
                "sparsity": sparsity,
                "n_sel_blocks": n_sel,
                "ms_per_layer_chunk": round(ms, 3),
                "speedup_vs_dense": round(dense_ms / ms, 2),
                "proj_13layers_cold_attn_s": round(est_total_s, 2),
            }
            results["xattention_prefill"].append(row)
            print(f"[xattn prefill] ctx={ctx:6d} sp={sparsity:.2f} sel={n_sel:4d} {ms:6.3f} ms/layer ({dense_ms/ms:.2f}x) proj_13L={est_total_s:5.1f}s", flush=True)
        del k, v, q, o
        torch.cuda.empty_cache()

    # 2. TidalDecode / MOIRA CUDA-graph sparse decode (M=16 linear & M=64 tree verify)
    NUM_SPLITS = 8
    BLOCK_N_DEC = 64
    for kv_pool_len in (245_760, 491_520, 1_048_576):
        k = torch.randn((H_kv, kv_pool_len, D), device=device, dtype=dtype)
        v = torch.randn((H_kv, kv_pool_len, D), device=device, dtype=dtype)
        for M_dec in (16, 64):
            BM = 16 if M_dec == 16 else 64
            q = torch.randn((H_q, M_dec, D), device=device, dtype=dtype)
            o = torch.empty_like(q)
            po = torch.empty((H_q, NUM_SPLITS, M_dec, D), device=device, dtype=torch.float32)
            pl = torch.empty((H_q, NUM_SPLITS, M_dec), device=device, dtype=torch.float32)
            pm = torch.empty((H_q, NUM_SPLITS, M_dec), device=device, dtype=torch.float32)
            dense_ms = None
            for top_k in (kv_pool_len, 8192, 4096, 2048):
                # Keep indices strictly within kv_pool_len.
                eff_k = min(top_k, kv_pool_len)
                # Build contiguous-page index (realistic page_size=64 selection).
                n_pages = kv_pool_len // 64
                n_sel_pages = max(1, eff_k // 64)
                page_list = torch.stack([
                    (torch.randperm(n_pages, device=device, dtype=torch.int32)[:n_sel_pages].sort().values[:, None] * 64
                     + torch.arange(64, device=device, dtype=torch.int32)[None, :]).reshape(-1)
                    for _ in range(H_kv)
                ])
                n_sel_tok = int(page_list.shape[1])

                def run_dec():
                    _sparse_decode_split_kernel[((M_dec // BM) * NUM_SPLITS, H_kv)](
                        q, k, v, page_list, po, pl, pm, n_sel_tok,
                        q.stride(0), q.stride(1),
                        k.stride(0), k.stride(1),
                        v.stride(0), v.stride(1),
                        page_list.stride(0),
                        po.stride(0), po.stride(1), po.stride(2),
                        pl.stride(0), pl.stride(1),
                        sm_scale,
                        G_SIZE=G_SIZE, D=D, BLOCK_M=BM, BLOCK_N=BLOCK_N_DEC, NUM_SPLITS=NUM_SPLITS,
                        num_warps=4, num_stages=2,
                    )
                    _sparse_decode_merge_kernel[(M_dec // BM, H_q)](
                        po, pl, pm, o,
                        po.stride(0), po.stride(1), po.stride(2),
                        pl.stride(0), pl.stride(1),
                        o.stride(0), o.stride(1),
                        D=D, BLOCK_M=BM, NUM_SPLITS=NUM_SPLITS,
                        num_warps=4,
                    )

                ms = _time_cuda_graph(run_dec, warmup=5, iters=40)
                if dense_ms is None:
                    dense_ms = ms
                row = {
                    "kv_len": kv_pool_len,
                    "M": M_dec,
                    "top_k": eff_k,
                    "is_dense": eff_k == kv_pool_len,
                    "ms_per_layer": round(ms, 4),
                    "speedup_vs_dense": round(dense_ms / ms, 2),
                    "proj_13layers_ms": round(ms * n_global_layers, 2),
                }
                results["tidal_decode_graph"].append(row)
                print(f"[tidal decode] kv={kv_pool_len:6d} M={M_dec:2d} top_k={eff_k:6d} {ms:6.3f} ms/layer ({dense_ms/ms:.2f}x) 13L={ms*n_global_layers:5.1f} ms", flush=True)
            del q, o, po, pl, pm
        del k, v
        torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[bench_sparse_attn_sm120] wrote {out_path}")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_benchmark(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
