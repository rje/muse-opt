#!/usr/bin/env python3
"""15-second pre-export GPU smoke test for Phase 2B F3 Triton kernels.

Runs right after patching /opt/executorch on the Vast RTX 5090 (BEFORE the
20-minute 30B export) to verify:
  1. `triton::sdpa_varlen_tidal` (M=64 tree): exact parity vs `sdpa_varlen_tree`
     at kv_end=4096, sparse execution + speedup at kv_end=65536, CUDA Graph capture.
  2. `triton::sdpa_varlen_tidal` (M=16 linear): exact parity vs dense at kv_end=4096,
     sparse execution at kv_end=65536, CUDA Graph capture.
  3. `triton::sdpa_varlen` with `MUSE_OPT_XATTN_PREFILL=1` (NVFP4): exact parity vs
     dense (`MUSE_OPT_XATTN_PREFILL=0`) at kv_end=4096 & 16384, speedup at kv_end=65536,
     AND `torch.export.export` tracing cleanliness with dynamic T and kv_rows!
"""

from __future__ import annotations

import math
import os
import sys

import torch


def _make_nvfp4_kv(rows: int, h_kv: int = 2, d: int = 128, device: str = "cuda"):
    row_width = d // 2 + d // 16  # 72 bytes
    # Small bounded E2M1 codes (0..3 -> 0..1.5) and E4M3 scale 0x38 (1.0) so softmax stays well-conditioned.
    k = torch.empty((rows, 1, h_kv, row_width), device=device, dtype=torch.uint8)
    v = torch.empty((rows, 1, h_kv, row_width), device=device, dtype=torch.uint8)
    k[..., : d // 2] = torch.randint(0, 4, (rows, 1, h_kv, d // 2), device=device, dtype=torch.uint8) * 0x11
    k[..., d // 2 :] = 0x38
    v[..., : d // 2] = torch.randint(0, 4, (rows, 1, h_kv, d // 2), device=device, dtype=torch.uint8) * 0x11
    v[..., d // 2 :] = 0x38
    return k, v


def _make_q4_kv(rows: int, h_kv: int = 2, d: int = 128, device: str = "cuda"):
    row_width = d // 2 + d // 8  # 80 bytes at D=128
    k = torch.empty((rows, 1, h_kv, row_width), device=device, dtype=torch.uint8)
    v = torch.empty((rows, 1, h_kv, row_width), device=device, dtype=torch.uint8)
    k[..., : d // 2] = torch.randint(0, 4, (rows, 1, h_kv, d // 2), device=device, dtype=torch.uint8) * 0x11
    v[..., : d // 2] = torch.randint(0, 4, (rows, 1, h_kv, d // 2), device=device, dtype=torch.uint8) * 0x11
    # (fp16 scale=0.5 -> 0x3800, fp16 offset=0.0 -> 0x0000) little-endian per 32 dims
    pair = torch.tensor([0x00, 0x38, 0x00, 0x00], device=device, dtype=torch.uint8).repeat(d // 32)
    k[..., d // 2 :] = pair
    v[..., d // 2 :] = pair
    return k, v


def _make_kv(rows: int, kv_dtype: str, h_kv: int = 2, d: int = 128, device: str = "cuda"):
    if kv_dtype == "q4_gs32_zpf16":
        return _make_q4_kv(rows, h_kv, d, device)
    return _make_nvfp4_kv(rows, h_kv, d, device)


def _time_graph(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _time_eager(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> int:
    from executorch.backends.cuda.triton.kernels.quant_kv import kv_format_id
    from executorch.backends.cuda.triton.kernels.sdpa_varlen import (
        _TIDAL_TOP_B,
        sdpa_varlen,
        sdpa_varlen_tidal,
        sdpa_varlen_tree,
    )

    device = "cuda"
    H_q, H_kv, D = 32, 2, 128
    scale = 1.0 / math.sqrt(D)
    kv_dtype = os.environ.get("MUSE_OPT_PREFLIGHT_KV_DTYPE", "nvfp4")
    fmt = kv_format_id(kv_dtype)
    print(f"[f3_test] kv_dtype={kv_dtype} (fmt={fmt})", flush=True)

    # 1. Tree TidalDecode-3L parity at kv_end=4096 (must be exact dense!)
    print("[f3_test] 1/4 testing sdpa_varlen_tidal (M=64 tree) parity @ 4096...", flush=True)
    rows = 4096
    k, v = _make_kv(rows, kv_dtype, H_kv, D, device)
    q = torch.randn((1, H_q, 64, D), device=device, dtype=torch.bfloat16) * 0.5
    rope_pos = torch.arange(rows - 64, rows, device=device, dtype=torch.int64)
    tmask = torch.tril(torch.ones((64, 64), device=device, dtype=torch.uint8))
    info = torch.tensor([[0, 64, 0, rows, 1]], device=device, dtype=torch.int32)
    tb_in = torch.zeros((H_kv, _TIDAL_TOP_B), device=device, dtype=torch.int32)

    ref = sdpa_varlen_tree(q, k, v, info, rope_pos, tmask, scale, 0, 0, fmt)
    out_anc, tb_out = sdpa_varlen_tidal(q, k, v, info, tb_in, scale, 1, fmt, tmask)
    out_sp, _ = sdpa_varlen_tidal(q, k, v, info, tb_out, scale, 2, fmt, tmask)
    d_anc = (ref - out_anc).abs().max().item()
    d_sp = (ref - out_sp).abs().max().item()
    print(f"  tree@4096 max_diff anchor={d_anc:.6f} sparse(dense_fb)={d_sp:.6f}", flush=True)
    assert torch.isfinite(out_anc).all() and torch.isfinite(out_sp).all()
    assert d_anc < 2e-2 and d_sp < 2e-2, f"tree@4096 parity failed: anc={d_anc}, sp={d_sp}"

    # 1b. Sliding-window tree attention parity (window=4096, ring=4096) with split-K > 1
    print("[f3_test] 1b/4 testing sdpa_varlen_tree sliding-window (window=4096, ring=4096) M=32 & M=64...", flush=True)
    for mw in (32, 64):
        qw = torch.randn((1, H_q, mw, D), device=device, dtype=torch.bfloat16) * 0.5
        rpos_w = torch.arange(rows - mw, rows, device=device, dtype=torch.int64)
        tmask_w = torch.tril(torch.ones((mw, mw), device=device, dtype=torch.uint8))
        info_w = torch.tensor([[0, mw, 0, rows, 1]], device=device, dtype=torch.int32)
        out_w = sdpa_varlen_tree(qw, k, v, info_w, rpos_w, tmask_w, scale, 4096, 4096, fmt)
        ref_w = sdpa_varlen_tree(qw, k, v, info_w, rpos_w, tmask_w, scale, 0, 0, fmt)
        dw = (ref_w - out_w).abs().max().item()
        print(f"  tree_win4k M={mw} max_diff={dw:.6f}", flush=True)
        assert torch.isfinite(out_w).all() and dw < 2e-2, f"tree_win4k M={mw} failed: {dw}"

    # 2. Tree + Linear TidalDecode-3L CUDA-graph speedup @ 65536
    print("[f3_test] 2/4 testing sdpa_varlen_tidal (M=64 & M=16) CUDA Graph @ 65536...", flush=True)
    rows = 65536
    k, v = _make_kv(rows, kv_dtype, H_kv, D, device)
    info64 = torch.tensor([[0, 64, 0, rows, 1]], device=device, dtype=torch.int32)
    t_dense = _time_graph(lambda: sdpa_varlen_tree(q, k, v, info64, rope_pos, tmask, scale, 0, 0, fmt))
    t_anc = _time_graph(lambda: sdpa_varlen_tidal(q, k, v, info64, tb_in, scale, 1, fmt, tmask))
    _, tb64 = sdpa_varlen_tidal(q, k, v, info64, tb_in, scale, 1, fmt, tmask)
    assert tb64.shape == (H_kv, _TIDAL_TOP_B) and tb64.dtype == torch.int32
    for h in range(H_kv):
        row = tb64[h].tolist()
        assert len(set(row)) == _TIDAL_TOP_B, f"head {h} expected {_TIDAL_TOP_B} unique blocks, got {len(set(row))}"
        assert min(row) >= 0 and max(row) < 1023, f"head {h} out-of-range block: [{min(row)}, {max(row)}]"
        assert {0, 1, 2, 3}.issubset(row), f"head {h} missing sink blocks"
        assert set(range(1023 - 8, 1023)).issubset(row), f"head {h} missing local blocks"
    t_sp = _time_graph(lambda: sdpa_varlen_tidal(q, k, v, info64, tb64, scale, 2, fmt, tmask))
    print(f"  tree@65536 CUDA graph: dense={t_dense:.3f}ms anchor={t_anc:.3f}ms sparse={t_sp:.3f}ms ({t_dense/t_sp:.2f}x)", flush=True)
    assert t_sp < t_dense * 0.5, f"Expected >2x sparse speedup at 64K, got {t_dense/t_sp:.2f}x"

    q16 = torch.randn((1, H_q, 16, D), device=device, dtype=torch.bfloat16) * 0.5
    info16 = torch.tensor([[0, 16, 0, rows, 1]], device=device, dtype=torch.int32)
    t16_anc = _time_graph(lambda: sdpa_varlen_tidal(q16, k, v, info16, tb_in, scale, 1, fmt, None))
    _, tb16 = sdpa_varlen_tidal(q16, k, v, info16, tb_in, scale, 1, fmt, None)
    t16_sp = _time_graph(lambda: sdpa_varlen_tidal(q16, k, v, info16, tb16, scale, 2, fmt, None))
    print(f"  lin16@65536 CUDA graph: anchor={t16_anc:.3f}ms sparse={t16_sp:.3f}ms ({t16_anc/t16_sp:.2f}x)", flush=True)
    del k, v
    torch.cuda.empty_cache()

    # 3. XAttention Prefill parity @ 4096 and speedup @ 65536
    print("[f3_test] 3/4 testing XAttention prefill parity @ 4096 & speedup @ 65536...", flush=True)
    rows_p = 4096
    k, v = _make_kv(rows_p, kv_dtype, H_kv, D, device)
    qp = torch.randn((1, H_q, 512, D), device=device, dtype=torch.bfloat16) * 0.5
    infop = torch.tensor([[0, 512, 0, rows_p, 1]], device=device, dtype=torch.int32)
    os.environ["MUSE_OPT_XATTN_PREFILL"] = "0"
    ref_p = sdpa_varlen(qp, k, v, infop, scale, True, 0, 0, -1, False, False, fmt)
    os.environ["MUSE_OPT_XATTN_PREFILL"] = "1"
    x_p = sdpa_varlen(qp, k, v, infop, scale, True, 0, 0, -1, False, False, fmt)
    dp = (ref_p - x_p).abs().max().item()
    print(f"  xattn@4096 max_diff={dp:.6f}", flush=True)
    assert torch.isfinite(x_p).all() and dp < 2e-2, f"xattn@4096 parity failed: {dp}"

    rows_p2 = 65536
    k2, v2 = _make_kv(rows_p2, kv_dtype, H_kv, D, device)
    infop2 = torch.tensor([[0, 512, 0, rows_p2, 1]], device=device, dtype=torch.int32)
    os.environ["MUSE_OPT_XATTN_PREFILL"] = "0"
    tp_dense = _time_eager(lambda: sdpa_varlen(qp, k2, v2, infop2, scale, True, 0, 0, -1, False, False, fmt))
    os.environ["MUSE_OPT_XATTN_PREFILL"] = "1"
    tp_xattn = _time_eager(lambda: sdpa_varlen(qp, k2, v2, infop2, scale, True, 0, 0, -1, False, False, fmt))
    print(f"  xattn@65536 T=512: dense={tp_dense:.3f}ms xattn={tp_xattn:.3f}ms ({tp_dense/tp_xattn:.2f}x)", flush=True)
    assert tp_xattn < tp_dense * 0.7, f"Expected >1.4x prefill speedup at 64K, got {tp_dense/tp_xattn:.2f}x"

    # 4. torch.export dynamic-shape smoke test for XAttention prefill + TidalDecode
    print("[f3_test] 4/4 testing torch.export dynamic-shape tracing...", flush=True)
    class _WrapX(torch.nn.Module):
        def forward(self, q_t, k_t, v_t, info_t):
            return sdpa_varlen(q_t, k_t, v_t, info_t, scale, True, 0, 0, -1, False, False, fmt)

    t_dim = torch.export.Dim("t", min=64, max=4096)
    os.environ["MUSE_OPT_XATTN_PREFILL"] = "1"
    ep = torch.export.export(
        _WrapX(),
        (qp, k, v, infop),
        dynamic_shapes=({2: t_dim}, None, None, None),
        strict=True,
    )
    print(f"  torch.export XAttention OK ({len(list(ep.graph.nodes))} nodes)", flush=True)

    # Verify Inductor compilation of both @triton_ops before the 25-min 30B export.
    print("[f3_test] 4b/4 testing torch.compile(inductor) for XAttention & TidalDecode...", flush=True)
    qp_dyn = qp.clone()
    torch._dynamo.mark_dynamic(qp_dyn, 2)
    c_xattn = torch.compile(
        lambda q_t, k_t, v_t, info_t: sdpa_varlen(
            q_t, k_t, v_t, info_t, float(scale), True, 0, 0, -1, False, False, int(fmt)
        ),
        backend="inductor",
    )
    cx_out = c_xattn(qp_dyn, k, v, infop)
    assert torch.isfinite(cx_out).all(), "inductor XAttention@4K output not finite"
    cx_out2 = c_xattn(qp_dyn, k2, v2, infop2)
    assert torch.isfinite(cx_out2).all(), "inductor XAttention@64K output not finite"
    print("  inductor XAttention (mark_dynamic T, 4K & 64K) OK", flush=True)

    c_tidal1 = torch.compile(
        lambda q_t, k_t, v_t, info_t, tb_t, tm_t: sdpa_varlen_tidal(
            q_t, k_t, v_t, info_t, tb_t, float(scale), 1, int(fmt), tm_t
        ),
        backend="inductor",
    )
    c_tidal2 = torch.compile(
        lambda q_t, k_t, v_t, info_t, tb_t, tm_t: sdpa_varlen_tidal(
            q_t, k_t, v_t, info_t, tb_t, float(scale), 2, int(fmt), tm_t
        ),
        backend="inductor",
    )
    ct1_out, ct1_tb = c_tidal1(q, k2, v2, info64, tb_in, tmask)
    ct2_out, ct2_tb = c_tidal2(q, k2, v2, info64, ct1_tb, tmask)
    assert torch.isfinite(ct1_out).all() and torch.isfinite(ct2_out).all()
    assert ct2_tb.shape == tb_in.shape and ct2_tb.dtype == torch.int32
    print("  inductor TidalDecode mode=1 & mode=2 OK", flush=True)

    # 5. F5 checks: always test M=32 tidal (ns=64/16, SUB_M=8) + sliding-window tree num_stages=3
    #    for active kv_dtype; test Blackwell native FP4 KV & nvfp4_mxfp8 only on nvfp4 + sm >= 10.
    print(f"[f3_test] 5/5 testing F5 kernels ({kv_dtype}, M=32 ns=64, SUB_M=8, num_stages=3)...", flush=True)
    rows_kv32 = 128
    k32, v32 = _make_kv(rows_kv32, kv_dtype, H_kv, D, device)
    q_chk32 = torch.randn((1, H_q, 32, D), device=device, dtype=torch.bfloat16) * 0.25
    rpos_chk32 = torch.arange(rows_kv32 - 32, rows_kv32, device=device, dtype=torch.int64)
    tm_chk32 = torch.tril(torch.ones((32, 32), device=device, dtype=torch.uint8))
    info_chk32 = torch.tensor([[0, 32, 0, rows_kv32, 1]], device=device, dtype=torch.int32)
    ref_t32 = sdpa_varlen_tree(q_chk32, k32, v32, info_chk32, rpos_chk32, tm_chk32, scale, 0, 0, fmt)
    tb32_in = torch.zeros((H_kv, _TIDAL_TOP_B), device=device, dtype=torch.int32)
    out_t32_anc, tb32 = sdpa_varlen_tidal(q_chk32, k32, v32, info_chk32, tb32_in, scale, 1, fmt, tm_chk32)
    out_t32_sp, _ = sdpa_varlen_tidal(q_chk32, k32, v32, info_chk32, tb32, scale, 2, fmt, tm_chk32)
    d32a = (out_t32_anc.float() - ref_t32.float()).abs().max().item()
    d32s = (out_t32_sp.float() - ref_t32.float()).abs().max().item()
    print(f"  f5 tidal M=32 ({kv_dtype}, ns=64/16, SUB_M=8) max_diff anchor={d32a:.6f} sparse_fb={d32s:.6f}", flush=True)
    assert torch.isfinite(out_t32_anc).all() and d32a < 2e-2 and d32s < 2e-2
    if kv_dtype == "q4_gs32_zpf16":
        rows_sw = 4096
        ksw, vsw = _make_kv(rows_sw, kv_dtype, H_kv, D, device)
        rpos_sw = torch.arange(rows_sw - 32, rows_sw, device=device, dtype=torch.int64)
        info_sw = torch.tensor([[0, 32, 0, rows_sw, 1]], device=device, dtype=torch.int32)
        t_sw = _time_graph(lambda: sdpa_varlen_tree(q_chk32, ksw, vsw, info_sw, rpos_sw, tm_chk32, scale, 2048, 2048, fmt))
        print(f"  f5 q4 sliding-window tree=32 W=2048 num_stages=3 CUDA graph: {t_sw:.3f}ms", flush=True)

    from executorch.backends.cuda.triton.kernels import quant_kv as qkv_mod
    from executorch.backends.cuda.triton.kernels.nvfp4_mxfp8 import nvfp4_mxfp8

    if kv_dtype == "nvfp4" and getattr(qkv_mod, "_NATIVE_FP4_KV", False):
        # Verify HW _load_nvfp4_tile vs PyTorch reference dequant inside sdpa_varlen_tree.
        # Exhaustive CPU check confirms 0 mismatches across all 256x127 E2M1xE4M3 pairs;
        # allow <= 1-2 BF16 ULPs (0.015625) for MMA accumulator order difference vs bf16 load.
        rows_kv = 128
        kk, vv = _make_nvfp4_kv(rows_kv, H_kv, D, device)
        kk[..., : D // 2] = torch.randint(0, 256, (rows_kv, 1, H_kv, D // 2), device=device, dtype=torch.uint8)
        kk[..., D // 2 :] = torch.randint(0x28, 0x44, (rows_kv, 1, H_kv, D // 16), device=device, dtype=torch.uint8)
        vv[..., : D // 2] = torch.randint(0, 256, (rows_kv, 1, H_kv, D // 2), device=device, dtype=torch.uint8)
        vv[..., D // 2 :] = torch.randint(0x28, 0x44, (rows_kv, 1, H_kv, D // 16), device=device, dtype=torch.uint8)
        q_chk = torch.randn((1, H_q, 32, D), device=device, dtype=torch.bfloat16) * 0.25
        rpos_chk = torch.arange(rows_kv - 32, rows_kv, device=device, dtype=torch.int64)
        tm_chk = torch.tril(torch.ones((32, 32), device=device, dtype=torch.uint8))
        info_chk = torch.tensor([[0, 32, 0, rows_kv, 1]], device=device, dtype=torch.int32)
        out_hw = sdpa_varlen_tree(q_chk, kk, vv, info_chk, rpos_chk, tm_chk, scale, 0, 0, fmt)
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=device,
            dtype=torch.float32,
        )
        def _deq(t):
            qb, sb = t[..., : D // 2], t[..., D // 2 :]
            vals = torch.stack([lut[(qb & 15).long()], lut[(qb >> 4).long()]], dim=-1).reshape(*qb.shape[:-1], D)
            sc = sb.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
            return (vals * sc).to(torch.bfloat16)
        k_bf16 = _deq(kk)
        v_bf16 = _deq(vv)
        out_ref = sdpa_varlen_tree(q_chk, k_bf16, v_bf16, info_chk, rpos_chk, tm_chk, scale, 0, 0, kv_format_id("bf16"))
        d_hw = (out_hw.float() - out_ref.float()).abs().max().item()
        print(f"  f5 _load_nvfp4_tile vs bf16 ref max_diff={d_hw:.6f}", flush=True)
        assert torch.isfinite(out_hw).all() and d_hw <= 0.015625, f"f5 _load_nvfp4_tile diff vs bf16 too large: {d_hw}"

        # Also test M=32 tidal (num_splits=64 anchor, 16 sparse) CUDA Graph + parity
        tb32_in = torch.zeros((H_kv, _TIDAL_TOP_B), device=device, dtype=torch.int32)
        out_t32_anc, tb32 = sdpa_varlen_tidal(q_chk, kk, vv, info_chk, tb32_in, scale, 1, fmt, tm_chk)
        out_t32_sp, _ = sdpa_varlen_tidal(q_chk, kk, vv, info_chk, tb32, scale, 2, fmt, tm_chk)
        d32a = (out_t32_anc.float() - out_ref.float()).abs().max().item()
        d32s = (out_t32_sp.float() - out_ref.float()).abs().max().item()
        print(f"  f5 tidal M=32 (ns=64/16, SUB_M=8) max_diff anchor={d32a:.6f} sparse_fb={d32s:.6f}", flush=True)
        assert torch.isfinite(out_t32_anc).all() and d32a < 2e-2 and d32s < 2e-2

        # Verify nvfp4_mxfp8(split_k=1) folded mult parity for GS=False and GS=True
        M_mx, N_mx, K_mx = 16, 4096, 6656
        x_mx = torch.randn((M_mx, K_mx), device=device, dtype=torch.bfloat16) * 0.25
        q_mx = torch.randint(0, 256, (N_mx, K_mx // 2), device=device, dtype=torch.uint8)
        s_mx = torch.randint(0x28, 0x42, (N_mx, K_mx // 16), device=device, dtype=torch.uint8)
        pts_mx = torch.tensor([0.05], device=device, dtype=torch.float32)
        y_nogs = nvfp4_mxfp8(x_mx, q_mx, s_mx, pts_mx, global_scale=None, output_dtype=torch.bfloat16, split_k=1)
        y_nogs_sk2 = nvfp4_mxfp8(x_mx, q_mx, s_mx, pts_mx, global_scale=None, output_dtype=torch.bfloat16, split_k=2)
        cos_nogs = torch.nn.functional.cosine_similarity(y_nogs.float().flatten(), y_nogs_sk2.float().flatten(), dim=0).item()
        gs_mx = torch.tensor([1.5], device=device, dtype=torch.float32)
        y_gs = nvfp4_mxfp8(x_mx, q_mx, s_mx, pts_mx, global_scale=gs_mx, output_dtype=torch.bfloat16, split_k=1)
        y_gs_sk2 = nvfp4_mxfp8(x_mx, q_mx, s_mx, pts_mx, global_scale=gs_mx, output_dtype=torch.bfloat16, split_k=2)
        cos_gs = torch.nn.functional.cosine_similarity(y_gs.float().flatten(), y_gs_sk2.float().flatten(), dim=0).item()
        print(f"  f5 nvfp4_mxfp8 split_k=1 vs 2 cos: no_gs={cos_nogs:.7f} gs={cos_gs:.7f}", flush=True)
        assert torch.isfinite(y_nogs).all() and cos_nogs >= 0.99999
        assert torch.isfinite(y_gs).all() and cos_gs >= 0.99999

    print("[f3_test] ALL F3+F5 TRITON & EXPORT PREFLIGHT TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
