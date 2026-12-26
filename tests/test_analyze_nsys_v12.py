"""CPU-only unit tests for scripts/analyze_nsys_v12.py."""

from __future__ import annotations

import pathlib
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import analyze_nsys_v12 as mod  # noqa: E402


def _make_synthetic_db(path: pathlib.Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        """
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER,
            demangledName INTEGER, shortName INTEGER,
            gridX INTEGER, gridY INTEGER, gridZ INTEGER,
            blockX INTEGER, blockY INTEGER, blockZ INTEGER
        )
        """
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER)"
    )
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INTEGER, end INTEGER)")
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, end INTEGER)")

    strings = [
        (1, "triton_poi_fused_nvfp4_bf16_gated_gemm"),
        (2, "gated_gemm"),
        (3, "triton_sdpa_varlen_tree"),
        (4, "sdpa_varlen_tree"),
        (5, "nvfp4_w4a16_f16x2_small_m"),
        (6, "w4a16_f16x2"),
        (7, "dflash_verify_argmax"),
        (8, "verify_argmax"),
        (9, "rmsnorm_fwd"),
        (10, "rmsnorm"),
        (11, "triton_tidal_select"),
        (12, "tidal_select"),
        (13, "nvfp4_mxfp8_lm_head"),
        (14, "lm_head"),
    ]
    conn.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

    # All timestamps in ns; 1 ms = 1_000_000 ns
    # Window runs 0..10 ms
    kernels = [
        (0, 3_000_000, 1, 2, 128, 1, 1, 128, 1, 1),          # 3 ms gate_up
        (2_000_000, 4_000_000, 3, 4, 32, 1, 1, 128, 1, 1),   # 2 ms sdpa (1 ms overlaps gate_up)
        (5_000_000, 6_000_000, 5, 6, 16, 1, 1, 128, 1, 1),   # 1 ms w4a16
        (6_000_000, 7_000_000, 7, 8, 1, 1, 1, 256, 1, 1),    # 1 ms draft_or_verify
        (7_000_000, 7_500_000, 9, 10, 16, 1, 1, 128, 1, 1),  # 0.5 ms norm_rope_kv
        (7_500_000, 8_000_000, 11, 12, 8, 1, 1, 256, 1, 1),  # 0.5 ms tidal_or_xattn_select
        (8_000_000, 9_000_000, 13, 14, 64, 1, 1, 128, 1, 1), # 1 ms lm_head
    ]
    conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?)", kernels)

    # H2D: [1ms, 5ms] = 4 ms total. Overlaps compute on [1,4] (3 ms), exposed stall on [4,5] (1 ms)!
    # D2H: [9ms, 10ms] = 1 ms total.
    memcpys = [
        (1_000_000, 5_000_000, 1, 200 * 1024 * 1024),
        (9_000_000, 10_000_000, 2, 1024 * 1024),
    ]
    conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?)", memcpys)
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?)", (9_000_000, 9_200_000))
    conn.commit()
    conn.close()


def test_interval_union_and_overlap_math(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "synth.sqlite"
    _make_synthetic_db(db)
    rep = mod.analyze_sqlite(db, top_n=10)
    f = rep["full"]

    assert f["capture_wall_ms"] == 10.0
    # Compute union: [0,4] U [5,9] = 8.0 ms
    assert f["compute_union_ms"] == 8.0
    # H2D union: [1,5] = 4.0 ms; compute+H2D = [0,9] = 9.0 ms -> exposed stall = 1.0 ms (75% overlap!)
    assert f["h2d_memcpy_union_ms"] == 4.0
    assert f["h2d_exposed_stall_ms"] == 1.0
    assert f["h2d_overlap_pct"] == 75.0
    # D2H union: [9,10] = 1.0 ms; all GPU union = [0,10] = 10.0 ms -> 0 idle gap
    assert f["d2h_memcpy_union_ms"] == 1.0
    assert f["all_gpu_union_ms"] == 10.0
    assert f["gpu_idle_gap_ms"] == 0.0
    assert f["kernel_count"] == 7
    assert f["memcpy_breakdown"]["HtoD"]["mb"] == 200.0


def test_kernel_categorization() -> None:
    assert mod.categorize_kernel("triton_nvfp4_bf16_gated_gemm") == "gate_up"
    assert mod.categorize_kernel("nvfp4_mxfp8_lm_head_kernel") == "lm_head"
    assert mod.categorize_kernel("triton_w4a16_f16x2_qkv") == "qkv_o_w4a16"
    assert mod.categorize_kernel("cutlass_nvfp4_gemm_down_proj") == "down_proj"
    assert mod.categorize_kernel("sdpa_varlen_tree_fwd") == "sdpa_tree_or_varlen"
    assert mod.categorize_kernel("triton_tidal_select_k") == "tidal_or_xattn_select"
    assert mod.categorize_kernel("dflash_verify_argmax_kernel") == "draft_or_verify"
    assert mod.categorize_kernel("fused_rmsnorm_rope") == "norm_rope_kv"
    assert mod.categorize_kernel("silu_and_fp4_quant") == "quant_act"
    assert mod.categorize_kernel("triton_poi_misc") == "triton_other"
    assert mod.categorize_kernel("completely_unknown_op") == "other"
