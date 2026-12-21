"""Unit tests for scripts/gen_flamegraphs.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sqlite3
import xml.etree.ElementTree as ET


def _load():
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "gen_flamegraphs.py"
    spec = importlib.util.spec_from_file_location("gen_flamegraphs", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_classify_kernel_categories():
    fg = _load()
    assert fg.classify_kernel("_q4_zpf16_a8_gate_up_kernel") == "Target MLP"
    assert fg.classify_kernel("_q4_zpf16_a8_kernel") == "Target Linear / Attn"
    assert fg.classify_kernel("_int4_w4a16_splitk_kernel") == "Drafter W4A16"
    assert fg.classify_kernel("_sdpa_varlen_decode_kernel") == "Attention (SDPA)"
    assert fg.classify_kernel("_int8_act_quant_kernel") == "Act Quant & Norms"
    assert fg.classify_kernel("_w4a16_permute") == "Target Linear / Attn"
    assert fg.classify_kernel("_w4a4") == "Target MLP"
    assert fg.classify_kernel("mul_mat_q_few", is_llamacpp=True) == "Target Linear / Attn"
    assert fg.classify_kernel("mul_mat_q", is_llamacpp=True) == "Target MLP"
    assert fg.classify_kernel("flash_attn_ext_f16", is_llamacpp=True) == "Attention (SDPA)"


def test_synthetic_sqlite_trace_and_svg(tmp_path):
    fg = _load()
    db = tmp_path / "trace.sqlite"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT, streamId INT)")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT)")
    names = [
        (1, "_q4_zpf16_a8_gate_up_kernel"),
        (2, "_q4_zpf16_a8_kernel"),
        (3, "_int4_w4a16_splitk_kernel"),
    ]
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", names)

    # Emit 5 full 52-layer steps (each layer = 200 us gate_up + 100 us linear) + 500 us drafter
    t = 0
    for _ in range(5):
        for _ in range(52):
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 7)", (t, t + 200_000, 1))
            t += 200_000
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 7)", (t, t + 100_000, 2))
            t += 100_000
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 7)", (t, t + 500_000, 3))
        t += 600_000  # 100 us idle gap
    con.commit()
    con.close()

    ev, t0, t1 = fg.load_sqlite_events(db)
    starts = fg._find_step_starts(ev, is_llamacpp=False)
    assert len(starts) == 5
    step = fg._extract_single_step(ev, is_llamacpp=False, step_starts=starts)
    assert 15.0 <= step["step_ms"] <= 18.0
    assert "Target MLP" in step["cat_ms"]
    assert "Drafter W4A16" in step["cat_ms"]

    svg = fg._svg_stacked_bar_chart("Test", "Sub", [("3090", step["step_ms"], step["cat_ms"])])
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
