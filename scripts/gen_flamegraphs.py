#!/usr/bin/env python3
"""Generate interactive HTML and static SVG flame graphs from nsys SQLite traces.

Pure Python stdlib + sqlite3 (CPU-only; never touches the GPU).

Outputs under docs/flamegraphs/ (configurable via --out-dir):
  - request_flamegraph.html      Interactive offline flame graph + single-step timeline viewer
  - verify_step_comparison.svg   Static stacked-bar comparison of single verify step (ms)
  - prefill16k_comparison.svg    Static stacked-bar comparison of 16k prefill (ms)
  - single_step_3090_ab.svg      Aligned chronological RTX 3090 sm_80 vs sm_86 single-step timeline
  - 16gb_step_breakdown.svg      16 GB partial-VRAM verify_step_ms progression (auto-includes C5-v2)

Usage:
  CUDA_VISIBLE_DEVICES="" python3 scripts/gen_flamegraphs.py
"""

from __future__ import annotations

import argparse
import html
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_RUNS_ROOT = Path("/mnt/data/muse-opt/runs")
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "flamegraphs"

TRACES: list[dict[str, str]] = [
    {
        "id": "3090_sm80",
        "label": "3090 sm_80",
        "title": "RTX 3090 (stock cuda-int4-text, sm_80 PTX)",
        "decode": "exp-3090-b2-clean/profiles/dflash_on_decode.sqlite",
        "prefill16k": "exp-3090-b2-clean/profiles/dflash_on_prefill16k.sqlite",
    },
    {
        "id": "3090_sm86",
        "label": "3090 sm_86 v6",
        "title": "RTX 3090 (glimmer15-b2-sm86-v6, native sm_86)",
        "decode": "exp-3090-b2-v6/profiles/w4a8_on_decode.sqlite",
        "prefill16k": "exp-3090-b2-v6/profiles/w4a8_on_prefill16k.sqlite",
    },
    {
        "id": "4090_sm80",
        "label": "4090 sm_80",
        "title": "RTX 4090 (stock cuda-int4-text, sm_80 PTX)",
        "decode": "exp-4090-l1-ab/profiles/l2_5090_c3_decode.sqlite",
        "prefill16k": "exp-4090-l1-ab/profiles/l2_5090_c3_prefill16k.sqlite",
    },
    {
        "id": "4090_sm89",
        "label": "4090 sm_89 v6",
        "title": "RTX 4090 (glimmer15-b2-sm89-v6, native sm_89)",
        "decode": "exp-4090-b2-v6/profiles/sm89_on_decode.sqlite",
        "prefill16k": "exp-4090-b2-v6/profiles/sm89_on_prefill16k.sqlite",
    },
    {
        "id": "5090_nvfp4",
        "label": "5090 NVFP4",
        "title": "RTX 5090 (cuda-nvfp4-text, sm_120, Thailand L2)",
        "decode": "exp-5090-l2-ab/profiles/l2_5090_c3_decode.sqlite",
        "prefill16k": "exp-5090-l2-ab/profiles/l2_5090_c3_prefill16k.sqlite",
    },
    {
        "id": "3090_llamacpp",
        "label": "3090 llama.cpp",
        "title": "RTX 3090 (llama.cpp Q4_K_M + DFlash)",
        "decode": "bench-3090-llamacpp/profiles/llamacpp_dflash_on_decode.sqlite",
        "prefill16k": "bench-3090-llamacpp/profiles/llamacpp_dflash_on_prefill16k.sqlite",
    },
]

CAT_ORDER = [
    "Target MLP",
    "Target Linear / Attn",
    "Drafter W4A16",
    "Attention (SDPA)",
    "Act Quant & Norms",
    "LM Head & Sampling",
    "Other / Memcpy",
    "GPU Idle / Host Gap",
]

CAT_COLORS = {
    "Target MLP": "#e05a47",
    "Target Linear / Attn": "#f29d38",
    "Drafter W4A16": "#9b6be8",
    "Attention (SDPA)": "#3b8eea",
    "Act Quant & Norms": "#2ab090",
    "LM Head & Sampling": "#d66fa8",
    "Other / Memcpy": "#7a869a",
    "GPU Idle / Host Gap": "#2a313d",
}


def classify_kernel(name: str, is_llamacpp: bool = False) -> str:
    n = name.lower()
    if n == "__memcpy__":
        return "Other / Memcpy"
    if is_llamacpp:
        if "mul_mat_q_few" in n or "mul_mat_f" in n:
            return "Target Linear / Attn"
        if "mul_mat_q" in n:
            return "Target MLP"
        if "flash_attn" in n:
            return "Attention (SDPA)"
        if "rms_norm" in n or "quantize_mmq" in n or "unary_gated" in n or "norm" in n:
            return "Act Quant & Norms"
        if "soft_max" in n or "argmax" in n or "sample" in n:
            return "LM Head & Sampling"
        return "Other / Memcpy"

    if "int4_w4a16" in n:
        return "Drafter W4A16"
    if "gate_up" in n or n == "_w4a4" or "_w4a4_" in n:
        return "Target MLP"
    if "sdpa" in n or "cutlass_attn" in n or "flash_attn" in n:
        return "Attention (SDPA)"
    if (
        "q4_zpf16_a8_kernel" in n
        or "q4_zpf16_a8_gemm" in n
        or "w4a16_permute" in n
        or n == "_w4a16"
        or "mxfp8_gemm" in n
    ):
        return "Target Linear / Attn"
    if (
        "int8_act_quant" in n
        or "triton_red_fused" in n
        or "fused_activation" in n
        or "reduce_partials" in n
        or "mxfp8_codes" in n
    ):
        return "Act Quant & Norms"
    if "triton_tem_fused" in n or "triton_poi_fused" in n or "sample" in n or "argmax" in n:
        return "LM Head & Sampling"
    return "Other / Memcpy"


def _union_busy_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    cur_s, cur_e = ordered[0]
    busy = 0
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
    busy += cur_e - cur_s
    return busy


def load_sqlite_events(sqlite_path: Path) -> tuple[list[tuple[int, int, str, int]], int, int]:
    """Return sorted kernel+memcpy events [(start_ns, end_ns, short_name, stream_id), ...],
    plus (trace_start_ns, trace_end_ns)."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    events: list[tuple[int, int, str, int]] = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and "StringIds" in tables:
        for st, en, nm, sid in con.execute(
            """
            SELECT k.start, k.end, s.value, k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > k.start
            """
        ):
            events.append((int(st), int(en), str(nm), int(sid)))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for st, en, sid in con.execute(
            """
            SELECT start, end, streamId
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE end > start
            """
        ):
            events.append((int(st), int(en), "__memcpy__", int(sid)))
    con.close()
    events.sort(key=lambda x: (x[0], x[1]))
    if not events:
        return [], 0, 0
    return events, events[0][0], max(e[1] for e in events)


def _find_step_starts(events: list[tuple[int, int, str, int]], is_llamacpp: bool) -> list[int]:
    """Return indices into `events` marking the start of each decode verify step."""
    if not events:
        return []
    if not is_llamacpp:
        # 52 target layers -> 52 gate_up launches per verify step
        gu = [
            i
            for i, (_, _, nm, _) in enumerate(events)
            if nm == "_q4_zpf16_a8_gate_up_kernel" or nm == "_gate_up"
        ]
        if len(gu) >= 52:
            # Skip any trailing incomplete step
            n_steps = len(gu) // 52
            return [gu[k * 52] for k in range(n_steps)]
        return []

    # llama.cpp: locate decode start (after prefill mul_mat_q bursts) and split on
    # rms_norm/mul_mat_q_few steps separated by inter-step host gaps or 52-layer cycles.
    # For Q4_K_M DFlash, each verify step has ~52+5 layers; anchor on first repeated
    # large gap (>500 us) inside the steady decode region.
    mmq = [i for i, (_, _, nm, _) in enumerate(events) if nm == "mul_mat_q_few"]
    if len(mmq) < 400:
        return []
    # Find inter-step gaps: look for consecutive kernel gaps > 400 us
    # after the first 5% of the trace (past initial prefill).
    t0 = events[0][0]
    t1 = events[-1][1]
    cut = t0 + int((t1 - t0) * 0.15)
    # Count mul_mat_q_few between gaps > 300 us? Even cleaner: use exact 1-step
    # spacing by counting total verify steps from `mul_mat_q` vs `mul_mat_q_few`,
    # or split where gap > 1.5 ms inside the decode region.
    gaps: list[tuple[int, int]] = []
    for i in range(1, len(events)):
        if events[i][0] < cut:
            continue
        g = events[i][0] - events[i - 1][1]
        if g > 400_000:  # > 400 us
            gaps.append((i, g))
    # Filter to step boundaries separated by at least 15 ms
    starts: list[int] = []
    last_t = 0
    for idx, _ in gaps:
        t = events[idx][0]
        if not starts or (t - last_t) >= 15_000_000:
            starts.append(idx)
            last_t = t
    return starts


def _aggregate_flame(
    events: list[tuple[int, int, str, int]],
    is_llamacpp: bool,
    span_start_ns: int,
    span_end_ns: int,
    decode_start_ns: int | None,
) -> dict[str, Any]:
    """Build hierarchical flame-graph tree: Root -> Phase -> Category -> Kernel."""
    span_ns = max(1, span_end_ns - span_start_ns)
    busy_ns = _union_busy_ns([(s, e) for s, e, _, _ in events])
    idle_ns = max(0, span_ns - busy_ns)

    # Accumulate by (phase, category, kernel)
    leaves: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for st, en, nm, _ in events:
        if decode_start_ns is None:
            phase = "16k Prefill"
        else:
            phase = "Prefill" if st < decode_start_ns else "Decode (Verify + Draft)"
        cat = classify_kernel(nm, is_llamacpp=is_llamacpp)
        leaves[(phase, cat, nm)][0] += (en - st)
        leaves[(phase, cat, nm)][1] += 1

    # Sum raw kernel time (can slightly exceed busy_ns if multi-stream overlaps)
    raw_kern_ns = sum(v[0] for v in leaves.values())
    scale = (busy_ns / raw_kern_ns) if raw_kern_ns > busy_ns and raw_kern_ns > 0 else 1.0

    phases: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for (phase, cat, nm), (dur_ns, cnt) in leaves.items():
        phases[phase][cat].append(
            {
                "name": nm[:90],
                "ms": round(dur_ns * scale / 1e6, 3),
                "raw_ms": round(dur_ns / 1e6, 3),
                "calls": cnt,
                "avg_us": round((dur_ns / cnt) / 1e3, 2) if cnt else 0.0,
            }
        )

    children: list[dict[str, Any]] = []
    for phase in ("Prefill", "16k Prefill", "Decode (Verify + Draft)"):
        if phase not in phases:
            continue
        cat_nodes: list[dict[str, Any]] = []
        for cat in CAT_ORDER:
            klist = phases[phase].get(cat)
            if not klist:
                continue
            klist.sort(key=lambda x: -x["ms"])
            # Keep top 24 kernels per category + roll tail into "other (N kernels)"
            if len(klist) > 24:
                head = klist[:24]
                tail = klist[24:]
                head.append(
                    {
                        "name": f"other ({len(tail)} kernels)",
                        "ms": round(sum(x["ms"] for x in tail), 3),
                        "raw_ms": round(sum(x["raw_ms"] for x in tail), 3),
                        "calls": sum(x["calls"] for x in tail),
                        "avg_us": 0.0,
                    }
                )
                klist = head
            cat_ms = round(sum(x["ms"] for x in klist), 3)
            cat_nodes.append(
                {
                    "name": cat,
                    "color": CAT_COLORS[cat],
                    "ms": cat_ms,
                    "calls": sum(x["calls"] for x in klist),
                    "children": klist,
                }
            )
        cat_nodes.sort(key=lambda x: -x["ms"])
        children.append(
            {
                "name": phase,
                "color": "#4f86c6" if "Prefill" in phase else "#e06c55",
                "ms": round(sum(c["ms"] for c in cat_nodes), 3),
                "calls": sum(c["calls"] for c in cat_nodes),
                "children": cat_nodes,
            }
        )

    if idle_ns > 0:
        children.append(
            {
                "name": "GPU Idle / Host Gap",
                "color": CAT_COLORS["GPU Idle / Host Gap"],
                "ms": round(idle_ns / 1e6, 3),
                "calls": 0,
                "children": [],
            }
        )

    total_ms = round(span_ns / 1e6, 2)
    return {
        "name": "Total Trace",
        "color": "#475569",
        "ms": total_ms,
        "busy_pct": round(100.0 * busy_ns / span_ns, 1),
        "raw_kernels": len(events),
        "children": children,
    }


def _extract_single_step(
    events: list[tuple[int, int, str, int]],
    is_llamacpp: bool,
    step_starts: list[int],
) -> dict[str, Any]:
    """Select the median-duration steady-state verify step and build category totals + timeline bars."""
    if len(step_starts) < 3:
        return {"step_ms": 0.0, "cat_ms": {}, "bars": [], "n_kernels": 0, "busy_pct": 0.0}

    # Skip first/last 10% to stay solidly in steady decode
    lo = max(1, len(step_starts) // 10)
    hi = min(len(step_starts) - 1, (len(step_starts) * 9) // 10)
    candidates = []
    for k in range(lo, hi):
        i0, i1 = step_starts[k], step_starts[k + 1]
        dur = events[i1][0] - events[i0][0]
        if 5_000_000 <= dur <= 120_000_000:  # 5..120 ms sane single-step window
            candidates.append((dur, i0, i1))
    if not candidates:
        return {"step_ms": 0.0, "cat_ms": {}, "bars": [], "n_kernels": 0, "busy_pct": 0.0}

    candidates.sort(key=lambda x: x[0])
    dur_ns, i0, i1 = candidates[len(candidates) // 2]
    step_t0 = events[i0][0]
    step_t1 = events[i1][0]
    step_events = events[i0:i1]

    cat_ns: dict[str, int] = defaultdict(int)
    intervals: list[tuple[int, int]] = []
    # Merge adjacent same-category events when very short (<5 us) for clean SVG/HTML rendering
    bars: list[dict[str, Any]] = []
    prev_end = step_t0
    for st, en, nm, _ in step_events:
        if en <= st:
            continue
        cat = classify_kernel(nm, is_llamacpp=is_llamacpp)
        cat_ns[cat] += (en - st)
        intervals.append((st, en))
        gap_us = (st - prev_end) / 1e3
        if gap_us >= 25.0:
            bars.append(
                {
                    "t0_ms": round((prev_end - step_t0) / 1e6, 4),
                    "dur_ms": round(gap_us / 1e3, 4),
                    "cat": "GPU Idle / Host Gap",
                    "name": f"gap ({gap_us:.0f} us)",
                }
            )
        if en > prev_end:
            prev_end = en
        t0_ms = (st - step_t0) / 1e6
        d_ms = (en - st) / 1e6
        if bars and bars[-1]["cat"] == cat and t0_ms - (bars[-1]["t0_ms"] + bars[-1]["dur_ms"]) < 0.008:
            # Coalesce adjacent same-category kernels if separated by <8 us
            bars[-1]["dur_ms"] = round((t0_ms + d_ms) - bars[-1]["t0_ms"], 4)
            bars[-1]["count"] = bars[-1].get("count", 1) + 1
            if d_ms > bars[-1].get("max_dur_ms", 0):
                bars[-1]["name"] = nm[:70]
                bars[-1]["max_dur_ms"] = d_ms
        else:
            bars.append(
                {
                    "t0_ms": round(t0_ms, 4),
                    "dur_ms": round(d_ms, 4),
                    "cat": cat,
                    "name": nm[:70],
                    "count": 1,
                    "max_dur_ms": d_ms,
                }
            )

    if step_t1 - prev_end >= 25_000:
        bars.append(
            {
                "t0_ms": round((prev_end - step_t0) / 1e6, 4),
                "dur_ms": round((step_t1 - prev_end) / 1e6, 4),
                "cat": "GPU Idle / Host Gap",
                "name": f"tail gap ({(step_t1 - prev_end)/1e3:.0f} us)",
            }
        )

    busy_ns = _union_busy_ns(intervals)
    raw_sum = sum(cat_ns.values())
    scale = (busy_ns / raw_sum) if raw_sum > busy_ns and raw_sum > 0 else 1.0
    cat_ms = {c: round(cat_ns[c] * scale / 1e6, 3) for c in CAT_ORDER if cat_ns.get(c, 0) > 0}
    idle_ms = round(max(0, dur_ns - busy_ns) / 1e6, 3)
    if idle_ms > 0:
        cat_ms["GPU Idle / Host Gap"] = idle_ms

    # Strip helper field
    for b in bars:
        b.pop("max_dur_ms", None)

    return {
        "step_ms": round(dur_ns / 1e6, 2),
        "cat_ms": cat_ms,
        "bars": bars,
        "n_kernels": len(step_events),
        "n_steps_detected": len(step_starts),
        "busy_pct": round(100.0 * busy_ns / max(1, dur_ns), 1),
        "median_step_ms_all": round(statistics.median(c[0] for c in candidates) / 1e6, 2),
    }


def analyze_trace(spec: dict[str, str], runs_root: Path) -> dict[str, Any]:
    is_llama = spec["id"].endswith("llamacpp")
    dec_path = runs_root / spec["decode"]
    pre_path = runs_root / spec["prefill16k"]
    out: dict[str, Any] = {"id": spec["id"], "label": spec["label"], "title": spec["title"]}

    if dec_path.exists():
        ev, t0, t1 = load_sqlite_events(dec_path)
        starts = _find_step_starts(ev, is_llamacpp=is_llama)
        dec_start = ev[starts[0]][0] if starts else t0
        out["decode_flame"] = _aggregate_flame(ev, is_llama, t0, t1, decode_start_ns=dec_start)
        out["single_step"] = _extract_single_step(ev, is_llama, starts)
    if pre_path.exists():
        ev, t0, t1 = load_sqlite_events(pre_path)
        flame = _aggregate_flame(ev, is_llama, t0, t1, decode_start_ns=None)
        out["prefill16k_flame"] = flame
        cat_ms: dict[str, float] = {}
        for ch in flame["children"]:
            if ch["name"] == "GPU Idle / Host Gap":
                cat_ms["GPU Idle / Host Gap"] = ch["ms"]
            else:
                for cc in ch.get("children", []):
                    cat_ms[cc["name"]] = round(cat_ms.get(cc["name"], 0.0) + cc["ms"], 3)
        out["prefill16k_cats"] = cat_ms
        out["prefill16k_ms"] = flame["ms"]
    return out


def _svg_stacked_bar_chart(
    title: str,
    subtitle: str,
    rows: list[tuple[str, float, dict[str, float]]],
    unit: str = "ms",
    width: int = 960,
) -> str:
    row_h = 46
    top_pad = 78
    left_pad = 215
    right_pad = 105
    bottom_pad = 76
    height = top_pad + len(rows) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad
    max_val = max((tot for _, tot, _ in rows), default=1.0) * 1.06

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        f'<text x="24" y="34" fill="#f8fafc" font-size="18" font-weight="700">{html.escape(title)}</text>',
        f'<text x="24" y="56" fill="#94a3b8" font-size="12.5">{html.escape(subtitle)}</text>',
    ]

    # Grid lines
    n_ticks = 5
    for i in range(n_ticks + 1):
        val = (max_val / n_ticks) * i
        x = left_pad + (val / max_val) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad - 6}" x2="{x:.1f}" y2="{top_pad + len(rows)*row_h}" stroke="#1e293b" stroke-width="1"/>')
        lbl = f"{val:.0f}" if max_val >= 100 else f"{val:.1f}"
        parts.append(f'<text x="{x:.1f}" y="{top_pad + len(rows)*row_h + 18}" fill="#64748b" font-size="11" text-anchor="middle">{lbl} {unit}</text>')

    for idx, (label, total, cats) in enumerate(rows):
        y = top_pad + idx * row_h + 8
        bh = 28
        parts.append(f'<text x="{left_pad - 12}" y="{y + 18}" fill="#e2e8f0" font-size="13" font-weight="600" text-anchor="end">{html.escape(label)}</text>')
        cx = left_pad
        for cat in CAT_ORDER:
            v = cats.get(cat, 0.0)
            if v <= 0:
                continue
            w = max(0.8, (v / max_val) * plot_w)
            col = CAT_COLORS[cat]
            pct = 100.0 * v / max(1e-6, total)
            parts.append(
                f'<rect x="{cx:.1f}" y="{y}" width="{w:.1f}" height="{bh}" fill="{col}" stroke="#0f172a" stroke-width="0.6" rx="2">'
                f'<title>{html.escape(label)} — {html.escape(cat)}: {v:.2f} {unit} ({pct:.1f}%)</title></rect>'
            )
            if w >= 42:
                parts.append(
                    f'<text x="{cx + w/2:.1f}" y="{y + 18}" fill="#f8fafc" font-size="10.5" font-weight="600" text-anchor="middle">{v:.1f}</text>'
                )
            cx += w
        parts.append(f'<text x="{cx + 8:.1f}" y="{y + 18}" fill="#f8fafc" font-size="12.5" font-weight="700">{total:.1f} {unit}</text>')

    # Legend
    lx, ly = 24, height - 34
    for cat in CAT_ORDER:
        parts.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" fill="{CAT_COLORS[cat]}" rx="2"/>')
        parts.append(f'<text x="{lx + 15}" y="{ly + 10}" fill="#cbd5e1" font-size="10.5">{html.escape(cat)}</text>')
        lx += len(cat) * 6.0 + 30
        if lx > width - 120:
            lx = 24
            ly += 16

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_3090_ab_timeline(t_sm80: dict[str, Any], t_sm86: dict[str, Any], width: int = 1040) -> str:
    s80 = t_sm80["single_step"]
    s86 = t_sm86["single_step"]
    max_ms = max(s80["step_ms"], s86["step_ms"]) * 1.04
    left_pad = 165
    right_pad = 95
    plot_w = width - left_pad - right_pad
    height = 280

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        '<text x="24" y="34" fill="#f8fafc" font-size="18" font-weight="700">RTX 3090 Single Verify Step Timeline: sm_80 PTX vs Native sm_86 (v6)</text>',
        f'<text x="24" y="55" fill="#94a3b8" font-size="12.5">Aligned chronological GPU execution (median steady-state step): {s80["step_ms"]:.2f} ms → {s86["step_ms"]:.2f} ms ({100*(s86["step_ms"]-s80["step_ms"])/s80["step_ms"]:+.1f}%)</text>',
    ]

    # Axis ticks
    step_tick = 5
    t = 0
    while t <= max_ms + 0.1:
        x = left_pad + (t / max_ms) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="78" x2="{x:.1f}" y2="205" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="223" fill="#64748b" font-size="11" text-anchor="middle">{t} ms</text>')
        t += step_tick

    for row_i, (lbl, sub, step) in enumerate(
        [
            ("3090 sm_80 PTX", f"{s80['step_ms']:.2f} ms ({s80['busy_pct']:.0f}% busy)", s80),
            ("3090 sm_86 v6", f"{s86['step_ms']:.2f} ms ({s86['busy_pct']:.0f}% busy)", s86),
        ]
    ):
        y = 92 + row_i * 62
        bh = 38
        parts.append(f'<text x="{left_pad - 12}" y="{y + 16}" fill="#f8fafc" font-size="13" font-weight="700" text-anchor="end">{lbl}</text>')
        parts.append(f'<text x="{left_pad - 12}" y="{y + 32}" fill="#94a3b8" font-size="11" text-anchor="end">{sub}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y}" width="{plot_w:.1f}" height="{bh}" fill="#1e293b" rx="3"/>')
        for b in step["bars"]:
            bx = left_pad + (b["t0_ms"] / max_ms) * plot_w
            bw = max(0.6, (b["dur_ms"] / max_ms) * plot_w)
            col = CAT_COLORS.get(b["cat"], "#64748b")
            parts.append(
                f'<rect x="{bx:.2f}" y="{y}" width="{bw:.2f}" height="{bh}" fill="{col}">'
                f'<title>{html.escape(lbl)} | {b["t0_ms"]:.2f} ms (+{b["dur_ms"]*1000:.0f} us) | {html.escape(b["cat"])}: {html.escape(b["name"])}</title></rect>'
            )
        end_x = left_pad + (step["step_ms"] / max_ms) * plot_w
        parts.append(f'<line x1="{end_x:.1f}" y1="{y-4}" x2="{end_x:.1f}" y2="{y+bh+4}" stroke="#f8fafc" stroke-width="1.5" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{end_x + 8:.1f}" y="{y + 23}" fill="#f8fafc" font-size="12" font-weight="700">{step["step_ms"]:.2f} ms</text>')

    # Delta arrow on bottom row
    x86 = left_pad + (s86["step_ms"] / max_ms) * plot_w
    x80 = left_pad + (s80["step_ms"] / max_ms) * plot_w
    if x80 > x86 + 10:
        parts.append(f'<line x1="{x86:.1f}" y1="196" x2="{x80:.1f}" y2="196" stroke="#34d399" stroke-width="2"/>')
        parts.append(f'<text x="{(x86+x80)/2:.1f}" y="211" fill="#34d399" font-size="11" font-weight="700" text-anchor="middle">{s86["step_ms"]-s80["step_ms"]:.1f} ms saved</text>')

    # Legend
    lx, ly = 24, 248
    for cat in CAT_ORDER:
        parts.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" fill="{CAT_COLORS[cat]}" rx="2"/>')
        parts.append(f'<text x="{lx + 15}" y="{ly + 10}" fill="#cbd5e1" font-size="10.5">{html.escape(cat)}</text>')
        lx += len(cat) * 6.0 + 30

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_16gb_breakdown(runs_root: Path, width: int = 980) -> str:
    rows: list[tuple[str, float, str, str]] = [
        ("C2-v1 (5080, PCIe x4)", 278.2, "#ef4444", "20.3 tok/s | med OOM"),
        ("C3-v2 (5080, Gen4 x16)", 218.1, "#f59e0b", "23.5 tok/s | OOM-free"),
        ("C3-gen5 (5080, Gen5 x16)", 169.7, "#3b8eea", "31.5 tok/s | draft spilled | 98% GSM8K/HE"),
        ("llama.cpp ngl46_ngld99 (4080S)", 149.4, "#8b5cf6", "35.5 / 29.0 steady | Gen4 x16"),
        ("C4-v2c (5080, Gen5, baseline)", 167.3, "#60a5fa", "31.4 tok/s | med clean | 10 KV growths"),
        ("C4-v2a (5080, Gen5, 5L off)", 114.5, "#10b981", "41.5-51.1 tok/s | draft in VRAM | short/reas"),
        ("C4-v2b (5080, Gen5, 4L off)", 106.3, "#059669", "50.8-53.1 tok/s | draft in VRAM | short/reas"),
    ]

    # Auto-append C5-v2 results once pulled
    c5_path = runs_root / "exp-16gb-c5-v2" / "bench.json"
    if c5_path.exists():
        d = json.loads(c5_path.read_text())
        for cfg_key, cfg_label in [
            ("c5a_l46_51", "C5-v2 l46..51 (6L + draft VRAM)"),
            ("c5b_l44_51", "C5-v2 l44..51 (8L + draft VRAM)"),
            ("c5c_mlp_40_51", "C5-v2 MLP 40..51 (all 52 attn VRAM)"),
        ]:
            c = d.get("configs", {}).get(cfg_key, {})
            wl = c.get("workloads", {})
            sc = wl.get("short_cold", {})
            vs = sc.get("vstep_ms")
            if vs is not None:
                ok_flags = [
                    tag
                    for tag, k in [("med", "med_code"), ("16k", "long_ctx_16k"), ("32k", "long_ctx_32k")]
                    if k in wl and "error" not in wl[k] and wl[k].get("vstep_ms") is not None
                ]
                badge = f"{sc.get('tok_s', 0):.1f} tok/s | OK: {','.join(ok_flags) if ok_flags else 'short only'}"
                rows.append((cfg_label, float(vs), "#14b8a6", badge))

    row_h = 44
    top_pad = 78
    left_pad = 250
    right_pad = 235
    bottom_pad = 50
    height = top_pad + len(rows) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad
    max_val = max(r[1] for r in rows) * 1.06

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        '<text x="24" y="34" fill="#f8fafc" font-size="18" font-weight="700">16 GB Partial-VRAM Progression (verify_step_ms — lower is faster)</text>',
        '<text x="24" y="55" fill="#94a3b8" font-size="12.5">Muse-Glimmer-1.5-30B + DFlash-2 on 16 GB consumer GPUs (stock ExecuTorch = OOM / 0 tok/s)</text>',
    ]
    for i in range(6):
        val = (max_val / 5) * i
        x = left_pad + (val / max_val) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad-6}" x2="{x:.1f}" y2="{top_pad + len(rows)*row_h}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top_pad + len(rows)*row_h + 18}" fill="#64748b" font-size="11" text-anchor="middle">{val:.0f} ms</text>')

    for idx, (lbl, vs, col, note) in enumerate(rows):
        y = top_pad + idx * row_h + 8
        w = max(2.0, (vs / max_val) * plot_w)
        parts.append(f'<text x="{left_pad - 12}" y="{y + 18}" fill="#e2e8f0" font-size="12.5" font-weight="600" text-anchor="end">{html.escape(lbl)}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y}" width="{w:.1f}" height="26" fill="{col}" rx="4"/>')
        parts.append(f'<text x="{left_pad + w - 8:.1f}" y="{y + 17}" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="end">{vs:.1f} ms</text>')
        parts.append(f'<text x="{left_pad + w + 10:.1f}" y="{y + 17}" fill="#94a3b8" font-size="11">{html.escape(note)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _render_interactive_html(traces: list[dict[str, Any]]) -> str:
    payload = json.dumps(traces, separators=(",", ":"))
    colors = json.dumps(CAT_COLORS, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>muse-opt Request Flame Graphs &amp; Verify-Step Timelines</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 24px; background: #0b1120; color: #e2e8f0;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  }}
  h1 {{ margin: 0 0 4px 0; font-size: 20px; color: #f8fafc; }}
  .sub {{ margin: 0 0 16px 0; color: #94a3b8; font-size: 13px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }}
  button {{
    background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 6px;
    padding: 6px 12px; font-size: 12.5px; cursor: pointer; font-weight: 600;
  }}
  button:hover {{ background: #334155; }}
  button.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}
  .spacer {{ flex: 1; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }}
  .kpi {{
    background: #111827; border: 1px solid #1e293b; border-radius: 8px;
    padding: 8px 14px; min-width: 140px;
  }}
  .kpi .k {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .v {{ font-size: 17px; color: #f8fafc; font-weight: 700; margin-top: 2px; }}
  .panel {{
    background: #0f172a; border: 1px solid #1e293b; border-radius: 10px;
    padding: 14px 16px; margin-bottom: 18px;
  }}
  .panel h2 {{ margin: 0 0 4px 0; font-size: 14.5px; color: #f8fafc; }}
  .panel .hint {{ font-size: 11.5px; color: #64748b; margin-bottom: 10px; }}
  svg {{ display: block; width: 100%; height: auto; }}
  .frame rect {{ stroke: #0f172a; stroke-width: 0.7; cursor: pointer; }}
  .frame:hover rect {{ stroke: #f8fafc; stroke-width: 1.2; }}
  .frame text {{ pointer-events: none; fill: #f8fafc; font-size: 11px; font-weight: 500; }}
  #tip {{
    position: fixed; pointer-events: none; display: none; z-index: 99;
    background: #020617ee; border: 1px solid #475569; border-radius: 7px;
    padding: 8px 10px; font-size: 12px; color: #f8fafc; max-width: 380px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: #cbd5e1; margin-top: 10px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .sw {{ width: 11px; height: 11px; border-radius: 2px; display: inline-block; }}
</style>
</head>
<body>
<h1>muse-opt Interactive Request Flame Graphs</h1>
<p class="sub">Generated directly from real <code>nsys</code> SQLite kernel traces. Click any flame frame to zoom; click the top root bar or Reset Zoom to zoom out.</p>

<div class="toolbar" id="tabs"></div>
<div class="toolbar">
  <button id="mode-decode" class="active">Decode Request Trace</button>
  <button id="mode-prefill">16k Prefill Trace</button>
  <span class="spacer"></span>
  <button id="reset-zoom">Reset Zoom</button>
</div>
<div class="kpis" id="kpis"></div>

<div class="panel">
  <h2 id="fg-title">Hierarchical Request Flame Graph</h2>
  <div class="hint">Width = GPU time share inside trace span. Level 0 = Total, Level 1 = Phase, Level 2 = Category, Level 3 = Exact Kernel.</div>
  <svg id="fg" viewBox="0 0 1200 180"></svg>
  <div class="legend" id="legend"></div>
</div>

<div class="panel" id="tl-panel">
  <h2 id="tl-title">Chronological Single Verify Step Timeline</h2>
  <div class="hint">Median steady-state verify step, microsecond-by-microsecond. Hover bars to inspect kernel bursts and GPU idle/host gaps.</div>
  <svg id="tl" viewBox="0 0 1200 150"></svg>
</div>

<div id="tip"></div>

<script>
const TRACES = {payload};
const COLORS = {colors};
const SVG_NS = "http://www.w3.org/2000/svg";
let activeIdx = 1 < TRACES.length ? 1 : 0; // default 3090 sm_86 v6
let mode = "decode";
let zoomNode = null;

function el(tag, attrs, parent) {{
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}}

const tip = document.getElementById("tip");
function showTip(ev, html) {{
  tip.innerHTML = html;
  tip.style.display = "block";
  const x = Math.min(window.innerWidth - 390, ev.clientX + 14);
  const y = Math.min(window.innerHeight - 100, ev.clientY + 14);
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}

function renderLegend() {{
  const leg = document.getElementById("legend");
  leg.innerHTML = "";
  for (const [k, v] of Object.entries(COLORS)) {{
    const s = document.createElement("span");
    s.innerHTML = `<i class="sw" style="background:${{v}}"></i>${{k}}`;
    leg.appendChild(s);
  }}
}}

function renderTabs() {{
  const tb = document.getElementById("tabs");
  tb.innerHTML = "";
  TRACES.forEach((t, i) => {{
    const b = document.createElement("button");
    b.textContent = t.label;
    if (i === activeIdx) b.className = "active";
    b.onclick = () => {{ activeIdx = i; zoomNode = null; render(); }};
    tb.appendChild(b);
  }});
  document.getElementById("mode-decode").className = mode === "decode" ? "active" : "";
  document.getElementById("mode-prefill").className = mode === "prefill" ? "active" : "";
}}

function renderKPIs(t, flame) {{
  const k = document.getElementById("kpis");
  const s = t.single_step || {{}};
  const items = [
    ["Config", t.label],
    ["Trace Span", flame.ms.toFixed(1) + " ms"],
    ["GPU Busy", flame.busy_pct.toFixed(1) + "%"],
    ["Kernels", flame.raw_kernels.toLocaleString()],
    ["Median Verify Step", s.step_ms ? s.step_ms.toFixed(2) + " ms" : "n/a"],
    ["Kernels / Step", s.n_kernels ? s.n_kernels.toLocaleString() : "n/a"],
  ];
  k.innerHTML = items.map(([a, b]) => `<div class="kpi"><div class="k">${{a}}</div><div class="v">${{b}}</div></div>`).join("");
}}

function renderFlame(root, fullTotal) {{
  const svg = document.getElementById("fg");
  svg.innerHTML = "";
  const W = 1200, rowH = 26, padY = 8;
  const target = zoomNode || root;
  const total = Math.max(1e-6, target.ms);

  function drawNode(node, depth, x, w) {{
    if (w < 0.7) return depth;
    const y = padY + depth * (rowH + 3);
    const g = el("g", {{class: "frame"}}, svg);
    el("rect", {{x, y, width: w, height: rowH, rx: 2, fill: node.color || "#64748b"}}, g);
    if (w > 48) {{
      const pct = ((node.ms / fullTotal) * 100).toFixed(1);
      const maxChars = Math.max(4, Math.floor((w - 10) / 6.3));
      let label = `${{node.name}} (${{node.ms.toFixed(1)}} ms, ${{pct}}%)`;
      if (label.length > maxChars) label = node.name.slice(0, maxChars - 1) + "…";
      const tx = el("text", {{x: x + 5, y: y + 17}}, g);
      tx.textContent = label;
    }}
    g.addEventListener("mousemove", ev => {{
      const pctFull = ((node.ms / fullTotal) * 100).toFixed(2);
      const pctZoom = ((node.ms / total) * 100).toFixed(2);
      let info = `<b>${{node.name}}</b><br>${{node.ms.toFixed(3)}} ms (${{pctFull}}% of trace`;
      if (zoomNode) info += `, ${{pctZoom}}% of zoom`;
      info += `)`;
      if (node.calls) info += `<br>${{node.calls.toLocaleString()}} calls`;
      if (node.avg_us) info += ` • avg ${{node.avg_us.toFixed(1)}} µs`;
      showTip(ev, info);
    }});
    g.addEventListener("mouseleave", hideTip);
    g.addEventListener("click", () => {{
      if (node === root || node === zoomNode) zoomNode = null;
      else zoomNode = node;
      render();
    }});
    let maxD = depth;
    let cx = x;
    for (const ch of (node.children || [])) {{
      const cw = (ch.ms / total) * w;
      const d = drawNode(ch, depth + 1, cx, cw);
      if (d > maxD) maxD = d;
      cx += cw;
    }}
    return maxD;
  }}

  const maxDepth = drawNode(target, 0, 0, W);
  const H = padY * 2 + (maxDepth + 1) * (rowH + 3);
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
}}

function renderTimeline(t) {{
  const panel = document.getElementById("tl-panel");
  const s = t.single_step;
  if (!s || !s.bars || !s.bars.length || mode !== "decode") {{
    panel.style.display = "none";
    return;
  }}
  panel.style.display = "block";
  document.getElementById("tl-title").textContent =
    `Chronological Single Verify Step — ${{t.title}} (${{s.step_ms.toFixed(2)}} ms, ${{s.busy_pct.toFixed(1)}}% GPU busy, ${{s.n_kernels}} kernels)`;
  const svg = document.getElementById("tl");
  svg.innerHTML = "";
  const W = 1200, L = 16, R = 16, plotW = W - L - R, y = 26, bh = 56;
  const maxMs = Math.max(1e-3, s.step_ms);

  // Ticks
  const tickStep = maxMs > 30 ? 5 : 2;
  for (let ms = 0; ms <= maxMs + 0.01; ms += tickStep) {{
    const tx = L + (ms / maxMs) * plotW;
    el("line", {{x1: tx, y1: y - 6, x2: tx, y2: y + bh + 6, stroke: "#1e293b", "stroke-width": 1}}, svg);
    const lbl = el("text", {{x: tx, y: y + bh + 22, fill: "#64748b", "font-size": 11, "text-anchor": "middle"}}, svg);
    lbl.textContent = ms + " ms";
  }}
  el("rect", {{x: L, y, width: plotW, height: bh, rx: 4, fill: "#1e293b"}}, svg);
  for (const b of s.bars) {{
    const bx = L + (b.t0_ms / maxMs) * plotW;
    const bw = Math.max(0.7, (b.dur_ms / maxMs) * plotW);
    const r = el("rect", {{x: bx, y, width: bw, height: bh, fill: COLORS[b.cat] || "#64748b"}}, svg);
    r.style.cursor = "crosshair";
    r.addEventListener("mousemove", ev => {{
      let txt = `<b>${{b.cat}}</b><br>t = ${{b.t0_ms.toFixed(3)}} ms • dur = ${{(b.dur_ms*1000).toFixed(1)}} µs`;
      if (b.count && b.count > 1) txt += ` (${{b.count}} kernels merged)`;
      txt += `<br><code>${{b.name}}</code>`;
      showTip(ev, txt);
    }});
    r.addEventListener("mouseleave", hideTip);
  }}
  svg.setAttribute("viewBox", `0 0 ${{W}} 122`);
}}

function render() {{
  renderTabs();
  const t = TRACES[activeIdx];
  const flame = mode === "decode" ? t.decode_flame : t.prefill16k_flame;
  if (!flame) return;
  document.getElementById("fg-title").textContent =
    `${{mode === "decode" ? "Full Decode Request" : "16k Prefill"}} Flame Graph — ${{t.title}}`;
  renderKPIs(t, flame);
  renderFlame(flame, flame.ms);
  renderTimeline(t);
}}

document.getElementById("mode-decode").onclick = () => {{ mode = "decode"; zoomNode = null; render(); }};
document.getElementById("mode-prefill").onclick = () => {{ mode = "prefill"; zoomNode = null; render(); }};
document.getElementById("reset-zoom").onclick = () => {{ zoomNode = null; render(); }};
renderLegend();
render();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces = []
    for spec in TRACES:
        dec = args.runs_root / spec["decode"]
        pre = args.runs_root / spec["prefill16k"]
        if not dec.exists() and not pre.exists():
            print(f"[gen_flamegraphs] skipping {spec['id']} (missing sqlite)")
            continue
        t = analyze_trace(spec, args.runs_root)
        traces.append(t)
        ss = t.get("single_step", {})
        print(
            f"[gen_flamegraphs] {spec['id']:14s}: decode_span={t.get('decode_flame',{}).get('ms',0):.1f} ms "
            f"step={ss.get('step_ms',0):.2f} ms ({ss.get('n_steps_detected',0)} steps, {ss.get('busy_pct',0):.1f}% busy) "
            f"prefill16k={t.get('prefill16k_ms',0):.1f} ms"
        )

    # 1. Interactive HTML viewer
    html_path = args.out_dir / "request_flamegraph.html"
    html_path.write_text(_render_interactive_html(traces), encoding="utf-8")

    # 2. Verify-step stacked bar comparison SVG
    step_rows = [
        (t["label"], t["single_step"]["step_ms"], t["single_step"]["cat_ms"])
        for t in traces
        if t.get("single_step", {}).get("step_ms", 0) > 0
    ]
    (args.out_dir / "verify_step_comparison.svg").write_text(
        _svg_stacked_bar_chart(
            "Single Speculative Verify Step Breakdown (ms — lower is faster)",
            "Median steady-state verify step extracted directly from nsys CUPTI SQLite traces (Target 52L + Verify + Drafter 5L)",
            step_rows,
        ),
        encoding="utf-8",
    )

    # 3. 16k prefill stacked bar comparison SVG
    pre_rows = [
        (t["label"], t["prefill16k_ms"], t["prefill16k_cats"])
        for t in traces
        if t.get("prefill16k_ms", 0) > 0
    ]
    (args.out_dir / "prefill16k_comparison.svg").write_text(
        _svg_stacked_bar_chart(
            "16k Prefill Breakdown (ms — lower is faster)",
            "Full 16k-token prefill trace extracted directly from nsys CUPTI SQLite traces",
            pre_rows,
        ),
        encoding="utf-8",
    )

    # 4. Aligned 3090 sm_80 vs sm_86 single-step timeline SVG
    by_id = {t["id"]: t for t in traces}
    if "3090_sm80" in by_id and "3090_sm86" in by_id:
        (args.out_dir / "single_step_3090_ab.svg").write_text(
            _svg_3090_ab_timeline(by_id["3090_sm80"], by_id["3090_sm86"]),
            encoding="utf-8",
        )

    # 5. 16 GB partial-VRAM progression SVG (auto-includes exp-16gb-c5-v2 if present)
    (args.out_dir / "16gb_step_breakdown.svg").write_text(
        _svg_16gb_breakdown(args.runs_root),
        encoding="utf-8",
    )

    print(f"[gen_flamegraphs] wrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
