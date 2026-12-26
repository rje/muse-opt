#!/usr/bin/env python3
"""Parse an Nsight Systems SQLite export into structured kernel + DMA overlap JSON."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sqlite3
import statistics
from typing import Any

# Ordered rules: first match wins.
CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("gate_up", re.compile(r"gate_up|gated_gemm|nvfp4_bf16_gated|fused_activation", re.I)),
    ("lm_head", re.compile(r"lm_head|mxfp8", re.I)),
    ("qkv_o_w4a16", re.compile(r"w4a16|f16x2|nvfp4_w4a16|small_m", re.I)),
    (
        "down_proj",
        re.compile(r"down_proj|nvfp4_small_m|nvfp4_gemm|cutlass.*nvfp4|gemm_fp4", re.I),
    ),
    ("sdpa_tree_or_varlen", re.compile(r"sdpa_varlen|flash_attn|sdpa", re.I)),
    ("tidal_or_xattn_select", re.compile(r"tidal|xattn|topk|block_select", re.I)),
    (
        "draft_or_verify",
        re.compile(r"dflash|draft|verify_argmax|verify_gumbel|sample", re.I),
    ),
    (
        "norm_rope_kv",
        re.compile(
            r"rmsnorm|rms_norm|rope|rotary|kv_cache|kv_write|copy_kv|scatter|index_put",
            re.I,
        ),
    ),
    ("quant_act", re.compile(r"quant|silu|swiglu|fp4_quant", re.I)),
    ("triton_other", re.compile(r"triton_", re.I)),
]


def categorize_kernel(name: str) -> str:
    for cat, pat in CATEGORY_RULES:
        if pat.search(name):
            return cat
    return "other"


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def union_ns(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _clip_window(
    rows: list[tuple[int, int, Any]], win_lo: int, win_hi: int
) -> list[tuple[int, int, Any]]:
    out = []
    for s, e, payload in rows:
        if e <= win_lo or s >= win_hi:
            continue
        out.append((max(s, win_lo), min(e, win_hi), payload))
    return out


def _compute_stats(
    kernels: list[tuple[int, int, str, str, tuple[int, int, int], tuple[int, int, int]]],
    memcpys: list[tuple[int, int, int, int]],
    memsets: list[tuple[int, int]],
    syncs: list[tuple[int, int]],
    win_lo: int | None = None,
    win_hi: int | None = None,
    top_n: int = 30,
) -> dict[str, Any]:
    if win_lo is not None and win_hi is not None:
        k_rows = [
            (max(s, win_lo), min(e, win_hi), nm, sn, g, b)
            for s, e, nm, sn, g, b in kernels
            if e > win_lo and s < win_hi
        ]
        m_rows = [
            (max(s, win_lo), min(e, win_hi), ck, bt)
            for s, e, ck, bt in memcpys
            if e > win_lo and s < win_hi
        ]
        ms_rows = [
            (max(s, win_lo), min(e, win_hi))
            for s, e in memsets
            if e > win_lo and s < win_hi
        ]
        sy_rows = [
            (max(s, win_lo), min(e, win_hi))
            for s, e in syncs
            if e > win_lo and s < win_hi
        ]
        t_min, t_max = win_lo, win_hi
    else:
        k_rows = kernels
        m_rows = memcpys
        ms_rows = memsets
        sy_rows = syncs
        all_starts = [s for s, *_ in k_rows] + [s for s, *_ in m_rows] + [s for s, _ in ms_rows]
        all_ends = [e for _, e, *_ in k_rows] + [e for _, e, *_ in m_rows] + [e for _, e in ms_rows]
        if not all_starts:
            return {
                "capture_wall_ms": 0.0,
                "kernel_count": 0,
                "compute_union_ms": 0.0,
                "all_gpu_union_ms": 0.0,
                "gpu_busy_pct": 0.0,
                "gpu_idle_gap_ms": 0.0,
                "h2d_memcpy_union_ms": 0.0,
                "d2h_memcpy_union_ms": 0.0,
                "d2d_memcpy_union_ms": 0.0,
                "h2d_exposed_stall_ms": 0.0,
                "h2d_overlap_pct": 0.0,
                "categories": {},
                "memcpy_breakdown": {},
                "top_kernels": [],
            }
        t_min = min(all_starts)
        t_max = max(all_ends)

    capture_wall_ms = (t_max - t_min) / 1e6

    compute_iv = [(s, e) for s, e, *_ in k_rows]
    h2d_iv = [(s, e) for s, e, ck, _ in m_rows if ck == 1]
    d2h_iv = [(s, e) for s, e, ck, _ in m_rows if ck == 2]
    d2d_iv = [(s, e) for s, e, ck, _ in m_rows if ck == 8]
    all_iv = compute_iv + [(s, e) for s, e, *_ in m_rows] + ms_rows

    compute_ns = union_ns(compute_iv)
    h2d_ns = union_ns(h2d_iv)
    d2h_ns = union_ns(d2h_iv)
    d2d_ns = union_ns(d2d_iv)
    all_gpu_ns = union_ns(all_iv)
    compute_plus_h2d_ns = union_ns(compute_iv + h2d_iv)
    h2d_exposed_ns = max(0, compute_plus_h2d_ns - compute_ns)
    h2d_overlap_pct = (
        100.0 * (1.0 - h2d_exposed_ns / h2d_ns) if h2d_ns > 0 else 0.0
    )
    idle_gap_ns = max(0, (t_max - t_min) - all_gpu_ns)

    # Per-kernel and per-category aggregation (summed durations, not union).
    per_kernel: dict[str, dict[str, Any]] = {}
    per_cat: dict[str, dict[str, Any]] = {}
    total_kernel_ns = 0
    for s, e, nm, sn, grid, block in k_rows:
        dur = e - s
        if dur <= 0:
            continue
        total_kernel_ns += dur
        cat = categorize_kernel(nm)
        ent = per_kernel.get(nm)
        if ent is None:
            ent = {
                "name": nm,
                "short_name": sn,
                "category": cat,
                "durs_ns": [],
                "total_ns": 0,
                "grid": list(grid),
                "block": list(block),
            }
            per_kernel[nm] = ent
        ent["durs_ns"].append(dur)
        ent["total_ns"] += dur

        c_ent = per_cat.get(cat)
        if c_ent is None:
            c_ent = {"count": 0, "total_ns": 0}
            per_cat[cat] = c_ent
        c_ent["count"] += 1
        c_ent["total_ns"] += dur

    top_kernels = []
    for ent in sorted(per_kernel.values(), key=lambda x: x["total_ns"], reverse=True)[:top_n]:
        durs = ent["durs_ns"]
        cnt = len(durs)
        tot_ms = ent["total_ns"] / 1e6
        top_kernels.append(
            {
                "name": ent["name"],
                "short_name": ent["short_name"],
                "category": ent["category"],
                "count": cnt,
                "total_ms": round(tot_ms, 4),
                "avg_us": round((ent["total_ns"] / cnt) / 1e3, 2),
                "med_us": round(statistics.median(durs) / 1e3, 2),
                "pct_of_compute": round(
                    100.0 * ent["total_ns"] / total_kernel_ns if total_kernel_ns else 0.0, 2
                ),
                "grid": ent["grid"],
                "block": ent["block"],
            }
        )

    categories = {
        cat: {
            "count": v["count"],
            "total_ms": round(v["total_ns"] / 1e6, 4),
            "pct_of_compute": round(
                100.0 * v["total_ns"] / total_kernel_ns if total_kernel_ns else 0.0, 2
            ),
        }
        for cat, v in sorted(per_cat.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)
    }

    # Memcpy breakdown by copyKind.
    kind_names = {1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA", 6: "AtoD", 7: "DtoA", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
    mc_agg: dict[str, dict[str, Any]] = {}
    for s, e, ck, bt in m_rows:
        lbl = kind_names.get(ck, f"kind_{ck}")
        d = mc_agg.setdefault(lbl, {"count": 0, "bytes": 0, "total_ns": 0, "ivs": []})
        d["count"] += 1
        d["bytes"] += bt or 0
        d["total_ns"] += max(0, e - s)
        d["ivs"].append((s, e))

    memcpy_breakdown = {}
    for lbl, d in sorted(mc_agg.items()):
        u_ns = union_ns(d["ivs"])
        bw_gbs = (d["bytes"] / (d["total_ns"] / 1e9) / 1e9) if d["total_ns"] > 0 else 0.0
        union_bw_gbs = (d["bytes"] / (u_ns / 1e9) / 1e9) if u_ns > 0 else 0.0
        memcpy_breakdown[lbl] = {
            "count": d["count"],
            "bytes": d["bytes"],
            "mb": round(d["bytes"] / (1024 * 1024), 2),
            "total_ms": round(d["total_ns"] / 1e6, 4),
            "union_ms": round(u_ns / 1e6, 4),
            "sum_bw_gb_s": round(bw_gbs, 2),
            "union_bw_gb_s": round(union_bw_gbs, 2),
        }

    return {
        "capture_wall_ms": round(capture_wall_ms, 4),
        "kernel_count": len(k_rows),
        "total_kernel_sum_ms": round(total_kernel_ns / 1e6, 4),
        "compute_union_ms": round(compute_ns / 1e6, 4),
        "all_gpu_union_ms": round(all_gpu_ns / 1e6, 4),
        "gpu_idle_gap_ms": round(idle_gap_ns / 1e6, 4),
        "gpu_busy_pct": round(
            100.0 * all_gpu_ns / (t_max - t_min) if t_max > t_min else 0.0, 2
        ),
        "h2d_memcpy_union_ms": round(h2d_ns / 1e6, 4),
        "d2h_memcpy_union_ms": round(d2h_ns / 1e6, 4),
        "d2d_memcpy_union_ms": round(d2d_ns / 1e6, 4),
        "h2d_exposed_stall_ms": round(h2d_exposed_ns / 1e6, 4),
        "h2d_overlap_pct": round(h2d_overlap_pct, 2),
        "sync_count": len(sy_rows),
        "sync_union_ms": round(union_ns(sy_rows) / 1e6, 4),
        "categories": categories,
        "memcpy_breakdown": memcpy_breakdown,
        "top_kernels": top_kernels,
    }


def analyze_sqlite(sqlite_path: str | pathlib.Path, top_n: int = 30) -> dict[str, Any]:
    conn = sqlite3.connect(str(sqlite_path))
    try:
        kernels: list[tuple[int, int, str, str, tuple[int, int, int], tuple[int, int, int]]] = []
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL") and _table_exists(conn, "StringIds"):
            cols = {
                r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
            }
            has_grid = {"gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"}.issubset(cols)
            grid_sql = (
                "k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ"
                if has_grid
                else "0, 0, 0, 0, 0, 0"
            )
            short_sql = "COALESCE(s2.value, s1.value, '')" if "shortName" in cols else "COALESCE(s1.value, '')"
            join_short = "LEFT JOIN StringIds s2 ON k.shortName = s2.id" if "shortName" in cols else ""
            q = f"""
                SELECT k.start, k.end, COALESCE(s1.value, ''), {short_sql}, {grid_sql}
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                LEFT JOIN StringIds s1 ON k.demangledName = s1.id
                {join_short}
                WHERE k.end > k.start
            """
            for r in conn.execute(q).fetchall():
                s, e, dm, sn, gx, gy, gz, bx, by, bz = r
                kernels.append((int(s), int(e), str(dm), str(sn), (gx, gy, gz), (bx, by, bz)))

        memcpys: list[tuple[int, int, int, int]] = []
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            for s, e, ck, bt in conn.execute(
                "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > start"
            ).fetchall():
                memcpys.append((int(s), int(e), int(ck), int(bt or 0)))

        memsets: list[tuple[int, int]] = []
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMSET"):
            for s, e in conn.execute(
                "SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE end > start"
            ).fetchall():
                memsets.append((int(s), int(e)))

        syncs: list[tuple[int, int]] = []
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
            for s, e in conn.execute(
                "SELECT start, end FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION WHERE end > start"
            ).fetchall():
                syncs.append((int(s), int(e)))
    finally:
        conn.close()

    full = _compute_stats(kernels, memcpys, memsets, syncs, top_n=top_n)

    all_starts = [s for s, *_ in kernels] + [s for s, *_ in memcpys] + [s for s, _ in memsets]
    all_ends = [e for _, e, *_ in kernels] + [e for _, e, *_ in memcpys] + [e for _, e in memsets]
    if all_starts:
        t0, t1 = min(all_starts), max(all_ends)
        span = t1 - t0
        mid_lo = t0 + int(span * 0.10)
        mid_hi = t0 + int(span * 0.90)
        mid80 = _compute_stats(kernels, memcpys, memsets, syncs, win_lo=mid_lo, win_hi=mid_hi, top_n=top_n)
    else:
        mid80 = full

    return {
        "sqlite_path": str(sqlite_path),
        "full": full,
        "mid80": mid80,
    }


def print_summary(report: dict[str, Any], label: str = "") -> None:
    f = report["full"]
    m = report["mid80"]
    hdr = f"=== nsys analysis {label} ===" if label else "=== nsys analysis ==="
    print(hdr)
    print(
        f"  FULL : wall={f['capture_wall_ms']:.2f}ms  compute_u={f['compute_union_ms']:.2f}ms  "
        f"all_gpu_u={f['all_gpu_union_ms']:.2f}ms ({f['gpu_busy_pct']:.1f}% busy)  "
        f"idle={f['gpu_idle_gap_ms']:.2f}ms  kernels={f['kernel_count']}"
    )
    if f["h2d_memcpy_union_ms"] > 0 or f["d2h_memcpy_union_ms"] > 0:
        print(
            f"  DMA  : h2d_u={f['h2d_memcpy_union_ms']:.2f}ms  h2d_exposed={f['h2d_exposed_stall_ms']:.2f}ms "
            f"({f['h2d_overlap_pct']:.1f}% overlapped)  d2h_u={f['d2h_memcpy_union_ms']:.2f}ms  "
            f"d2d_u={f['d2d_memcpy_union_ms']:.2f}ms"
        )
    print(
        f"  MID80: wall={m['capture_wall_ms']:.2f}ms  compute_u={m['compute_union_ms']:.2f}ms  "
        f"h2d_exposed={m['h2d_exposed_stall_ms']:.2f}ms ({m['h2d_overlap_pct']:.1f}% overlap)  "
        f"idle={m['gpu_idle_gap_ms']:.2f}ms"
    )
    print("  Categories (FULL):")
    for cat, v in f["categories"].items():
        print(f"    {cat:22s} {v['total_ms']:9.2f} ms  ({v['pct_of_compute']:5.1f}%)  n={v['count']}")
    print("  Top 15 Kernels (FULL):")
    for k in f["top_kernels"][:15]:
        sn = k["short_name"] or k["name"]
        if len(sn) > 62:
            sn = sn[:59] + "..."
        print(
            f"    {k['total_ms']:8.2f} ms ({k['pct_of_compute']:5.1f}%)  "
            f"n={k['count']:5d}  avg={k['avg_us']:7.1f}us  [{k['category']}] {sn}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sqlite", help="Path to nsys-exported SQLite DB")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--label", default="", help="Optional label for summary stdout")
    ap.add_argument("--top-n", type=int, default=30, help="Number of top kernels to emit")
    args = ap.parse_args()

    report = analyze_sqlite(args.sqlite, top_n=args.top_n)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(report, label=args.label or pathlib.Path(args.sqlite).stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
