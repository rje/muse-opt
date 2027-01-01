#!/usr/bin/env python3
"""Audit and summarize verified benchmark JSON artifacts for docs/index.html and README.md.

Prevents hand-editing drift (such as mislabeling retired v3.0.0 `nvidia/Qwen3-30B-A3B-FP4`
numbers as `Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4`) by generating a canonical
JSON summary directly from verified release gate, 16K coding-agent replay, SWE-bench,
and Vast.ai sweep artifacts.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_verified_summary(runs_root: pathlib.Path) -> dict[str, Any]:
    local_dir = runs_root / "local-5080"
    out: dict[str, Any] = {
        "release_gate": None,
        "coding_agent_16k": {},
        "swebench_30": {},
    }

    for cand in ("v330_release_gate.json", "v320_release_gate_4model_final.json"):
        p = local_dir / cand
        if p.is_file():
            raw = load_json(p)
            out["release_gate"] = {
                "file": str(p),
                "timestamp_utc": raw.get("timestamp_utc"),
                "all_pass": raw.get("all_pass"),
                "models": {
                    r["preset"]: {
                        "all_pass": r.get("all_pass"),
                        "decode_tok_s": (r.get("gates", {}).get("perf_and_memory") or {}).get("decode_tok_s"),
                        "peak_vram_mib": (r.get("gates", {}).get("perf_and_memory") or {}).get("peak_vram_mib"),
                        "peak_rss_mib": (r.get("gates", {}).get("perf_and_memory") or {}).get("peak_rss_mib"),
                    }
                    for r in raw.get("results") or []
                },
            }
            break

    for ca_dir_name in ("v330_coding_agent", "v320_coding_agent"):
        ca_dir = local_dir / ca_dir_name
        if ca_dir.is_dir():
            for preset in ("glimmer15", "qwen4", "gemma4", "qwen3-coder"):
                p = ca_dir / f"{preset}.json"
                if p.is_file():
                    raw = load_json(p)
                    s = raw.get("summary") or {}
                    out["coding_agent_16k"][preset] = {
                        "file": str(p),
                        "wall_s": s.get("total_wall_s"),
                        "cache_hit_ratio": s.get("overall_cache_hit_ratio"),
                        "cold_ttft_ms": s.get("cold_turn_ttft_ms"),
                        "cached_ttft_p50_ms": s.get("cached_turns_ttft_p50_ms"),
                        "overall_decode_tok_s": s.get("overall_decode_tok_s"),
                        "edit_decode_tok_s": s.get("edit_decode_tok_s"),
                        "peak_vram_mib": s.get("peak_vram_mib"),
                    }
            if out["coding_agent_16k"]:
                break

    for sb_dir_name in ("v330_swebench", "v320_swebench"):
        sb_dir = local_dir / sb_dir_name
        if sb_dir.is_dir():
            for sub in sorted(sb_dir.iterdir()):
                sp = sub / "swebench_summary.json"
                if sp.is_file():
                    raw = load_json(sp)
                    out["swebench_30"][sub.name] = {
                        "file": str(sp),
                        "model": raw.get("model"),
                        "count": raw.get("count"),
                        "step_limit": raw.get("step_limit"),
                        "resolved": (raw.get("eval") or {}).get("resolved"),
                        "avg_steps": raw.get("avg_steps"),
                        "median_wall_s": raw.get("median_wall_s"),
                        "avg_wall_s": raw.get("avg_wall_s"),
                        "exit_status_counts": raw.get("exit_status_counts"),
                        "health_warnings": raw.get("health_warnings"),
                    }
            if out["swebench_30"]:
                break

    return out


def check_site_integrity(index_html: pathlib.Path) -> list[str]:
    text = index_html.read_text(encoding="utf-8")
    issues: list[str] = []
    if "Qwen3-30B-A3B," in text:
        issues.append("docs/index.html meta description still references retired 'Qwen3-30B-A3B' instead of 'Qwen3-Coder-30B-A3B'")
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="/mnt/data/smiddy/runs")
    ap.add_argument("--index-html", default=str(REPO_ROOT / "docs/index.html"))
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if site integrity issues are found")
    args = ap.parse_args()

    summary = collect_verified_summary(pathlib.Path(args.runs_root))
    issues = check_site_integrity(pathlib.Path(args.index_html))
    summary["site_integrity_issues"] = issues

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[site-data] wrote {out_p}")
    else:
        print(json.dumps(summary, indent=2))

    if args.check and issues:
        for i in issues:
            print(f"[site-data] FAIL: {i}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
