#!/usr/bin/env python3
"""End-to-end multi-turn, prefix-cached coding-agent benchmark for muse-inference.

Simulates a realistic 6-turn coding-agent session on a persistent conversation with
server prefix caching ON:
  Turn 1 (cold_load)     : loads ~initial_tokens of real repo Python files + task
  Turn 2 (tool_analysis) : appends ~1,500 tokens of grep / inspection output
  Turn 3 (code_edit)     : asks for a concrete ~80-line module refactor (1,024 tok out)
  Turn 4 (tool_analysis) : appends ~1,500 tokens of pytest failure trace + second file
  Turn 5 (code_edit)     : asks to patch the bug and add unit tests (1,024 tok out)
  Turn 6 (summary)       : appends ~800 tokens of passing test output (384 tok out)

Stdlib-only core (reuses streaming/session helpers from scripts/bench_muse.py).

Usage:
  python3 scripts/bench_coding_agent.py --base-url http://127.0.0.1:8000 \
      --repo-dir . --initial-tokens 16000 --out agent_run.json
  python3 scripts/bench_coding_agent.py --compare baseline.json candidate.json
  python3 scripts/bench_coding_agent.py --dry-run --out /tmp/agent_dry.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from bench_muse import (  # noqa: E402
    PeakVramSampler,
    _make_filler_code,
    _percentile,
    close_session,
    query_gpu_info,
    stream_chat_completion,
)


def _approx_tokens(text: str) -> int:
    # Conservative code heuristic (~3.5 chars/token)
    return max(1, int(len(text) / 3.5))


def load_repo_chunks(repo_dir: str | Path | None, target_tokens: int) -> tuple[list[tuple[str, str]], str]:
    """Deterministically pack real Python files from repo_dir (with built-in fallback)."""
    chunks: list[tuple[str, str]] = []
    total = 0
    source = "fallback"
    if repo_dir is not None:
        root = Path(repo_dir)
        if root.is_dir():
            py_files = sorted(
                p for p in root.rglob("*.py")
                if not any(part in {".git", "__pycache__", ".venv", "venv", "build", "dist", "node_modules"} for part in p.parts)
            )
            for p in py_files:
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(txt) < 200:
                    continue
                rel = str(p.relative_to(root))
                chunks.append((rel, txt))
                total += _approx_tokens(txt)
                if total >= target_tokens + 6000:
                    break
            if chunks:
                source = "repo"
    if not chunks:
        chunks.append(("synthetic_repo_a.py", _make_filler_code(target_tokens + 1000, seed_offset=20)))
        chunks.append(("synthetic_repo_b.py", _make_filler_code(4000, seed_offset=21)))
    return chunks, source


def _pack_up_to(chunks: list[tuple[str, str]], start_idx: int, target_tokens: int) -> tuple[str, int, str]:
    parts: list[str] = []
    toks = 0
    idx = start_idx
    first_rel = chunks[idx % len(chunks)][0]
    while toks < target_tokens:
        rel, txt = chunks[idx % len(chunks)]
        remaining_chars = max(400, int((target_tokens - toks) * 3.5))
        body = txt[:remaining_chars]
        parts.append(f"### File: {rel}\n```python\n{body}\n```")
        toks += _approx_tokens(body)
        idx += 1
        if idx >= start_idx + max(1, len(chunks) * 8):
            break
    return "\n\n".join(parts), idx, first_rel


def build_agent_turns(
    repo_dir: str | Path | None = None,
    initial_tokens: int = 16000,
    n_turns: int = 6,
    nonce: str | None = None,
) -> tuple[list[dict], str]:
    """Build realistic growing multi-turn coding-agent turn specifications."""
    chunks, source = load_repo_chunks(repo_dir, initial_tokens)
    repo_blob, idx, primary_file = _pack_up_to(chunks, 0, initial_tokens)
    tool_blob_1, idx, second_file = _pack_up_to(chunks, idx, 1500)
    tool_blob_2, idx, third_file = _pack_up_to(chunks, idx, 1500)
    extra_check, _, _ = _pack_up_to(chunks, idx, 700)

    prefix = f"[agent-session:{nonce}]\n" if nonce else ""
    edit_target = chunks[0][1][:2400]

    all_turns = [
        {
            "turn": 1,
            "kind": "cold_load",
            "max_tokens": 512,
            "user": (
                f"{prefix}You are a coding agent working in a Python repository. "
                f"Review the files below, summarize the architecture around `{primary_file}`, "
                "and list two potential bugs or edge cases to inspect first.\n\n"
                f"{repo_blob}"
            ),
        },
        {
            "turn": 2,
            "kind": "tool_analysis",
            "max_tokens": 512,
            "user": (
                f"TOOL OUTPUT (`rg -n 'def |class ' && sed -n '1,160p' {second_file}`):\n\n"
                f"{tool_blob_1}\n\n"
                "Based on this inspection, describe the exact edit plan before modifying code."
            ),
        },
        {
            "turn": 3,
            "kind": "code_edit",
            "max_tokens": 1024,
            "user": (
                f"Apply the first refactor to `{primary_file}`. Output the complete updated code block "
                "preserving existing function signatures and docstrings while tightening input validation:\n\n"
                f"```python\n{edit_target}\n```"
            ),
        },
        {
            "turn": 4,
            "kind": "tool_analysis",
            "max_tokens": 512,
            "user": (
                f"TOOL OUTPUT (`pytest -q` + inspected `{third_file}`):\n"
                "FAILED tests/test_edge_cases.py::test_empty_input - AssertionError: expected [] got None\n"
                "FAILED tests/test_edge_cases.py::test_boundary_value - ValueError: out of range\n\n"
                f"{tool_blob_2}\n\n"
                "Diagnose why both failures occurred."
            ),
        },
        {
            "turn": 5,
            "kind": "code_edit",
            "max_tokens": 1024,
            "user": (
                f"Write the fixed version of `{primary_file}` handling both failing cases, "
                "followed by two concise pytest unit tests covering empty input and boundary values."
            ),
        },
        {
            "turn": 6,
            "kind": "summary",
            "max_tokens": 384,
            "user": (
                "TOOL OUTPUT (`pytest -q` after applying your patch):\n"
                "28 passed in 0.42s\n\n"
                f"{extra_check}\n\n"
                "Give a concise final summary of the changes and verification status."
            ),
        },
    ]
    return all_turns[: max(1, min(n_turns, len(all_turns)))], source


def summarize_session(turn_records: list[dict], peak_vram_mib: float | None = None) -> dict:
    total_wall_ms = sum(r.get("e2e_ms", 0.0) for r in turn_records)
    total_prompt = sum(r.get("prompt_tokens") or 0 for r in turn_records)
    total_cached = sum(r.get("cached_tokens") or 0 for r in turn_records)
    total_comp = sum(r.get("completion_tokens") or 0 for r in turn_records)
    total_decode_ms = sum(r.get("decode_wall_ms", 0.0) for r in turn_records)
    total_decode_steps = sum(max((r.get("completion_tokens") or 0) - 1, 0) for r in turn_records)

    turn1_ttft = turn_records[0].get("ttft_ms") if turn_records else None
    turn1_ttfat = turn_records[0].get("ttfat_ms") if turn_records else None
    cached_ttfts = [r["ttft_ms"] for r in turn_records[1:] if r.get("ttft_ms") is not None]
    cached_ttfats = [r["ttfat_ms"] for r in turn_records[1:] if r.get("ttfat_ms") is not None]
    reasoning_ms_vals = [r["reasoning_ms"] for r in turn_records if r.get("reasoning_ms") is not None]
    edit_tok_s_vals = [r["decode_tok_s"] for r in turn_records if r.get("kind") == "code_edit" and r.get("decode_tok_s")]
    edit_comp = sum(r.get("completion_tokens") or 0 for r in turn_records if r.get("kind") == "code_edit")
    edit_dec_ms = sum(r.get("decode_wall_ms", 0.0) for r in turn_records if r.get("kind") == "code_edit")
    vsteps = [r["verify_step_ms_p50"] for r in turn_records if r.get("verify_step_ms_p50")]
    accs = [r["est_accepted_per_step"] for r in turn_records if r.get("est_accepted_per_step")]

    return {
        "n_turns": len(turn_records),
        "total_wall_s": round(total_wall_ms / 1000.0, 2),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "overall_cache_hit_ratio": round(total_cached / total_prompt, 4) if total_prompt else 0.0,
        "total_completion_tokens": total_comp,
        "turn1_cold_ttft_ms": round(turn1_ttft, 2) if turn1_ttft is not None else None,
        "turn1_cold_ttfat_ms": round(turn1_ttfat, 2) if turn1_ttfat is not None else None,
        "cached_turns_ttft_p50_ms": round(_percentile(cached_ttfts, 50), 2) if cached_ttfts else None,
        "cached_turns_ttfat_p50_ms": round(_percentile(cached_ttfats, 50), 2) if cached_ttfats else None,
        "reasoning_ms_p50": round(_percentile(reasoning_ms_vals, 50), 2) if reasoning_ms_vals else None,
        "overall_decode_tok_s": round(total_comp / (total_decode_ms / 1000.0), 2) if total_decode_ms > 0 else 0.0,
        "edit_turns_decode_tok_s": (
            round(edit_comp / (edit_dec_ms / 1000.0), 2)
            if edit_dec_ms > 0
            else (round(_percentile(edit_tok_s_vals, 50), 2) if edit_tok_s_vals else None)
        ),
        "overall_ttit_ms": round(total_decode_ms / total_decode_steps, 2) if total_decode_steps > 0 else None,
        "vstep_ms_p50": round(_percentile(vsteps, 50), 2) if vsteps else None,
        "acc_per_step_p50": round(_percentile(accs, 50), 2) if accs else None,
        "peak_vram_mib": peak_vram_mib,
    }


def _fmt_delta(base: float | None, cand: float | None, lower_is_better: bool = False) -> str:
    if base is None or cand is None or base == 0:
        return "—"
    pct = 100.0 * (cand - base) / base
    better = (pct < 0) if lower_is_better else (pct > 0)
    sign = "+" if pct >= 0 else ""
    mark = "faster" if better and abs(pct) >= 0.5 else ("slower" if not better and abs(pct) >= 0.5 else "flat")
    return f"{sign}{pct:.1f}% ({mark})"


def format_compare_markdown(base: dict, cand: dict) -> str:
    bs = base["summary"]
    cs = cand["summary"]
    lines = [
        f"## End-to-End Coding-Agent Comparison: `{base.get('tag', 'baseline')}` vs `{cand.get('tag', 'candidate')}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---|",
        f"| Total session wall time | {bs['total_wall_s']:.2f} s | {cs['total_wall_s']:.2f} s | {_fmt_delta(bs['total_wall_s'], cs['total_wall_s'], True)} |",
        f"| Turn-1 cold TTFT | {bs['turn1_cold_ttft_ms']} ms | {cs['turn1_cold_ttft_ms']} ms | {_fmt_delta(bs['turn1_cold_ttft_ms'], cs['turn1_cold_ttft_ms'], True)} |",
        f"| Cached Turn-2+ TTFT (p50) | {bs['cached_turns_ttft_p50_ms']} ms | {cs['cached_turns_ttft_p50_ms']} ms | {_fmt_delta(bs['cached_turns_ttft_p50_ms'], cs['cached_turns_ttft_p50_ms'], True)} |",
        f"| Cached Turn-2+ TTFAT (p50) | {bs.get('cached_turns_ttfat_p50_ms')} ms | {cs.get('cached_turns_ttfat_p50_ms')} ms | {_fmt_delta(bs.get('cached_turns_ttfat_p50_ms'), cs.get('cached_turns_ttfat_p50_ms'), True)} |",
        f"| Overall cache hit ratio | {100*bs['overall_cache_hit_ratio']:.1f}% | {100*cs['overall_cache_hit_ratio']:.1f}% | — |",
        f"| Overall decode speed | {bs['overall_decode_tok_s']:.2f} tok/s | {cs['overall_decode_tok_s']:.2f} tok/s | {_fmt_delta(bs['overall_decode_tok_s'], cs['overall_decode_tok_s'], False)} |",
        f"| Edit-turn decode speed | {bs['edit_turns_decode_tok_s']} tok/s | {cs['edit_turns_decode_tok_s']} tok/s | {_fmt_delta(bs['edit_turns_decode_tok_s'], cs['edit_turns_decode_tok_s'], False)} |",
        f"| Overall TTIT (eff. ms/tok) | {bs['overall_ttit_ms']} ms | {cs['overall_ttit_ms']} ms | {_fmt_delta(bs['overall_ttit_ms'], cs['overall_ttit_ms'], True)} |",
        f"| Verify step time (p50) | {bs['vstep_ms_p50']} ms | {cs['vstep_ms_p50']} ms | {_fmt_delta(bs['vstep_ms_p50'], cs['vstep_ms_p50'], True)} |",
        "",
        "### Per-Turn Breakdown",
        "",
        "| Turn | Kind | Prompt (Cached) | Base TTFT | Cand TTFT | Base tok/s | Cand tok/s | Base TTIT | Cand TTIT |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bt, ct in zip(base.get("turns", []), cand.get("turns", [])):
        lines.append(
            f"| {bt['turn']} | {bt['kind']} | {bt.get('prompt_tokens')} ({bt.get('cached_tokens')}) "
            f"| {bt.get('ttft_ms')} ms | {ct.get('ttft_ms')} ms "
            f"| {bt.get('decode_tok_s')} | {ct.get('decode_tok_s')} "
            f"| {bt.get('ttit_ms')} ms | {ct.get('ttit_ms')} ms |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(args: argparse.Namespace) -> dict:
    nonce = uuid.uuid4().hex[:10]
    turns, source = build_agent_turns(args.repo_dir, args.initial_tokens, args.turns, nonce=nonce)

    if args.dry_run:
        records = []
        cum_prompt = 0
        for i, t in enumerate(turns):
            new_tok = _approx_tokens(t["user"])
            prev_prompt = cum_prompt
            cum_prompt += new_tok + (t["max_tokens"] if i > 0 else 0)
            cached = prev_prompt if i > 0 else 0
            comp = t["max_tokens"]
            dec_ms = comp * 10.0
            ttft_ms = 500.0 if i == 0 else 80.0
            records.append(
                {
                    "turn": t["turn"],
                    "kind": t["kind"],
                    "prompt_tokens": cum_prompt,
                    "cached_tokens": cached,
                    "cache_hit_ratio": round(cached / cum_prompt, 4) if cum_prompt else 0.0,
                    "new_prompt_tokens": cum_prompt - cached,
                    "completion_tokens": comp,
                    "ttft_ms": ttft_ms,
                    "ttfat_ms": ttft_ms + 50.0,
                    "reasoning_ms": 50.0,
                    "n_reasoning_chunks": 5,
                    "n_content_chunks": comp,
                    "decode_wall_ms": dec_ms,
                    "ttit_ms": round(dec_ms / max(comp - 1, 1), 2),
                    "itl_p50_ms": 1.0,
                    "decode_tok_s": round(comp / (dec_ms / 1000.0), 2),
                    "steady_decode_tok_s": round(comp / (dec_ms / 1000.0), 2),
                    "verify_step_ms_p50": 20.0,
                    "est_accepted_per_step": 5.0,
                    "e2e_ms": ttft_ms + dec_ms,
                    "output_sha256": hashlib.sha256(f"dry-{i}".encode()).hexdigest()[:16],
                }
            )
        return {
            "tag": args.tag,
            "model": args.model,
            "source": source,
            "dry_run": True,
            "initial_tokens_target": args.initial_tokens,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary": summarize_session(records, peak_vram_mib=None),
            "turns": records,
        }

    use_sessions = not getattr(args, "no_session_id", False)
    session_id = f"agent-{nonce}" if use_sessions else None
    history: list[dict] = []
    records: list[dict] = []
    print(f"[agent] tag={args.tag} source={source} initial_tokens~{args.initial_tokens} turns={len(turns)} session={session_id or 'none'}", flush=True)
    gpu_before = query_gpu_info()
    try:
        with PeakVramSampler() as sampler:
            for t in turns:
                history.append({"role": "user", "content": t["user"]})
                res = stream_chat_completion(
                    base_url=args.base_url,
                    model=args.model,
                    messages=history,
                    max_tokens=t["max_tokens"],
                    temperature=args.temperature,
                    top_p=1.0,
                    session_id=session_id,
                    timeout=args.timeout,
                    keep_full_text=True,
                )
                txt = res.pop("output_text", "")
                res.pop("reasoning_text", None)
                history.append({"role": "assistant", "content": txt or "Done."})
                comp = res.get("completion_tokens") or 0
                prompt = res.get("prompt_tokens") or 0
                cached = res.get("cached_tokens") or 0
                ttft_ms = float(res.get("ttft_ms") or 0.0)
                e2e_ms = float(res.get("e2e_ms") or 0.0)
                dec_ms = max(0.0, e2e_ms - ttft_ms)
                ttit_ms = round(dec_ms / max(comp - 1, 1), 2) if comp > 1 else None
                rec = {
                    "turn": t["turn"],
                    "kind": t["kind"],
                    "prompt_tokens": prompt,
                    "cached_tokens": cached,
                    "cache_hit_ratio": round(cached / prompt, 4) if prompt else 0.0,
                    "new_prompt_tokens": max(0, prompt - cached),
                    "completion_tokens": comp,
                    "ttft_ms": round(ttft_ms, 2),
                    "ttfat_ms": res.get("ttfat_ms"),
                    "reasoning_ms": res.get("reasoning_ms"),
                    "n_reasoning_chunks": res.get("n_reasoning_chunks", 0),
                    "n_content_chunks": res.get("n_content_chunks", 0),
                    "decode_wall_ms": round(dec_ms, 2),
                    "ttit_ms": ttit_ms,
                    "itl_p50_ms": res.get("itl_p50_ms"),
                    "decode_tok_s": res.get("decode_tok_s"),
                    "steady_decode_tok_s": res.get("steady_decode_tok_s"),
                    "verify_step_ms_p50": res.get("verify_step_ms_p50"),
                    "est_accepted_per_step": res.get("est_accepted_per_step"),
                    "e2e_ms": round(e2e_ms, 2),
                    "output_sha256": hashlib.sha256(txt.encode("utf-8", errors="replace")).hexdigest()[:16],
                }
                records.append(rec)
                print(
                    f"[agent] turn={rec['turn']} kind={rec['kind']:13s} "
                    f"prompt={prompt} cached={cached} ({100*rec['cache_hit_ratio']:.1f}%) "
                    f"ttft={rec['ttft_ms']}ms ttfat={rec['ttfat_ms']}ms comp={comp} tok/s={rec['decode_tok_s']} "
                    f"ttit={rec['ttit_ms']}ms vstep={rec['verify_step_ms_p50']}ms",
                    flush=True,
                )
        peak_vram = sampler.peak_mib
    finally:
        if session_id:
            close_session(args.base_url, session_id)

    return {
        "tag": args.tag,
        "model": args.model,
        "source": source,
        "base_url": args.base_url,
        "initial_tokens_target": args.initial_tokens,
        "temperature": args.temperature,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_before": gpu_before,
        "summary": summarize_session(records, peak_vram_mib=peak_vram),
        "turns": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--tag", default="agent")
    ap.add_argument("--repo-dir", default=".")
    ap.add_argument("--initial-tokens", type=int, default=16000)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--repeats", type=int, default=1, help="Number of timed session repeats (adds median/IQR when >1)")
    ap.add_argument("--no-session-id", action="store_true", help="Do not send session_id or DELETE /v1/sessions")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"))
    args = ap.parse_args()

    if args.compare:
        b = json.loads(Path(args.compare[0]).read_text())
        c = json.loads(Path(args.compare[1]).read_text())
        md = format_compare_markdown(b, c)
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            Path(args.out).write_text(md)
        print(md)
        return 0

    git_sha = ""
    try:
        import subprocess
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass

    n_rep = max(1, int(args.repeats))
    runs = [run_benchmark(args) for _ in range(n_rep)]
    data = runs[-1]
    data["git_sha"] = git_sha
    if n_rep > 1:
        walls = sorted(float(r["summary"]["total_wall_s"]) for r in runs)
        decs = sorted(float(r["summary"].get("overall_decode_tok_s") or 0.0) for r in runs)
        mid = n_rep // 2
        data["repeats"] = {
            "count": n_rep,
            "wall_s_median": walls[mid],
            "wall_s_min": walls[0],
            "wall_s_max": walls[-1],
            "decode_tok_s_median": decs[mid],
            "decode_tok_s_min": decs[0],
            "decode_tok_s_max": decs[-1],
        }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        Path(args.out).write_text(json.dumps(data, indent=2))
        print(f"[agent] wrote {args.out}", flush=True)
    else:
        print(json.dumps(data["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
