"""Standardized TTFT and TTIT/ITL streaming benchmark for OpenAI-compatible muse-inference servers.

Uses only the Python standard library so it works in any container without extra dependencies.
Emits `[bench] {"step": N, ...}` lines compatible with cloudrun's progress_regex.

Usage:
  python3 scripts/bench_muse.py --base-url http://127.0.0.1:8000 --out /tmp/bench.json
  python3 scripts/bench_muse.py --dry-run --out /tmp/bench_dry.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import subprocess
import time
import urllib.parse


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _make_filler_code(target_tokens: int) -> str:
    """Deterministic Python-like filler of roughly `target_tokens` tokens (~4 chars/token)."""
    block = (
        "def compute_tile_checksum(rows: list[list[int]], stride: int = 8) -> int:\n"
        "    total = 0\n"
        "    for i in range(0, len(rows), max(1, stride)):\n"
        "        for j, val in enumerate(rows[i]):\n"
        "            total = (total * 31 + (val ^ (i + j))) & 0xFFFFFFFF\n"
        "    return total\n\n"
    )
    approx_tok_per_block = max(1, len(block) // 4)
    reps = max(1, target_tokens // approx_tok_per_block)
    return "".join(f"# block {i}\n" + block for i in range(reps))


def build_workloads(selected: list[str] | None = None) -> list[dict]:
    shared_prefix = (
        "You are an expert GPU systems engineer auditing Python and CUDA code. "
        "Review the following module carefully before answering.\n\n```python\n"
        + _make_filler_code(3800)
        + "```\n"
    )
    all_cases = [
        {
            "name": "short_cold",
            "max_tokens": 128,
            "turns": [
                [{"role": "user", "content": "Write a concise Python function implementing binary search with type hints and edge-case handling."}]
            ],
        },
        {
            "name": "med_code",
            "max_tokens": 256,
            "turns": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Analyze the code below and propose 3 concrete performance optimizations:\n\n```python\n"
                            + _make_filler_code(1900)
                            + "```"
                        ),
                    }
                ]
            ],
        },
        {
            "name": "long_ctx_16k",
            "max_tokens": 128,
            "turns": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Summarize the highest-numbered block in this file and explain its time complexity:\n\n```python\n"
                            + _make_filler_code(15500)
                            + "```"
                        ),
                    }
                ]
            ],
        },
        {
            "name": "agent_multiturn",
            "max_tokens": 128,
            "turns": [
                [{"role": "system", "content": shared_prefix}, {"role": "user", "content": "Turn 1: What does compute_tile_checksum return on an empty list?"}],
                [{"role": "system", "content": shared_prefix}, {"role": "user", "content": "Turn 2: How would you vectorize compute_tile_checksum in NumPy?"}],
                [{"role": "system", "content": shared_prefix}, {"role": "user", "content": "Turn 3: Identify any overflow or stride edge cases."}],
                [{"role": "system", "content": shared_prefix}, {"role": "user", "content": "Turn 4: Write two pytest unit tests for compute_tile_checksum."}],
            ],
        },
    ]
    if not selected:
        return all_cases
    want = set(selected)
    out = [c for c in all_cases if c["name"] in want]
    missing = want - {c["name"] for c in out}
    if missing:
        raise ValueError(f"Unknown workload case(s): {sorted(missing)}")
    return out


def parse_sse_delta(line: bytes) -> tuple[str | None, bool]:
    """Parse one SSE `data: ...` line. Returns `(text_delta_or_none, is_done)`."""
    s = line.decode("utf-8", errors="replace").strip()
    if not s.startswith("data:"):
        return None, False
    payload = s[5:].strip()
    if payload == "[DONE]":
        return None, True
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None, False
    choices = obj.get("choices") or []
    if not choices:
        return None, False
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if not content:
        content = delta.get("reasoning_content")
    return (content if content else None), False


def discover_model(base_url: str, timeout: float = 15.0) -> str:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed: HTTP {resp.status}: {body[:200]}")
        data = json.loads(body).get("data") or []
        if not data:
            raise RuntimeError(f"GET /v1/models returned no models: {body[:200]}")
        return str(data[0]["id"])
    finally:
        conn.close()


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    timeout: float = 300.0,
) -> dict:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    t_start = time.perf_counter()
    token_times: list[float] = []
    text_parts: list[str] = []
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST /v1/chat/completions failed: HTTP {resp.status}: {err[:300]}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            delta, done = parse_sse_delta(raw)
            if done:
                break
            if delta is not None:
                token_times.append(time.perf_counter())
                text_parts.append(delta)
    finally:
        conn.close()

    t_end = time.perf_counter()
    ttft_ms = (token_times[0] - t_start) * 1000.0 if token_times else (t_end - t_start) * 1000.0
    itls_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]
    decode_s = (token_times[-1] - token_times[0]) if len(token_times) >= 2 else 0.0
    tok_per_s = ((len(token_times) - 1) / decode_s) if decode_s > 0 else 0.0
    return {
        "n_chunks": len(token_times),
        "ttft_ms": round(ttft_ms, 2),
        "itl_p50_ms": round(_percentile(itls_ms, 50), 2),
        "itl_p95_ms": round(_percentile(itls_ms, 95), 2),
        "itl_mean_ms": round(statistics.mean(itls_ms), 2) if itls_ms else 0.0,
        "decode_tok_s": round(tok_per_s, 2),
        "e2e_ms": round((t_end - t_start) * 1000.0, 2),
        "output_preview": "".join(text_parts)[:160],
    }


def query_gpu_info() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "vram_total_mib": float(parts[1]),
            "vram_used_mib": float(parts[2]),
            "driver": parts[3],
        }
    except Exception as exc:
        return {"gpu_info_error": repr(exc)}


def summarize_runs(runs: list[dict]) -> dict:
    ttfts = [r["ttft_ms"] for r in runs]
    itls = [r["itl_p50_ms"] for r in runs]
    tps = [r["decode_tok_s"] for r in runs]
    return {
        "n_runs": len(runs),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "itl_p50_ms": round(_percentile(itls, 50), 2),
        "decode_tok_s_p50": round(_percentile(tps, 50), 2),
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark TTFT & ITL against muse-inference OpenAI server.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="", help="Model id (auto-discovered via /v1/models if empty)")
    ap.add_argument("--cases", default="short_cold,med_code,long_ctx_16k,agent_multiturn")
    ap.add_argument("--reps", type=int, default=3, help="Timed repetitions per case (after 1 warmup)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tag", default="baseline", help="Label for this run (e.g. baseline, no-drafter, opt-v1)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--dry-run", action="store_true", help="Validate workloads and output schema without HTTP calls")
    a = ap.parse_args()

    selected = [x.strip() for x in a.cases.split(",") if x.strip()]
    workloads = build_workloads(selected)
    gpu_info = query_gpu_info()

    if a.dry_run:
        report = {
            "tag": a.tag,
            "dry_run": True,
            "gpu": gpu_info,
            "cases": {
                w["name"]: {"n_turns": len(w["turns"]), "max_tokens": w["max_tokens"]}
                for w in workloads
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f'[bench] {{"step": {len(workloads)}, "dry_run": true, "cases": {len(workloads)}}}', flush=True)
        return 0

    model = a.model or discover_model(a.base_url)
    print(f"[bench] target={a.base_url} model={model} tag={a.tag} gpu={gpu_info}", flush=True)

    step = 0
    results: dict[str, dict] = {}
    for w in workloads:
        name = w["name"]
        turns = w["turns"]
        max_tokens = w["max_tokens"]
        for _ in range(a.warmup):
            stream_chat_completion(a.base_url, model, turns[0], max_tokens=min(32, max_tokens))
        if len(turns) == 1:
            runs = []
            for rep in range(a.reps):
                m = stream_chat_completion(a.base_url, model, turns[0], max_tokens=max_tokens)
                runs.append(m)
                step += 1
                print(
                    f'[bench] {{"step": {step}, "case": "{name}", "rep": {rep + 1}, '
                    f'"ttft_ms": {m["ttft_ms"]}, "itl_p50_ms": {m["itl_p50_ms"]}, "tok_s": {m["decode_tok_s"]}}}',
                    flush=True,
                )
            results[name] = summarize_runs(runs)
        else:
            turn_runs = []
            for t_idx, msgs in enumerate(turns):
                m = stream_chat_completion(a.base_url, model, msgs, max_tokens=max_tokens)
                m["turn"] = t_idx + 1
                turn_runs.append(m)
                step += 1
                print(
                    f'[bench] {{"step": {step}, "case": "{name}", "turn": {t_idx + 1}, '
                    f'"ttft_ms": {m["ttft_ms"]}, "itl_p50_ms": {m["itl_p50_ms"]}, "tok_s": {m["decode_tok_s"]}}}',
                    flush=True,
                )
            results[name] = {
                "turn1_ttft_ms": turn_runs[0]["ttft_ms"],
                "warm_turns_ttft_p50_ms": round(_percentile([r["ttft_ms"] for r in turn_runs[1:]], 50), 2),
                "summary": summarize_runs(turn_runs),
            }

    gpu_after = query_gpu_info()
    report = {
        "tag": a.tag,
        "model": model,
        "base_url": a.base_url,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_before": gpu_info,
        "gpu_after": gpu_after,
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[bench] wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
