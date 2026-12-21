#!/usr/bin/env python3
"""Focused code-edit benchmark for Hybrid Prompt-Lookup + DFlash-2 speculation.

Sends a realistic ~140-line Python module in context and asks the model to add
type annotations and concise validation while preserving existing code verbatim.
Directly measures Prompt-Lookup ON vs OFF decode tok/s, TTFT, and output hash.

Pure Python stdlib.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time
import urllib.parse
from pathlib import Path
from typing import Any

SAMPLE_MODULE = '''\
"""Distributed batch scheduler utilities for job orchestration."""

from collections import deque
from dataclasses import dataclass, field
import time


@dataclass
class JobSpec:
    job_id: str
    priority: int
    payload_bytes: int
    max_retries: int = 3
    tags: list = field(default_factory=list)


@dataclass
class WorkerSlot:
    worker_id: str
    capacity_bytes: int
    used_bytes: int = 0
    active_jobs: dict = field(default_factory=dict)
    healthy: bool = True

    def available_bytes(self):
        if not self.healthy:
            return 0
        return max(0, self.capacity_bytes - self.used_bytes)

    def can_fit(self, spec):
        return self.healthy and self.available_bytes() >= spec.payload_bytes

    def assign(self, spec, now_ts):
        if not self.can_fit(spec):
            raise RuntimeError(f"worker {self.worker_id} cannot fit {spec.job_id}")
        self.used_bytes += spec.payload_bytes
        self.active_jobs[spec.job_id] = (spec, now_ts)

    def release(self, job_id):
        entry = self.active_jobs.pop(job_id, None)
        if entry is None:
            return None
        spec, started_at = entry
        self.used_bytes = max(0, self.used_bytes - spec.payload_bytes)
        return spec, started_at


class BatchScheduler:
    def __init__(self, workers):
        self.workers = {w.worker_id: w for w in workers}
        self.pending = deque()
        self.completed = []
        self.failed = []
        self.retry_counts = {}

    def enqueue(self, spec):
        self.pending.append(spec)

    def _pick_worker(self, spec):
        candidates = [w for w in self.workers.values() if w.can_fit(spec)]
        if not candidates:
            return None
        candidates.sort(key=lambda w: (-w.available_bytes(), w.worker_id))
        return candidates[0]

    def dispatch_all(self, now_ts=None):
        ts = time.time() if now_ts is None else now_ts
        deferred = deque()
        dispatched = []
        while self.pending:
            spec = self.pending.popleft()
            worker = self._pick_worker(spec)
            if worker is None:
                deferred.append(spec)
                continue
            worker.assign(spec, ts)
            dispatched.append((spec.job_id, worker.worker_id))
        self.pending = deferred
        return dispatched

    def finish(self, worker_id, job_id, ok, now_ts=None):
        ts = time.time() if now_ts is None else now_ts
        worker = self.workers.get(worker_id)
        if worker is None:
            raise KeyError(f"unknown worker {worker_id}")
        released = worker.release(job_id)
        if released is None:
            return False
        spec, started_at = released
        elapsed = max(0.0, ts - started_at)
        if ok:
            self.completed.append((job_id, worker_id, elapsed))
            return True
        retries = self.retry_counts.get(job_id, 0) + 1
        self.retry_counts[job_id] = retries
        if retries <= spec.max_retries:
            self.pending.append(spec)
        else:
            self.failed.append((job_id, worker_id, retries))
        return True

    def snapshot(self):
        return {
            "pending": len(self.pending),
            "completed": len(self.completed),
            "failed": len(self.failed),
            "active": sum(len(w.active_jobs) for w in self.workers.values()),
            "free_bytes": sum(w.available_bytes() for w in self.workers.values()),
        }
'''

EDIT_PROMPT = (
    "Refactor the Python module below by adding complete Python 3.11 type annotations "
    "to every method, field, and local collection, and raising ValueError if `payload_bytes < 0` "
    "or `priority < 0` in `enqueue`. Keep every class name, method name, docstring, logic, and "
    "ordering identical. Output ONLY the complete updated Python file in a single ```python block.\n\n"
    f"```python\n{SAMPLE_MODULE}\n```"
)


def _post_sse(base_url: str, model: str, messages: list[dict[str, str]], *, max_tokens: int, timeout: float) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    first_t: float | None = None
    content_parts: list[str] = []
    usage: dict[str, Any] | None = None
    n_events = 0
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:400]}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content")
            r = delta.get("reasoning_content")
            if c or r:
                if first_t is None:
                    first_t = time.perf_counter()
                n_events += 1
                if c:
                    content_parts.append(c)
    finally:
        conn.close()

    t1 = time.perf_counter()
    ttft_ms = ((first_t - t0) if first_t is not None else (t1 - t0)) * 1000.0
    gen_s = max(1e-6, t1 - first_t) if first_t is not None else 0.0
    comp_toks = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if comp_toks is None:
        comp_toks = n_events
    prompt_toks = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    text = "".join(content_parts)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_s": round(comp_toks / gen_s, 2) if gen_s > 0 else 0.0,
        "total_s": round(t1 - t0, 3),
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "output_chars": len(text),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Code-edit Prompt-Lookup speedup benchmark")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    runs = []
    for rep in range(args.reps):
        msgs = [
            {"role": "system", "content": "You are a precise Python refactoring assistant."},
            {"role": "user", "content": f"[rep={rep}]\n{EDIT_PROMPT}"},
        ]
        res = _post_sse(args.base_url, args.model, msgs, max_tokens=args.max_tokens, timeout=args.timeout)
        runs.append(res)
        print(f"[code_edit rep={rep+1}] tok_s={res['decode_tok_s']} ttft={res['ttft_ms']}ms comp={res['completion_tokens']} sha={res['output_sha256']}", flush=True)

    tok_s_vals = sorted(r["decode_tok_s"] for r in runs)
    out = {
        "decode_tok_s_median": tok_s_vals[len(tok_s_vals) // 2] if tok_s_vals else 0.0,
        "ttft_ms_median": sorted(r["ttft_ms"] for r in runs)[len(runs) // 2] if runs else 0.0,
        "runs": runs,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[bench_code_edit_lookup] wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
