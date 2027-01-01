"""Standardized TTFT and TTIT/ITL streaming benchmark for OpenAI-compatible muse-inference servers.

Uses only the Python standard library in its core path (optional HF `datasets` loader when `--source real`
is requested, with a deterministic diverse built-in fallback).
Emits `[bench] {"step": N, ...}` lines compatible with cloudrun's progress_regex.

Key measurement guarantees:
  - Sends `stream_options={"include_usage": true}` and reports BOTH true token-count decode speed
    (`decode_tok_s` from `usage.completion_tokens`) AND SSE chunk speed (`chunk_tok_s`).
  - Injects a unique per-repetition nonce prefix on cold single-turn cases so repeated reps measure
    genuine cold prefill TTFT instead of hitting the server's prefix cache.
  - Uses a realistic growing conversation (assistant reply + simulated tool output) for `agent_multiturn`,
    tracking `cached_tokens / prompt_tokens` per turn.
  - Samples `nvidia-smi` in a background thread every 250ms to capture true peak VRAM (including C++/ExecuTorch).
  - Supports `--invariance-out` to record deterministic greedy outputs for DFlash-2 ON/OFF and cache invariance diffs.
  - Supports `--send-timings-header` to cross-check server-reported `x-muse-inference-timings` on non-streaming probes.

Usage:
  python3 scripts/bench_muse.py --base-url http://127.0.0.1:8000 --out /tmp/bench.json
  python3 scripts/bench_muse.py --base-url http://127.0.0.1:8000 --invariance-out /tmp/inv.json
  python3 scripts/bench_muse.py --dry-run --out /tmp/bench_dry.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.parse
import uuid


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


# Diverse built-in code snippets so fallback prompts avoid single-function repetition bias.
_DIVERSE_SNIPPETS = (
    "def compute_tile_checksum(rows: list[list[int]], stride: int = 8) -> int:\n"
    "    total = 0\n"
    "    for i in range(0, len(rows), max(1, stride)):\n"
    "        for j, val in enumerate(rows[i]):\n"
    "            total = (total * 31 + (val ^ (i + j))) & 0xFFFFFFFF\n"
    "    return total\n\n",
    "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
    "    if not spans:\n"
    "        return []\n"
    "    ordered = sorted(spans)\n"
    "    out = [ordered[0]]\n"
    "    for start, end in ordered[1:]:\n"
    "        if start <= out[-1][1]:\n"
    "            out[-1] = (out[-1][0], max(out[-1][1], end))\n"
    "        else:\n"
    "            out.append((start, end))\n"
    "    return out\n\n",
    "class RingBuffer:\n"
    "    def __init__(self, cap: int) -> None:\n"
    "        self._buf: list[float | None] = [None] * max(1, cap)\n"
    "        self._head = 0\n"
    "        self._count = 0\n\n"
    "    def push(self, x: float) -> None:\n"
    "        idx = (self._head + self._count) % len(self._buf)\n"
    "        if self._count == len(self._buf):\n"
    "            self._head = (self._head + 1) % len(self._buf)\n"
    "        else:\n"
    "            self._count += 1\n"
    "        self._buf[idx] = x\n\n",
    "def parse_kv_pairs(raw: str) -> dict[str, str]:\n"
    "    result: dict[str, str] = {}\n"
    "    for line in raw.splitlines():\n"
    "        line = line.strip()\n"
    "        if not line or line.startswith('#'):\n"
    "            continue\n"
    "        if '=' in line:\n"
    "            k, v = line.split('=', 1)\n"
    "            result[k.strip()] = v.strip().strip('\"')\n"
    "    return result\n\n",
    "def dijkstra_distances(adj: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n"
    "    import heapq\n"
    "    dist = {src: 0}\n"
    "    pq = [(0, src)]\n"
    "    while pq:\n"
    "        d, u = heapq.heappop(pq)\n"
    "        if d != dist.get(u, d + 1):\n"
    "            continue\n"
    "        for v, w in adj.get(u, ()):\n"
    "            nd = d + w\n"
    "            if nd < dist.get(v, 10**18):\n"
    "                dist[v] = nd\n"
    "                heapq.heappush(pq, (nd, v))\n"
    "    return dist\n\n",
)


def _make_filler_code(target_tokens: int, seed_offset: int = 0) -> str:
    """Deterministic multi-module Python filler of roughly `target_tokens` tokens (~4 chars/token)."""
    parts: list[str] = []
    approx_chars = 0
    target_chars = max(200, target_tokens * 4)
    idx = 0
    while approx_chars < target_chars:
        snippet = _DIVERSE_SNIPPETS[(idx + seed_offset) % len(_DIVERSE_SNIPPETS)]
        chunk = f"# module_{seed_offset}_{idx:04d} (rev {(idx * 2654435761) & 0xFFFF:04x})\n" + snippet
        parts.append(chunk)
        approx_chars += len(chunk)
        idx += 1
    return "".join(parts)


INVARIANCE_PROMPTS: list[dict] = [
    {
        "id": "code_lru",
        "messages": [{"role": "user", "content": "Write a concise Python class `LRUCache` supporting `get(key)` and `put(key, value)` in O(1) using `OrderedDict`."}],
    },
    {
        "id": "math_primes",
        "messages": [{"role": "user", "content": "How many positive integers less than 100 are divisible by either 3 or 5, but not both? Show steps briefly and end with the number."}],
    },
    {
        "id": "json_extract",
        "messages": [{"role": "user", "content": 'Extract {"host": str, "port": int, "tls": bool} as raw JSON only from: "Connect to api.internal on port 8443 with TLS enabled."'}],
    },
    {
        "id": "algo_complexity",
        "messages": [{"role": "user", "content": "Explain in 4 concise bullet points why radix sort beats comparison sort on fixed-width 32-bit integers."}],
    },
    {
        "id": "bug_spot",
        "messages": [{"role": "user", "content": "Find the bug in this Python snippet and give the 1-line fix:\n```python\ndef avg(xs):\n    return sum(xs) / len(xs) if xs is not None else 0.0\n```"}],
    },
]


def _load_real_prompts() -> tuple[str | None, str | None]:
    """Attempt to load one real HumanEval and one real GSM8K prompt via HF `datasets`."""
    code_prompt = None
    math_prompt = None
    try:
        from datasets import load_dataset  # type: ignore

        he = load_dataset("openai/openai_humaneval", split="test[:1]")
        if len(he) > 0:
            code_prompt = f"Complete the following Python function cleanly with edge-case handling:\n\n```python\n{he[0]['prompt']}\n```"
        gm = load_dataset("openai/gsm8k", "main", split="test[:1]")
        if len(gm) > 0:
            math_prompt = f"Solve step by step and end with the final numeric answer:\n\n{gm[0]['question']}"
    except Exception as exc:
        print(f"[bench] note: real dataset load skipped ({exc!r}); using built-in diverse prompts", flush=True)
    return code_prompt, math_prompt


def build_workloads(selected: list[str] | None = None, source: str = "builtin") -> list[dict]:
    code_prompt = (
        "Write a concise Python function implementing binary search on a sorted list "
        "with type hints, left/right boundary options, and edge-case handling."
    )
    reasoning_prompt = (
        "A cache has 4 ways and 64 sets with 64-byte lines. Compute the total data capacity in KiB, "
        "the number of index and offset bits for a 48-bit physical address, and the tag size. Show every step."
    )
    if source == "real":
        real_code, real_math = _load_real_prompts()
        if real_code:
            code_prompt = real_code
        if real_math:
            reasoning_prompt = real_math

    shared_prefix = (
        "You are an expert GPU systems engineer auditing Python and CUDA code. "
        "Review the following module carefully before answering.\n\n```python\n"
        + _make_filler_code(3800, seed_offset=1)
        + "```\n"
    )
    all_cases = [
        {
            "name": "short_cold",
            "cold": True,
            "max_tokens": 512,
            "turns": [[{"role": "user", "content": code_prompt}]],
        },
        {
            "name": "reasoning_cold",
            "cold": True,
            "max_tokens": 512,
            "turns": [[{"role": "user", "content": reasoning_prompt}]],
        },
        {
            "name": "med_code",
            "cold": True,
            "max_tokens": 512,
            "turns": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Analyze the modules below and propose 3 concrete performance optimizations:\n\n```python\n"
                            + _make_filler_code(1900, seed_offset=2)
                            + "```"
                        ),
                    }
                ]
            ],
        },
        {
            "name": "long_ctx_16k",
            "cold": True,
            "max_tokens": 512,
            "turns": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Identify the highest-numbered module in this file and explain its time complexity:\n\n```python\n"
                            + _make_filler_code(15500, seed_offset=3)
                            + "```"
                        ),
                    }
                ]
            ],
        },
        {
            "name": "long_ctx_32k",
            "cold": True,
            "max_tokens": 256,
            "turns": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Identify the highest-numbered module in this file and explain its time complexity:\n\n```python\n"
                            + _make_filler_code(31500, seed_offset=4)
                            + "```"
                        ),
                    }
                ]
            ],
        },
        {
            "name": "agent_multiturn",
            "cold": False,
            "growing": True,
            "max_tokens": 256,
            "system_prefix": shared_prefix,
            "turns": [
                {"user": "Turn 1: What does compute_tile_checksum return on an empty list?", "tool_append": ""},
                {
                    "user": "Turn 2: Inspect the benchmark diff below and suggest how to vectorize compute_tile_checksum.",
                    "tool_append": "```python\n# tool_output: additional profiled module\n" + _make_filler_code(480, seed_offset=10) + "```",
                },
                {
                    "user": "Turn 3: Check the extra helper below for any overflow or stride edge cases.",
                    "tool_append": "```python\n# tool_output: extra helper dump\n" + _make_filler_code(480, seed_offset=11) + "```",
                },
                {
                    "user": "Turn 4: Write two pytest unit tests covering the findings above.",
                    "tool_append": "```python\n# tool_output: existing test harness snippet\n" + _make_filler_code(480, seed_offset=12) + "```",
                },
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


def inject_cold_nonce(messages: list[dict], nonce: str) -> list[dict]:
    """Return a copy of `messages` with a unique leading nonce to guarantee a cold prefill."""
    out = [dict(m) for m in messages]
    if not out:
        return out
    first = out[0]
    content = str(first.get("content", ""))
    first["content"] = f"[bench-run:{nonce}]\n{content}"
    return out


def build_growing_turn_messages(
    history: list[dict],
    turn_spec: dict,
    *,
    system_prefix: str | None = None,
    prev_assistant_text: str | None = None,
) -> list[dict]:
    """Append the previous assistant reply and next simulated tool output + user turn."""
    msgs = [dict(m) for m in history]
    if not msgs and system_prefix:
        msgs.append({"role": "system", "content": system_prefix})
    if prev_assistant_text is not None:
        msgs.append({"role": "assistant", "content": prev_assistant_text or "Understood."})
    user_content = turn_spec["user"]
    tool_append = turn_spec.get("tool_append", "")
    if tool_append:
        user_content = f"{user_content}\n\n{tool_append}"
    msgs.append({"role": "user", "content": user_content})
    return msgs


def parse_sse_event(line: bytes) -> tuple[str | None, str | None, bool, dict | None]:
    """Parse one SSE `data: ...` line.

    Returns `(text_delta_or_none, delta_kind_or_none, is_done, usage_or_none)` where
    `delta_kind` is `"content"`, `"reasoning"`, or `None`.
    """
    s = line.decode("utf-8", errors="replace").strip()
    if not s.startswith("data:"):
        return None, None, False, None
    payload = s[5:].strip()
    if payload == "[DONE]":
        return None, None, True, None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None, None, False, None
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        usage = None
    choices = obj.get("choices") or []
    if not choices:
        return None, None, False, usage
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if content:
        return content, "content", False, usage
    reasoning = delta.get("reasoning_content")
    if reasoning:
        return reasoning, "reasoning", False, usage
    tool_calls = delta.get("tool_calls")
    if tool_calls:
        return json.dumps(tool_calls), "tool_call", False, usage
    return None, None, False, usage


def parse_sse_delta(line: bytes) -> tuple[str | None, bool]:
    """Backward-compatible wrapper returning `(text_delta_or_none, is_done)`."""
    delta, _, done, _ = parse_sse_event(line)
    return delta, done


def extract_usage_metrics(usage: dict | None) -> dict:
    """Extract prompt/completion/cached token counts from OpenAI usage dict."""
    if not isinstance(usage, dict):
        return {"prompt_tokens": None, "completion_tokens": None, "cached_tokens": None, "cache_hit_ratio": None}
    prompt_toks = usage.get("prompt_tokens")
    comp_toks = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached_toks = details.get("cached_tokens") if isinstance(details, dict) else None
    ratio = None
    if isinstance(prompt_toks, int) and prompt_toks > 0 and isinstance(cached_toks, int):
        ratio = round(cached_toks / prompt_toks, 4)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "cached_tokens": cached_toks,
        "cache_hit_ratio": ratio,
    }


def _open_conn(base_url: str, timeout: float):
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)


def discover_model(base_url: str, timeout: float = 15.0) -> str:
    conn = _open_conn(base_url, timeout)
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


def close_session(base_url: str, session_id: str, timeout: float = 10.0) -> None:
    conn = _open_conn(base_url, timeout)
    try:
        conn.request("DELETE", f"/v1/sessions/{urllib.parse.quote(session_id)}")
        resp = conn.getresponse()
        resp.read()
    except Exception:
        pass
    finally:
        conn.close()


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


class PeakVramSampler:
    """Background nvidia-smi poller (250ms) to capture transient peak VRAM including C++/ExecuTorch."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
            val = float(out.splitlines()[0].strip())
            if self.peak_mib is None or val > self.peak_mib:
                self.peak_mib = val
            self.samples += 1
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakVramSampler":
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def compute_decode_diagnostics(
    token_times: list[float],
    completion_tokens: int | None,
    *,
    gap_threshold_ms: float = 5.0,
) -> dict:
    """Compute steady-state decode speed (excluding initial prompt-echo tail) and GPU verify-step stats."""
    itls_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]
    n_chunks = len(token_times)

    # Steady-state speed: drop initial prompt-echo chunks (first min(128, n//2)) when stream is long enough.
    steady_tok_s = None
    if n_chunks >= 40:
        start_idx = min(128, n_chunks // 2)
        steady_s = token_times[-1] - token_times[start_idx]
        if steady_s > 0 and n_chunks - 1 > start_idx:
            steady_chunks = n_chunks - 1 - start_idx
            scale = (completion_tokens / n_chunks) if (isinstance(completion_tokens, int) and completion_tokens > 0) else 1.0
            steady_tok_s = round((steady_chunks * scale) / steady_s, 2)

    # Burst gaps >= 5ms correspond to GPU verify/decode step boundaries under SSE streaming.
    step_gaps = [dt for dt in itls_ms if dt >= gap_threshold_ms]
    n_verify_steps = len(step_gaps) + (1 if n_chunks > 0 else 0)
    est_accepted = None
    if isinstance(completion_tokens, int) and completion_tokens > 0 and n_verify_steps > 0:
        est_accepted = round(completion_tokens / n_verify_steps, 2)

    return {
        "steady_decode_tok_s": steady_tok_s,
        "n_verify_steps": n_verify_steps,
        "verify_step_ms_p50": round(_percentile(step_gaps, 50), 2) if step_gaps else None,
        "verify_step_ms_p95": round(_percentile(step_gaps, 95), 2) if step_gaps else None,
        "est_accepted_per_step": est_accepted,
    }


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    timeout: float = 300.0,
    session_id: str | None = None,
    reasoning_effort: str | None = None,
    keep_full_text: bool = False,
    extra_body: dict | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p < 1.0:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    if session_id:
        payload["session_id"] = session_id
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if extra_body:
        payload.update(extra_body)

    conn = _open_conn(base_url, timeout)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if extra_headers:
        headers.update(extra_headers)

    t_start = time.perf_counter()
    token_times: list[float] = []
    t_first_answer: float | None = None
    text_parts: list[str] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    n_reasoning_chunks = 0
    n_content_chunks = 0
    last_usage: dict | None = None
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
            delta, delta_kind, done, usage = parse_sse_event(raw)
            if usage is not None:
                last_usage = usage
            if done:
                break
            if delta is not None:
                now = time.perf_counter()
                token_times.append(now)
                text_parts.append(delta)
                if delta_kind == "reasoning":
                    n_reasoning_chunks += 1
                    reasoning_parts.append(delta)
                elif delta_kind == "content":
                    n_content_chunks += 1
                    content_parts.append(delta)
                    if t_first_answer is None:
                        t_first_answer = now
                elif delta_kind == "tool_call":
                    if t_first_answer is None:
                        t_first_answer = now
    finally:
        conn.close()

    t_end = time.perf_counter()
    ttft_ms = (token_times[0] - t_start) * 1000.0 if token_times else (t_end - t_start) * 1000.0
    ttfat_ms = (t_first_answer - t_start) * 1000.0 if t_first_answer is not None else None
    reasoning_ms = (t_first_answer - token_times[0]) * 1000.0 if (t_first_answer is not None and token_times) else None
    itls_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]
    decode_s = (token_times[-1] - token_times[0]) if len(token_times) >= 2 else 0.0
    chunk_tok_s = ((len(token_times) - 1) / decode_s) if decode_s > 0 else 0.0

    um = extract_usage_metrics(last_usage)
    comp_toks = um["completion_tokens"]
    if isinstance(comp_toks, int) and comp_toks >= 2 and decode_s > 0:
        true_tok_s = (comp_toks - 1) / decode_s
        true_itl_mean_ms = (decode_s * 1000.0) / (comp_toks - 1)
    else:
        true_tok_s = chunk_tok_s
        true_itl_mean_ms = statistics.mean(itls_ms) if itls_ms else 0.0

    diag = compute_decode_diagnostics(token_times, comp_toks)
    full_text = "".join(text_parts)
    content_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    out = {
        "n_chunks": len(token_times),
        "n_reasoning_chunks": n_reasoning_chunks,
        "n_content_chunks": n_content_chunks,
        **um,
        "ttft_ms": round(ttft_ms, 2),
        "ttfat_ms": round(ttfat_ms, 2) if ttfat_ms is not None else None,
        "reasoning_ms": round(reasoning_ms, 2) if reasoning_ms is not None else None,
        "itl_p50_ms": round(_percentile(itls_ms, 50), 2),
        "itl_p95_ms": round(_percentile(itls_ms, 95), 2),
        "itl_mean_ms": round(true_itl_mean_ms, 2),
        "chunk_tok_s": round(chunk_tok_s, 2),
        "decode_tok_s": round(true_tok_s, 2),
        **diag,
        "e2e_ms": round((t_end - t_start) * 1000.0, 2),
        "output_preview": (content_text or full_text)[:160],
    }
    if keep_full_text:
        out["content_text"] = content_text
        out["output_text"] = content_text if content_text else full_text
        out["reasoning_text"] = reasoning_text
    return out


def probe_server_timings(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 128,
    reasoning_effort: str | None = None,
    timeout: float = 180.0,
) -> dict:
    """Non-streaming probe with `x-muse-inference-timings: 1` to cross-check server-reported timings."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    conn = _open_conn(base_url, timeout)
    t0 = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-muse-inference-timings": "1"},
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        hdr = resp.getheader("x-muse-inference-timings")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            return {"error": f"HTTP {resp.status}: {body[:200]}"}
        parsed_hdr = json.loads(hdr) if hdr else None
        usage = json.loads(body).get("usage")
        return {
            "client_e2e_ms": round(elapsed_ms, 2),
            "server_timings": parsed_hdr,
            **extract_usage_metrics(usage),
        }
    finally:
        conn.close()


def diff_invariance(ref_records: list[dict], cand_records: list[dict]) -> dict:
    """Compare two greedy invariance snapshots (e.g., DFlash-2 ON vs OFF)."""
    ref_map = {r["id"]: r.get("output_text", "") for r in ref_records}
    cand_map = {r["id"]: r.get("output_text", "") for r in cand_records}
    details = []
    exact = 0
    for pid, ref_txt in ref_map.items():
        cand_txt = cand_map.get(pid, "")
        same = ref_txt == cand_txt
        if same:
            exact += 1
        prefix_len = 0
        for a, b in zip(ref_txt, cand_txt):
            if a != b:
                break
            prefix_len += 1
        details.append(
            {
                "id": pid,
                "exact_match": same,
                "common_prefix_chars": prefix_len,
                "ref_chars": len(ref_txt),
                "cand_chars": len(cand_txt),
            }
        )
    return {
        "n_prompts": len(ref_map),
        "n_exact_match": exact,
        "exact_match_rate": round(exact / len(ref_map), 4) if ref_map else 0.0,
        "details": details,
    }


def summarize_runs(runs: list[dict]) -> dict:
    ttfts = [r["ttft_ms"] for r in runs]
    itls = [r["itl_p50_ms"] for r in runs]
    tps = [r["decode_tok_s"] for r in runs]
    chunk_tps = [r.get("chunk_tok_s", r["decode_tok_s"]) for r in runs]
    steady_tps = [r["steady_decode_tok_s"] for r in runs if r.get("steady_decode_tok_s") is not None]
    vstep_ms = [r["verify_step_ms_p50"] for r in runs if r.get("verify_step_ms_p50") is not None]
    acc_toks = [r["est_accepted_per_step"] for r in runs if r.get("est_accepted_per_step") is not None]
    return {
        "n_runs": len(runs),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "itl_p50_ms": round(_percentile(itls, 50), 2),
        "decode_tok_s_p50": round(_percentile(tps, 50), 2),
        "steady_decode_tok_s_p50": round(_percentile(steady_tps, 50), 2) if steady_tps else None,
        "chunk_tok_s_p50": round(_percentile(chunk_tps, 50), 2),
        "verify_step_ms_p50": round(_percentile(vstep_ms, 50), 2) if vstep_ms else None,
        "est_accepted_per_step_p50": round(_percentile(acc_toks, 50), 2) if acc_toks else None,
        "runs": runs,
    }


def _write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark TTFT & ITL against muse-inference OpenAI server.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="", help="Model id (auto-discovered via /v1/models if empty)")
    ap.add_argument("--cases", default="short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k,agent_multiturn")
    ap.add_argument("--source", choices=("builtin", "real"), default="builtin", help="Prompt source for short/reasoning cases")
    ap.add_argument("--reps", type=int, default=3, help="Timed repetitions per single-turn case (after warmup)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-tokens-override", type=int, default=0, help="If >0, cap max_tokens for every case (useful for nsys profiling)")
    ap.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort passed to server (e.g. low)")
    ap.add_argument("--no-session-id", action="store_true", help="Do not send Muse-specific session_id or DELETE /v1/sessions (for llama-server/SGLang)")
    ap.add_argument("--health-path", default="/health", help="Health endpoint path (e.g. /health)")
    ap.add_argument("--send-timings-header", action="store_true", help="Run 1 non-streaming probe with x-muse-inference-timings: 1")
    ap.add_argument("--invariance-out", default="", help="If set, run 5 deterministic greedy prompts (256 tok) and write JSON snapshot")
    ap.add_argument("--prefix-invariance-out", default="", help="If set, compare warm 2-turn cached session vs cold full-history call")
    ap.add_argument("--diff-invariance", nargs=2, metavar=("REF_JSON", "CAND_JSON"), help="Diff two invariance JSON files and exit")
    ap.add_argument("--tag", default="baseline", help="Label for this run (e.g. baseline, no-drafter, opt-v1)")
    ap.add_argument("--out", default="", help="Output JSON path")
    ap.add_argument("--dry-run", action="store_true", help="Validate workloads and output schema without HTTP calls")
    a = ap.parse_args()

    if a.diff_invariance:
        ref = json.loads(open(a.diff_invariance[0], encoding="utf-8").read())
        cand = json.loads(open(a.diff_invariance[1], encoding="utf-8").read())
        res = diff_invariance(ref.get("records", []), cand.get("records", []))
        if a.out:
            _write_json(a.out, res)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if not a.out and not a.invariance_out and not a.prefix_invariance_out:
        ap.error("--out, --invariance-out, or --prefix-invariance-out is required")

    selected = [x.strip() for x in a.cases.split(",") if x.strip()]
    workloads = build_workloads(selected, source=a.source)
    gpu_info = query_gpu_info()
    effort = a.reasoning_effort or None

    if a.dry_run:
        report = {
            "tag": a.tag,
            "dry_run": True,
            "source": a.source,
            "gpu": gpu_info,
            "cases": {
                w["name"]: {
                    "n_turns": len(w["turns"]),
                    "max_tokens": a.max_tokens_override or w["max_tokens"],
                    "cold": bool(w.get("cold", False)),
                    "growing": bool(w.get("growing", False)),
                }
                for w in workloads
            },
        }
        if a.out:
            _write_json(a.out, report)
        print(f'[bench] {{"step": {len(workloads)}, "dry_run": true, "cases": {len(workloads)}}}', flush=True)
        return 0

    model = a.model or discover_model(a.base_url)
    use_sessions = not a.no_session_id
    print(f"[bench] target={a.base_url} model={model} tag={a.tag} source={a.source} sessions={use_sessions} gpu={gpu_info}", flush=True)

    if a.invariance_out:
        inv_records = []
        for idx, p in enumerate(INVARIANCE_PROMPTS, 1):
            sid = f"inv-{uuid.uuid4().hex[:8]}" if use_sessions else None
            m = stream_chat_completion(
                a.base_url,
                model,
                p["messages"],
                max_tokens=256,
                temperature=0.0,
                session_id=sid,
                reasoning_effort=effort,
                keep_full_text=True,
            )
            if sid:
                close_session(a.base_url, sid)
            inv_records.append(
                {
                    "id": p["id"],
                    "completion_tokens": m["completion_tokens"],
                    "output_text": m.get("output_text", ""),
                    "ttft_ms": m["ttft_ms"],
                    "decode_tok_s": m["decode_tok_s"],
                    "steady_decode_tok_s": m["steady_decode_tok_s"],
                    "est_accepted_per_step": m["est_accepted_per_step"],
                }
            )
            print(f'[bench] {{"step": {idx}, "invariance": "{p["id"]}", "toks": {m["completion_tokens"]}}}', flush=True)
        _write_json(a.invariance_out, {"tag": a.tag, "model": model, "reasoning_effort": effort, "records": inv_records})
        print(f"[bench] wrote invariance snapshot {a.invariance_out}", flush=True)
        if not a.out and not a.prefix_invariance_out:
            return 0

    if a.prefix_invariance_out:
        nonce = uuid.uuid4().hex[:8]
        sys_txt = f"[prefix-inv:{nonce}]\nYou are a precise GPU systems engineer.\n\n```python\n{_make_filler_code(1800, seed_offset=20)}```"
        t1_msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": "Briefly explain compute_tile_checksum."}]
        warm_sid = f"pinv-warm-{nonce}" if use_sessions else None
        t1 = stream_chat_completion(
            a.base_url, model, t1_msgs, max_tokens=128, temperature=0.0, session_id=warm_sid, reasoning_effort=effort, keep_full_text=True
        )
        t2_msgs = [
            *t1_msgs,
            {"role": "assistant", "content": t1.get("output_text", "OK.")},
            {"role": "user", "content": "Give 2 edge cases for compute_tile_checksum as short bullets."},
        ]
        warm_t2 = stream_chat_completion(
            a.base_url, model, t2_msgs, max_tokens=256, temperature=0.0, session_id=warm_sid, reasoning_effort=effort, keep_full_text=True
        )
        if warm_sid:
            close_session(a.base_url, warm_sid)

        # Fresh cold session with unique nonce on the exact same semantic conversation structure.
        cold_msgs = [dict(m) for m in t2_msgs]
        cold_msgs[0] = {"role": "system", "content": sys_txt.replace(f"[prefix-inv:{nonce}]", f"[prefix-inv:cold-{nonce}]")}
        cold_sid = f"pinv-cold-{nonce}" if use_sessions else None
        cold_t2 = stream_chat_completion(
            a.base_url, model, cold_msgs, max_tokens=256, temperature=0.0, session_id=cold_sid, reasoning_effort=effort, keep_full_text=True
        )
        if cold_sid:
            close_session(a.base_url, cold_sid)

        diff = diff_invariance(
            [{"id": "prefix_turn2", "output_text": cold_t2.get("output_text", "")}],
            [{"id": "prefix_turn2", "output_text": warm_t2.get("output_text", "")}],
        )
        _write_json(
            a.prefix_invariance_out,
            {
                "tag": a.tag,
                "warm_cached_tokens": warm_t2["cached_tokens"],
                "warm_cache_hit_ratio": warm_t2["cache_hit_ratio"],
                "warm_ttft_ms": warm_t2["ttft_ms"],
                "cold_cached_tokens": cold_t2["cached_tokens"],
                "cold_ttft_ms": cold_t2["ttft_ms"],
                "diff": diff,
            },
        )
        print(f"[bench] wrote prefix invariance {a.prefix_invariance_out}", flush=True)
        if not a.out:
            return 0

    step = 0
    results: dict[str, dict] = {}
    overall_peak_mib: float | None = None

    for w in workloads:
        name = w["name"]
        turns = w["turns"]
        max_tokens = a.max_tokens_override if a.max_tokens_override > 0 else w["max_tokens"]
        is_cold = bool(w.get("cold", False))
        is_growing = bool(w.get("growing", False))

        with PeakVramSampler(interval_s=0.25) as sampler:
            try:
                for wi in range(a.warmup):
                    if is_growing:
                        wmsgs = build_growing_turn_messages([], turns[0], system_prefix=w.get("system_prefix"))
                    else:
                        wmsgs = inject_cold_nonce(turns[0], f"warmup-{wi}-{uuid.uuid4().hex[:8]}") if is_cold else turns[0]
                    wsid = f"warm-{name}-{uuid.uuid4().hex[:8]}" if use_sessions else None
                    stream_chat_completion(
                        a.base_url,
                        model,
                        wmsgs,
                        max_tokens=min(32, max_tokens),
                        temperature=a.temperature,
                        top_p=a.top_p,
                        seed=a.seed,
                        session_id=wsid,
                        reasoning_effort=effort,
                    )
                    if wsid:
                        close_session(a.base_url, wsid)

                if not is_growing and len(turns) == 1:
                    runs = []
                    for rep in range(a.reps):
                        msgs = inject_cold_nonce(turns[0], f"{name}-r{rep}-{uuid.uuid4().hex[:8]}") if is_cold else turns[0]
                        sid = f"bench-{name}-{uuid.uuid4().hex[:8]}" if use_sessions else None
                        m = stream_chat_completion(
                            a.base_url,
                            model,
                            msgs,
                            max_tokens=max_tokens,
                            temperature=a.temperature,
                            top_p=a.top_p,
                            seed=(a.seed + rep) if a.seed is not None else None,
                            session_id=sid,
                            reasoning_effort=effort,
                        )
                        if sid:
                            close_session(a.base_url, sid)
                        m["rep"] = rep + 1
                        runs.append(m)
                        step += 1
                        print(
                            f'[bench] {{"step": {step}, "case": "{name}", "rep": {rep + 1}, '
                            f'"ttft_ms": {m["ttft_ms"]}, "tok_s": {m["decode_tok_s"]}, '
                            f'"steady_tok_s": {m["steady_decode_tok_s"]}, '
                            f'"vstep_ms": {m["verify_step_ms_p50"]}, '
                            f'"acc": {m["est_accepted_per_step"]}, "cached": {m["cached_tokens"]}}}',
                            flush=True,
                        )
                    summary = summarize_runs(runs)
                    summary["peak_vram_mib"] = sampler.peak_mib
                    results[name] = summary
                else:
                    turn_runs = []
                    history: list[dict] = []
                    prev_reply: str | None = None
                    sid = f"mt-{name}-{uuid.uuid4().hex[:8]}" if use_sessions else None
                    try:
                        for t_idx, turn_spec in enumerate(turns):
                            if is_growing:
                                msgs = build_growing_turn_messages(
                                    history,
                                    turn_spec,
                                    system_prefix=w.get("system_prefix") if t_idx == 0 else None,
                                    prev_assistant_text=prev_reply,
                                )
                                history = msgs
                            else:
                                msgs = turn_spec
                            m = stream_chat_completion(
                                a.base_url,
                                model,
                                msgs,
                                max_tokens=max_tokens,
                                temperature=a.temperature,
                                top_p=a.top_p,
                                seed=(a.seed + t_idx) if a.seed is not None else None,
                                session_id=sid,
                                reasoning_effort=effort,
                                keep_full_text=is_growing,
                            )
                            if is_growing:
                                prev_reply = m.pop("output_text", "")
                            m["turn"] = t_idx + 1
                            turn_runs.append(m)
                            step += 1
                            print(
                                f'[bench] {{"step": {step}, "case": "{name}", "turn": {t_idx + 1}, '
                                f'"ttft_ms": {m["ttft_ms"]}, "tok_s": {m["decode_tok_s"]}, '
                                f'"steady_tok_s": {m["steady_decode_tok_s"]}, '
                                f'"vstep_ms": {m["verify_step_ms_p50"]}, '
                                f'"acc": {m["est_accepted_per_step"]}, "cache_hit": {m["cache_hit_ratio"]}}}',
                                flush=True,
                            )
                    finally:
                        if sid:
                            close_session(a.base_url, sid)
                    warm_ratios = [r["cache_hit_ratio"] for r in turn_runs[1:] if r["cache_hit_ratio"] is not None]
                    results[name] = {
                        "turn1_ttft_ms": turn_runs[0]["ttft_ms"],
                        "warm_turns_ttft_p50_ms": round(_percentile([r["ttft_ms"] for r in turn_runs[1:]], 50), 2),
                        "warm_cache_hit_ratio_p50": round(_percentile(warm_ratios, 50), 4) if warm_ratios else None,
                        "peak_vram_mib": sampler.peak_mib,
                        "summary": summarize_runs(turn_runs),
                    }
            except Exception as exc:
                step += 1
                print(
                    f'[bench] {{"step": {step}, "case": "{name}", "error": {json.dumps(repr(exc))}}}',
                    flush=True,
                )
                results[name] = {"error": repr(exc), "peak_vram_mib": sampler.peak_mib}

        if sampler.peak_mib is not None and (overall_peak_mib is None or sampler.peak_mib > overall_peak_mib):
            overall_peak_mib = sampler.peak_mib

    server_probe = None
    if a.send_timings_header:
        probe_msgs = inject_cold_nonce(
            [{"role": "user", "content": "Explain briefly what a warp shuffle instruction does on NVIDIA GPUs."}],
            f"probe-{uuid.uuid4().hex[:8]}",
        )
        server_probe = probe_server_timings(
            a.base_url, model, probe_msgs, max_tokens=min(128, a.max_tokens_override or 128), reasoning_effort=effort
        )
        print(f"[bench] server_timings_probe={server_probe}", flush=True)

    gpu_after = query_gpu_info()
    report = {
        "tag": a.tag,
        "model": model,
        "source": a.source,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "seed": a.seed,
        "reasoning_effort": effort,
        "base_url": a.base_url,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_before": gpu_info,
        "gpu_after": gpu_after,
        "peak_vram_mib": overall_peak_mib,
        "server_timings_probe": server_probe,
        "results": results,
    }
    _write_json(a.out, report)
    print(f"[bench] wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
