#!/usr/bin/env python3
"""256K multi-turn coding-agent & needle-retrieval benchmark for Glimmer 1.5.

Generates deterministic multi-file codebases (Python/C++/TS) at specified token
tiers (e.g. 32k, 64k, 128k, 240k), plants 3 unique unambiguous needles per tier
at ~10% (early), ~50% (middle), and ~90% (late), and runs a strictly append-only
3-turn coding-agent conversation over OpenAI-compatible SSE streaming:

  - Turn 1 (cold ingest): asks for all 3 exact planted constants.
  - Turn 2 (cached follow-up #1): appends ~600-tok simulated git diff; asks for
    a helper referencing the early and late constants.
  - Turn 3 (cached follow-up #2): appends ~600-tok simulated test failure log;
    asks how to update MAX_RETRY_BACKOFF_MS and repeat its exact value.

Pure Python stdlib; uses transformers.AutoTokenizer if --tokenizer is provided
and installed, else a calibrated chars-per-token heuristic (~3.6 chars/token).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import subprocess
import statistics
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

TIER_TOKEN_MAP: dict[str, int] = {
    "16k": 16_000,
    "32k": 32_000,
    "64k": 64_000,
    "128k": 128_000,
    "200k": 200_000,
    "240k": 240_000,
    "256k": 245_000,
    "480k": 480_000,
    "512k": 495_000,
}

SYSTEM_PROMPT = (
    "You are a precise software engineering coding assistant. "
    "Answer concisely using only facts present in the repository files provided. "
    "When asked for constant values or identifiers, copy them verbatim."
)


def parse_tier_tokens(tier: str) -> int:
    key = tier.strip().lower()
    if key in TIER_TOKEN_MAP:
        return TIER_TOKEN_MAP[key]
    if key.endswith("k") and key[:-1].isdigit():
        return int(key[:-1]) * 1000
    if key.isdigit():
        return int(key)
    raise ValueError(f"Unrecognized tier specification: {tier!r}")


def _make_needles(tier: str) -> dict[str, str]:
    h = hashlib.sha256(f"muse-opt-256k-needle:{tier}".encode()).hexdigest()
    early_port = str(20000 + (int(h[0:6], 16) % 40000))
    mid_backoff = str(11000 + (int(h[6:12], 16) % 85000))
    late_magic = f"WAL_{h[12:20].upper()}"
    return {
        "early_grpc_port": early_port,
        "mid_retry_backoff_ms": mid_backoff,
        "late_schema_magic_token": late_magic,
    }


def _code_module_chunk(idx: int) -> str:
    """Return a realistic ~900-char deterministic code module (cycles py/cpp/ts)."""
    mod_kind = idx % 3
    if mod_kind == 0:
        return (
            f"# --- FILE: services/worker_{idx:04d}/handler.py ---\n"
            f"from dataclasses import dataclass\n"
            f"from typing import Optional\n\n"
            f"@dataclass\n"
            f"class WorkerConfig_{idx:04d}:\n"
            f"    batch_limit: int = {16 + (idx % 64)}\n"
            f"    timeout_ms: int = {500 + (idx % 9) * 100}\n"
            f"    shard_id: str = 'shard-{idx % 12:02d}'\n"
            f"    enable_tracing: bool = {str(idx % 2 == 0)}\n\n"
            f"def process_envelope_{idx:04d}(payload: dict, cfg: Optional[WorkerConfig_{idx:04d}] = None) -> dict:\n"
            f"    active = cfg or WorkerConfig_{idx:04d}()\n"
            f"    items = payload.get('records', [])[: active.batch_limit]\n"
            f"    digest = sum(len(str(x)) for x in items)\n"
            f"    return {{'shard': active.shard_id, 'count': len(items), 'digest': digest, 'ok': True}}\n\n"
        )
    if mod_kind == 1:
        return (
            f"// --- FILE: core/engine_{idx:04d}/accumulator.cpp ---\n"
            f"#include <cstdint>\n#include <vector>\n\n"
            f"namespace engine::m{idx:04d} {{\n"
            f"struct WindowStats_{idx:04d} {{\n"
            f"  int64_t total_bytes = 0;\n"
            f"  int64_t peak_slots = {64 + (idx % 128)};\n"
            f"  bool degraded = false;\n"
            f"}};\n\n"
            f"WindowStats_{idx:04d} fold_batch_{idx:04d}(const std::vector<int64_t>& sizes) {{\n"
            f"  WindowStats_{idx:04d} out;\n"
            f"  for (int64_t sz : sizes) {{\n"
            f"    if (sz > 0) out.total_bytes += sz;\n"
            f"    if (out.total_bytes > out.peak_slots * 4096) out.degraded = true;\n"
            f"  }}\n"
            f"  return out;\n"
            f"}}\n}}  // namespace engine::m{idx:04d}\n\n"
        )
    return (
        f"// --- FILE: web/client_{idx:04d}/codec.ts ---\n"
        f"export interface FrameMeta_{idx:04d} {{\n"
        f"  readonly channelId: number;\n"
        f"  readonly versionTag: string;\n"
        f"  readonly payloadBytes: number;\n"
        f"}}\n\n"
        f"export function encodeFrameHeader_{idx:04d}(meta: FrameMeta_{idx:04d}): string {{\n"
        f"  const tag = meta.versionTag.trim() || 'v{1 + (idx % 4)}';\n"
        f"  return `${{tag}}:${{meta.channelId}}:${{meta.payloadBytes}}:{idx:04d}`;\n"
        f"}}\n\n"
    )


def _needle_block(kind: str, value: str) -> str:
    if kind == "early":
        return (
            "# --- FILE: services/net/config.py ---\n"
            "# Canonical gRPC listener configuration for the control plane.\n"
            f"DEFAULT_GRPC_PORT = {value}\n"
            "GRPC_MAX_MESSAGE_BYTES = 16 * 1024 * 1024\n"
            "GRPC_KEEPALIVE_SEC = 30\n\n"
        )
    if kind == "middle":
        return (
            "// --- FILE: core/scheduler/retry.cpp ---\n"
            "// Canonical retry ceiling for transient dispatch failures.\n"
            "namespace core::scheduler {\n"
            f"constexpr int MAX_RETRY_BACKOFF_MS = {value};\n"
            "constexpr int BASE_RETRY_BACKOFF_MS = 125;\n"
            "}  // namespace core::scheduler\n\n"
        )
    return (
        "// --- FILE: storage/wal/header.ts ---\n"
        "// Canonical WAL segment header magic identifier.\n"
        f'export const SCHEMA_MAGIC_TOKEN = "{value}";\n'
        "export const WAL_HEADER_VERSION = 3;\n\n"
    )


def _simulated_git_diff() -> str:
    lines = [
        "```diff",
        "diff --git a/services/net/listener.py b/services/net/listener.py",
        "index 4f21a91..9c30be2 100644",
        "--- a/services/net/listener.py",
        "+++ b/services/net/listener.py",
        "@@ -1,18 +1,24 @@",
        " import logging",
        " from dataclasses import dataclass",
        " from services.net.config import DEFAULT_GRPC_PORT, GRPC_KEEPALIVE_SEC",
        " ",
        " logger = logging.getLogger(__name__)",
        " ",
        "+@dataclass(frozen=True)",
        "+class ListenerEndpoint:",
        "+    host: str",
        "+    port: int = DEFAULT_GRPC_PORT",
        "+    keepalive_s: int = GRPC_KEEPALIVE_SEC",
        "+    magic_token: str = ''",
        "+",
        " def build_bind_address(host: str, override_port: int | None = None) -> str:",
        "-    port = override_port if override_port is not None else 50051",
        "+    port = override_port if override_port is not None else DEFAULT_GRPC_PORT",
        "     return f'{host}:{port}'",
    ]
    # Pad deterministically to ~600 tokens (~2.2 KB) of realistic diff context.
    for i in range(18):
        lines.append(f"+# check-{i:02d}: keep listener health probe idempotent across shard reconnects")
    lines.append("```")
    return "\n".join(lines)


def _simulated_test_log() -> str:
    lines = [
        "```text",
        "$ pytest tests/test_scheduler_retry.py -v",
        "============================= test session starts ==============================",
        "platform linux -- Python 3.11.9, pytest-8.3.2",
        "collected 14 items",
        "",
    ]
    for i in range(12):
        lines.append(f"tests/test_scheduler_retry.py::test_backoff_case_{i:02d} PASSED")
    lines.extend([
        "tests/test_scheduler_retry.py::test_backoff_ceiling_alignment FAILED",
        "tests/test_scheduler_retry.py::test_jitter_upper_bound PASSED",
        "",
        "=================================== FAILURES ===================================",
        "E   AssertionError: scheduler retry ceiling mismatch against core/scheduler/retry.cpp",
        "E   Expected caller config to read MAX_RETRY_BACKOFF_MS directly instead of hardcoding 30000.",
    ])
    for i in range(16):
        lines.append(f"  trace frame {i:02d}: dispatch_loop -> compute_backoff -> clamp_ms -> retry_queue")
    lines.append("```")
    return "\n".join(lines)


def _try_load_tokenizer(tok_path: str | None):
    if not tok_path:
        return None
    from pathlib import Path

    p = Path(tok_path)
    tok_file = p / "tokenizer.json" if p.is_dir() else p
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
    except Exception:
        pass
    try:
        from transformers import PreTrainedTokenizerFast  # type: ignore

        if tok_file.is_file():
            tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_file))
            if tok.encode("hello", add_special_tokens=False):
                return tok
    except Exception:
        pass
    try:
        from tokenizers import Tokenizer  # type: ignore

        if tok_file.is_file():
            raw = Tokenizer.from_file(str(tok_file))
            if raw.encode("hello", add_special_tokens=False).ids:
                class _TokAdapter:
                    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                        return raw.encode(text, add_special_tokens=add_special_tokens).ids

                return _TokAdapter()
    except Exception:
        pass
    return None


def estimate_tokens(text: str, tokenizer: Any = None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return max(1, int(round(len(text) / 3.6)))


def build_corpus(tier: str, target_tokens: int, tokenizer: Any = None) -> tuple[str, dict[str, str], int]:
    """Build deterministic multi-file corpus with early/mid/late unique needles."""
    needles = _make_needles(tier)
    sample = _code_module_chunk(0) + _code_module_chunk(1) + _code_module_chunk(2)
    toks_per_chunk = max(1.0, estimate_tokens(sample, tokenizer) / 3.0)
    reserve_toks = 320  # system + prompt + needle blocks
    n_chunks = max(30, int(round(max(1000, target_tokens - reserve_toks) / toks_per_chunk)))

    # Refine chunk count with tokenizer if available (single pass calibration).
    if tokenizer is not None and n_chunks >= 30:
        probe_n = min(n_chunks, 24)
        probe_txt = "".join(_code_module_chunk(i) for i in range(probe_n))
        toks_per_chunk = max(1.0, estimate_tokens(probe_txt, tokenizer) / probe_n)
        n_chunks = max(30, int(round(max(1000, target_tokens - reserve_toks) / toks_per_chunk)))

    early_idx = max(1, int(round(n_chunks * 0.10)))
    mid_idx = max(early_idx + 1, int(round(n_chunks * 0.50)))
    late_idx = max(mid_idx + 1, int(round(n_chunks * 0.90)))

    parts: list[str] = [f"Repository snapshot for benchmark tier {tier}:\n\n"]
    for i in range(n_chunks):
        if i == early_idx:
            parts.append(_needle_block("early", needles["early_grpc_port"]))
        elif i == mid_idx:
            parts.append(_needle_block("middle", needles["mid_retry_backoff_ms"]))
        elif i == late_idx:
            parts.append(_needle_block("late", needles["late_schema_magic_token"]))
        parts.append(_code_module_chunk(i))
    corpus = "".join(parts)
    est_toks = estimate_tokens(corpus, tokenizer)
    return corpus, needles, est_toks


def build_agent_turns(tier: str, target_tokens: int, tokenizer: Any = None) -> tuple[list[dict[str, str]], dict[str, str], int]:
    """Return 3 turn user prompts (for strictly append-only history), needles, est tokens."""
    corpus, needles, est_toks = build_corpus(tier, target_tokens, tokenizer=tokenizer)
    turn1 = (
        f"{corpus}\n"
        "Find and report the exact values of these three constants from the repository above:\n"
        "1. DEFAULT_GRPC_PORT (in services/net/config.py)\n"
        "2. MAX_RETRY_BACKOFF_MS (in core/scheduler/retry.cpp)\n"
        "3. SCHEMA_MAGIC_TOKEN (in storage/wal/header.ts)\n"
        "Reply as JSON with keys early_grpc_port, mid_retry_backoff_ms, late_schema_magic_token."
    )
    turn2 = (
        f"Here is the latest `git diff` from the workspace:\n\n{_simulated_git_diff()}\n\n"
        "Write a concise Python helper `make_default_endpoint(host: str) -> ListenerEndpoint` "
        "that explicitly fills in the exact literal DEFAULT_GRPC_PORT and SCHEMA_MAGIC_TOKEN "
        "values from the repository files you read earlier."
    )
    turn3 = (
        f"Here is the latest test failure output:\n\n{_simulated_test_log()}\n\n"
        "In 2 sentences, explain how to align the caller config with MAX_RETRY_BACKOFF_MS "
        "from core/scheduler/retry.cpp and state its exact integer value."
    )
    return (
        [
            {"name": "turn1_cold_ingest", "user": turn1},
            {"name": "turn2_cached_diff", "user": turn2},
            {"name": "turn3_cached_testlog", "user": turn3},
        ],
        needles,
        est_toks,
    )


def score_needles(text: str, needles: dict[str, str], expected_keys: tuple[str, ...]) -> tuple[int, int, dict[str, bool]]:
    hits = {k: (needles[k] in text) for k in expected_keys}
    return sum(1 for v in hits.values() if v), len(expected_keys), hits


def append_turn_messages(
    history: list[dict[str, str]],
    user_text: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    prev_assistant_text: str | None = None,
) -> list[dict[str, str]]:
    """Build strictly append-only message list preserving prefix cache hits."""
    msgs = [dict(m) for m in history]
    if not msgs:
        msgs.append({"role": "system", "content": system_prompt})
    if prev_assistant_text is not None:
        msgs.append({"role": "assistant", "content": prev_assistant_text or "Understood."})
    msgs.append({"role": "user", "content": user_text})
    return msgs


class _VramPoller:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> float | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).decode("utf-8", errors="replace").strip().splitlines()
            if out:
                return float(out[0].strip())
        except Exception:
            return None
        return None

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self._sample()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        v = self._sample()
        if v is not None:
            self.peak_mib = v
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak_mib


def _close_session(base_url: str, session_id: str, timeout: float = 10.0) -> None:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    try:
        conn.request("DELETE", f"/v1/sessions/{urllib.parse.quote(session_id)}")
        resp = conn.getresponse()
        resp.read()
    except Exception:
        pass
    finally:
        conn.close()


def _post_chat_sse(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout: float,
    session_id: str | None = None,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if session_id:
        body["session_id"] = session_id
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    token_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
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
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {resp.status}: {err_body}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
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
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                token_times.append(now)
                n_events += 1
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
    finally:
        conn.close()

    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    gen_s = max(1e-6, t1 - first_tok_t) if first_tok_t is not None else 0.0

    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    comp_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    details = (usage.get("prompt_tokens_details") or {}) if isinstance(usage, dict) else {}
    cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
    if comp_tokens is None:
        comp_tokens = n_events

    hit_ratio = None
    uncached = prompt_tokens
    if isinstance(prompt_tokens, int) and prompt_tokens > 0 and isinstance(cached_tokens, int):
        hit_ratio = round(cached_tokens / prompt_tokens, 4)
        uncached = max(0, prompt_tokens - cached_tokens)

    prefill_tok_s = round(uncached / ttft_s, 1) if isinstance(uncached, int) and ttft_s > 0 else None
    decode_tok_s = round(comp_tokens / gen_s, 2) if gen_s > 0 and comp_tokens > 0 else None
    steps_ms = [
        (b - a) * 1000.0
        for a, b in zip(token_times, token_times[1:])
        if (b - a) * 1000.0 >= 10.0
    ]
    vstep_ms = round(statistics.median(steps_ms), 2) if len(steps_ms) >= 2 else None
    acc_per_step = (
        round((comp_tokens - 1) / len(steps_ms), 2)
        if isinstance(comp_tokens, int) and comp_tokens >= 2 and steps_ms
        else None
    )

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_ratio": hit_ratio,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft_s, 3),
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "vstep_ms": vstep_ms,
        "acc_per_step": acc_per_step,
        "total_s": round(total_s, 3),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def _expected_keys_for_turn(turn_name: str) -> tuple[str, ...]:
    if turn_name == "turn1_cold_ingest":
        return ("early_grpc_port", "mid_retry_backoff_ms", "late_schema_magic_token")
    if turn_name == "turn2_cached_diff":
        return ("early_grpc_port", "late_schema_magic_token")
    return ("mid_retry_backoff_ms",)


def run_benchmark(
    *,
    base_url: str,
    model: str,
    tiers: list[str],
    tokenizer_path: str | None = None,
    max_tokens: int = 256,
    reasoning_effort: str | None = "low",
    timeout: float = 600.0,
    use_sessions: bool = False,
) -> dict[str, Any]:
    tokenizer = _try_load_tokenizer(tokenizer_path)
    out: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "tiers": tiers,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "use_sessions": use_sessions,
        "tokenizer_used": bool(tokenizer is not None),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
    }

    for tier in tiers:
        target_toks = parse_tier_tokens(tier)
        turns, needles, est_toks = build_agent_turns(tier, target_toks, tokenizer=tokenizer)
        session_id = f"agent256k-{tier}-{uuid.uuid4().hex[:8]}" if use_sessions else None
        tier_entry: dict[str, Any] = {
            "target_tokens": target_toks,
            "est_corpus_tokens": est_toks,
            "session_id": session_id,
            "needles": needles,
            "turns": [],
        }
        history: list[dict[str, str]] = []
        prev_reply: str | None = None
        poller = _VramPoller(interval_s=0.5)
        poller.start()
        try:
            for idx, turn in enumerate(turns):
                history = append_turn_messages(
                    history,
                    turn["user"],
                    prev_assistant_text=prev_reply if idx > 0 else None,
                )
                try:
                    res = _post_chat_sse(
                        base_url,
                        model,
                        history,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                        timeout=timeout,
                        session_id=session_id,
                    )
                    combined = f"{res['content']}\n{res['reasoning']}"
                    exp_keys = _expected_keys_for_turn(turn["name"])
                    # Score primarily on assistant content; record reasoning-inclusive score too.
                    hits, total, hit_map = score_needles(res["content"], needles, exp_keys)
                    hits_any, _, _ = score_needles(combined, needles, exp_keys)
                    prev_reply = res["content"] or "Noted."
                    tier_entry["turns"].append({
                        "name": turn["name"],
                        "prompt_tokens": res["prompt_tokens"],
                        "cached_tokens": res["cached_tokens"],
                        "cache_hit_ratio": res["cache_hit_ratio"],
                        "completion_tokens": res["completion_tokens"],
                        "ttft_s": res["ttft_s"],
                        "prefill_tok_s": res["prefill_tok_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "vstep_ms": res["vstep_ms"],
                        "acc_per_step": res["acc_per_step"],
                        "total_s": res["total_s"],
                        "needle_hits": hits,
                        "needle_total": total,
                        "needle_hits_incl_reasoning": hits_any,
                        "needle_map": hit_map,
                        "content_preview": res["content"][:240],
                    })
                    print(
                        f"[{tier} {turn['name']}] ptok={res['prompt_tokens']} "
                        f"cached={res['cached_tokens']} ttft={res['ttft_s']:.2f}s "
                        f"prefill={res['prefill_tok_s']} tok/s decode={res['decode_tok_s']} tok/s "
                        f"vstep={res['vstep_ms']}ms acc={res['acc_per_step']} "
                        f"needles={hits}/{total} (incl_r={hits_any}/{total})",
                        flush=True,
                    )
                except Exception as exc:
                    err_s = f"{type(exc).__name__}: {exc}"
                    tier_entry["turns"].append({"name": turn["name"], "error": err_s})
                    tier_entry["error"] = err_s
                    print(f"[{tier} {turn['name']}] ERROR: {err_s}", flush=True)
                    break
        finally:
            if session_id:
                _close_session(base_url, session_id)
            tier_entry["peak_vram_mib"] = poller.stop()
        out["results"][tier] = tier_entry

    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="256K coding-agent & needle-retrieval benchmark")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--tiers", default="32k,64k,128k,240k")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--use-sessions", action="store_true", help="Send per-tier session_id and DELETE on tier end")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    effort = args.reasoning_effort if args.reasoning_effort.lower() != "none" else None
    result = run_benchmark(
        base_url=args.base_url,
        model=args.model,
        tiers=tiers,
        tokenizer_path=args.tokenizer,
        max_tokens=args.max_tokens,
        reasoning_effort=effort,
        timeout=args.timeout,
        use_sessions=args.use_sessions,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[bench_256k_agent] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
