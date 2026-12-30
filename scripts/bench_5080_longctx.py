#!/usr/bin/env python3
"""RTX 5080 (16 GB) long-context shootout (32K / 128K / 256K): smiddy vs Basalt v0.12.0.

Supports an optional --include-ollama mode that spawns a private single-slot
Ollama instance (OLLAMA_NUM_PARALLEL=1) without touching systemd's ollama.service.

Per (config, tier), runs:
  1. Warmup ("Hi", max_tokens=16) + 3 short prompts (france, bat, code, max_tokens=256)
     at the configured ctx budget to measure standing KV/offload penalty.
  2. Filled NIAH (Needle-in-a-Haystack) prompt at ~75% of ctx
     (32k -> ~24K, 128k -> ~96K, 256k -> ~192K tokens), max_tokens=128, temp=0.0,
     measuring prefill tok/s, TTFT, decode tok/s at depth, needle retrieval, and peak VRAM.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

SMIDDY_BIN = "/home/rje/src/python/smiddy/native/smiddy-serve/target/release/smiddy"
ENGINE_LIB = "/mnt/data/smiddy/build-cache/build-smiddy/libsmiddy_engine.so"
MODELS_DIR = "/mnt/data/smiddy/models"
BASALT_DIR = "/mnt/data/smiddy/bench-engines/basalt"
BASALT_BIN = f"{BASALT_DIR}/bin/basalt"
BASALT_MODELS = "/mnt/data/smiddy/bench-engines/basalt-models"
BASALT_LD = "/usr/local/lib/ollama/cuda_v13"

SYS_OLLAMA_BASE = "http://127.0.0.1:11434"
PRIV_OLLAMA_HOST = "127.0.0.1:11435"
PRIV_OLLAMA_BASE = f"http://{PRIV_OLLAMA_HOST}"
PRIV_OLLAMA_MODELS = "/usr/share/ollama/.ollama/models"

SMIDDY_HOST = "127.0.0.1"
SMIDDY_PORT = 8098
SMIDDY_BASE = f"http://{SMIDDY_HOST}:{SMIDDY_PORT}"

BASALT_HOST = "127.0.0.1"
BASALT_PORT = 8097
BASALT_BASE = f"http://{BASALT_HOST}:{BASALT_PORT}"

MAX_TOKENS_SHORT = 256
MAX_TOKENS_NIAH = 128
NEEDLE_KEY = "COBALT-9472-EMBER"
NEEDLE_LINE = (
    f"CRITICAL AUDIT RECORD: The vault calibration key for sector-7G is {NEEDLE_KEY}."
)
NIAH_QUESTION = (
    "\n\nQuestion: What is the vault calibration key for sector-7G from the log above? "
    "State the exact key first, then write a concise 5-line Python function parse_key(s) "
    "that extracts and validates the middle 4-digit number."
)

TIERS: dict[str, dict[str, int]] = {
    "32k": {"ctx": 32768, "target_tokens": 24000},
    "128k": {"ctx": 131072, "target_tokens": 96000},
    "256k": {"ctx": 262144, "target_tokens": 192000},
}

WARMUP_PROMPT = "Hi"
SHORT_PROMPTS: list[tuple[str, str]] = [
    ("france", "What is the capital of France? Answer in one short sentence."),
    (
        "bat",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How much does the ball cost? Explain briefly.",
    ),
    (
        "code",
        "Write a concise Python function merge_intervals(intervals) that merges overlapping "
        "[start, end] intervals, with a short docstring and 2 assert tests.",
    ),
]

SUBSYSTEMS = [
    "telemetry-ingest", "kv-allocator", "ring-arbiter", "shard-scheduler",
    "thermal-governor", "nvme-prefetch", "cache-evictor", "token-router",
    "batch-packer", "prompt-hasher", "page-reclaimer", "dma-bridge",
    "metric-exporter", "audit-writer", "quota-enforcer", "health-prober",
]
STATES = [
    "nominal", "steady", "rebalanced", "verified", "synced",
    "drained", "rotated", "checkpointed", "compacted", "calibrated",
]
REGIONS = [
    "north-bay", "east-vault", "west-rack", "south-hall",
    "core-a", "core-b", "edge-1", "edge-2", "stage-3", "lab-4",
]
ACTIONS = [
    "rotated journal segment and flushed parity blocks",
    "adjusted prefetch depth after measuring queue latency",
    "verified checksum manifest across active ring buffers",
    "completed scheduled compaction without stalling readers",
    "refreshed routing weights from latest throughput histogram",
    "archived cold telemetry slices to sequential storage",
    "confirmed zero CRC anomalies during burst replay window",
    "rebalanced page watermarks across NUMA memory domains",
    "trimmed stale index pointers following epoch rollover",
    "validated clock skew tolerances across peer monitors",
]


def _make_entry(rng: random.Random, idx: int) -> str:
    sub = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
    st = rng.choice(STATES)
    reg = rng.choice(REGIONS)
    act = rng.choice(ACTIONS)
    lat = rng.randint(12, 980)
    bw = rng.randint(4, 240)
    err = rng.randint(0, 3)
    node = rng.randint(10, 99)
    tag = f"{rng.randint(0, 0xFFFF):04X}"
    day = 1 + (idx % 28)
    hr = idx % 24
    mn = (idx * 7) % 60
    return (
        f"[2026-11-{day:02d} {hr:02d}:{mn:02d}] entry={idx:05d} node={reg}-{node} "
        f"subsystem={sub} status={st} digest={tag} latency_ms={lat} bw_mbps={bw} "
        f"retries={err}: {act}."
    )


def build_niah_prompt(target_tokens: int, chars_per_token: float = 4.25) -> str:
    """Build deterministic varied-vocabulary log haystack with needle at ~50% depth."""
    target_chars = int(target_tokens * chars_per_token)
    rng = random.Random(20261230 + target_tokens)
    header = (
        "Below is a chronological operations audit log from multiple datacenter subsystems. "
        "Read it carefully and answer the question at the end.\n\n"
    )
    entries: list[str] = []
    total_chars = len(header) + len(NEEDLE_LINE) + len(NIAH_QUESTION) + 16
    idx = 0
    while total_chars < target_chars:
        line = _make_entry(rng, idx)
        entries.append(line)
        total_chars += len(line) + 1
        idx += 1
    mid = len(entries) // 2
    entries.insert(mid, NEEDLE_LINE)
    return header + "\n".join(entries) + NIAH_QUESTION


# Calibrated chars_per_token per tokenizer family (verified via tokenizer.json).
TOKENIZER_CPT: dict[str, float] = {
    "glimmer": 3.353,
    "gemma4": 2.508,
    "qwen3": 2.673,
    "qwen4": 2.673,
}


def basalt_glimmer_args(tier: str, ctx: int, spec: int) -> list[str]:
    return [
        "--kv", "nvfp4",
        "--vram-reserve-mib", "300",
        "--kv-resident", "host",
        "--spec", str(spec),
        "--max-context", str(ctx),
    ]


CONFIGS: list[dict[str, Any]] = [
    {
        "id": "smiddy_glimmer15",
        "engine": "smiddy",
        "family": "glimmer_1_5",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "args": [
            "--data-path", f"{MODELS_DIR}/glimmer15-f7-safetensors/model.safetensors",
            "--tokenizer", "/mnt/data/smiddy/cache/target/tokenizer.json",
            "--model-id", "glimmer_1_5",
        ],
        "env": {},
    },
    {
        "id": "basalt_glimmer15_spec16",
        "engine": "basalt",
        "family": "glimmer_1_5",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "pack": f"{BASALT_MODELS}/Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "args_fn": lambda tier, ctx: basalt_glimmer_args(tier, ctx, spec=16),
    },
    {
        "id": "basalt_glimmer15_spec0",
        "engine": "basalt",
        "family": "glimmer_1_5",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "pack": f"{BASALT_MODELS}/Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "args_fn": lambda tier, ctx: basalt_glimmer_args(tier, ctx, spec=0),
    },
    {
        "id": "basalt_glimmer15_stq30",
        "engine": "basalt",
        "family": "glimmer_1_5",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "pack": f"{BASALT_MODELS}/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt",
        "args_fn": lambda tier, ctx: [
            "--kv", "int8", "--spec", "16", "--vram-reserve-mib", "300", "--max-context", str(ctx)
        ],
    },
    {
        "id": "smiddy_glimmer10_draft",
        "engine": "smiddy",
        "family": "glimmer_1_0",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "args": [
            "--data-path", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4",
            "--tokenizer", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/chat_template.jinja",
            "--model-id", "muse-glimmer-1.0",
        ],
        "env": {},
    },
    {
        "id": "smiddy_gemma4_rjevans_i8",
        "engine": "smiddy",
        "family": "gemma4_31b",
        "tok_family": "gemma4",
        "tiers": ["32k", "128k", "256k"],
        "args": [
            "--data-path", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans",
            "--tokenizer", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/chat_template.jinja",
            "--model-id", "gemma-4-31b-it",
        ],
        "env": {},
    },
    {
        "id": "basalt_gemma4_31b",
        "engine": "basalt",
        "family": "gemma4_31b",
        "tok_family": "gemma4",
        "tiers": ["32k"],
        "pack": f"{BASALT_MODELS}/Gemma-4-31B-it-NVFP4-F8.basalt",
        "args_fn": lambda tier, ctx: ["--kv", "fp8", "--vram-reserve-mib", "300", "--max-context", str(ctx)],
    },
    {
        "id": "smiddy_qwen3_30b_a3b_hr256",
        "engine": "smiddy",
        "family": "qwen3_30b_a3b",
        "tok_family": "qwen3",
        "tiers": ["32k"],
        "args": [
            "--data-path", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4",
            "--tokenizer", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/chat_template.jinja",
            "--model-id", "qwen3-30b-a3b",
        ],
        "env": {"SMIDDY_VRAM_HEADROOM_MB": "256"},
    },
    {
        "id": "smiddy_qwen4_35b_a3b",
        "engine": "smiddy",
        "family": "qwen4_35b_a3b",
        "tok_family": "qwen4",
        "tiers": ["32k", "128k"],
        "args": [
            "--data-path", f"{MODELS_DIR}/Qwen4-35B-A3B-NVFP4",
            "--tokenizer", f"{MODELS_DIR}/Qwen4-35B-A3B-NVFP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Qwen4-35B-A3B-NVFP4/chat_template.jinja",
            "--model-id", "qwen4-35b-a3b",
        ],
        "env": {"SMIDDY_KV_DTYPE": "i8", "SMIDDY_VRAM_HEADROOM_MB": "256"},
    },
    {
        "id": "basalt_qwen4_35b_default",
        "engine": "basalt",
        "family": "qwen4_35b_a3b",
        "tok_family": "qwen4",
        "tiers": ["32k", "128k", "256k"],
        "pack": f"{BASALT_MODELS}/Qwen4-35B-A3B-NVFP4.basalt",
        "args_fn": lambda tier, ctx: [
            "--kv", "int8", "--ple-io", "ram", "--vram-reserve-mib", "300", "--max-context", str(ctx)
        ],
    },
    {
        "id": "basalt_qwen4_35b_nvfp4",
        "engine": "basalt",
        "family": "qwen4_35b_a3b",
        "tok_family": "qwen4",
        "tiers": ["32k", "128k", "256k"],
        "pack": f"{BASALT_MODELS}/Qwen4-35B-A3B-NVFP4.basalt",
        "args_fn": lambda tier, ctx: [
            "--kv", "nvfp4", "--ple-io", "ram", "--vram-reserve-mib", "300", "--max-context", str(ctx)
        ],
    },
    {
        "id": "basalt_qwen4_35b_mtp",
        "engine": "basalt",
        "family": "qwen4_35b_a3b",
        "tok_family": "qwen4",
        "tiers": ["32k", "128k", "256k"],
        "pack": f"{BASALT_MODELS}/Qwen4-35B-A3B-NVFP4.basalt",
        "args_fn": lambda tier, ctx: [
            "--kv", "nvfp4", "--ple-io", "ram", "--vram-reserve-mib", "300", "--drafter", "mtp", "--max-context", str(ctx)
        ],
    },
]

OLLAMA_CONFIGS: list[dict[str, Any]] = [
    {
        "id": "ollama_muse_glimmer_p1",
        "engine": "ollama",
        "family": "glimmer_1_0",
        "tok_family": "glimmer",
        "tiers": ["32k", "128k"],
        "model": "muse-glimmer:latest",
    },
    {
        "id": "ollama_gemma4_31b_p1",
        "engine": "ollama",
        "family": "gemma4_31b",
        "tok_family": "gemma4",
        "tiers": ["32k", "128k", "256k"],
        "model": "gemma4:31b",
    },
    {
        "id": "ollama_qwen3_30b_a3b_p1",
        "engine": "ollama",
        "family": "qwen3_30b_a3b",
        "tok_family": "qwen3",
        "tiers": ["32k"],
        "model": "qwen3:30b-a3b",
    },
]


def query_gpu_info() -> dict[str, Any]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        return {"name": parts[0], "memory_total": parts[1], "driver": parts[2]}
    except Exception as exc:
        return {"error": str(exc)}


def vram_used_mib() -> int:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def git_head() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", "/home/rje/src/python/smiddy", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return r.stdout.strip()
    except Exception:
        return "unknown"


def basalt_version() -> str:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = BASALT_LD
    try:
        r = subprocess.run([BASALT_BIN, "--version"], env=env, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or r.stderr.strip()
    except Exception:
        return "unknown"


def unload_ollama_at(base_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/api/ps", timeout=3.0) as resp:
            models = (json.loads(resp.read().decode("utf-8")) or {}).get("models") or []
    except Exception:
        return
    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps({"model": name, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=20.0).read()
        except Exception:
            pass


def wait_gpu_idle(max_mib: int = 300, timeout_s: float = 25.0) -> int:
    deadline = time.monotonic() + timeout_s
    last = vram_used_mib()
    while time.monotonic() < deadline:
        if 0 <= last < max_mib:
            return last
        time.sleep(0.5)
        last = vram_used_mib()
    return last


class VramSampler:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mib = vram_used_mib()
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = vram_used_mib()
            if v > self.peak_mib:
                self.peak_mib = v
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thr.start()

    def stop(self) -> int:
        self._stop.set()
        self._thr.join(timeout=2.0)
        v = vram_used_mib()
        if v > self.peak_mib:
            self.peak_mib = v
        return self.peak_mib


def _model_id_from_args(args: list[str]) -> str:
    for i, a in enumerate(args):
        if a == "--model-id" and i + 1 < len(args):
            return args[i + 1]
    return "model"


def _openai_stream_one(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    t_end: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_count = 0
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None

    try:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:600]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc

    with resp_ctx as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                t_end = time.monotonic()
                break
            obj = json.loads(data_str)
            if obj.get("error"):
                raise RuntimeError(f"stream error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or ""
                if txt or rsn:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunk_count += 1
                    if txt:
                        content_parts.append(txt)
                    if rsn:
                        reasoning_parts.append(rsn)

    if t_end is None:
        t_end = time.monotonic()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    comp_toks = int(usage.get("completion_tokens") or chunk_count)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else None
    total_s = max(t_end - t0, 1e-6)
    decode_s = max(t_end - t_first, 1e-6) if t_first is not None else total_s
    e2e_tok_s = comp_toks / total_s
    decode_tok_s = (comp_toks - 1) / decode_s if comp_toks > 1 else e2e_tok_s
    prefill_tok_s = (
        (prompt_toks / (ttft_ms / 1000.0)) if (ttft_ms is not None and ttft_ms > 0 and prompt_toks > 0) else None
    )
    combined = content + "\n" + reasoning
    preview_src = content.strip() if content.strip() else reasoning.strip()
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "prefill_tok_s": round(prefill_tok_s, 1) if prefill_tok_s is not None else None,
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "server_timings": timings,
        "needle_pass": NEEDLE_KEY in combined,
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "preview": preview_src.replace("\n", "\\n")[:160],
    }


def _ollama_stream_one(
    base_url: str,
    model_name: str,
    ctx: int,
    prompt: str,
    max_tokens: int,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.0,
            "num_predict": max_tokens,
            "num_ctx": ctx,
        },
    }
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    t_end: float | None = None
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    final_obj: dict[str, Any] = {}
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(f"ollama error: {obj['error']}")
            msg = obj.get("message") or {}
            txt = msg.get("content") or ""
            thk = msg.get("thinking") or ""
            if txt or thk:
                if t_first is None:
                    t_first = time.monotonic()
                chunk_count += 1
                if txt:
                    content_parts.append(txt)
                if thk:
                    thinking_parts.append(thk)
            if obj.get("done"):
                t_end = time.monotonic()
                final_obj = obj
                break

    if t_end is None:
        t_end = time.monotonic()
    content = "".join(content_parts)
    thinking = "".join(thinking_parts)
    comp_toks = int(final_obj.get("eval_count") or chunk_count)
    prompt_toks = int(final_obj.get("prompt_eval_count") or 0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else None
    total_s = max(t_end - t0, 1e-6)
    decode_s = max(t_end - t_first, 1e-6) if t_first is not None else total_s
    e2e_tok_s = comp_toks / total_s
    decode_tok_s = (comp_toks - 1) / decode_s if comp_toks > 1 else e2e_tok_s
    prompt_dur_s = (final_obj.get("prompt_eval_duration") or 0) / 1e9
    eval_dur_s = (final_obj.get("eval_duration") or 0) / 1e9
    prefill_tok_s = (prompt_toks / prompt_dur_s) if prompt_dur_s > 0 and prompt_toks > 0 else (
        (prompt_toks / (ttft_ms / 1000.0)) if (ttft_ms and ttft_ms > 0 and prompt_toks > 0) else None
    )
    eval_tok_s = (comp_toks / eval_dur_s) if eval_dur_s > 0 else None
    combined = content + "\n" + thinking
    preview_src = content.strip() if content.strip() else thinking.strip()
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "finish_reason": final_obj.get("done_reason"),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "prefill_tok_s": round(prefill_tok_s, 1) if prefill_tok_s is not None else None,
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "eval_tok_s": round(eval_tok_s, 2) if eval_tok_s is not None else None,
        "e2e_tok_s": round(e2e_tok_s, 2),
        "needle_pass": NEEDLE_KEY in combined,
        "content_len": len(content),
        "reasoning_len": len(thinking),
        "preview": preview_src.replace("\n", "\\n")[:160],
    }


def wait_openai_ready(
    base_url: str,
    proc: subprocess.Popen[str],
    label: str,
    timeout_s: float = 240.0,
) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    items = data.get("data") or []
                    if items:
                        return items[0]["id"]
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{label} /v1/models timeout ({timeout_s}s)")


def _filter_logs(log_lines: list[str]) -> list[str]:
    keys = (
        "vram", "mib", "gib", "expert", "oom", "error", "kv", "drafter",
        "spec", "ple", "load", "accept", "ram", "offload", "prefix", "context", "ctx",
        "resident", "refus", "alloc", "fail", "pool",
    )
    return [ln for ln in log_lines if any(k in ln.lower() for k in keys)][-35:]


def run_openai_config_tier(
    cfg: dict[str, Any],
    tier: str,
    niah_prompt: str,
    skip_niah: bool = False,
) -> dict[str, Any]:
    engine = cfg["engine"]
    ctx = TIERS[tier]["ctx"]
    target_toks = TIERS[tier]["target_tokens"]

    if engine == "basalt":
        pack = cfg["pack"]
        if not pathlib.Path(pack).exists():
            return {
                "id": cfg["id"], "engine": engine, "family": cfg["family"], "tier": tier, "ctx": ctx,
                "status": "missing", "error": f"pack not found: {pack}",
            }
        extra_args = cfg["args_fn"](tier, ctx)
        cmd = [BASALT_BIN, "serve", pack, "--host", BASALT_HOST, "--port", str(BASALT_PORT), *extra_args]
        cwd = BASALT_DIR
        base_url = BASALT_BASE
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = BASALT_LD + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        kill_name = "basalt"
    else:
        extra_args = list(cfg["args"])
        cmd = [
            SMIDDY_BIN, "serve",
            "--backend", "native",
            "--engine-lib", ENGINE_LIB,
            "--no-auto-pull",
            "--context", str(ctx),
            "--host", SMIDDY_HOST,
            "--port", str(SMIDDY_PORT),
            *extra_args,
        ]
        cwd = None
        base_url = SMIDDY_BASE
        env = os.environ.copy()
        env.update(cfg.get("env") or {})
        kill_name = "smiddy"

    log_lines: list[str] = []
    t_spawn = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def drain() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            log_lines.append(ln.rstrip("\n"))

    drain_thr = threading.Thread(target=drain, daemon=True)
    drain_thr.start()
    sampler = VramSampler()
    sampler.start()
    try:
        server_model_id = wait_openai_ready(base_url, proc, engine, timeout_s=240.0)
        model_id = server_model_id if engine == "basalt" else _model_id_from_args(extra_args)
        load_s = time.monotonic() - t_spawn
        print(f"    loaded in {load_s:.2f}s (model_id={model_id})", flush=True)

        _ = _openai_stream_one(base_url, model_id, WARMUP_PROMPT, max_tokens=16, timeout=180.0)

        short_results: dict[str, Any] = {}
        for pname, ptext in SHORT_PROMPTS:
            res = _openai_stream_one(base_url, model_id, ptext, max_tokens=MAX_TOKENS_SHORT, timeout=300.0)
            res.pop("needle_pass", None)
            short_results[pname] = res
            print(
                f"    short/{pname:6s}: dec={res['decode_tok_s']:6.2f} e2e={res['e2e_tok_s']:6.2f} "
                f"ttft={res['ttft_ms']}ms toks={res['completion_tokens']}",
                flush=True,
            )

        niah_res: dict[str, Any]
        if skip_niah:
            niah_res = {"status": "skipped"}
        else:
            try:
                nr = _openai_stream_one(base_url, model_id, niah_prompt, max_tokens=MAX_TOKENS_NIAH, timeout=600.0)
                nr["status"] = "ok"
                nr["target_tokens"] = target_toks
                niah_res = nr
                print(
                    f"    niah/{tier:4s}: ptoks={nr['prompt_tokens']} prefill={nr['prefill_tok_s']}tok/s "
                    f"ttft={nr['ttft_ms']}ms dec={nr['decode_tok_s']:6.2f} "
                    f"needle={'PASS' if nr['needle_pass'] else 'FAIL'} | {nr['preview'][:70]}",
                    flush=True,
                )
            except Exception as nexc:
                niah_res = {
                    "status": "error",
                    "target_tokens": target_toks,
                    "error": str(nexc),
                }
                print(f"    niah/{tier:4s}: ERROR: {nexc}", flush=True)

        peak_mib = sampler.stop()
        return {
            "id": cfg["id"],
            "engine": engine,
            "family": cfg["family"],
            "tier": tier,
            "ctx": ctx,
            "cmd_args": extra_args,
            "env_overrides": cfg.get("env") or {},
            "status": "ok",
            "load_s": round(load_s, 3),
            "peak_vram_mib": peak_mib,
            "short_prompts": short_results,
            "median_short_decode_tok_s": round(
                statistics.median(r["decode_tok_s"] for r in short_results.values()), 2
            ),
            "median_short_e2e_tok_s": round(
                statistics.median(r["e2e_tok_s"] for r in short_results.values()), 2
            ),
            "median_short_ttft_ms": round(
                statistics.median(r["ttft_ms"] for r in short_results.values() if r["ttft_ms"] is not None), 2
            ),
            "niah": niah_res,
            "engine_logs": _filter_logs(log_lines),
        }
    except Exception as exc:
        peak_mib = sampler.stop()
        return {
            "id": cfg["id"],
            "engine": engine,
            "family": cfg["family"],
            "tier": tier,
            "ctx": ctx,
            "cmd_args": extra_args,
            "env_overrides": cfg.get("env") or {},
            "status": "error",
            "error": str(exc),
            "peak_vram_mib": peak_mib,
            "tail_logs": log_lines[-35:],
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        subprocess.run(["pkill", "-KILL", "-x", kill_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        drain_thr.join(timeout=2.0)


def run_private_ollama_tier(
    cfg: dict[str, Any],
    tier: str,
    niah_prompt: str,
    skip_niah: bool = False,
) -> dict[str, Any]:
    ctx = TIERS[tier]["ctx"]
    target_toks = TIERS[tier]["target_tokens"]
    model_name = cfg["model"]
    env = os.environ.copy()
    env.update({
        "OLLAMA_HOST": PRIV_OLLAMA_HOST,
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MODELS": PRIV_OLLAMA_MODELS,
    })
    log_lines: list[str] = []
    proc = subprocess.Popen(
        ["/usr/local/bin/ollama", "serve"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def drain() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            log_lines.append(ln.rstrip("\n"))

    drain_thr = threading.Thread(target=drain, daemon=True)
    drain_thr.start()
    sampler = VramSampler()
    sampler.start()
    try:
        deadline = time.monotonic() + 30.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"private ollama exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{PRIV_OLLAMA_BASE}/api/tags", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("private ollama /api/tags timeout")

        t0 = time.monotonic()
        _ = _ollama_stream_one(PRIV_OLLAMA_BASE, model_name, ctx, WARMUP_PROMPT, max_tokens=16, timeout=240.0)
        load_s = time.monotonic() - t0
        short_results: dict[str, Any] = {}
        for pname, ptext in SHORT_PROMPTS:
            res = _ollama_stream_one(PRIV_OLLAMA_BASE, model_name, ctx, ptext, max_tokens=MAX_TOKENS_SHORT, timeout=300.0)
            res.pop("needle_pass", None)
            short_results[pname] = res
            print(
                f"    short/{pname:6s}: dec={res['decode_tok_s']:6.2f} e2e={res['e2e_tok_s']:6.2f} "
                f"ttft={res['ttft_ms']}ms toks={res['completion_tokens']}",
                flush=True,
            )

        niah_res: dict[str, Any]
        if skip_niah:
            niah_res = {"status": "skipped"}
        else:
            try:
                nr = _ollama_stream_one(PRIV_OLLAMA_BASE, model_name, ctx, niah_prompt, max_tokens=MAX_TOKENS_NIAH, timeout=600.0)
                nr["status"] = "ok"
                nr["target_tokens"] = target_toks
                niah_res = nr
                print(
                    f"    niah/{tier:4s}: ptoks={nr['prompt_tokens']} prefill={nr['prefill_tok_s']}tok/s "
                    f"ttft={nr['ttft_ms']}ms dec={nr['decode_tok_s']:6.2f} "
                    f"needle={'PASS' if nr['needle_pass'] else 'FAIL'}",
                    flush=True,
                )
            except Exception as nexc:
                niah_res = {"status": "error", "target_tokens": target_toks, "error": str(nexc)}
                print(f"    niah/{tier:4s}: ERROR: {nexc}", flush=True)

        peak_mib = sampler.stop()
        return {
            "id": cfg["id"],
            "engine": "ollama",
            "family": cfg["family"],
            "tier": tier,
            "ctx": ctx,
            "cmd_args": ["OLLAMA_NUM_PARALLEL=1", f"num_ctx={ctx}"],
            "status": "ok",
            "load_s": round(load_s, 3),
            "peak_vram_mib": peak_mib,
            "short_prompts": short_results,
            "median_short_decode_tok_s": round(
                statistics.median(r["decode_tok_s"] for r in short_results.values()), 2
            ),
            "median_short_e2e_tok_s": round(
                statistics.median(r["e2e_tok_s"] for r in short_results.values()), 2
            ),
            "median_short_ttft_ms": round(
                statistics.median(r["ttft_ms"] for r in short_results.values() if r["ttft_ms"] is not None), 2
            ),
            "niah": niah_res,
            "engine_logs": _filter_logs(log_lines),
        }
    except Exception as exc:
        peak_mib = sampler.stop()
        return {
            "id": cfg["id"], "engine": "ollama", "family": cfg["family"], "tier": tier, "ctx": ctx,
            "status": "error", "error": str(exc), "peak_vram_mib": peak_mib, "tail_logs": log_lines[-35:],
        }
    finally:
        unload_ollama_at(PRIV_OLLAMA_BASE)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        drain_thr.join(timeout=2.0)


def _merge_entries(existing: list[dict[str, Any]], new_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for e in existing:
        k = (e["id"], e["tier"])
        if k not in by_key:
            order.append(k)
        by_key[k] = e
    for e in new_entries:
        k = (e["id"], e["tier"])
        if k not in by_key:
            order.append(k)
        by_key[k] = e
    return [by_key[k] for k in order]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated config IDs to run")
    ap.add_argument("--tiers", default="32k,128k,256k", help="Comma-separated tiers (32k,128k,256k)")
    ap.add_argument("--out", default="/mnt/data/smiddy/runs/shootout_5080_longctx.json")
    ap.add_argument("--merge", action="store_true", help="Merge into existing --out JSON by (id, tier)")
    ap.add_argument("--include-ollama", action="store_true", help="Also run private OLLAMA_NUM_PARALLEL=1 configs")
    ap.add_argument("--skip-niah", action="store_true", help="Run only short prompts at configured ctx")
    ap.add_argument("--cpt", default="", help="Override chars/token JSON map, e.g. '{\"glimmer\":4.1}'")
    args = ap.parse_args()

    cpt_map = dict(TOKENIZER_CPT)
    if args.cpt.strip():
        cpt_map.update(json.loads(args.cpt))

    all_configs = list(CONFIGS) + (list(OLLAMA_CONFIGS) if args.include_ollama else [])
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [c for c in all_configs if c["id"] in wanted]
        if not selected:
            print(f"No configs matched --only={args.only}", file=sys.stderr)
            return 2
    else:
        selected = all_configs

    wanted_tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in wanted_tiers:
        if t not in TIERS:
            print(f"Unknown tier: {t}", file=sys.stderr)
            return 2

    jobs: list[tuple[dict[str, Any], str]] = []
    for cfg in selected:
        for t in cfg["tiers"]:
            if t in wanted_tiers:
                jobs.append((cfg, t))

    if not jobs:
        print("No (config, tier) jobs selected.", file=sys.stderr)
        return 2

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_entries: list[dict[str, Any]] = []
    if args.merge and out_path.exists():
        try:
            old = json.loads(out_path.read_text())
            existing_entries = old.get("results") or []
        except Exception as exc:
            print(f"[warn] failed to load existing {out_path} for merge: {exc}", flush=True)

    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": query_gpu_info(),
        "smiddy_git_head": git_head(),
        "basalt_version": basalt_version(),
        "tiers": TIERS,
        "tokenizer_cpt": cpt_map,
        "max_tokens_short": MAX_TOKENS_SHORT,
        "max_tokens_niah": MAX_TOKENS_NIAH,
        "temperature": 0.0,
    }

    prompt_cache: dict[tuple[str, str], str] = {}

    def get_niah(tok_family: str, tier: str) -> str:
        cpt = cpt_map.get(tok_family, 4.25)
        key = (f"{cpt:.3f}", tier)
        if key not in prompt_cache:
            prompt_cache[key] = build_niah_prompt(TIERS[tier]["target_tokens"], chars_per_token=cpt)
        return prompt_cache[key]

    new_entries: list[dict[str, Any]] = []
    for i, (cfg, tier) in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] === {cfg['id']} @ {tier} (ctx={TIERS[tier]['ctx']}) ===", flush=True)
        unload_ollama_at(SYS_OLLAMA_BASE)
        idle = wait_gpu_idle()
        niah_prompt = get_niah(cfg["tok_family"], tier)
        if cfg["engine"] == "ollama":
            res = run_private_ollama_tier(cfg, tier, niah_prompt, skip_niah=args.skip_niah)
        else:
            res = run_openai_config_tier(cfg, tier, niah_prompt, skip_niah=args.skip_niah)
        res["pre_run_vram_mib"] = idle
        new_entries.append(res)
        merged = _merge_entries(existing_entries, new_entries)
        out_path.write_text(json.dumps({"meta": meta, "results": merged}, indent=2) + "\n")
        if res["status"] == "ok":
            nh = res["niah"]
            nh_str = (
                f"prefill={nh.get('prefill_tok_s')} dec_at_depth={nh.get('decode_tok_s')} "
                f"ptoks={nh.get('prompt_tokens')} needle={'PASS' if nh.get('needle_pass') else 'FAIL'}"
                if nh.get("status") == "ok"
                else f"niah={nh.get('status')}:{str(nh.get('error',''))[:50]}"
            )
            print(
                f"  -> OK: short_dec={res['median_short_decode_tok_s']} ttft={res['median_short_ttft_ms']}ms "
                f"vram={res['peak_vram_mib']}MiB load={res['load_s']}s | {nh_str}",
                flush=True,
            )
        else:
            print(f"  -> {res['status'].upper()}: {res.get('error')}", flush=True)
            for ln in res.get("tail_logs", [])[-10:]:
                print(f"     {ln}", flush=True)

    final_mib = wait_gpu_idle()
    meta["post_run_vram_mib"] = final_mib
    merged = _merge_entries(existing_entries, new_entries)
    out_path.write_text(json.dumps({"meta": meta, "results": merged}, indent=2) + "\n")

    print("\n=== LONG-CONTEXT SHOOTOUT SUMMARY ===")
    for e in merged:
        if e["status"] == "ok":
            nh = e.get("niah") or {}
            if nh.get("status") == "ok":
                nh_s = (
                    f"ptoks={nh['prompt_tokens']:6d} pref={nh['prefill_tok_s']:7.1f} "
                    f"d_dep={nh['decode_tok_s']:6.2f} {'PASS' if nh['needle_pass'] else 'FAIL'}"
                )
            else:
                nh_s = f"niah={nh.get('status', 'n/a')}"
            print(
                f"  {e['id']:28s} {e['tier']:4s} short={e['median_short_decode_tok_s']:6.2f} "
                f"ttft={e['median_short_ttft_ms']:6.1f}ms {nh_s} vram={e['peak_vram_mib']:5d}MiB"
            )
        else:
            print(f"  {e['id']:28s} {e['tier']:4s} {e['status'].upper():7s}: {str(e.get('error',''))[:70]}")
    print(f"\nPost-run VRAM: {final_mib} MiB | Report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
