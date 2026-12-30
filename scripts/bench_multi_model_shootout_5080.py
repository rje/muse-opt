#!/usr/bin/env python3
"""Apples-to-apples multi-model shootout on local RTX 5080: smiddy vs ollama.

Strictly unloads every engine between runs (`keep_alive: 0` + `/api/ps` empty +
`nvidia-smi` memory < 300 MiB). Measures streaming TTFT, decode tok/s, e2e tok/s,
peak VRAM, load time, and (for Ollama) server-reported eval_tok_s.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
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
OLLAMA_BASE = "http://127.0.0.1:11434"
SMIDDY_HOST = "127.0.0.1"
SMIDDY_PORT = 8098
SMIDDY_BASE = f"http://{SMIDDY_HOST}:{SMIDDY_PORT}"
CTX = 2048
MAX_TOKENS = 256

WARMUP_PROMPT = "Hi"
PROMPTS: list[tuple[str, str]] = [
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

CONFIGS: list[dict[str, Any]] = [
    {
        "id": "smiddy_glimmer15",
        "engine": "smiddy",
        "family": "glimmer_1_5",
        "args": [
            "--data-path", f"{MODELS_DIR}/glimmer15-f7-safetensors/model.safetensors",
            "--tokenizer", "/mnt/data/smiddy/cache/target/tokenizer.json",
            "--model-id", "glimmer_1_5",
        ],
        "env": {},
    },
    {
        "id": "smiddy_glimmer10_draft",
        "engine": "smiddy",
        "family": "glimmer_1_0",
        "args": [
            "--data-path", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4",
            "--tokenizer", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/chat_template.jinja",
            "--model-id", "muse-glimmer-1.0",
            "--offload-mlps", "6",
        ],
        "env": {},
    },
    {
        "id": "smiddy_glimmer10_nodraft",
        "engine": "smiddy",
        "family": "glimmer_1_0",
        "args": [
            "--data-path", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4",
            "--tokenizer", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Muse-Glimmer-30B-NVFP4/chat_template.jinja",
            "--model-id", "muse-glimmer-1.0",
            "--offload-mlps", "6",
        ],
        "env": {"SMIDDY_NO_DRAFT": "1"},
    },
    {
        "id": "ollama_muse_glimmer",
        "engine": "ollama",
        "family": "glimmer_1_0",
        "model": "muse-glimmer:latest",
    },
    {
        "id": "smiddy_gemma4_rjevans_i8",
        "engine": "smiddy",
        "family": "gemma4_31b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans",
            "--tokenizer", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/chat_template.jinja",
            "--model-id", "gemma-4-31b-it",
        ],
        "env": {},
    },
    {
        "id": "smiddy_gemma4_rjevans_bf16",
        "engine": "smiddy",
        "family": "gemma4_31b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans",
            "--tokenizer", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4-rjevans/chat_template.jinja",
            "--model-id", "gemma-4-31b-it",
            "--kv-dtype", "bf16",
        ],
        "env": {},
    },
    {
        "id": "smiddy_gemma4_nvidia_partial",
        "engine": "smiddy",
        "family": "gemma4_31b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4",
            "--tokenizer", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Gemma-4-31B-IT-NVFP4/chat_template.jinja",
            "--model-id", "gemma-4-31b-it",
        ],
        "env": {},
    },
    {
        "id": "ollama_gemma4_31b",
        "engine": "ollama",
        "family": "gemma4_31b",
        "model": "gemma4:31b",
    },
    {
        "id": "smiddy_qwen3_30b_a3b",
        "engine": "smiddy",
        "family": "qwen3_30b_a3b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4",
            "--tokenizer", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/chat_template.jinja",
            "--model-id", "qwen3-30b-a3b",
        ],
        "env": {},
    },
    {
        "id": "smiddy_qwen3_30b_a3b_hr256",
        "engine": "smiddy",
        "family": "qwen3_30b_a3b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4",
            "--tokenizer", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/tokenizer.json",
            "--chat-template", f"{MODELS_DIR}/Qwen3-30B-A3B-FP4/chat_template.jinja",
            "--model-id", "qwen3-30b-a3b",
        ],
        "env": {"SMIDDY_VRAM_HEADROOM_MB": "256"},
    },
    {
        "id": "ollama_qwen3_30b_a3b",
        "engine": "ollama",
        "family": "qwen3_30b_a3b",
        "model": "qwen3:30b-a3b",
    },
    {
        "id": "ollama_qwen36_35b",
        "engine": "ollama",
        "family": "qwen3_30b_a3b",
        "model": "qwen3.6:35b",
    },
    {
        "id": "smiddy_qwen3_1_7b",
        "engine": "smiddy",
        "family": "qwen3_1_7b",
        "args": [
            "--data-path", f"{MODELS_DIR}/Qwen3-1.7B",
            "--tokenizer", f"{MODELS_DIR}/Qwen3-1.7B/tokenizer.json",
            "--model-id", "qwen3-1.7b",
        ],
        "env": {},
    },
    {
        "id": "ollama_qwen3_1_7b",
        "engine": "ollama",
        "family": "qwen3_1_7b",
        "model": "qwen3:1.7b",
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


def ollama_version() -> str:
    try:
        r = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or r.stderr.strip()
    except Exception:
        return "unknown"


def http_json(url: str, data: dict[str, Any] | None = None, timeout: float = 15.0) -> Any:
    body = None if data is None else json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def unload_ollama_all(timeout_s: float = 25.0) -> None:
    try:
        ps = http_json(f"{OLLAMA_BASE}/api/ps", timeout=5.0)
        models = ps.get("models") or []
    except Exception:
        return
    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        try:
            http_json(f"{OLLAMA_BASE}/api/generate", {"model": name, "keep_alive": 0}, timeout=20.0)
        except Exception as exc:
            print(f"  [warn] failed to unload ollama model {name}: {exc}", flush=True)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            ps = http_json(f"{OLLAMA_BASE}/api/ps", timeout=5.0)
            if not (ps.get("models") or []):
                return
        except Exception:
            return
        time.sleep(0.5)


def wait_gpu_idle(max_mib: int = 300, timeout_s: float = 20.0) -> int:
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


def _smiddy_stream_one(model_id: str, prompt: str, max_tokens: int, timeout: float = 300.0) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{SMIDDY_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    t_end: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_tok_count = 0
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                t_end = time.monotonic()
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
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
                    chunk_tok_count += 1
                    if txt:
                        content_parts.append(txt)
                    if rsn:
                        reasoning_parts.append(rsn)

    if t_end is None:
        t_end = time.monotonic()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    comp_toks = int(usage.get("completion_tokens") or chunk_tok_count)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else None
    total_s = max(t_end - t0, 1e-6)
    decode_s = max(t_end - t_first, 1e-6) if t_first is not None else total_s
    e2e_tok_s = comp_toks / total_s
    decode_tok_s = (comp_toks - 1) / decode_s if comp_toks > 1 else e2e_tok_s
    preview_src = content.strip() if content.strip() else reasoning.strip()
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "preview": preview_src.replace("\n", "\\n")[:160],
    }


def _ollama_stream_one(model: str, prompt: str, max_tokens: int, timeout: float = 300.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.0,
            "num_predict": max_tokens,
            "num_ctx": CTX,
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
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
    eval_count = int(final_obj.get("eval_count") or chunk_count)
    prompt_eval_count = int(final_obj.get("prompt_eval_count") or 0)
    eval_dur_s = (final_obj.get("eval_duration") or 0) / 1e9
    prompt_dur_s = (final_obj.get("prompt_eval_duration") or 0) / 1e9
    load_dur_s = (final_obj.get("load_duration") or 0) / 1e9
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else None
    total_s = max(t_end - t0, 1e-6)
    decode_s = max(t_end - t_first, 1e-6) if t_first is not None else total_s
    e2e_tok_s = eval_count / total_s
    decode_tok_s = (eval_count - 1) / decode_s if eval_count > 1 else e2e_tok_s
    eval_tok_s = eval_count / eval_dur_s if eval_dur_s > 1e-6 else None
    prompt_tok_s = prompt_eval_count / prompt_dur_s if prompt_dur_s > 1e-6 else None
    preview_src = content.strip() if content.strip() else thinking.strip()
    return {
        "prompt_tokens": prompt_eval_count,
        "completion_tokens": eval_count,
        "finish_reason": final_obj.get("done_reason"),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "eval_tok_s": round(eval_tok_s, 2) if eval_tok_s is not None else None,
        "prompt_eval_tok_s": round(prompt_tok_s, 2) if prompt_tok_s is not None else None,
        "load_s": round(load_dur_s, 3),
        "content_len": len(content),
        "reasoning_len": len(thinking),
        "preview": preview_src.replace("\n", "\\n")[:160],
    }


def run_smiddy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    cmd = [
        SMIDDY_BIN,
        "serve",
        "--backend", "native",
        "--engine-lib", ENGINE_LIB,
        "--no-auto-pull",
        "--context", str(CTX),
        "--host", SMIDDY_HOST,
        "--port", str(SMIDDY_PORT),
        *cfg["args"],
    ]
    env = os.environ.copy()
    env.update(cfg.get("env") or {})
    model_id = _model_id_from_args(cfg["args"])

    log_lines: list[str] = []
    t_spawn = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def drain_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line.rstrip("\n"))

    drain_thr = threading.Thread(target=drain_logs, daemon=True)
    drain_thr.start()

    sampler = VramSampler()
    sampler.start()
    try:
        # Wait for /health
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"smiddy exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{SMIDDY_BASE}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.25)
        if not ready:
            raise RuntimeError("smiddy /health timeout (180s)")
        load_s = time.monotonic() - t_spawn

        # Warmup
        _ = _smiddy_stream_one(model_id, WARMUP_PROMPT, max_tokens=16, timeout=180.0)

        results: dict[str, Any] = {}
        for pname, ptext in PROMPTS:
            res = _smiddy_stream_one(model_id, ptext, max_tokens=MAX_TOKENS, timeout=300.0)
            results[pname] = res
            print(
                f"    {pname:6s}: dec={res['decode_tok_s']:6.2f} e2e={res['e2e_tok_s']:6.2f} "
                f"ttft={res['ttft_ms']}ms toks={res['completion_tokens']} | {res['preview'][:80]}",
                flush=True,
            )

        peak_mib = sampler.stop()
        # Capture interesting engine log lines (resident/offloaded/kv/lru/draft/moe/vram)
        keys = ("resident", "offload", "kv_dtype", "lru", "draft", "moe", "headroom", "async_dma", "prefix", "error", "vram")
        engine_logs = [ln for ln in log_lines if any(k in ln.lower() for k in keys)][-25:]
        return {
            "id": cfg["id"],
            "engine": "smiddy",
            "family": cfg["family"],
            "status": "ok",
            "load_s": round(load_s, 3),
            "peak_vram_mib": peak_mib,
            "env_overrides": cfg.get("env") or {},
            "prompts": results,
            "median_decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in results.values()), 2),
            "median_e2e_tok_s": round(statistics.median(r["e2e_tok_s"] for r in results.values()), 2),
            "median_ttft_ms": round(
                statistics.median(r["ttft_ms"] for r in results.values() if r["ttft_ms"] is not None), 2
            ),
            "engine_logs": engine_logs,
        }
    except Exception as exc:
        peak_mib = sampler.stop()
        return {
            "id": cfg["id"],
            "engine": "smiddy",
            "family": cfg["family"],
            "status": "error",
            "error": str(exc),
            "peak_vram_mib": peak_mib,
            "tail_logs": log_lines[-25:],
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        drain_thr.join(timeout=2.0)


def run_ollama_config(cfg: dict[str, Any]) -> dict[str, Any]:
    model = cfg["model"]
    sampler = VramSampler()
    sampler.start()
    try:
        # Warmup loads the model into VRAM
        warm = _ollama_stream_one(model, WARMUP_PROMPT, max_tokens=16, timeout=300.0)
        load_s = warm.get("load_s")

        # Check Ollama /api/ps for size_vram
        ps_info: dict[str, Any] = {}
        try:
            ps = http_json(f"{OLLAMA_BASE}/api/ps", timeout=5.0)
            for m in ps.get("models") or []:
                if m.get("name") == model or m.get("model") == model:
                    ps_info = {
                        "size_bytes": m.get("size"),
                        "size_vram_bytes": m.get("size_vram"),
                        "context_length": m.get("context_length"),
                    }
                    break
        except Exception:
            pass

        results: dict[str, Any] = {}
        for pname, ptext in PROMPTS:
            res = _ollama_stream_one(model, ptext, max_tokens=MAX_TOKENS, timeout=300.0)
            results[pname] = res
            print(
                f"    {pname:6s}: dec={res['decode_tok_s']:6.2f} eval={res['eval_tok_s']} "
                f"e2e={res['e2e_tok_s']:6.2f} ttft={res['ttft_ms']}ms toks={res['completion_tokens']} | {res['preview'][:80]}",
                flush=True,
            )

        peak_mib = sampler.stop()
        eval_vals = [r["eval_tok_s"] for r in results.values() if r["eval_tok_s"] is not None]
        return {
            "id": cfg["id"],
            "engine": "ollama",
            "family": cfg["family"],
            "model": model,
            "status": "ok",
            "load_s": load_s,
            "peak_vram_mib": peak_mib,
            "ollama_ps": ps_info,
            "prompts": results,
            "median_decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in results.values()), 2),
            "median_eval_tok_s": round(statistics.median(eval_vals), 2) if eval_vals else None,
            "median_e2e_tok_s": round(statistics.median(r["e2e_tok_s"] for r in results.values()), 2),
            "median_ttft_ms": round(
                statistics.median(r["ttft_ms"] for r in results.values() if r["ttft_ms"] is not None), 2
            ),
        }
    except Exception as exc:
        peak_mib = sampler.stop()
        return {
            "id": cfg["id"],
            "engine": "ollama",
            "family": cfg["family"],
            "model": model,
            "status": "error",
            "error": str(exc),
            "peak_vram_mib": peak_mib,
        }
    finally:
        unload_ollama_all()


def print_summary(entries: list[dict[str, Any]]) -> None:
    print("\n=== SUMMARY ===")
    hdr = f"{'ID':30s} {'FAMILY':14s} {'STATUS':6s} {'DEC':>7s} {'EVAL':>7s} {'E2E':>7s} {'TTFTms':>8s} {'VRAM':>6s} {'LOADs':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for e in entries:
        if e["status"] != "ok":
            print(f"{e['id']:30s} {e['family']:14s} {'ERROR':6s} {e.get('error','')[:50]}")
            continue
        ev = f"{e['median_eval_tok_s']:7.2f}" if e.get("median_eval_tok_s") is not None else f"{'-':>7s}"
        ld = f"{e['load_s']:6.2f}" if e.get("load_s") is not None else f"{'-':>6s}"
        print(
            f"{e['id']:30s} {e['family']:14s} {'ok':6s} "
            f"{e['median_decode_tok_s']:7.2f} {ev} {e['median_e2e_tok_s']:7.2f} "
            f"{e['median_ttft_ms']:8.1f} {e['peak_vram_mib']:6d} {ld}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated config IDs to run")
    ap.add_argument("--out", default="/mnt/data/smiddy/runs/shootout_5080_multi_model.json")
    args = ap.parse_args()

    selected = CONFIGS
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [c for c in CONFIGS if c["id"] in wanted]
        if not selected:
            print(f"No configs matched --only={args.only}", file=sys.stderr)
            return 2

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": query_gpu_info(),
        "ollama_version": ollama_version(),
        "ollama_num_parallel": 4,
        "git_head": git_head(),
        "ctx": CTX,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "prompts": {k: v for k, v in PROMPTS},
    }

    entries: list[dict[str, Any]] = []
    for idx, cfg in enumerate(selected, 1):
        print(f"\n[{idx}/{len(selected)}] === {cfg['id']} ({cfg['engine']} / {cfg['family']}) ===", flush=True)
        unload_ollama_all()
        idle_mib = wait_gpu_idle(max_mib=300, timeout_s=20.0)
        if idle_mib >= 300:
            print(f"  [warn] GPU VRAM before run is {idle_mib} MiB (>= 300 MiB)", flush=True)
        if cfg["engine"] == "smiddy":
            res = run_smiddy_config(cfg)
        else:
            res = run_ollama_config(cfg)
        res["pre_run_vram_mib"] = idle_mib
        entries.append(res)
        # Checkpoint after each config
        out_path.write_text(json.dumps({"meta": meta, "results": entries}, indent=2) + "\n")
        if res["status"] == "ok":
            print(
                f"  -> OK: dec={res['median_decode_tok_s']} e2e={res['median_e2e_tok_s']} "
                f"ttft={res['median_ttft_ms']}ms vram={res['peak_vram_mib']}MiB load={res.get('load_s')}s",
                flush=True,
            )
        else:
            print(f"  -> ERROR: {res.get('error')}", flush=True)

    unload_ollama_all()
    final_mib = wait_gpu_idle(max_mib=300, timeout_s=20.0)
    meta["post_run_vram_mib"] = final_mib
    out_path.write_text(json.dumps({"meta": meta, "results": entries}, indent=2) + "\n")
    print_summary(entries)
    print(f"\nPost-run VRAM: {final_mib} MiB | Report: {out_path}")
    return 0 if all(e["status"] == "ok" for e in entries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
