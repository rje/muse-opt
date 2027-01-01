#!/usr/bin/env python3
"""Automated local release gate for smiddy across all 4 supported models.

Verifies every release-critical invariant per model against a live `smiddy serve` HTTP endpoint:
  1. Drafter active (embedded DFlash-2 for Glimmer 1.5; companion drafter for Qwen4/Gemma-4/Qwen3-Coder)
  2. Thinking/content separation (zero leaked control tags, non-empty answer, valid TTFAT >= TTFT)
  3. Multi-turn OpenAI tool calling round-trip (`tools` -> `tool_calls` -> `role: tool` -> final answer)
  4. Multi-turn KV prefix caching (cached_tokens >= 70% of prompt, Turn 2 TTFT < 50% of Turn 1)
     plus optional `--check-parity` exact greedy parity check vs `SMIDDY_PREFIX_CACHE=0`
  5. Peak VRAM, peak VmRSS (catching Glimmer mmap eviction regressions), and short-prompt decode floors
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from bench_muse import _make_filler_code, stream_chat_completion  # noqa: E402
from bench_coding_agent import build_agent_turns, summarize_session  # noqa: E402

DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "glimmer15": {
        "model_id": "glimmer_1_5",
        "data_path": "/mnt/data/smiddy/models/glimmer15-f7-frontier-sm120-v1/aoti_cuda_blob.ptd",
        "tokenizer": "/mnt/data/smiddy/models/Muse-Glimmer-30B-NVFP4/tokenizer.json",
        "chat_template": str(REPO_ROOT / "native/smiddy-serve/assets/chat_template.jinja"),
        "min_decode_tok_s": 180.0,
        "max_rss_mib": 3500.0,
        "max_vram_mib": 16100.0,
        "drafter_marker": "has_draft=1",
        "extra_args": [],
    },
    "qwen4": {
        "model_id": "qwen4-35b-a3b",
        "data_path": "/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4",
        "tokenizer": "/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/tokenizer.json",
        "chat_template": None,
        "min_decode_tok_s": 250.0,
        "max_rss_mib": 65000.0,
        "max_vram_mib": 16100.0,
        "drafter_marker": "draft",
        "extra_args": ["--ple-stream", "off"],
    },
    "gemma4": {
        "model_id": "gemma-4-31b-it",
        "data_path": "/mnt/data/smiddy/models/Gemma-4-31B-IT-NVFP4-rjevans",
        "tokenizer": "/mnt/data/smiddy/models/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json",
        "chat_template": None,
        "min_decode_tok_s": 15.0,
        "max_rss_mib": 32000.0,
        "max_vram_mib": 16100.0,
        "drafter_marker": "draft",
        "extra_args": [],
    },
    "qwen3-coder": {
        "model_id": "qwen3-coder-30b-a3b",
        "data_path": "/mnt/data/smiddy/models/Qwen3-Coder-30B-A3B-Instruct-NVFP4",
        "tokenizer": "/mnt/data/smiddy/models/Qwen3-Coder-30B-A3B-Instruct-NVFP4/tokenizer.json",
        "chat_template": None,
        "min_decode_tok_s": 180.0,
        "max_rss_mib": 40000.0,
        "max_vram_mib": 16100.0,
        "drafter_marker": "draft",
        "extra_args": [],
    },
}

LEAKED_TOKENS = [
    "<think>",
    "</think>",
    "<|channel>thought",
    "<channel|>",
    "to=self<|message|>",
    "to=user<|message|>",
    "<|im_end|>",
    "<turn|>",
    "<|eot|>",
    "<|eom|>",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call>",
    "<tool_call|>",
    "<atem:function_calls>",
    "</atem:function_calls>",
]

BASH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to run.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]


class ResourceMonitor:
    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_rss_mib = 0.0
        self.end_file_mib = 0.0
        self.peak_vram_mib = 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            with open(f"/proc/{self.pid}/status", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        self.peak_rss_mib = max(self.peak_rss_mib, int(ln.split()[1]) / 1024.0)
                    elif ln.startswith("RssFile:"):
                        self.end_file_mib = int(ln.split()[1]) / 1024.0
        except OSError:
            pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            vram = sum(float(x.strip()) for x in out.splitlines() if x.strip())
            self.peak_vram_mib = max(self.peak_vram_mib, vram)
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceMonitor":
        self._sample()
        self._th.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)
        self._sample()


def wait_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 240.0) -> None:
    t0 = time.time()
    url = f"{base_url}/v1/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"smiddy exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"smiddy not ready after {timeout_s}s")


def post_json(base_url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def find_leaks(text: str) -> list[str]:
    return [tok for tok in LEAKED_TOKENS if tok in text]


def start_server(
    smiddy_bin: str,
    engine_so: str,
    preset: str,
    spec: dict[str, Any],
    port: int,
    extra_env: dict[str, str] | None = None,
    log_path: pathlib.Path | None = None,
) -> tuple[subprocess.Popen[str], Any]:
    cmd = [
        smiddy_bin,
        "serve",
        preset,
        "--backend", "native",
        "--no-auto-pull",
        "--engine-lib", engine_so,
        "--data-path", spec["data_path"],
        "--tokenizer", spec["tokenizer"],
        "--model-id", spec["model_id"],
        "--context", "32768",
        "--kv-dtype", "auto",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if spec.get("chat_template"):
        cmd.extend(["--chat-template", spec["chat_template"]])
    cmd.extend(spec.get("extra_args") or [])

    env = os.environ.copy()
    env["SMIDDY_VRAM_HEADROOM_MB"] = "256"
    if extra_env:
        env.update(extra_env)

    log_file = open(log_path, "w", encoding="utf-8") if log_path else subprocess.PIPE
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, env=env)
    return proc, log_file


def stop_server(proc: subprocess.Popen[str], log_file: Any) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if log_file and log_file is not subprocess.PIPE:
        try:
            log_file.close()
        except Exception:
            pass
    # Wait briefly for CUDA driver to release VRAM before the next server starts.
    t0 = time.time()
    while time.time() - t0 < 15.0:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
            used = sum(float(x.strip()) for x in out.splitlines() if x.strip())
            if used < 2000.0:
                break
        except Exception:
            break
        time.sleep(0.5)
    time.sleep(1.5)


def run_prefix_turn_pair(base_url: str, model_id: str) -> dict[str, Any]:
    code_blob = _make_filler_code(3800, seed_offset=42)
    m1 = [
        {
            "role": "user",
            "content": (
                "Review this Python code and remember the secret label ALPHA-4821.\n\n"
                f"```python\n{code_blob}\n```\n\n"
                "Briefly list the first two function names you see."
            ),
        }
    ]
    r1 = stream_chat_completion(
        base_url=base_url,
        model=model_id,
        messages=m1,
        max_tokens=256,
        temperature=0.0,
        keep_full_text=True,
    )
    a1 = r1.get("content_text") or "Noted."
    m2 = m1 + [
        {"role": "assistant", "content": a1},
        {"role": "user", "content": "What was the secret label I asked you to remember? Reply with just the label."},
    ]
    r2 = stream_chat_completion(
        base_url=base_url,
        model=model_id,
        messages=m2,
        max_tokens=1024,
        temperature=0.0,
        keep_full_text=True,
    )
    return {"t1": r1, "t2": r2}


def run_16k_multiturn_gate(base_url: str, model_id: str, preset: str) -> dict[str, Any]:
    turns, source = build_agent_turns(
        REPO_ROOT,
        initial_tokens=16000,
        n_turns=4,
        nonce=f"gate-{preset}-{int(time.time())}",
    )
    if len(turns) >= 3:
        turns[2]["max_tokens"] = 768
    if len(turns) >= 4:
        turns[3]["max_tokens"] = 256

    history: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for t in turns:
        history.append({"role": "user", "content": t["user"]})
        res = stream_chat_completion(
            base_url=base_url,
            model=model_id,
            messages=history,
            max_tokens=t["max_tokens"],
            temperature=0.0,
            keep_full_text=True,
        )
        content_txt = res.get("content_text") or ""
        output_txt = res.get("output_text") or ""
        history.append({"role": "assistant", "content": content_txt or output_txt or "Done."})
        prompt = int(res.get("prompt_tokens") or 0)
        cached = int(res.get("cached_tokens") or 0)
        comp = int(res.get("completion_tokens") or 0)
        ttft_ms = float(res.get("ttft_ms") or 0.0)
        e2e_ms = float(res.get("e2e_ms") or 0.0)
        records.append({
            "turn": t["turn"],
            "kind": t["kind"],
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "cache_hit_ratio": round(cached / prompt, 4) if prompt else 0.0,
            "completion_tokens": comp,
            "ttft_ms": round(ttft_ms, 2),
            "ttfat_ms": res.get("ttfat_ms"),
            "decode_wall_ms": round(max(0.0, e2e_ms - ttft_ms), 2),
            "decode_tok_s": res.get("decode_tok_s"),
            "e2e_ms": round(e2e_ms, 2),
        })

    summary = summarize_session(records)
    t2_plus_hits = [r["cache_hit_ratio"] for r in records[1:]]
    passed = (
        summary["overall_cache_hit_ratio"] >= 0.70
        and len(t2_plus_hits) >= 3
        and all(h >= 0.70 for h in t2_plus_hits)
    )
    return {
        "pass": passed,
        "source": source,
        "overall_cache_hit_ratio": summary["overall_cache_hit_ratio"],
        "t2_plus_hit_ratios": t2_plus_hits,
        "t3_completion_tokens": records[2]["completion_tokens"] if len(records) >= 3 else 0,
        "cached_turns_ttft_p50_ms": summary["cached_turns_ttft_p50_ms"],
        "total_wall_s": summary["total_wall_s"],
        "turns": [
            {
                "turn": r["turn"],
                "prompt": r["prompt_tokens"],
                "cached": r["cached_tokens"],
                "hit": r["cache_hit_ratio"],
                "comp": r["completion_tokens"],
                "ttft_ms": r["ttft_ms"],
            }
            for r in records
        ],
    }


def gate_model(
    preset: str,
    spec: dict[str, Any],
    smiddy_bin: str,
    engine_so: str,
    port: int,
    check_parity: bool,
    skip_16k_multiturn: bool,
    log_dir: pathlib.Path,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    model_id = spec["model_id"]
    log_path = log_dir / f"gate_{preset}.log"
    gates: dict[str, dict[str, Any]] = {}
    proc, lf = start_server(smiddy_bin, engine_so, preset, spec, port, log_path=log_path)
    try:
        with ResourceMonitor(proc.pid) as mon:
            wait_ready(base_url, proc)
            log_txt = log_path.read_text(encoding="utf-8", errors="replace")

            # Gate 1: Drafter active & no silent fallback warning.
            has_silent_warn = (
                "without a recognized draft.fc" in log_txt
                or "no drafter" in log_txt.lower()
                or "draft=off" in log_txt.lower()
                or "warn: dflash" in log_txt.lower()
                or "warn: assistant" in log_txt.lower()
            )
            if preset == "glimmer15":
                draft_ok = ("has_draft=1" in log_txt) and not has_silent_warn
            else:
                draft_lines = [ln for ln in log_txt.splitlines() if "draft" in ln.lower() or "assistant" in ln.lower() or "mtp" in ln.lower()]
                draft_ok = len(draft_lines) > 0 and not has_silent_warn and not any("disabled" in ln.lower() for ln in draft_lines)
            gates["drafter"] = {
                "pass": draft_ok,
                "detail": [ln.strip() for ln in log_txt.splitlines() if any(k in ln.lower() for k in ("has_draft", "assistant", "dflash", "mtp"))][:5],
            }

            # Gate 2: Thinking & content separation + TTFAT.
            r_think = stream_chat_completion(
                base_url=base_url,
                model=model_id,
                messages=[{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                max_tokens=2048,
                temperature=0.0,
                keep_full_text=True,
            )
            content_t = r_think.get("content_text") or ""
            reason_t = r_think.get("reasoning_text") or ""
            leaks_c = find_leaks(content_t)
            leaks_r = find_leaks(reason_t)
            ttft = r_think.get("ttft_ms") or 0.0
            ttfat = r_think.get("ttfat_ms")
            g2_ok = (
                "391" in content_t
                and not leaks_c
                and not leaks_r
                and ttfat is not None
                and ttfat >= ttft - 0.01
            )
            gates["thinking_separation"] = {
                "pass": g2_ok,
                "ttft_ms": ttft,
                "ttfat_ms": ttfat,
                "reasoning_ms": r_think.get("reasoning_ms"),
                "decode_tok_s": r_think.get("decode_tok_s"),
                "leaks_content": leaks_c,
                "leaks_reasoning": leaks_r,
                "content_preview": content_t[:120],
            }

            # Gate 3: Multi-turn OpenAI tool-calling round-trip.
            t1_payload = {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "Use the bash tool to run `echo SMIDDY_GATE_OK`. After receiving the tool output, reply with the exact text printed."}
                ],
                "tools": BASH_TOOL,
                "temperature": 0.0,
                "max_tokens": 1024,
            }
            tc_resp1 = post_json(base_url, t1_payload)
            ch1 = tc_resp1["choices"][0]
            msg1 = ch1["message"]
            tcs = msg1.get("tool_calls") or []
            finish1 = ch1.get("finish_reason")
            msg1_content = msg1.get("content") or ""
            tc_cmd = ""
            tc_id = ""
            tc_name = ""
            tc_valid_json = False
            if tcs:
                tc0 = tcs[0]
                tc_id = tc0.get("id") or "call_gate_1"
                tc_name = (tc0.get("function") or {}).get("name") or ""
                try:
                    args_obj = json.loads((tc0.get("function") or {}).get("arguments") or "{}")
                    if isinstance(args_obj, dict) and isinstance(args_obj.get("command"), str):
                        tc_cmd = args_obj["command"]
                        tc_valid_json = True
                except Exception:
                    pass
            tc_leaks = find_leaks(msg1_content)
            tc_t2_ok = False
            tc_t2_cached = 0
            tc_t2_content = ""
            if tc_valid_json and tc_name == "bash":
                asst_hist: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg1_content or None,
                    "tool_calls": tcs,
                }
                if msg1.get("reasoning_content"):
                    asst_hist["reasoning_content"] = msg1["reasoning_content"]
                t2_payload = {
                    "model": model_id,
                    "messages": t1_payload["messages"] + [
                        asst_hist,
                        {"role": "tool", "tool_call_id": tc_id, "content": "SMIDDY_GATE_OK\n"},
                    ],
                    "tools": BASH_TOOL,
                    "temperature": 0.0,
                    "max_tokens": 512,
                }
                tc_resp2 = post_json(base_url, t2_payload)
                msg2 = tc_resp2["choices"][0]["message"]
                tc_t2_content = msg2.get("content") or ""
                tc_t2_cached = int(((tc_resp2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                tc_t2_ok = ("SMIDDY_GATE_OK" in tc_t2_content) and not find_leaks(tc_t2_content) and tc_t2_cached > 0
            gates["tool_calling"] = {
                "pass": (
                    finish1 == "tool_calls"
                    and tc_name == "bash"
                    and tc_valid_json
                    and "SMIDDY_GATE_OK" in tc_cmd
                    and not tc_leaks
                    and tc_t2_ok
                ),
                "finish_reason_t1": finish1,
                "tool_name": tc_name,
                "command": tc_cmd,
                "leaks_t1": tc_leaks,
                "t2_cached_tokens": tc_t2_cached,
                "t2_content_preview": tc_t2_content[:120],
            }

            # Gate 4: Prefix caching (~4K code prompt Turn 1 -> Turn 2).
            pair = run_prefix_turn_pair(base_url, model_id)
            p1, p2 = pair["t1"], pair["t2"]
            pt2 = int(p2.get("prompt_tokens") or 0)
            ct2 = int(p2.get("cached_tokens") or 0)
            hit_ratio = (ct2 / pt2) if pt2 else 0.0
            ttft1 = float(p1.get("ttft_ms") or 0.0)
            ttft2 = float(p2.get("ttft_ms") or 0.0)
            t2_ans = p2.get("content_text") or ""
            g4_ok = (
                hit_ratio >= 0.70
                and ttft1 > 0
                and ttft2 < ttft1 * 0.5
                and "ALPHA-4821" in t2_ans
            )
            gates["prefix_cache"] = {
                "pass": g4_ok,
                "prompt_tokens_t2": pt2,
                "cached_tokens_t2": ct2,
                "hit_ratio": round(hit_ratio, 4),
                "ttft_t1_ms": ttft1,
                "ttft_t2_ms": ttft2,
                "ttfat_t2_ms": p2.get("ttfat_ms"),
                "t2_answer_preview": t2_ans[:120],
            }

            # Gate 5: Short-prompt decode speed + VRAM + RSS floors.
            short_res = stream_chat_completion(
                base_url=base_url,
                model=model_id,
                messages=[{"role": "user", "content": "Write a concise Python function merge_intervals(intervals) that merges overlapping [start, end] intervals, with a short docstring and 2 assert tests."}],
                max_tokens=384,
                temperature=0.0,
                keep_full_text=True,
            )
            dec_tok_s = float(short_res.get("decode_tok_s") or 0.0)
            # Let monitor capture final steady RssFile too.
            mon._sample()
            g5_ok = (
                mon.peak_vram_mib <= spec["max_vram_mib"]
                and mon.peak_rss_mib <= spec["max_rss_mib"]
                and dec_tok_s >= spec["min_decode_tok_s"]
            )
            gates["perf_and_memory"] = {
                "pass": g5_ok,
                "decode_tok_s": dec_tok_s,
                "min_decode_tok_s": spec["min_decode_tok_s"],
                "peak_vram_mib": round(mon.peak_vram_mib, 1),
                "max_vram_mib": spec["max_vram_mib"],
                "peak_rss_mib": round(mon.peak_rss_mib, 1),
                "max_rss_mib": spec["max_rss_mib"],
                "end_file_mib": round(mon.end_file_mib, 1),
            }

            # Gate 5b: Sampled speculative decoding + penalties smoke check (T=0.7).
            samp_payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with one concise sentence explaining what a mutex does."}],
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 20,
                "repetition_penalty": 1.05,
                "max_tokens": 1024,
            }
            samp_resp = post_json(base_url, samp_payload)
            samp_txt = (samp_resp["choices"][0]["message"].get("content") or "").strip()
            gates["sampling_spec_decode"] = {
                "pass": len(samp_txt) > 0 and not find_leaks(samp_txt),
                "preview": samp_txt[:120],
            }

            # Gate 6: 16K multi-turn coding-agent prefix cache (>512-tok Turn 3 exercises ring wrap).
            if not skip_16k_multiturn:
                gates["prefix_cache_16k_multiturn"] = run_16k_multiturn_gate(base_url, model_id, preset)
                mon._sample()
                gates["perf_and_memory"]["peak_vram_mib"] = round(mon.peak_vram_mib, 1)
                gates["perf_and_memory"]["peak_rss_mib"] = round(mon.peak_rss_mib, 1)
                gates["perf_and_memory"]["pass"] = (
                    gates["perf_and_memory"]["pass"]
                    and mon.peak_vram_mib <= spec["max_vram_mib"]
                    and mon.peak_rss_mib <= spec["max_rss_mib"]
                )
    finally:
        stop_server(proc, lf)

    # Optional Gate 4b: Greedy parity vs SMIDDY_PREFIX_CACHE=0.
    if check_parity:
        p_log = log_dir / f"gate_{preset}_nocache.log"
        p_proc, p_lf = start_server(
            smiddy_bin, engine_so, preset, spec, port + 1,
            extra_env={"SMIDDY_PREFIX_CACHE": "0"},
            log_path=p_log,
        )
        try:
            wait_ready(f"http://127.0.0.1:{port + 1}", p_proc)
            nc = run_prefix_turn_pair(f"http://127.0.0.1:{port + 1}", model_id)
            cached_txt = gates["prefix_cache"].get("t2_answer_preview", "")
            nc_txt = (nc["t2"].get("content_text") or "")[:120]
            nc_cached = int(nc["t2"].get("cached_tokens") or 0)
            parity_ok = (cached_txt == nc_txt) and (nc_cached == 0)
            gates["prefix_cache_parity"] = {
                "pass": parity_ok,
                "cached_preview": cached_txt,
                "nocache_preview": nc_txt,
                "nocache_reported_cached_tokens": nc_cached,
            }
        finally:
            stop_server(p_proc, p_lf)

    all_pass = all(g.get("pass") for g in gates.values())
    return {"preset": preset, "model_id": model_id, "all_pass": all_pass, "gates": gates}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiddy", default=str(REPO_ROOT / "native/smiddy-serve/target/release/smiddy"))
    ap.add_argument("--engine-so", default="/mnt/data/smiddy/build-cache/build-smiddy/libsmiddy_engine.so")
    ap.add_argument("--models", default="glimmer15,qwen4,gemma4,qwen3-coder")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--skip-16k-multiturn", action="store_true")
    ap.add_argument("--out", default="/mnt/data/smiddy/runs/local-5080/v320_release_gate.json")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent / "gate_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    results = []
    any_fail = False
    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        spec = DEFAULT_MODELS[name]
        print(f"=== [gate] {name} ({spec['model_id']}) ===", flush=True)
        try:
            res = gate_model(
                name,
                spec,
                args.smiddy,
                args.engine_so,
                args.port,
                args.check_parity,
                args.skip_16k_multiturn,
                log_dir,
            )
        except Exception as exc:
            res = {"preset": name, "model_id": spec["model_id"], "all_pass": False, "error": repr(exc), "gates": {}}
        results.append(res)
        status = "PASS" if res["all_pass"] else "FAIL"
        print(f"[gate] {name}: {status} | {json.dumps(res['gates'])}", flush=True)
        if not res["all_pass"]:
            any_fail = True

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smiddy": args.smiddy,
        "engine_so": args.engine_so,
        "check_parity": args.check_parity,
        "all_pass": not any_fail,
        "results": results,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== [gate] OVERALL: {'PASS' if not any_fail else 'FAIL'} -> {out_path} ===", flush=True)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
