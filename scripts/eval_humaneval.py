#!/usr/bin/env python3
"""Safe HumanEval / HumanEval+ evaluator for OpenAI-compatible reasoning models.

Avoids the `evalplus/sanitize.py` crash when a model exhausts max_tokens inside `<think>`
and returns `message.content = None`:
  1. Requests `reasoning_effort="low"` (falls back gracefully if rejected by server).
  2. Never passes `None` into `evalplus.sanitize.sanitize` (`message.content or ""`).
  3. Writes `humaneval_samples.jsonl` and runs `evalplus.evaluate --dataset humaneval --samples ...`.

Usage:
  python scripts/eval_humaneval.py --base-url http://127.0.0.1:8000 --model glimmer_1_5 --out-dir eval/humaneval
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse


def extract_code_text(response_json: dict) -> str:
    """Safely extract string content from an OpenAI chat completion response (never None)."""
    choices = response_json.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content
    return ""


def strip_markdown_fences(text: str) -> str:
    """Extract Python code block if wrapped in ```python ... ``` fences; otherwise return text."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _post_chat(base_url: str, payload: dict, timeout: float = 180.0) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def generate_one(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 2048,
    use_reasoning_effort: bool = True,
) -> tuple[str, bool]:
    """Call /v1/chat/completions for one HumanEval prompt.

    Returns `(raw_text, reasoning_effort_supported)`.
    """
    messages = [
        {
            "role": "system",
            "content": "You are a concise coding assistant. Return only the complete Python implementation inside a single ```python code block.",
        },
        {
            "role": "user",
            "content": f"Complete the following Python function:\n\n```python\n{prompt}\n```",
        },
    ]
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    supported = use_reasoning_effort
    if use_reasoning_effort:
        payload["reasoning_effort"] = "low"

    status, body = _post_chat(base_url, payload)
    if status in (400, 422) and use_reasoning_effort and "reasoning" in body.lower():
        payload.pop("reasoning_effort", None)
        supported = False
        status, body = _post_chat(base_url, payload)

    if status != 200:
        raise RuntimeError(f"POST /v1/chat/completions failed: HTTP {status}: {body[:300]}")
    return extract_code_text(json.loads(body)), supported


def _sanitize_solution(raw_text: str, entry_point: str) -> str:
    code = strip_markdown_fences(raw_text)
    if not code:
        return ""
    try:
        from evalplus.sanitize import sanitize  # type: ignore

        return sanitize(code, entrypoint=entry_point) or ""
    except Exception:
        return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=164)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout-per-task", type=float, default=180.0)
    args = ap.parse_args()

    from evalplus.data import get_human_eval_plus  # type: ignore

    os.makedirs(args.out_dir, exist_ok=True)
    problems = get_human_eval_plus()
    task_ids = list(problems.keys())[: args.limit]
    samples_path = os.path.join(args.out_dir, "humaneval_samples.jsonl")
    raw_path = os.path.join(args.out_dir, "humaneval_raw.jsonl")

    use_re = True
    empty_count = 0
    error_count = 0
    t0 = time.time()

    with open(samples_path, "w", encoding="utf-8") as fs, open(raw_path, "w", encoding="utf-8") as fr:
        for idx, tid in enumerate(task_ids, start=1):
            prob = problems[tid]
            raw = ""
            err = None
            try:
                raw, use_re = generate_one(
                    args.base_url,
                    args.model,
                    prob["prompt"],
                    max_tokens=args.max_tokens,
                    use_reasoning_effort=use_re,
                )
            except Exception as exc:
                err = repr(exc)
                error_count += 1
            sol = _sanitize_solution(raw, prob["entry_point"]) if raw else ""
            if not sol:
                empty_count += 1
            fs.write(json.dumps({"task_id": tid, "solution": sol}) + "\n")
            fr.write(json.dumps({"task_id": tid, "raw": raw, "error": err}) + "\n")
            fs.flush()
            fr.flush()
            if idx % 20 == 0 or idx == len(task_ids):
                print(
                    f"[eval_humaneval] {idx}/{len(task_ids)} elapsed={time.time()-t0:.1f}s "
                    f"empty={empty_count} errors={error_count} reasoning_effort_low={use_re}",
                    flush=True,
                )

    eval_cmd = [
        sys.executable, "-m", "evalplus.evaluate",
        "--dataset", "humaneval",
        "--samples", samples_path,
    ]
    eval_log = os.path.join(args.out_dir, "evalplus_score.log")
    proc = subprocess.run(eval_cmd, capture_output=True, text=True)
    with open(eval_log, "w", encoding="utf-8") as f:
        f.write(proc.stdout + "\n" + proc.stderr)
    print(proc.stdout[-1500:] if proc.stdout else "")

    summary = {
        "model": args.model,
        "limit": len(task_ids),
        "empty_count": empty_count,
        "error_count": error_count,
        "reasoning_effort_low_supported": use_re,
        "elapsed_s": round(time.time() - t0, 2),
        "eval_rc": proc.returncode,
        "score_tail": (proc.stdout + "\n" + proc.stderr)[-1200:],
    }
    summary_path = os.path.join(args.out_dir, "humaneval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval_humaneval] wrote {summary_path}")
    return 0 if proc.returncode == 0 else proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
