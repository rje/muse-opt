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


def parse_eval_results(results_path: str, task_ids: list[str] | None = None) -> dict:
    """Parse evalplus `*_eval_results.json` for either full dataset or a strict task_id subset."""
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    eval_map = data.get("eval") or {}
    allowed = set(task_ids) if task_ids is not None else None
    total = 0
    base_passed = 0
    plus_passed = 0
    for tid, items in eval_map.items():
        if allowed is not None and tid not in allowed:
            continue
        if not items:
            continue
        total += 1
        item = items[0]
        if item.get("base_status") == "pass":
            base_passed += 1
        if item.get("plus_status") == "pass":
            plus_passed += 1
    if total == 0:
        return {}
    if allowed is not None:
        return {
            "subset_total": total,
            "subset_base_passed": base_passed,
            "subset_plus_passed": plus_passed,
            "subset_base_pass_at_1": round(base_passed / total, 4),
            "subset_plus_pass_at_1": round(plus_passed / total, 4),
        }
    return {
        "total": total,
        "base_passed": base_passed,
        "plus_passed": plus_passed,
        "base_pass_at_1": round(base_passed / total, 4),
        "plus_pass_at_1": round(plus_passed / total, 4),
    }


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
    all_task_ids = list(problems.keys())
    task_ids = all_task_ids[: args.limit]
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

    is_subset = len(task_ids) < len(all_task_ids)
    eval_samples_path = samples_path
    if is_subset:
        eval_samples_path = os.path.join(args.out_dir, "humaneval_samples_padded.jsonl")
        generated_set = set(task_ids)
        with open(samples_path, encoding="utf-8") as src, open(eval_samples_path, "w", encoding="utf-8") as dst:
            dst.write(src.read())
            for tid in all_task_ids:
                if tid not in generated_set:
                    dst.write(json.dumps({"task_id": tid, "solution": ""}) + "\n")

    eval_cmd = [
        sys.executable, "-m", "evalplus.evaluate",
        "--dataset", "humaneval",
        "--samples", eval_samples_path,
    ]
    eval_log = os.path.join(args.out_dir, "evalplus_score.log")
    proc = subprocess.run(eval_cmd, capture_output=True, text=True)
    with open(eval_log, "w", encoding="utf-8") as f:
        f.write(proc.stdout + "\n" + proc.stderr)
    print(proc.stdout[-1500:] if proc.stdout else "")

    parsed_scores: dict = {}
    results_json = os.path.splitext(eval_samples_path)[0] + "_eval_results.json"
    if os.path.isfile(results_json):
        try:
            parsed_scores = parse_eval_results(results_json, task_ids=task_ids if is_subset else None)
        except Exception as exc:
            parsed_scores = {"parse_error": repr(exc)}

    summary = {
        "model": args.model,
        "limit": len(task_ids),
        "empty_count": empty_count,
        "error_count": error_count,
        "reasoning_effort_low_supported": use_re,
        "elapsed_s": round(time.time() - t0, 2),
        "eval_rc": proc.returncode,
        **parsed_scores,
        "score_tail": (proc.stdout + "\n" + proc.stderr)[-1200:],
    }
    summary_path = os.path.join(args.out_dir, "humaneval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval_humaneval] wrote {summary_path}")
    return 0 if proc.returncode == 0 else proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
