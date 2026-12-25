#!/usr/bin/env python3
"""Sandboxed LiveCodeBench (code_generation_lite) evaluator for OpenAI-compatible servers.

Evaluates both `public_test_cases` and `private_test_cases` inside an isolated CPU-only
Docker container (`--network=none`, `--read-only`, `--memory=2g`, `--pids-limit=128`)
with per-test timeouts.

Usage:
  python scripts/eval_livecodebench.py \
    --dataset /mnt/data/muse-opt/datasets/livecodebench_100.jsonl \
    --base-url http://127.0.0.1:8000 \
    --model glimmer_1_5 \
    --out-dir /mnt/data/muse-opt/runs/local-5080/coding_baseline_c11/livecodebench \
    --limit 100 --reasoning-effort medium --max-tokens 8192
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_code_block(text: str | None) -> str:
    """Extract the final Python code block from model output, or stripped code if unfenced."""
    if not text or not isinstance(text, str):
        return ""
    # Prefer explicit python/py fenced blocks (last one wins for reasoning/self-correction).
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if any_blocks:
        return any_blocks[-1].strip()
    stripped = text.strip()
    if any(tok in stripped for tok in ("def ", "class Solution", "import sys", "input(")):
        return stripped
    return ""


def build_messages(problem: dict[str, Any]) -> list[dict[str, str]]:
    """Build deterministic chat messages for one LiveCodeBench problem."""
    content = (problem.get("question_content") or "").strip()
    starter = (problem.get("starter_code") or "").strip()
    if starter:
        sys_msg = (
            "You are an expert competitive programmer. Return a complete, correct Python 3 "
            "solution inside a single ```python code block matching the provided starter code."
        )
        user_msg = (
            f"Solve the following programming problem.\n\n{content}\n\n"
            f"Complete the following starter code and return the full implementation inside a "
            f"single ```python code block:\n\n```python\n{starter}\n```"
        )
    else:
        sys_msg = (
            "You are an expert competitive programmer. Return a complete, correct Python 3 "
            "program inside a single ```python code block that reads from standard input and "
            "writes the answer to standard output."
        )
        user_msg = (
            f"Solve the following programming problem. Read input from standard input (stdin) "
            f"and write output to standard output (stdout). Return the complete Python 3 program "
            f"inside a single ```python code block.\n\n{content}"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _post_chat(base_url: str, payload: dict[str, Any], timeout: float = 300.0) -> tuple[int, str]:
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
    problem: dict[str, Any],
    *,
    max_tokens: int = 8192,
    reasoning_effort: str = "medium",
    use_reasoning_effort: bool = True,
    temperature: float = 0.0,
    seed: int | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], bool]:
    """Call /v1/chat/completions for one LiveCodeBench problem."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_messages(problem),
        "temperature": float(temperature),
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    send_re = use_reasoning_effort and reasoning_effort and reasoning_effort.lower() != "none"
    if send_re:
        payload["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    status, body = _post_chat(base_url, payload, timeout=timeout)
    if status in (400, 422) and send_re and "reasoning" in body.lower():
        payload.pop("reasoning_effort", None)
        send_re = False
        status, body = _post_chat(base_url, payload, timeout=timeout)
    elapsed_s = time.perf_counter() - t0
    if status != 200:
        raise RuntimeError(f"POST /v1/chat/completions HTTP {status}: {body[:400]}")
    data = json.loads(body)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") if isinstance(msg.get("content"), str) else ""
    reasoning_content = msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else ""
    usage = data.get("usage") or {}
    return {
        "question_id": problem["question_id"],
        "raw": content,
        "reasoning_len": len(reasoning_content),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "elapsed_s": round(elapsed_s, 3),
        "error": None,
    }, (send_re if reasoning_effort.lower() != "none" else False)


def _norm_val(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_norm_val(x) for x in v]
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_val(x) for k, x in v.items()}
    return v


def _values_equal(got: Any, exp: Any, tol: float = 1e-5) -> bool:
    got = _norm_val(got)
    exp = _norm_val(exp)
    if isinstance(got, bool) or isinstance(exp, bool):
        return type(got) is type(exp) and got == exp
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
        if math.isnan(float(got)) or math.isnan(float(exp)):
            return False
        if math.isinf(float(got)) or math.isinf(float(exp)):
            return float(got) == float(exp)
        return math.isclose(float(got), float(exp), rel_tol=tol, abs_tol=tol)
    if isinstance(got, list) and isinstance(exp, list):
        if len(got) != len(exp):
            return False
        return all(_values_equal(a, b, tol=tol) for a, b in zip(got, exp))
    if isinstance(got, dict) and isinstance(exp, dict):
        if got.keys() != exp.keys():
            return False
        return all(_values_equal(got[k], exp[k], tol=tol) for k in got)
    return got == exp


def compare_stdin_output(got: str, expected: str, tol: float = 1e-5) -> bool:
    """Compare stdout strings using LiveCodeBench-style line/token/float rules."""
    got_s = (got or "").replace("\r\n", "\n").strip()
    exp_s = (expected or "").replace("\r\n", "\n").strip()
    if got_s == exp_s:
        return True
    got_lines = [ln.strip() for ln in got_s.splitlines() if ln.strip() != ""]
    exp_lines = [ln.strip() for ln in exp_s.splitlines() if ln.strip() != ""]
    if got_lines == exp_lines:
        return True
    got_toks = got_s.split()
    exp_toks = exp_s.split()
    if got_toks == exp_toks:
        return True
    if len(got_toks) == len(exp_toks) and len(got_toks) > 0:
        for gt, et in zip(got_toks, exp_toks):
            if gt == et:
                continue
            try:
                gv = float(gt)
                ev = float(et)
            except ValueError:
                return False
            if not math.isclose(gv, ev, rel_tol=tol, abs_tol=tol):
                return False
        return True
    return False


def compare_functional_output(got: Any, expected: Any, tol: float = 1e-5) -> bool:
    return _values_equal(got, expected, tol=tol)


# Self-contained grader script executed INSIDE isolated Docker (--network=none).
_DOCKER_RUNNER_CODE = r'''
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile

STD_HEADER = (
    "from typing import *\n"
    "import math, collections, heapq, bisect, itertools, functools, string, re, sys\n"
    "from collections import Counter, defaultdict, deque\n"
    "from functools import lru_cache, cache, reduce\n"
    "from bisect import bisect_left, bisect_right\n"
    "from heapq import heappush, heappop, heapify\n"
    "sys.setrecursionlimit(10**6)\n"
    "if hasattr(sys, 'set_int_max_str_digits'):\n"
    "    sys.set_int_max_str_digits(0)\n"
)

FUNC_HARNESS = r"""
import json as _lcb_json
import sys as _lcb_sys

def _lcb_run():
    _cfg = _lcb_json.loads(_lcb_sys.stdin.read())
    _fn_name = _cfg["fn_name"]
    _raw_in = _cfg["input"]
    _args = [_lcb_json.loads(line) for line in _raw_in.splitlines() if line.strip() != ""]
    _sol = globals().get("Solution")
    if _sol is not None:
        _inst = _sol()
        _fn = getattr(_inst, _fn_name)
    else:
        _fn = globals()[_fn_name]
    _res = _fn(*_args)
    _lcb_sys.stdout.write("__LCB_JSON__:" + _lcb_json.dumps(_res))

_lcb_run()
"""

def _norm(v):
    if isinstance(v, tuple):
        return [_norm(x) for x in v]
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v

def _eq(got, exp, tol=1e-5):
    got, exp = _norm(got), _norm(exp)
    if isinstance(got, bool) or isinstance(exp, bool):
        return type(got) is type(exp) and got == exp
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
        if math.isnan(float(got)) or math.isnan(float(exp)):
            return False
        if math.isinf(float(got)) or math.isinf(float(exp)):
            return float(got) == float(exp)
        return math.isclose(float(got), float(exp), rel_tol=tol, abs_tol=tol)
    if isinstance(got, list) and isinstance(exp, list):
        return len(got) == len(exp) and all(_eq(a, b, tol) for a, b in zip(got, exp))
    if isinstance(got, dict) and isinstance(exp, dict):
        return got.keys() == exp.keys() and all(_eq(got[k], exp[k], tol) for k in got)
    return got == exp

def _cmp_stdin(got, exp, tol=1e-5):
    got_s = (got or "").replace("\r\n", "\n").strip()
    exp_s = (exp or "").replace("\r\n", "\n").strip()
    if got_s == exp_s:
        return True
    if [l.strip() for l in got_s.splitlines() if l.strip()] == [l.strip() for l in exp_s.splitlines() if l.strip()]:
        return True
    gt, et = got_s.split(), exp_s.split()
    if gt == et:
        return True
    if len(gt) == len(et) and len(gt) > 0:
        for a, b in zip(gt, et):
            if a == b:
                continue
            try:
                if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
                    return False
            except ValueError:
                return False
        return True
    return False

def grade_one(item):
    qid = item["question_id"]
    code = item["solution"] or ""
    tests = item["tests"]
    fn_name = item.get("fn_name") or ""
    timeout_s = float(item.get("timeout_s", 6.0))
    n_total = len(tests)
    if not code.strip():
        return {"question_id": qid, "passed": False, "n_passed": 0, "n_total": n_total, "reason": "empty"}
    if n_total == 0:
        return {"question_id": qid, "passed": False, "n_passed": 0, "n_total": 0, "reason": "no_tests"}

    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        script_path = os.path.join(td, "sol.py")
        if fn_name:
            src = STD_HEADER + "\n" + code + "\n" + FUNC_HARNESS
        else:
            src = STD_HEADER + "\n" + code + "\n"
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(src)

        # Syntax check fast path
        try:
            compile(src, script_path, "exec")
        except SyntaxError as exc:
            return {"question_id": qid, "passed": False, "n_passed": 0, "n_total": n_total, "reason": f"syntax_error:{exc.lineno}"}

        n_passed = 0
        fail_reason = None
        for idx, tc in enumerate(tests):
            try:
                if fn_name:
                    stdin_data = json.dumps({"fn_name": fn_name, "input": tc["input"]})
                else:
                    stdin_data = tc["input"]
                proc = subprocess.run(
                    [sys.executable, script_path],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                )
            except subprocess.TimeoutExpired:
                fail_reason = f"timeout@tc{idx}"
                break
            except Exception as exc:
                fail_reason = f"exec_error@tc{idx}:{type(exc).__name__}"
                break

            if proc.returncode != 0:
                err_tail = (proc.stderr or "").strip().splitlines()
                last_err = err_tail[-1][:80] if err_tail else f"rc={proc.returncode}"
                fail_reason = f"runtime_error@tc{idx}:{last_err}"
                break

            if fn_name:
                marker = "__LCB_JSON__:"
                pos = proc.stdout.rfind(marker)
                if pos < 0:
                    fail_reason = f"missing_output@tc{idx}"
                    break
                try:
                    got_obj = json.loads(proc.stdout[pos + len(marker):])
                    exp_obj = json.loads(tc["output"])
                except Exception:
                    fail_reason = f"json_error@tc{idx}"
                    break
                if _eq(got_obj, exp_obj):
                    n_passed += 1
                else:
                    fail_reason = f"wrong_answer@tc{idx}"
                    break
            else:
                if _cmp_stdin(proc.stdout, tc["output"]):
                    n_passed += 1
                else:
                    fail_reason = f"wrong_answer@tc{idx}"
                    break

        return {
            "question_id": qid,
            "passed": n_passed == n_total,
            "n_passed": n_passed,
            "n_total": n_total,
            "reason": "ok" if n_passed == n_total else fail_reason,
        }

def main():
    work_dir = sys.argv[1]
    out_path = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with open(os.path.join(work_dir, "payload.json"), encoding="utf-8") as f:
        items = json.load(f)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(grade_one, items))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f)

if __name__ == "__main__":
    main()
'''


def evaluate_samples(
    problems: list[dict[str, Any]],
    solutions_by_qid: dict[str, str],
    *,
    use_docker: bool = True,
    docker_image: str = "python:3.12-slim",
    timeout_s: float = 6.0,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Evaluate solutions against public+private tests (Docker-isolated by default)."""
    payload = []
    for prob in problems:
        qid = prob["question_id"]
        tests = list(prob.get("public_test_cases") or []) + list(prob.get("private_test_cases") or [])
        payload.append(
            {
                "question_id": qid,
                "solution": solutions_by_qid.get(qid, ""),
                "fn_name": prob.get("fn_name") or "",
                "tests": tests,
                "timeout_s": timeout_s,
            }
        )

    with tempfile.TemporaryDirectory(prefix="muse_lcb_eval_") as td:
        runner_path = os.path.join(td, "run_lcb_tests.py")
        payload_path = os.path.join(td, "payload.json")
        out_path = os.path.join(td, "results.json")
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_DOCKER_RUNNER_CODE)
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        if use_docker:
            wrapped = (
                "import runpy, sys; "
                "sys.argv=['run_lcb_tests.py','/work','/tmp/results.json','" + str(workers) + "']; "
                "runpy.run_path('/work/run_lcb_tests.py', run_name='__main__'); "
                "print('__LCB_RESULTS__:' + open('/tmp/results.json').read())"
            )
            cmd = [
                "docker", "run", "--rm",
                "--network=none",
                "--cpus", str(workers),
                "--memory=2g",
                "--pids-limit=128",
                "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "OMP_NUM_THREADS=1",
                "-e", "MKL_NUM_THREADS=1",
                "-e", "NUMEXPR_NUM_THREADS=1",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",
                "-v", f"{td}:/work:ro",
                docker_image,
                "python3", "-c", wrapped,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(120, len(payload) * 15))
            if proc.returncode != 0:
                raise RuntimeError(f"Docker grader failed (rc={proc.returncode}): {proc.stderr[-600:]}")
            marker = "__LCB_RESULTS__:"
            idx = proc.stdout.rfind(marker)
            if idx < 0:
                raise RuntimeError(f"Docker grader missing results marker: {proc.stdout[-400:]} / {proc.stderr[-400:]}")
            return json.loads(proc.stdout[idx + len(marker):])
        else:
            proc = subprocess.run(
                [sys.executable, runner_path, td, out_path, str(workers)],
                capture_output=True,
                text=True,
                timeout=max(60, len(payload) * 15),
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Local grader failed (rc={proc.returncode}): {proc.stderr[-600:]}")
            with open(out_path, encoding="utf-8") as f:
                return json.load(f)


def _token_stats(vals: list[int]) -> dict[str, int] | None:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p90": s[min(n - 1, int(n * 0.9))],
        "max": s[-1],
    }


def summarize_results(
    problems: list[dict[str, Any]],
    grade_results: list[dict[str, Any]],
    raw_records: dict[str, dict[str, Any]],
    *,
    dataset_path: str,
    model: str,
    elapsed_s: float,
) -> dict[str, Any]:
    by_qid = {r["question_id"]: r for r in grade_results}
    by_diff: dict[str, list[bool]] = {}
    by_diff_toks: dict[str, list[int]] = {}
    by_type: dict[str, list[bool]] = {}
    all_pass: list[bool] = []
    empty_count = 0
    truncated_count = 0
    error_count = 0
    comp_toks: list[int] = []
    reasons: dict[str, int] = {}

    for prob in problems:
        qid = prob["question_id"]
        res = by_qid.get(qid, {"passed": False, "reason": "missing"})
        ok = bool(res.get("passed"))
        all_pass.append(ok)
        diff = prob.get("difficulty") or "unknown"
        by_diff.setdefault(diff, []).append(ok)
        ttype = "functional" if (prob.get("fn_name") or "").strip() else "stdin"
        by_type.setdefault(ttype, []).append(ok)
        rk = (res.get("reason") or "unknown").split("@")[0].split(":")[0]
        reasons[rk] = reasons.get(rk, 0) + 1
        raw = raw_records.get(qid) or {}
        if raw.get("error"):
            error_count += 1
        if raw.get("finish_reason") == "length":
            truncated_count += 1
        if not extract_code_block(raw.get("raw")):
            empty_count += 1
        ct = raw.get("completion_tokens")
        if isinstance(ct, int) and ct > 0:
            comp_toks.append(ct)
            by_diff_toks.setdefault(diff, []).append(ct)

    total = len(all_pass)
    passed = sum(all_pass)
    return {
        "model": model,
        "dataset": dataset_path,
        "dataset_sha256": sha256_file(dataset_path) if os.path.isfile(dataset_path) else "",
        "total": total,
        "passed": passed,
        "pass_at_1": round(passed / total, 4) if total else 0.0,
        "by_difficulty": {
            k: {"total": len(v), "passed": sum(v), "pass_at_1": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_diff.items())
        },
        "by_test_type": {
            k: {"total": len(v), "passed": sum(v), "pass_at_1": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_type.items())
        },
        "reasons": dict(sorted(reasons.items())),
        "empty_count": empty_count,
        "truncated_count": truncated_count,
        "error_count": error_count,
        "avg_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else 0.0,
        "completion_tokens_stats": {
            "overall": _token_stats(comp_toks),
            "by_difficulty": {k: _token_stats(v) for k, v in sorted(by_diff_toks.items())},
        },
        "elapsed_s": round(elapsed_s, 2),
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default="medium", choices=["none", "low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--timeout-per-test", type=float, default=6.0)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--docker-image", default="muse-lcb-sandbox:py312")
    ap.add_argument("--no-docker", action="store_true", help="Run tests locally without Docker (unit tests only)")
    ap.add_argument("--resume", action="store_true", help="Reuse completed rows in livecodebench_raw.jsonl")
    ap.add_argument("--evaluate-only", action="store_true", help="Skip generation; grade existing livecodebench_samples.jsonl")
    ap.add_argument("--samples-file", default="", help="Override samples JSONL path for --evaluate-only")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    problems = load_jsonl(args.dataset)[: args.limit]
    raw_path = os.path.join(args.out_dir, "livecodebench_raw.jsonl")
    samples_path = args.samples_file or os.path.join(args.out_dir, "livecodebench_samples.jsonl")
    eval_path = os.path.join(args.out_dir, "livecodebench_eval_results.json")
    summary_path = os.path.join(args.out_dir, "livecodebench_summary.json")

    t0 = time.time()
    raw_records: dict[str, dict[str, Any]] = {}
    solutions_by_qid: dict[str, str] = {}

    if args.evaluate_only:
        for row in load_jsonl(samples_path):
            qid = row["question_id"]
            solutions_by_qid[qid] = row.get("solution") or ""
            raw_records[qid] = {"question_id": qid, "raw": f"```python\n{solutions_by_qid[qid]}\n```" if solutions_by_qid[qid] else ""}
    else:
        if not args.base_url:
            raise SystemExit("--base-url is required unless --evaluate-only is set")
        if args.resume and os.path.isfile(raw_path):
            for row in load_jsonl(raw_path):
                if row.get("question_id") and not row.get("error"):
                    raw_records[row["question_id"]] = row
            print(f"[eval_lcb] resumed {len(raw_records)} completed records from {raw_path}", flush=True)

        use_re = args.reasoning_effort != "none"
        mode = "a" if (args.resume and os.path.isfile(raw_path)) else "w"
        with open(raw_path, mode, encoding="utf-8") as fr:
            for idx, prob in enumerate(problems, start=1):
                qid = prob["question_id"]
                if qid in raw_records:
                    continue
                try:
                    rec, use_re = generate_one(
                        args.base_url,
                        args.model,
                        prob,
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        use_reasoning_effort=use_re,
                        temperature=args.temperature,
                        seed=args.seed,
                        timeout=args.request_timeout,
                    )
                except Exception as exc:
                    rec = {
                        "question_id": qid,
                        "raw": "",
                        "finish_reason": "error",
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "elapsed_s": 0.0,
                        "error": repr(exc),
                    }
                raw_records[qid] = rec
                fr.write(json.dumps(rec) + "\n")
                fr.flush()
                log_every = max(1, int(args.log_every))
                if log_every == 1:
                    has_code = bool(extract_code_block(rec.get("raw")))
                    print(
                        f"[eval_lcb] {idx}/{len(problems)} qid={qid} diff={prob.get('difficulty')} "
                        f"finish={rec.get('finish_reason')} ctok={rec.get('completion_tokens')} "
                        f"t={rec.get('elapsed_s')}s code={has_code} err={rec.get('error')}",
                        flush=True,
                    )
                elif idx % log_every == 0 or idx == len(problems):
                    trunc = sum(1 for p in problems if (raw_records.get(p["question_id"]) or {}).get("finish_reason") == "length")
                    empt = sum(1 for p in problems if p["question_id"] in raw_records and not extract_code_block((raw_records.get(p["question_id"]) or {}).get("raw")))
                    errs = sum(1 for p in problems if (raw_records.get(p["question_id"]) or {}).get("error"))
                    print(
                        f"[eval_lcb] gen {idx}/{len(problems)} elapsed={time.time()-t0:.1f}s "
                        f"empty={empt} trunc={trunc} err={errs} re={args.reasoning_effort if use_re else 'off'}",
                        flush=True,
                    )

        with open(samples_path, "w", encoding="utf-8") as fs:
            for prob in problems:
                qid = prob["question_id"]
                sol = extract_code_block((raw_records.get(qid) or {}).get("raw"))
                solutions_by_qid[qid] = sol
                fs.write(json.dumps({"question_id": qid, "solution": sol}) + "\n")

    print(f"[eval_lcb] grading {len(problems)} problems (docker={not args.no_docker}, workers={args.workers})...", flush=True)
    grade_results = evaluate_samples(
        problems,
        solutions_by_qid,
        use_docker=not args.no_docker,
        docker_image=args.docker_image,
        timeout_s=args.timeout_per_test,
        workers=args.workers,
    )
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(grade_results, f, indent=2)

    summary = summarize_results(
        problems,
        grade_results,
        raw_records,
        dataset_path=args.dataset,
        model=args.model,
        elapsed_s=time.time() - t0,
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
