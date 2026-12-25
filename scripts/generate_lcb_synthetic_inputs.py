#!/usr/bin/env python3
"""Generate synthetic edge-case & stress test inputs for LiveCodeBench problems.

Strictly uses ONLY `question_content`, `starter_code`, `fn_name`, and
`public_test_cases` — NEVER reads or leaks `private_test_cases`.

Intended to feed CodeT-style cross-candidate consensus tie-breaking in
`scripts/eval_tts_suite.py --mode lcb-rerank --tie-break consensus`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_json_list(text: str) -> list[Any] | None:
    """Extract the first JSON list of strings from model output."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced)) + [text]
    for cand in candidates:
        s = cand.strip()
        if not s:
            continue
        for opener, closer in (("[", "]"),):
            lo = s.find(opener)
            hi = s.rfind(closer)
            if lo >= 0 and hi > lo:
                snippet = s[lo : hi + 1]
                try:
                    obj = json.loads(snippet)
                except Exception:
                    continue
                if isinstance(obj, list):
                    return obj
    return None


def _is_valid_functional_input(raw_in: str, expected_argc: int) -> bool:
    lines = [ln for ln in raw_in.splitlines() if ln.strip() != ""]
    if not lines:
        return False
    if expected_argc > 0 and len(lines) != expected_argc:
        return False
    for ln in lines:
        try:
            json.loads(ln)
        except Exception:
            return False
    return True


def validate_synthetic_inputs(
    raw_items: list[Any],
    problem: dict[str, Any],
    *,
    max_inputs: int = 8,
) -> list[str]:
    """Validate and deduplicate model-generated inputs against public test schema."""
    fn_name = (problem.get("fn_name") or "").strip()
    pubs = problem.get("public_test_cases") or []
    seen: set[str] = {str(tc.get("input") or "").strip() for tc in pubs}
    expected_argc = 0
    if fn_name and pubs:
        first_lines = [ln for ln in str(pubs[0].get("input") or "").splitlines() if ln.strip() != ""]
        expected_argc = len(first_lines)

    out: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            continue
        s = item.replace("\r\n", "\n")
        if fn_name:
            lines = [ln.strip() for ln in s.splitlines() if ln.strip() != ""]
            if not _is_valid_functional_input("\n".join(lines), expected_argc):
                continue
            norm = "\n".join(lines)
        else:
            norm = s.strip()
            if not norm or len(norm) > 20000:
                continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm if fn_name else norm + "\n")
        if len(out) >= max_inputs:
            break
    return out


def build_input_gen_messages(problem: dict[str, Any], *, n_inputs: int = 8) -> list[dict[str, str]]:
    """Build prompt using ONLY problem description and public test cases (no private tests!)."""
    fn_name = (problem.get("fn_name") or "").strip()
    content = (problem.get("question_content") or "").strip()
    starter = (problem.get("starter_code") or "").strip()
    pubs = (problem.get("public_test_cases") or [])[:3]

    examples = []
    for idx, tc in enumerate(pubs, 1):
        examples.append(f"Example {idx} input:\n```\n{(tc.get('input') or '').strip()[:600]}\n```")
    ex_block = "\n\n".join(examples)

    if fn_name:
        fmt_rules = (
            f"This is a functional problem calling `{fn_name}(*args)`. "
            "Each test input string MUST contain the exact same number of non-empty lines as the "
            "example inputs above, with EACH line being a valid single-line JSON literal representing one argument."
        )
    else:
        fmt_rules = (
            "This is a stdin problem. Each test input string MUST be exact raw stdin text "
            "matching the problem's exact input constraints and formatting."
        )

    sys_msg = (
        "You are a competitive programming test-case designer. Generate valid, subtle edge-case "
        "and tricky test inputs that expose off-by-one bugs, tie-breaking bugs, boundary cases, "
        "duplicates, zeros, negative/max values, odd/even lengths, and corner topologies. "
        "Output ONLY a JSON array of strings inside a single ```json code block."
    )
    user_msg = (
        f"Problem statement:\n{content[:5000]}\n\n"
        + (f"Starter code:\n```python\n{starter[:1200]}\n```\n\n" if starter else "")
        + f"{ex_block}\n\n"
        f"Format rules:\n{fmt_rules}\n\n"
        f"Generate {n_inputs} diverse, strictly VALID test inputs (different from the examples above) "
        "that are small-to-medium enough to run in <1 second in Python, focusing on tricky edge cases "
        "where slightly buggy solutions disagree.\n"
        "Return ONLY a JSON array of strings inside ```json ... ```."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _call_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float,
    timeout_s: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    url = url + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    if reasoning_effort and reasoning_effort.lower() != "none":
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.monotonic() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "elapsed_s": round(elapsed_s, 3),
    }


def _detect_model(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    with urllib.request.urlopen(url + "/models", timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") or []
    return items[0]["id"] if items else "glimmer_1_5"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--n-inputs", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    problems = _load_jsonl(args.dataset)
    if args.limit > 0:
        problems = problems[: args.limit]
    model = _detect_model(args.base_url) if args.model == "auto" else args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if args.resume and args.out.exists():
        for rec in _load_jsonl(args.out):
            if rec.get("question_id") and not rec.get("error"):
                done.add(str(rec["question_id"]))

    mode = "a" if (args.resume and args.out.exists()) else "w"
    print(
        f"[gen_lcb_synth] n={len(problems)} resume={len(done)} n_inputs={args.n_inputs} "
        f"model={model} re={args.reasoning_effort} max_tok={args.max_tokens}",
        flush=True,
    )
    with args.out.open(mode, encoding="utf-8") as fout:
        for i, prob in enumerate(problems, 1):
            qid = str(prob["question_id"])
            if qid in done:
                continue
            msgs = build_input_gen_messages(prob, n_inputs=args.n_inputs)
            try:
                resp = _call_chat(
                    args.base_url,
                    model,
                    msgs,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    temperature=args.temperature,
                    timeout_s=args.timeout_s,
                )
                raw_list = _extract_json_list(resp["content"]) or []
                valid = validate_synthetic_inputs(raw_list, prob, max_inputs=args.n_inputs)
                rec = {
                    "question_id": qid,
                    "synthetic_inputs": valid,
                    "raw_count": len(raw_list),
                    "completion_tokens": resp["completion_tokens"],
                    "elapsed_s": resp["elapsed_s"],
                    "error": "",
                }
            except (urllib.error.URLError, TimeoutError, Exception) as exc:
                rec = {
                    "question_id": qid,
                    "synthetic_inputs": [],
                    "raw_count": 0,
                    "completion_tokens": 0,
                    "elapsed_s": 0.0,
                    "error": repr(exc)[:300],
                }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            print(
                f"[gen_lcb_synth] {i}/{len(problems)} qid={qid} valid={len(rec['synthetic_inputs'])}/{rec['raw_count']} "
                f"tok={rec['completion_tokens']} t={rec['elapsed_s']}s err={rec['error']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
