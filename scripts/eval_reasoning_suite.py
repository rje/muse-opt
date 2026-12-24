#!/usr/bin/env python3
"""OpenAI-compatible math reasoning benchmark harness (AIME 2024+2025, MATH-500 L5).

Uses only Python stdlib HTTP (`urllib.request`) + optional `sympy` for algebraic equivalence.
Supports `--resume`, `--reasoning-effort`, `--extra-body-json`, and robust LaTeX/boxed grading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any

try:
    import sympy  # type: ignore
    from sympy.parsing.sympy_parser import parse_expr  # type: ignore

    HAS_SYMPY = True
except Exception:
    sympy = None
    parse_expr = None
    HAS_SYMPY = False

DATASETS_DIR = pathlib.Path("/mnt/data/muse-opt/datasets")
DEFAULT_DATASETS = {
    "aime_24_25": DATASETS_DIR / "aime_24_25.jsonl",
    "math500_l5": DATASETS_DIR / "math500_l5.jsonl",
}

AIME_PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final integer answer "
    "(between 0 and 999) within \\boxed{}."
)
MATH_PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_all_boxed(text: str) -> list[str]:
    """Extract balanced \\boxed{...} contents in order of appearance."""
    out: list[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    return out


def extract_answer(text: str, *, is_aime: bool = False) -> str | None:
    """Extract the final predicted answer from model text."""
    if not text:
        return None
    boxed = extract_all_boxed(text)
    if boxed:
        return boxed[-1].strip()
    if is_aime:
        m = re.findall(r"(?:final answer|answer is|therefore[, ]+the answer is)[:\s]*\$?\s*(\d{1,3})\s*\$?", text, re.I)
        if m:
            return str(int(m[-1]))
        nums = re.findall(r"\b(\d{1,3})\b", text[-200:])
        if nums:
            return str(int(nums[-1]))
    else:
        m = re.findall(r"(?:final answer is|answer is)[:\s]*\$?([^\n$.]+)\$?", text, re.I)
        if m:
            return m[-1].strip()
    return None


def _strip_tex_wrappers(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\ ", " ")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\s*\{\s*(degrees?|cents?|dollars?|units?|meters?|feet|inches|cm|mm|km|hours?|minutes?|seconds?|miles?)\s*\}", "", s, flags=re.I)
    s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\s*\{([^}]*)\}", r"\1", s)
    # Remove trailing degree/unit markers
    s = re.sub(r"\\text\s*\{\s*(degrees?|cents?|dollars?|units?|meters?|feet|inches|cm|mm|km|hours?|minutes?|seconds?|miles?)\s*\}", "", s, flags=re.I)
    s = re.sub(r"\^\s*\\circ|\^\\circ|°", "", s)
    # Collapse simple \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{([^}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^}]+)\}\s*(\d)", r"\\frac{\1}{\2}", s)
    s = s.replace(" ", "").replace("\t", "").replace("\n", "")
    s = s.rstrip(".")
    # Remove outer parentheses if they match and wrap the whole string (keep tuples like (1,2))
    if s.startswith("(") and s.endswith(")") and "," not in s:
        depth = 0
        wraps = True
        for idx, ch in enumerate(s[:-1]):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    wraps = False
                    break
        if wraps and depth == 1:
            s = s[1:-1]
    return s


def _tex_to_sympy_str(s: str) -> str:
    s = _strip_tex_wrappers(s)
    # Convert \sqrt{a} and \sqrt[n]{a} first so \frac{\sqrt{12}}{2} loses inner braces.
    for _ in range(5):
        ns = re.sub(r"\\sqrt\[([^{}]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
        ns = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", ns)
        ns = re.sub(r"\\sqrt(\d)", r"sqrt(\1)", ns)
        if ns == s:
            break
        s = ns
    # Convert \frac{a}{b} repeatedly (handles nested)
    for _ in range(5):
        ns = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if ns == s:
            break
        s = ns
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", "pi")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    # Remove commas inside thousands like 1,000 if no parens
    if "(" not in s and ")" not in s and re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    # Implicit multiplication: 2sqrt(3) -> 2*sqrt(3), 2pi -> 2*pi, )s -> )*s, )( -> )*(
    s = re.sub(r"(\d)(sqrt|pi|[a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"(\))(\d|sqrt|pi|[a-zA-Z(])", r"\1*\2", s)
    return s


def normalize_aime_int(s: str | None) -> int | None:
    if s is None:
        return None
    t = _strip_tex_wrappers(s).replace(",", "")
    if re.fullmatch(r"0*\d+", t):
        val = int(t)
        if 0 <= val <= 999:
            return val
    return None


def answers_equal(pred: str | None, gold: str, *, is_aime: bool = False) -> bool:
    if pred is None:
        return False
    if is_aime:
        p = normalize_aime_int(pred)
        g = normalize_aime_int(gold)
        return p is not None and g is not None and p == g

    # Strip leading variable assignment like "x=3" on either side when the other lacks "="
    np = _strip_tex_wrappers(pred)
    ng = _strip_tex_wrappers(gold)
    if "=" in np and "=" not in ng:
        np = np.split("=")[-1]
    elif "=" in ng and "=" not in np:
        ng = ng.split("=")[-1]
    if np.lower() == ng.lower():
        return True
    # Comma-separated numeric comparison (e.g. 1,000 vs 1000)
    if np.replace(",", "") == ng.replace(",", ""):
        return True
    # Normalize \frac{a}{b} -> a/b for matrix/list string comparison
    def _flat_frac(t: str) -> str:
        return re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", t)
    if _flat_frac(np).lower() == _flat_frac(ng).lower():
        return True
    # Expand simple a \pm b -> {a-b, a+b} for set comparison
    for lhs, rhs in ((np, ng), (ng, np)):
        if "\\pm" in lhs and "," in rhs:
            m = re.fullmatch(r"([^\\]+)\\pm(.+)", lhs)
            if m:
                a, b = m.group(1), m.group(2)
                cands = {f"{a}-{b}", f"{a}+{b}"}
                parts = {p.strip() for p in rhs.split(",") if p.strip()}
                if cands == parts:
                    return True

    if HAS_SYMPY and "," not in np and "," not in ng and "=" not in np and "=" not in ng:
        try:
            sp_p = parse_expr(_tex_to_sympy_str(np))
            sp_g = parse_expr(_tex_to_sympy_str(ng))
            diff = sympy.simplify(sp_p - sp_g)
            if diff == 0:
                return True
            # Numeric fallback for irrational/trig expressions
            val_p = complex(sp_p.evalf())
            val_g = complex(sp_g.evalf())
            if abs(val_p - val_g) <= 1e-6 * max(1.0, abs(val_g)):
                return True
        except Exception:
            pass

    return False


def call_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    reasoning_effort: str | None,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if reasoning_effort and reasoning_effort.lower() != "none":
        payload["reasoning_effort"] = reasoning_effort
    if extra_body:
        payload.update(extra_body)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.monotonic() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "elapsed_s": round(elapsed_s, 3),
    }


def detect_model_id(base_url: str) -> str:
    url = base_url.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") or []
    if not items:
        return "glimmer_1_5"
    return str(items[0].get("id") or "glimmer_1_5")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="aime_24_25 | math500_l5 | path to jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--extra-body-json", default="{}")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    ds_path = DEFAULT_DATASETS.get(args.dataset, pathlib.Path(args.dataset))
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")
    is_aime = "aime" in ds_path.name.lower()

    rows = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
    if args.offset > 0:
        rows = rows[args.offset :]
    if args.limit > 0:
        rows = rows[: args.limit]

    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else {}
    model = detect_model_id(args.base_url) if args.model == "auto" else args.model

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.out_dir / "results.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if args.resume and res_path.exists():
        for line in res_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done[rec["id"]] = rec

    mode = "a" if args.resume and res_path.exists() else "w"
    if mode == "w":
        done.clear()

    print(
        f"[eval_reasoning] dataset={ds_path.name} n={len(rows)} resume={len(done)} "
        f"model={model} re={args.reasoning_effort} max_tok={args.max_tokens} temp={args.temperature}",
        flush=True,
    )

    all_records: dict[str, dict[str, Any]] = dict(done)
    with res_path.open(mode, encoding="utf-8") as fout:
        for i, row in enumerate(rows, 1):
            rid = str(row["id"])
            if rid in done:
                continue
            prompt = row["problem"].strip() + (AIME_PROMPT_SUFFIX if is_aime else MATH_PROMPT_SUFFIX)
            gold = str(row["answer"]).strip()
            try:
                r = call_chat_completion(
                    args.base_url,
                    model,
                    prompt,
                    reasoning_effort=args.reasoning_effort,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    extra_body=extra_body,
                    timeout_s=args.timeout_s,
                )
                pred = extract_answer(r["content"], is_aime=is_aime)
                if pred is None and r["reasoning"]:
                    pred = extract_answer(r["reasoning"], is_aime=is_aime)
                ok = answers_equal(pred, gold, is_aime=is_aime)
                tps = (r["completion_tokens"] / r["elapsed_s"]) if r["elapsed_s"] > 0 else 0.0
                rec = {
                    "id": rid,
                    "gold": gold,
                    "pred": pred,
                    "correct": bool(ok),
                    "finish_reason": r["finish_reason"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "elapsed_s": r["elapsed_s"],
                    "tok_per_s": round(tps, 2),
                    "content_tail": r["content"][-400:],
                    "error": "",
                }
            except (urllib.error.URLError, TimeoutError, Exception) as e:
                rec = {
                    "id": rid,
                    "gold": gold,
                    "pred": None,
                    "correct": False,
                    "finish_reason": "error",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "elapsed_s": 0.0,
                    "tok_per_s": 0.0,
                    "content_tail": "",
                    "error": repr(e)[:400],
                }
            all_records[rid] = rec
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            c_so_far = sum(1 for v in all_records.values() if v.get("correct"))
            print(
                f"[eval_reasoning] {i}/{len(rows)} {rid} ok={rec['correct']} "
                f"pred={rec['pred']!r} gold={gold!r} tok={rec['completion_tokens']} "
                f"t={rec['elapsed_s']:.1f}s ({rec['tok_per_s']:.1f} t/s) fin={rec['finish_reason']} "
                f"acc={c_so_far}/{len(all_records)}"
                + (f" ERR={rec['error']}" if rec["error"] else ""),
                flush=True,
            )

    ordered = [all_records[str(r["id"])] for r in rows if str(r["id"]) in all_records]
    n = len(ordered)
    n_ok = sum(1 for r in ordered if r["correct"])
    n_trunc = sum(1 for r in ordered if r["finish_reason"] == "length")
    n_err = sum(1 for r in ordered if r["error"])
    tot_out = sum(r["completion_tokens"] for r in ordered)
    tot_s = sum(r["elapsed_s"] for r in ordered)
    summary = {
        "dataset": str(ds_path),
        "dataset_sha256": sha256_file(ds_path),
        "model": model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "extra_body": extra_body,
        "count": n,
        "correct": n_ok,
        "accuracy": round(n_ok / n, 4) if n else 0.0,
        "truncated": n_trunc,
        "errors": n_err,
        "total_out_tokens": tot_out,
        "avg_out_tokens": round(tot_out / n, 1) if n else 0.0,
        "total_elapsed_s": round(tot_s, 2),
        "avg_elapsed_s": round(tot_s / n, 2) if n else 0.0,
        "eff_tok_per_s": round(tot_out / tot_s, 2) if tot_s > 0 else 0.0,
        "sec_per_solved": round(tot_s / n_ok, 2) if n_ok > 0 else None,
        "has_sympy": HAS_SYMPY,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
