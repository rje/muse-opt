#!/usr/bin/env python3
"""Phase 6C: Collect true ON-POLICY Muse-Glimmer-1.5 trajectories from RTX 5090 server.

Queries `http://127.0.0.1:8000/v1/chat/completions` (`model=glimmer_1_5`, streaming SSE)
with `reasoning_effort` (`low` / `medium`) so every trajectory captures genuine
`to=self` (`delta.reasoning_content`) + `to=user` (`delta.content`) target generations.

Zero-leakage guarantee:
  - Builds normalized `heldout_repos` from `princeton-nlp/SWE-bench_Lite` (dev + test).
  - Filters `SWE-bench/SWE-smith` (train) with `normalize_repo` and asserts zero overlap.
  - Collects `eval_swe` (24) and `eval_gsm` (12) FIRST so eval splits are always complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Iterable


def normalize_repo(repo: str) -> str:
    r = (repo or "").strip().lower()
    if r.startswith("swesmith/"):
        r = r[len("swesmith/") :]
    if "." in r:
        r = r.split(".", 1)[0]
    return r.replace("__", "/")


def check_no_leakage(train_repos: Iterable[str], heldout_repos: set[str]) -> list[str]:
    norm_heldout = {normalize_repo(r) for r in heldout_repos if r}
    norm_train = {normalize_repo(r) for r in train_repos if r}
    overlap = sorted(norm_train & norm_heldout)
    if overlap:
        raise ValueError(f"SWE-bench_Lite leakage detected in train repos: {overlap[:10]}")
    return overlap


def parse_sse_line(line: bytes) -> tuple[str, str, dict | None, bool]:
    """Return `(reasoning_delta, content_delta, usage_or_none, is_done)`."""
    s = line.decode("utf-8", errors="replace").strip()
    if not s.startswith("data:"):
        return "", "", None, False
    payload = s[5:].strip()
    if payload == "[DONE]":
        return "", "", None, True
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return "", "", None, False
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
    choices = obj.get("choices") or []
    if not choices:
        return "", "", usage, False
    delta = choices[0].get("delta") or {}
    return str(delta.get("reasoning_content") or ""), str(delta.get("content") or ""), usage, False


def _delete_session(base_url: str, sid: str) -> None:
    req = urllib.request.Request(f"{base_url}/v1/sessions/{sid}", method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass


def query_one(
    base_url: str,
    model: str,
    item: dict,
    timeout: float = 180.0,
) -> dict | None:
    sid = f"col6c-{uuid.uuid4().hex[:10]}"
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": item["max_tokens"],
        "temperature": item["temperature"],
        "reasoning_effort": item["reasoning_effort"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "session_id": sid,
    }
    if item["temperature"] > 0.0:
        payload["top_p"] = 0.95
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                r_d, c_d, u, done = parse_sse_line(raw_line)
                if r_d:
                    reasoning_parts.append(r_d)
                if c_d:
                    content_parts.append(c_d)
                if u:
                    usage = u
                if done:
                    break
    except Exception as exc:
        print(f"[collect] WARN failed {item['split']}/{item['source']}: {exc}", flush=True)
        return None
    finally:
        _delete_session(base_url, sid)

    reasoning = "".join(reasoning_parts).strip()
    content = "".join(content_parts).strip()
    if not reasoning and not content:
        return None
    return {
        "split": item["split"],
        "source": item["source"],
        "repo": item.get("repo", ""),
        "prompt": item["prompt"],
        "reasoning": reasoning,
        "content": content,
        "reasoning_effort": item["reasoning_effort"],
        "temperature": item["temperature"],
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "elapsed_s": round(time.time() - t0, 2),
    }


def build_prompt_queues(
    n_eval_swe: int = 24,
    n_eval_gsm: int = 12,
    n_train_swe: int = 600,
    n_train_gsm: int = 200,
    seed: int = 42,
) -> tuple[list[dict], list[dict], set[str], int]:
    from datasets import load_dataset

    rng = random.Random(seed)
    heldout_repos: set[str] = set()
    eval_items: list[dict] = []

    print("[collect] Loading SWE-bench_Lite (dev+test)...", flush=True)
    for sp in ("dev", "test"):
        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=sp)
        for row in ds:
            heldout_repos.add(normalize_repo(row["repo"]))
            if sp == "test" and len([x for x in eval_items if x["source"] == "swe_lite"]) < n_eval_swe:
                stmt = (row.get("problem_statement") or "").strip()
                if not stmt:
                    continue
                idx = len([x for x in eval_items if x["source"] == "swe_lite"])
                effort = "low" if idx < (n_eval_swe // 2) else "medium"
                eval_items.append({
                    "split": "eval_swe",
                    "source": "swe_lite",
                    "repo": row["repo"],
                    "prompt": f"Solve the following repository issue by providing a concise analysis and unified git diff patch.\n\nIssue:\n{stmt[:3000]}",
                    "reasoning_effort": effort,
                    "temperature": 0.0,
                    "max_tokens": 768,
                })

    print("[collect] Loading openai/gsm8k (test+train)...", flush=True)
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    for idx, row in enumerate(gsm_test):
        if idx >= n_eval_gsm:
            break
        q = (row.get("question") or "").strip()
        effort = "low" if idx < (n_eval_gsm // 2) else "medium"
        eval_items.append({
            "split": "eval_gsm",
            "source": "gsm8k",
            "repo": "",
            "prompt": q,
            "reasoning_effort": effort,
            "temperature": 0.0,
            "max_tokens": 512,
        })

    train_items: list[dict] = []
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_indices = list(range(len(gsm_train)))
    rng.shuffle(gsm_indices)
    for k, idx in enumerate(gsm_indices[:n_train_gsm]):
        q = (gsm_train[idx].get("question") or "").strip()
        if not q:
            continue
        effort = "low" if k < (n_train_gsm // 2) else "medium"
        temp = 0.0 if rng.random() < 0.7 else 0.6
        train_items.append({
            "split": "train",
            "source": "gsm8k",
            "repo": "",
            "prompt": q,
            "reasoning_effort": effort,
            "temperature": temp,
            "max_tokens": 512,
        })

    print("[collect] Streaming SWE-bench/SWE-smith (train) with repo filter...", flush=True)
    swe_stream = load_dataset("SWE-bench/SWE-smith", split="train", streaming=True)
    swe_stream = swe_stream.shuffle(seed=seed, buffer_size=2000)
    swe_collected = 0
    skipped_leak = 0
    train_repos: set[str] = set()
    for row in swe_stream:
        if swe_collected >= n_train_swe:
            break
        raw_repo = row.get("repo") or ""
        nrepo = normalize_repo(raw_repo)
        if nrepo in heldout_repos:
            skipped_leak += 1
            continue
        stmt = (row.get("problem_statement") or "").strip()
        if not stmt:
            continue
        effort = "low" if swe_collected < 320 else "medium"
        temp = 0.0 if rng.random() < 0.7 else 0.6
        train_repos.add(nrepo)
        train_items.append({
            "split": "train",
            "source": "swe_smith",
            "repo": raw_repo,
            "prompt": f"Solve the following repository issue by providing a concise analysis and unified git diff patch.\n\nIssue:\n{stmt[:3000]}",
            "reasoning_effort": effort,
            "temperature": temp,
            "max_tokens": 768,
        })
        swe_collected += 1

    check_no_leakage(train_repos, heldout_repos)
    rng.shuffle(train_items)
    print(
        f"[collect] Queues ready: eval={len(eval_items)}, train={len(train_items)} "
        f"(swe={swe_collected} across {len(train_repos)} repos, skipped_leak={skipped_leak}, gsm={n_train_gsm})",
        flush=True,
    )
    return eval_items, train_items, train_repos, skipped_leak


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-collect-minutes", type=float, default=22.0)
    ap.add_argument("--n-eval-swe", type=int, default=24)
    ap.add_argument("--n-eval-gsm", type=int, default=12)
    ap.add_argument("--n-train-swe", type=int, default=600)
    ap.add_argument("--n-train-gsm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "onpolicy_trajectories.jsonl"
    summary_path = out_dir / "collect_summary.json"

    eval_items, train_items, train_repos, skipped_leak = build_prompt_queues(
        n_eval_swe=args.n_eval_swe,
        n_eval_gsm=args.n_eval_gsm,
        n_train_swe=args.n_train_swe,
        n_train_gsm=args.n_train_gsm,
        seed=args.seed,
    )

    t0 = time.time()
    deadline = t0 + args.max_collect_minutes * 60.0
    total_planned = len(eval_items) + len(train_items)
    lock = threading.Lock()
    counts = {"eval_swe": 0, "eval_gsm": 0, "train_swe": 0, "train_gsm": 0, "failed": 0, "has_reasoning": 0, "has_content": 0}
    total_prompt_tok = 0
    total_comp_tok = 0
    written = 0

    with jsonl_path.open("w", encoding="utf-8") as fp:
        def _run_batch(items: list[dict], check_deadline: bool) -> None:
            nonlocal total_prompt_tok, total_comp_tok, written
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                it = iter(items)
                in_flight: set[concurrent.futures.Future] = set()
                while True:
                    while len(in_flight) < args.concurrency:
                        if check_deadline and time.time() >= deadline:
                            break
                        try:
                            nxt = next(it)
                        except StopIteration:
                            break
                        in_flight.add(ex.submit(query_one, args.base_url, args.model, nxt))
                    if not in_flight:
                        break
                    done, in_flight = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        rec = fut.result()
                        with lock:
                            if rec is None:
                                counts["failed"] += 1
                                continue
                            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fp.flush()
                            written += 1
                            if rec["split"] == "eval_swe":
                                counts["eval_swe"] += 1
                            elif rec["split"] == "eval_gsm":
                                counts["eval_gsm"] += 1
                            elif rec["source"] == "swe_smith":
                                counts["train_swe"] += 1
                            else:
                                counts["train_gsm"] += 1
                            if rec["reasoning"]:
                                counts["has_reasoning"] += 1
                            if rec["content"]:
                                counts["has_content"] += 1
                            total_prompt_tok += rec["prompt_tokens"]
                            total_comp_tok += rec["completion_tokens"]
                            if written % 50 == 0 or written == total_planned:
                                el = max(time.time() - t0, 1e-3)
                                pct = 10 + int(80 * written / max(total_planned, 1))
                                print(
                                    f"[bench] {json.dumps({'step': min(pct, 90), 'stage': 'collect', 'n': written, 'comp_tok': total_comp_tok, 'tok_s': round(total_comp_tok / el, 1), 'el_min': round(el / 60.0, 2)})}",
                                    flush=True,
                                )

        print('[bench] {"step": 10, "stage": "collect_eval"}', flush=True)
        _run_batch(eval_items, check_deadline=False)
        print(f"[collect] Eval complete: eval_swe={counts['eval_swe']} eval_gsm={counts['eval_gsm']}", flush=True)
        _run_batch(train_items, check_deadline=True)

    elapsed = max(time.time() - t0, 1e-3)
    summary = {
        "counts": counts,
        "written": written,
        "train_repos": len(train_repos),
        "skipped_leak": skipped_leak,
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "mean_completion_tok_s": round(total_comp_tok / elapsed, 2),
        "elapsed_s": round(elapsed, 1),
        "jsonl_bytes": jsonl_path.stat().st_size,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[collect] DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
