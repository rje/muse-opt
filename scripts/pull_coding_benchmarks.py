#!/usr/bin/env python3
"""Pull and freeze stable coding benchmarks locally for repeatable muse-opt evaluation.

Freezes:
  - `humanevalplus_164.jsonl` (EvalPlus HumanEval+ 164 tasks)
  - `livecodebench_all.jsonl` (LiveCodeBench v5+v6 `test5.jsonl` + `test6.jsonl`, decoded)
  - `livecodebench_100.jsonl` (deterministic stratified 100-problem slice: 30 easy / 40 medium / 30 hard)
  - `manifest.json` (SHA-256 digests, counts, difficulty & test-type breakdowns)

Usage:
  EVALPLUS_CACHE=/mnt/data/muse-opt/datasets/evalplus_cache \
  /mnt/data/muse-opt/venvs/eval/bin/python scripts/pull_coding_benchmarks.py \
    --out-dir /mnt/data/muse-opt/datasets
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import pickle
import random
import zlib
from collections import Counter
from typing import Any


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_private_test_cases(raw: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode LiveCodeBench `public_test_cases` or `private_test_cases`.

    Handles:
      1. Already-parsed list of dicts
      2. Plain JSON string
      3. base64(zlib(pickle(json_str | list[dict])))
    """
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            items = json.loads(s)
        except json.JSONDecodeError:
            blob = base64.b64decode(s.encode("utf-8"))
            obj = pickle.loads(zlib.decompress(blob))
            if isinstance(obj, str):
                items = json.loads(obj)
            elif isinstance(obj, list):
                items = obj
            else:
                raise ValueError(f"Unexpected decoded private_test_cases type: {type(obj).__name__}")
    else:
        raise ValueError(f"Unexpected raw test_cases type: {type(raw).__name__}")

    if not isinstance(items, list):
        raise ValueError(f"Expected list of test cases, got {type(items).__name__}")
    cleaned: list[dict[str, Any]] = []
    for tc in items:
        if not isinstance(tc, dict):
            raise ValueError(f"Expected test case dict, got {type(tc).__name__}")
        if "input" not in tc or "output" not in tc:
            raise ValueError(f"Test case missing input/output keys: {list(tc.keys())}")
        ttype = str(tc.get("testtype") or "stdin")
        cleaned.append(
            {
                "input": str(tc["input"]),
                "output": str(tc["output"]),
                "testtype": ttype,
            }
        )
    return cleaned


def select_stratified_slice(
    rows: list[dict[str, Any]],
    *,
    targets: dict[str, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select a difficulty-stratified slice sorted by (difficulty, question_id)."""
    if targets is None:
        targets = {"easy": 30, "medium": 40, "hard": 30}
    total_want = sum(targets.values())

    by_diff: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        d = (r.get("difficulty") or "unknown").lower()
        by_diff.setdefault(d, []).append(r)

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for diff in sorted(targets.keys()):
        pool = sorted(by_diff.get(diff, []), key=lambda x: x["question_id"])
        rng.shuffle(pool)
        take = min(targets[diff], len(pool))
        chosen.extend(pool[:take])
        leftovers.extend(pool[take:])

    # If any bucket came up short, fill deterministically from remaining items.
    if len(chosen) < total_want and leftovers:
        leftovers.sort(key=lambda x: x["question_id"])
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: total_want - len(chosen)])

    chosen.sort(key=lambda x: (str(x.get("difficulty") or ""), str(x["question_id"])))
    return chosen


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/data/muse-opt/datasets")
    ap.add_argument("--lcb-files", default="test5.jsonl,test6.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-humaneval", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "evalplus_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EVALPLUS_CACHE", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

    manifest: dict[str, Any] = {"datasets": {}}

    # 1. HumanEval+ (164 tasks)
    if not args.skip_humaneval:
        from evalplus.data import get_human_eval_plus  # type: ignore

        problems = get_human_eval_plus()
        he_rows = []
        for tid in sorted(problems.keys(), key=lambda s: int(s.split("/")[-1])):
            p = problems[tid]
            he_rows.append(
                {
                    "task_id": tid,
                    "prompt": p["prompt"],
                    "entry_point": p["entry_point"],
                    "canonical_solution": p["canonical_solution"],
                }
            )
        he_path = out_dir / "humanevalplus_164.jsonl"
        write_jsonl(he_path, he_rows)
        manifest["datasets"]["humanevalplus_164"] = {
            "path": str(he_path),
            "count": len(he_rows),
            "sha256": sha256_file(he_path),
            "source": "evalplus/humanevalplus",
        }
        print(f"[pull] wrote {he_path} ({len(he_rows)} tasks)")

    # 2. LiveCodeBench (v5 + v6 latest contamination-free releases)
    from huggingface_hub import hf_hub_download  # type: ignore

    lcb_files = [s.strip() for s in args.lcb_files.split(",") if s.strip()]
    seen_qids: set[str] = set()
    lcb_rows: list[dict[str, Any]] = []
    decode_errors = 0

    for fname in lcb_files:
        local = hf_hub_download("livecodebench/code_generation_lite", fname, repo_type="dataset")
        with open(local, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = str(row["question_id"])
                if qid in seen_qids:
                    continue
                seen_qids.add(qid)
                meta_raw = row.get("metadata") or "{}"
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
                fn_name = str(meta.get("func_name") or "").strip() if isinstance(meta, dict) else ""
                try:
                    pub = decode_private_test_cases(row.get("public_test_cases") or "[]")
                    priv = decode_private_test_cases(row.get("private_test_cases") or "[]")
                except Exception as exc:
                    decode_errors += 1
                    print(f"[pull] WARN: {fname}:{line_no} qid={qid} decode error: {exc!r}")
                    continue
                if not pub and not priv:
                    continue
                lcb_rows.append(
                    {
                        "question_id": qid,
                        "question_title": row.get("question_title") or "",
                        "question_content": row.get("question_content") or "",
                        "platform": row.get("platform") or "",
                        "contest_date": row.get("contest_date") or "",
                        "difficulty": str(row.get("difficulty") or "unknown").lower(),
                        "starter_code": row.get("starter_code") or "",
                        "fn_name": fn_name,
                        "source_file": fname,
                        "public_test_cases": pub,
                        "private_test_cases": priv,
                    }
                )

    lcb_rows.sort(key=lambda x: (str(x["difficulty"]), str(x["question_id"])))
    lcb_all_path = out_dir / "livecodebench_all.jsonl"
    write_jsonl(lcb_all_path, lcb_rows)

    lcb_100 = select_stratified_slice(lcb_rows, targets={"easy": 30, "medium": 40, "hard": 30}, seed=args.seed)
    lcb_100_path = out_dir / "livecodebench_100.jsonl"
    write_jsonl(lcb_100_path, lcb_100)

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "difficulty": dict(sorted(Counter(r["difficulty"] for r in items).items())),
            "test_type": dict(
                sorted(Counter("functional" if r["fn_name"] else "stdin" for r in items).items())
            ),
            "platform": dict(sorted(Counter(r["platform"] for r in items).items())),
        }

    manifest["datasets"]["livecodebench_all"] = {
        "path": str(lcb_all_path),
        "count": len(lcb_rows),
        "sha256": sha256_file(lcb_all_path),
        "source": f"livecodebench/code_generation_lite ({','.join(lcb_files)})",
        "decode_errors": decode_errors,
        **_stats(lcb_rows),
    }
    manifest["datasets"]["livecodebench_100"] = {
        "path": str(lcb_100_path),
        "count": len(lcb_100),
        "sha256": sha256_file(lcb_100_path),
        "seed": args.seed,
        "source": "stratified slice from livecodebench_all.jsonl",
        **_stats(lcb_100),
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[pull] wrote {lcb_all_path} ({len(lcb_rows)} problems, decode_errors={decode_errors})")
    print(f"[pull] wrote {lcb_100_path} ({len(lcb_100)} problems)")
    print(f"[pull] wrote {manifest_path}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
