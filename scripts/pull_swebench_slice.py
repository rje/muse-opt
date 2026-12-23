#!/usr/bin/env python3
"""Pull and freeze a deterministic repo-stratified 30-task slice of SWE-bench Verified.

Writes:
  - `<out-dir>/swebench_verified_30.jsonl`
  - `<out-dir>/swebench_verified_30_ids.txt`
  - updates `<out-dir>/manifest.json`

Usage:
  /mnt/data/muse-opt/venvs/swebench/bin/python scripts/pull_swebench_slice.py \
    --out-dir /mnt/data/muse-opt/datasets --limit 30 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
from collections import Counter
from typing import Any


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_repo_stratified(
    rows: list[dict[str, Any]],
    *,
    limit: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically pick `limit` instances roughly proportional to repo share."""
    if limit >= len(rows):
        return sorted(rows, key=lambda r: (r["repo"], r["instance_id"]))

    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_repo.setdefault(r["repo"], []).append(r)

    rng = random.Random(seed)
    for repo in sorted(by_repo):
        by_repo[repo].sort(key=lambda r: r["instance_id"])
        rng.shuffle(by_repo[repo])

    total = len(rows)
    repos = sorted(by_repo.keys(), key=lambda rp: (-len(by_repo[rp]), rp))
    # Initial proportional floor (min 1 for repos with >= 10 tasks if budget allows)
    alloc: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for rp in repos:
        exact = limit * len(by_repo[rp]) / total
        base = int(exact)
        alloc[rp] = min(base, len(by_repo[rp]))
        remainders.append((exact - base, rp))

    # Give at least 1 task to larger repos first if budget permits
    used = sum(alloc.values())
    for rp in repos:
        if used >= limit:
            break
        if alloc[rp] == 0 and len(by_repo[rp]) > 0:
            alloc[rp] = 1
            used += 1

    # Distribute any remaining slots by largest remainder
    remainders.sort(key=lambda x: (-x[0], x[1]))
    idx = 0
    while used < limit:
        rp = remainders[idx % len(remainders)][1]
        if alloc[rp] < len(by_repo[rp]):
            alloc[rp] += 1
            used += 1
        idx += 1

    # Trim if initial min-1 bumped slightly over limit
    while used > limit:
        for rp in reversed(repos):
            if used <= limit:
                break
            if alloc[rp] > 1:
                alloc[rp] -= 1
                used -= 1

    chosen: list[dict[str, Any]] = []
    for rp in sorted(alloc):
        chosen.extend(by_repo[rp][: alloc[rp]])
    # Interleave across repos so small --limit smoke tests hit diverse repositories
    chosen.sort(key=lambda r: r["instance_id"])
    interleaved: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in chosen:
        buckets.setdefault(r["repo"], []).append(r)
    repo_order = sorted(buckets.keys(), key=lambda rp: (-len(buckets[rp]), rp))
    round_i = 0
    while len(interleaved) < len(chosen):
        added = False
        for rp in repo_order:
            if round_i < len(buckets[rp]):
                interleaved.append(buckets[rp][round_i])
                added = True
        if not added:
            break
        round_i += 1
    return interleaved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/data/muse-opt/datasets")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import load_dataset  # type: ignore

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    rows = [dict(r) for r in ds]
    print(f"[pull_swebench] loaded {len(rows)} instances from princeton-nlp/SWE-bench_Verified")

    picked = select_repo_stratified(rows, limit=args.limit, seed=args.seed)
    jsonl_path = out_dir / f"swebench_verified_{args.limit}.jsonl"
    ids_path = out_dir / f"swebench_verified_{args.limit}_ids.txt"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ids_path.write_text("\n".join(r["instance_id"] for r in picked) + "\n", encoding="utf-8")

    repo_counts = dict(sorted(Counter(r["repo"] for r in picked).items()))
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"datasets": {}}
    manifest.setdefault("datasets", {})[f"swebench_verified_{args.limit}"] = {
        "path": str(jsonl_path),
        "ids_path": str(ids_path),
        "count": len(picked),
        "sha256": sha256_file(jsonl_path),
        "seed": args.seed,
        "source": "princeton-nlp/SWE-bench_Verified (test split)",
        "repos": repo_counts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[pull_swebench] wrote {jsonl_path} ({len(picked)} instances, {len(repo_counts)} repos)")
    print("  repos:", json.dumps(repo_counts))
    print("  first 5:", [r["instance_id"] for r in picked[:5]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
