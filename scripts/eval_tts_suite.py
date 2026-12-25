#!/usr/bin/env python3
"""Test-Time Scaling (TTS) evaluator for Muse Glimmer 1.5.

Modes:
  1. `--mode math`:
     Generates K samples per problem via an OpenAI-compatible endpoint (supports --resume),
     clusters predictions by mathematical equivalence using `eval_reasoning_suite.answers_equal`
     (exact integer normalization for AIME, SymPy/LaTeX equivalence for MATH-500), picks the
     majority cluster (tie-break: first valid non-truncated answer), and reports:
       - `pass_at_1_mean` (mean accuracy across individual samples)
       - `maj_at_k`       (majority-vote accuracy across K samples)
       - `pass_at_k_oracle` (fraction solved by at least one of the K samples)

  2. `--mode lcb-rerank`:
     Given K generated `livecodebench_samples.jsonl` files (and optional `livecodebench_raw.jsonl`
     files for token accounting), grades every candidate on **`public_test_cases` ONLY** inside
     isolated CPU-only Docker (NEVER peeking at `private_test_cases`), selects the candidate
     with the highest public-test pass rate per problem (tie-break: first passing / non-empty
     candidate), writes `selected_samples.jsonl`, and then grades both `selected_samples.jsonl`
     and all K raw candidate files on full `public + private` test cases in Docker.
     Reports: `pass_at_1_mean`, `selected_at_k`, and `pass_at_k_oracle`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _call_chat_with_seed(
    base_url: str,
    model: str,
    prompt: str,
    *,
    reasoning_effort: str | None,
    max_tokens: int,
    temperature: float,
    seed: int | None = None,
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
    if seed is not None:
        payload["seed"] = int(seed)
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


def majority_vote_math(
    samples: list[dict[str, Any]],
    *,
    is_aime: bool,
    answers_equal_fn: Any,
) -> tuple[str | None, int, int]:
    """Cluster predictions by mathematical equivalence and return `(winner_pred, cluster_size, chosen_sample_idx)`.

    Tie-breaking:
      1. Larger equivalence cluster count.
      2. More non-truncated (`finish_reason != 'length'`) members in the cluster.
      3. Earliest non-truncated member index (or earliest member if all truncated).
    """
    valid: list[tuple[int, str, bool]] = []
    for idx, s in enumerate(samples):
        pred = s.get("pred")
        if pred is None or str(pred).strip() == "":
            continue
        is_trunc = s.get("finish_reason") == "length"
        valid.append((idx, str(pred).strip(), is_trunc))

    if not valid:
        return None, 0, -1

    # Each cluster: {"rep": str, "members": list[(idx, pred, is_trunc)]}
    clusters: list[dict[str, Any]] = []
    for idx, pred, is_trunc in valid:
        placed = False
        for cl in clusters:
            if answers_equal_fn(pred, cl["rep"], is_aime=is_aime):
                cl["members"].append((idx, pred, is_trunc))
                placed = True
                break
        if not placed:
            clusters.append({"rep": pred, "members": [(idx, pred, is_trunc)]})

    def _cluster_key(cl: dict[str, Any]) -> tuple[int, int, int, int]:
        members = cl["members"]
        count = len(members)
        non_trunc_count = sum(1 for _, _, tr in members if not tr)
        first_non_trunc = min((i for i, _, tr in members if not tr), default=10**9)
        first_any = min(i for i, _, _ in members)
        return (count, non_trunc_count, -first_non_trunc, -first_any)

    best = max(clusters, key=_cluster_key)
    non_trunc_members = [m for m in best["members"] if not m[2]]
    chosen = non_trunc_members[0] if non_trunc_members else best["members"][0]
    return chosen[1], len(best["members"]), chosen[0]


def select_best_public_candidate(
    candidates_public: list[dict[str, Any]],
) -> tuple[int, dict[str, Any]]:
    """Select best candidate using public-test results ONLY.

    Each item in `candidates_public` has:
      - `idx`: int (candidate index 0..K-1)
      - `solution`: str
      - `passed_public`: int
      - `total_public`: int
      - `all_public_passed`: bool

    Ranking (highest wins):
      1. `all_public_passed` (True > False)
      2. Public test pass ratio (`passed_public / total_public`, or 0.0 when `total_public == 0`)
      3. Non-empty solution (True > False)
      4. Earliest candidate index (`-idx`)
    """
    if not candidates_public:
        raise ValueError("candidates_public must be non-empty")

    def _score(c: dict[str, Any]) -> tuple[int, float, int, int]:
        tot = int(c.get("total_public") or 0)
        psd = int(c.get("passed_public") or 0)
        ratio = (psd / tot) if tot > 0 else 0.0
        has_sol = 1 if (c.get("solution") or "").strip() else 0
        all_ok = 1 if c.get("all_public_passed") else 0
        return (all_ok, ratio, has_sol, -int(c["idx"]))

    winner = max(candidates_public, key=_score)
    return int(winner["idx"]), winner


def _public_counts_from_grade(res: dict[str, Any], total_public: int) -> tuple[int, int, bool]:
    if total_public <= 0:
        return 0, 0, False
    passed_cnt = int(res.get("n_passed") or 0)
    tot_cnt = int(res.get("n_total") or total_public)
    all_ok = bool(res.get("passed")) and tot_cnt > 0
    return passed_cnt, tot_cnt, all_ok


def _mutate_json_value(val: Any, variant: int) -> Any:
    """Create a small schema-preserving deterministic mutation of a JSON argument."""
    if isinstance(val, bool):
        return (not val) if (variant % 2 == 1) else val
    if isinstance(val, int):
        deltas = (1, -1, 0, 2, -2, 3)
        nv = val + deltas[variant % len(deltas)]
        if val >= 0 and nv < 0:
            nv = abs(nv) + 1
        return nv
    if isinstance(val, float):
        return round(val + (0.5 if variant % 2 == 0 else -0.5), 4)
    if isinstance(val, str):
        if not val:
            return val
        if variant % 3 == 0:
            return val[::-1]
        if variant % 3 == 1:
            return val[1:] + val[:1]
        return val + val[-1]
    if isinstance(val, list):
        if not val:
            return val
        if variant % 4 == 0:
            return list(reversed(val))
        if variant % 4 == 1:
            return val[1:] + val[:1]
        if variant % 4 == 2:
            if all(isinstance(x, (int, float, bool)) for x in val):
                return [_mutate_json_value(val[0], variant)] + val[1:]
            return list(val)
        return val[:-1] if len(val) > 1 else [_mutate_json_value(val[0], variant)]
    return val


def generate_deterministic_synthetic_inputs(
    problem: dict[str, Any],
    *,
    max_inputs: int = 6,
) -> list[str]:
    """Derive deterministic valid input variants from `public_test_cases` ONLY.

    Never reads `private_test_cases`.
    """
    pubs = problem.get("public_test_cases") or []
    if not pubs or max_inputs <= 0:
        return []
    fn_name = (problem.get("fn_name") or "").strip()
    seen: set[str] = {str(tc.get("input") or "").strip() for tc in pubs}
    out: list[str] = []

    if fn_name:
        for tc in pubs:
            lines = [ln.strip() for ln in str(tc.get("input") or "").splitlines() if ln.strip() != ""]
            try:
                args = [json.loads(ln) for ln in lines]
            except Exception:
                continue
            for v in range(6):
                mut_args = [_mutate_json_value(a, v + i) for i, a in enumerate(args)]
                cand = "\n".join(json.dumps(a) for a in mut_args)
                if cand in seen:
                    continue
                seen.add(cand)
                out.append(cand)
                if len(out) >= max_inputs:
                    return out
    else:
        for tc in pubs:
            raw = str(tc.get("input") or "").replace("\r\n", "\n").strip()
            lines = raw.splitlines()
            if not lines:
                continue
            # Generate simple whitespace-preserving numeric perturbations on single lines
            for v in range(1, 4):
                mut_lines = list(lines)
                changed = False
                for li in range(len(mut_lines) - 1, -1, -1):
                    toks = mut_lines[li].split()
                    if toks and all(t.lstrip("-").isdigit() for t in toks):
                        idx = (v - 1) % len(toks)
                        num = int(toks[idx])
                        # Avoid changing array-length header lines (single small integer followed by array)
                        if li == 0 and len(lines) > 1 and len(toks) == 1:
                            continue
                        new_num = num + (1 if v % 2 == 1 else 2)
                        if new_num != num:
                            toks[idx] = str(new_num)
                            mut_lines[li] = " ".join(toks)
                            changed = True
                            break
                if changed:
                    cand = "\n".join(mut_lines)
                    if cand not in seen:
                        seen.add(cand)
                        out.append(cand + "\n")
                        if len(out) >= max_inputs:
                            return out
    return out


_DOCKER_SYNTH_RUNNER_CODE = r'''
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time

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

def run_one(item):
    key = item["key"]
    code = item["solution"] or ""
    inputs = item["inputs"]
    fn_name = item.get("fn_name") or ""
    timeout_s = float(item.get("timeout_s", 3.0))
    if not code.strip():
        return {"key": key, "runs": [{"ok": False, "output": None, "elapsed_s": 0.0, "reason": "empty"} for _ in inputs]}
    with tempfile.TemporaryDirectory(prefix="codet_") as td:
        script_path = os.path.join(td, "sol.py")
        src = STD_HEADER + "\n" + code + "\n" + (FUNC_HARNESS if fn_name else "")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            compile(src, script_path, "exec")
        except SyntaxError as exc:
            return {"key": key, "runs": [{"ok": False, "output": None, "elapsed_s": 0.0, "reason": f"syntax_error:{exc.lineno}"} for _ in inputs]}
        runs = []
        for raw_in in inputs:
            t0 = time.perf_counter()
            try:
                stdin_data = json.dumps({"fn_name": fn_name, "input": raw_in}) if fn_name else raw_in
                proc = subprocess.run(
                    [sys.executable, script_path],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                )
                el = round(time.perf_counter() - t0, 4)
            except subprocess.TimeoutExpired:
                runs.append({"ok": False, "output": None, "elapsed_s": timeout_s, "reason": "timeout"})
                continue
            except Exception as exc:
                runs.append({"ok": False, "output": None, "elapsed_s": round(time.perf_counter() - t0, 4), "reason": f"exec_error:{type(exc).__name__}"})
                continue
            if proc.returncode != 0:
                runs.append({"ok": False, "output": None, "elapsed_s": el, "reason": f"runtime_error:{proc.returncode}"})
                continue
            if fn_name:
                marker = "__LCB_JSON__:"
                pos = proc.stdout.rfind(marker)
                if pos < 0:
                    runs.append({"ok": False, "output": None, "elapsed_s": el, "reason": "missing_output"})
                    continue
                try:
                    obj = json.loads(proc.stdout[pos + len(marker):])
                except Exception:
                    runs.append({"ok": False, "output": None, "elapsed_s": el, "reason": "json_error"})
                    continue
                runs.append({"ok": True, "output": obj, "elapsed_s": el, "reason": "ok"})
            else:
                runs.append({"ok": True, "output": proc.stdout, "elapsed_s": el, "reason": "ok"})
        return {"key": key, "runs": runs}

def main():
    work_dir = sys.argv[1]
    out_path = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with open(os.path.join(work_dir, "payload.json"), encoding="utf-8") as f:
        items = json.load(f)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, items))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f)

if __name__ == "__main__":
    main()
'''


def run_candidates_on_inputs_docker(
    tasks: list[dict[str, Any]],
    *,
    use_docker: bool = True,
    docker_image: str = "muse-lcb-sandbox:py312",
    timeout_s: float = 3.0,
    workers: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    """Execute tied candidates on synthetic inputs inside isolated CPU Docker."""
    if not tasks:
        return {}
    payload = [
        {
            "key": t["key"],
            "solution": t["solution"],
            "fn_name": t.get("fn_name") or "",
            "inputs": list(t["inputs"]),
            "timeout_s": float(timeout_s),
        }
        for t in tasks
    ]
    with tempfile.TemporaryDirectory(prefix="muse_codet_eval_") as td:
        runner_path = os.path.join(td, "run_codet.py")
        payload_path = os.path.join(td, "payload.json")
        out_path = os.path.join(td, "results.json")
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_DOCKER_SYNTH_RUNNER_CODE)
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        if use_docker:
            wrapped = (
                "import runpy, sys; "
                "sys.argv=['run_codet.py','/work','/tmp/results.json','" + str(workers) + "']; "
                "runpy.run_path('/work/run_codet.py', run_name='__main__'); "
                "print('__CODET_RESULTS__:' + open('/tmp/results.json').read())"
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
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(120, len(payload) * 20))
            if proc.returncode != 0:
                raise RuntimeError(f"Docker CodeT runner failed (rc={proc.returncode}): {proc.stderr[-600:]}")
            marker = "__CODET_RESULTS__:"
            idx = proc.stdout.rfind(marker)
            if idx < 0:
                raise RuntimeError(f"Docker CodeT runner missing marker: {proc.stdout[-400:]} / {proc.stderr[-400:]}")
            raw = json.loads(proc.stdout[idx + len(marker):])
        else:
            proc = subprocess.run(
                [sys.executable, runner_path, td, out_path, str(workers)],
                capture_output=True,
                text=True,
                timeout=max(60, len(payload) * 20),
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Local CodeT runner failed (rc={proc.returncode}): {proc.stderr[-600:]}")
            with open(out_path, encoding="utf-8") as f:
                raw = json.load(f)
    return {item["key"]: item["runs"] for item in raw}


def select_best_consensus_candidate(
    tied_candidates: list[dict[str, Any]],
    synth_runs_by_idx: dict[int, list[dict[str, Any]]],
    *,
    is_functional: bool,
    compare_functional_fn: Any = None,
    compare_stdin_fn: Any = None,
) -> tuple[int, dict[str, Any]]:
    """Break public-test ties by CodeT-style cross-candidate output consensus.

    For each synthetic input `t`:
      - Cluster all tied candidates that executed cleanly (`ok == True`) by equal output.
      - Every member of a cluster of size `c >= 2` receives `c - 1` consensus votes.
    Ranking (highest wins):
      1. `consensus_score` (total pairwise agreement votes across all synthetic inputs)
      2. `clean_ok` (number of synthetic inputs completed cleanly without crash/timeout)
      3. `-median_elapsed_s` (faster execution breaks remaining ties)
      4. `-idx` (earliest candidate index)
    """
    if not tied_candidates:
        raise ValueError("tied_candidates must be non-empty")
    if compare_functional_fn is None or compare_stdin_fn is None:
        elcb = _load_sibling("eval_livecodebench")
        compare_functional_fn = compare_functional_fn or elcb.compare_functional_output
        compare_stdin_fn = compare_stdin_fn or elcb.compare_stdin_output
    eq_fn = compare_functional_fn if is_functional else compare_stdin_fn

    idxs = [int(c["idx"]) for c in tied_candidates]
    n_inputs = max((len(synth_runs_by_idx.get(i) or []) for i in idxs), default=0)
    votes: dict[int, int] = {i: 0 for i in idxs}
    clean_ok: dict[int, int] = {i: 0 for i in idxs}
    elapsed_lists: dict[int, list[float]] = {i: [] for i in idxs}
    disagreeing_inputs = 0

    for ti in range(n_inputs):
        clusters: list[tuple[Any, list[int]]] = []
        for i in idxs:
            runs = synth_runs_by_idx.get(i) or []
            if ti >= len(runs):
                continue
            r = runs[ti]
            if not r.get("ok"):
                continue
            clean_ok[i] += 1
            elapsed_lists[i].append(float(r.get("elapsed_s") or 0.0))
            out_val = r.get("output")
            placed = False
            for rep, members in clusters:
                try:
                    same = bool(eq_fn(out_val, rep))
                except Exception:
                    same = False
                if same:
                    members.append(i)
                    placed = True
                    break
            if not placed:
                clusters.append((out_val, [i]))
        if len(clusters) > 1:
            disagreeing_inputs += 1
        for _, members in clusters:
            if len(members) >= 2:
                pts = len(members) - 1
                for m in members:
                    votes[m] += pts

    def _rank(c: dict[str, Any]) -> tuple[int, int, float, int]:
        i = int(c["idx"])
        med_t = statistics.median(elapsed_lists[i]) if elapsed_lists[i] else float("inf")
        return (votes[i], clean_ok[i], -med_t, -i)

    winner = max(tied_candidates, key=_rank)
    win_idx = int(winner["idx"])
    details = {
        "tied_indices": idxs,
        "n_synth_inputs": n_inputs,
        "n_disagreeing_inputs": disagreeing_inputs,
        "votes_by_idx": {str(i): votes[i] for i in idxs},
        "clean_ok_by_idx": {str(i): clean_ok[i] for i in idxs},
        "median_elapsed_by_idx": {
            str(i): round(statistics.median(elapsed_lists[i]), 4) if elapsed_lists[i] else None
            for i in idxs
        },
        "winner_idx": win_idx,
    }
    return win_idx, details


def run_math_tts(args: argparse.Namespace) -> int:
    er = _load_sibling("eval_reasoning_suite")
    ds_path = er.DEFAULT_DATASETS.get(args.dataset, pathlib.Path(args.dataset))
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")
    is_aime = "aime" in ds_path.name.lower()

    rows = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
    if args.offset > 0:
        rows = rows[args.offset :]
    if args.limit > 0:
        rows = rows[: args.limit]

    k = int(args.k)
    if k < 1:
        raise ValueError("--k must be >= 1")

    model = er.detect_model_id(args.base_url) if args.model == "auto" else args.model
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.out_dir / "samples.jsonl"

    done: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume and res_path.exists():
        for line in res_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("error"):
                done[(str(rec["id"]), int(rec["sample_idx"]))] = rec

    mode = "a" if (args.resume and res_path.exists()) else "w"
    if mode == "w":
        done.clear()

    print(
        f"[eval_tts/math] dataset={ds_path.name} n={len(rows)} k={k} resume={len(done)} "
        f"model={model} re={args.reasoning_effort} max_tok={args.max_tokens} temp={args.temperature}",
        flush=True,
    )

    all_samples: dict[tuple[str, int], dict[str, Any]] = dict(done)
    with res_path.open(mode, encoding="utf-8") as fout:
        for i, row in enumerate(rows, 1):
            rid = str(row["id"])
            gold = str(row["answer"]).strip()
            prompt = row["problem"].strip() + (er.AIME_PROMPT_SUFFIX if is_aime else er.MATH_PROMPT_SUFFIX)
            for sidx in range(k):
                key = (rid, sidx)
                if key in done:
                    continue
                seed = int(args.seed_base) + sidx
                try:
                    r = _call_chat_with_seed(
                        args.base_url,
                        model,
                        prompt,
                        reasoning_effort=args.reasoning_effort,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        seed=seed,
                        timeout_s=args.timeout_s,
                    )
                    pred = er.extract_answer(r["content"], is_aime=is_aime)
                    if pred is None and r["reasoning"]:
                        pred = er.extract_answer(r["reasoning"], is_aime=is_aime)
                    ok = er.answers_equal(pred, gold, is_aime=is_aime)
                    tps = (r["completion_tokens"] / r["elapsed_s"]) if r["elapsed_s"] > 0 else 0.0
                    rec = {
                        "id": rid,
                        "sample_idx": sidx,
                        "seed": seed,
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
                except (urllib.error.URLError, TimeoutError, Exception) as exc:
                    rec = {
                        "id": rid,
                        "sample_idx": sidx,
                        "seed": seed,
                        "gold": gold,
                        "pred": None,
                        "correct": False,
                        "finish_reason": "error",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "elapsed_s": 0.0,
                        "tok_per_s": 0.0,
                        "content_tail": "",
                        "error": repr(exc)[:400],
                    }
                all_samples[key] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

            prob_s = [all_samples[(rid, j)] for j in range(k) if (rid, j) in all_samples]
            maj_pred, maj_cnt, _ = majority_vote_math(prob_s, is_aime=is_aime, answers_equal_fn=er.answers_equal)
            maj_ok = er.answers_equal(maj_pred, gold, is_aime=is_aime)
            ora_ok = any(s["correct"] for s in prob_s)
            toks = [s["completion_tokens"] for s in prob_s]
            print(
                f"[eval_tts/math] {i}/{len(rows)} {rid} maj={maj_ok}({maj_cnt}/{len(prob_s)},{maj_pred!r}) "
                f"ora={ora_ok} gold={gold!r} per={[s['correct'] for s in prob_s]} toks={toks}",
                flush=True,
            )

    # Aggregate per-problem results
    prob_results: list[dict[str, Any]] = []
    tot_samples = 0
    tot_ok_samples = 0
    tot_trunc_samples = 0
    tot_err_samples = 0
    tot_tokens = 0
    tot_elapsed = 0.0
    for row in rows:
        rid = str(row["id"])
        gold = str(row["answer"]).strip()
        prob_s = [all_samples[(rid, j)] for j in range(k) if (rid, j) in all_samples]
        if not prob_s:
            continue
        maj_pred, maj_cnt, chosen_idx = majority_vote_math(prob_s, is_aime=is_aime, answers_equal_fn=er.answers_equal)
        maj_ok = bool(er.answers_equal(maj_pred, gold, is_aime=is_aime))
        ora_ok = any(s["correct"] for s in prob_s)
        tot_samples += len(prob_s)
        tot_ok_samples += sum(1 for s in prob_s if s["correct"])
        tot_trunc_samples += sum(1 for s in prob_s if s["finish_reason"] == "length")
        tot_err_samples += sum(1 for s in prob_s if s["error"])
        tot_tokens += sum(s["completion_tokens"] for s in prob_s)
        tot_elapsed += sum(s["elapsed_s"] for s in prob_s)
        prob_results.append(
            {
                "id": rid,
                "gold": gold,
                "maj_pred": maj_pred,
                "maj_cluster_size": maj_cnt,
                "maj_chosen_idx": chosen_idx,
                "maj_correct": maj_ok,
                "oracle_correct": ora_ok,
                "sample_correct": [s["correct"] for s in prob_s],
                "sample_preds": [s["pred"] for s in prob_s],
                "sample_tokens": [s["completion_tokens"] for s in prob_s],
                "sample_finish": [s["finish_reason"] for s in prob_s],
            }
        )

    n = len(prob_results)
    n_maj = sum(1 for p in prob_results if p["maj_correct"])
    n_ora = sum(1 for p in prob_results if p["oracle_correct"])
    summary = {
        "mode": "math",
        "dataset": str(ds_path),
        "dataset_sha256": er.sha256_file(ds_path),
        "model": model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "k": k,
        "seed_base": args.seed_base,
        "count": n,
        "total_samples": tot_samples,
        "pass_at_1_mean": round(tot_ok_samples / tot_samples, 4) if tot_samples else 0.0,
        "maj_correct": n_maj,
        "maj_at_k": round(n_maj / n, 4) if n else 0.0,
        "oracle_correct": n_ora,
        "pass_at_k_oracle": round(n_ora / n, 4) if n else 0.0,
        "truncated_samples": tot_trunc_samples,
        "error_samples": tot_err_samples,
        "total_tokens": tot_tokens,
        "avg_tokens_per_sample": round(tot_tokens / tot_samples, 1) if tot_samples else 0.0,
        "avg_tokens_per_problem": round(tot_tokens / n, 1) if n else 0.0,
        "total_elapsed_s": round(tot_elapsed, 2),
        "eff_tok_per_s": round(tot_tokens / tot_elapsed, 2) if tot_elapsed > 0 else 0.0,
        "has_sympy": er.HAS_SYMPY,
    }
    (args.out_dir / "per_problem.json").write_text(json.dumps(prob_results, indent=2) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def run_lcb_rerank(args: argparse.Namespace) -> int:
    elcb = _load_sibling("eval_livecodebench")
    problems = elcb.load_jsonl(args.dataset)
    if args.limit > 0:
        problems = problems[: args.limit]
    sample_files = [pathlib.Path(p) for p in args.samples_files]
    if not sample_files:
        raise ValueError("--samples-files requires at least one file")
    raw_files = [pathlib.Path(p) for p in args.raw_files] if args.raw_files else []
    k = len(sample_files)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_docker = not args.no_docker

    # Load all K candidate solutions
    cand_solutions: list[dict[str, str]] = []
    for sf in sample_files:
        sols: dict[str, str] = {}
        for row in elcb.load_jsonl(str(sf)):
            sols[row["question_id"]] = row.get("solution") or ""
        cand_solutions.append(sols)

    # Optional token accounting from raw files
    cand_raw: list[dict[str, dict[str, Any]]] = []
    for rf in raw_files:
        rm: dict[str, dict[str, Any]] = {}
        if rf.exists():
            for row in elcb.load_jsonl(str(rf)):
                if row.get("question_id"):
                    rm[row["question_id"]] = row
        cand_raw.append(rm)

    # Build STRICTLY public-test-only problem copies (never pass private_test_cases!)
    public_only_problems = [
        {
            "question_id": p["question_id"],
            "fn_name": p.get("fn_name") or "",
            "public_test_cases": list(p.get("public_test_cases") or []),
            "private_test_cases": [],
        }
        for p in problems
    ]

    print(f"[eval_tts/lcb] grading {k} candidates on PUBLIC tests ONLY (docker={use_docker})...", flush=True)
    public_grades: list[dict[str, dict[str, Any]]] = []
    for sidx in range(k):
        gres = elcb.evaluate_samples(
            public_only_problems,
            cand_solutions[sidx],
            use_docker=use_docker,
            docker_image=args.docker_image,
            timeout_s=args.timeout_per_test,
            workers=args.workers,
        )
        public_grades.append({r["question_id"]: r for r in gres})

    # Optional synthetic inputs JSONL (strictly derived without private_test_cases)
    synth_by_qid: dict[str, list[str]] = {}
    if getattr(args, "synthetic_inputs_file", None):
        sf_path = pathlib.Path(args.synthetic_inputs_file)
        if sf_path.exists():
            for row in elcb.load_jsonl(str(sf_path)):
                if row.get("question_id") and isinstance(row.get("synthetic_inputs"), list):
                    synth_by_qid[str(row["question_id"])] = [str(x) for x in row["synthetic_inputs"] if str(x).strip()]

    tie_break = getattr(args, "tie_break", "first")

    # Identify top public-score group per problem (public tests ONLY!)
    prelim_by_qid: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    codet_tasks: list[dict[str, Any]] = []
    synth_inputs_used: dict[str, list[str]] = {}
    for prob in problems:
        qid = prob["question_id"]
        n_pub = len(prob.get("public_test_cases") or [])
        cands_pub = []
        for sidx in range(k):
            gr = public_grades[sidx].get(qid, {})
            psd, tot, all_ok = _public_counts_from_grade(gr, n_pub)
            cands_pub.append(
                {
                    "idx": sidx,
                    "solution": cand_solutions[sidx].get(qid, ""),
                    "passed_public": psd,
                    "total_public": tot,
                    "all_public_passed": all_ok,
                }
            )
        def _pub_key(c: dict[str, Any]) -> tuple[int, float, int]:
            tot = int(c.get("total_public") or 0)
            psd = int(c.get("passed_public") or 0)
            ratio = (psd / tot) if tot > 0 else 0.0
            has_sol = 1 if (c.get("solution") or "").strip() else 0
            all_ok = 1 if c.get("all_public_passed") else 0
            return (all_ok, ratio, has_sol)
        best_score = max(_pub_key(c) for c in cands_pub)
        tied = [c for c in cands_pub if _pub_key(c) == best_score and (c.get("solution") or "").strip()]
        prelim_by_qid[qid] = (cands_pub, tied)

        if tie_break == "consensus" and len(tied) >= 2:
            # Prefer LLM-generated synthetic inputs; supplement with deterministic mutators if sparse
            inputs = list(synth_by_qid.get(qid) or [])
            if len(inputs) < 6:
                pub_set = {str(tc.get("input") or "").strip() for tc in (prob.get("public_test_cases") or [])}
                seen = set(x.strip() for x in inputs) | pub_set
                for m_in in generate_deterministic_synthetic_inputs(prob, max_inputs=6):
                    if m_in.strip() not in seen:
                        inputs.append(m_in)
                        seen.add(m_in.strip())
            synth_inputs_used[qid] = inputs
            if inputs:
                fn_name = prob.get("fn_name") or ""
                for c in tied:
                    codet_tasks.append(
                        {
                            "key": f"{qid}::{c['idx']}",
                            "solution": c["solution"],
                            "fn_name": fn_name,
                            "inputs": inputs,
                        }
                    )

    codet_runs: dict[str, list[dict[str, Any]]] = {}
    if tie_break == "consensus" and codet_tasks:
        print(
            f"[eval_tts/lcb] running CodeT consensus on {len(codet_tasks)} tied candidate tasks "
            f"(docker={use_docker}, timeout={args.synth_timeout}s)...",
            flush=True,
        )
        codet_runs = run_candidates_on_inputs_docker(
            codet_tasks,
            use_docker=use_docker,
            docker_image=args.docker_image,
            timeout_s=args.synth_timeout,
            workers=args.workers,
        )

    # Select best candidate per problem using public tests (+ CodeT consensus for ties)
    selected_solutions: dict[str, str] = {}
    selection_log: list[dict[str, Any]] = []
    for prob in problems:
        qid = prob["question_id"]
        n_pub = len(prob.get("public_test_cases") or [])
        cands_pub, tied = prelim_by_qid[qid]
        consensus_details = None
        if tie_break == "consensus" and len(tied) >= 2 and synth_inputs_used.get(qid):
            runs_by_idx = {c["idx"]: codet_runs.get(f"{qid}::{c['idx']}", []) for c in tied}
            win_idx, consensus_details = select_best_consensus_candidate(
                tied,
                runs_by_idx,
                is_functional=bool((prob.get("fn_name") or "").strip()),
                compare_functional_fn=elcb.compare_functional_output,
                compare_stdin_fn=elcb.compare_stdin_output,
            )
            win = next(c for c in cands_pub if c["idx"] == win_idx)
        else:
            win_idx, win = select_best_public_candidate(cands_pub)
        selected_solutions[qid] = win["solution"]
        selection_log.append(
            {
                "question_id": qid,
                "selected_idx": win_idx,
                "n_public_tests": n_pub,
                "tie_break_mode": tie_break,
                "public_by_candidate": [
                    {
                        "idx": c["idx"],
                        "passed_public": c["passed_public"],
                        "total_public": c["total_public"],
                        "all_public_passed": c["all_public_passed"],
                        "non_empty": bool((c["solution"] or "").strip()),
                    }
                    for c in cands_pub
                ],
                "consensus_details": consensus_details,
            }
        )

    sel_path = args.out_dir / "selected_samples.jsonl"
    with sel_path.open("w", encoding="utf-8") as fs:
        for prob in problems:
            qid = prob["question_id"]
            fs.write(json.dumps({"question_id": qid, "solution": selected_solutions[qid]}) + "\n")

    print(f"[eval_tts/lcb] grading selected@{k} + all {k} raw candidates on FULL public+private tests...", flush=True)
    sel_full = {
        r["question_id"]: r
        for r in elcb.evaluate_samples(
            problems,
            selected_solutions,
            use_docker=use_docker,
            docker_image=args.docker_image,
            timeout_s=args.timeout_per_test,
            workers=args.workers,
        )
    }
    raw_full: list[dict[str, dict[str, Any]]] = []
    for sidx in range(k):
        gres = elcb.evaluate_samples(
            problems,
            cand_solutions[sidx],
            use_docker=use_docker,
            docker_image=args.docker_image,
            timeout_s=args.timeout_per_test,
            workers=args.workers,
        )
        raw_full.append({r["question_id"]: r for r in gres})

    n = len(problems)
    per_cand_passed = [
        sum(1 for p in problems if raw_full[sidx].get(p["question_id"], {}).get("passed"))
        for sidx in range(k)
    ]
    sel_passed = sum(1 for p in problems if sel_full.get(p["question_id"], {}).get("passed"))
    ora_passed = sum(
        1
        for p in problems
        if any(raw_full[sidx].get(p["question_id"], {}).get("passed") for sidx in range(k))
    )

    total_tokens = 0
    trunc_samples = 0
    for rm in cand_raw:
        for p in problems:
            rec = rm.get(p["question_id"]) or {}
            total_tokens += int(rec.get("completion_tokens") or 0)
            if rec.get("finish_reason") == "length":
                trunc_samples += 1

    for row in selection_log:
        qid = row["question_id"]
        row["selected_passed_full"] = bool(sel_full.get(qid, {}).get("passed"))
        row["candidate_passed_full"] = [bool(raw_full[sidx].get(qid, {}).get("passed")) for sidx in range(k)]

    summary = {
        "mode": "lcb-rerank",
        "tie_break_mode": tie_break,
        "synthetic_inputs_file": str(args.synthetic_inputs_file) if getattr(args, "synthetic_inputs_file", None) else None,
        "dataset": str(args.dataset),
        "k": k,
        "total": n,
        "docker": use_docker,
        "per_candidate_passed": per_cand_passed,
        "per_candidate_pass_at_1": [round(x / n, 4) if n else 0.0 for x in per_cand_passed],
        "pass_at_1_mean": round((sum(per_cand_passed) / (n * k)), 4) if (n and k) else 0.0,
        "selected_passed": sel_passed,
        "selected_at_k": round(sel_passed / n, 4) if n else 0.0,
        "oracle_passed": ora_passed,
        "pass_at_k_oracle": round(ora_passed / n, 4) if n else 0.0,
        "total_tokens": total_tokens if cand_raw else None,
        "avg_tokens_per_sample": round(total_tokens / (n * k), 1) if (cand_raw and n and k) else None,
        "truncated_samples": trunc_samples if cand_raw else None,
    }
    (args.out_dir / "rerank_details.json").write_text(json.dumps(selection_log, indent=2) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", dest="mode_flag", choices=["math", "lcb-rerank"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    # Math args
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=1001)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--resume", action="store_true")
    # LCB rerank args
    ap.add_argument("--samples-files", nargs="*", default=[])
    ap.add_argument("--raw-files", nargs="*", default=[])
    ap.add_argument("--tie-break", choices=["first", "consensus"], default="first")
    ap.add_argument("--synthetic-inputs-file", default="")
    ap.add_argument("--synth-timeout", type=float, default=3.0)
    ap.add_argument("--docker-image", default="muse-lcb-sandbox:py312")
    ap.add_argument("--timeout-per-test", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-docker", action="store_true")

    args = ap.parse_args()
    if args.mode_flag == "math":
        return run_math_tts(args)
    return run_lcb_rerank(args)


if __name__ == "__main__":
    raise SystemExit(main())
