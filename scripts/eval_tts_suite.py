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
import pathlib
import sys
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

    # Select best candidate per problem using public tests only
    selected_solutions: dict[str, str] = {}
    selection_log: list[dict[str, Any]] = []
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
        win_idx, win = select_best_public_candidate(cands_pub)
        selected_solutions[qid] = win["solution"]
        selection_log.append(
            {
                "question_id": qid,
                "selected_idx": win_idx,
                "n_public_tests": n_pub,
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
