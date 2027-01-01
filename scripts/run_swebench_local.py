#!/usr/bin/env python3
"""Run frozen SWE-bench Verified slices against a local muse-inference server via mini-swe-agent.

Key features:
  - Uses mini-swe-agent's official `benchmarks/swebench.yaml` prompts/tool format.
  - Injects persistent per-instance `extra_body={"session_id": f"swe-{instance_id}"}` so
    `MUSE_OPT_INPLACE_REWIND=1` hits across every turn of each multi-turn tool loop.
  - Supports `--limit N`, `--resume`, `--reasoning-effort`, and `--skip-eval`.
  - Grades generated patches using official `swebench.harness.run_evaluation` in Docker.

Usage:
  /mnt/data/muse-opt/venvs/swebench/bin/python scripts/run_swebench_local.py \
    --dataset /mnt/data/muse-opt/datasets/swebench_verified_30.jsonl \
    --config configs/miniswe_glimmer_local.yaml \
    --base-url http://127.0.0.1:8000/v1 \
    --out-dir /mnt/data/muse-opt/runs/local-5080/swebench_baseline_c11 \
    --limit 3 --reasoning-effort xhigh
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def build_instance_config(
    base_cfg: dict[str, Any],
    *,
    instance_id: str,
    base_url: str,
    model_name: str,
    reasoning_effort: str,
    max_tokens: int,
    step_limit: int,
    request_timeout: int,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    presence_penalty: float | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("agent", {})["step_limit"] = step_limit
    cfg["agent"]["cost_limit"] = 0.0
    m = cfg.setdefault("model", {})
    m["model_name"] = model_name
    m["cost_tracking"] = "ignore_errors"
    mk = m.setdefault("model_kwargs", {})
    mk["api_base"] = base_url.rstrip("/")
    mk["api_key"] = mk.get("api_key") or "local"
    mk["custom_llm_provider"] = "openai"
    if max_tokens > 0:
        mk["max_tokens"] = max_tokens
    else:
        mk.pop("max_tokens", None)
    mk["timeout"] = request_timeout
    mk["drop_params"] = True
    if temperature is not None:
        mk["temperature"] = temperature
    if top_p is not None:
        mk["top_p"] = top_p
    extra_body = dict(mk.get("extra_body") or {})
    if top_k is not None:
        extra_body["top_k"] = top_k
    if repetition_penalty is not None:
        extra_body["repetition_penalty"] = repetition_penalty
    if presence_penalty is not None:
        extra_body["presence_penalty"] = presence_penalty
    if reasoning_effort and reasoning_effort.lower() != "none":
        mk["reasoning_effort"] = reasoning_effort
    else:
        mk.pop("reasoning_effort", None)
    # Persist one session_id per instance so muse-opt C10 inplace_rewind hits turns 2..N.
    extra_body["session_id"] = f"swe-{instance_id}"
    mk["extra_body"] = extra_body
    return cfg


def write_predictions_jsonl(preds_by_id: dict[str, dict[str, Any]], path: pathlib.Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for iid in sorted(preds_by_id):
            f.write(json.dumps(preds_by_id[iid]) + "\n")


def delete_muse_session(base_url: str, session_id: str) -> None:
    """Best-effort cleanup of persistent muse-inference session after each instance."""
    import urllib.parse
    import urllib.request

    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    url = f"{root}/v1/sessions/{urllib.parse.quote(session_id)}"
    req = urllib.request.Request(url, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass


def parse_swebench_report(report_path: pathlib.Path, instance_ids: list[str]) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    resolved_ids = set(data.get("resolved_ids") or [])
    unresolved_ids = set(data.get("unresolved_ids") or [])
    error_ids = set(data.get("error_ids") or [])
    subset = set(instance_ids)
    resolved = sorted(subset & resolved_ids)
    unresolved = sorted(subset & unresolved_ids)
    errored = sorted(subset & error_ids)
    total = len(instance_ids)
    return {
        "total": total,
        "resolved": len(resolved),
        "resolve_rate": round(len(resolved) / total, 4) if total else 0.0,
        "resolved_ids": resolved,
        "unresolved_ids": unresolved,
        "error_ids": errored,
        "report_path": str(report_path),
    }


def validate_sweep_settings(
    args: argparse.Namespace,
    out_dir: pathlib.Path,
    instances: list[dict[str, Any]],
    dataset_sha: str,
) -> list[str]:
    """Refuse to run mismatched benchmark configs next to sibling sweep runs unless overridden."""
    errors: list[str] = []
    if len(instances) >= 20 and args.step_limit < 100:
        errors.append(
            f"step_limit={args.step_limit} is below 100 for a {len(instances)}-task sweep "
            "(pass --allow-mismatch to override intentionally)"
        )
    parent = out_dir.parent
    if parent.is_dir():
        for sp in sorted(parent.glob("*/swebench_summary.json")):
            if sp.parent.resolve() == out_dir.resolve():
                continue
            try:
                sib = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if sib.get("count") != len(instances):
                continue
            sib_name = sp.parent.name
            sib_sha = sib.get("dataset_sha256") or ""
            if dataset_sha and sib_sha and sib_sha != dataset_sha:
                errors.append(
                    f"dataset_sha256 mismatch vs sibling '{sib_name}' "
                    f"({dataset_sha[:12]} != {sib_sha[:12]})"
                )
            sib_step = int(sib.get("step_limit") or 0)
            if sib_step > args.step_limit:
                errors.append(
                    f"step_limit={args.step_limit} is lower than sibling '{sib_name}' (step_limit={sib_step})"
                )
            sib_max_tok = sib.get("max_tokens_per_turn")
            if args.max_tokens > 0 and sib_max_tok == 0:
                errors.append(
                    f"max_tokens={args.max_tokens} caps output while sibling '{sib_name}' ran uncapped (0)"
                )
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/mnt/data/muse-opt/datasets/swebench_verified_30.jsonl")
    ap.add_argument("--config", default="configs/miniswe_glimmer_local.yaml")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="openai/glimmer_1_5")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--reasoning-effort", default="xhigh", choices=["none", "low", "medium", "high", "xhigh"])
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Per-turn max_tokens cap; 0 omits max_tokens so server allows up to remaining context",
    )
    ap.add_argument("--step-limit", type=int, default=100)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=None, help="Override sampling temperature (None uses config)")
    ap.add_argument("--top-p", type=float, default=None, help="Override top_p")
    ap.add_argument("--top-k", type=int, default=None, help="Override top_k")
    ap.add_argument("--repetition-penalty", type=float, default=None, help="Override repetition_penalty via extra_body")
    ap.add_argument("--presence-penalty", type=float, default=None, help="Override presence_penalty via extra_body")
    ap.add_argument("--eval-workers", type=int, default=2)
    ap.add_argument("--run-id", default="muse_opt_c11")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Allow running with step_limit/dataset/max_tokens diverging from sibling sweep runs",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    instances = load_jsonl(args.dataset)[: args.limit]
    dataset_sha = sha256_file(args.dataset) if os.path.isfile(args.dataset) else ""

    guard_errors = validate_sweep_settings(args, out_dir, instances, dataset_sha)
    if guard_errors and not args.allow_mismatch:
        print("[swe] REFUSING TO LAUNCH — config validation failed:", file=sys.stderr, flush=True)
        for msg in guard_errors:
            print(f"  - {msg}", file=sys.stderr, flush=True)
        print("Pass --allow-mismatch only for intentional diagnostic runs.", file=sys.stderr, flush=True)
        return 2
    if guard_errors and args.allow_mismatch:
        print("[swe] WARN: --allow-mismatch overriding config checks:", flush=True)
        for msg in guard_errors:
            print(f"  - {msg}", flush=True)

    print(
        f"[swe] CONFIG VALIDATED: model={args.model} count={len(instances)} step_limit={args.step_limit} "
        f"max_tokens={args.max_tokens} re={args.reasoning_effort} T={args.temperature} top_p={args.top_p} "
        f"top_k={args.top_k} rep={args.repetition_penalty} pres={args.presence_penalty} "
        f"dataset_sha={dataset_sha[:12]}",
        flush=True,
    )

    import yaml
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import builtin_config_dir
    from minisweagent.models import get_model
    from minisweagent.run.benchmarks.swebench import get_sb_environment

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajs"
    traj_dir.mkdir(parents=True, exist_ok=True)

    official_yaml = builtin_config_dir / "benchmarks" / "swebench.yaml"
    base_cfg = yaml.safe_load(official_yaml.read_text(encoding="utf-8"))
    override_cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    merged_cfg = deep_merge(base_cfg, override_cfg or {})
    preds_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "instances_meta.jsonl"
    preds_by_id: dict[str, dict[str, Any]] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}

    if args.resume and preds_path.is_file():
        for row in load_jsonl(preds_path):
            preds_by_id[row["instance_id"]] = row
        print(f"[swe] resumed {len(preds_by_id)} predictions from {preds_path}", flush=True)
    if args.resume and meta_path.is_file():
        for row in load_jsonl(meta_path):
            meta_by_id[row["instance_id"]] = row

    t_all = time.time()
    for idx, inst in enumerate(instances, start=1):
        iid = inst["instance_id"]
        if iid in preds_by_id:
            print(f"[swe] {idx}/{len(instances)} SKIP {iid} (already done)", flush=True)
            continue

        cfg = build_instance_config(
            merged_cfg,
            instance_id=iid,
            base_url=args.base_url,
            model_name=args.model,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            step_limit=args.step_limit,
            request_timeout=args.request_timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
        )
        print(f"[swe] {idx}/{len(instances)} START {iid} (repo={inst.get('repo')}, re={args.reasoning_effort})", flush=True)
        t0 = time.time()
        exit_status = "unknown"
        patch = ""
        n_steps = 0
        err_str = ""
        agent = None
        env = None
        try:
            model = get_model(config=cfg["model"])
            env = get_sb_environment(cfg, inst)
            agent = DefaultAgent(model, env, **cfg.get("agent", {}))
            info = agent.run(inst["problem_statement"])
            exit_status = str(info.get("exit_status") or "ok")
            patch = str(info.get("submission") or "")
            n_steps = int(getattr(model, "n_calls", 0) or 0)
        except Exception as exc:
            exit_status = type(exc).__name__
            err_str = repr(exc)[:400]
            print(f"[swe] {idx}/{len(instances)} ERROR {iid}: {err_str}", flush=True)
        finally:
            if agent is not None:
                try:
                    agent.save(
                        traj_dir / f"{iid}.traj.json",
                        {"info": {"exit_status": exit_status, "submission": patch, "error": err_str}, "instance_id": iid},
                    )
                    if n_steps == 0:
                        n_steps = int(getattr(agent.model, "n_calls", 0) or 0)
                    if n_steps == 0:
                        n_steps = sum(
                            1
                            for m in (getattr(agent, "messages", None) or [])
                            if isinstance(m, dict) and m.get("role") == "assistant"
                        )
                except Exception as save_exc:
                    print(f"[swe] WARN failed to save traj for {iid}: {save_exc!r}", flush=True)
            if env is not None and hasattr(env, "cleanup"):
                try:
                    env.cleanup()
                except Exception:
                    pass
            delete_muse_session(args.base_url, f"swe-{iid}")

        elapsed = round(time.time() - t0, 2)
        preds_by_id[iid] = {
            "instance_id": iid,
            "model_name_or_path": args.model,
            "model_patch": patch,
        }
        meta_by_id[iid] = {
            "instance_id": iid,
            "repo": inst.get("repo"),
            "exit_status": exit_status,
            "n_steps": n_steps,
            "patch_chars": len(patch),
            "elapsed_s": elapsed,
            "error": err_str,
        }
        write_predictions_jsonl(preds_by_id, preds_path)
        with open(meta_path, "w", encoding="utf-8") as mf:
            for k in sorted(meta_by_id):
                mf.write(json.dumps(meta_by_id[k]) + "\n")
        print(
            f"[swe] {idx}/{len(instances)} DONE {iid} status={exit_status} steps={n_steps} "
            f"patch_chars={len(patch)} t={elapsed:.1f}s",
            flush=True,
        )

    instance_ids = [r["instance_id"] for r in instances]
    subset_preds = out_dir / f"predictions_{len(instances)}.jsonl"
    write_predictions_jsonl({i: preds_by_id[i] for i in instance_ids if i in preds_by_id}, subset_preds)

    eval_summary: dict[str, Any] = {}
    if not args.skip_eval:
        print(f"[swe] running official swebench.harness.run_evaluation on {len(instances)} instances...", flush=True)
        eval_cmd = [
            sys.executable, "-m", "swebench.harness.run_evaluation",
            "--dataset_name", "SWE-bench/SWE-bench_Verified",
            "--predictions_path", str(subset_preds),
            "--instance_ids", *instance_ids,
            "--max_workers", str(args.eval_workers),
            "--run_id", args.run_id,
            "--report_dir", str(out_dir),
        ]
        eval_log = out_dir / f"swebench_eval_{args.run_id}.log"
        proc = subprocess.run(eval_cmd, capture_output=True, text=True, cwd=str(out_dir))
        eval_log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        print(proc.stdout[-1500:] if proc.stdout else "", flush=True)
        if proc.returncode != 0:
            print(f"[swe] WARN: run_evaluation rc={proc.returncode} (see {eval_log})", flush=True)
        # Find generated report JSON in out_dir
        reports = sorted(out_dir.glob(f"*{args.run_id}*.json"))
        if reports:
            eval_summary = parse_swebench_report(reports[-1], instance_ids)
        else:
            eval_summary = {"eval_rc": proc.returncode, "report_missing": True, "log": str(eval_log)}

    metas = [meta_by_id[i] for i in instance_ids if i in meta_by_id]
    avg_steps = round(sum(m["n_steps"] for m in metas) / len(metas), 2) if metas else 0.0
    avg_wall = round(sum(m["elapsed_s"] for m in metas) / len(metas), 2) if metas else 0.0
    med_wall = round(statistics.median(m["elapsed_s"] for m in metas), 2) if metas else 0.0
    exit_status_counts: dict[str, int] = {}
    for m in metas:
        st = str(m.get("exit_status") or "unknown")
        exit_status_counts[st] = exit_status_counts.get(st, 0) + 1
    n_total = max(1, len(instances))
    limits_exceeded_count = exit_status_counts.get("LimitsExceeded", 0)
    format_error_count = exit_status_counts.get("RepeatedFormatError", 0)
    patch_error_count = len(eval_summary.get("error_ids") or [])
    health_warnings: list[str] = []
    if limits_exceeded_count / n_total > 0.20:
        health_warnings.append(
            f"LimitsExceeded={limits_exceeded_count}/{len(instances)} ({limits_exceeded_count / n_total:.0%} > 20%)"
        )
    if format_error_count / n_total > 0.10:
        health_warnings.append(
            f"RepeatedFormatError={format_error_count}/{len(instances)} ({format_error_count / n_total:.0%} > 10%)"
        )
    if patch_error_count / n_total > 0.10:
        health_warnings.append(
            f"PatchError={patch_error_count}/{len(instances)} ({patch_error_count / n_total:.0%} > 10%)"
        )
    summary = {
        "model": args.model,
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens_per_turn": args.max_tokens,
        "step_limit": args.step_limit,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "presence_penalty": args.presence_penalty,
        },
        "count": len(instances),
        "avg_steps": avg_steps,
        "avg_elapsed_s_per_instance": avg_wall,
        "median_elapsed_s_per_instance": med_wall,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "non_empty_patches": sum(1 for i in instance_ids if (preds_by_id.get(i) or {}).get("model_patch", "").strip()),
        "exit_status_counts": exit_status_counts,
        "limits_exceeded_count": limits_exceeded_count,
        "format_error_count": format_error_count,
        "patch_error_count": patch_error_count,
        "health_warnings": health_warnings,
        "eval": eval_summary,
    }
    summary_path = out_dir / "swebench_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for w in health_warnings:
        print(f"[swe] HEALTH WARN: {w}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
