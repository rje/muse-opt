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


# Stratified 8-task canary selected from the 21 discriminating tasks in swebench_verified_30.jsonl:
#   2 fast sanity + 4 medium cross-repo discriminating + 2 hard/long stress tasks (~10-15 min vs 43-110 min).
CANARY_8_INSTANCE_IDS: tuple[str, ...] = (
    "django__django-11099",
    "pallets__flask-5014",
    "django__django-15732",
    "matplotlib__matplotlib-24637",
    "sympy__sympy-12481",
    "sphinx-doc__sphinx-9258",
    "pylint-dev__pylint-6528",
    "mwaskom__seaborn-3187",
)

# Shared Docker P2P eval flake verified across all 4 models in v3.2.0 (all produce exact gold patch & pass 6/6 F2P).
KNOWN_EVAL_FLAKES: dict[str, str] = {
    "psf__requests-1766": "All 4 models pass 6/6 FAIL_TO_PASS with exact gold patch; Docker PASS_TO_PASS flakes on test_mixed_case_scheme_acceptable.",
}


class LoopDetectedError(RuntimeError):
    """Raised when an agent repeats the same failing command consecutively."""


class InstanceTimeoutError(TimeoutError):
    """Raised when an instance exceeds its wall-clock budget."""


class LoopGuardEnv:
    """Thin proxy around a mini-swe-agent environment that aborts runaway command loops & timeouts."""

    def __init__(
        self,
        inner: Any,
        *,
        max_consecutive_repeats: int = 4,
        instance_timeout_s: float = 0.0,
        start_time: float | None = None,
    ) -> None:
        self._inner = inner
        self._max_repeats = max(0, int(max_consecutive_repeats))
        self._timeout_s = max(0.0, float(instance_timeout_s))
        self._t0 = time.time() if start_time is None else start_time
        self._last_sig: tuple[str, int] | None = None
        self._repeat_count = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def execute(self, command: Any, *args: Any, **kwargs: Any) -> Any:
        if self._timeout_s > 0 and (time.time() - self._t0) > self._timeout_s:
            raise InstanceTimeoutError(
                f"instance exceeded wall-clock timeout ({self._timeout_s:.0f}s)"
            )
        res = self._inner.execute(command, *args, **kwargs)
        if self._max_repeats > 0:
            cmd_str = command.get("command", str(command)) if isinstance(command, dict) else str(command)
            rc = int(res.get("returncode", -1)) if isinstance(res, dict) else -1
            sig = (cmd_str.strip(), rc)
            if sig == self._last_sig:
                self._repeat_count += 1
            else:
                self._last_sig = sig
                self._repeat_count = 1
            if self._repeat_count >= self._max_repeats:
                raise LoopDetectedError(
                    f"repeated identical command {self._repeat_count}x (rc={rc}): {cmd_str.strip()[:120]}"
                )
        return res


def select_instances(
    all_instances: list[dict[str, Any]],
    *,
    limit: int,
    canary: bool = False,
) -> list[dict[str, Any]]:
    if canary:
        wanted = set(CANARY_8_INSTANCE_IDS)
        by_id = {r["instance_id"]: r for r in all_instances if r.get("instance_id") in wanted}
        ordered = [by_id[i] for i in CANARY_8_INSTANCE_IDS if i in by_id]
        return ordered[:limit] if limit > 0 else ordered
    return all_instances[:limit]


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


def _docker_exec(
    env: Any,
    cmd_args: list[str],
    *,
    input_text: str | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    cfg = env.config
    docker_cmd = [cfg.executable, "exec"]
    if input_text is not None:
        docker_cmd.append("-i")
    docker_cmd.extend(["-w", cfg.cwd, env.container_id, *cmd_args])
    return subprocess.run(
        docker_cmd,
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def extract_container_git_diff(
    env: Any,
    base_commit: str | None = None,
    timeout: int = 30,
) -> str:
    """Extract `git diff <base_commit|HEAD>` directly from the task container."""
    refs: list[str] = []
    if base_commit and base_commit.strip():
        refs.append(base_commit.strip())
    if "HEAD" not in refs:
        refs.append("HEAD")

    container_id = getattr(env, "container_id", None)
    if container_id and hasattr(env, "config"):
        for ref in refs:
            res = _docker_exec(env, ["git", "diff", ref], timeout=timeout)
            if res.returncode == 0:
                return res.stdout or ""
        return ""

    if hasattr(env, "execute"):
        for ref in refs:
            out = env.execute({"command": f"git diff {ref}"})
            if isinstance(out, dict) and out.get("returncode") == 0:
                return str(out.get("output") or "")
    return ""


def check_patch_applies_in_container(
    env: Any,
    patch: str,
    timeout: int = 30,
) -> bool:
    """Return True only if `patch` starts as a unified git diff and applies cleanly (reverse or forward)."""
    if not patch or not patch.lstrip().startswith("diff --git ") or "@@ " not in patch:
        return False

    container_id = getattr(env, "container_id", None)
    if container_id and hasattr(env, "config"):
        rev = _docker_exec(
            env,
            ["git", "apply", "--reverse", "--check", "-"],
            input_text=patch,
            timeout=timeout,
        )
        if rev.returncode == 0:
            return True
        fwd = _docker_exec(
            env,
            ["git", "apply", "--check", "-"],
            input_text=patch,
            timeout=timeout,
        )
        return fwd.returncode == 0

    return False


def resolve_submission_patch(
    raw_patch: str,
    env: Any,
    base_commit: str | None,
    use_container_diff: bool,
) -> tuple[str, str]:
    """Validate agent submission against container state and repair/fallback with real `git diff`."""
    if not use_container_diff:
        return raw_patch, ("agent_submission" if raw_patch.strip() else "empty")

    container_diff = ""
    if env is not None:
        try:
            container_diff = extract_container_git_diff(env, base_commit)
        except Exception as exc:
            print(f"[swe] WARN container git diff failed: {exc!r}", flush=True)

    if raw_patch.strip():
        applies = False
        if env is not None:
            try:
                applies = check_patch_applies_in_container(env, raw_patch)
            except Exception as exc:
                print(f"[swe] WARN patch check failed: {exc!r}", flush=True)
        if applies:
            return raw_patch, "agent_submission"
        if container_diff.strip():
            return container_diff, "container_git_diff_repaired"
        return raw_patch, "agent_submission_unverified"

    if container_diff.strip():
        return container_diff, "container_git_diff_fallback"
    return "", "empty"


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
    ap.add_argument("--eval-workers", type=int, default=6)
    ap.add_argument("--run-id", default="muse_opt_c11")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip inference and run swebench.harness.run_evaluation on existing predictions.jsonl",
    )
    ap.add_argument(
        "--canary",
        action="store_true",
        help="Run the frozen 8-task stratified canary slice (~10-15 min) instead of the full 30-task sweep",
    )
    ap.add_argument(
        "--loop-abort-repeats",
        type=int,
        default=4,
        help="Abort an instance early after N identical consecutive (command, rc) executions (0 disables)",
    )
    ap.add_argument(
        "--instance-timeout",
        type=int,
        default=0,
        help="Optional hard wall-clock budget in seconds per instance (0 disables; e.g. 600 for fast tuning)",
    )
    ap.add_argument(
        "--no-container-diff",
        action="store_true",
        help="Disable direct container `git diff` verification/fallback before container teardown",
    )
    ap.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Allow running with step_limit/dataset/max_tokens diverging from sibling sweep runs",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    all_instances = load_jsonl(args.dataset)
    instances = select_instances(all_instances, limit=args.limit, canary=args.canary)
    dataset_sha = sha256_file(args.dataset) if os.path.isfile(args.dataset) else ""

    if not args.eval_only and not args.canary:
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
        f"[swe] CONFIG VALIDATED: model={args.model} count={len(instances)} canary={args.canary} "
        f"eval_only={args.eval_only} step_limit={args.step_limit} max_tokens={args.max_tokens} "
        f"re={args.reasoning_effort} T={args.temperature} top_p={args.top_p} top_k={args.top_k} "
        f"rep={args.repetition_penalty} pres={args.presence_penalty} loop_abort={args.loop_abort_repeats} "
        f"inst_timeout={args.instance_timeout}s eval_workers={args.eval_workers} dataset_sha={dataset_sha[:12]}",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajs"
    traj_dir.mkdir(parents=True, exist_ok=True)

    preds_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "instances_meta.jsonl"
    preds_by_id: dict[str, dict[str, Any]] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}

    if (args.resume or args.eval_only) and preds_path.is_file():
        for row in load_jsonl(preds_path):
            preds_by_id[row["instance_id"]] = row
        print(f"[swe] loaded {len(preds_by_id)} predictions from {preds_path}", flush=True)
    if (args.resume or args.eval_only) and meta_path.is_file():
        for row in load_jsonl(meta_path):
            meta_by_id[row["instance_id"]] = row

    t_all = time.time()
    if not args.eval_only:
        import yaml
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.config import builtin_config_dir
        from minisweagent.models import get_model
        from minisweagent.run.benchmarks.swebench import get_sb_environment

        official_yaml = builtin_config_dir / "benchmarks" / "swebench.yaml"
        base_cfg = yaml.safe_load(official_yaml.read_text(encoding="utf-8"))
        override_cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
        merged_cfg = deep_merge(base_cfg, override_cfg or {})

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
            raw_patch = ""
            patch_source = "empty"
            n_steps = 0
            err_str = ""
            agent = None
            env = None
            try:
                model = get_model(config=cfg["model"])
                env = get_sb_environment(cfg, inst)
                guarded_env = (
                    LoopGuardEnv(
                        env,
                        max_consecutive_repeats=args.loop_abort_repeats,
                        instance_timeout_s=args.instance_timeout,
                        start_time=t0,
                    )
                    if (args.loop_abort_repeats > 0 or args.instance_timeout > 0)
                    else env
                )
                agent = DefaultAgent(model, guarded_env, **cfg.get("agent", {}))
                info = agent.run(inst["problem_statement"])
                exit_status = str(info.get("exit_status") or "ok")
                patch = str(info.get("submission") or "")
                raw_patch = patch
                n_steps = int(getattr(model, "n_calls", 0) or 0)
            except Exception as exc:
                exit_status = type(exc).__name__
                err_str = repr(exc)[:400]
                print(f"[swe] {idx}/{len(instances)} ERROR {iid}: {err_str}", flush=True)
            finally:
                if env is not None:
                    patch, patch_source = resolve_submission_patch(
                        raw_patch,
                        env,
                        inst.get("base_commit"),
                        not args.no_container_diff,
                    )
                else:
                    patch_source = "agent_submission" if raw_patch.strip() else "empty"
                if agent is not None:
                    try:
                        agent.save(
                            traj_dir / f"{iid}.traj.json",
                            {
                                "info": {
                                    "exit_status": exit_status,
                                    "submission": patch,
                                    "raw_patch_chars": len(raw_patch),
                                    "patch_source": patch_source,
                                    "error": err_str,
                                },
                                "instance_id": iid,
                            },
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
                "raw_patch_chars": len(raw_patch),
                "patch_source": patch_source,
                "elapsed_s": elapsed,
                "error": err_str,
            }
            write_predictions_jsonl(preds_by_id, preds_path)
            with open(meta_path, "w", encoding="utf-8") as mf:
                for k in sorted(meta_by_id):
                    mf.write(json.dumps(meta_by_id[k]) + "\n")
            src_note = f" patch_source={patch_source}" if patch_source != "agent_submission" else ""
            print(
                f"[swe] {idx}/{len(instances)} DONE {iid} status={exit_status} steps={n_steps} "
                f"patch_chars={len(patch)}{src_note} t={elapsed:.1f}s",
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
    patch_source_counts: dict[str, int] = {}
    for m in metas:
        st = str(m.get("exit_status") or "unknown")
        exit_status_counts[st] = exit_status_counts.get(st, 0) + 1
        ps = str(m.get("patch_source") or "unknown")
        patch_source_counts[ps] = patch_source_counts.get(ps, 0) + 1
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
        "container_diff_enabled": not args.no_container_diff,
        "patch_source_counts": patch_source_counts,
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
