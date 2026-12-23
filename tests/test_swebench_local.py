"""Offline unit tests for SWE-bench Verified slice freezer and mini-swe-agent runner."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_repo_stratified_deterministic():
    mod = _load("pull_swebench_slice")
    rows = []
    for repo, n in (("django/django", 100), ("sympy/sympy", 40), ("pallets/flask", 10)):
        for i in range(n):
            rows.append({"repo": repo, "instance_id": f"{repo.replace('/', '__')}-{i:03d}"})
    a = mod.select_repo_stratified(rows, limit=30, seed=42)
    b = mod.select_repo_stratified(rows, limit=30, seed=42)
    assert [r["instance_id"] for r in a] == [r["instance_id"] for r in b]
    assert len(a) == 30
    # First 3 interleaved instances should span distinct repos
    assert len({r["repo"] for r in a[:3]}) == 3


def test_miniswe_glimmer_local_yaml():
    cfg_path = ROOT / "configs" / "miniswe_glimmer_local.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["model_name"] == "openai/glimmer_1_5"
    assert cfg["model"]["cost_tracking"] == "ignore_errors"
    assert cfg["model"]["model_kwargs"]["api_base"].startswith("http://127.0.0.1:")
    assert cfg["model"]["model_kwargs"]["reasoning_effort"] == "xhigh"
    assert cfg["agent"]["cost_limit"] == 0.0


def test_run_swebench_local_helpers(tmp_path: pathlib.Path):
    mod = _load("run_swebench_local")
    merged = mod.deep_merge({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 99}, "c": 4})
    assert merged == {"a": {"x": 1, "y": 99}, "b": 3, "c": 4}

    cfg = mod.build_instance_config(
        {"agent": {}, "model": {"model_kwargs": {}}},
        instance_id="django__django-10914",
        base_url="http://127.0.0.1:8000/v1",
        model_name="openai/glimmer_1_5",
        reasoning_effort="xhigh",
        max_tokens=16384,
        step_limit=50,
        request_timeout=600,
    )
    assert cfg["model"]["model_kwargs"]["extra_body"]["session_id"] == "swe-django__django-10914"
    assert cfg["model"]["model_kwargs"]["reasoning_effort"] == "xhigh"
    assert cfg["agent"]["step_limit"] == 50

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"resolved_ids": ["a", "x"], "unresolved_ids": ["b"], "error_ids": ["c"]}))
    parsed = mod.parse_swebench_report(report, ["a", "b", "c"])
    assert parsed["resolved"] == 1
    assert parsed["resolve_rate"] == 0.3333
    assert parsed["resolved_ids"] == ["a"]
