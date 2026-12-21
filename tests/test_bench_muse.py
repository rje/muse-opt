"""Unit tests for scripts/bench_muse.py (SSE parsing, workload specs, dry-run JSON output)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_muse.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_muse", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_sse_delta():
    mod = _load_bench()
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n') == ("hello", False)
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{"reasoning_content":"step"}}]}\n') == ("step", False)
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{}}]}\n') == (None, False)
    assert mod.parse_sse_delta(b"data: [DONE]\n") == (None, True)
    assert mod.parse_sse_delta(b": keepalive\n") == (None, False)


def test_build_workloads_and_dry_run(tmp_path, monkeypatch, capsys):
    mod = _load_bench()
    wl = mod.build_workloads()
    names = [w["name"] for w in wl]
    assert names == ["short_cold", "med_code", "long_ctx_16k", "agent_multiturn"]

    out_json = tmp_path / "dry.json"
    monkeypatch.setattr(sys, "argv", ["bench_muse.py", "--dry-run", "--out", str(out_json)])
    rc = mod.main()
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["dry_run"] is True
    assert set(data["cases"].keys()) == set(names)
    assert '"step": 4' in capsys.readouterr().out
