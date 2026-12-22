"""Offline unit tests for scripts/bench_coding_agent.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_coding_agent.py"


def test_build_agent_turns_from_repo():
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_coding_agent as bca

    turns, source = bca.build_agent_turns(ROOT, initial_tokens=4000, n_turns=6, nonce="abc123")
    assert source == "repo"
    assert len(turns) == 6
    assert turns[0]["kind"] == "cold_load"
    assert "[agent-session:abc123]" in turns[0]["user"]
    assert turns[2]["kind"] == "code_edit"
    assert turns[4]["kind"] == "code_edit"
    assert len(turns[0]["user"]) > 10000


def test_build_agent_turns_fallback():
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_coding_agent as bca

    turns, source = bca.build_agent_turns("/nonexistent/repo/path", initial_tokens=2000, n_turns=4)
    assert source == "fallback"
    assert len(turns) == 4


def test_dry_run_and_compare_cli(tmp_path: Path):
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"
    cmp_md = tmp_path / "cmp.md"

    subprocess.check_call(
        [sys.executable, str(SCRIPT), "--dry-run", "--tag", "baseline", "--initial-tokens", "4000", "--out", str(base_json)]
    )
    data = json.loads(base_json.read_text())
    assert data["summary"]["n_turns"] == 6
    assert data["summary"]["overall_cache_hit_ratio"] > 0.7
    assert data["summary"]["turn1_cold_ttft_ms"] > data["summary"]["cached_turns_ttft_p50_ms"]

    cand = json.loads(base_json.read_text())
    cand["tag"] = "candidate"
    cand["summary"]["total_wall_s"] *= 0.75
    cand["summary"]["overall_decode_tok_s"] *= 1.3
    cand["summary"]["overall_ttit_ms"] *= 0.75
    cand_json.write_text(json.dumps(cand))

    out = subprocess.check_output(
        [sys.executable, str(SCRIPT), "--compare", str(base_json), str(cand_json), "--out", str(cmp_md)],
        text=True,
    )
    assert "End-to-End Coding-Agent Comparison" in out
    assert "baseline" in out and "candidate" in out
    assert cmp_md.exists()
    assert "faster" in cmp_md.read_text()
