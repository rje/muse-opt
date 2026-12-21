"""Unit tests for scripts/bench_code_edit_lookup.py."""

from __future__ import annotations

import importlib.util
import pathlib

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_code_edit_lookup.py"


def test_code_edit_prompt_well_formed():
    spec = importlib.util.spec_from_file_location("bench_code_edit_lookup", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert "class BatchScheduler:" in mod.SAMPLE_MODULE
    assert "def dispatch_all(" in mod.SAMPLE_MODULE
    assert "def snapshot(" in mod.SAMPLE_MODULE
    assert len(mod.EDIT_PROMPT) > 2500
