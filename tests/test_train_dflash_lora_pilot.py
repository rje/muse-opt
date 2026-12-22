"""Offline CPU unit tests for Phase 6B DFlash-2 LoRA pilot trainer."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_dflash_lora_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_dflash_lora_pilot", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["train_dflash_lora_pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lora_linear_merge_exact():
    mod = _load()
    base = nn.Linear(32, 16, bias=False)
    lora = mod.LoRALinear(base, r=4, alpha=8.0)
    with torch.no_grad():
        lora.lora_b.normal_(0.0, 0.05)
    x = torch.randn(2, 5, 32)
    y_lora = lora(x)
    y_merged = nn.functional.linear(x, lora.merged_weight())
    assert torch.allclose(y_lora, y_merged, atol=1e-5, rtol=1e-4)


def test_dry_run_and_leakage_guard(tmp_path: pathlib.Path):
    mod = _load()
    res = mod.run_dry_run(tmp_path / "pilot")
    assert res["wrapped_linears"] == 15  # fc + 2 * 7 linears
    assert len(res["steps"]) == 3
    assert all(torch.isfinite(torch.tensor(s["loss"])) for s in res["steps"])
    assert (tmp_path / "pilot" / "lora_adapter.pt").is_file()
    assert (tmp_path / "pilot" / "merged_draft_bf16.pt").is_file()

    with pytest.raises(ValueError, match="leakage"):
        mod.check_no_leakage(["django/django", "foo/bar"], {"django/django"})
    assert mod.check_no_leakage(["foo/bar"], {"django/django"}) == []
