"""CPU-only unit tests for scripts/eval_humaneval.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_humaneval.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_humaneval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_extract_code_text_handles_none():
    mod = _load_mod()
    assert mod.extract_code_text({}) == ""
    assert mod.extract_code_text({"choices": [{"message": {"content": None, "reasoning_content": "..."}}]}) == ""
    assert mod.extract_code_text({"choices": [{"message": {"content": "   "}}]}) == ""
    assert mod.extract_code_text({"choices": [{"message": {"content": "def f(): return 1"}}]}) == "def f(): return 1"


def test_strip_markdown_fences():
    mod = _load_mod()
    assert mod.strip_markdown_fences("") == ""
    fenced = "Sure!\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert mod.strip_markdown_fences(fenced) == "def add(a, b):\n    return a + b"
    plain = "def sub(a, b):\n    return a - b"
    assert mod.strip_markdown_fences(plain) == plain


def test_parse_eval_results_subset_and_full(tmp_path):
    import json

    mod = _load_mod()
    results = {
        "eval": {
            "HumanEval/0": [{"base_status": "pass", "plus_status": "pass"}],
            "HumanEval/1": [{"base_status": "pass", "plus_status": "fail"}],
            "HumanEval/2": [{"base_status": "fail", "plus_status": "fail"}],
        }
    }
    p = tmp_path / "humaneval_samples_padded_eval_results.json"
    p.write_text(json.dumps(results), encoding="utf-8")

    sub = mod.parse_eval_results(str(p), task_ids=["HumanEval/0", "HumanEval/1"])
    assert sub == {
        "subset_total": 2,
        "subset_base_passed": 2,
        "subset_plus_passed": 1,
        "subset_base_pass_at_1": 1.0,
        "subset_plus_pass_at_1": 0.5,
    }
    full = mod.parse_eval_results(str(p), task_ids=None)
    assert full["total"] == 3
    assert full["base_passed"] == 2
    assert full["plus_passed"] == 1
