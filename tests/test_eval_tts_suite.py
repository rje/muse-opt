from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load(name: str):
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_math_majority_vote_aime_and_ties():
    tts = _load("eval_tts_suite")
    er = _load("eval_reasoning_suite")

    samples = [
        {"pred": "042", "finish_reason": "stop"},
        {"pred": "100", "finish_reason": "stop"},
        {"pred": "42", "finish_reason": "stop"},
    ]
    pred, cnt, idx = tts.majority_vote_math(samples, is_aime=True, answers_equal_fn=er.answers_equal)
    assert pred == "042"
    assert cnt == 2
    assert idx == 0

    # Prefer non-truncated answer on 1-1-1 tie
    tie_samples = [
        {"pred": "11", "finish_reason": "length"},
        {"pred": "22", "finish_reason": "stop"},
        {"pred": "33", "finish_reason": "stop"},
    ]
    pred, cnt, idx = tts.majority_vote_math(tie_samples, is_aime=True, answers_equal_fn=er.answers_equal)
    assert pred == "22"
    assert cnt == 1
    assert idx == 1

    # All missing/empty returns (None, 0, -1)
    assert tts.majority_vote_math([{"pred": None, "finish_reason": "length"}], is_aime=True, answers_equal_fn=er.answers_equal) == (None, 0, -1)


def test_math_majority_vote_sympy_equivalence():
    tts = _load("eval_tts_suite")
    er = _load("eval_reasoning_suite")
    if not er.HAS_SYMPY:
        return
    samples = [
        {"pred": r"\frac{1}{2}", "finish_reason": "stop"},
        {"pred": "0.5", "finish_reason": "stop"},
        {"pred": "1/3", "finish_reason": "stop"},
    ]
    pred, cnt, idx = tts.majority_vote_math(samples, is_aime=False, answers_equal_fn=er.answers_equal)
    assert er.answers_equal(pred, "1/2", is_aime=False)
    assert cnt == 2
    assert idx == 0


def test_lcb_select_best_public_candidate():
    tts = _load("eval_tts_suite")

    # Prefer full public pass over partial pass even if later index
    cands = [
        {"idx": 0, "solution": "print(1)", "passed_public": 1, "total_public": 2, "all_public_passed": False},
        {"idx": 1, "solution": "print(2)", "passed_public": 2, "total_public": 2, "all_public_passed": True},
        {"idx": 2, "solution": "print(3)", "passed_public": 2, "total_public": 2, "all_public_passed": True},
    ]
    win_idx, win = tts.select_best_public_candidate(cands)
    assert win_idx == 1
    assert win["solution"] == "print(2)"

    # When none pass all, pick highest ratio
    cands_partial = [
        {"idx": 0, "solution": "", "passed_public": 0, "total_public": 3, "all_public_passed": False},
        {"idx": 1, "solution": "pass", "passed_public": 1, "total_public": 3, "all_public_passed": False},
        {"idx": 2, "solution": "pass", "passed_public": 2, "total_public": 3, "all_public_passed": False},
    ]
    assert tts.select_best_public_candidate(cands_partial)[0] == 2

    # When all 0/N, pick first non-empty candidate
    cands_nonempty = [
        {"idx": 0, "solution": "", "passed_public": 0, "total_public": 2, "all_public_passed": False},
        {"idx": 1, "solution": "x = 1", "passed_public": 0, "total_public": 2, "all_public_passed": False},
        {"idx": 2, "solution": "x = 2", "passed_public": 0, "total_public": 2, "all_public_passed": False},
    ]
    assert tts.select_best_public_candidate(cands_nonempty)[0] == 1


def test_eval_livecodebench_supports_temperature_and_seed():
    elcb = _load("eval_livecodebench")
    import inspect
    sig = inspect.signature(elcb.generate_one)
    assert "temperature" in sig.parameters
    assert sig.parameters["temperature"].default == 0.0
    assert "seed" in sig.parameters
    assert sig.parameters["seed"].default is None
