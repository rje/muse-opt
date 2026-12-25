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


def test_codet_consensus_two_vs_one_beats_earliest_index():
    tts = _load("eval_tts_suite")
    tied = [{"idx": 0}, {"idx": 1}, {"idx": 2}]
    runs = {
        0: [{"ok": True, "output": 99, "elapsed_s": 0.01}, {"ok": True, "output": 100, "elapsed_s": 0.01}],
        1: [{"ok": True, "output": 42, "elapsed_s": 0.02}, {"ok": True, "output": 7, "elapsed_s": 0.02}],
        2: [{"ok": True, "output": 42, "elapsed_s": 0.01}, {"ok": True, "output": 7, "elapsed_s": 0.01}],
    }
    win_idx, details = tts.select_best_consensus_candidate(tied, runs, is_functional=True)
    # Both idx=1 and idx=2 get 2 votes (idx=0 gets 0); idx=2 is faster so wins the tie.
    assert win_idx == 2
    assert details["votes_by_idx"] == {"0": 0, "1": 2, "2": 2}
    assert details["n_disagreeing_inputs"] == 2


def test_codet_consensus_prefers_clean_runs_when_first_crashes():
    tts = _load("eval_tts_suite")
    tied = [{"idx": 0}, {"idx": 1}, {"idx": 2}]
    runs = {
        0: [{"ok": False, "output": None, "elapsed_s": 3.0}, {"ok": False, "output": None, "elapsed_s": 3.0}],
        1: [{"ok": True, "output": [1, 2], "elapsed_s": 0.03}, {"ok": True, "output": [3], "elapsed_s": 0.03}],
        2: [{"ok": True, "output": [1, 2], "elapsed_s": 0.04}, {"ok": True, "output": [3], "elapsed_s": 0.04}],
    }
    win_idx, details = tts.select_best_consensus_candidate(tied, runs, is_functional=True)
    assert win_idx == 1
    assert details["clean_ok_by_idx"] == {"0": 0, "1": 2, "2": 2}


def test_codet_consensus_stdin_whitespace_and_float_equivalence():
    tts = _load("eval_tts_suite")
    tied = [{"idx": 0}, {"idx": 1}, {"idx": 2}]
    runs = {
        0: [{"ok": True, "output": "5.0\n", "elapsed_s": 0.01}],
        1: [{"ok": True, "output": "3.0000001\n", "elapsed_s": 0.02}],
        2: [{"ok": True, "output": "  3.0  ", "elapsed_s": 0.02}],
    }
    win_idx, details = tts.select_best_consensus_candidate(tied, runs, is_functional=False)
    assert win_idx == 1
    assert details["votes_by_idx"] == {"0": 0, "1": 1, "2": 1}


def test_codet_consensus_all_agree_falls_back_to_earliest_same_speed():
    tts = _load("eval_tts_suite")
    tied = [{"idx": 0}, {"idx": 1}, {"idx": 2}]
    runs = {
        0: [{"ok": True, "output": "ok\n", "elapsed_s": 0.01}],
        1: [{"ok": True, "output": "ok\n", "elapsed_s": 0.01}],
        2: [{"ok": True, "output": "ok\n", "elapsed_s": 0.01}],
    }
    win_idx, details = tts.select_best_consensus_candidate(tied, runs, is_functional=False)
    assert win_idx == 0
    assert details["n_disagreeing_inputs"] == 0


def test_deterministic_mutator_never_reads_private_tests():
    tts = _load("eval_tts_suite")
    func_prob = {
        "question_id": "f1",
        "fn_name": "solve",
        "public_test_cases": [{"input": "[1, 2, 3]\n5", "output": "6"}],
        "private_test_cases": [{"input": "SECRET_PRIVATE", "output": "999"}],
    }
    muts = tts.generate_deterministic_synthetic_inputs(func_prob, max_inputs=5)
    assert muts
    assert all("SECRET_PRIVATE" not in m for m in muts)
    assert all(m.strip() != "[1, 2, 3]\n5" for m in muts)

    stdin_prob = {
        "question_id": "s1",
        "fn_name": "",
        "public_test_cases": [{"input": "3\n1 2 3\n", "output": "6\n"}],
        "private_test_cases": [{"input": "999\nSECRET\n", "output": "0\n"}],
    }
    smuts = tts.generate_deterministic_synthetic_inputs(stdin_prob, max_inputs=4)
    assert smuts
    assert all("SECRET" not in m for m in smuts)


def test_generate_lcb_synthetic_inputs_validation():
    gs = _load("generate_lcb_synthetic_inputs")
    prob = {
        "question_id": "f1",
        "fn_name": "foo",
        "question_content": "desc",
        "public_test_cases": [{"input": "[1, 2]\n3", "output": "1"}],
        "private_test_cases": [{"input": "[9, 9]\n9", "output": "9"}],
    }
    msgs = gs.build_input_gen_messages(prob, n_inputs=4)
    assert "private" not in msgs[1]["content"].lower()
    assert "[9, 9]" not in msgs[1]["content"]

    raw = gs._extract_json_list('Here:\n```json\n["[1, 2]\\n3", "[4, 5]\\n6", "[7]\\n", "[8, 9]\\n0"]\n```')
    assert raw is not None
    valid = gs.validate_synthetic_inputs(raw, prob, max_inputs=4)
    assert valid == ["[4, 5]\n6", "[8, 9]\n0"]
