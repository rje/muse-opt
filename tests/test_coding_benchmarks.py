"""Offline unit tests for pull_coding_benchmarks.py and eval_livecodebench.py."""

from __future__ import annotations

import base64
import importlib.util
import json
import pathlib
import pickle
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decode_private_test_cases_variants():
    pull = _load_script("pull_coding_benchmarks")
    sample = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]

    # 1. Plain JSON string
    assert pull.decode_private_test_cases(json.dumps(sample)) == sample
    # 2. base64(zlib(pickle(json_str)))
    b_str = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(sample)))).decode("utf-8")
    assert pull.decode_private_test_cases(b_str) == sample
    # 3. base64(zlib(pickle(list[dict])))
    b_list = base64.b64encode(zlib.compress(pickle.dumps(sample))).decode("utf-8")
    assert pull.decode_private_test_cases(b_list) == sample


def test_select_stratified_slice_deterministic():
    pull = _load_script("pull_coding_benchmarks")
    rows = []
    for diff, n in (("easy", 50), ("medium", 60), ("hard", 40)):
        for i in range(n):
            rows.append({"question_id": f"{diff}_{i:03d}", "difficulty": diff})
    s1 = pull.select_stratified_slice(rows, targets={"easy": 30, "medium": 40, "hard": 30}, seed=42)
    s2 = pull.select_stratified_slice(rows, targets={"easy": 30, "medium": 40, "hard": 30}, seed=42)
    assert [r["question_id"] for r in s1] == [r["question_id"] for r in s2]
    assert len(s1) == 100
    assert sum(1 for r in s1 if r["difficulty"] == "easy") == 30
    assert sum(1 for r in s1 if r["difficulty"] == "medium") == 40
    assert sum(1 for r in s1 if r["difficulty"] == "hard") == 30


def test_extract_code_block():
    lcb = _load_script("eval_livecodebench")
    assert lcb.extract_code_block(None) == ""
    assert lcb.extract_code_block("") == ""
    assert lcb.extract_code_block("no code here at all") == ""
    assert lcb.extract_code_block("```python\ndef f(): return 1\n```") == "def f(): return 1"
    multi = "draft:\n```python\nprint(0)\n```\nfinal:\n```python\nprint(42)\n```"
    assert lcb.extract_code_block(multi) == "print(42)"
    assert lcb.extract_code_block("def solve(x):\n    return x + 1") == "def solve(x):\n    return x + 1"


def test_compare_helpers():
    lcb = _load_script("eval_livecodebench")
    assert lcb.compare_stdin_output("3\n", "3")
    assert lcb.compare_stdin_output("1  2\n3", "1 2 3")
    assert lcb.compare_stdin_output("3.1415926", "3.14159")
    assert not lcb.compare_stdin_output("4", "3")

    assert lcb.compare_functional_output((1, 2.000001), [1, 2.0])
    assert lcb.compare_functional_output(True, True)
    assert not lcb.compare_functional_output(True, 1)
    assert not lcb.compare_functional_output([1, 2], [1, 3])


def test_evaluate_samples_local_stdin_functional_timeout():
    lcb = _load_script("eval_livecodebench")
    problems = [
        {
            "question_id": "stdin_ok",
            "fn_name": "",
            "public_test_cases": [{"input": "2 5\n", "output": "7\n"}],
            "private_test_cases": [{"input": "10 -3\n", "output": "7\n"}],
        },
        {
            "question_id": "stdin_fail",
            "fn_name": "",
            "public_test_cases": [{"input": "2 5\n", "output": "7\n"}],
            "private_test_cases": [],
        },
        {
            "question_id": "func_ok",
            "fn_name": "add",
            "public_test_cases": [{"input": "2\n3", "output": "5"}],
            "private_test_cases": [{"input": "-1\n4", "output": "3"}],
        },
        {
            "question_id": "timeout_case",
            "fn_name": "",
            "public_test_cases": [{"input": "", "output": "x"}],
            "private_test_cases": [],
        },
    ]
    sols = {
        "stdin_ok": "a, b = map(int, input().split())\nprint(a + b)\n",
        "stdin_fail": "print(999)\n",
        "func_ok": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n",
        "timeout_case": "import time\ntime.sleep(5)\n",
    }
    res = lcb.evaluate_samples(problems, sols, use_docker=False, timeout_s=0.5, workers=2)
    by_q = {r["question_id"]: r for r in res}
    assert by_q["stdin_ok"]["passed"] is True
    assert by_q["stdin_fail"]["passed"] is False
    assert "wrong_answer" in by_q["stdin_fail"]["reason"]
    assert by_q["func_ok"]["passed"] is True
    assert by_q["timeout_case"]["passed"] is False
    assert "timeout" in by_q["timeout_case"]["reason"]
