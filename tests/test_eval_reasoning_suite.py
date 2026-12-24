from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_eval_mod():
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "eval_reasoning_suite.py"
    spec = importlib.util.spec_from_file_location("eval_reasoning_suite", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_extract_nested_boxed():
    m = _load_eval_mod()
    txt = r"Intermediate \boxed{\frac{1}{2}} then final answer is \boxed{\frac{\sqrt{3}}{2}}."
    assert m.extract_all_boxed(txt) == [r"\frac{1}{2}", r"\frac{\sqrt{3}}{2}"]
    assert m.extract_answer(txt) == r"\frac{\sqrt{3}}{2}"


def test_aime_equality():
    m = _load_eval_mod()
    assert m.answers_equal("042", "42", is_aime=True)
    assert m.answers_equal(r"$007$", "7", is_aime=True)
    assert not m.answers_equal("43", "42", is_aime=True)
    assert not m.answers_equal("1000", "0", is_aime=True)
    assert m.extract_answer("Thus the final answer is 073.", is_aime=True) == "73"


def test_math_equality():
    m = _load_eval_mod()
    assert m.answers_equal(r"\dfrac{2}{4}", r"\frac{1}{2}") or m.HAS_SYMPY is False
    assert m.answers_equal(r"x = \frac{1}{2}", r"\frac{1}{2}")
    assert m.answers_equal("5", "x=5")
    assert m.answers_equal(r"\frac{270}{7}", r"\frac{270}7\text{ degrees}")
    assert m.answers_equal("5.4", r"5.4 \text{ cents}")
    assert m.answers_equal(r"1-\sqrt{19},1+\sqrt{19}", r"1 \pm \sqrt{19}")
    assert m.answers_equal(r"\begin{pmatrix} \frac{1}{5} \\ -\frac{18}{5} \end{pmatrix}", r"\begin{pmatrix} 1/5 \\ -18/5 \end{pmatrix}")
    assert m.answers_equal(r"1,024", "1024")
    assert m.answers_equal(r"30^\circ", "30")
    assert m.answers_equal(r"(1, 2)", "(1,2)")
    if m.HAS_SYMPY:
        assert m.answers_equal(r"\frac{\sqrt{12}}{2}", r"\sqrt{3}")
        assert m.answers_equal(r"\frac{2}{4}", r"0.5")
        assert not m.answers_equal(r"\sqrt{2}", r"\sqrt{3}")
