"""Unit tests for the answer parser, the reward, the no-signal estimator and the paired test.
Run from the repository root: python -m pytest tests
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parse import extract_answer, gold_answer, is_correct, p_no_signal_unbiased  # noqa: E402
from eval_tools import math_equal, mcnemar  # noqa: E402


def test_extract_answer():
    assert extract_answer("so the total is \\boxed{1,234}.") == (1234.0, "boxed")
    assert extract_answer("answer \\boxed{\\$18.00}") == (18.0, "boxed")
    assert extract_answer("\\boxed{\\frac{3}{4}}")[0] == 0.75
    assert extract_answer("\\boxed{42 \\text{ apples}}")[0] == 42.0
    assert extract_answer("first \\boxed{3} then \\boxed{5}")[0] == 5.0
    assert extract_answer("no box, 12 then 7 left") == (7.0, "last_number")
    assert extract_answer("nothing here") == (None, "none")


def test_gold_and_correct():
    assert gold_answer("work\n#### 1,200") == 1200.0
    assert is_correct(72.0, 72.0) and not is_correct(None, 3.0) and not is_correct(71.0, 72.0)


def test_no_signal_estimator_is_unbiased():
    random.seed(0)
    K, G, n = 16, 8, 50_000
    for p in [0.1, 0.4, 0.8]:
        est = sum(p_no_signal_unbiased(sum(random.random() < p for _ in range(K)), K, G) for _ in range(n)) / n
        assert abs(est - (p**G + (1 - p) ** G)) < 0.01


def test_math_equal_and_mcnemar():
    assert math_equal("\\dfrac{3}{4}", "\\frac{3}{4}")
    assert math_equal("18", "18.0") and not math_equal("17", "18")
    r = mcnemar([1, 1, 0, 0, 1, 0], [1, 0, 1, 1, 1, 1])
    assert r["gained"] == 3 and r["lost"] == 1
