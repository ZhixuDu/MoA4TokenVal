"""Tests for src/verifiers.py (T3).

Hand-built pass/fail cases per dataset. All subprocess tests use small
self-contained code strings; no GPU, no network.
"""

import time

import pytest

from src.verifiers import verify


# ---------------------------------------------------------------------------
# gsm8k
# ---------------------------------------------------------------------------

class TestGSM8K:
    def test_final_answer_with_trailing_period(self):
        ok, ext = verify("gsm8k", {"answer": "18"}, "Blah blah. The final answer is 18.")
        assert ok is True
        assert ext is not None

    def test_comma_thousands_handling(self):
        ok, ext = verify("gsm8k", {"answer": "1000"}, "So the final answer is 1,000.")
        assert ok is True

    def test_dollar_sign_stripped(self):
        ok, _ = verify("gsm8k", {"answer": "42"}, "The final answer is $42.")
        assert ok is True

    def test_last_occurrence_of_final_answer_wins(self):
        text = "The final answer is 5. Wait, I made a mistake. The final answer is 7."
        ok, _ = verify("gsm8k", {"answer": "7"}, text)
        assert ok is True
        ok, _ = verify("gsm8k", {"answer": "5"}, text)
        assert ok is False

    def test_fallback_last_number_in_text(self):
        ok, _ = verify("gsm8k", {"answer": "24"}, "First we get 12, then doubling gives 24")
        assert ok is True

    def test_float_tolerance(self):
        ok, _ = verify("gsm8k", {"answer": "3.5"}, "The final answer is 3.50")
        assert ok is True

    def test_negative_number(self):
        ok, _ = verify("gsm8k", {"answer": "-4"}, "The final answer is -4.")
        assert ok is True

    def test_wrong_answer_fails(self):
        ok, _ = verify("gsm8k", {"answer": "18"}, "The final answer is 17.")
        assert ok is False

    def test_no_number_at_all(self):
        ok, ext = verify("gsm8k", {"answer": "18"}, "I have no idea.")
        assert ok is False
        assert ext is None


# ---------------------------------------------------------------------------
# math500
# ---------------------------------------------------------------------------

class TestMath500:
    def test_boxed_fraction_equals_decimal_gold(self):
        ok, ext = verify(
            "math500",
            {"answer": "0.5"},
            r"Simplifying, we get $\boxed{\frac{1}{2}}$.",
        )
        assert ok is True
        assert ext is not None

    def test_nested_braces_boxed(self):
        # Balanced-brace extraction must capture the full nested content.
        ok, ext = verify(
            "math500",
            {"answer": r"\frac{\sqrt{2}}{2}"},
            r"Therefore the answer is $\boxed{\frac{\sqrt{2}}{2}}$.",
        )
        assert ok is True
        assert "\\sqrt{2}" in ext

    def test_last_boxed_is_used(self):
        text = r"Not \boxed{3}. Actually the result is \boxed{4}."
        ok, _ = verify("math500", {"answer": "4"}, text)
        assert ok is True

    def test_final_answer_tail_fallback(self):
        ok, _ = verify("math500", {"answer": "42"}, "The final answer is 42")
        assert ok is True

    def test_wrong_boxed_fails(self):
        ok, _ = verify("math500", {"answer": "3"}, r"\boxed{2}")
        assert ok is False

    def test_garbage_text_returns_false_not_raise(self):
        ok, ext = verify("math500", {"answer": "1"}, "utter nonsense with no answer")
        assert ok is False
        assert ext is None

    def test_malformed_latex_returns_false_not_raise(self):
        ok, _ = verify("math500", {"answer": "0.5"}, r"\boxed{\frac{1}{}")
        assert ok is False


# ---------------------------------------------------------------------------
# humaneval
# ---------------------------------------------------------------------------

HE_GOLD = {
    "task_id": "Toy/0",
    "prompt": "def add(a, b):\n",
    "test": (
        "def check(candidate):\n"
        "    assert candidate(1, 2) == 3\n"
        "    assert candidate(-1, 1) == 0\n"
        "    assert candidate(0, 0) == 0\n"
    ),
    "entry_point": "add",
}


class TestHumanEval:
    def test_correct_implementation_passes(self):
        text = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        ok, ext = verify("humaneval", HE_GOLD, text)
        assert ok is True
        assert "return a + b" in ext

    def test_incorrect_implementation_fails(self):
        text = "```python\ndef add(a, b):\n    return a - b\n```"
        ok, _ = verify("humaneval", HE_GOLD, text)
        assert ok is False

    def test_no_code_block_uses_raw_text(self):
        ok, _ = verify("humaneval", HE_GOLD, "def add(a, b):\n    return a + b\n")
        assert ok is True

    def test_infinite_loop_times_out_false_under_15s(self):
        text = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
        t0 = time.monotonic()
        ok, _ = verify("humaneval", HE_GOLD, text)
        elapsed = time.monotonic() - t0
        assert ok is False
        assert elapsed < 15


# ---------------------------------------------------------------------------
# livecodebench
# ---------------------------------------------------------------------------

LCB_GOLD = {
    "tests": [
        {"input": "1 2\n", "output": "3"},
        {"input": "10 20\n", "output": "30"},
        {"input": "-5 5\n", "output": "0"},
    ]
}

LCB_CODE_OK = (
    "```python\n"
    "a, b = map(int, input().split())\n"
    "print(a + b)\n"
    "```"
)

LCB_CODE_BAD = (
    "```python\n"
    "a, b = map(int, input().split())\n"
    "print(a * b)\n"
    "```"
)


class TestLiveCodeBench:
    def test_all_stdin_stdout_tests_pass(self):
        ok, ext = verify("livecodebench", LCB_GOLD, LCB_CODE_OK)
        assert ok is True
        assert "print(a + b)" in ext

    def test_any_wrong_output_fails(self):
        ok, _ = verify("livecodebench", LCB_GOLD, LCB_CODE_BAD)
        assert ok is False

    def test_trailing_whitespace_tolerated(self):
        gold = {"tests": [{"input": "2 2\n", "output": "4\n"}]}
        code = "```python\na, b = map(int, input().split())\nprint(a + b, '')\n```"
        # prints "4 " -> rstrip-per-line comparison should tolerate it
        ok, _ = verify("livecodebench", gold, code)
        assert ok is True

    def test_no_code_block_fails(self):
        ok, ext = verify("livecodebench", LCB_GOLD, "I cannot solve this.")
        assert ok is False
        assert ext is None


# ---------------------------------------------------------------------------
# mbppplus
# ---------------------------------------------------------------------------

MBPP_GOLD = {
    "test": (
        "assert double(2) == 4\n"
        "assert double(0) == 0\n"
        "assert double(-3) == -6\n"
    )
}


class TestMBPPPlus:
    def test_correct_implementation_passes(self):
        text = "```python\ndef double(x):\n    return 2 * x\n```"
        ok, _ = verify("mbppplus", MBPP_GOLD, text)
        assert ok is True

    def test_incorrect_implementation_fails(self):
        text = "```python\ndef double(x):\n    return x\n```"
        ok, _ = verify("mbppplus", MBPP_GOLD, text)
        assert ok is False


# ---------------------------------------------------------------------------
# nq_open
# ---------------------------------------------------------------------------

class TestNQOpen:
    def test_casing_normalized(self):
        ok, _ = verify("nq_open", {"answers": ["Barack Obama"]}, "barack obama")
        assert ok is True

    def test_article_removed(self):
        ok, _ = verify("nq_open", {"answers": ["Nile"]}, "The Nile")
        assert ok is True

    def test_punctuation_removed(self):
        ok, _ = verify("nq_open", {"answers": ["Barack Obama"]}, "Barack Obama.")
        assert ok is True

    def test_any_alias_matches(self):
        ok, _ = verify("nq_open", {"answers": ["Barack Obama", "Obama"]}, "obama")
        assert ok is True

    def test_first_line_only(self):
        text = "Barack Obama\nHe was the 44th president of the United States."
        ok, _ = verify("nq_open", {"answers": ["Barack Obama"]}, text)
        assert ok is True

    def test_substring_near_miss_fails(self):
        # "obama" is a substring of the answer line but EM must fail
        ok, _ = verify("nq_open", {"answers": ["Obama"]}, "Barack Obama Jr")
        assert ok is False

    def test_wrong_answer_fails(self):
        ok, _ = verify("nq_open", {"answers": ["Paris"]}, "London")
        assert ok is False

    def test_whitespace_collapsed(self):
        ok, _ = verify("nq_open", {"answers": ["New   York"]}, "new york")
        assert ok is True


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_unknown_dataset_raises(self):
        with pytest.raises(ValueError):
            verify("not_a_dataset", {}, "text")


def test_math500_final_answer_at_end_of_text():
    # regression: "final answer is" with nothing after it (match at EOT) must not crash
    gold = {"answer": "42"}
    ok, ext = verify("math500", gold, "Blah blah. The final answer is")
    assert ok is False and ext is None
