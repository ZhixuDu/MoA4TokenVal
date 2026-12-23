"""Tests for T2 dataset prep (src/datasets_prep.py).

Integration-ish: these hit the HF datasets cache (network only on a cold
cache). All dataset-loading tests are marked slow but must pass.
"""
import re

import pytest

from src.datasets_prep import DATASETS, load_dataset_items

pytestmark = pytest.mark.slow

ID_RE = re.compile(r"^([a-z0-9_]+):(\d{5})$")


@pytest.fixture(scope="module")
def gsm8k():
    return load_dataset_items("gsm8k")


@pytest.fixture(scope="module")
def math500():
    return load_dataset_items("math500")


@pytest.fixture(scope="module")
def humaneval():
    return load_dataset_items("humaneval")


@pytest.fixture(scope="module")
def code_ds():
    """livecodebench, or the pre-authorized mbppplus fallback."""
    return load_dataset_items("livecodebench")


@pytest.fixture(scope="module")
def nq_open():
    return load_dataset_items("nq_open")


# ---------------------------------------------------------------- counts

def test_gsm8k_count(gsm8k):
    assert len(gsm8k) == 1319


def test_math500_count(math500):
    assert len(math500) == 500


def test_humaneval_count(humaneval):
    assert len(humaneval) == 164


def test_code_ds_count(code_ds):
    assert len(code_ds) > 0


def test_nq_open_count(nq_open):
    assert len(nq_open) == 3610


# ---------------------------------------------------- schema / item_id

def _check_common(items, expected_name=None):
    names = {it["dataset"] for it in items}
    assert len(names) == 1
    name = names.pop()
    if expected_name is not None:
        assert name == expected_name
    for idx, it in enumerate(items):
        assert set(it) == {"item_id", "dataset", "prompt", "gold", "meta"}
        m = ID_RE.match(it["item_id"])
        assert m, f"bad item_id {it['item_id']!r}"
        assert m.group(1) == name
        assert int(m.group(2)) == idx, "item_id index must follow native order"
        assert isinstance(it["prompt"], str) and it["prompt"].strip()
        assert isinstance(it["gold"], dict)
        assert isinstance(it["meta"], dict)


def test_gsm8k_schema(gsm8k):
    _check_common(gsm8k, "gsm8k")


def test_math500_schema(math500):
    _check_common(math500, "math500")


def test_humaneval_schema(humaneval):
    _check_common(humaneval, "humaneval")


def test_code_ds_schema(code_ds):
    assert code_ds[0]["dataset"] in ("livecodebench", "mbppplus")
    _check_common(code_ds)


def test_nq_open_schema(nq_open):
    _check_common(nq_open, "nq_open")


# ------------------------------------------------------ prompt suffixes

def test_gsm8k_prompt_suffix(gsm8k):
    suffix = ("\n\nPlease reason step by step, and end your response with "
              "'The final answer is X.'")
    assert all(it["prompt"].endswith(suffix) for it in gsm8k)


def test_math500_prompt_suffix(math500):
    suffix = ("\n\nPlease reason step by step, and put your final answer "
              "in \\boxed{}.")
    assert all(it["prompt"].endswith(suffix) for it in math500)


def test_humaneval_prompt_prefix(humaneval):
    prefix = ("Complete the following Python function. Output ONLY the "
              "complete function definition (including the signature shown), "
              "inside a single ```python code block.\n\n")
    assert all(it["prompt"].startswith(prefix) for it in humaneval)


def test_code_ds_prompt_suffix(code_ds):
    name = code_ds[0]["dataset"]
    if name == "livecodebench":
        suffix = ("\n\nRead input from stdin and write output to stdout. "
                  "Output ONLY a single ```python code block.")
    else:  # mbppplus fallback
        suffix = "\n\nOutput ONLY a single ```python code block."
    assert all(it["prompt"].endswith(suffix) for it in code_ds)


def test_nq_open_prompt_shape(nq_open):
    suffix = "\n\nAnswer with just the short answer, nothing else."
    for it in nq_open:
        assert it["prompt"].endswith(suffix)
        question = it["prompt"][: -len(suffix)]
        assert question.endswith("?"), f"question missing '?': {question!r}"


# ------------------------------------------------------- gold schemas

def test_gsm8k_gold(gsm8k):
    for it in gsm8k:
        assert set(it["gold"]) == {"answer"}
        assert isinstance(it["gold"]["answer"], str) and it["gold"]["answer"]
    # known first item: Janet's ducks -> 18
    assert gsm8k[0]["gold"]["answer"] == "18"
    assert gsm8k[0]["item_id"] == "gsm8k:00000"


def test_math500_gold(math500):
    for it in math500:
        assert set(it["gold"]) == {"answer"}
        assert isinstance(it["gold"]["answer"], str)
    # known first item: polar coordinates of (0,3)
    assert math500[0]["gold"]["answer"] == "\\left( 3, \\frac{\\pi}{2} \\right)"


def test_humaneval_gold(humaneval):
    for it in humaneval:
        gold = it["gold"]
        assert set(gold) == {"task_id", "prompt", "test", "entry_point"}
        assert all(isinstance(gold[k], str) and gold[k] for k in gold)
        # prompt in gold is the ORIGINAL ds prompt (no instruction prefix)
        assert not gold["prompt"].startswith("Complete the following")
        assert it["prompt"].endswith(gold["prompt"])
    assert humaneval[0]["gold"]["task_id"] == "HumanEval/0"
    assert humaneval[0]["gold"]["entry_point"] == "has_close_elements"


def test_code_ds_gold(code_ds):
    name = code_ds[0]["dataset"]
    if name == "livecodebench":
        for it in code_ds:
            tests = it["gold"]["tests"]
            assert isinstance(tests, list) and tests
            for t in tests:
                assert set(t) == {"input", "output"}
                assert isinstance(t["input"], str)
                assert isinstance(t["output"], str)
    else:  # mbppplus fallback
        for it in code_ds:
            assert "task_id" in it["gold"]
            assert "test" in it["gold"]


def test_nq_open_gold(nq_open):
    for it in nq_open:
        assert set(it["gold"]) == {"answers"}
        answers = it["gold"]["answers"]
        assert isinstance(answers, list) and answers
        assert all(isinstance(a, str) for a in answers)
    # known first item
    assert "December 1972" in nq_open[0]["gold"]["answers"]


# ----------------------------------------------------------- registry

def test_registry_names():
    assert list(DATASETS) == ["gsm8k", "math500", "humaneval", "livecodebench",
                              "nq_open", "mbppplus", "aime", "arc_challenge",
                              "bbh", "mmlu_pro", "mmlu", "hellaswag"]


def test_unknown_dataset_raises():
    with pytest.raises((KeyError, ValueError)):
        load_dataset_items("no_such_dataset")
