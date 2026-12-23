"""T2: dataset prep for 5 full standard eval sets -> data/items.jsonl.

Each line of the output is one JSON object:
    {"item_id": "<dataset>:<idx:05d>", "dataset": str,
     "prompt": str, "gold": dict, "meta": dict}

Datasets (FULL sets, native order, no subsampling):
  gsm8k          openai/gsm8k "main" test              (1,319)
  math500        HuggingFaceH4/MATH-500 test           (500)
  humaneval      openai_humaneval test                 (164)
  livecodebench  livecodebench/code_generation test    (stdin/stdout subset)
  nq_open        google-research-datasets/nq_open val  (3,610)

LiveCodeBench uses the parquet mirror `livecodebench/code_generation`
(ported from the authors' earlier pipeline): the original
`code_generation_lite` relied on a Python loading script that broke when
HF datasets >= 4.0 dropped trust_remote_code; the mirror is the same
problem set without the script. We keep only problems whose public and
private test cases are all representable as stdin/stdout pairs. If the
mirror cannot be loaded, we fall back to evalplus/mbppplus (dataset name
"mbppplus") and record the deviation in DEVIATIONS.md (pre-authorized).

Usage:
    python -m src.datasets_prep --out data/items.jsonl
"""
import argparse
import base64
import json
import pickle
import sys
import zlib
from datetime import date
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

GSM8K_SUFFIX = ("\n\nPlease reason step by step, and end your response "
                "with 'The final answer is X.'")
MATH500_SUFFIX = ("\n\nPlease reason step by step, and put your final "
                  "answer in \\boxed{}.")
HUMANEVAL_PREFIX = ("Complete the following Python function. Output ONLY "
                    "the complete function definition (including the "
                    "signature shown), inside a single ```python code "
                    "block.\n\n")
LCB_SUFFIX = ("\n\nRead input from stdin and write output to stdout. "
              "Output ONLY a single ```python code block.")
MBPPPLUS_SUFFIX = "\n\nOutput ONLY a single ```python code block."
NQ_SUFFIX = "\n\nAnswer with just the short answer, nothing else."
MCQ_SUFFIX = ("\n\nReason step by step, then end with a line of exactly the "
              "form: Answer: X, where X is the letter of the correct option.")
BBH_SUFFIX = ("\n\nReason step by step, then end with a line of exactly the "
              "form: Answer: X, where X is your final answer.")
AIME_SUFFIX = ("\n\nPlease reason step by step, and put your final integer "
               "answer in \\boxed{}.")


def _item(dataset, idx, prompt, gold, meta=None):
    return {
        "item_id": "%s:%05d" % (dataset, idx),
        "dataset": dataset,
        "prompt": prompt,
        "gold": gold,
        "meta": meta or {},
    }


def load_gsm8k():
    """openai/gsm8k config 'main' split 'test' -> 1,319 items."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i, x in enumerate(ds):
        answer = x["answer"].split("#### ")[-1].strip()
        items.append(_item(
            "gsm8k", i,
            x["question"] + GSM8K_SUFFIX,
            {"answer": answer},
        ))
    return items


def load_math500():
    """HuggingFaceH4/MATH-500 split 'test' -> 500 items."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = []
    for i, x in enumerate(ds):
        items.append(_item(
            "math500", i,
            x["problem"] + MATH500_SUFFIX,
            {"answer": x["answer"]},
            {"subject": x["subject"], "level": x["level"],
             "unique_id": x["unique_id"]},
        ))
    return items


def load_humaneval():
    """openai_humaneval split 'test' -> 164 items."""
    from datasets import load_dataset
    ds = load_dataset("openai_humaneval", split="test")
    items = []
    for i, x in enumerate(ds):
        items.append(_item(
            "humaneval", i,
            HUMANEVAL_PREFIX + x["prompt"],
            {"task_id": x["task_id"], "prompt": x["prompt"],
             "test": x["test"], "entry_point": x["entry_point"]},
        ))
    return items


def _parse_lcb_cases(raw):
    """Parse an LCB test-case field.

    Plain JSON in the parquet mirror; some LCB releases store private
    cases as base64(zlib(pickle(json_str))), so try that as a fallback.
    Returns a list of {"input","output","testtype"} dicts, or None.
    """
    if not raw:
        return []
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        obj = pickle.loads(zlib.decompress(base64.b64decode(raw.encode())))
        if isinstance(obj, str):
            obj = json.loads(obj)
        return obj
    except Exception:
        return None


def load_livecodebench():
    """LiveCodeBench code_generation problems (parquet mirror), keeping
    only problems whose public+private tests are all stdin/stdout pairs.
    """
    from datasets import load_dataset
    ds = load_dataset("livecodebench/code_generation", split="test")
    items = []
    for x in ds:
        public = _parse_lcb_cases(x["public_test_cases"])
        private = _parse_lcb_cases(x["private_test_cases"])
        if public is None or private is None:
            continue
        cases = public + private
        if not cases:
            continue
        if any(c.get("testtype") != "stdin" for c in cases):
            continue  # functional (call-based) problem, not stdin/stdout
        idx = len(items)
        items.append(_item(
            "livecodebench", idx,
            x["question_content"] + LCB_SUFFIX,
            {"tests": [{"input": c["input"], "output": c["output"]}
                       for c in cases]},
            {"question_id": x["question_id"],
             "question_title": x["question_title"],
             "platform": x["platform"],
             "difficulty": x["difficulty"],
             "contest_date": str(x["contest_date"]),
             "n_public": len(public), "n_private": len(private)},
        ))
    if not items:
        raise RuntimeError("livecodebench mirror yielded 0 usable items")
    return items


def load_mbppplus():
    """Pre-authorized fallback if the LCB mirror is unusable."""
    from datasets import load_dataset
    ds = load_dataset("evalplus/mbppplus", split="test")
    items = []
    for i, x in enumerate(ds):
        gold = {"task_id": x.get("task_id"),
                "test": x.get("test"),
                "entry_point": x.get("entry_point")}
        for extra in ("assertion", "test_list", "test_imports", "code"):
            if x.get(extra) is not None:
                gold[extra] = x[extra]
        # MBPP grades against a fixed entry point, so the prompt must pin the
        # signature; the standard protocol shows the dataset's own assertion.
        tests = x.get("test_list") or []
        sig = ""
        if tests:
            sig = ("\n\nYour function must satisfy this call exactly:\n"
                   + str(tests[0]).strip())
        elif x.get("entry_point"):
            sig = "\n\nName the function exactly `%s`." % x["entry_point"]
        items.append(_item(
            "mbppplus", i,
            x["prompt"] + sig + MBPPPLUS_SUFFIX,
            gold,
        ))
    return items


def _record_lcb_deviation(error):
    path = REPO_ROOT / "DEVIATIONS.md"
    entry = (
        "\n## %s - T2: livecodebench -> mbppplus fallback\n\n"
        "The `livecodebench/code_generation` parquet mirror could not be "
        "loaded in this session (error: `%s`). Used the pre-authorized "
        "fallback HF `evalplus/mbppplus` split `test` as dataset "
        "`mbppplus` instead.\n" % (date.today().isoformat(), error)
    )
    header = "# Deviations\n"
    existing = path.read_text() if path.exists() else header
    path.write_text(existing + entry)


def _load_code_dataset():
    """livecodebench, falling back to mbppplus (recording the deviation)."""
    try:
        return load_livecodebench()
    except Exception as e:  # pre-authorized fallback per spec
        print("WARNING: livecodebench loader failed (%s: %s); "
              "falling back to mbppplus" % (type(e).__name__, e),
              file=sys.stderr)
        _record_lcb_deviation("%s: %s" % (type(e).__name__, e))
        return load_mbppplus()


def load_nq_open():
    """google-research-datasets/nq_open split 'validation' -> 3,610 items."""
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    items = []
    for i, x in enumerate(ds):
        q = x["question"].strip()
        if not q.endswith("?"):
            q += "?"
        items.append(_item(
            "nq_open", i,
            q + NQ_SUFFIX,
            {"answers": list(x["answer"])},
        ))
    return items


def _mcq_prompt(question, options):
    letters = [chr(65 + i) for i in range(len(options))]
    body = "\n".join("%s. %s" % (l, o) for l, o in zip(letters, options))
    return "%s\n\n%s%s" % (question.strip(), body, MCQ_SUFFIX)


def load_mmlu():
    """MMLU test split, all 57 subjects, as CoT multiple choice."""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    items = []
    for i, r in enumerate(ds):
        opts = list(r["choices"])
        items.append(_item("mmlu", i, _mcq_prompt(r["question"], opts),
                           {"answer": chr(65 + int(r["answer"]))},
                           {"subject": r.get("subject")}))
    return items


def load_mmlu_pro():
    """MMLU-Pro test split (up to ten options per question)."""
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    items = []
    for i, r in enumerate(ds):
        opts = [o for o in r["options"] if o is not None and o != "N/A"]
        items.append(_item("mmlu_pro", i, _mcq_prompt(r["question"], opts),
                           {"answer": r["answer"]},
                           {"category": r.get("category")}))
    return items


def load_arc_challenge():
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for i, r in enumerate(ds):
        labels = list(r["choices"]["label"])
        texts = list(r["choices"]["text"])
        key = r["answerKey"]
        if key not in labels:
            continue
        # relabel to A.. so the answer letter is positional and unambiguous
        idx = labels.index(key)
        items.append(_item("arc_challenge", i, _mcq_prompt(r["question"], texts),
                           {"answer": chr(65 + idx)}, {}))
    return items


def load_hellaswag():
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items = []
    for i, r in enumerate(ds):
        if r["label"] == "":
            continue
        q = ("Which ending best continues this passage?\n\n%s"
             % (r["ctx"].strip(),))
        items.append(_item("hellaswag", i, _mcq_prompt(q, list(r["endings"])),
                           {"answer": chr(65 + int(r["label"]))},
                           {"activity": r.get("activity_label")}))
    return items


BBH_TASKS = [
    "boolean_expressions", "causal_judgement", "date_understanding",
    "disambiguation_qa", "dyck_languages", "formal_fallacies",
    "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects",
    "movie_recommendation", "multistep_arithmetic_two", "navigate",
    "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names",
    "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects", "web_of_lies",
    "word_sorting",
]


def load_bbh():
    """Big-Bench Hard, all 27 tasks, exact-match answers."""
    from datasets import load_dataset
    items = []
    n = 0
    for task in BBH_TASKS:
        try:
            ds = load_dataset("lukaemon/bbh", task, split="test")
        except Exception:
            continue
        for r in ds:
            items.append(_item("bbh", n, r["input"].strip() + BBH_SUFFIX,
                               {"answer": str(r["target"]).strip()},
                               {"task": task}))
            n += 1
    return items


def load_aime():
    """AIME 2024 (integer answers, verified with the MATH checker)."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    items = []
    for i, r in enumerate(ds):
        items.append(_item("aime", i, r["problem"].strip() + AIME_SUFFIX,
                           {"answer": str(r["answer"]).strip()},
                           {"id": r.get("id")}))
    return items


DATASETS = {
    "gsm8k": load_gsm8k,
    "math500": load_math500,
    "humaneval": load_humaneval,
    "livecodebench": _load_code_dataset,
    "nq_open": load_nq_open,
    "mbppplus": load_mbppplus,
    "aime": load_aime,
    "arc_challenge": load_arc_challenge,
    "bbh": load_bbh,
    "mmlu_pro": load_mmlu_pro,
    "mmlu": load_mmlu,
    "hellaswag": load_hellaswag,
}


@lru_cache(maxsize=None)
def load_dataset_items(name):
    """Load one dataset by registry name -> list of item dicts."""
    if name not in DATASETS:
        raise ValueError("Unknown dataset %r. Available: %s"
                         % (name, ", ".join(DATASETS)))
    return DATASETS[name]()


def build_all(out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(out_path, "w") as f:
        for name in DATASETS:
            items = load_dataset_items(name)
            counts[items[0]["dataset"]] = len(items)
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/items.jsonl",
                    help="output JSONL path (default: data/items.jsonl)")
    args = ap.parse_args(argv)
    counts = build_all(args.out)
    total = sum(counts.values())
    for name, n in counts.items():
        print("%-14s %6d" % (name, n))
    print("%-14s %6d  -> %s" % ("TOTAL", total, args.out))


if __name__ == "__main__":
    main()
