"""T3: answer verifiers for the token-demand pipeline.

Public API:
    verify(dataset: str, gold: dict, text: str) -> tuple[bool, str | None]

`text` is a model's full response; the second tuple element is the extracted
answer (normalized number, latex, code, or normalized short answer) or None
when nothing could be extracted.

Code datasets (humaneval, livecodebench, mbppplus) are executed in a
subprocess (never in-process) with a fresh temp cwd, a timeout, and proxy
env vars stripped.
"""

from __future__ import annotations

import os
import re
import string
import subprocess
import sys
import tempfile

__all__ = ["verify"]

# ---------------------------------------------------------------------------
# gsm8k
# ---------------------------------------------------------------------------

_FINAL_ANSWER_RE = re.compile(r"final answer is\s*:?\s*\**\s*([$,.\-\d]+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
_INT_RE = re.compile(r"^-?\d+$")


def _normalize_number(s: str) -> str:
    """Strip $, commas, spaces; drop trailing sentence periods."""
    s = s.replace("$", "").replace(",", "").replace(" ", "").strip()
    return s.rstrip(".")


def _numbers_equal(gold: str, pred: str, tol: float = 1e-6) -> bool:
    if _INT_RE.match(gold) and _INT_RE.match(pred):
        return int(gold) == int(pred)
    try:
        return abs(float(gold) - float(pred)) <= tol
    except ValueError:
        return False


def _verify_gsm8k(gold: dict, text: str) -> tuple[bool, str | None]:
    gold_ans = _normalize_number(str(gold["answer"]))
    extracted: str | None = None
    for m in reversed(_FINAL_ANSWER_RE.findall(text)):
        norm = _normalize_number(m)
        if any(c.isdigit() for c in norm):
            extracted = norm
            break
    if extracted is None:
        nums = _NUMBER_RE.findall(text)
        if nums:
            extracted = _normalize_number(nums[-1])
    if extracted is None:
        return False, None
    return _numbers_equal(gold_ans, extracted), extracted


# ---------------------------------------------------------------------------
# math500
# ---------------------------------------------------------------------------

def _extract_last_boxed(text: str) -> str | None:
    """Content of the final \\boxed{...}, honoring balanced nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None  # unbalanced braces -> treat as no extraction


def _mv_parse_lenient(s: str):
    """math_verify.parse; retry with $...$ anchors if bare latex yields nothing."""
    from math_verify import parse as mv_parse

    parsed = mv_parse(s)
    if not parsed and "\\" in s:
        parsed = mv_parse(f"${s}$")
    return parsed


def _verify_math500(gold: dict, text: str) -> tuple[bool, str | None]:
    from math_verify import verify as mv_verify

    extracted: str | None = None
    pred_str: str | None = None
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        extracted = boxed
        pred_str = "\\boxed{" + boxed + "}"
    else:
        matches = list(re.finditer(r"final answer is\s*:?\s*", text, re.IGNORECASE))
        if matches:
            rest = text[matches[-1].end():]
            lines = rest.splitlines()
            tail = lines[0].strip() if lines else ""
            tail = tail.rstrip(".").strip()
            if tail:
                extracted = tail
                pred_str = tail
    if pred_str is None:
        return False, None
    try:
        gold_parsed = _mv_parse_lenient(str(gold["answer"]))
        pred_parsed = _mv_parse_lenient(pred_str)
        if not gold_parsed or not pred_parsed:
            return False, extracted
        return bool(mv_verify(gold_parsed, pred_parsed)), extracted
    except Exception:
        # sympy/antlr can throw on garbage latex
        return False, extracted


# ---------------------------------------------------------------------------
# code execution helpers (humaneval / livecodebench / mbppplus)
# ---------------------------------------------------------------------------

_PY_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_PROXY_VARS = {"http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy"}


def _extract_python_block(text: str) -> str | None:
    m = _PY_BLOCK_RE.search(text)
    return m.group(1) if m else None


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.lower() not in _PROXY_VARS}


def _run_script(
    script: str, timeout: float, stdin_data: str | None = None
) -> subprocess.CompletedProcess | None:
    """Run `script` with the current interpreter in a fresh temp cwd.

    Returns None on timeout. Never executes candidate code in-process.
    """
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        try:
            return subprocess.run(
                [sys.executable, path],
                cwd=td,
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_clean_env(),
            )
        except subprocess.TimeoutExpired:
            return None


def _verify_humaneval(gold: dict, text: str) -> tuple[bool, str | None]:
    code = _extract_python_block(text)
    extracted = code if code is not None else text
    script = extracted + "\n\n" + gold["test"] + f"\n\ncheck({gold['entry_point']})\n"
    proc = _run_script(script, timeout=10)
    return (proc is not None and proc.returncode == 0), extracted


def _verify_mbppplus(gold: dict, text: str) -> tuple[bool, str | None]:
    # evalplus-style: gold["test"] is self-contained assert code, no entry-point call.
    code = _extract_python_block(text)
    extracted = code if code is not None else text
    script = extracted + "\n\n" + gold["test"] + "\n"
    proc = _run_script(script, timeout=10)
    return (proc is not None and proc.returncode == 0), extracted


def _stdout_matches(got: str, expected: str) -> bool:
    if got.strip() == expected.strip():
        return True
    got_lines = [ln.rstrip() for ln in got.strip().splitlines()]
    exp_lines = [ln.rstrip() for ln in expected.strip().splitlines()]
    return got_lines == exp_lines


def _verify_livecodebench(gold: dict, text: str) -> tuple[bool, str | None]:
    code = _extract_python_block(text)
    if code is None:
        return False, None
    for test in gold["tests"]:
        proc = _run_script(code, timeout=6, stdin_data=test["input"])
        if proc is None or proc.returncode != 0:
            return False, code
        if not _stdout_matches(proc.stdout, test["output"]):
            return False, code
    return True, code


# ---------------------------------------------------------------------------
# nq_open
# ---------------------------------------------------------------------------

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _squad_normalize(s: str) -> str:
    """SQuAD-style: lowercase, strip punctuation, drop articles, collapse ws."""
    s = s.lower().translate(_PUNCT_TABLE)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def _verify_nq_open(gold: dict, text: str) -> tuple[bool, str | None]:
    stripped = text.strip()
    if not stripped:
        return False, None
    pred = _squad_normalize(stripped.splitlines()[0])
    if not pred:
        return False, None
    aliases = [_squad_normalize(str(a)) for a in gold["answers"]]
    return pred in aliases, pred  # exact match only; no substring credit


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

def _extract_answer_line(text: str) -> str | None:
    """Last 'Answer: X' line, else the last non-empty line's leading token."""
    matches = list(re.finditer(r"(?im)^\s*(?:final\s+)?answer\s*[:\-]\s*(.+?)\s*$",
                               text))
    if matches:
        return matches[-1].group(1).strip()
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else None


def _verify_mcq(gold: dict, text: str) -> tuple[bool, str | None]:
    """Multiple choice: the response must end with the correct option letter."""
    raw = _extract_answer_line(text)
    if raw is None:
        return False, None
    m = re.match(r"^\(?\*{0,2}([A-Z])\*{0,2}\)?(?:[.)\s:]|$)", raw.strip())
    pred = m.group(1) if m else None
    if pred is None:
        return False, None
    return pred == str(gold["answer"]).strip().upper(), pred


def _norm_bbh(s: str) -> str:
    s = s.strip().strip(".").strip()
    s = re.sub(r"^\(([A-Z])\)$", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _verify_bbh(gold: dict, text: str) -> tuple[bool, str | None]:
    raw = _extract_answer_line(text)
    if raw is None:
        return False, None
    pred = raw.strip()
    g = str(gold["answer"]).strip()
    ok = _norm_bbh(pred) == _norm_bbh(g)
    if not ok:
        # BBH targets are often "(A)" while models answer "A" or the option text
        m = re.match(r"^\(?([A-Z])\)?$", pred.strip())
        gm = re.match(r"^\(?([A-Z])\)?$", g)
        if m and gm:
            ok = m.group(1).upper() == gm.group(1).upper()
    return ok, pred


_VERIFIERS = {
    "gsm8k": _verify_gsm8k,
    "gsm_symbolic": _verify_gsm8k,
    "math500": _verify_math500,
    "aime": _verify_math500,
    "humaneval": _verify_humaneval,
    "livecodebench": _verify_livecodebench,
    "mbppplus": _verify_mbppplus,
    "nq_open": _verify_nq_open,
    "mmlu": _verify_mcq,
    "mmlu_pro": _verify_mcq,
    "arc_challenge": _verify_mcq,
    "hellaswag": _verify_mcq,
    "bbh": _verify_bbh,
}


def verify(dataset: str, gold: dict, text: str) -> tuple[bool, str | None]:
    """Verify a model response against gold for the given dataset."""
    try:
        fn = _VERIFIERS[dataset]
    except KeyError:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {sorted(_VERIFIERS)}"
        ) from None
    return fn(gold, text)
