import pytest
from transformers import AutoTokenizer

from src.tf_score import build_sequences, extract_positions


class FakeLp:
    def __init__(self, logprob, rank):
        self.logprob = logprob
        self.rank = rank


@pytest.fixture(scope="module")
def qwen_tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def test_build_sequences_boundary(qwen_tok):
    p_ids, a_ids, offs = build_sequences(qwen_tok, "What is 2+2?", "The answer is 4.")
    # prompt ids must end with the generation-prompt suffix, answer ids reconstruct text
    assert len(p_ids) > 5 and len(a_ids) >= 4
    text = "The answer is 4."
    rebuilt = "".join(text[s:e] for s, e in offs)
    assert rebuilt == text  # offsets tile the answer exactly (no specials injected)
    assert qwen_tok.decode(a_ids) == text


def test_build_sequences_no_special_in_answer(qwen_tok):
    _, a_ids, _ = build_sequences(qwen_tok, "hi", "plain text")
    assert qwen_tok.eos_token_id not in a_ids


def test_extract_positions_basic():
    # prompt_len=2, two answer tokens (ids 10, 11)
    pl = [None,
          {5: FakeLp(-0.1, 1)},
          {10: FakeLp(-0.5, 2), 7: FakeLp(-0.2, 1)},   # target 10 is rank 2
          {11: FakeLp(-0.01, 1), 9: FakeLp(-4.0, 2)}]  # target 11 is argmax
    rows = extract_positions(2, [10, 11], [(0, 3), (3, 7)], pl)
    assert len(rows) == 2
    tid, cs, ce, lp, rank, argmax_id, ent, top_ids, top_lps = rows[0]
    assert (tid, cs, ce, rank, argmax_id) == (10, 0, 3, 2, 7)
    assert rows[1][4] == 1 and rows[1][5] == 11  # rank-1 target: argmax == target


def test_extract_positions_skips_prompt():
    pl = [None, {5: FakeLp(-0.1, 1)}, {10: FakeLp(-0.5, 1)}]
    rows = extract_positions(2, [10], [(0, 1)], pl)
    assert len(rows) == 1 and rows[0][0] == 10
