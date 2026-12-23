import pandas as pd
import pytest

from src.align import (
    aggregate_to_words,
    join_ladders_on_words,
    token_to_word,
    word_spans,
)


def _tok_df(rows, col="v"):
    """rows = [(char_s, char_e, value), ...] -> token frame."""
    return pd.DataFrame(rows, columns=["char_s", "char_e", col])


# ---------------------------------------------------------------- word_spans

def test_word_spans_empty_and_whitespace():
    assert word_spans("") == []
    assert word_spans("   \n\t  ") == []


def test_word_spans_basic_trailing_punct():
    text = "The cat."
    assert word_spans(text) == [(0, 3), (4, 7)]
    assert text[4:7] == "cat"


def test_word_spans_strips_both_ends():
    text = '"hello," she said'
    spans = word_spans(text)
    assert spans == [(1, 6), (9, 12), (13, 17)]
    assert text[1:6] == "hello"


def test_word_spans_all_punct_keeps_original_bounds():
    text = "wait -- no"
    spans = word_spans(text)
    assert spans == [(0, 4), (5, 7), (8, 10)]
    assert text[5:7] == "--"


def test_word_spans_unicode_accented():
    text = "café, naïve"
    spans = word_spans(text)
    assert spans == [(0, 4), (6, 11)]
    assert text[0:4] == "café"
    assert text[6:11] == "naïve"


def test_word_spans_cjk_runs():
    # CJK has no internal whitespace: each run is one span (spec: \S+ runs).
    text = "你好 世界。"
    spans = word_spans(text)
    assert spans[0] == (0, 2)
    # "世界。" — the ideographic full stop 。 is NOT in string.punctuation
    # (ASCII only), so it is kept.
    assert spans[1] == (3, 6)


def test_word_spans_hyphenated_word_is_one_span():
    text = "state-of-the-art design"
    spans = word_spans(text)
    assert spans == [(0, 16), (17, 23)]
    assert text[0:16] == "state-of-the-art"


def test_word_spans_leading_punct_stripped():
    text = "-flag (ok)"
    spans = word_spans(text)
    assert spans == [(1, 5), (7, 9)]
    assert text[1:5] == "flag"
    assert text[7:9] == "ok"


# ------------------------------------------------------------- token_to_word

SPANS_AB = [(0, 2), (3, 5)]  # text "ab cd"


def test_token_exact_match():
    assert token_to_word(0, 2, SPANS_AB) == 0
    assert token_to_word(3, 5, SPANS_AB) == 1


def test_token_partial_overlap():
    assert token_to_word(1, 2, SPANS_AB) == 0
    assert token_to_word(4, 5, SPANS_AB) == 1


def test_token_spanning_two_words_max_overlap_wins():
    # token (1,5): 1 char in word 0, 2 chars in word 1 -> word 1
    assert token_to_word(1, 5, SPANS_AB) == 1


def test_token_spanning_two_words_tie_goes_earlier():
    # token (1,4): 1 char in each word -> earlier word wins
    assert token_to_word(1, 4, SPANS_AB) == 0


def test_token_pure_whitespace_is_none():
    assert token_to_word(2, 3, SPANS_AB) is None


def test_token_empty_span_list_is_none():
    assert token_to_word(0, 3, []) is None


def test_token_zero_length_is_none():
    assert token_to_word(1, 1, SPANS_AB) is None


def test_all_punct_token_maps_to_punct_word():
    text = "a -- b"
    spans = word_spans(text)
    assert spans == [(0, 1), (2, 4), (5, 6)]
    assert token_to_word(2, 4, spans) == 1  # "--" token -> the "--" word


# --------------------------------------------------------- aggregate_to_words

def test_aggregate_max():
    spans = SPANS_AB
    df = _tok_df([(0, 1, 1.0), (1, 2, 3.0), (3, 5, 2.0)])
    out = aggregate_to_words(df, spans, "v", "max")
    assert out.to_dict() == {0: 3.0, 1: 2.0}


def test_aggregate_sum():
    spans = SPANS_AB
    df = _tok_df([(0, 1, 1.0), (1, 2, 3.0), (3, 5, 2.0)])
    out = aggregate_to_words(df, spans, "v", "sum")
    assert out.to_dict() == {0: 4.0, 1: 2.0}


def test_aggregate_drops_unmapped_tokens():
    # whitespace-only token maps to no word and must be dropped
    df = _tok_df([(0, 2, 1.0), (2, 3, 99.0), (3, 5, 2.0)])
    out = aggregate_to_words(df, SPANS_AB, "v", "max")
    assert out.to_dict() == {0: 1.0, 1: 2.0}


def test_aggregate_max_propagates_censor_sentinel():
    # censored demand sentinel > every rung, so max propagates censoring
    censored = 999.0
    df = _tok_df([(0, 1, 7.0), (1, 2, censored), (3, 5, 0.5)])
    out = aggregate_to_words(df, SPANS_AB, "v", "max")
    assert out[0] == censored
    assert out[1] == 0.5


def test_aggregate_invalid_how_raises():
    df = _tok_df([(0, 2, 1.0)])
    with pytest.raises(ValueError):
        aggregate_to_words(df, SPANS_AB, "v", "mean")


def test_aggregate_index_is_int_word_idx():
    df = _tok_df([(3, 5, 2.0)])
    out = aggregate_to_words(df, SPANS_AB, "v", "max")
    assert list(out.index) == [1]
    assert out.index.name == "word_idx"


# ----------------------------------------------------- join_ladders_on_words

def test_join_differing_tokenizations_same_word():
    # Ladder A splits "unhappiness" as [un][happiness];
    # ladder B as [unhap][piness]. Both must land on word 0.
    text = "unhappiness"
    df_a = _tok_df([(0, 2, 3.0), (2, 11, 7.0)], col="demand")
    df_b = _tok_df([(0, 5, 14.0), (5, 11, 1.5)], col="demand")
    out = join_ladders_on_words(
        df_a, df_b, text, {"demand": "max"}, {"demand": "max"}
    )
    assert list(out.index) == [0]
    row = out.loc[0]
    # colliding column names get _a/_b suffixes
    assert row["demand_a"] == 7.0
    assert row["demand_b"] == 14.0
    assert row["n_tok_a"] == 2
    assert row["n_tok_b"] == 2


def test_join_inner_drops_words_missing_from_one_ladder():
    text = "aa bb"
    df_a = _tok_df([(0, 2, 1.0), (3, 5, 2.0)], col="d")
    df_b = _tok_df([(0, 2, 5.0)], col="d")  # ladder B never touches word 1
    out = join_ladders_on_words(df_a, df_b, text, {"d": "max"}, {"d": "max"})
    assert list(out.index) == [0]


def test_join_distinct_col_names_kept_and_mixed_hows():
    text = "ab cd"
    df_a = pd.DataFrame(
        {"char_s": [0, 1, 3], "char_e": [1, 2, 5],
         "dem_q": [3.0, 7.0, 0.5], "surp_q": [0.1, 0.2, 0.3]}
    )
    df_b = pd.DataFrame(
        {"char_s": [0, 3, 4], "char_e": [2, 4, 5],
         "dem_o": [1.0, 13.0, 1.0]}
    )
    out = join_ladders_on_words(
        df_a, df_b, text,
        {"dem_q": "max", "surp_q": "sum"},
        {"dem_o": "max"},
    )
    assert set(out.columns) == {"dem_q", "surp_q", "n_tok_a", "dem_o", "n_tok_b"}
    assert out.loc[0, "dem_q"] == 7.0
    assert out.loc[0, "surp_q"] == pytest.approx(0.3)
    assert out.loc[1, "surp_q"] == pytest.approx(0.3)
    assert out.loc[1, "dem_o"] == 13.0
    assert out.loc[0, "n_tok_a"] == 2
    assert out.loc[1, "n_tok_b"] == 2


def test_join_token_across_words_counted_once():
    # a token straddling two words contributes to exactly one word's n_tok
    text = "ab cd"
    df_a = _tok_df([(0, 2, 1.0), (1, 5, 2.0)], col="d")  # 2nd token -> word 1
    df_b = _tok_df([(0, 2, 1.0), (3, 5, 1.0)], col="d")
    out = join_ladders_on_words(df_a, df_b, text, {"d": "max"}, {"d": "max"})
    assert out.loc[0, "n_tok_a"] == 1
    assert out.loc[1, "n_tok_a"] == 1
