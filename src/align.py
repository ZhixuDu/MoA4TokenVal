"""Cross-tokenizer word-level alignment on a shared text (T9, spec §4-H2).

The two ladders tokenize the same verified text differently, so the H2
per-position join happens at word level. Words = non-whitespace runs (regex
``\\S+``) with leading/trailing ASCII punctuation (``string.punctuation``)
stripped; a run that is entirely punctuation keeps its original bounds. Each
token maps to the word span it overlaps most in characters (ties -> earlier
word; zero overlap, e.g. a pure-whitespace token, -> no word). Word demand =
max over its tokens (the censored sentinel exceeds every rung, so censoring
propagates automatically); word surprisal = sum of per-token surprisal
(value column already holds -logprob, so a plain sum).
"""
import re
import string

import pandas as pd

_NONWS_RUN = re.compile(r"\S+")
_PUNCT = set(string.punctuation)
_HOWS = ("max", "sum")


def word_spans(text):
    """Word spans of `text` as [(start, end), ...] in character offsets.

    Non-whitespace runs, each trimmed of leading/trailing punctuation; a run
    of only punctuation keeps its original bounds (the span is never dropped).
    Empty list only for empty/whitespace-only text.
    """
    spans = []
    for m in _NONWS_RUN.finditer(text):
        s, e = m.start(), m.end()
        ts, te = s, e
        while ts < te and text[ts] in _PUNCT:
            ts += 1
        while te > ts and text[te - 1] in _PUNCT:
            te -= 1
        spans.append((s, e) if ts == te else (ts, te))
    return spans


def token_to_word(char_s, char_e, spans):
    """Index of the word span with maximal character overlap with
    [char_s, char_e); ties -> earlier span; zero overlap everywhere -> None.
    """
    best_i = None
    best_ov = 0
    for i, (s, e) in enumerate(spans):
        ov = min(e, char_e) - max(s, char_s)
        if ov > best_ov:  # strict: first maximum (earlier word) wins ties
            best_i, best_ov = i, ov
    return best_i


def _word_index(df, spans):
    """Word index per row of `df` (columns char_s/char_e); None if unmapped."""
    return [
        token_to_word(s, e, spans)
        for s, e in zip(df["char_s"].tolist(), df["char_e"].tolist())
    ]


def aggregate_to_words(df, spans, value_col, how):
    """Aggregate token-level `value_col` to words.

    `df` needs columns char_s, char_e, `value_col`. `how` is "max" (demand)
    or "sum" (surprisal). Returns a Series named `value_col`, indexed by int
    word index ("word_idx"); tokens mapping to no word are dropped.
    """
    if how not in _HOWS:
        raise ValueError(f"how must be one of {_HOWS}, got {how!r}")
    sub = pd.DataFrame(
        {"word_idx": _word_index(df, spans), value_col: df[value_col].to_numpy()}
    )
    sub = sub[sub["word_idx"].notna()]
    out = sub.groupby("word_idx")[value_col].agg(how)
    out.index = out.index.astype(int)
    out.index.name = "word_idx"
    out.name = value_col
    return out


def join_ladders_on_words(df_a, df_b, text, cols_a, cols_b):
    """Word-indexed inner join of two ladders' aggregations on the same text.

    `cols_a` / `cols_b` map column name -> how ("max"/"sum") for each ladder's
    token frame (columns char_s, char_e, plus the value columns). Column names
    present in both maps get "_a"/"_b" suffixes; per-word token counts are
    attached as n_tok_a / n_tok_b. Only words with tokens in BOTH ladders
    survive (inner join).
    """
    spans = word_spans(text)
    collide = set(cols_a) & set(cols_b)

    def one_side(df, cols, suffix):
        parts = []
        for col, how in cols.items():
            agg = aggregate_to_words(df, spans, col, how)
            if col in collide:
                agg = agg.rename(f"{col}{suffix}")
            parts.append(agg)
        n_tok = (
            pd.Series(_word_index(df, spans), dtype="object")
            .value_counts()  # dropna=True: unmapped tokens not counted
            .sort_index()
        )
        n_tok.index = n_tok.index.astype(int)
        n_tok.index.name = "word_idx"
        parts.append(n_tok.rename(f"n_tok{suffix}"))
        return pd.concat(parts, axis=1, join="inner")

    side_a = one_side(df_a, cols_a, "_a")
    side_b = one_side(df_b, cols_b, "_b")
    return side_a.join(side_b, how="inner")
