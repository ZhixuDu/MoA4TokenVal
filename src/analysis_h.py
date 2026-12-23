"""H1/H2/H5 pre-registered analyses (spec §4). Orchestration only.

Consumes interfaces from other pipeline modules:
- src.demand: demand_rung(df, ladder, criterion), demand_logflops(rungs, ladder),
  is_censored(rungs, ladder)  [T8; imported lazily inside h1_gini]
- src.align: word_spans, aggregate_to_words, join_ladders_on_words  [T9; builds the
  word-level H2 table upstream of h2_distinct_axis]

Statistical machinery lives in src.stats; nothing here re-implements it.
"""
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.stats import gini, item_bootstrap, partial_spearman_ci

try:  # T9 interfaces (word-level join for H2); tolerate the module not being merged yet
    from src.align import (  # noqa: F401
        aggregate_to_words,
        join_ladders_on_words,
        word_spans,
    )
except ImportError:  # pragma: no cover
    word_spans = aggregate_to_words = join_ladders_on_words = None

H2_CONTROLS = ("s_gen", "s_cross", "log_pos")


def _ladder_params(ladder) -> np.ndarray:
    """Rung parameter counts in billions, cheap -> expensive.

    `ladder` is either a ladder key ("qwen"/"olmo", resolved via
    src.build_cache.LADDER_RUNGS — lazy import) or a bare sequence of params in B.
    """
    if isinstance(ladder, str):
        from src.build_cache import LADDER_RUNGS  # T7, lazy by design

        return np.array([p for _, p in LADDER_RUNGS[ladder]], dtype=float)
    return np.asarray(ladder, dtype=float)


def h1_gini(
    cache_df: pd.DataFrame,
    ladder,
    criterion: str = "argmax",
    rungs: Optional[pd.Series] = None,
    n: int = 2000,
    seed: int = 20260729,
) -> dict:
    """H1 (heterogeneity): Gini of per-position assigned FLOPs, item-bootstrap CI.

    `ladder` is a ladder key (string, src.demand/src.build_cache convention) or an
    ordered sequence of rung parameter counts in billions (cheap -> expensive); a rung
    index r maps to FLOPs = 2 * params[r] * 1e9 (dense, per token, NOT log).
    Right-censored positions (no rung passes; sentinel rung index == number of rungs,
    i.e. one past the top rung) are EXCLUDED from the Gini and reported as
    `censored_frac`.

    `rungs` may be passed precomputed (aligned to cache_df rows); if None it is
    computed via src.demand (lazy import — T8 module; requires `ladder` to be the
    string key form).
    """
    params = _ladder_params(ladder)
    if rungs is None:
        from src.demand import demand_rung, is_censored  # T8, lazy by design

        rungs = demand_rung(cache_df, ladder, criterion)
        censored = np.asarray(is_censored(rungs, ladder), dtype=bool)
        rung_idx = np.asarray(rungs, dtype=float)
    else:
        rung_idx = np.asarray(rungs, dtype=float)
        censored = rung_idx >= len(params)

    flops = np.full(len(rung_idx), np.nan)
    ok = ~censored
    flops[ok] = 2.0 * params[rung_idx[ok].astype(int)] * 1e9

    work = pd.DataFrame({
        "item_id": np.asarray(cache_df["item_id"]),
        "flops": flops,  # NaN where censored; gini() ignores NaN
    })
    boot = item_bootstrap(work, lambda d: gini(d["flops"].to_numpy()), n=n, seed=seed)
    return {
        "gini": boot["est"],
        "lo": boot["lo"],
        "hi": boot["hi"],
        "censored_frac": float(np.mean(censored)),
    }


def h2_distinct_axis(word_df: pd.DataFrame, n: int = 2000) -> dict:
    """H2 (distinct axis — HEADLINE): partial Spearman rho(d_qwen, d_olmo | s_gen,
    s_cross, log_pos) with item-cluster bootstrap CI, plus the raw Spearman for
    comparison.

    `word_df` is the word-level joined table (T9): columns d_qwen, d_olmo (word
    demand, ordinal incl. censored sentinel), s_gen, s_cross, log_pos, item_id.
    """
    out = partial_spearman_ci(word_df, "d_qwen", "d_olmo", list(H2_CONTROLS), n=n)
    raw = spearmanr(
        word_df["d_qwen"].to_numpy(), word_df["d_olmo"].to_numpy(),
        nan_policy="omit",
    ).statistic
    out["raw_spearman"] = float(raw)
    return out


def h5_generator_invariance(
    item_stats_a: pd.DataFrame, item_stats_b: pd.DataFrame
) -> dict:
    """H5 (generator invariance): Spearman of item-level mean demand across the two
    generator texts, on the intersection of items.

    Inputs are frames indexed by item_id with a `mean_demand` column.
    """
    common = item_stats_a.index.intersection(item_stats_b.index)
    n = len(common)
    if n < 2:
        return {"spearman": float("nan"), "n": n}
    rho = spearmanr(
        item_stats_a.loc[common, "mean_demand"].to_numpy(),
        item_stats_b.loc[common, "mean_demand"].to_numpy(),
    ).statistic
    return {"spearman": float(rho), "n": n}
