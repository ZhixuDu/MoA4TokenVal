"""Per-position compute demand from the T7 cache (plan T8, spec §2).

demand(t) = lowest-cost rung passing the criterion; no monotonicity assumption.
Criteria: "argmax" (am_r{i}), "p50" (lp_r{i} >= ln 0.5), "rank5" (rank_r{i} <= 5).
If no rung passes, the position is right-censored: demand_rung returns
CENSORED = n_rungs(ladder) (one past the top rung index), never imputed.

demand_logflops maps rungs to log10 inference FLOPs/token (dense approx:
2 * params). Censored rows get log10(2 * params_top * 1e9) + 0.5 — a flagged
sentinel HALF A DECADE above the top rung. This sentinel is valid ONLY for
rank-based/ordinal statistics and Lorenz sensitivity checks; NEVER feed it into
means or other cardinal statistics — mask with is_censored() first.

Logprob comparisons are done in float32 (the cache dtype) so thresholds are
inclusive at the stored precision.
"""
import math

import numpy as np
import pandas as pd

from src.build_cache import LADDER_RUNGS

LN_HALF = math.log(0.5)   # p50 pass threshold (inclusive)
LN_TENTH = math.log(0.1)  # strict non-mono "deep fail" threshold (exclusive)
CRITERIA = ("argmax", "p50", "rank5")


def n_rungs(ladder: str) -> int:
    """Number of rungs; also the CENSORED code returned by demand_rung."""
    return len(LADDER_RUNGS[ladder])


def _pass_matrix(df: pd.DataFrame, ladder: str, criterion: str) -> np.ndarray:
    """(n_rows, n_rungs) bool: does rung i pass the criterion at each position."""
    k = n_rungs(ladder)
    if criterion == "argmax":
        cols = [df[f"am_r{i}"].to_numpy(dtype=bool) for i in range(k)]
    elif criterion == "p50":
        cols = [df[f"lp_r{i}"].to_numpy(dtype=np.float32) >= np.float32(LN_HALF)
                for i in range(k)]
    elif criterion == "rank5":
        cols = [df[f"rank_r{i}"].to_numpy() <= 5 for i in range(k)]
    else:
        raise ValueError(f"unknown criterion {criterion!r}; expected one of {CRITERIA}")
    return np.column_stack(cols)


def demand_rung(df: pd.DataFrame, ladder: str, criterion: str) -> pd.Series:
    """Smallest rung index passing `criterion` per row; n_rungs(ladder) if censored."""
    passes = _pass_matrix(df, ladder, criterion)
    any_pass = passes.any(axis=1)
    first = passes.argmax(axis=1)  # index of first True (0 if none — masked below)
    rung = np.where(any_pass, first, passes.shape[1]).astype(np.int8)
    return pd.Series(rung, index=df.index, name=f"demand_{criterion}")


def is_censored(rungs: pd.Series, ladder: str) -> pd.Series:
    """Bool mask of right-censored positions (demand code == n_rungs)."""
    return (rungs == n_rungs(ladder)).rename("is_censored")


def demand_logflops(rungs: pd.Series, ladder: str) -> pd.Series:
    """log10(2 * params[rung] * 1e9) per row, float32.

    Censored rows -> log10(2 * params_top * 1e9) + 0.5, a flagged sentinel half
    a decade above the top rung. ONLY for rank-based/ordinal use and Lorenz
    sensitivity checks — never for means; mask via is_censored(rungs, ladder).
    """
    params = np.array([p for _, p in LADDER_RUNGS[ladder]], dtype=np.float64)
    table = np.log10(2.0 * params * 1e9)
    table = np.append(table, table[-1] + 0.5)  # index n_rungs = censored sentinel
    vals = table[rungs.to_numpy(dtype=np.int64)].astype(np.float32)
    return pd.Series(vals, index=rungs.index, name="demand_logflops")


def nonmono_stats(df: pd.DataFrame, ladder: str, criterion: str) -> dict:
    """Non-monotonicity above the demand rung, rates over non-censored rows.

    raw_rate: some rung ABOVE the demand rung fails the criterion (demand rung
    passes by construction).
    strict_rate: some rung above fails the criterion with lp < ln(0.1) while the
    demand rung passes with lp >= ln(0.5).
    Both are NaN if every row is censored.
    """
    k = n_rungs(ladder)
    passes = _pass_matrix(df, ladder, criterion)
    any_pass = passes.any(axis=1)
    n = int(any_pass.sum())
    if n == 0:
        return {"raw_rate": float("nan"), "strict_rate": float("nan")}
    first = passes.argmax(axis=1)

    above = np.arange(k)[None, :] > first[:, None]
    fail_above = ~passes & above
    raw = fail_above.any(axis=1) & any_pass

    lp = np.column_stack(
        [df[f"lp_r{i}"].to_numpy(dtype=np.float32) for i in range(k)])
    deep_fail_above = fail_above & (lp < np.float32(LN_TENTH))
    lp_at_demand = lp[np.arange(len(df)), first]
    strong_pass = lp_at_demand >= np.float32(LN_HALF)
    strict = deep_fail_above.any(axis=1) & strong_pass & any_pass

    return {"raw_rate": int(raw.sum()) / n, "strict_rate": int(strict.sum()) / n}
