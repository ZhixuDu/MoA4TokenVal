"""Pure statistical machinery for the pre-registered analyses (spec §4). No file I/O.

All token-level inference uses the item-level cluster bootstrap (tokens within an item
are correlated; naive row-level resampling understates uncertainty). The H2 headline
statistic is a partial Spearman computed by rank-regression residualization.
"""
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def gini(x: np.ndarray) -> float:
    """Standard Gini coefficient of nonnegative values (sorted cumulative formula).

    NaN entries are ignored. Constant arrays (including all-zero) return 0.0.
    Empty (after NaN removal) returns NaN.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan")
    if np.any(x < 0):
        raise ValueError("gini requires nonnegative values")
    xs = np.sort(x)
    n = xs.size
    total = xs.sum()
    if total == 0 or xs[0] == xs[-1]:  # all-zero or constant: exactly 0
        return 0.0
    i = np.arange(1, n + 1)
    return float((2.0 * np.sum(i * xs) - (n + 1) * total) / (n * total))


def item_bootstrap(
    df: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    n: int = 2000,
    seed: int = 20260729,
) -> dict:
    """Item-level cluster bootstrap percentile CI for `stat_fn(df)`.

    Resamples the UNIQUE `item_id` values with replacement; a resampled item
    contributes ALL of its rows once per draw (rows concatenated as many times as the
    item is drawn). Deterministic given `seed` (numpy default_rng).

    Returns {"est": stat_fn(df), "lo": 2.5th pct, "hi": 97.5th pct}.
    """
    est = float(stat_fn(df))
    # positional row indices per unique item (order of first appearance)
    idx_by_item = df.groupby("item_id", sort=False).indices
    items = np.array(list(idx_by_item.keys()), dtype=object)
    rng = np.random.default_rng(seed)
    stats = np.empty(n, dtype=float)
    for b in range(n):
        draw = rng.choice(items, size=items.size, replace=True)
        rows = np.concatenate([idx_by_item[it] for it in draw])
        stats[b] = stat_fn(df.iloc[rows])
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return {"est": est, "lo": float(lo), "hi": float(hi)}


def partial_spearman(
    x: np.ndarray, y: np.ndarray, controls: Sequence[np.ndarray] = ()
) -> float:
    """Partial Spearman correlation of x and y given `controls`.

    Rank-transform x, y, and every control (scipy.stats.rankdata, average ties);
    OLS-residualize rank(x) and rank(y) on [1, rank-controls] via np.linalg.lstsq;
    return the Pearson r of the two residual vectors. Rows with NaN in x, y, or any
    control are dropped listwise BEFORE ranking. With no controls this reduces to the
    ordinary Spearman rho.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ctrls = [np.asarray(c, dtype=float) for c in controls]
    keep = ~(np.isnan(x) | np.isnan(y))
    for c in ctrls:
        keep &= ~np.isnan(c)
    x, y = x[keep], y[keep]
    ctrls = [c[keep] for c in ctrls]
    m = x.size
    if m < 3:
        return float("nan")

    rx = rankdata(x)  # average ties (scipy default)
    ry = rankdata(y)
    z = np.column_stack([np.ones(m)] + [rankdata(c) for c in ctrls])
    bx, *_ = np.linalg.lstsq(z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(z, ry, rcond=None)
    ex = rx - z @ bx
    ey = ry - z @ by
    denom = np.sqrt(np.sum(ex * ex) * np.sum(ey * ey))
    if denom == 0:
        return float("nan")
    return float(np.sum(ex * ey) / denom)


def partial_spearman_ci(
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    control_cols: Sequence[str],
    n: int = 2000,
    seed: int = 20260729,
) -> dict:
    """Item-cluster bootstrap CI for partial_spearman on columns of `df`."""

    def stat_fn(d: pd.DataFrame) -> float:
        return partial_spearman(
            d[xcol].to_numpy(),
            d[ycol].to_numpy(),
            [d[c].to_numpy() for c in control_cols],
        )

    return item_bootstrap(df, stat_fn, n=n, seed=seed)
