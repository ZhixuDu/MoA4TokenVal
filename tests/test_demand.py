"""T8 tests: demand rung per criterion, censoring, log-FLOPs sentinel, non-mono stats.

Uses the real "olmo" ladder (4 rungs: 1B, 7B, 13B, 32B) so CENSORED == 4.
"""
import math

import numpy as np
import pandas as pd
import pytest

from src.demand import demand_logflops, demand_rung, is_censored, nonmono_stats

LN = math.log
N_OLMO = 4  # rungs; censored code


def _df(cols):
    return pd.DataFrame(cols)


# ---------------------------------------------------------------- demand_rung

def test_demand_rung_argmax():
    df = _df({
        "am_r0": [True, False, False],
        "am_r1": [True, False, False],
        "am_r2": [False, True, False],
        "am_r3": [True, True, False],
    })
    d = demand_rung(df, "olmo", "argmax")
    assert list(d) == [0, 2, N_OLMO]  # row 3: censored
    assert d.dtype == np.int8


def test_demand_rung_p50_inclusive_boundary():
    df = _df({
        "lp_r0": np.array([LN(0.6), LN(0.4), LN(0.2)], dtype=np.float32),
        "lp_r1": np.array([LN(0.9), LN(0.5), LN(0.2)], dtype=np.float32),  # exact 0.5
        "lp_r2": np.array([LN(0.9), LN(0.9), LN(0.2)], dtype=np.float32),
        "lp_r3": np.array([LN(0.9), LN(0.9), LN(0.49)], dtype=np.float32),
    })
    d = demand_rung(df, "olmo", "p50")
    assert list(d) == [0, 1, N_OLMO]  # lp == ln(0.5) passes (>= is inclusive)
    assert d.dtype == np.int8


def test_demand_rung_rank5():
    df = _df({
        "rank_r0": [6, 1, 100],
        "rank_r1": [5, 3, 100],  # rank 5 passes (<= is inclusive)
        "rank_r2": [1, 1, 100],
        "rank_r3": [1, 1, 6],
    })
    d = demand_rung(df, "olmo", "rank5")
    assert list(d) == [1, 0, N_OLMO]
    assert d.dtype == np.int8


def test_demand_rung_unknown_criterion_raises():
    with pytest.raises(ValueError):
        demand_rung(_df({"am_r0": [True]}), "olmo", "bogus")


# ------------------------------------------------- is_censored / demand_logflops

def test_is_censored():
    rungs = pd.Series([0, 3, N_OLMO, N_OLMO], dtype=np.int8)
    mask = is_censored(rungs, "olmo")
    assert list(mask) == [False, False, True, True]
    assert mask.dtype == np.bool_


def test_demand_logflops_values_and_sentinel():
    rungs = pd.Series([0, 1, 3, N_OLMO], dtype=np.int8)
    lf = demand_logflops(rungs, "olmo")
    assert lf.dtype == np.float32
    assert lf.iloc[0] == pytest.approx(math.log10(2 * 1e9), rel=1e-6)
    assert lf.iloc[1] == pytest.approx(math.log10(2 * 7e9), rel=1e-6)
    assert lf.iloc[2] == pytest.approx(math.log10(2 * 32e9), rel=1e-6)
    # censored: half a decade above the top rung, flagged sentinel (ordinal use only)
    assert lf.iloc[3] == pytest.approx(math.log10(2 * 32e9) + 0.5, rel=1e-6)


def test_demand_logflops_qwen_top():
    rungs = pd.Series([6, 7], dtype=np.int8)  # qwen72b, censored
    lf = demand_logflops(rungs, "qwen")
    assert lf.iloc[0] == pytest.approx(math.log10(2 * 72e9), rel=1e-6)
    assert lf.iloc[1] == pytest.approx(math.log10(2 * 72e9) + 0.5, rel=1e-6)


# ------------------------------------------------------------- nonmono_stats

def _nonmono_df():
    # olmo ladder; argmax criterion. Row layout (demand, behavior above):
    # r0: monotone pass everywhere               -> neither raw nor strict
    # r1: fail at rung2 with lp=ln(.05)          -> raw + strict (demand lp=ln(.9))
    # r2: fail at rung2 with lp=ln(.3)           -> raw only (fail not deep enough)
    # r3: fail at rung1 lp=ln(.05), demand lp=ln(.4) -> raw only (demand pass weak)
    # r4: censored                                -> excluded from denominator
    hi, mid, lo, weak = LN(0.9), LN(0.3), LN(0.05), LN(0.4)
    return _df({
        "am_r0": [True, True, True, True, False],
        "am_r1": [True, True, True, False, False],
        "am_r2": [True, False, False, True, False],
        "am_r3": [True, True, True, True, False],
        "lp_r0": np.array([hi, hi, hi, weak, lo], dtype=np.float32),
        "lp_r1": np.array([hi, hi, hi, lo, lo], dtype=np.float32),
        "lp_r2": np.array([hi, lo, mid, hi, lo], dtype=np.float32),
        "lp_r3": np.array([hi, hi, hi, hi, lo], dtype=np.float32),
    })


def test_nonmono_raw_vs_strict():
    stats = nonmono_stats(_nonmono_df(), "olmo", "argmax")
    assert stats["raw_rate"] == pytest.approx(3 / 4)     # rows 1,2,3 of 4 non-censored
    assert stats["strict_rate"] == pytest.approx(1 / 4)  # row 1 only


def test_nonmono_p50():
    hi, lo = LN(0.9), LN(0.05)
    df = _df({
        "lp_r0": np.array([hi], dtype=np.float32),
        "lp_r1": np.array([hi], dtype=np.float32),
        "lp_r2": np.array([lo], dtype=np.float32),  # fails p50 AND lp < ln(0.1)
        "lp_r3": np.array([hi], dtype=np.float32),
    })
    stats = nonmono_stats(df, "olmo", "p50")
    assert stats["raw_rate"] == pytest.approx(1.0)
    assert stats["strict_rate"] == pytest.approx(1.0)


def test_nonmono_all_censored_is_nan():
    lo = LN(0.01)
    df = _df({
        "am_r0": [False], "am_r1": [False], "am_r2": [False], "am_r3": [False],
        "lp_r0": np.array([lo], dtype=np.float32),
        "lp_r1": np.array([lo], dtype=np.float32),
        "lp_r2": np.array([lo], dtype=np.float32),
        "lp_r3": np.array([lo], dtype=np.float32),
    })
    stats = nonmono_stats(df, "olmo", "argmax")
    assert math.isnan(stats["raw_rate"]) and math.isnan(stats["strict_rate"])
