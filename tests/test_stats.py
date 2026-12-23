"""T10 tests: stats machinery (gini, item bootstrap, partial Spearman) + H1/H2/H5.

These guard the headline math of spec §4 (H2 rank-residual partial correlation and the
item-cluster bootstrap). No GPU, no file I/O; synthetic fixtures only.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src.stats import gini, item_bootstrap, partial_spearman, partial_spearman_ci
from src.analysis_h import h1_gini, h2_distinct_axis, h5_generator_invariance


# ---------------------------------------------------------------- gini

class TestGini:
    def test_constant_is_zero(self):
        assert gini(np.full(50, 3.7)) == 0.0

    def test_one_hot(self):
        n = 10
        x = np.zeros(n)
        x[3] = 1.0
        assert gini(x) == pytest.approx((n - 1) / n, abs=1e-12)

    def test_known_small_case_by_hand(self):
        # x = [1,2,3,4]: G = (2*sum(i*x_sorted) - (n+1)*sum(x)) / (n*sum(x))
        #              = (2*30 - 5*10) / (4*10) = 10/40 = 0.25
        assert gini(np.array([4.0, 1.0, 3.0, 2.0])) == pytest.approx(0.25, abs=1e-12)

    def test_nan_ignored(self):
        clean = np.array([4.0, 1.0, 3.0, 2.0])
        dirty = np.array([4.0, np.nan, 1.0, 3.0, np.nan, 2.0])
        assert gini(dirty) == pytest.approx(gini(clean), abs=1e-15)

    def test_all_zero_is_zero(self):
        assert gini(np.zeros(5)) == 0.0


# ---------------------------------------------------------------- item_bootstrap

def _clustered_df(n_items=20, rows_per_item=50, seed=7):
    """Items with very different means, tiny within-item noise: the textbook case
    where iid-row bootstrap wildly understates uncertainty."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_items):
        mu = rng.normal(0.0, 10.0)
        vals = mu + rng.normal(0.0, 0.1, size=rows_per_item)
        frames.append(pd.DataFrame({"item_id": f"it{i:03d}", "v": vals}))
    return pd.concat(frames, ignore_index=True)


def _naive_row_bootstrap(df, stat_fn, n, seed):
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(df), size=len(df))
        stats.append(stat_fn(df.iloc[idx]))
    return {
        "est": float(stat_fn(df)),
        "lo": float(np.percentile(stats, 2.5)),
        "hi": float(np.percentile(stats, 97.5)),
    }


class TestItemBootstrap:
    def test_ci_wider_than_naive_iid_row_bootstrap(self):
        df = _clustered_df()
        stat = lambda d: float(d["v"].mean())  # noqa: E731
        item = item_bootstrap(df, stat, n=500, seed=20260729)
        naive = _naive_row_bootstrap(df, stat, n=500, seed=20260729)
        assert (item["hi"] - item["lo"]) > (naive["hi"] - naive["lo"])

    def test_est_is_stat_on_full_df(self):
        df = _clustered_df()
        stat = lambda d: float(d["v"].mean())  # noqa: E731
        out = item_bootstrap(df, stat, n=50, seed=1)
        assert out["est"] == pytest.approx(float(df["v"].mean()), abs=1e-12)
        assert out["lo"] <= out["hi"]

    def test_deterministic_given_seed(self):
        df = _clustered_df()
        stat = lambda d: float(d["v"].mean())  # noqa: E731
        a = item_bootstrap(df, stat, n=100, seed=20260729)
        b = item_bootstrap(df, stat, n=100, seed=20260729)
        assert a == b

    def test_resampled_item_rows_concatenated(self):
        # 2 items with disjoint values; resampled stat must always be a mixture of
        # complete items: with stat=len, every resample keeps total row count when
        # items have equal sizes.
        df = pd.DataFrame({"item_id": ["a"] * 5 + ["b"] * 5, "v": range(10)})
        out = item_bootstrap(df, lambda d: float(len(d)), n=50, seed=3)
        assert out["lo"] == out["hi"] == out["est"] == 10.0


# ---------------------------------------------------------------- partial_spearman

class TestPartialSpearman:
    def test_planted_confound_removed_and_true_axis_survives(self):
        rng = np.random.default_rng(20260729)
        n = 5000
        c = rng.normal(size=n)
        e1 = rng.normal(size=n)
        e2 = rng.normal(size=n)

        # Pure confound: x,y share ONLY c.
        x = c + 0.3 * e1
        y = c + 0.3 * e2
        raw = sps.spearmanr(x, y).statistic
        assert raw > 0.7
        part = partial_spearman(x, y, [c])
        assert abs(part) < 0.06

        # Planted true shared axis s, independent of c.
        s = rng.normal(size=n)
        x2 = c + s + 0.5 * e1
        y2 = c + s + 0.5 * e2
        part2 = partial_spearman(x2, y2, [c])
        assert part2 > 0.25

    def test_monotone_transform_invariance(self):
        rng = np.random.default_rng(11)
        n = 2000
        c = rng.normal(size=n)
        x = c + 0.5 * rng.normal(size=n)
        y = c + 0.5 * rng.normal(size=n)
        base = partial_spearman(x, y, [c])
        assert partial_spearman(np.exp(x), y, [c]) == pytest.approx(base, abs=1e-9)

    def test_no_controls_equals_scipy_spearman(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=300)
        y = x + rng.normal(size=300)
        assert partial_spearman(x, y, []) == pytest.approx(
            sps.spearmanr(x, y).statistic, abs=1e-10)

    def test_nan_rows_dropped_listwise(self):
        rng = np.random.default_rng(9)
        n = 400
        c = rng.normal(size=n)
        x = c + rng.normal(size=n)
        y = c + rng.normal(size=n)
        # Plant NaNs in different rows of each array.
        xd, yd, cd = x.copy(), y.copy(), c.copy()
        xd[5] = np.nan
        yd[17] = np.nan
        cd[33] = np.nan
        keep = np.ones(n, bool)
        keep[[5, 17, 33]] = False
        dirty = partial_spearman(xd, yd, [cd])
        clean = partial_spearman(x[keep], y[keep], [c[keep]])
        assert np.isfinite(dirty)
        assert dirty == pytest.approx(clean, abs=1e-12)


class TestPartialSpearmanCI:
    def test_wraps_partial_spearman_with_item_bootstrap(self):
        rng = np.random.default_rng(2)
        n_items, per = 30, 20
        rows = n_items * per
        c = rng.normal(size=rows)
        s = rng.normal(size=rows)
        df = pd.DataFrame({
            "item_id": np.repeat([f"i{k}" for k in range(n_items)], per),
            "x": c + s + 0.5 * rng.normal(size=rows),
            "y": c + s + 0.5 * rng.normal(size=rows),
            "c": c,
        })
        out = partial_spearman_ci(df, "x", "y", ["c"], n=200, seed=20260729)
        expect = partial_spearman(df["x"].to_numpy(), df["y"].to_numpy(),
                                  [df["c"].to_numpy()])
        assert out["est"] == pytest.approx(expect, abs=1e-12)
        assert out["lo"] <= out["est"] <= out["hi"]
        # determinism
        assert out == partial_spearman_ci(df, "x", "y", ["c"], n=200, seed=20260729)


# ---------------------------------------------------------------- analysis_h

QWEN_LADDER = (0.5, 1.5, 3, 7, 14, 32, 72)  # params in billions, cheap -> expensive


class TestH1Gini:
    def test_gini_on_explicit_rungs_with_censoring(self):
        # 4 items x 5 positions; rung index into QWEN_LADDER; 7 == censored sentinel
        # (one past the top rung).
        rung_vals = [0, 0, 1, 2, 7,
                     0, 1, 1, 3, 3,
                     2, 2, 4, 5, 7,
                     0, 0, 0, 6, 6]
        df = pd.DataFrame({
            "item_id": np.repeat(["a", "b", "c", "d"], 5),
        })
        rungs = pd.Series(rung_vals, index=df.index)
        out = h1_gini(df, QWEN_LADDER, criterion="argmax", rungs=rungs,
                      n=200, seed=20260729)
        assert out["censored_frac"] == pytest.approx(2 / 20)
        flops = np.array([2 * QWEN_LADDER[r] * 1e9
                          for r in rung_vals if r < len(QWEN_LADDER)])
        assert out["gini"] == pytest.approx(gini(flops), abs=1e-12)
        assert out["lo"] <= out["gini"] <= out["hi"]

    def test_constant_rungs_give_zero_gini(self):
        df = pd.DataFrame({"item_id": np.repeat(["a", "b"], 4)})
        rungs = pd.Series([3] * 8, index=df.index)
        out = h1_gini(df, QWEN_LADDER, rungs=rungs, n=50, seed=1)
        assert out["gini"] == 0.0
        assert out["censored_frac"] == 0.0

    def test_rungs_none_path_via_src_demand(self):
        # Integration with T8's real interface (string ladder key, am_r{i} columns);
        # skips if src.demand isn't merged yet.
        pytest.importorskip("src.demand")
        rung_vals = [0, 2, 7, 1, 0, 7, 3, 6]  # 7 == censored for the qwen ladder
        n_rungs = len(QWEN_LADDER)
        df = pd.DataFrame({"item_id": np.repeat(["a", "b"], 4)})
        for i in range(n_rungs):
            df[f"am_r{i}"] = [i >= r for r in rung_vals]  # first pass at rung r
        out = h1_gini(df, "qwen", criterion="argmax", n=100, seed=20260729)
        expect = h1_gini(df, QWEN_LADDER,
                         rungs=pd.Series(rung_vals, index=df.index),
                         n=100, seed=20260729)
        assert out == expect
        assert out["censored_frac"] == pytest.approx(2 / 8)


class TestH2DistinctAxis:
    def test_wired_through_real_partial_spearman(self):
        rng = np.random.default_rng(20260729)
        n_items, per = 40, 30
        rows = n_items * per
        conf = rng.normal(size=rows)        # shared surprisal-like confound
        shared = rng.normal(size=rows)      # true demand axis
        word_df = pd.DataFrame({
            "d_qwen": conf + shared + 0.5 * rng.normal(size=rows),
            "d_olmo": conf + shared + 0.5 * rng.normal(size=rows),
            "s_gen": conf + 0.3 * rng.normal(size=rows),
            "s_cross": conf + 0.3 * rng.normal(size=rows),
            "log_pos": np.log(np.tile(np.arange(1, per + 1), n_items)),
            "item_id": np.repeat([f"i{k}" for k in range(n_items)], per),
        })
        out = h2_distinct_axis(word_df, n=200)
        # True shared axis present -> partial clearly positive, CI excludes 0.
        assert out["est"] > 0.25
        assert out["lo"] > 0.0
        expect = partial_spearman(
            word_df["d_qwen"].to_numpy(), word_df["d_olmo"].to_numpy(),
            [word_df[c].to_numpy() for c in ("s_gen", "s_cross", "log_pos")])
        assert out["est"] == pytest.approx(expect, abs=1e-12)
        raw = sps.spearmanr(word_df["d_qwen"], word_df["d_olmo"]).statistic
        assert out["raw_spearman"] == pytest.approx(raw, abs=1e-12)


class TestH5GeneratorInvariance:
    def test_perfect_monotone_agreement(self):
        a = pd.DataFrame({"mean_demand": [1.0, 2.0, 3.0, 4.0]},
                         index=pd.Index(["w", "x", "y", "z"], name="item_id"))
        b = pd.DataFrame({"mean_demand": [10.0, 20.0, 30.0, 40.0]},
                         index=pd.Index(["w", "x", "y", "z"], name="item_id"))
        out = h5_generator_invariance(a, b)
        assert out["spearman"] == pytest.approx(1.0)
        assert out["n"] == 4

    def test_intersection_only_and_anticorrelation(self):
        a = pd.DataFrame({"mean_demand": [1.0, 2.0, 3.0, 9.0]},
                         index=pd.Index(["p", "q", "r", "only_a"], name="item_id"))
        b = pd.DataFrame({"mean_demand": [3.0, 2.0, 1.0, 7.0]},
                         index=pd.Index(["p", "q", "r", "only_b"], name="item_id"))
        out = h5_generator_invariance(a, b)
        assert out["n"] == 3
        assert out["spearman"] == pytest.approx(-1.0)
