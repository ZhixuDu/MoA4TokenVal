"""Pre-registered analysis runner (spec §4). Committed BEFORE first execution;
git history is the pre-registration timestamp.

Usage: python -m src.run_analysis --generator-key qwen72b
Writes analysis/results_<generator>.json with H1, H2, H5 (if both generators
available), censoring, non-monotonicity, and rung-usage descriptives.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis_h import h1_gini, h2_distinct_axis, h5_generator_invariance
from src.build_cache import LADDER_RUNGS
from src.demand import demand_rung, is_censored, n_rungs, nonmono_stats

CORE = ["gsm8k", "math500", "humaneval"]
APPENDIX = ["livecodebench", "nq_open"]
BOOT_N = 2000


def load_word_tables(generator_key, datasets):
    out = {}
    for ds in datasets:
        p = Path(f"analysis/word_table/{generator_key}/{ds}.parquet")
        if p.exists():
            df = pd.read_parquet(p)
            df["dataset"] = ds
            out[ds] = df
    return out


def cache_df(ladder, generator_key, ds):
    p = Path(f"cache/{ladder}/{generator_key}/{ds}.parquet")
    return pd.read_parquet(p) if p.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator-key", required=True)
    ap.add_argument("--boot-n", type=int, default=BOOT_N)
    args = ap.parse_args(argv)
    gk = args.generator_key

    results = {"generator": gk, "boot_n": args.boot_n, "core": CORE,
               "appendix": APPENDIX, "h1": {}, "h2": {}, "censoring": {},
               "nonmono": {}, "rung_usage": {}}

    # H1 + censoring + nonmono + usage, per ladder x dataset (token level)
    for ladder in ("qwen", "olmo"):
        for ds in CORE + APPENDIX:
            df = cache_df(ladder, gk, ds)
            if df is None:
                continue
            rungs = demand_rung(df, ladder, "argmax")
            key = f"{ladder}/{ds}"
            cens = is_censored(rungs, ladder)
            results["censoring"][key] = round(float(cens.mean()), 4)
            results["nonmono"][key] = {k: (round(v, 4) if v == v else None)
                                       for k, v in
                                       nonmono_stats(df, ladder, "argmax").items()}
            usage = (rungs.value_counts(normalize=True).sort_index())
            results["rung_usage"][key] = {int(k): round(float(v), 4)
                                          for k, v in usage.items()}
            df2 = df.copy()
            df2["_rungs"] = rungs.values
            results["h1"][key] = h1_gini(df2, ladder, rungs=df2["_rungs"],
                                         n=args.boot_n)

    # H2 word-level, per dataset + pooled core + pooled all
    wts = load_word_tables(gk, CORE + APPENDIX)
    for ds, df in wts.items():
        results["h2"][ds] = h2_distinct_axis(df, n=args.boot_n)
    if all(ds in wts for ds in CORE):
        core_df = pd.concat([wts[ds] for ds in CORE], ignore_index=True)
        results["h2"]["POOLED_CORE"] = h2_distinct_axis(core_df, n=args.boot_n)
    if wts:
        all_df = pd.concat(wts.values(), ignore_index=True)
        results["h2"]["POOLED_ALL"] = h2_distinct_axis(all_df, n=args.boot_n)

    # H5 needs both generators' word tables (same ladder, cross-text item stats)
    other = {"qwen72b": "llama70b", "llama70b": "qwen72b"}.get(gk)
    wts_other = load_word_tables(other, CORE) if other else {}
    if wts_other and all(ds in wts for ds in CORE):
        h5 = {}
        for col, lab in (("d_qwen", "qwen"), ("d_olmo", "olmo")):
            a = pd.concat([wts[ds] for ds in CORE]).groupby("item_id")[col] \
                  .mean().rename("mean_demand").to_frame()
            b = pd.concat([wts_other[ds] for ds in CORE]).groupby("item_id")[col] \
                  .mean().rename("mean_demand").to_frame()
            h5[lab] = h5_generator_invariance(a, b)
        results["h5"] = h5

    out = Path(f"analysis/results_{gk}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps({k: results[k] for k in ("h1", "h2", "censoring")},
                     indent=2, default=float))
    print(f"[analysis] wrote {out}")


if __name__ == "__main__":
    main()
