"""Sustained-switch analysis: H6/H7/H8 per spec §6 (+ DEVIATIONS 2026-07-30 count
fix). Committed before first execution.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.align import word_spans
from src.stats import item_bootstrap

RUNGS = ["qwen0.5b", "qwen1.5b", "qwen7b", "qwen32b"]
CONTROL = "qwen72b"
CORE = ["gsm8k", "math500", "humaneval"]
T_GRID = [0.0, 0.25, 0.5, 0.75, 0.9]
MID_RUNG = 4  # qwen >= 14B (spec §4 H3)


def load_rates(model_key):
    rows = []
    for ds in CORE:
        p = Path(f"sustained/verified/{model_key}/{ds}.jsonl")
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            r["dataset"] = ds
            r["rate"] = r["n_correct"] / r["n"]
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        before = len(df)
        df = df.drop_duplicates(subset=["item_id", "char_t"], keep="first")
        if len(df) < before:
            print(f"[sus_analysis] deduped {before - len(df)} rows for {model_key}")
    return df


def build_delta_frame():
    ctrl = load_rates(CONTROL).rename(columns={"rate": "rate_ctrl"})
    frames = []
    for rk in RUNGS:
        df = load_rates(rk)
        m = df.merge(ctrl[["item_id", "char_t", "rate_ctrl"]],
                     on=["item_id", "char_t"], how="inner")
        if len(m) < len(df):
            print(f"[sus_analysis] WARNING {rk}: {len(df) - len(m)}/{len(df)} "
                  f"rows dropped (no control) — results cover a SUBSET")
        m["rung"] = rk
        m["delta"] = m["rate"] - m["rate_ctrl"]
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def h6_monotonicity(delta_df):
    means = delta_df.groupby(["rung", "t_frac"])["delta"].mean().unstack()
    means = means.reindex(index=RUNGS, columns=T_GRID)
    rung_viol = int(sum((means.iloc[i + 1][t] < means.iloc[i][t] - 1e-9)
                        for i in range(len(RUNGS) - 1) for t in T_GRID))
    t_viol = int(sum((means.loc[r][T_GRID[j + 1]] < means.loc[r][T_GRID[j]] - 1e-9)
                     for r in RUNGS for j in range(len(T_GRID) - 1)))
    return {"delta_matrix": means.round(4).to_dict(),
            "rung_violations_of_15": rung_viol, "t_violations_of_16": t_viol,
            "pass": rung_viol <= 1 and t_viol <= 1}


def h7_span_value(delta_df, n_boot):
    out = {}
    n_pass = 0
    for ds in CORE:
        sub = delta_df[(delta_df["dataset"] == ds) & (delta_df["rung"] == "qwen0.5b")
                       & (delta_df["t_frac"] == 0.25)]
        ci = item_bootstrap(sub, lambda d: d["delta"].mean(), n=n_boot)
        out[ds] = {k: round(v, 4) for k, v in ci.items()}
        n_pass += (ci["est"] <= -0.20)
    out["pass"] = bool(n_pass >= 2)
    out["strengthened_alternative"] = bool(
        all(out[ds]["est"] > -0.05 for ds in CORE))
    return out


def h8_demand_predicts_fragility(delta_df, n_boot):
    texts = {}
    for ds in CORE:
        for line in open(f"pools/{ds}.jsonl"):
            p = json.loads(line)
            g = p["gen"].get("qwen72b")
            if g:
                texts[p["item_id"]] = g["text"]
    frac_high = {}
    for ds in CORE:
        wt = pd.read_parquet(f"analysis/word_table/qwen72b/{ds}.parquet")
        plan = [json.loads(l) for l in open("sustained/plan.jsonl")
                if json.loads(l)["dataset"] == ds and json.loads(l)["t_frac"] == 0.5]
        by_item = dict(tuple(wt.groupby("item_id")))
        for r in plan:
            iid = r["item_id"]
            if iid not in by_item or iid not in texts:
                continue
            spans = word_spans(texts[iid])
            cutoff = sum(1 for s, e in spans if e <= r["char_t"])
            suf = by_item[iid][by_item[iid]["word_idx"] >= cutoff]
            if len(suf):
                frac_high[iid] = float((suf["d_qwen"] >= MID_RUNG).mean())
    sub = delta_df[(delta_df["rung"] == "qwen0.5b")
                   & (delta_df["t_frac"] == 0.5)].copy()
    sub["frac_high"] = sub["item_id"].map(frac_high)
    sub["fragility"] = -sub["delta"]
    sub = sub.dropna(subset=["frac_high"])

    def stat(d):
        return spearmanr(d["frac_high"], d["fragility"]).statistic

    ci = item_bootstrap(sub, stat, n=n_boot)
    return {"n_items": int(len(sub)),
            **{k: round(v, 4) for k, v in ci.items()},
            "pass": bool(ci["est"] >= 0.30 and ci["lo"] > 0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot-n", type=int, default=2000)
    args = ap.parse_args(argv)
    delta = build_delta_frame()
    results = {
        "n_pairs": int(len(delta)),
        "h6": h6_monotonicity(delta),
        "h7": h7_span_value(delta, args.boot_n),
        "h8": h8_demand_predicts_fragility(delta, args.boot_n),
        "per_ds_delta_matrix": {
            ds: delta[delta["dataset"] == ds]
            .groupby(["rung", "t_frac"])["delta"].mean().round(4)
            .unstack().to_dict()
            for ds in CORE},
    }
    Path("analysis").mkdir(exist_ok=True)
    with open("analysis/sustained_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps({k: results[k] for k in ("h6", "h7", "h8")}, indent=2,
                     default=float))


if __name__ == "__main__":
    main()
