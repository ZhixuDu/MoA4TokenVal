"""R9 (post-hoc, logged 2026-08-27): does the headline hold on unsaturated text?

MATH-500 carries a per-item difficulty level (1-5). Both-generator verified
survival falls from 90.7% at level 1 to 47.0% at level 5, so level 5 is a
genuinely unsaturated stratum of the existing pool. We recompute the H2
statistic within each level, for both generator texts and all three ladder
pairs, with no new thresholds.

Output: analysis/r9_results.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.align import word_spans, aggregate_to_words   # noqa: E402
from src.analysis_h import H2_CONTROLS                 # noqa: E402
from src.demand import demand_rung                     # noqa: E402
from src.stats import partial_spearman_ci              # noqa: E402

GENS = ["qwen72b", "llama70b"]
PAIRS = {"qwen_olmo": ("d_qwen", "d_olmo"),
         "qwen_falcon": ("d_qwen", "d_falcon"),
         "olmo_falcon": ("d_olmo", "d_falcon")}


def levels():
    out = {}
    for line in open("data/items.jsonl"):
        it = json.loads(line)
        if it["dataset"] == "math500":
            out[it["item_id"]] = it["meta"].get("level")
    return out


def falcon_words(gk):
    cache = pd.read_parquet(f"cache/falcon/{gk}/math500.parquet")
    cache["d_falcon"] = demand_rung(cache, "falcon", "argmax").values
    texts = {}
    for line in open("pools/math500.jsonl"):
        p = json.loads(line)
        g = p["gen"].get(gk)
        if g:
            texts[p["item_id"]] = g["text"]
    rows = []
    for iid, g in cache.groupby("item_id"):
        t = texts.get(iid)
        if t is None:
            continue
        spans = word_spans(t)
        if not spans:
            continue
        agg = aggregate_to_words(g, spans, "d_falcon", "max").reset_index()
        agg["item_id"] = iid
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def main():
    lvl = levels()
    out = {"survival_by_level": {}, "h2_by_level": {}}
    tot, ver = {}, {}
    for line in open("pools/math500.jsonl"):
        p = json.loads(line)
        L = lvl.get(p["item_id"])
        tot[L] = tot.get(L, 0) + 1
        if p["gen"].get("qwen72b") and p["gen"].get("llama70b"):
            ver[L] = ver.get(L, 0) + 1
    for L in sorted(tot):
        out["survival_by_level"][str(L)] = {
            "items": tot[L], "verified": ver.get(L, 0),
            "survival": round(ver.get(L, 0) / tot[L], 4)}

    for gk in GENS:
        wt = pd.read_parquet(f"analysis/word_table/{gk}/math500.parquet")
        wt = wt.merge(falcon_words(gk), on=["item_id", "word_idx"], how="inner")
        wt["level"] = wt["item_id"].map(lvl)
        res = {}
        for L, g in wt.groupby("level"):
            n_items = g["item_id"].nunique()
            row = {"n_items": int(n_items), "n_words": int(len(g))}
            for name, (x, y) in PAIRS.items():
                ci = partial_spearman_ci(g, x, y, list(H2_CONTROLS), n=2000)
                row[name] = {k: round(float(v), 4) for k, v in ci.items()}
            res[str(int(L))] = row
            print(f"[r9] {gk} level {int(L)}: n_items={n_items} "
                  f"n_words={len(g)} "
                  + " ".join(f"{k}={row[k]['est']:.3f}" for k in PAIRS),
                  flush=True)
        # hard half (levels 4-5) vs easy half (1-3), pooled
        for label, sel in [("levels_1_3", wt["level"] <= 3),
                           ("levels_4_5", wt["level"] >= 4)]:
            g = wt[sel]
            row = {"n_items": int(g["item_id"].nunique()),
                   "n_words": int(len(g))}
            for name, (x, y) in PAIRS.items():
                ci = partial_spearman_ci(g, x, y, list(H2_CONTROLS), n=2000)
                row[name] = {k: round(float(v), 4) for k, v in ci.items()}
            res[label] = row
            print(f"[r9] {gk} {label}: n_items={row['n_items']} "
                  + " ".join(f"{k}={row[k]['est']:.3f} "
                             f"[{row[k]['lo']:.3f},{row[k]['hi']:.3f}]"
                             for k in PAIRS), flush=True)
        out["h2_by_level"][gk] = res
    Path("analysis").mkdir(exist_ok=True)
    json.dump(out, open("analysis/r9_results.json", "w"), indent=2, default=float)
    print("[r9] wrote analysis/r9_results.json")


if __name__ == "__main__":
    main()
