"""R6 (pre-registered 2026-08-22): speculative-acceptance proxies as a comparison signal.

Fully offline. Per-position truncated expected rejection between a family's
draft and target model, word-aggregated (max), then the H2 cross-family
partial-Spearman test applied to the rejection signals.

Draft->target: qwen0.5b->qwen72b, olmo1b->olmo32b.
Primary: soft rejection r = 1 - sum_{x in top20_D U top20_T} min(pD, pT).
Secondary: greedy rejection 1[argmax_D != argmax_T].

Output: analysis/r6_results.json.
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.align import word_spans, aggregate_to_words          # noqa: E402
from src.analysis_h import H2_CONTROLS                        # noqa: E402
from src.stats import partial_spearman_ci                     # noqa: E402

CORE = ["gsm8k", "math500", "humaneval"]
GENS = ["qwen72b", "llama70b"]
PAIRS = {"qwen": ("qwen0.5b", "qwen72b"), "olmo": ("olmo1b", "olmo32b")}
# tf record: [tok_id, char_s, char_e, target_lp, target_rank, argmax_id,
#             ent20, top20_ids, top20_lps]


def read_tf(path):
    recs = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            recs[r["item_id"]] = r["toks"]
    return recs


def rejection_frames(draft, target):
    """item_id -> DataFrame(char_s, char_e, r_soft, r_greedy)."""
    out = {}
    for iid, dt in draft.items():
        tt = target.get(iid)
        if tt is None or len(tt) != len(dt):
            continue
        cs, ce, rs, rg = [], [], [], []
        for d, t in zip(dt, tt):
            pd_ = {i: math.exp(l) for i, l in zip(d[7], d[8])}
            pt_ = {i: math.exp(l) for i, l in zip(t[7], t[8])}
            alpha = sum(min(pd_.get(x, 0.0), pt_.get(x, 0.0))
                        for x in set(pd_) | set(pt_))
            cs.append(d[1]); ce.append(d[2])
            rs.append(1.0 - alpha)
            rg.append(0.0 if d[5] == t[5] else 1.0)
        out[iid] = pd.DataFrame({"char_s": cs, "char_e": ce,
                                 "r_soft": rs, "r_greedy": rg})
    return out


def main():
    results = {}
    for gk in GENS:
        frames = []
        for ds in CORE:
            texts = {}
            for line in open(f"pools/{ds}.jsonl"):
                p = json.loads(line)
                g = p["gen"].get(gk)
                if g:
                    texts[p["item_id"]] = g["text"]
            rej = {}
            for fam, (dk, tk) in PAIRS.items():
                draft = read_tf(Path("tf") / dk / gk / f"{ds}.jsonl.gz")
                target = read_tf(Path("tf") / tk / gk / f"{ds}.jsonl.gz")
                rej[fam] = rejection_frames(draft, target)
            wt = pd.read_parquet(f"analysis/word_table/{gk}/{ds}.parquet")
            rows = []
            common = set(rej["qwen"]) & set(rej["olmo"]) & set(texts)
            for iid in common:
                spans = word_spans(texts[iid])
                if not spans:
                    continue
                parts = {}
                for fam in PAIRS:
                    for col in ("r_soft", "r_greedy"):
                        agg = aggregate_to_words(rej[fam][iid], spans, col, "max")
                        parts[f"{col[2:]}_{fam}"] = agg  # soft_qwen etc.
                df = pd.concat(parts, axis=1, join="inner").reset_index()
                df["item_id"] = iid
                rows.append(df)
            if not rows:
                continue
            rdf = pd.concat(rows, ignore_index=True)
            j = wt.merge(rdf, on=["item_id", "word_idx"], how="inner")
            j["dataset"] = ds
            frames.append(j)
            print(f"[r6] {gk}/{ds}: {len(j)} words joined "
                  f"({len(common)} items)", flush=True)
        pool = pd.concat(frames, ignore_index=True)
        gres = {"n_words": int(len(pool))}
        ctrl = list(H2_CONTROLS)
        for name, (x, y) in {
            "reject_soft": ("soft_qwen", "soft_olmo"),
            "reject_greedy": ("greedy_qwen", "greedy_olmo"),
            "demand_ref": ("d_qwen", "d_olmo"),
        }.items():
            gres[name] = partial_spearman_ci(pool, x, y, ctrl, n=2000)
            per_ds = {ds: round(float(
                partial_spearman_ci(g, x, y, ctrl, n=200)["est"]), 4)
                for ds, g in pool.groupby("dataset")}
            gres[name]["per_dataset"] = per_ds
            print(f"[r6] {gk} {name}: {gres[name]['est']:.4f} "
                  f"[{gres[name]['lo']:.4f},{gres[name]['hi']:.4f}] {per_ds}",
                  flush=True)
        # descriptive: rejection vs demand within family
        for fam in PAIRS:
            r = partial_spearman_ci(pool, f"soft_{fam}", f"d_{fam}", ctrl, n=500)
            gres[f"soft_vs_demand_{fam}"] = {k: round(float(v), 4)
                                             for k, v in r.items()
                                             if isinstance(v, (int, float))}
            print(f"[r6] {gk} soft-vs-demand[{fam}]: {r['est']:.4f}", flush=True)
        results[gk] = gres
    Path("analysis").mkdir(exist_ok=True)
    json.dump(results, open("analysis/r6_results.json", "w"), indent=2,
              default=float)
    print("[r6] wrote analysis/r6_results.json")


if __name__ == "__main__":
    main()
