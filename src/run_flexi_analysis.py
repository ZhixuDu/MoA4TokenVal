"""A3: external-instrument agreement.

Correlates OUR reproduction demand (smallest sufficient rung, verified-path
teacher forcing) against FlexiDepth's released per-token LAYER ALLOCATION — a
completely different operationalization of per-token compute demand (a trained
router's depth choice inside one Llama-3-8B model).

Both signals are aggregated to words on the same text, then correlated
WITHIN split (task identity is a large confound: their split means span
20.1-30.3 layers), raw and partial (controlling log position + word length).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.align import word_spans, aggregate_to_words
from src.build_cache import build_cache
from src.demand import demand_rung
from src.stats import item_bootstrap, partial_spearman

SPLITS = ["copy", "continue", "summarize", "repeat", "add", "product"]


def their_token_spans(tokens):
    """Char spans of FlexiDepth's own tokens (they concatenate to the text)."""
    spans, cur = [], 0
    for t in tokens:
        spans.append((cur, cur + len(t)))
        cur += len(t)
    return spans


def build_joined(split, cache_root="cache-flexi"):
    ds = f"flexi_{split}"
    q = pd.read_parquet(Path(cache_root) / "qwen" / "flexi" / f"{ds}.parquet")
    o = pd.read_parquet(Path(cache_root) / "olmo" / "flexi" / f"{ds}.parquet")
    q["d"] = demand_rung(q, "qwen", "argmax").values
    o["d"] = demand_rung(o, "olmo", "argmax").values
    qg, og = dict(tuple(q.groupby("item_id"))), dict(tuple(o.groupby("item_id")))

    rows = []
    with open(f"pools-flexi/{ds}.jsonl") as f:
        for line in f:
            p = json.loads(line)
            iid, g = p["item_id"], p["gen"]["flexi"]
            if iid not in qg or iid not in og or not g.get("concat_ok", False):
                continue
            text = g["text"]
            spans = word_spans(text)
            if not spans:
                continue
            ts = their_token_spans(g["their_tokens"])
            theirs = pd.DataFrame({"char_s": [a for a, _ in ts],
                                   "char_e": [b for _, b in ts],
                                   "lay": [float(x) for x in g["their_layers"]]})
            parts = {
                "d_qwen": aggregate_to_words(qg[iid], spans, "d", "max"),
                "d_olmo": aggregate_to_words(og[iid], spans, "d", "max"),
                "layers": aggregate_to_words(theirs, spans, "lay", "max"),
            }
            df = pd.concat(parts, axis=1, join="inner").reset_index()
            df["item_id"] = iid
            df["log_pos"] = np.log1p(df["word_idx"].astype(float))
            wl = {i: e - s for i, (s, e) in enumerate(spans)}
            df["word_len"] = df["word_idx"].map(wl).astype(float)
            # their first generated token is inflated by prefill; drop word 0
            rows.append(df[df["word_idx"] > 0])
    return pd.concat(rows, ignore_index=True) if rows else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot-n", type=int, default=2000)
    ap.add_argument("--tf", default="tf-flexi")
    args = ap.parse_args(argv)

    for lad in ("qwen", "olmo"):
        for split in SPLITS:
            try:
                build_cache(args.tf, lad, "flexi", f"flexi_{split}", "cache-flexi")
            except Exception as e:                       # noqa: BLE001
                print(f"[A3] cache {lad}/{split} failed: {type(e).__name__}: {e}")

    out, frames = {}, []
    for split in SPLITS:
        try:
            df = build_joined(split)
        except Exception as e:                           # noqa: BLE001
            print(f"[A3] join {split} failed: {type(e).__name__}: {e}")
            continue
        if df is None or len(df) < 50:
            continue
        df["split"] = split
        frames.append(df)
        res = {"n_words": int(len(df)), "n_items": int(df["item_id"].nunique())}
        for lad in ("qwen", "olmo"):
            col = f"d_{lad}"
            res[f"raw_{lad}"] = round(float(
                spearmanr(df[col], df["layers"]).statistic), 4)
            ci = item_bootstrap(
                df, lambda d, c=col: partial_spearman(
                    d[c].values, d["layers"].values,
                    [d["log_pos"].values, d["word_len"].values]),
                n=args.boot_n)
            res[f"partial_{lad}"] = {k: round(v, 4) for k, v in ci.items()}
        out[split] = res
        print(f"[A3] {split}: n={res['n_words']} raw_qwen={res['raw_qwen']} "
              f"partial_qwen={res['partial_qwen']['est']}")

    if frames:
        allw = pd.concat(frames, ignore_index=True)
        # pooled WITHIN-split: rank-residualize the split means out first
        allw["layers_c"] = allw["layers"] - allw.groupby("split")["layers"] \
            .transform("mean")
        pooled = {}
        for lad in ("qwen", "olmo"):
            col = f"d_{lad}"
            allw[f"{col}_c"] = allw[col] - allw.groupby("split")[col] \
                .transform("mean")
            ci = item_bootstrap(
                allw, lambda d, c=col: partial_spearman(
                    d[f"{c}_c"].values, d["layers_c"].values,
                    [d["log_pos"].values, d["word_len"].values]),
                n=args.boot_n)
            pooled[lad] = {k: round(v, 4) for k, v in ci.items()}
        out["POOLED_WITHIN_SPLIT"] = pooled
        print("[A3] pooled within-split:", json.dumps(pooled))

    Path("analysis").mkdir(exist_ok=True)
    with open("analysis/flexi_correlation.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("[A3] wrote analysis/flexi_correlation.json")


if __name__ == "__main__":
    main()
