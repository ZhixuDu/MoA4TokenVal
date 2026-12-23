"""Additional baselines and controls (committed before execution).

1. CALIBRATION: cross-ladder partial correlation of a matched probability
   statistic under EXACTLY the H2 controls — word-summed smallest-rung surprisal
   of each ladder (qwen0.5b vs olmo1b). If generic inter-LM probability
   similarity under these controls is as large as H2's 0.32/0.42, the distinct-
   axis reading dies; if materially smaller, 0.32 is interpretable.
2. SUB-MODAL: fraction of positions with demand > rung0 whose target token
   is sub-modal under its generator (chosen-token p < 0.5 as the modal proxy);
   H2 recomputed on the generator-modal word subset (all tokens p >= 0.5).
3. SURFACE FEATURES: how much of word demand a two-line heuristic
   recovers — Spearman of each feature with demand, and rank-R^2 of a linear
   model on {is_digit, is_operator, word_len, freq, log_pos}.
"""
import json
import re

import numpy as np
import pandas as pd
from wordfreq import zipf_frequency

from src.align import word_spans, aggregate_to_words
from src.stats import item_bootstrap, partial_spearman

CORE = ["gsm8k", "math500", "humaneval"]
CTRL = ["s_gen", "s_cross", "log_pos"]


def build_ext(gk):
    """Word frame with H2 columns + smallest-rung surprisals + modal flags +
    surface features (rebuilt from caches/pools; mirrors run_r1_battery)."""
    from transformers import AutoTokenizer
    from src.build_word_table import GEN_TOKENIZERS, generator_token_spans
    tok = AutoTokenizer.from_pretrained(GEN_TOKENIZERS[gk])
    from src.demand import demand_rung
    frames = []
    for ds in CORE:
        dfs = {lad: pd.read_parquet(f"cache/{lad}/{gk}/{ds}.parquet")
               for lad in ("qwen", "olmo", "probe")}
        grouped = {lad: dict(tuple(df.groupby("item_id")))
                   for lad, df in dfs.items()}
        for line in open(f"pools/{ds}.jsonl"):
            pool = json.loads(line)
            g = pool["gen"].get(gk)
            iid = pool["item_id"]
            if not g or any(iid not in grouped[l] for l in grouped):
                continue
            text = g["text"]
            spans = word_spans(text)
            if not spans:
                continue
            parts = {}
            for lad in ("qwen", "olmo"):
                d = grouped[lad][iid].copy()
                d["d"] = demand_rung(d, lad, "argmax").values
                parts[f"d_{lad}"] = aggregate_to_words(d, spans, "d", "max")
                d["s0"] = -d["lp_r0"].astype(float)
                parts[f"s0_{lad}"] = aggregate_to_words(d, spans, "s0", "sum")
            p = grouped["probe"][iid].copy()
            p["s"] = -p["lp_r0"].astype(float)
            parts["s_cross"] = aggregate_to_words(p, spans, "s", "sum")
            gs, _ = generator_token_spans(tok, text, g["token_ids"])
            lps = g["logprobs"]
            gf = pd.DataFrame({"char_s": [a for a, _ in gs],
                               "char_e": [b for _, b in gs],
                               "s": [-l if l is not None else np.nan for l in lps],
                               "submodal": [1.0 if (l is not None and l < np.log(0.5))
                                            else 0.0 for l in lps]})
            parts["s_gen"] = aggregate_to_words(gf, spans, "s", "sum")
            parts["n_submodal"] = aggregate_to_words(gf, spans, "submodal", "sum")
            df = pd.concat(parts, axis=1, join="inner").reset_index()
            df["log_pos"] = np.log1p(df["word_idx"].astype(float))
            words = {i: text[s:e] for i, (s, e) in enumerate(spans)}
            df["word_str"] = df["word_idx"].map(words)
            df["item_id"] = iid
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    w = out["word_str"].fillna("")
    out["is_digit"] = w.str.contains(r"\d").astype(float)
    out["is_operator"] = w.apply(lambda x: 1.0 if re.fullmatch(
        r"[\+\-\*/=<>\(\)\[\]\{\}\\,;:.]+", x.strip()) else 0.0)
    out["word_len"] = w.str.len().astype(float)
    out["freq"] = w.apply(lambda x: zipf_frequency(x.strip(".,;:()[]{}"), "en"))
    return out


def main():
    res = {}
    for gk in ("qwen72b", "llama70b"):
        df = build_ext(gk)
        print(f"[r4] {gk}: {len(df)} words")
        # 1. calibration: smallest-rung surprisal agreement under H2 controls
        ci = item_bootstrap(df, lambda d: partial_spearman(
            d["s0_qwen"].values, d["s0_olmo"].values,
            [d[c].values for c in CTRL]), n=2000)
        res[f"{gk}/calibration_s0_agreement"] = {k: round(v, 4)
                                                 for k, v in ci.items()}
        print(f"[r4] {gk} surprisal-agreement baseline: "
              f"{res[f'{gk}/calibration_s0_agreement']}")
        # 2. sub-modal
        nz = df[df["d_qwen"] > 0]
        res[f"{gk}/frac_nonzero_demand_with_submodal_target"] = round(
            float((nz["n_submodal"] > 0).mean()), 4)
        modal = df[df["n_submodal"] == 0]
        ci = item_bootstrap(modal, lambda d: partial_spearman(
            d["d_qwen"].values, d["d_olmo"].values,
            [d[c].values for c in CTRL]), n=2000)
        res[f"{gk}/h2_modal_subset"] = {"n_words": int(len(modal)),
                                        **{k: round(v, 4) for k, v in ci.items()}}
        print(f"[r4] {gk} modal-subset H2: {res[f'{gk}/h2_modal_subset']}")
        # 3. surface features
        from scipy.stats import spearmanr
        feats = ["is_digit", "is_operator", "word_len", "freq", "log_pos"]
        res[f"{gk}/surface_spearman"] = {
            f: round(float(spearmanr(df[f], df["d_qwen"]).statistic), 4)
            for f in feats}
        from numpy.linalg import lstsq
        from scipy.stats import rankdata
        y = rankdata(df["d_qwen"])
        X = np.column_stack([np.ones(len(df))] +
                            [rankdata(df[f]) for f in feats])
        beta, *_ = lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res[f"{gk}/surface_rank_r2"] = round(float(r2), 4)
        print(f"[r4] {gk} surface features: {res[f'{gk}/surface_spearman']} "
              f"rank-R2={res[f'{gk}/surface_rank_r2']}")
    with open("analysis/r4_baselines.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("[r4] wrote analysis/r4_baselines.json")


if __name__ == "__main__":
    main()
