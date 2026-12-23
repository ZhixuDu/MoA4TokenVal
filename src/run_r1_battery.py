"""R1 gate (revision plan): H2 under the expanded control battery, plus the
Rho-1-style excess-loss test. Logged pre-outcome in DEVIATIONS (2026-08-05).

Controls added on top of the pre-registered set:
- freq: unigram Zipf frequency of the word (wordfreq 'en'); OOV -> 0.
- ent_probe: word-summed truncated entropy of the neutral Llama-3.1-8B probe.
- ent_strong: word-summed truncated entropy of Qwen-72B (strong-model entropy;
  on Qwen text this equals generator entropy, on Llama text it is a strong
  foreign model's entropy -- stated in the paper).
Excess-loss battery (the "expensive relabeling?" test): EL per ladder =
word-summed (lp_top - lp_bottom); H2 partialled ADDITIONALLY on EL_qwen and
EL_olmo. If cross-family agreement survives its own ladders' loss-gap signals,
demand is not reducible to excess loss.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from wordfreq import zipf_frequency

from src.align import word_spans, aggregate_to_words
from src.build_cache import LADDER_RUNGS
from src.demand import demand_rung
from src.stats import item_bootstrap, partial_spearman

CORE = ["gsm8k", "math500", "humaneval"]
TOP = {"qwen": len(LADDER_RUNGS["qwen"]) - 1, "olmo": len(LADDER_RUNGS["olmo"]) - 1}


def item_frame(text, dfs, gen_spans, gen_lps):
    spans = word_spans(text)
    if not spans:
        return None
    parts = {}
    for lad in ("qwen", "olmo"):
        d = dfs[lad].copy()
        d["d"] = demand_rung(d, lad, "argmax").values
        parts[f"d_{lad}"] = aggregate_to_words(d, spans, "d", "max")
        d["el"] = (d[f"lp_r{TOP[lad]}"] - d["lp_r0"]).astype(float)
        parts[f"el_{lad}"] = aggregate_to_words(d, spans, "el", "sum")
    p = dfs["probe"].copy()
    p["s"] = -p["lp_r0"].astype(float)
    parts["s_cross"] = aggregate_to_words(p, spans, "s", "sum")
    p["ent"] = p["ent_r0"].astype(float)
    parts["ent_probe"] = aggregate_to_words(p, spans, "ent", "sum")
    q = dfs["qwen"].copy()
    q["ent"] = q[f"ent_r{TOP['qwen']}"].astype(float)
    parts["ent_strong"] = aggregate_to_words(q, spans, "ent", "sum")
    g = pd.DataFrame({"char_s": [s for s, _ in gen_spans],
                      "char_e": [e for _, e in gen_spans],
                      "s": [-lp if lp is not None else np.nan for lp in gen_lps]})
    parts["s_gen"] = aggregate_to_words(g, spans, "s", "sum")
    df = pd.concat(parts, axis=1, join="inner").reset_index()
    df["log_pos"] = np.log1p(df["word_idx"].astype(float))
    wl = {i: e - s for i, (s, e) in enumerate(spans)}
    df["word_len"] = df["word_idx"].map(wl).astype(float)
    words = {i: text[s:e] for i, (s, e) in enumerate(spans)}
    df["freq"] = df["word_idx"].map(
        lambda i: zipf_frequency(words[i].strip(".,;:()[]{}"), "en"))
    return df


def build(generator_key):
    from transformers import AutoTokenizer
    from src.build_word_table import GEN_TOKENIZERS, generator_token_spans
    tok = AutoTokenizer.from_pretrained(GEN_TOKENIZERS[generator_key])
    frames = []
    for ds in CORE:
        dfs = {lad: pd.read_parquet(f"cache/{lad}/{generator_key}/{ds}.parquet")
               for lad in ("qwen", "olmo", "probe")}
        grouped = {lad: dict(tuple(df.groupby("item_id")))
                   for lad, df in dfs.items()}
        for line in open(f"pools/{ds}.jsonl"):
            pool = json.loads(line)
            g = pool["gen"].get(generator_key)
            iid = pool["item_id"]
            if not g or any(iid not in grouped[l] for l in grouped):
                continue
            spans, _ = generator_token_spans(tok, g["text"], g["token_ids"])
            f = item_frame(g["text"], {l: grouped[l][iid] for l in grouped},
                           spans, g["logprobs"])
            if f is None:
                continue
            f["item_id"] = iid
            f["dataset"] = ds
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


BATTERIES = {
    "preregistered": ["s_gen", "s_cross", "log_pos"],
    "full": ["s_gen", "s_cross", "log_pos", "word_len", "freq",
             "ent_probe", "ent_strong"],
    "full_plus_EL": ["s_gen", "s_cross", "log_pos", "word_len", "freq",
                     "ent_probe", "ent_strong", "el_qwen", "el_olmo"],
}


def main():
    out = {}
    for gk in ("qwen72b", "llama70b"):
        df = build(gk)
        print(f"[R1] {gk}: {len(df)} words / {df['item_id'].nunique()} items")
        for bname, ctrl in BATTERIES.items():
            ci = item_bootstrap(
                df, lambda d, c=ctrl: partial_spearman(
                    d["d_qwen"].values, d["d_olmo"].values,
                    [d[x].values for x in c]), n=2000)
            out[f"{gk}/{bname}"] = {k: round(v, 4) for k, v in ci.items()}
            print(f"[R1] {gk} {bname}: {out[f'{gk}/{bname}']}")
        # how well does excess loss alone predict demand? (relabeling check)
        from scipy.stats import spearmanr
        out[f"{gk}/EL_predicts_demand"] = {
            "qwen": round(float(spearmanr(df["el_qwen"], df["d_qwen"]).statistic), 4),
            "olmo": round(float(spearmanr(df["el_olmo"], df["d_olmo"]).statistic), 4)}
        print(f"[R1] {gk} EL~demand: {out[f'{gk}/EL_predicts_demand']}")
    with open("analysis/r1_battery.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    gate = min(out["qwen72b/full_plus_EL"]["est"], out["llama70b/full_plus_EL"]["est"])
    print(f"[R1] GATE: min full_plus_EL estimate = {gate} "
          f"({'PASS' if gate >= 0.10 else 'STOP — headline dead'})")


if __name__ == "__main__":
    main()
