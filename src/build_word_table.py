"""Assemble the word-level H2 analysis table (spec §4, unit-of-analysis clarification).

Per (generator_key, dataset): join, at word level on each verified text,
  d_qwen  = max Qwen-ladder demand rung over tokens in the word (censoring propagates)
  d_olmo  = max OLMo-ladder demand rung
  s_gen   = summed generator surprisal (-logprob of the generator's own sampled tokens)
  s_cross = summed neutral-probe surprisal (Llama-3.1-8B TF target -logprob)
  log_pos = log1p(word index)
Output: analysis/word_table/<generator_key>/<dataset>.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.align import word_spans, aggregate_to_words
from src.build_cache import LADDER_RUNGS
from src.demand import demand_rung

GEN_TOKENIZERS = {"qwen72b": "Qwen/Qwen2.5-72B-Instruct",
                  "llama70b": "meta-llama/Llama-3.3-70B-Instruct",
                  "qwen3moe": "Qwen/Qwen3-30B-A3B",
                  "smoke": "Qwen/Qwen2.5-1.5B-Instruct"}


def generator_token_spans(tok, text, token_ids):
    """Char spans of the generator's own sampled tokens over its text.

    Fast path: re-encoding the text reproduces token_ids -> offsets mapping.
    Fallback: incremental decode (correct lengths even when re-encoding differs)."""
    ids = list(token_ids)
    special = set(tok.all_special_ids)
    n_trail = 0
    while ids and ids[-1] in special:  # sampled sequences end with EOS
        ids.pop()
        n_trail += 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) == ids:
        # trailing specials get zero-length spans -> map to no word
        tail = [(len(text), len(text))] * n_trail
        return list(enc["offset_mapping"]) + tail, "reencode"
    spans, cursor = [], 0
    for i in range(len(token_ids)):
        # prefix-decode: span end of token i = length of the decoded (i+1)-prefix;
        # robust to byte-level merges that single-token decode would garble
        end = len(tok.decode(token_ids[:i + 1]))
        spans.append((cursor, end))
        cursor = end
    return spans, "incremental"


def word_table_for_item(text, qwen_df, olmo_df, probe_df, gen_spans, gen_lps,
                        criterion="argmax"):
    spans = word_spans(text)
    if not spans:
        return None
    parts = {}
    q = qwen_df.copy()
    q["d"] = demand_rung(q, "qwen", criterion).values
    parts["d_qwen"] = aggregate_to_words(q, spans, "d", "max")
    o = olmo_df.copy()
    o["d"] = demand_rung(o, "olmo", criterion).values
    parts["d_olmo"] = aggregate_to_words(o, spans, "d", "max")
    p = probe_df.copy()
    p["s"] = -p["lp_r0"].astype(float)
    parts["s_cross"] = aggregate_to_words(p, spans, "s", "sum")
    g = pd.DataFrame({"char_s": [s for s, _ in gen_spans],
                      "char_e": [e for _, e in gen_spans],
                      "s": [-lp if lp is not None else np.nan for lp in gen_lps]})
    parts["s_gen"] = aggregate_to_words(g, spans, "s", "sum")
    q["one"] = 1.0
    parts["n_tok_q"] = aggregate_to_words(q, spans, "one", "sum")
    o["one"] = 1.0
    parts["n_tok_o"] = aggregate_to_words(o, spans, "one", "sum")
    df = pd.concat(parts, axis=1, join="inner").reset_index()
    df["log_pos"] = np.log1p(df["word_idx"].astype(float))
    wl = {i: e - s for i, (s, e) in enumerate(spans)}
    df["word_len"] = df["word_idx"].map(wl).astype(float)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator-key", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--out", default="analysis/word_table")
    ap.add_argument("--criterion", default="argmax",
                    choices=["argmax", "p50", "rank5"])
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_TOKENIZERS[args.generator_key])

    pool_dir = Path(args.pools)
    for pf in sorted(pool_dir.glob("*.jsonl")):
        ds = pf.stem
        if args.datasets and ds not in args.datasets:
            continue
        paths = {lad: Path(args.cache) / lad / args.generator_key / f"{ds}.parquet"
                 for lad in ("qwen", "olmo", "probe")}
        if not all(p.exists() for p in paths.values()):
            print(f"[word_table] {ds}: missing cache, skipping")
            continue
        dfs = {lad: pd.read_parquet(p) for lad, p in paths.items()}
        grouped = {lad: dict(tuple(df.groupby("item_id"))) for lad, df in dfs.items()}
        out_rows, dropped, span_fallbacks = [], 0, 0
        with open(pf) as f:
            for line in f:
                pool = json.loads(line)
                gen = pool["gen"].get(args.generator_key)
                iid = pool["item_id"]
                if not gen or any(iid not in grouped[l] for l in grouped):
                    dropped += 1
                    continue
                spans, mode = generator_token_spans(tok, gen["text"],
                                                    gen["token_ids"])
                span_fallbacks += (mode == "incremental")
                wt = word_table_for_item(gen["text"], grouped["qwen"][iid],
                                         grouped["olmo"][iid],
                                         grouped["probe"][iid],
                                         spans, gen["logprobs"],
                                         criterion=args.criterion)
                if wt is None:
                    dropped += 1
                    continue
                wt["item_id"] = iid
                out_rows.append(wt)
        if not out_rows:
            print(f"[word_table] {ds}: no rows")
            continue
        out = pd.concat(out_rows, ignore_index=True)
        outdir = Path(args.out) / args.generator_key
        outdir.mkdir(parents=True, exist_ok=True)
        out.to_parquet(outdir / f"{ds}.parquet")
        print(f"[word_table] {ds}: {len(out)} words from "
              f"{out['item_id'].nunique()} items (dropped {dropped} items, "
              f"span-fallback {span_fallbacks})")


if __name__ == "__main__":
    main()
