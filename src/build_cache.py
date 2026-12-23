"""Build the per-position x per-rung analysis cache (plan T7, spec §2 "Cache").

Joins ALL rungs of one ladder for one (generator, dataset) cell into a single
parquet at out_root/<ladder>/<generator_key>/<dataset>.parquet, one row per
(item_id, pos). Position = list index within the tf "toks" array.

Per-rung columns (i = rung index in cost order): lp_r{i} (float32 target logprob),
rank_r{i} (int32 TRUE target rank), am_r{i} (bool argmax-match), ent_r{i} (float32
top-20 truncated entropy). Argmax-match means the rung's argmax equals the TARGET
token, i.e. target_rank == 1 — the stored argmax_id is NOT compared against tok_id.

Rows must exist in ALL rungs (inner join on item_id, pos). Dropped counts are
logged; a mismatch fraction >= 1% of the union indicates truncation or missing
items upstream and raises ValueError.

CLI:
  python -m src.build_cache --tf tf --ladder qwen --generator qwen72b \
      --dataset gsm8k --out cache
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Ladder rungs and dense params (billions), in cost order. Shared with src.demand.
LADDER_RUNGS = {
    "qwen": [("qwen0.5b", 0.5), ("qwen1.5b", 1.5), ("qwen3b", 3), ("qwen7b", 7),
             ("qwen14b", 14), ("qwen32b", 32), ("qwen72b", 72)],
    "olmo": [("olmo1b", 1), ("olmo7b", 7), ("olmo13b", 13), ("olmo32b", 32)],
    "falcon": [("falcon1b", 1), ("falcon3b", 3), ("falcon7b", 7),
               ("falcon10b", 10)],
    # Ladder D: long-CoT reasoning ladder (R1-distilled Qwen)
    "r1qwen": [("r1qwen1.5b", 1.5), ("r1qwen7b", 7), ("r1qwen14b", 14),
               ("r1qwen32b", 32)],
    # neutral surprisal probe (spec §4 S_cross) treated as a one-rung ladder so the
    # same cache path works; never used for demand computation
    "probe": [("llama8b-probe", 8)],
}

MAX_MISMATCH_FRAC = 0.01

# tf record layout (see src/tf_score.py):
# [tok_id, char_s, char_e, target_lp, target_rank, argmax_id, ent20, top20_ids, top20_lps]


def _read_rung(path: Path) -> pd.DataFrame:
    """One tf jsonl.gz -> DataFrame(item_id, pos, tok_id, char_s, char_e, lp, rank, am, ent)."""
    item_ids, poss = [], []
    tok_ids, char_ss, char_es, lps, ranks, ams, ents = [], [], [], [], [], [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            iid = rec["item_id"]
            for pos, t in enumerate(rec["toks"]):
                item_ids.append(iid)
                poss.append(pos)
                tok_ids.append(t[0])
                char_ss.append(t[1])
                char_es.append(t[2])
                lps.append(t[3])
                ranks.append(t[4])
                ams.append(t[4] == 1)  # argmax-match == target is rank 1
                ents.append(t[6])
    return pd.DataFrame({
        "item_id": pd.Series(item_ids, dtype=object),
        "pos": np.asarray(poss, dtype=np.int32),
        "tok_id": np.asarray(tok_ids, dtype=np.int32),
        "char_s": np.asarray(char_ss, dtype=np.int32),
        "char_e": np.asarray(char_es, dtype=np.int32),
        "lp": np.asarray(lps, dtype=np.float32),
        "rank": np.asarray(ranks, dtype=np.int32),
        "am": np.asarray(ams, dtype=bool),
        "ent": np.asarray(ents, dtype=np.float32),
    })


def build_cache(tf_root, ladder: str, generator_key: str, dataset: str,
                out_root) -> Path:
    """Join all rungs of `ladder` for (generator_key, dataset) into one parquet.

    Returns the written parquet path. Raises ValueError if the fraction of
    (item_id, pos) keys missing from at least one rung is >= 1%.
    """
    tf_root, out_root = Path(tf_root), Path(out_root)
    rungs = LADDER_RUNGS[ladder]

    frames, key_sets = [], []
    for i, (rung_key, _params) in enumerate(rungs):
        path = tf_root / rung_key / generator_key / f"{dataset}.jsonl.gz"
        if not path.exists():
            raise FileNotFoundError(f"tf file missing for rung {rung_key}: {path}")
        df = _read_rung(path)
        keys = set(zip(df["item_id"], df["pos"]))
        if len(keys) != len(df):
            raise ValueError(
                f"duplicate (item_id, pos) rows in {path} "
                f"({len(df) - len(keys)} dupes) — corrupt or double-appended tf file")
        key_sets.append(keys)
        rename = {c: f"{c}_r{i}" for c in ("lp", "rank", "am", "ent")}
        if i > 0:  # positional metadata kept from the base rung only
            df = df.drop(columns=["tok_id", "char_s", "char_e"])
        frames.append(df.rename(columns=rename))

    union = set().union(*key_sets)
    inter = set.intersection(*key_sets)
    dropped = len(union) - len(inter)
    frac = dropped / len(union) if union else 0.0
    for (rung_key, _), keys in zip(rungs, key_sets):
        miss = len(union) - len(keys)
        if miss:
            print(f"[cache] {ladder}/{generator_key}/{dataset}: rung {rung_key} "
                  f"missing {miss} of {len(union)} (item,pos) rows")
    print(f"[cache] {ladder}/{generator_key}/{dataset}: union={len(union)} "
          f"kept={len(inter)} dropped={dropped} ({frac:.4%})")
    if frac >= MAX_MISMATCH_FRAC:
        raise ValueError(
            f"rung mismatch fraction {frac:.4%} >= {MAX_MISMATCH_FRAC:.0%} for "
            f"{ladder}/{generator_key}/{dataset} ({dropped}/{len(union)} rows "
            f"dropped) — indicates truncation or missing items upstream")

    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on=["item_id", "pos"], how="inner")
    assert len(merged) == len(inter)

    cols = ["item_id", "pos", "tok_id", "char_s", "char_e"]
    for i in range(len(rungs)):
        cols += [f"lp_r{i}", f"rank_r{i}", f"am_r{i}", f"ent_r{i}"]
    merged = (merged[cols]
              .sort_values(["item_id", "pos"], kind="mergesort")
              .reset_index(drop=True))

    out_path = out_root / ladder / generator_key / f"{dataset}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    print(f"[cache] wrote {len(merged)} rows -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tf", default="tf", help="tf root directory")
    ap.add_argument("--ladder", required=True, choices=sorted(LADDER_RUNGS))
    ap.add_argument("--generator", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="cache", help="cache output root")
    args = ap.parse_args(argv)
    build_cache(args.tf, args.ladder, args.generator, args.dataset, args.out)


if __name__ == "__main__":
    main()
