"""H2 sensitivity: extended controls (word_len, n_tok_q, n_tok_o) per DEVIATIONS.md
entry 2026-07-30. Primary pre-registered H2 unchanged (src/run_analysis.py)."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.stats import partial_spearman_ci

CORE = ["gsm8k", "math500", "humaneval"]
EXT_CONTROLS = ["s_gen", "s_cross", "log_pos", "word_len", "n_tok_q", "n_tok_o"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator-key", required=True)
    ap.add_argument("--boot-n", type=int, default=2000)
    args = ap.parse_args(argv)
    out = {}
    frames = []
    for ds in CORE:
        df = pd.read_parquet(f"analysis/word_table/{args.generator_key}/{ds}.parquet")
        df["dataset"] = ds
        frames.append(df)
        out[ds] = partial_spearman_ci(df, "d_qwen", "d_olmo", EXT_CONTROLS,
                                      n=args.boot_n)
    pooled = pd.concat(frames, ignore_index=True)
    out["POOLED_CORE"] = partial_spearman_ci(pooled, "d_qwen", "d_olmo",
                                             EXT_CONTROLS, n=args.boot_n)
    path = Path(f"analysis/sensitivity_{args.generator_key}.json")
    with open(path, "w") as f:
        json.dump({"controls": EXT_CONTROLS, "h2_ext": out}, f, indent=2,
                  default=float)
    print(json.dumps(out, indent=2, default=float))
    print(f"[sensitivity] wrote {path}")


if __name__ == "__main__":
    main()
