"""H2 on the expanded dataset set (extension, not a registered result).

The registered core (GSM8K, MATH-500, HumanEval) keeps its original numbers;
this reports the same statistic on every dataset that passes the unchanged
60% two-generator gate, so breadth can be shown without touching the
scorecard. Output: analysis/expanded_h2.json
"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analysis_h import H2_CONTROLS
from src.stats import partial_spearman_ci

REGISTERED = ["gsm8k", "math500", "humaneval"]
GENS = ["qwen72b", "llama70b"]

def main():
    out = {"registered_core": REGISTERED, "per_dataset": {}}
    avail = sorted({p.stem for p in Path("analysis/word_table/qwen72b").glob("*.parquet")}
                   & {p.stem for p in Path("analysis/word_table/llama70b").glob("*.parquet")})
    print("[exp-h2] datasets with word tables:", avail, flush=True)
    for ds in avail:
        row = {}
        for gk in GENS:
            wt = pd.read_parquet(f"analysis/word_table/{gk}/{ds}.parquet")
            ci = partial_spearman_ci(wt, "d_qwen", "d_olmo", list(H2_CONTROLS), n=2000)
            row[gk] = {k: round(float(v), 4) for k, v in ci.items()}
            row[f"{gk}_n_words"] = int(len(wt))
        out["per_dataset"][ds] = row
        print(f"[exp-h2] {ds:15s} qwen-text {row['qwen72b']['est']:.4f} "
              f"[{row['qwen72b']['lo']:.4f},{row['qwen72b']['hi']:.4f}]  "
              f"llama-text {row['llama70b']['est']:.4f} "
              f"[{row['llama70b']['lo']:.4f},{row['llama70b']['hi']:.4f}]  "
              f"n={row['qwen72b_n_words']}", flush=True)
    json.dump(out, open("analysis/expanded_h2.json", "w"), indent=2, default=float)
    print("[exp-h2] wrote analysis/expanded_h2.json")

if __name__ == "__main__":
    main()
