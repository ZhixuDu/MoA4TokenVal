"""A3 prep: convert the full FlexiPatterns dataset (all 6 splits x 100 items) into
our items/pools format so tf_score can ladder-score their generations.

Output: data/items_flexi.jsonl + pools-flexi/flexi_<split>.jsonl (generator key
"flexi"). Also validates that concatenating their `tokens` reproduces `generated`
(escape-artifact check) and stores their per-token layer lists for the join.
"""
import json
from pathlib import Path

import pandas as pd

# Parquet files of the FlexiPatterns-Llama-3-8B-Instruct dataset released with
# FlexiDepth (arXiv 2503.23798), one file per split; override with --src.
SRC = Path("data/FlexiPatterns-Llama-3-8B-Instruct/data")
SPLITS = ["copy", "continue", "summarize", "repeat", "add", "product"]


def main():
    global SRC
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC,
                    help="directory with the FlexiPatterns <split>-*.parquet files")
    SRC = ap.parse_args().src
    Path("pools-flexi").mkdir(exist_ok=True)
    items_out = open("data/items_flexi.jsonl", "w")
    n_mismatch = 0
    for split in SPLITS:
        files = sorted(SRC.glob(f"{split}*.parquet"))
        if not files:
            files = sorted(SRC.glob(f"*{split}*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ds = f"flexi_{split}"
        with open(f"pools-flexi/{ds}.jsonl", "w") as pf:
            for i, row in df.iterrows():
                iid = f"{ds}:{i:05d}"
                text = row["generated"]
                toks = list(row["tokens"])
                layers = [int(x) for x in row["layers"]]
                joined = "".join(toks)
                ok = joined == text
                n_mismatch += (not ok)
                items_out.write(json.dumps({
                    "item_id": iid, "dataset": ds,
                    "prompt": str(row["question"]), "gold": {},
                    "meta": {"split": split}}) + "\n")
                pf.write(json.dumps({
                    "item_id": iid,
                    "gen": {"flexi": {"text": text, "token_ids": [],
                                      "logprobs": [],
                                      "their_tokens": toks,
                                      "their_layers": layers,
                                      "concat_ok": ok}}}) + "\n")
        print(f"[flexi_prep] {ds}: {len(df)} items")
    items_out.close()
    print(f"[flexi_prep] token-concat mismatches: {n_mismatch}")


if __name__ == "__main__":
    main()
