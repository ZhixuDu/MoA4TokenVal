"""CPU verification of sustained-switch rollouts (CPU environment).

full answer = verified_text[:char_t] + completion → checker. Output
sustained/verified/<model_key>/<dataset>.jsonl with n_correct of 16.
"""
import argparse
import json
from pathlib import Path

from src.verifiers import verify

DATASETS = ["gsm8k", "math500", "humaneval"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--rollouts", default="sustained/rollouts")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--out", default="sustained/verified")
    args = ap.parse_args()

    golds, verified_text = {}, {}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            golds[it["item_id"]] = (it["dataset"], it["gold"])
    for ds in DATASETS:
        with open(Path(args.pools) / f"{ds}.jsonl") as f:
            for line in f:
                p = json.loads(line)
                g = p["gen"].get("qwen72b")
                if g:
                    verified_text[p["item_id"]] = g["text"]

    indir = Path(args.rollouts) / args.model_key
    outdir = Path(args.out) / args.model_key
    outdir.mkdir(parents=True, exist_ok=True)
    for rf in sorted(indir.glob("*.jsonl")):
        ds, n = rf.stem, 0
        with open(rf) as f, open(outdir / f"{ds}.jsonl", "w") as fout:
            for line in f:
                r = json.loads(line)
                dataset, gold = golds[r["item_id"]]
                prefix = verified_text[r["item_id"]][:r["char_t"]]
                corrects = [bool(verify(dataset, gold, prefix + c)[0])
                            for c in r["completions"]]
                fout.write(json.dumps({
                    "item_id": r["item_id"], "char_t": r["char_t"],
                    "t_frac": r["t_frac"], "n": len(corrects),
                    "n_correct": sum(corrects)}) + "\n")
                n += 1
        print(f"[sus_verify] {args.model_key}/{ds}: {n} rows")


if __name__ == "__main__":
    main()
