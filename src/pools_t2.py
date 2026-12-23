"""Second verified target per item (revision R2.11): the SECOND-earliest correct
sample from the existing K=4 refs — zero new generation. Emits pools-t2/ in the
standard pools format (items lacking a second correct sample are dropped and
counted)."""
import argparse
import json
from pathlib import Path

from src.build_pools import GENERATORS
from src.verifiers import verify

CORE = ["gsm8k", "math500", "humaneval"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--out", default="pools-t2")
    args = ap.parse_args()

    golds = {}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            golds.setdefault(it["dataset"], {})[it["item_id"]] = it["gold"]

    Path(args.out).mkdir(exist_ok=True)
    for ds in CORE:
        refs = {}
        for g in GENERATORS:
            with open(Path(args.refs) / g / f"{ds}.jsonl") as f:
                refs[g] = {json.loads(l)["item_id"]: json.loads(l)["samples"]
                           for l in open(Path(args.refs) / g / f"{ds}.jsonl")}
        n_out = n_drop = 0
        with open(Path(args.out) / f"{ds}.jsonl", "w") as fout:
            for iid, gold in golds[ds].items():
                entry = {"item_id": iid, "gen": {}}
                any_t2 = False
                for g in GENERATORS:
                    samples = refs[g].get(iid)
                    t2 = None
                    if samples:
                        correct = [s for s in sorted(samples, key=lambda x: x["idx"])
                                   if verify(ds, gold, s["text"])[0]]
                        if len(correct) >= 2:
                            t2 = correct[1]
                    entry["gen"][g] = (None if t2 is None else
                                       {"text": t2["text"],
                                        "sample_idx": t2["idx"],
                                        "token_ids": t2["token_ids"],
                                        "logprobs": t2["logprobs"]})
                    any_t2 = any_t2 or t2 is not None
                if any_t2:
                    fout.write(json.dumps(entry) + "\n")
                    n_out += 1
                else:
                    n_drop += 1
        print(f"[pools_t2] {ds}: {n_out} items with a 2nd verified target "
              f"({n_drop} without)")


if __name__ == "__main__":
    main()
