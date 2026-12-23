"""Build verified pools (spec §1): run verifiers over generated references, keep the
earliest-index correct sample per (item, generator). Emits pools/<dataset>.jsonl and
pools/survival.csv.
"""
import argparse
import csv
import json
from pathlib import Path

from src.verifiers import verify

GENERATORS = ("qwen72b", "llama70b", "qwen3moe")


def pick_verified(gold, dataset, samples):
    """Earliest-index sample that verifies; None if none do."""
    for s in sorted(samples, key=lambda x: x["idx"]):
        ok, _ = verify(dataset, gold, s["text"])
        if ok:
            return s
    return None


def build_dataset_pool(dataset, items_by_id, refs_by_gen):
    """refs_by_gen: {gen_key: {item_id: [samples]}} -> (pool_rows, stats)."""
    stats = {g: {"n": 0, "verified": 0} for g in refs_by_gen}
    attempted = {iid for by_id in refs_by_gen.values() for iid in by_id}
    rows = []
    for item_id, gold in items_by_id.items():
        if item_id not in attempted:
            continue
        entry = {"item_id": item_id, "gen": {}}
        for g, by_id in refs_by_gen.items():
            samples = by_id.get(item_id)
            if samples is None:
                entry["gen"][g] = None
                continue
            stats[g]["n"] += 1
            best = pick_verified(gold, dataset, samples)
            if best is None:
                entry["gen"][g] = None
            else:
                stats[g]["verified"] += 1
                entry["gen"][g] = {"text": best["text"], "sample_idx": best["idx"],
                                   "token_ids": best["token_ids"],
                                   "logprobs": best["logprobs"]}
        rows.append(entry)
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--out", default="pools")
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    golds = {}  # dataset -> {item_id: gold}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            golds.setdefault(it["dataset"], {})[it["item_id"]] = it["gold"]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    surv_rows = []
    for ds, items_by_id in golds.items():
        if args.datasets and ds not in args.datasets:
            continue
        refs_by_gen = {}
        for g in GENERATORS:
            rp = Path(args.refs) / g / f"{ds}.jsonl"
            if rp.exists():
                with open(rp) as f:
                    parsed = [json.loads(l) for l in f]
                refs_by_gen[g] = {r["item_id"]: r["samples"] for r in parsed}
        if not refs_by_gen:
            continue
        rows, stats = build_dataset_pool(ds, items_by_id, refs_by_gen)
        n_inter = sum(1 for r in rows
                      if all(r["gen"].get(g) for g in refs_by_gen))
        with open(outdir / f"{ds}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        for g, s in stats.items():
            rate = s["verified"] / s["n"] if s["n"] else 0.0
            surv_rows.append([ds, g, s["n"], s["verified"], round(rate, 4)])
            print(f"[pools] {ds}/{g}: {s['verified']}/{s['n']} = {rate:.1%}")
        surv_rows.append([ds, "intersection", len(rows), n_inter,
                          round(n_inter / len(rows), 4) if rows else 0.0])
        print(f"[pools] {ds}/intersection: {n_inter}/{len(rows)}")

    with open(outdir / "survival.csv", "a") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["dataset", "generator", "n", "verified", "rate"])
        w.writerows(surv_rows)


if __name__ == "__main__":
    main()
