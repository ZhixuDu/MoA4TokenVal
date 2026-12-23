"""Build the sustained-switch plan (spec §6). Deterministic: seed 20260730.

Output sustained/plan.jsonl: one row per (item, t): {"item_id", "dataset",
"t_frac", "char_t", "prefix"} with char_t snapped to a word boundary.
"""
import argparse
import json
import random
import re
from pathlib import Path

CORE = ["gsm8k", "math500", "humaneval"]
T_GRID = [0.0, 0.25, 0.5, 0.75, 0.9]
N_PER_DS = 150
SEED = 20260730
GK = "qwen72b"


def snap_to_word_boundary(text, pos):
    """Largest whitespace-following index <= pos (0 allowed)."""
    if pos <= 0:
        return 0
    for m in reversed(list(re.finditer(r"\s+", text[:pos + 1]))):
        return m.end() if m.end() <= pos else m.start()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--out", default="sustained/plan.jsonl")
    ap.add_argument("--n-per-ds", type=int, default=N_PER_DS)
    args = ap.parse_args(argv)

    rng = random.Random(SEED)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(args.out, "w") as fout:
        for ds in CORE:
            items = []
            with open(Path(args.pools) / f"{ds}.jsonl") as f:
                for line in f:
                    p = json.loads(line)
                    if all(p["gen"].get(g) for g in ("qwen72b", "llama70b")):
                        items.append((p["item_id"], p["gen"][GK]["text"]))
            items.sort()
            rng.shuffle(items)
            for item_id, text in items[:args.n_per_ds]:
                for t in T_GRID:
                    char_t = snap_to_word_boundary(text, int(t * len(text)))
                    fout.write(json.dumps({
                        "item_id": item_id, "dataset": ds, "t_frac": t,
                        "char_t": char_t}) + "\n")
                    n_rows += 1
            print(f"[plan] {ds}: {min(len(items), args.n_per_ds)} items")
    print(f"[plan] {n_rows} (item, t) rows -> {args.out}")


if __name__ == "__main__":
    main()
