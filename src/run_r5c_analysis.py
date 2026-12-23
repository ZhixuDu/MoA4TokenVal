"""R5-C analysis (committed before the Falcon TF data exists).

Third-ladder replication: word-level Falcon3 demand joined onto the existing
word tables; pairwise H2-style partial Spearman for (qwen, falcon) and
(olmo, falcon) under the registered controls.

Pre-registered bars (DEVIATIONS 2026-08-22): each pair pooled core partial
rho >= 0.20 AND rho > 0 on every core dataset, per generator text.

Output: analysis/r5c_results.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.align import word_spans, aggregate_to_words   # noqa: E402
from src.analysis_h import H2_CONTROLS                 # noqa: E402
from src.demand import demand_rung                     # noqa: E402
from src.stats import partial_spearman_ci              # noqa: E402

CORE = ["gsm8k", "math500", "humaneval"]
GENS = ["qwen72b", "llama70b"]
PAIRS = {"qwen_falcon": ("d_qwen", "d_falcon"),
         "olmo_falcon": ("d_olmo", "d_falcon"),
         "qwen_olmo_ref": ("d_qwen", "d_olmo")}


def falcon_words(gk, ds):
    cache = pd.read_parquet(f"cache/falcon/{gk}/{ds}.parquet")
    cache["d_falcon"] = demand_rung(cache, "falcon", "argmax").values
    texts = {}
    for line in open(f"pools/{ds}.jsonl"):
        p = json.loads(line)
        g = p["gen"].get(gk)
        if g:
            texts[p["item_id"]] = g["text"]
    rows = []
    for iid, g in cache.groupby("item_id"):
        text = texts.get(iid)
        if text is None:
            continue
        spans = word_spans(text)
        if not spans:
            continue
        agg = aggregate_to_words(g, spans, "d_falcon", "max").reset_index()
        agg["item_id"] = iid
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def main():
    out = {}
    for gk in GENS:
        frames = []
        for ds in CORE:
            fw = falcon_words(gk, ds)
            wt = pd.read_parquet(f"analysis/word_table/{gk}/{ds}.parquet")
            j = wt.merge(fw, on=["item_id", "word_idx"], how="inner")
            j["dataset"] = ds
            frames.append(j)
            print(f"[r5c] {gk}/{ds}: {len(j)} words joined", flush=True)
        pool = pd.concat(frames, ignore_index=True)
        g = {"n_words": int(len(pool))}
        ctrl = list(H2_CONTROLS)
        for name, (x, y) in PAIRS.items():
            r = partial_spearman_ci(pool, x, y, ctrl, n=2000)
            per_ds = {ds: round(float(
                partial_spearman_ci(d, x, y, ctrl, n=200)["est"]), 4)
                for ds, d in pool.groupby("dataset")}
            r["per_dataset"] = per_ds
            if name != "qwen_olmo_ref":
                r["pass"] = bool(r["est"] >= 0.20
                                 and all(v > 0 for v in per_ds.values()))
            g[name] = r
            print(f"[r5c] {gk} {name}: {r['est']:.4f} "
                  f"[{r['lo']:.4f},{r['hi']:.4f}] {per_ds} "
                  f"pass={r.get('pass')}", flush=True)
        out[gk] = g
    out["R5C_pass"] = bool(all(
        out[gk][p]["pass"] for gk in GENS
        for p in ("qwen_falcon", "olmo_falcon")))
    print(f"[r5c] R5C_pass={out['R5C_pass']}")
    Path("analysis").mkdir(exist_ok=True)
    json.dump(out, open("analysis/r5c_results.json", "w"), indent=2,
              default=float)
    print("[r5c] wrote analysis/r5c_results.json")


if __name__ == "__main__":
    main()
