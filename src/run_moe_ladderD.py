"""Cross-ladder agreement on MoE-written text, and ladder-D pairwise agreement.

Two extensions of the H2-style test:
  A. On text written by Qwen3-30B-A3B (MoE), does the Qwen-OLMo agreement hold?
  B. On dense-generator text, does the R1-distilled ladder agree with the
     three direct-answer ladders?

Output: analysis/moe_ladderD.json
"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.align import word_spans, aggregate_to_words
from src.analysis_h import H2_CONTROLS
from src.demand import demand_rung
from src.stats import partial_spearman_ci

CORE = ["gsm8k", "math500", "humaneval"]

def ladder_words(lad, gk, ds, colname):
    c = pd.read_parquet(f"cache/{lad}/{gk}/{ds}.parquet")
    c["d"] = demand_rung(c, lad, "argmax").values
    texts = {}
    for line in open(f"pools/{ds}.jsonl"):
        p = json.loads(line)
        g = p["gen"].get(gk)
        if g:
            texts[p["item_id"]] = g["text"]
    rows = []
    for iid, g in c.groupby("item_id"):
        t = texts.get(iid)
        if t is None: continue
        spans = word_spans(t)
        if not spans: continue
        agg = aggregate_to_words(g, spans, "d", "max").reset_index()
        agg.columns = ["word_idx", colname]
        agg["item_id"] = iid
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)

def main():
    out = {}
    # A: agreement on MoE text (word table for qwen3moe already has d_qwen/d_olmo)
    res = {}
    frames = []
    for ds in CORE:
        wt = pd.read_parquet(f"analysis/word_table/qwen3moe/{ds}.parquet")
        wt["dataset"] = ds
        frames.append(wt)
    pool = pd.concat(frames, ignore_index=True)
    ci = partial_spearman_ci(pool, "d_qwen", "d_olmo", list(H2_CONTROLS), n=2000)
    res["pooled"] = {k: round(float(v), 4) for k, v in ci.items()}
    res["n_words"] = int(len(pool))
    for ds, g in pool.groupby("dataset"):
        c = partial_spearman_ci(g, "d_qwen", "d_olmo", list(H2_CONTROLS), n=500)
        res[ds] = round(float(c["est"]), 4)
    out["moe_text_qwen_olmo"] = res
    print(f"[moe] Qwen-OLMo on MoE text: {res['pooled']['est']:.4f} "
          f"[{res['pooled']['lo']:.4f},{res['pooled']['hi']:.4f}] "
          f"n={res['n_words']} per-ds { {d: res[d] for d in CORE} }", flush=True)

    # B: ladder D vs each dense ladder on dense-generator text
    for gk in ["qwen72b", "llama70b"]:
        frames = []
        for ds in CORE:
            wt = pd.read_parquet(f"analysis/word_table/{gk}/{ds}.parquet")
            r1 = ladder_words("r1qwen", gk, ds, "d_r1")
            j = wt.merge(r1, on=["item_id", "word_idx"], how="inner")
            j["dataset"] = ds
            frames.append(j)
        pool = pd.concat(frames, ignore_index=True)
        row = {"n_words": int(len(pool))}
        for other, col in [("qwen", "d_qwen"), ("olmo", "d_olmo")]:
            ci = partial_spearman_ci(pool, "d_r1", col, list(H2_CONTROLS), n=2000)
            row[f"r1_vs_{other}"] = {k: round(float(v), 4) for k, v in ci.items()}
            print(f"[moe] R1 vs {other} on {gk} text: {ci['est']:.4f} "
                  f"[{ci['lo']:.4f},{ci['hi']:.4f}]", flush=True)
        out[f"ladderD_{gk}"] = row
    json.dump(out, open("analysis/moe_ladderD.json", "w"), indent=2, default=float)
    print("[moe] wrote analysis/moe_ladderD.json")

if __name__ == "__main__":
    main()
