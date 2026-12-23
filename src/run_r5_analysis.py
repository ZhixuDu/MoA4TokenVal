"""Handover-length sweep analysis (Figure 4a, Table A8).

Reads lengthsweep/rollouts, verifies prefix + completion with the standard
checkers, and reports per-length accuracy differences from the 72B control
with item-cluster bootstrap intervals. Writes analysis/r5_results.json."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from src.verifiers import verify
from src.stats import item_bootstrap

CORE = ["gsm8k", "math500", "humaneval"]
L_GRID = [1, 2, 4, 8, 16, 32, 64]


def load_meta():
    golds, texts = {}, {}
    for l in open("data/items.jsonl"):
        it = json.loads(l); golds[it["item_id"]] = (it["dataset"], it["gold"])
    for ds in CORE:
        for l in open(f"pools/{ds}.jsonl"):
            p = json.loads(l); g = p["gen"].get("qwen72b")
            if g: texts[p["item_id"]] = g["text"]
    return golds, texts


def length_sweep(golds, texts, out):
    rows = []
    for ds in CORE:
        p = Path(f"lengthsweep/rollouts/{ds}.jsonl")
        if not p.exists(): continue
        for l in open(p):
            j = json.loads(l); dset, gold = golds[j["item_id"]]
            full = texts[j["item_id"]][:j["char_t"]] + j["completion"]
            rows.append({"item_id": j["item_id"], "dataset": ds, "L": j["L"], "seed": j["seed_idx"],
                         "arm": j["arm"], "ok": bool(verify(dset, gold, full)[0])})
    if not rows: print("[r5] no length-sweep rollouts yet"); return
    df = pd.DataFrame(rows)
    rate = df.groupby(["arm","item_id","L"])["ok"].mean().reset_index()
    ctrl = rate[rate["arm"]=="control"].rename(columns={"ok":"ctrl"}).drop(columns="arm")
    res = {}
    for rk in ["qwen0.5b","qwen1.5b","qwen7b"]:
        sub = rate[rate["arm"]==rk].merge(ctrl, on=["item_id","L"])
        sub["delta"] = sub["ok"] - sub["ctrl"]
        curve = {}
        for L in L_GRID:
            s = sub[sub["L"]==L]
            if len(s)==0: continue
            ci = item_bootstrap(s, lambda d: d["delta"].mean(), n=2000)
            curve[L] = {k: round(v,4) for k,v in ci.items()}
        ests = [curve[L]["est"] for L in L_GRID if L in curve]
        viol = sum(1 for a,b in zip(ests, ests[1:]) if b > a + 1e-9)
        first_bad = next((L for L in L_GRID if L in curve and curve[L]["est"] < -0.05), None)
        res[rk] = {"curve": curve, "monotone_violations_of_6": viol, "first_L_below_-5pp": first_bad}
        print(f"[r5] length {rk}: " + " ".join(f"L{L}:{curve[L]['est']*100:+.1f}" for L in L_GRID if L in curve)
              + f" | viol={viol} first<-5pp at L={first_bad}")
    out["length_sweep"] = res
    out["H9_pass"] = all(v["monotone_violations_of_6"] <= 1 for v in res.values())
    out["H10_pass"] = (res.get("qwen0.5b",{}).get("first_L_below_-5pp") or 99) >= 4


def main():
    golds, texts = load_meta(); out = {}
    length_sweep(golds, texts, out)
    Path("analysis").mkdir(exist_ok=True)
    json.dump(out, open("analysis/r5_results.json","w"), indent=2, default=float)
    print("[r5] wrote analysis/r5_results.json")


if __name__ == "__main__":
    main()
