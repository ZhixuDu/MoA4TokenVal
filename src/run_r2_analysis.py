"""R2 analysis (committed before execution; flag rule pre-registered in
DEVIATIONS 2026-08-05):

A. Memorization flags: an item is flagged if (clause 1) any audited rung
   verbatim-matches its SOLUTION probe while that rung's solo (tau=0) correct
   rate on the item is 0 in the sustained data, or (clause 2) any rung verbatim-
   continues the PROBLEM text.
B. Headline re-runs on the unflagged subset: H2 core (both texts) and the
   sustained delta matrix.
C. GSM-Symbolic: caches -> word tables -> H2 (same thresholds).
D. Second-target (t2): caches -> word tables -> H2; plus across-target
   item-level demand correlation (within-generator path variance).
"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.analysis_h import h2_distinct_axis
from src.build_cache import build_cache

AUDIT_RUNGS = ["qwen0.5b", "qwen1.5b", "qwen7b", "qwen72b",
               "olmo1b", "olmo7b", "olmo32b"]
SOLO_RUNGS = {"qwen0.5b", "qwen1.5b", "qwen7b", "qwen32b"}
CORE = ["gsm8k", "math500", "humaneval"]


def build_flags():
    solo_zero = {}
    for rk in SOLO_RUNGS:
        p = Path(f"sustained/verified/{rk}")
        for ds in CORE:
            f = p / f"{ds}.jsonl"
            if not f.exists():
                continue
            for line in open(f):
                r = json.loads(line)
                if r["t_frac"] == 0.0:
                    solo_zero[(rk, r["item_id"])] = (r["n_correct"] == 0)
    flagged = set()
    detail = {"clause1": 0, "clause2": 0}
    for rk in AUDIT_RUNGS:
        for ds in CORE:
            f = Path(f"audit/{rk}/{ds}.jsonl")
            if not f.exists():
                continue
            for line in open(f):
                r = json.loads(line)
                if not r["match"]:
                    continue
                if r["probe"] == "problem":
                    flagged.add(r["item_id"])
                    detail["clause2"] += 1
                elif r["probe"] == "solution" and solo_zero.get(
                        (rk, r["item_id"]), False):
                    flagged.add(r["item_id"])
                    detail["clause1"] += 1
    return flagged, detail


def h2_on(word_dir, gk, datasets, exclude=None, n=2000):
    frames = []
    for ds in datasets:
        p = Path(word_dir) / gk / f"{ds}.parquet"
        if not p.exists():
            return None
        df = pd.read_parquet(p)
        if exclude:
            df = df[~df["item_id"].isin(exclude)]
        frames.append(df)
    return h2_distinct_axis(pd.concat(frames, ignore_index=True), n=n)


def main():
    out = {}
    # A + B: flags and unflagged re-runs
    flagged, detail = build_flags()
    out["flags"] = {"n_flagged_items": len(flagged), **detail}
    print(f"[r2a] flagged items: {len(flagged)} ({detail})")
    for gk in ("qwen72b", "llama70b"):
        full = h2_on("analysis/word_table", gk, CORE)
        clean = h2_on("analysis/word_table", gk, CORE, exclude=flagged)
        out[f"h2_core_{gk}"] = {"full": full, "unflagged": clean}
        print(f"[r2a] H2 core {gk}: full={full['est']:.4f} "
              f"unflagged={clean['est']:.4f}")
    # sustained matrix on unflagged
    from src.run_sustained_analysis import build_delta_frame
    delta = build_delta_frame()
    d2 = delta[~delta["item_id"].isin(flagged)]
    mat = d2.groupby(["rung", "t_frac"])["delta"].mean().unstack().round(4)
    out["sustained_unflagged_matrix"] = mat.to_dict()
    print("[r2a] sustained unflagged Δ(0.5b, τ=.25):",
          round(mat.loc["qwen0.5b", 0.25], 4))

    # C: GSM-Symbolic
    for lad in ("qwen", "olmo", "probe"):
        for gk in ("qwen72b", "llama70b"):
            try:
                build_cache("tf", lad, gk, "gsm_symbolic", "cache")
            except Exception as e:                       # noqa: BLE001
                print(f"[r2a] sym cache {lad}/{gk}: {type(e).__name__}: {e}")
    import subprocess
    for gk in ("qwen72b", "llama70b"):
        subprocess.run([sys.executable, "-m", "src.build_word_table",
                        "--generator-key", gk, "--datasets", "gsm_symbolic"],
                       check=True)
        r = h2_on("analysis/word_table", gk, ["gsm_symbolic"])
        out[f"h2_symbolic_{gk}"] = r
        if r:
            print(f"[r2a] H2 gsm_symbolic {gk}: {r['est']:.4f} "
                  f"[{r['lo']:.4f},{r['hi']:.4f}]")

    # D: second targets
    for lad in ("qwen", "olmo", "probe"):
        for gk in ("qwen72b", "llama70b"):
            for ds in CORE:
                try:
                    build_cache("tf-t2", lad, gk, ds, "cache-t2")
                except Exception as e:                   # noqa: BLE001
                    print(f"[r2a] t2 cache {lad}/{gk}/{ds}: "
                          f"{type(e).__name__}")
    for gk in ("qwen72b", "llama70b"):
        subprocess.run([sys.executable, "-m", "src.build_word_table",
                        "--generator-key", gk, "--cache", "cache-t2",
                        "--pools", "pools-t2",
                        "--out", "analysis/word_table_t2"], check=False)
        r = h2_on("analysis/word_table_t2", gk, CORE)
        out[f"h2_t2_{gk}"] = r
        if r:
            print(f"[r2a] H2 second-target {gk}: {r['est']:.4f} "
                  f"[{r['lo']:.4f},{r['hi']:.4f}]")
        # across-target item-level demand correlation (path variance)
        try:
            a = pd.concat([pd.read_parquet(f"analysis/word_table/{gk}/{d}.parquet")
                           for d in CORE])
            b = pd.concat([pd.read_parquet(f"analysis/word_table_t2/{gk}/{d}.parquet")
                           for d in CORE])
            am = a.groupby("item_id")["d_qwen"].mean()
            bm = b.groupby("item_id")["d_qwen"].mean()
            j = pd.concat([am, bm], axis=1, join="inner")
            from scipy.stats import spearmanr
            out[f"t2_item_corr_{gk}"] = round(float(
                spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic), 4)
            print(f"[r2a] across-target item corr {gk}: "
                  f"{out[f't2_item_corr_{gk}']} (n={len(j)})")
        except Exception as e:                           # noqa: BLE001
            print(f"[r2a] t2 corr {gk}: {type(e).__name__}")

    with open("analysis/r2_results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("[r2a] wrote analysis/r2_results.json")


if __name__ == "__main__":
    main()
