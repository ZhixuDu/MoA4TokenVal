#!/bin/bash
# Alternative success criteria (Table A4 rows "Top-five criterion" and "p>=0.5 criterion").
# Builds word tables under the rank<=5 and p>=0.5 matching rules for both reference
# generators, then recomputes the cross-family partial correlation per criterion.
# Writes analysis/criterion_battery.json. Usage: PYTHON=python bash scripts/run_criterion_battery.sh
set -e
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
for CRIT in rank5 p50; do
  for GK in qwen72b llama70b; do
    "$PYTHON" -m src.build_word_table --generator-key $GK \
      --criterion $CRIT --out analysis/word_table_$CRIT
  done
done
"$PYTHON" - <<'EOF'
import json
import pandas as pd
from src.analysis_h import h2_distinct_axis

DATASETS = ["gsm8k", "math500", "humaneval", "livecodebench", "nq_open"]
CORE = DATASETS[:3]
out = {}
for crit in ("rank5", "p50"):
    for gk in ("qwen72b", "llama70b"):
        frames = {}
        for ds in DATASETS:
            p = f"analysis/word_table_{crit}/{gk}/{ds}.parquet"
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            frames[ds] = df
            out[f"{crit}/{gk}/{ds}"] = h2_distinct_axis(df, n=2000)
        if all(ds in frames for ds in CORE):
            pooled = pd.concat([frames[ds] for ds in CORE], ignore_index=True)
            out[f"{crit}/{gk}/POOLED_CORE"] = h2_distinct_axis(pooled, n=2000)
with open("analysis/criterion_battery.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
for k, v in out.items():
    if "POOLED" in k:
        print(k, {kk: round(vv, 4) for kk, vv in v.items()})
print("wrote analysis/criterion_battery.json")
EOF
echo "criterion battery done"
