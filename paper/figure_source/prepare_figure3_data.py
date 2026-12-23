"""Figure 3 / Table A6 data: per-token sufficient-compute FLOPs for the Qwen, OLMo
and R1-Distill-Qwen panels on Qwen-72B references (GSM8K, MATH-500, HumanEval).

Include unresolved tokens using twice the largest model's prediction FLOPs.

Read saved predictions only. The imputed cost is a convention, not a measured
reproduction cost or a bound. Prefix length is evaluated separately per token.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import json
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'paper/figure3'
sys.path.insert(0, str(ROOT))
from src.architecture_flops import architecture, ArchitectureFlops, COST_MODEL
from src.build_cache import LADDER_RUNGS

FAMILIES = ['qwen', 'olmo', 'r1qwen']
DATASETS = ['gsm8k', 'math500', 'humaneval']
GENERATOR = 'qwen72b'
UNRESOLVED_MULTIPLIER = 2.0
R1_CONFIGS = json.loads((ROOT/'configs/model_architectures_r1.json').read_text())
BASELINE = {(c['family'], c['dataset']): c for c in
            json.loads((OUT/'resolved_baseline.json').read_text())['cells']}


def prompt_lengths(model, dataset):
    values = {}
    with gzip.open(ROOT/f'tf/{model}/{GENERATOR}/{dataset}.jsonl.gz', 'rt') as stream:
        for line in stream:
            head = line[:256]
            iid = re.search(r'"item_id"\s*:\s*"([^"]+)"', head)[1]
            values[iid] = int(re.search(r'"n_prompt_toks"\s*:\s*(\d+)', head)[1])
    return values


def top_share(sorted_costs, percentile):
    """Fractional inclusion of a boundary token, as in a cumulative curve."""
    count = len(sorted_costs)*percentile/100
    whole = int(count)
    partial = sorted_costs[:whole].sum() + (count-whole)*sorted_costs[whole]
    return float(100*partial/sorted_costs.sum())


def cell(job):
    family, dataset = job
    ladder = LADDER_RUNGS[family]
    columns = ['item_id', 'pos'] + [f'am_r{k}' for k in range(len(ladder))]
    frame = pd.read_parquet(ROOT/f'cache/{family}/{GENERATOR}/{dataset}.parquet',
                            columns=columns)
    matches = frame[columns[2:]].to_numpy(bool).T
    costs = []
    for model, _ in ladder:
        lengths = frame.item_id.map(prompt_lengths(model, dataset)).to_numpy(float)
        assert np.isfinite(lengths).all()
        arch = (ArchitectureFlops.from_config(R1_CONFIGS[model]['config'])
                if model in R1_CONFIGS else architecture(model))
        costs.append(arch.body + arch.logits + arch.attention*(lengths+frame.pos.to_numpy()))
    costs = np.array(costs)
    resolved = matches.any(axis=0)
    selected = np.where(matches, costs, np.inf).argmin(axis=0)
    assert np.array_equal(selected[resolved], matches.argmax(axis=0)[resolved])
    largest = max(range(len(ladder)), key=lambda i: ladder[i][1])
    assert np.all(costs[largest] >= costs)

    assigned = np.empty(len(frame), dtype=float)
    assigned[resolved] = costs[selected[resolved], np.flatnonzero(resolved)]
    assigned[~resolved] = UNRESOLVED_MULTIPLIER*costs[largest, ~resolved]
    assert np.isfinite(assigned).all() and np.all(assigned > 0)
    assert np.array_equal(assigned[~resolved]/UNRESOLVED_MULTIPLIER,
                          costs[largest, ~resolved])
    measured_total = float(assigned[resolved].sum())
    imputed_total = float(assigned[~resolved].sum())
    total = float(assigned.sum())
    assert np.isclose(total, measured_total+imputed_total, rtol=1e-14)

    distribution = []
    for k, (model, size) in enumerate(ladder):
        n = int(np.sum(resolved & (selected == k)))
        distribution.append(dict(family=family, dataset=dataset, rung=k, model=model,
                                 size=size, tokens=n, percent=100*n/len(frame)))
    unresolved = int((~resolved).sum())
    distribution.append(dict(family=family, dataset=dataset, rung=len(ladder),
                             model='unresolved', size=None, tokens=unresolved,
                             percent=100*unresolved/len(frame)))
    assert abs(sum(d['percent'] for d in distribution)-100) < 1e-10

    previous = BASELINE[family, dataset]
    for key, value in dict(n_tokens=len(frame), n_resolved=int(resolved.sum()),
                           smallest_percent=distribution[0]['percent'],
                           unresolved_percent=100*unresolved/len(frame),
                           total_flops=measured_total).items():
        assert np.isclose(value, previous[key], rtol=1e-12, atol=1e-10), (family, dataset, key)
    resolved_values = np.sort(assigned[resolved])[::-1]
    for p in (1, 10):
        assert np.isclose(top_share(resolved_values, p), previous[f'top_{p}_percent_flops'],
                          rtol=1e-12)

    reference_items = set(pd.read_parquet(
        ROOT/f'cache/qwen/{GENERATOR}/{dataset}.parquet', columns=['item_id']).item_id)
    assert set(frame.item_id) == reference_items
    values = np.sort(assigned)[::-1]
    xx = np.r_[0, np.arange(1, len(values)+1)]/len(values)*100
    yy = np.r_[0, np.cumsum(values)]/total*100
    assert np.all(np.diff(yy) >= 0) and np.isclose(yy[-1], 100)
    x = np.unique(np.r_[0, np.geomspace(.1, 100, 1800), 1, 10, 100])
    curve = pd.DataFrame(dict(family=family, dataset=dataset, token_percent=x,
                              cost_percent=np.interp(x, xx, yy)))
    observed = dict(family=family, dataset=dataset, n_tokens=len(frame),
                    n_resolved=int(resolved.sum()), n_unresolved=unresolved,
                    n_items=len(reference_items), smallest_percent=distribution[0]['percent'],
                    unresolved_percent=100*unresolved/len(frame), largest_model=ladder[largest][0],
                    resolved_flops=measured_total, imputed_flops=imputed_total,
                    total_flops=total, imputed_share_percent=100*imputed_total/total,
                    token_denominator='all reference tokens')
    for p in (1, 10):
        share = float(np.interp(p, xx, yy))
        assert np.isclose(share, top_share(values, p), rtol=1e-12)
        observed[f'top_{p}_percent_flops'] = share
    print(f'{family}/{dataset}: top 1% = {observed["top_1_percent_flops"]:.2f}%; '
          f'top 10% = {observed["top_10_percent_flops"]:.2f}%; '
          f'imputed share = {observed["imputed_share_percent"]:.2f}%', flush=True)
    return distribution, curve, observed


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(cell, [(f, d) for f in FAMILIES for d in DATASETS]))
    pd.DataFrame([v for dist, _, _ in result for v in dist]).to_csv(OUT/'distributions.csv', index=False)
    pd.concat([curve for _, curve, _ in result], ignore_index=True).to_csv(OUT/'curves.csv', index=False)
    report = dict(generator=GENERATOR, cost_model=COST_MODEL,
                  unresolved_cost='2 * largest-model prediction FLOPs at the token prefix',
                  unresolved_multiplier=UNRESOLVED_MULTIPLIER,
                  token_denominator='all reference tokens',
                  cost_denominator='resolved measured FLOPs plus unresolved imputed FLOPs',
                  resolved_component_matches_previous_figure=True,
                  same_reference_items_across_panels=True,
                  cells=[row for _, _, row in result])
    (OUT/'validation-data.json').write_text(json.dumps(report, indent=2)+'\n')
    pd.DataFrame(report['cells']).to_csv(OUT/'summary.csv', index=False)
