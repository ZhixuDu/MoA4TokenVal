"""Tables A10 and A11: the ten MATH-500 allocation policies.

Inputs: paper/latency/summary.csv and per_item_projection.csv (projected time and
accuracy, from scripts/project_published_latency.py) and
experiments/live-allocation/summary.csv and paired-differences.csv (logical FLOPs
and paired accuracy differences, from src/analyze_live_allocation.py).
Writes paper/generated/appendix_allocation_{projected,paired}.tex.
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAT, RUN, OUT = ROOT/'paper/latency', ROOT/'experiments/live-allocation', ROOT/'paper/generated'
LABELS = [('small', '0.5B only'), ('target', '72B only'), None,
          ('route_0.5', r'Confidence routing, $\theta=0.5$'),
          ('route_0.8', r'Confidence routing, $\theta=0.8$'),
          ('route_0.95', r'Confidence routing, $\theta=0.95$'),
          ('route_0.99', r'Confidence routing, $\theta=0.99$'),
          ('route_map', 'MoA-map routing'), None,
          ('spec_fixed_16', 'Fixed drafting, 16 tokens'),
          ('spec_dynamic_0.4', 'Adaptive drafting'), ('spec_map', 'MoA-map drafting')]
PAIRS = [('route_map', 'route_0.5', r'Routing, $\theta=0.5$'),
         ('route_map', 'route_0.8', r'Routing, $\theta=0.8$'),
         ('route_map', 'route_0.95', r'Routing, $\theta=0.95$'),
         ('route_map', 'route_0.99', r'Routing, $\theta=0.99$'),
         ('spec_map', 'spec_fixed_16', 'Fixed drafting'),
         ('spec_map', 'spec_dynamic_0.4', 'Adaptive drafting')]


def pm(value, sd):
    return f'${float(value):.2f} \\pm {float(sd):.2f}$'


def main():
    projected = {r['policy']: r for r in csv.DictReader((LAT/'summary.csv').open())}
    observed = {r['policy']: r for r in csv.DictReader((RUN/'summary.csv').open())}
    assert len(projected) == len(observed) == 10
    lines = [r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
             r'Policy & Accuracy (\%) & Projected time (s) & Compute (TFLOPs) \\', r'\midrule']
    for entry in LABELS:
        if entry is None:
            lines.append(r'\midrule'); continue
        policy, label = entry
        p, o = projected[policy], observed[policy]
        lines.append(' & '.join([label, pm(p['accuracy_percent'], p['accuracy_percent_sd']),
                                 pm(p['projected_seconds'], p['projected_mean_bootstrap_sd']),
                                 pm(o['logical_tflops'], o['logical_tflops_sd'])]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT/'appendix_allocation_projected.tex').write_text('\n'.join(lines) + '\n')

    items = pd.read_csv(LAT/'per_item_projection.csv')
    times = {p: g.sort_values('item_id').projected_seconds.to_numpy() for p, g in items.groupby('policy')}
    boot = np.random.default_rng(20260925).integers(0, 500, (2000, 500))
    paired = {(r['oracle'], r['baseline']): r for r in csv.DictReader((RUN/'paired-differences.csv').open())
              if r['metric'] == 'accuracy_percent'}
    lines = [r'\begin{tabular}{@{}lrr@{}}', r'\toprule',
             r'Baseline & $\Delta$ accuracy (pp) & $\Delta$ projected (s) \\', r'\midrule']
    for oracle, baseline, label in PAIRS:
        acc = paired[oracle, baseline]
        delta = times[oracle] - times[baseline]
        lines.append(' & '.join([label, pm(acc['oracle_minus_baseline'], acc['bootstrap_sd']),
                                 pm(delta.mean(), delta[boot].mean(1).std(ddof=1))]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT/'appendix_allocation_paired.tex').write_text('\n'.join(lines) + '\n')
    s = {p: observed[p] for p in ['spec_map', 'spec_fixed_16']}
    drafted = {p: int(s[p]['drafted_tokens']) for p in s}
    print('Draft tokens: map', drafted['spec_map'], 'fixed', drafted['spec_fixed_16'],
          f"reduction {100*(1-drafted['spec_map']/drafted['spec_fixed_16']):.1f}%")
    print('Wrote', OUT/'appendix_allocation_projected.tex', 'and', OUT/'appendix_allocation_paired.tex')


if __name__ == '__main__':
    main()
