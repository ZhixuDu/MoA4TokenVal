"""Export the plotted estimates for Figures 4 and 6 from analysis/*.json.

paper/generated/agreement.csv (Figure 6): Qwen/OLMo partial Spearman per
benchmark and pooled over the core, for Qwen- and Llama-written references.
paper/generated/figure_metadata.json (Figure 6): verified item counts per benchmark.
paper/generated/handovers.csv (Figure 4): length-sweep accuracy differences with
95% item-bootstrap intervals, and full-suffix pooled differences.
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = ROOT/'paper/generated'
ORDER = ['POOLED_CORE', 'gsm8k', 'math500', 'humaneval', 'mbppplus', 'livecodebench', 'aime',
         'arc_challenge', 'bbh', 'mmlu', 'mmlu_pro', 'hellaswag', 'nq_open']


def J(name):
    return json.loads((ROOT/'analysis'/f'{name}.json').read_text())


rows = []
per_dataset = J('expanded_h2')['per_dataset']
for gen in ['qwen72b', 'llama70b']:
    for ds in ORDER:
        v = J('results_'+gen)['h2']['POOLED_CORE'] if ds == 'POOLED_CORE' else per_dataset[ds][gen]
        rows.append(dict(generator=gen, dataset=ds, est=v['est'], lo=v['lo'], hi=v['hi']))
pd.DataFrame(rows).to_csv(O/'agreement.csv', index=False)

rows = []
length = J('r5_results')['length_sweep']
suffix = J('sustained_results')['h6']['delta_matrix']
for model in ['qwen0.5b', 'qwen1.5b', 'qwen7b', 'qwen32b']:
    for L, v in length.get(model, {}).get('curve', {}).items():
        rows.append(dict(experiment='length', model=model, x=str(int(L)), est=v['est'], lo=v['lo'], hi=v['hi']))
    for tau, cells in suffix.items():
        rows.append(dict(experiment='suffix', model=model, x=str(float(tau)), est=cells[model], lo=None, hi=None))
pd.DataFrame(rows).to_csv(O/'handovers.csv', index=False)
print('Wrote agreement.csv and handovers.csv')

# Figure 6 item counts (right column), from the coverage audit.
metadata = dict(sample_sizes=J('numerical_audit')['pools'],
                source='Completed core and extension results; native token counts and pooled handover estimates are in the adjacent CSV files.')
(O/'figure_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
