"""Benchmark coverage (Table A1, Figure 6 item counts) and the two-generator
intersection check of the pooled correlations (Appendix B).

Reads data/items.jsonl, data/items_symbolic.jsonl, pools/*.jsonl and
analysis/word_table/<generator>/<dataset>.parquet. Writes analysis/numerical_audit.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stats import partial_spearman

OUT = ROOT / 'analysis'
CORE = ['gsm8k', 'math500', 'humaneval']


def read_jsonl(path):
    with open(ROOT / path) as f:
        return [json.loads(line) for line in f]


def main():
    out = {}
    counts = Counter(r['dataset'] for r in read_jsonl('data/items.jsonl'))
    out['benchmark_items'] = dict(counts)
    out['symbolic_items'] = len(read_jsonl('data/items_symbolic.jsonl'))
    pools, intersections = {}, {}
    out['pools'] = {}
    for ds in counts:
        rows = read_jsonl(f'pools/{ds}.jsonl')
        pools[ds] = rows
        intersections[ds] = {r['item_id'] for r in rows
                              if all(r['gen'].get(g) for g in ['qwen72b', 'llama70b'])}
        out['pools'][ds] = {
            'attempted': len(rows),
            'qwen_verified': sum(bool(r['gen'].get('qwen72b')) for r in rows),
            'llama_verified': sum(bool(r['gen'].get('llama70b')) for r in rows),
            'intersection': len(intersections[ds])}
    print('Pool coverage read.', flush=True)
    out['correlation_pool_check'] = {}
    for g in ['qwen72b', 'llama70b']:
        fulls, inters = [], []
        for ds in CORE:
            d = pd.read_parquet(ROOT / f'analysis/word_table/{g}/{ds}.parquet')
            fulls.append(d)
            inters.append(d[d.item_id.isin(intersections[ds])])
        res = {}
        for name, dfs in [('generator_verified', fulls), ('two_generator_intersection', inters)]:
            d = pd.concat(dfs, ignore_index=True)
            res[name] = {'n_items': d.item_id.nunique(), 'n_words': len(d),
                         'partial_rho': partial_spearman(d.d_qwen, d.d_olmo,
                                              [d.s_gen, d.s_cross, d.log_pos])}
        out['correlation_pool_check'][g] = res
        print(g, res, flush=True)
    (OUT/'numerical_audit.json').write_text(json.dumps(out, indent=2, default=int)+'\n')
    print('Wrote', OUT/'numerical_audit.json', flush=True)


if __name__ == '__main__':
    main()
