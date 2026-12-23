"""Projected generation latency for the MATH-500 allocation runs (Figure 5,
Tables A10/A11, Appendix E.2). No GPU use or new generation.

Applies an affine timing model anchored to the official Qwen2.5 BF16 vLLM/A100
speed benchmark to the recorded per-response call/position ledgers. This is a
transfer assumption, not a separately calibrated prefill/verification model.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'paper/latency/recorded_statistics.jsonl'
DEFAULT_OUT = ROOT / 'paper/latency'
SOURCE_URL = 'https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html'


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coefficients():
    # Official BF16 vLLM rows, unchanged hardware/settings at all four lengths.
    inputs = np.array([1, 6144, 14336, 30720])
    speeds = {'small': [311.55, 304.79, 290.28, 264.51],
              'target': [31.37, 29.90, 30.10, 27.53]}
    result, source_rows, residuals = {}, [], []
    for model, rates in speeds.items():
        rates = np.asarray(rates)
        total_seconds = 2048 / rates
        a = float(1 / rates[0])
        extra = inputs[1:] - 1
        b = float(max(0, extra @ (total_seconds[1:] - total_seconds[0]) / (extra @ extra)))
        result[model] = {'seconds_per_call': a, 'seconds_per_extra_position': b,
                         'one_pair_slopes': ((total_seconds[1:] - total_seconds[0]) / extra).tolist()}
        predicted = 2048 * a + (inputs - 1) * b
        for p, speed, measured, fitted in zip(inputs, rates, total_seconds, predicted):
            source_rows.append({'model': model, 'input_tokens': int(p), 'output_tokens': 2048,
                'tokens_per_second': float(speed), 'gpu_count': 1 if model == 'small' else 4,
                'precision': 'BF16', 'engine': 'vLLM 0.6.3', 'gpu': 'A100 80GB', 'source': SOURCE_URL})
            residuals.append({'model': model, 'input_tokens': int(p),
                'published_total_seconds': float(measured), 'fitted_total_seconds': float(fitted),
                'relative_error': float((fitted - measured) / measured)})
    return result, source_rows, residuals


def components(record, model, coef, bulk_scale=1.0):
    ledger = record[model + '_ledger']
    calls, positions = int(ledger['calls']), int(ledger['forwarded'])
    assert positions >= calls >= 0
    if not calls:
        assert positions == 0
        return 0.0, 0.0
    # AllocationEngine chunks initial processing at 128 positions. Separate the
    # prompt's work from all remaining cached work, without inventing a trace.
    p = int(record['prompt_tokens'])
    prompt_calls = (p + 127) // 128
    assert calls >= prompt_calls and positions >= p
    a, b = coef['seconds_per_call'], coef['seconds_per_extra_position'] * bulk_scale
    prompt = prompt_calls * a + (p - prompt_calls) * b
    cached = (calls - prompt_calls) * a + (positions - p - calls + prompt_calls) * b
    assert cached >= -1e-10
    return prompt, cached


def projection(record, coef, bulk_scale=1.0, draft_scale=1.0, verification_extra=0.0):
    total = 0.0
    for model in ['small', 'target']:
        prompt, cached = components(record, model, coef[model], bulk_scale)
        total += (prompt + cached) * (draft_scale if model == 'small' else 1.0)
    if record['policy'].startswith('spec_'):
        # Explicit sensitivity parameter, not estimated from published data.
        total += verification_extra * coef['target']['seconds_per_call'] * record['verification_calls']
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    coef, source_rows, residuals = coefficients()
    records = [json.loads(line) for line in args.data.open()]
    assert len(records) == 5000
    assert {r['dataset'] for r in records} == {'math500'}
    policies = sorted({r['policy'] for r in records})
    assert len(policies) == 10
    groups = {p: sorted([r for r in records if r['policy'] == p], key=lambda r: r['item_id']) for p in policies}
    identities = [{r['item_id'] for r in group} for group in groups.values()]
    assert all(len(g) == 500 for g in groups.values())
    assert all(ids == identities[0] and len(ids) == 500 for ids in identities)
    write_csv(out / 'published_benchmarks.csv', source_rows)
    write_csv(out / 'anchor_fit.csv', residuals)
    (out / 'timing_model.json').write_text(json.dumps({
        'status': 'illustrative_external_profile_projection_not_validated_runtime',
        'source': SOURCE_URL, 'coefficients': coef,
        'formula': 'sum_m a_m * calls_m + b_m * (forwarded_m - calls_m)',
        'bulk_coefficient_assumption': 'Transfer marginal long-input request cost to within-call cached positions.',
        'source_output_tokens': 2048, 'reference_hardware': 'A100 80GB, target TP4, draft TP1, batch1',
        'local_profile_used': False, 'recorded_backend_replaced': False,
        'source_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    # Save the sufficient, de-identified statistics so this package reproduces
    # every coordinate without access to prompts, answers, weights, or GPUs.
    keys = ['item_id', 'dataset', 'policy', 'prompt_tokens', 'output_tokens',
            'correct', 'small_ledger', 'target_ledger', 'verification_calls']
    with (out / 'recorded_statistics.jsonl').open('w') as stream:
        for record in records:
            stream.write(json.dumps({k: record[k] for k in keys if k in record}) + '\n')
    rng = np.random.default_rng(20260925)
    boot = rng.integers(0, 500, (2000, 500))
    summaries, items = [], []
    for policy, group in groups.items():
        times = np.array([projection(r, coef) for r in group])
        quality = np.array([r['correct'] for r in group], dtype=float) * 100
        prefills = np.array([sum(components(r, m, coef[m])[0] for m in coef) for r in group])
        summaries.append({'policy': policy, 'n': 500, 'projected_seconds': float(times.mean()),
            'projected_mean_bootstrap_sd': float(times[boot].mean(1).std(ddof=1)),
            'projected_prompt_seconds': float(prefills.mean()),
            'projected_cached_seconds': float((times - prefills).mean()),
            'accuracy_percent': float(quality.mean()),
            'accuracy_percent_sd': float(quality[boot].mean(1).std(ddof=1))})
        for r, t, p in zip(group, times, prefills):
            items.append({'policy': policy, 'item_id': r['item_id'], 'projected_seconds': float(t),
                          'projected_prompt_seconds': float(p), 'correct': bool(r['correct'])})
    write_csv(out / 'summary.csv', summaries)
    write_csv(out / 'per_item_projection.csv', items)
    scenarios = []
    # Explicit broad assumption variations; these are not statistical intervals.
    for bulk, draft, verify in itertools.product([0.0, 0.5, 1.0, 2.0], [0.5, 1.0, 2.0], [0.0, 0.5, 1.0]):
        for policy, group in groups.items():
            value = np.mean([projection(r, coef, bulk, draft, verify) for r in group])
            scenarios.append({'bulk_penalty_multiplier': bulk, 'draft_time_multiplier': draft,
                'extra_verification_call_multiplier': verify, 'policy': policy, 'projected_seconds': float(value)})
    write_csv(out / 'sensitivity.csv', scenarios)
    # Accounting checks include prompt processing exactly once, and validate
    # whole-request vs. phase-decomposed totals for every model and response.
    max_error = 0.0
    for r in records:
        direct = sum(coef[m]['seconds_per_call'] * r[m + '_ledger']['calls'] +
                     coef[m]['seconds_per_extra_position'] * (r[m + '_ledger']['forwarded'] - r[m + '_ledger']['calls']) for m in coef)
        max_error = max(max_error, abs(direct - projection(r, coef)))
    assert max_error < 1e-10
    (out / 'VALIDATION.json').write_text(json.dumps({
        'records': len(records), 'policies': len(policies), 'items_per_policy': 500,
        'same_item_ids_across_policies': True, 'phase_accounting_max_abs_error_seconds': max_error,
        'anchor_fit_max_relative_error': max(abs(r['relative_error']) for r in residuals),
        'anchor_fit_is_not_verification_validation': True,
        'local_gpu_benchmark_used': False,
    }, indent=2) + '\n')
    print(json.dumps({'coefficients': coef, 'summary': summaries}, indent=2))


if __name__ == '__main__':
    main()
