"""Analyze complete dataset/controller cohorts; never promote pilot results."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def write_csv(path,rows):
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def check_answers(rows,golds,out):
    """Share cached checking between completed cohorts and the final report."""
    import fcntl
    from src.verifier_cache import VerifierCache
    out.mkdir(parents=True,exist_ok=True)
    with (out/'verification.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        vc=VerifierCache(out/'verifier.sqlite')
        try:
            vc.prepare([(r['dataset'],golds[r['item_id']]['gold'],r['text']) for r in rows],workers=8)
            for r in rows:
                r['correct']=vc.get(r['dataset'],golds[r['item_id']]['gold'],r['text'])['ok']
            return vc.verifier_id
        finally:
            vc.close()


def analyze(run,out,datasets):
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['pilot_only']:raise ValueError('Pilot data are excluded from paper analysis.')
    from src.live_allocation import source_items
    golds=source_items()
    allrows=[];missing=[]
    policies=sorted(set(manifest['policies'])|{'target'})
    for ds in datasets:
        from src.live_allocation import dataset_items
        expected={r['item_id'] for r in dataset_items(ds)}
        assert len(expected)=={'math500':500,'gsm8k':1319}[ds]
        for policy in policies:
            rows=[]
            for path in sorted((run/ds).glob(f'batch-*/{policy}.json')):
                group=json.loads(path.read_text())
                for r in group:r['batch_id']=path.parent.name
                rows.extend(group)
            ids=[r['item_id'] for r in rows]
            if len(ids)!=len(set(ids)):raise ValueError(f'Duplicate IDs in {ds}/{policy}')
            if set(ids)!=expected:
                missing.append(dict(dataset=ds,policy=policy,present=len(ids),expected=len(expected)))
            allrows.extend(rows)
    out.mkdir(parents=True,exist_ok=True)
    if missing:
        (out/'incomplete.json').write_text(json.dumps(missing,indent=2)+'\n')
        raise ValueError(f'Full-dataset analysis is not ready: {missing}')
    baseline_note=run.parent/'BASELINES.md'
    if baseline_note.exists():shutil.copy2(baseline_note,out/'BASELINES.md')
    fingerprint=check_answers(allrows,golds,out)
    summaries=[];contrasts=[];curves=[]
    rng=np.random.default_rng(20260924)
    for ds in datasets:
        groups={policy:sorted([r for r in allrows if r['dataset']==ds and r['policy']==policy],key=lambda r:r['item_id'])
                for policy in policies}
        n=len(groups['target']);boots=rng.integers(0,n,(2000,n))
        target_mean_time=np.mean([r['elapsed_s'] for r in groups['target']])
        last_budget=max(2.,1.01*max(r['elapsed_s'] for policy,rows in groups.items()
            if policy=='target' or policy.startswith('spec_') for r in rows)/target_mean_time)
        arrays={}
        for policy,rows in groups.items():
            values=dict(accuracy_percent=np.array([100*float(r['correct']) for r in rows]),
                latency_s=np.array([r['elapsed_s'] for r in rows]),
                logical_tflops=np.array([r['logical_flops']/1e12 for r in rows]),
                padded_tflops=np.array([r['padded_flops']/1e12 for r in rows]),
                output_tokens=np.array([r['output_tokens'] for r in rows]),
                target_calls=np.array([r['target_ledger']['calls'] for r in rows]),
                small_calls=np.array([r['small_ledger']['calls'] for r in rows]))
            arrays[policy]=values
            rec=dict(dataset=ds,policy=policy,n=n)
            for name,a in values.items():
                rec[name]=float(a.mean());rec[name+'_sd']=float(a[boots].mean(1).std(ddof=1))
            rec['target_ids_identical_percent']=100*np.mean([r.get('target_ids_identical',policy=='target') for r in rows])
            rec['map_unavailable_steps']=sum(r.get('map_unavailable_steps',0) for r in rows)
            rec['map_bit_disagreements']=sum(r.get('map_bit_disagreements',0) for r in rows)
            rec['drafted_tokens']=sum(r.get('drafted_tokens',0) for r in rows)
            rec['accepted_tokens']=sum(r.get('accepted_tokens',0) for r in rows)
            rec['length_capped_responses']=sum(r['finish_reason']=='length' for r in rows)
            rec['responses_with_map_fallback']=sum(r.get('map_unavailable_steps',0)>0 for r in rows)
            summaries.append(rec)
            # A common time allowance per item, normalized by this dataset's
            # mean target-only latency. Unfinished responses count as unsolved.
            for budget in np.linspace(0,last_budget,101):
                solved=values['accuracy_percent']*(values['latency_s']<=budget*target_mean_time)
                curves.append(dict(dataset=ds,policy=policy,budget_target_mean_multiple=float(budget),
                    budget_seconds=float(budget*target_mean_time),correct_completed_percent=float(solved.mean()),
                    bootstrap_sd=float(solved[boots].mean(1).std(ddof=1))))
        for oracle,baseline in [('route_map',p) for p in policies if p.startswith('route_') and p!='route_map']+[
                ('spec_map',p) for p in policies if p.startswith('spec_') and p!='spec_map']:
            for metric in ['accuracy_percent','latency_s','logical_tflops','padded_tflops']:
                d=arrays[oracle][metric]-arrays[baseline][metric]
                contrasts.append(dict(dataset=ds,oracle=oracle,baseline=baseline,metric=metric,
                    oracle_minus_baseline=float(d.mean()),bootstrap_sd=float(d[boots].mean(1).std(ddof=1))))
    write_csv(out/'summary.csv',summaries);write_csv(out/'paired-differences.csv',contrasts)
    write_csv(out/'budget-curves.csv',curves)
    with (out/'scored-items.jsonl').open('w') as f:
        for r in allrows:f.write(json.dumps(r)+'\n')
    metadata=dict(status='complete_for_listed_full_datasets',datasets=datasets,policies=policies,
        verifier_fingerprint=fingerprint,bootstrap=dict(unit='item',replicates=2000,seed=20260924),
        timing='Observed completion time within common-policy batches, on shared GPUs in the same research backend; not production serving latency.',
        oracle='Map acquisition is supplied information, excluded from controller cost. Map-bit disagreements and off-reference fallback are recorded.',
        counter_conventions='For routing, map_bit_disagreements counts cached-small-token mismatches. For spec_map, this legacy field counts verification rounds with draft rejection, including off-reference confidence fallback; it is not a count of erroneous map entries.',
        source_run=str(run),manifest=manifest)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    lines=['# Full-dataset allocation results','',metadata['timing'],'',
        'All uncertainties below are one item-bootstrap standard deviation. Map acquisition is excluded.','',
        '| Dataset | Policy | N | Accuracy (%) | Mean completion time (s) | Logical TFLOPs | Exact target sequence (%) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['dataset']} | {r['policy']} | {r['n']} | {r['accuracy_percent']:.2f} ± {r['accuracy_percent_sd']:.2f} | {r['latency_s']:.2f} ± {r['latency_s_sd']:.2f} | {r['logical_tflops']:.2f} | {r['target_ids_identical_percent']:.2f} |")
    lines += ['', 'Logical matrix-multiplication FLOPs include cache catch-up and model confidence calls. The padding-adjusted count uses the same causal-attention convention; neither count is a hardware-counter measurement of executed FLOPs.',
        '', 'Timing is a single pass on shared GPUs. Item-bootstrap uncertainty does not measure run-to-run hardware contention.',
        '', 'All MATH-500 responses use a 1,024-token output cap. Unfinished responses and failed target answers remain in the denominator. Per-policy truncation counts are recorded in summary.csv.',
        '', 'See paired-differences.csv for all oracle-versus-baseline accuracy, time, and FLOP differences, and budget-curves.csv for the entire completion-under-budget curve.']
    lines += ['', '## Direct comparisons', '']
    for ds in datasets:
        rows={r['policy']:r for r in summaries if r['dataset']==ds}
        lines += [f'### {ds}', '']
        pairs=[('route_map',p) for p in policies if p.startswith('route_') and p!='route_map']+[
            ('spec_map',p) for p in policies if p.startswith('spec_') and p!='spec_map']
        for oracle,baseline in pairs:
            a,b=rows[oracle],rows[baseline]
            d=next(r for r in contrasts if r['dataset']==ds and r['oracle']==oracle and r['baseline']==baseline and r['metric']=='accuracy_percent')
            lines.append(f"- {oracle} versus {baseline}: accuracy difference {d['oracle_minus_baseline']:+.2f} ± {d['bootstrap_sd']:.2f} percentage points; completion-time change {100*(a['latency_s']/b['latency_s']-1):+.1f}%; logical-FLOP change {100*(a['logical_tflops']/b['logical_tflops']-1):+.1f}%.")
        for policy in ['route_map','spec_map']:
            r=rows[policy]
            counter=('cached-small-token mismatches' if policy=='route_map' else 'verification rounds with draft rejection, including off-reference fallback')
            lines.append(f"- {policy}: {r['target_ids_identical_percent']:.2f}% exact target sequences; {r['map_unavailable_steps']} off-reference fallback decisions and {r['map_bit_disagreements']} {counter}. These are included in all quality and cost results.")
        lines += ['']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--datasets',nargs='+',default=['math500','gsm8k'])
    args=ap.parse_args()
    analyze(args.run,args.out,args.datasets)
