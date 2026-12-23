"""Item-cluster bootstrap SD for saved observations; no model inference.
Weighted ranks exactly reproduce resampling whole items, including tied values.
The SD of resampled estimates is a bootstrap standard error, not run-to-run SD.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'work/bootstrap_sd';OUT.mkdir(parents=True,exist_ok=True)

def weighted_partial(prepared,w):
    codes,groups=prepared;N=float(w.sum())
    if N<3:return float('nan')
    R=np.empty((len(w),len(codes)))
    for j,(code,ng) in enumerate(codes):
        mass=np.bincount(code,weights=w,minlength=ng)
        ranks=np.cumsum(mass)-.5*mass+.5
        R[:,j]=(ranks[code]-(N+1)/2)/N
    cov=R.T@(w[:,None]*R)
    resid=cov[:2,:2]-cov[:2,2:]@np.linalg.pinv(cov[2:,2:])@cov[2:,:2]
    den=np.sqrt(max(0,resid[0,0]*resid[1,1]))
    return float(resid[0,1]/den) if den else float('nan')

def correlation_job(job):
    out=OUT/(job['id']+'.json')
    if out.exists():return json.loads(out.read_text())
    t=time.time();d=pd.read_parquet(job['input']);cols=job['cols']
    ids,items=pd.factorize(d.item_id,sort=False);arr=d[cols].to_numpy(float)
    good=np.isfinite(arr).all(1);arr=arr[good];ids=ids[good]
    codes=[]
    for j in range(arr.shape[1]):
        vals,code=np.unique(arr[:,j],return_inverse=True);codes.append((code,len(vals)))
    prep=(codes,ids);w=np.ones(len(arr));est=weighted_partial(prep,w)
    from src.stats import partial_spearman
    plain=partial_spearman(arr[:,0],arr[:,1],[arr[:,j] for j in range(2,arr.shape[1])])
    assert abs(est-plain)<1e-9,(job['id'],est,plain)
    assert abs(est-job['original']['est'])<=job.get('tolerance',.000051),(job['id'],est,job['original'])
    rng=np.random.default_rng(20260729);stats=[]
    for b in range(2000):
        draw=rng.integers(0,len(items),len(items));weights=np.bincount(draw,minlength=len(items))[ids]
        val=weighted_partial(prep,weights)
        if b<2:
            take=np.repeat(np.arange(len(arr)),weights)
            check=partial_spearman(arr[take,0],arr[take,1],[arr[take,j] for j in range(2,arr.shape[1])])
            assert abs(val-check)<1e-9,(job['id'],b,val,check)
        stats.append(val)
    values=np.array(stats);np.save(OUT/(job['id']+'-replicates.npy'),values)
    report=dict(id=job['id'],original=job['original'],est=est,sd=float(np.nanstd(values,ddof=1)),replicates=2000,finite_replicates=int(np.isfinite(values).sum()),n_items=len(items),n_rows=len(arr),seed=20260729,seconds=time.time()-t,unit='item-cluster bootstrap estimates',weighted_rank_equivalence_checked=True)
    out.write_text(json.dumps(report,indent=2)+'\n');print(job['id'],round(report['sd'],6),round(report['seconds'],1),flush=True);return report

def mean_sd(d,value,original,key,seed=20260729):
    t=time.time();g=d.groupby('item_id',sort=False)[value].agg(['sum','count'])
    sums=g['sum'].to_numpy(float);counts=g['count'].to_numpy(float)
    est=float(sums.sum()/counts.sum())
    tolerance=.000501 if key.startswith('scheduling_') else (.000051 if key.startswith(('length_','router_')) else 1e-12)
    assert abs(est-original['est'])<=tolerance,(key,est,original)
    rng=np.random.default_rng(seed);stats=[]
    for b in range(2000):
        draw=rng.integers(0,len(g),len(g));stats.append(sums[draw].sum()/counts[draw].sum())
    values=np.array(stats);np.save(OUT/(key+'-replicates.npy'),values)
    report=dict(id=key,original=original,est=est,sd=float(values.std(ddof=1)),replicates=2000,n_items=len(g),n_rows=len(d),seed=seed,seconds=time.time()-t,unit='item-cluster bootstrap estimates')
    (OUT/(key+'.json')).write_text(json.dumps(report,indent=2)+'\n');return report

def main():
    import concurrent.futures
    jobs=json.loads(Path(sys.argv[1]).read_text())
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        futures={pool.submit(correlation_job,j):j['id'] for j in jobs}
        for f in concurrent.futures.as_completed(futures):
            try:f.result()
            except Exception as e:print('FAILED',futures[f],repr(e),flush=True);raise
if __name__=='__main__':main()
