"""Resolved-token FLOP concentration and Gini coefficients (Table A5 input).

For each panel (Qwen, OLMo, Falcon), generator (Qwen-72B, Llama-70B) and core
dataset, assigns every resolved token the architecture-derived prediction FLOPs
of its least-cost matching model and summarizes the distribution. Writes
paper/generated/architecture_flops_summary.json and concentration_panels.csv.
Requires cache/<family>/<generator>/*.parquet and tf/<model>/<generator>/*.jsonl.gz.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip,json,re,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.architecture_flops import architecture
from src.build_cache import LADDER_RUNGS
O=ROOT/'paper/generated'
DS=['gsm8k','math500','humaneval']
def prompt_lengths(model,gen,ds):
 p=ROOT/f'tf/{model}/{gen}/{ds}.jsonl.gz';out={}
 with gzip.open(p,'rt') as f:
  for line in f:
   head=line[:256];iid=re.search(r'"item_id"\s*:\s*"([^"]+)"',head)[1]
   n=int(re.search(r'"n_prompt_toks"\s*:\s*(\d+)',head)[1]);out[iid]=n
 return out

def summary(values):
 v=np.sort(values)[::-1];n=len(v)
 x=np.r_[0,np.arange(1,n+1)]/n*100
 y=np.r_[0,np.cumsum(v)]/v.sum()*100
 half=float(np.interp(50,y,x))
 gini=float((n+1)/n-2*np.dot(np.arange(1,n+1),v)/(n*v.sum()))
 return dict(half_cost_token_percent=half,gini=gini,total_flops=float(v.sum()),n_resolved=n)

def cell(args):
 fam,gen,ds=args
 df=pd.read_parquet(ROOT/f'cache/{fam}/{gen}/{ds}.parquet')
 costs=[]
 for model,_ in LADDER_RUNGS[fam]:
  lookup=prompt_lengths(model,gen,ds)
  m=df.item_id.map(lookup).to_numpy(float)
  assert np.isfinite(m).all()
  p=m+df.pos.to_numpy();a=architecture(model)
  costs.append(a.body+a.logits+a.attention*p)
 costs=np.array(costs)
 matches=df[[f'am_r{k}' for k in range(len(costs))]].to_numpy(bool).T
 full=matches.any(0);old=matches.argmax(0)
 selected=np.where(matches,costs,np.inf).argmin(0)
 changed=int(np.sum((selected!=old)&full))
 assert changed==0,(args,changed)
 values=costs[selected[full],np.flatnonzero(full)]
 stats=summary(values)
 record=dict(family=fam,generator=gen,dataset=ds,n_tokens=len(df),
  smallest_size=LADDER_RUNGS[fam][0][1],smallest_percent=100*np.mean(matches[0]),
  unresolved_percent=100*np.mean(~full),selected_model_changes=changed,**stats)
 print(f'{fam}/{gen}/{ds}: half={stats["half_cost_token_percent"]:.4f}%, gini={stats["gini"]:.4f}',flush=True)
 return record,values

jobs=[(f,g,d) for f in ['qwen','olmo','falcon'] for g in ['qwen72b','llama70b'] for d in DS]
with ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(cell,jobs))
records=[r[0] for r in results];pd.DataFrame(records).to_csv(O/'concentration_panels.csv',index=False)
primary=[v for r,v in results if r['family']=='qwen' and r['generator']=='qwen72b']
report=dict(cost_model='architecture_causal_matmul_flops_v1',selected_model_changes=sum(r['selected_model_changes'] for r in records),cells=records,pooled_primary=summary(np.concatenate(primary)))
(O/'architecture_flops_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print('POOLED',report['pooled_primary'],flush=True)
