"""Item-bootstrap SDs for the handover-length sweep (Figure 4a, Table A8)."""
from pathlib import Path
import json,sys
import pandas as pd
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'paper/figure_source')]
from bootstrap_sd import mean_sd,OUT
from src.run_r5_analysis import load_meta,CORE
from src.verifier_cache import VerifierCache

def J(n):return json.load(open(R/f'analysis/{n}.json'))
def main():
 golds,texts=load_meta();cache=VerifierCache(OUT/'intervention-verifier.sqlite')
 rows=[]
 for ds in CORE:
  dest=OUT/('length-outcomes-'+ds+'.parquet')
  if dest.exists():rows.append(pd.read_parquet(dest));continue
  records=[json.loads(l) for l in open(R/f'lengthsweep/rollouts/{ds}.jsonl')]
  cache.prepare(((ds,golds[j['item_id']][1],texts[j['item_id']][:j['char_t']]+j['completion']) for j in records),workers=16)
  checked=[]
  for j in records:
   ok=cache.get(ds,golds[j['item_id']][1],texts[j['item_id']][:j['char_t']]+j['completion'])['ok']
   checked.append({k:j[k] for k in ['item_id','L','seed_idx','arm']}|{'ok':int(ok)})
  frame=pd.DataFrame(checked);frame.to_parquet(dest,index=False);rows.append(frame);print('Length checked',ds,len(frame),flush=True)
 d=pd.concat(rows,ignore_index=True);rate=d.groupby(['arm','item_id','L']).ok.mean().reset_index()
 ctrl=rate[rate.arm=='control'].rename(columns={'ok':'ctrl'}).drop(columns='arm')
 for model in ['qwen0.5b','qwen1.5b','qwen7b']:
  sub=rate[rate.arm==model].merge(ctrl,on=['item_id','L']);sub['delta']=sub.ok-sub.ctrl
  for L,g in sub.groupby('L'):
   mean_sd(g,'delta',J('r5_results')['length_sweep'][model]['curve'][str(L)],'length_'+model+'_'+str(L))
 print('Length SDs complete',flush=True)
 cache.close()
if __name__=='__main__':main()
