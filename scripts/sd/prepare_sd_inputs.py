"""Prepare word-table inputs for the correlation bootstrap SDs (Tables A3, A4; Figure 6)."""
from pathlib import Path
import pandas as pd,json,sys
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
O=R/'work/bootstrap_sd';O.mkdir(parents=True,exist_ok=True)
C=['gsm8k','math500','humaneval'];G=['qwen72b','llama70b'];ctrl=['s_gen','s_cross','log_pos'];jobs=[]
def J(n):return json.load(open(R/f'analysis/{n}.json'))
def add(key,d,cols,orig):
 p=O/(key+'.parquet');d[['item_id']+cols].to_parquet(p,index=False)
 jobs.append(dict(id=key,input=str(p),cols=cols,original={k:orig[k] for k in ['est','lo','hi']}))
for g in G:
 frames=[pd.read_parquet(R/f'analysis/word_table/{g}/{ds}.parquet') for ds in C];pool=pd.concat(frames,ignore_index=True)
 add('primary_'+g,pool,['d_qwen','d_olmo']+ctrl,J('results_'+g)['h2']['POOLED_CORE'])
 add('sensitivity_'+g,pool,['d_qwen','d_olmo']+ctrl+['word_len','n_tok_q','n_tok_o'],J('sensitivity_'+g)['h2_ext']['POOLED_CORE'])
 for ds,v in J('expanded_h2')['per_dataset'].items():
  d=pd.read_parquet(R/f'analysis/word_table/{g}/{ds}.parquet');add('dataset_'+g+'_'+ds,d,['d_qwen','d_olmo']+ctrl,v[g])
 for name,root in [('rank5','word_table_rank5'),('p50','word_table_p50'),('t2','word_table_t2')]:
  d=pd.concat([pd.read_parquet(R/f'analysis/{root}/{g}/{ds}.parquet') for ds in C],ignore_index=True)
  orig=J('criterion_battery')[name+'/'+g+'/POOLED_CORE'] if name!='t2' else J('r2_results')['h2_t2_'+g]
  add(name+'_'+g,d,['d_qwen','d_olmo']+ctrl,orig)
 from src.run_r2_analysis import build_flags
 flags,_=build_flags();d=pool[~pool.item_id.isin(flags)]
 add('unflagged_'+g,d,['d_qwen','d_olmo']+ctrl,J('r2_results')['h2_core_'+g]['unflagged'])
 d=pd.read_parquet(R/f'analysis/word_table/{g}/gsm_symbolic.parquet');add('symbolic_'+g,d,['d_qwen','d_olmo']+ctrl,J('r2_results')['h2_symbolic_'+g])
(O/'jobs-basic.json').write_text(json.dumps(jobs,indent=2));print('Prepared',len(jobs),'basic correlation jobs')
