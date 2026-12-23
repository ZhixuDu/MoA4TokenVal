"""Prepare inputs for the extended-control, family (Table 1) and FlexiDepth (Table A7) bootstrap SDs."""
from pathlib import Path
import pandas as pd,json,sys,os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
O=R/'work/bootstrap_sd';O.mkdir(parents=True,exist_ok=True)
C=['gsm8k','math500','humaneval'];G=['qwen72b','llama70b'];ctrl=['s_gen','s_cross','log_pos'];jobs=[]
def J(n):return json.load(open(R/f'analysis/{n}.json'))
def add(key,d,cols,orig):
 p=O/(key+'.parquet');d[['item_id']+cols].to_parquet(p,index=False)
 jobs.append(dict(id=key,input=str(p),cols=cols,original={k:orig[k] for k in ['est','lo','hi']}))
 print('Prepared',key,len(d),flush=True)
from src.run_r1_battery import build,BATTERIES
from src.run_r4_baselines import build_ext
from src.run_r5c_analysis import falcon_words
for g in G:
 file=O/('r1-frame-'+g+'.parquet')
 if file.exists():d=pd.read_parquet(file)
 else:d=build(g);d.to_parquet(file,index=False)
 for variant in ['full','full_plus_EL']:
  add('r1_'+variant+'_'+g,d,['d_qwen','d_olmo']+BATTERIES[variant],J('r1_battery')[g+'/'+variant])
 file=O/('r4-frame-'+g+'.parquet')
 if file.exists():d=pd.read_parquet(file)
 else:d=build_ext(g);d.to_parquet(file,index=False)
 add('r4_loss_'+g,d,['d_qwen','d_olmo']+ctrl+['s0_qwen','s0_olmo'],J('r4_baselines')[g+'/h2_controlling_ladder_surprisals'])
 add('r4_modal_'+g,d[d.n_submodal==0],['d_qwen','d_olmo']+ctrl,J('r4_baselines')[g+'/h2_modal_subset'])
 frames=[]
 for ds in C:
  wt=pd.read_parquet(R/f'analysis/word_table/{g}/{ds}.parquet');fw=falcon_words(g,ds);frames.append(wt.merge(fw,on=['item_id','word_idx'],how='inner'))
 d=pd.concat(frames,ignore_index=True)
 for key,cols in [('qwen_falcon',['d_qwen','d_falcon']),('olmo_falcon',['d_olmo','d_falcon']),('qwen_olmo_ref',['d_qwen','d_olmo'])]:
  add('family_'+key+'_'+g,d,cols+ctrl,J('r5c_results')[g][key])
from src.run_flexi_analysis import build_joined,SPLITS
for split in SPLITS:
 d=build_joined(split)
 for f in ['qwen','olmo']:add('flexi_'+split+'_'+f,d,['d_'+f,'layers','log_pos','word_len'],J('flexi_correlation')[split]['partial_'+f])
(O/'jobs-extended.json').write_text(json.dumps(jobs,indent=2));print('Prepared',len(jobs),'extended jobs',flush=True)
