"""Export Figure 1 inputs from the processed caches (no model inference).

Writes paper/generated/measurement_example.json (Figure 1a: native-token grid
for one GSM8K window) and paper/generated/concentration.csv (Figure 1b: share
of Qwen-72B reference tokens whose smallest matching Qwen2.5 model is each
rung; rung 7 = unresolved). Requires cache/qwen/qwen72b/*.parquet and
pools/gsm8k.jsonl (see README: regenerating intermediates).
"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.build_cache import LADDER_RUNGS
from src.demand import demand_rung
O=ROOT/'paper/generated'
d=pd.read_parquet(ROOT/'cache/qwen/qwen72b/gsm8k.parquet');d=d[d.item_id=='gsm8k:00011'].sort_values('pos').iloc[17:27]
pool=next(v for v in map(json.loads,open(ROOT/'pools/gsm8k.jsonl')) if v['item_id']=='gsm8k:00011')
t=pool['gen']['qwen72b']['text'];matches=d[[f'am_r{k}' for k in range(7)]].to_numpy(bool).T
assert matches.any(axis=0).all(), 'Example contains an unresolved token'
example=dict(item_id='gsm8k:00011',dataset='gsm8k',generator='qwen72b',positions=d.pos.tolist(),token_ids=d.tok_id.tolist(),tokens=[t[s:e] for s,e in zip(d.char_s,d.char_e)],matches=matches.astype(int).tolist(),parameters=[p for _,p in LADDER_RUNGS['qwen']],minimum_indices=matches.argmax(0).tolist(),selection='Illustrative contiguous native-token window; not a population sample.')
(O/'measurement_example.json').write_text(json.dumps(example,indent=2)+'\n')
rows=[]
for ds in ['gsm8k','math500','humaneval']:
 rg=demand_rung(pd.read_parquet(ROOT/f'cache/qwen/qwen72b/{ds}.parquet'),'qwen','argmax').to_numpy()
 counts=np.bincount(rg,minlength=len(LADDER_RUNGS['qwen'])+1)
 rows+=[dict(dataset=ds,rung=k,tokens=int(n),fraction=n/counts.sum()) for k,n in enumerate(counts)]
pd.DataFrame(rows).to_csv(O/'concentration.csv',index=False)
print('Wrote measurement_example.json and concentration.csv')
