"""Collect computed bootstrap SDs into paper/generated/bootstrap_sd.json."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[2];D=R/'work/bootstrap_sd'
records=[]
for f in sorted(D.glob('*.json')):
 v=json.loads(f.read_text())
 if isinstance(v,dict) and 'sd' in v and 'original' in v:records.append(v)
assert records
report=dict(statistic='SD of item-cluster bootstrap estimates (bootstrap standard error)',replicates=2000,intervals_converted_to_sd=False,records=records)
(R/'paper/generated/bootstrap_sd.json').write_text(json.dumps(report,indent=2)+'\n')
print('Collected',len(records),'SD estimates')
