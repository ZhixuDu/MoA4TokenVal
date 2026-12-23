"""Write the paper's result tables (LaTeX) into paper/generated/.

Table 1 (family_table), A1 coverage, A3 per-dataset correlations, A4 robustness,
A5 Gini, A6 concentration conventions, A7 FlexiDepth, A8 handover length,
A9 full-suffix handovers. Inputs: analysis/*.json, paper/generated/bootstrap_sd.json,
paper/generated/architecture_flops_summary.json, paper/figure3/*.json.
Tables A10/A11 are written by make_allocation_tables.py.
"""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[2];O=R/'paper/generated'
def J(n):return json.loads((R/'analysis'/f'{n}.json').read_text())
A=J('numerical_audit')
G=['qwen72b','llama70b'];C=['gsm8k','math500','humaneval']
N=dict(zip(['gsm8k','math500','humaneval','livecodebench','nq_open','mbppplus','aime','arc_challenge','bbh','mmlu_pro','mmlu','hellaswag'],['GSM8K','MATH-500','HumanEval','LiveCodeBench subset','NQ-Open','MBPP+','AIME 2024','ARC-Challenge','BBH','MMLU-Pro','MMLU','HellaSwag']))
SD=json.loads((O/'bootstrap_sd.json').read_text())['records']
def estimate_sd(v,s=1,d=3):
 matches=[r for r in SD if all(abs(r['original'][k]-v[k])<1e-12 for k in ['est','lo','hi'])]
 if not matches:raise ValueError(f'Missing computed bootstrap SD for {v}')
 # Repeated entries can refer to the same saved analysis with a different row order.
 # Prefer the first deterministic recomputation; each has the same estimand.
 value=matches[0]['sd']
 return f"${s*v['est']:.{d}f} \\pm {s*value:.{d}f}$"
def table(n,cap,lab,spec,heads,rows,size='small'):
 s='\\begin{table}[!t]\n\\centering\\'+size+'\n\\caption{'+cap+'}\n\\label{'+lab+'}\n\\begin{tabular}{'+spec+'}\n\\toprule\n'
 s+=' & '.join(heads)+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
 s+='\n\\bottomrule\n\\end{tabular}\n\\end{table}\n';(O/(n+'.tex')).write_text(s)
rows=[]
for ds in N:
 p=A['pools'][ds];rows.append([N[ds]]+[f'{p[k]:,}' for k in ['attempted','qwen_verified','llama_verified','intersection']])
table('coverage_table','Benchmark coverage before and after verification. The first three rows define the core. Counts refer to items.','tab:datasets','lrrrr',['Dataset','Attempted','Qwen verified','Llama verified','Intersection'],rows)
E=J('expanded_h2')['per_dataset']
table('dataset_correlations','Per-dataset Qwen/OLMo partial correlations with bootstrap SDs (standard errors).','tab:dataset-correlations','lcc',['Dataset','Qwen text','Llama text'],[[N[ds]]+[estimate_sd(E[ds][g]) for g in G] for ds in N])
R1=J('r1_battery');R2=J('r2_results');R4=J('r4_baselines');CB=J('criterion_battery')
V=[('Primary controls',[J('results_'+g)['h2']['POOLED_CORE'] for g in G]),('+ word length and token counts',[J('sensitivity_'+g)['h2_ext']['POOLED_CORE'] for g in G]),('+ frequency and approximate entropy',[R1[g+'/full'] for g in G]),('+ both families\' loss gaps',[R1[g+'/full_plus_EL'] for g in G]),('+ smallest-model surprisals',[R4[g+'/h2_controlling_ladder_surprisals'] for g in G]),('High-confidence reference words',[R4[g+'/h2_modal_subset'] for g in G]),('Top-five criterion',[CB['rank5/'+g+'/POOLED_CORE'] for g in G]),('$p\\ge0.5$ criterion',[CB['p50/'+g+'/POOLED_CORE'] for g in G]),('Second verified response',[R2['h2_t2_'+g] for g in G]),('Memorization-screened subset',[R2['h2_core_'+g]['unflagged'] for g in G]),('GSM-Symbolic',[R2['h2_symbolic_'+g] for g in G])]
table('robustness_table','Sensitivity of cross-family agreement, with bootstrap SDs (standard errors). The frequency/entropy and loss-gap rows extend the primary controls successively. Other rows specify separate controls or populations.','tab:robustness','lcc',['Variant','Qwen text','Llama text'],[[l]+[estimate_sd(v) for v in vs] for l,vs in V],'footnotesize')
F=J('r5c_results');table('family_table','Model families share a reproduction ordering. Partial Spearman correlations of aligned word-level reproduction indices, pooled across GSM8K, MATH-500, and HumanEval, controlling for generator surprisal, probe surprisal, and position. Columns distinguish reference generators. Values are estimates $\\pm$ one item-bootstrap SD.','tab:agreement-summary','lcc',['Model families','Qwen references','Llama references'],[[n]+[estimate_sd(F[g][k]) for g in G] for n,k in [('Qwen2.5 / OLMo-2','qwen_olmo_ref'),('Qwen2.5 / Falcon3','qwen_falcon'),('OLMo-2 / Falcon3','olmo_falcon')]])
rows=[]
flop_cells=json.loads((O/'architecture_flops_summary.json').read_text())['cells']
for g in G:
 for fam in ['qwen','olmo']:
  vs=[next(v for v in flop_cells if (v['family'],v['generator'],v['dataset'])==(fam,g,ds)) for ds in C]
  rows.append(['Qwen' if g==G[0] else 'Llama',fam.title()]+[f"{v['gini']:.3f} ({v['unresolved_percent']:.2f}\\%)" for v in vs])
table('gini_table','Gini coefficients of architecture-derived prediction FLOPs among resolved tokens; parentheses give unresolved-token percentages among all tokens. These values exclude the imputed costs used in Figure~\\ref{fig:concentration}.','tab:gini','llccc',['Text','Panel','GSM8K','MATH-500','HumanEval'],rows)
F=J('flexi_correlation');table('flexi_table','Agreement with FlexiDepth layer allocations, with bootstrap SDs. Each split has 100 responses; the first word is excluded.','tab:flexi','lrcc',['Task','Words','Qwen panel','OLMo panel'],[[k,f"{F[k]['n_words']:,}",estimate_sd(F[k]['partial_qwen']),estimate_sd(F[k]['partial_olmo'])] for k in ['copy','continue','summarize','repeat','add','product']])
R5=J('r5_results');ks=['qwen0.5b','qwen1.5b','qwen7b']
table('length_table','Handover-length accuracy differences (percentage points), with bootstrap SDs (standard errors).','tab:length','rccc',['Maximum tokens','0.5B','1.5B','7B'],[[L]+[estimate_sd(R5['length_sweep'][k]['curve'][L],100,2) for k in ks] for L in ['1','2','4','8','16','32','64']],'footnotesize')
S=J('sustained_results');rows=[]
for ds in C:
 for t,v in S['per_ds_delta_matrix'][ds].items():rows.append([N[ds],t]+[f'{100*v[k]:+.2f}' for k in ks+['qwen32b']])
table('suffix_table','Full-suffix handover accuracy differences (percentage points). Prefix fractions use characters, snapped to a word boundary.','tab:suffix','lrrrrr',['Dataset','$\\tau$','0.5B','1.5B','7B','32B'],rows)
# Table A6: resolved-only versus all-token (imputed) concentration, Qwen-generated references.
C3=json.loads((R/'paper/figure3/validation-data.json').read_text())['cells']
B3={(c['family'],c['dataset']):c for c in json.loads((R/'paper/figure3/resolved_baseline.json').read_text())['cells']}
PN={'qwen':'Qwen','olmo':'OLMo','r1qwen':'R1 distill'}
rows=[]
for c in C3:
 b=B3[c['family'],c['dataset']]
 rows.append([PN[c['family']],N[c['dataset']],f"{c['unresolved_percent']:.2f}",
  f"{b['top_1_percent_flops']:.2f} / {b['top_10_percent_flops']:.2f}",
  f"{c['top_1_percent_flops']:.2f} / {c['top_10_percent_flops']:.2f}"])
table('appendix_concentration_table',"Concentration on Qwen-generated verified references under two cost conventions. Unresolved is the percentage of all native tokens with no matching panel model. Resolved-only columns give FLOP shares for the top 1\\% / top 10\\% of resolved tokens. All-token columns give the corresponding shares among all tokens after assigning each unresolved position twice the largest model's prediction FLOPs. All entries are percentages.",'tab:concentration-conventions','@{}llrrr@{}',['Panel','Dataset','Unresolved','Resolved only','All tokens'],rows)
print('Generated',len(list(O.glob('*.tex'))),'tables in',O)
