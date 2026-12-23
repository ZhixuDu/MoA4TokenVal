"""Figure 3: token reproduction and estimated FLOP concentration (Qwen2.5, OLMo-2, R1-Distill-Qwen).

Reads paper/figure3/{distributions.csv,curves.csv,validation-data.json}
(written by prepare_figure3_data.py) and writes paper/figures/concentration.*
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'paper/figure3'
OUT = ROOT/'paper/figures'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tex_figure_export import save_figure

plt.rcParams.update({
    'font.family':'serif', 'font.serif':['DejaVu Serif'],
    'font.weight':'normal', 'axes.titleweight':'normal',
    'font.size':8.2, 'axes.labelsize':8.3,
    'xtick.labelsize':8.0, 'ytick.labelsize':8.2,
    'axes.spines.top':False, 'axes.spines.right':False,
    'axes.linewidth':.6, 'lines.linewidth':1.3,
    'savefig.bbox':'tight', 'savefig.pad_inches':.025,
})
FAMILIES=['qwen','olmo','r1qwen']
FAMILY_NAMES=['Qwen2.5','OLMo-2','R1-Distill-Qwen']
DS=['gsm8k','math500','humaneval']
DS_NAMES=['GSM8K','MATH-500','HumanEval']
DS_COLORS=['#244563','#167D8D','#BA642C']
DS_STYLES=['-','--',':']
QWEN_COLORS=['#244563','#167D8D','#64A9A9','#95BE91','#D9B55E','#BA642C','#86493C']
SHORT_COLORS=['#244563','#64A9A9','#D9B55E','#86493C']
GREY='#D8D8D8'
distribution=pd.read_csv(DATA/'distributions.csv')
curves=pd.read_csv(DATA/'curves.csv')
report=json.loads((DATA/'validation-data.json').read_text())
summary={(c['family'],c['dataset']):c for c in report['cells']}

fig=plt.figure(figsize=(6.8,2.50))
for col,(family,name) in enumerate(zip(FAMILIES,FAMILY_NAMES)):
    left=.105+col*.317
    width=.244
    top=fig.add_axes([left,.805,width,.18])
    bottom=fig.add_axes([left,.230,width,.410])
    palette=QWEN_COLORS if family=='qwen' else SHORT_COLORS
    for row,dataset in enumerate(DS):
        cell=distribution[(distribution.family==family)&(distribution.dataset==dataset)].sort_values('rung')
        offset=0
        for rec in cell.itertuples():
            unres=rec.model=='unresolved'
            top.barh(row,rec.percent,left=offset,height=.76,
                     color=GREY if unres else palette[rec.rung],
                     hatch='///' if unres else None,
                     edgecolor='white',linewidth=.15)
            offset+=rec.percent
        pct=summary[family,dataset]['smallest_percent']
        top.text(4,row,f'{pct:.1f}%',va='center',color='white',fontsize=8.2)
        curve=curves[(curves.family==family)&(curves.dataset==dataset)]
        shares=[summary[family,dataset][f'top_{p}_percent_flops'] for p in (1,10)]
        bottom.plot(curve.token_percent,curve.cost_percent,
                    color=DS_COLORS[row],ls=DS_STYLES[row],
                    label=f'{DS_NAMES[row]}: {shares[0]:.1f} / {shares[1]:.1f}')
        bottom.scatter([1,10],shares,s=11,color=DS_COLORS[row],zorder=5)
    top.set(ylim=(2.55,-.55),xlim=(0,100),yticks=[0,1,2],
            yticklabels=DS_NAMES if col==0 else [],
            xticks=[0,50,100],xticklabels=['0','50','100%'])
    top.tick_params(axis='y',length=0,pad=4)
    top.tick_params(axis='x',length=2,pad=2)
    top.spines['left'].set_visible(False)
    ladder=distribution[(distribution.family==family)&(distribution.dataset=='gsm8k')].sort_values('rung')
    handles=[]
    for rec in ladder.itertuples():
        unresolved=rec.model=='unresolved'
        handles.append(Patch(facecolor=GREY if unresolved else palette[rec.rung],
                             hatch='///' if unresolved else None,
                             edgecolor='white' if unresolved else 'none',
                             label='Unres.' if unresolved else f'{rec.size:g}B'))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(left+width/2,.708),
               frameon=False,ncol=len(handles),fontsize=7.4,handlelength=.65,
               handletextpad=.23,columnspacing=.52,borderpad=0)
    bottom.set(xscale='log',xlim=(.1,100),ylim=(0,130),yticks=[0,50,100],
               xlabel='Most expensive tokens (%)')
    bottom.set_xticks([.1,1,10,100],['0.1','1','10','100'])
    bottom.minorticks_off()
    bottom.spines['left'].set_bounds(0,100)
    bottom.tick_params(axis='both',length=2.5,pad=2)
    for threshold in (1,10):
        bottom.axvline(threshold,ymax=100/130,color='.58',ls='--',lw=.65,zorder=0)
    if col==0:
        bottom.set_ylabel('Cumulative FLOPs (%)',labelpad=4)
    bottom.text(.5,1.01,'FLOPs (%): top 1% / top 10%',
                transform=bottom.transAxes,ha='center',va='bottom',fontsize=7.5)
    bottom.legend(loc='upper left',frameon=True,fontsize=7.5,
                  facecolor='white',edgecolor='none',framealpha=1,borderpad=.15,
                  handlelength=1.0,handletextpad=.35,borderaxespad=.18,
                  labelspacing=.16)
    fig.text(left+width/2,.020,f'({chr(97+col)}) {name}',
             ha='center',va='bottom',fontsize=8.5,fontweight='normal')

save_figure(fig,OUT,'concentration')
plt.close(fig)
print('Wrote',OUT/'concentration.pdf')
