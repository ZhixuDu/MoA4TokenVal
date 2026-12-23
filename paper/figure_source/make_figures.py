"""Render Figures 1, 2 and 6 (overview, MoA selector, cross-family agreement)
from the bundled plot data in paper/generated/. Output: paper/figures/.
No inference or statistics fitting is required.

Figure 3 is rendered by render_figure3.py, Figure 4 by render_handovers.py and
Figure 5 by render_published_latency.py.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, ConnectionPatch
from matplotlib.colors import ListedColormap
from tex_figure_export import save_figure

PAPER = Path(__file__).resolve().parents[1]
OUT, DATA = PAPER / "figures", PAPER / "generated"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.weight": "normal", "axes.titleweight": "normal",
    "font.size": 8.2, "axes.labelsize": 8.3, "axes.titlesize": 8.5,
    "xtick.labelsize": 8.3, "ytick.labelsize": 8.3,
    "legend.fontsize": 8.3, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .6,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.pad_inches": .035,
})
COL = ["#244563", "#167D8D", "#BA642C", "#8861A8"]
PALETTE = ["#244563", "#167D8D", "#64A9A9", "#95BE91",
           "#D9B55E", "#BA642C", "#86493C", "#D8D8D8"]
DS = ["gsm8k", "math500", "humaneval"]
NAMES = dict(zip(
    ["gsm8k","math500","humaneval","aime","arc_challenge","bbh","hellaswag",
     "livecodebench","mbppplus","mmlu","mmlu_pro","nq_open"],
    ["GSM8K","MATH-500","HumanEval","AIME 2024","ARC-Challenge","BBH","HellaSwag",
     "LiveCodeBench","MBPP+","MMLU","MMLU-Pro","NQ-Open"]))
counts_df = pd.read_csv(DATA / "concentration.csv")
counts = {ds: counts_df[counts_df.dataset == ds].sort_values("rung").tokens.to_numpy()
          for ds in DS}
metadata = json.loads((DATA / "figure_metadata.json").read_text())
OUT.mkdir(exist_ok=True)

uncertainty_used = []
sd_records = json.loads((DATA / "bootstrap_sd.json").read_text())["records"]
def bootstrap_sd(row):
    """Read the SD computed from saved item-bootstrap replicates, not CI widths."""
    matched = [r for r in sd_records if all(
        abs(r["original"][k] - float(row[k])) < 1e-10 for k in ["est", "lo", "hi"])]
    if not matched:
        raise ValueError(f"Missing bootstrap SD for {dict(row)}")
    r = matched[0]
    uncertainty_used.append({"record_id": r["id"], "estimate": float(row["est"]),
                             "sd": r["sd"], "multiplier": 1})
    return r["sd"]

def save(fig, name):
    save_figure(fig, OUT, name)
    plt.close(fig)

def panel_label(fig, x, y, label, size=8.2):
    fig.text(x,y,label,ha='center',va='top',fontsize=size,fontweight='normal')

# Figure 1: measured token grid and dataset distribution.
ex=json.loads((DATA/'measurement_example.json').read_text())
mat=np.array(ex['matches']);green='#9AC3A6';dark='#226746';gray='#E8EBED';teal=COL[1]
# Preserve the physical geometry of the approved top row when separating it.
def top_y(y):return (y-.57)/.43
fig=plt.figure(figsize=(6.8,5.65*.43))
ax=fig.add_axes([.065,top_y(.704),.53,.257/.43])
ax.pcolormesh(np.arange(11)-.5,np.arange(8)-.5,mat,
              cmap=ListedColormap([gray,green]),vmin=0,vmax=1)
ax.set(xlim=(-.5,9.5),ylim=(-.5,6.5))
for k in range(8):ax.axhline(k-.5,color='white',lw=.7)
for j in range(11):ax.axvline(j-.5,color='white',lw=.7)
for j,k in enumerate(ex['minimum_indices']):
    ax.add_patch(Rectangle((j-.45,k-.43),.9,.86,fill=False,ec=dark,lw=1.3))
ax.set(xticks=range(10),xticklabels=[t.strip() for t in ex['tokens']],
       yticks=range(7),yticklabels=[f'{v:g}B' for v in ex['parameters']],ylabel='Model size')
ax.tick_params(axis='both',length=0);ax.tick_params(axis='x',labelsize=8.3,pad=5)
ax.spines[['left','bottom']].set_visible(False)
fig.legend(handles=[Patch(facecolor=green,label='Matches'),Patch(facecolor=gray,label='Misses'),
                    Patch(facecolor='white',edgecolor=dark,linewidth=1.3,label='Smallest match')],
           loc='center',bbox_to_anchor=(.33,top_y(.640)),ncol=3,frameon=False,fontsize=8.3,
           handlelength=1,columnspacing=1.1)
panel_label(fig,.33,top_y(.607),'(a) Which models reproduce each reference token?',8.7)

ax=fig.add_axes([.767,top_y(.738),.221,.223/.43])
for j,ds in enumerate(DS):
    left=0
    for k,n in enumerate(counts[ds]):
        width=100*n/counts[ds].sum()
        ax.barh(j,width,left=left,color=PALETTE[k],height=.55,
                hatch='///' if k==7 else None,edgecolor='white',linewidth=.2)
        left+=width
    ax.text(5,j,f'{100*counts[ds][0]/counts[ds].sum():.1f}%',
            ha='left',va='center',color='white',fontsize=9.0)
ax.set(yticks=range(3),yticklabels=[NAMES[d] for d in DS],xlim=(0,100),
       xticks=[0,50,100],xlabel='Share of all tokens (%)')
ax.invert_yaxis();ax.tick_params(axis='y',length=0,pad=4)
labels=['0.5B','1.5B','3B','7B','14B','32B','72B','Unresolved']
handles=[Patch(facecolor=c,label=l,hatch='///' if i==7 else None)
         for i,(c,l) in enumerate(zip(PALETTE,labels))]
fig.legend(handles=handles,ncol=4,loc='center',bbox_to_anchor=(.820,top_y(.650)),
           frameon=False,fontsize=8.0,columnspacing=.75,handlelength=.85,
           labelspacing=.45)
panel_label(fig,.820,top_y(.607),'(b) The 0.5B model reproduces most tokens',8.7)

save(fig,'overview')

# Figure 2: the approved MoA illustration, separated from the overview.
fig=plt.figure(figsize=(6.8,3.0))
# Token-level MoA at one real reference state; the mathematical reduction
# explains the selector, while the output records the selected model identity.
ax=fig.add_axes([.025,.05,.967,5.65*.497/3.0]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
stroke='#84939A';light='#F4F6F7'
def rect(x,y,w,h,fc='white',ec=stroke,lw=.65):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw))
def txt(x,y,s,fs=8.5,**kw):
    ax.text(x,y,s,ha='center',va='center',fontsize=fs,**kw)
def arrow(a,b,color=stroke,lw=.8,style='->',**kw):
    ax.annotate('',xy=b,xytext=a,
                arrowprops={'arrowstyle':style,'color':color,'lw':lw,**kw})
cols=[(.005,.211),(.278,.221),(.563,.199),(.817,.178)]
for x,w in cols:rect(x,.40,w,.56,fc='white',ec='#CAD2D6')
for (x,w),label in zip(cols,['Reference state','Agent policies','Oracle controller','Next reference state']):
    rect(x,.845,w,.115,fc=light,ec='#CAD2D6')
    txt(x+w/2,.902,label)
# State is the complete prompt and reference prefix; text displays a suffix.
x,w=cols[0];cx=x+w/2
text_color='#203B4A'
txt(cx,.765,r'$s_t^\star=(x,y_{<t}^\star)$',fs=10,color=text_color)
txt(cx,.672,'Prompt + correct prefix',fs=8.4)
rect(x+.015,.535,w-.03,.103,fc=light,ec='none')
txt(cx,.587,'... the cost',fs=10)
txt(cx,.464,'Reference token: for',fs=8.5,color=dark)
# Full policies, their deterministic actions, and admissibility at this state.
x,w=cols[1]
txt(x+.053,.799,'Policy',fs=8.3);txt(x+.162,.799,'Action',fs=8.3)
ys=np.linspace(.742,.438,7)
for k,(p,y) in enumerate(zip(ex['parameters'],ys)):
    match=bool(mat[k,2]);chosen=(k==ex['minimum_indices'][2])
    rect(x+.016,y-.023,w-.03,.046,fc='#EEF5F0' if match else light,
         ec=dark if chosen else 'none',lw=1.2 if chosen else 0)
    txt(x+.055,y,rf'$\pi_{{{p:g}\mathrm{{B}}}}$',fs=8.4,
        color=dark if match else '#58636A')
    txt(x+.163,y,'for' if match else r'$\ne$ for',fs=8.3,
        color=dark if match else '#78838A')
# Broadcast the state to the policy bank. Only matching policies feed the controller.
ax.plot([.216,.244,.244],[.617,.617,.438],color=stroke,lw=.6)
ax.plot([.244,.244],[.617,.742],color=stroke,lw=.6)
for y in ys:arrow((.244,y),(.292,y),lw=.55)
for k in [3,5,2]:
    chosen=(k==2)
    arrow((.487,ys[k]),(.574,.606),color=dark if chosen else '#9AC3A6',
          lw=1.35 if chosen else .8,zorder=4 if chosen else 2)
# Controller selects a policy, without repeating a table of its numerical cost.
x,w=cols[2];cx=x+w/2
txt(cx,.774,'Select smallest',fs=8.6)
txt(cx,.717,'matching model',fs=8.6)
rect(cx-.061,.540,.122,.133,fc='#EEF5F0',ec=dark,lw=1.25)
txt(cx,.606,r'$\pi_{3\mathrm{B}}$',fs=12,color=dark)
txt(cx,.459,r'$\sigma^\star(k\mid s_t^\star)$',fs=9.5,color=text_color)
# Its action reaches the common next reference state.
arrow((.726,.606),(.830,.606),color=dark,lw=1.2)
txt(.790,.665,'for',fs=9,color=dark)
x,w=cols[3];cx=x+w/2
txt(cx,.765,r'$s_{t+1}^\star$',fs=10,color=text_color)
rect(x+.010,.550,w-.02,.109,fc=light,ec='none')
txt(cx,.604,'... the cost for',fs=9)
txt(cx,.477,'Same next state\nfor every match',fs=8.3)
# Reference-state continuation yields an exact, separable Bellman recursion.
# These conditions are essential: the illustration is an oracle reference selector.
txt(.50,.336,'Matching policies share the continuation value on the reference trajectory',fs=8.5)
txt(.50,.251,
    r'$J_t=\min_{k\in\mathcal{A}_F(t)}\{c_{F,k}+J_{t+1}\}=d_F(t)+J_{t+1}$',
    fs=10,color=text_color)
# Model identities are the direct observable; costs can be assigned afterward.
txt(.106,.109,'Selected model\nat each token',fs=8.5)
step=.075;start=.246
for j,(token,k) in enumerate(zip(ex['tokens'],ex['minimum_indices'])):
    cx=start+j*step
    rect(cx-step*.46,.079,step*.92,.086,
         fc='#EEF5F0' if j==2 else light,ec=dark if j==2 else '#D1D8DD',lw=1 if j==2 else .5)
    txt(cx,.122,f"{ex['parameters'][k]:g}B",fs=9,color=dark if j==2 else '.15')
    txt(cx,.037,token.strip(),fs=8.4)
save(fig,'moa')

# Figure 6 (appendix): effect sizes and verified sample sizes, with the null reference visible.
v=pd.read_csv(DATA/"agreement.csv")
order=v.dataset.drop_duplicates().tolist()
fig,ax=plt.subplots(figsize=(6,3.15))
for gen,col,mark,offset,label in [("qwen72b",COL[0],"o",-.13,"Qwen-written"),
                                 ("llama70b",COL[1],"s",.13,"Llama-written")]:
    for i,ds in enumerate(order):
        row=v[(v.generator==gen)&(v.dataset==ds)].iloc[0]
        ax.errorbar(row.est,i+offset,xerr=bootstrap_sd(row),fmt=mark,
                    color=col,ms=3.5,elinewidth=1,capsize=1.7,label=label if i==0 else None)
        if ds=="POOLED_CORE":
            ax.annotate(f"{row.est:.3f}",(row.est,i+offset),xytext=(7,0),textcoords="offset points",
                        va="center",fontsize=8.3,color=col)
ax.axhspan(-.48,.48,color="#EDF2F6",zorder=-1)
ax.axhline(3.5,color=".7",lw=.7)
ax.axvline(0,color=".45",lw=.8,ls="--")
ax.set(yticks=range(len(order)),yticklabels=["Pooled core" if d=="POOLED_CORE" else NAMES[d] for d in order],
       ylim=(len(order)-.5,-.65),xlim=(-.015,.65),
       xlabel="Partial Spearman correlation (Qwen / OLMo)")
ax.set_xticks([0,.2,.4,.6]);ax.grid(axis="x",alpha=.13)
sizes=metadata["sample_sizes"]
for i,ds in enumerate(order):
    ns=[sum(sizes[d][g+"_verified"] for d in DS) if ds=="POOLED_CORE" else sizes[ds][g+"_verified"]
        for g in ["qwen","llama"]]
    ax.text(1.04,i,f"{ns[0]:,} / {ns[1]:,}",transform=ax.get_yaxis_transform(),va="center",fontsize=8.3)
ax.text(1.04,1.035,"Items: Qwen / Llama",transform=ax.transAxes,fontsize=8.3)
ax.legend(loc="lower left",frameon=False,ncol=2,bbox_to_anchor=(-.02,1.015),fontsize=8.3)
fig.text(.52,.005,"Zero: no remaining rank association after the controls",ha="center",fontsize=8.3)
fig.subplots_adjust(left=.205,right=.79,top=.9,bottom=.18)
save(fig,"agreement")

(DATA/"figure_uncertainty.json").write_text(json.dumps({
    "display": "estimate plus/minus one item-bootstrap SD",
    "interpretation": "bootstrap standard error under item sampling",
    "records": uncertainty_used}, indent=2)+"\n")
print("Rendered overview, moa and agreement figures into", OUT)
