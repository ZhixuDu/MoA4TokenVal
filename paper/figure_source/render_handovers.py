"""Figure 4: handover accuracy differences (length sweep with bootstrap-SD bands; full suffix).

Reads paper/generated/{handovers.csv,bootstrap_sd.json}; writes paper/figures/handovers.*
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'paper/generated'
OUT = ROOT/'paper/figures'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tex_figure_export import save_figure

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'font.weight': 'normal', 'axes.titleweight': 'normal',
    'font.size': 8.2, 'axes.labelsize': 8.3, 'axes.titlesize': 8.5,
    'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3,
    'legend.fontsize': 8.3, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': .6,
    'lines.linewidth': 1.5, 'savefig.bbox': 'tight', 'savefig.pad_inches': .025,
})
COL = ['#244563', '#167D8D', '#BA642C']
data = pd.read_csv(DATA/'handovers.csv')
sd_records = json.loads((DATA/'bootstrap_sd.json').read_text())['records']
used = []
fig, axes = plt.subplots(1, 2, figsize=(6, 1.55))

for j, model in enumerate(['qwen0.5b', 'qwen1.5b', 'qwen7b']):
    name = model.replace('qwen', '').replace('b', 'B')
    marker = ['o', 's', '^'][j]
    rows = data[(data.experiment=='length') & (data.model==model)].sort_values('x')
    x = rows.x.to_numpy(float)
    y = rows.est.to_numpy()*100
    values = []
    for row in rows.itertuples():
        matches = [r for r in sd_records if all(
            abs(r['original'][k]-getattr(row, k)) < 1e-10 for k in ['est','lo','hi'])]
        assert matches
        values.append(matches[0]['sd']*100)
        used.append({'model': model, 'x': row.x, 'estimate_pp': row.est*100,
                     'sd_pp': matches[0]['sd']*100, 'record_id': matches[0]['id']})
    sd = np.array(values)
    line, = axes[0].plot(x, y, color=COL[j], marker=marker, ms=3, label=name)
    axes[0].fill_between(x, y-sd, y+sd, color=COL[j], alpha=.12, lw=0)
    assert np.array_equal(line.get_xdata(), x) and np.array_equal(line.get_ydata(), y)
    rows = data[(data.experiment=='suffix') & (data.model==model)].sort_values('x')
    line, = axes[1].plot(rows.x, rows.est*100, color=COL[j], marker=marker, ms=3, label=name)
    assert np.array_equal(line.get_ydata(), rows.est.to_numpy()*100)

assert all(ax.get_legend_handles_labels()[1] == ['0.5B', '1.5B', '7B'] for ax in axes)

for ax in axes:
    ax.axhline(0, color='.5', ls='--', lw=.7)
    ax.set_ylabel('Accuracy difference\n(pp)', labelpad=2)
    ax.grid(axis='y', alpha=.13)
    ax.tick_params(axis='both', pad=2.5)

axes[0].set_xscale('log', base=2)
axes[0].set_xticks([1,2,4,8,16,32,64], ['1','2','4','8','16','32','64'])
axes[0].minorticks_off()
axes[0].set(ylim=(-11.2,1), yticks=[-10,-7.5,-5,-2.5,0],
            xlabel='Maximum small-model tokens, L')
axes[1].set(ylim=(-58,3), yticks=[-40,-20,0],
            xlabel=r'Supplied reference fraction, $\tau$', xticks=[0,.25,.5,.75,.9])
axes[1].set_xticklabels(['0','.25','.5','.75','.9'])
axes[0].annotate('-9.44 pp', (64,-9.44), xytext=(-8,8), textcoords='offset points',
                 ha='right', color=COL[0], fontsize=8.3)
axes[1].annotate('-37.64 pp', (.5,-37.64), xytext=(.42,-53),
                 ha='center', color=COL[0], fontsize=8.3,
                 arrowprops={'arrowstyle':'-', 'lw':.65, 'color':COL[0]})
axes[0].legend(loc='lower left', frameon=False, labelspacing=.25, borderaxespad=.35)
axes[1].legend(loc='lower right', frameon=False, labelspacing=.25, borderaxespad=.35)
fig.subplots_adjust(left=.105, right=.995, bottom=.36, top=.98, wspace=.36)
for ax, label in zip(axes, ['(a) Duration from the reference midpoint',
                            '(b) Small model completes the suffix']):
    bounds = ax.get_position()
    fig.text(bounds.x0+bounds.width/2, .015, label, ha='center', va='bottom', fontsize=8.3)

save_figure(fig, OUT, 'handovers')
plt.close(fig)
(DATA/'handovers_plotted_uncertainty.json').write_text(json.dumps(used, indent=2)+'\n')
print('Wrote', OUT/'handovers.pdf')
