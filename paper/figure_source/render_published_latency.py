"""Figure 5: MATH-500 accuracy versus projected generation latency.

Reads paper/latency/summary.csv (written by scripts/project_published_latency.py)
and writes paper/figures/allocation_math500_latency.{pdf,pgf,png}.
"""
import argparse
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tex_figure_export import save_figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'paper/latency')
    parser.add_argument('--out', type=Path, default=ROOT / 'paper/figures')
    args = parser.parse_args()
    rows = {r['policy']: r for r in csv.DictReader((args.data / 'summary.csv').open())}
    assert len(rows) == 10 and all(int(r['n']) == 500 for r in rows.values())
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65})
    fig = plt.figure(figsize=(6.65, 2.21))
    outer = fig.add_gridspec(1, 2, left=.07, right=.982, bottom=.35, top=.97, wspace=.32)
    left = fig.add_subplot(outer[0])
    right_grid = outer[1].subgridspec(1, 2, width_ratios=[3.5, 1.0], wspace=.14)
    right = fig.add_subplot(right_grid[0])
    target = fig.add_subplot(right_grid[1], sharey=right)

    def point(ax, policy, label, color, marker='o', size=4):
        row = rows[policy]
        return ax.errorbar(float(row['projected_seconds']), float(row['accuracy_percent']),
            yerr=float(row['accuracy_percent_sd']), fmt=marker, ms=size, color=color,
            lw=.7, capsize=2, label=label, zorder=4 if marker == '*' else 3)

    conf = None
    for theta, position in [('0.5', (4.1, 40)), ('0.8', (7.2, 53)),
                            ('0.95', (9.0, 61.5)), ('0.99', (11.2, 70.3))]:
        handle = point(left, 'route_' + theta, 'Confidence routing', '#4477AA')
        conf = conf or handle
        r = rows['route_' + theta]
        left.annotate(r'$\theta=' + theta + '$',
            xy=(float(r['projected_seconds']), float(r['accuracy_percent'])),
            xytext=position, fontsize=7.5, color='#4477AA', va='center',
            arrowprops={'arrowstyle': '-', 'color': '#4477AA', 'lw': .5, 'shrinkA': 2, 'shrinkB': 4})
    small = point(left, 'small', '0.5B only', '#8FBCBB')
    base = point(left, 'target', '72B-only baseline', '#4C566A', 's')
    moa = point(left, 'route_map', 'MoA-map routing', '#CC6677', '*', 9)
    left.legend(handles=[conf, moa, small, base], frameon=False, loc='lower right',
                ncol=1, handletextpad=.35, labelspacing=.65, borderaxespad=.1)
    left.set_xlim(0, 21)
    left.set_xticks([0, 5, 10, 15, 20])
    left.set_ylim(24, 77)
    left.set_yticks([30, 50, 70])
    left.set_ylabel(r'Accuracy (\%)')

    fixed = point(right, 'spec_fixed_16', 'Fixed window 16', '#228833', 'o')
    dynamic = point(right, 'spec_dynamic_0.4', 'Dynamic drafting', '#AA8833', '^', 4.5)
    map_handle = point(right, 'spec_map', 'MoA-map drafting', '#CC6677', '*', 9)
    target_handle = point(target, 'target', '72B-only baseline', '#4C566A', 's')
    right.set_xlim(3.45, 5.5)
    right.set_xticks([3.5, 4, 4.5, 5, 5.5])
    target.set_xlim(18, 20.3)
    target.set_xticks([19, 20])
    right.set_ylim(61, 73)
    right.set_yticks([62, 66, 70])
    right.set_ylabel(r'Accuracy (\%)')
    target.spines['left'].set_visible(False)
    target.tick_params(axis='y', left=False, labelleft=False)
    for ax, x in [(right, 1), (target, 0)]:
        ax.plot([x, x], [0, 1], linestyle='none', transform=ax.transAxes,
                marker=[(-1, -.7), (1, .7)], markersize=6,
                color='#444444', mec='#444444', mew=.7, clip_on=False)
    for ax in [left, right, target]:
        ax.grid(axis='y', alpha=.2, lw=.5)
    right.legend(handles=[map_handle, fixed, dynamic, target_handle], frameon=False,
        loc='lower left', ncol=2, columnspacing=.4, handletextpad=.25,
        labelspacing=.65, borderaxespad=.15, fontsize=6.5)
    rb, tb = right.get_position(), target.get_position()
    midpoint = (rb.x0 + tb.x1) / 2
    fig.text(midpoint, .135, 'Projected generation latency (s)', ha='center', va='center')
    lb = left.get_position()
    fig.text(lb.x0 + lb.width / 2, .135, 'Projected generation latency (s)', ha='center', va='center')
    fig.text(lb.x0 + lb.width / 2, .012, '(a) Model routing', ha='center', va='bottom')
    fig.text(midpoint, .012, '(b) Speculative decoding', ha='center', va='bottom')
    save_figure(fig, output, 'allocation_math500_latency')
    plt.close(fig)


if __name__ == '__main__':
    main()
