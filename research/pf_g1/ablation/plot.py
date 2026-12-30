"""Render matched error and retry frequency from the 50-round plaintext experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw(source, out):
    with source.open(encoding='utf-8-sig', newline='') as f:
        data = {(r['dataset'], r['arm']): r for r in csv.DictReader(f)}
    names = sorted({ds for ds, _ in data})
    styles = [('fixed128', 'Fixed 128', '#647387'),
              ('initial', 'Initial', '#ce6929'),
              ('review', 'Review', '#007a78')]
    mpl.rcParams.update({'font.size': 9, 'text.color': '#1e3040', 'axes.edgecolor': '#9aa7ae',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'xtick.color': '#405464',
                         'ytick.color': '#1e3040', 'svg.hashsalt': 'pf-ablation'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.3, 2.9), width_ratios=[1.65, 1])
    fig.subplots_adjust(left=.176, right=.97, bottom=.14, top=.78, wspace=.12)
    for ax, title in ((left, '(a)  Matched aggregate MAE  (×10⁻³)'),
                      (right, '(b)  Rounds with a retry')):
        ax.set_title(title, fontsize=9, color='#1e3040', weight='bold', loc='left', pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e2e7e9', linewidth=.65)
        ax.tick_params(axis='both', length=0, pad=5, labelsize=8)
        ax.set_ylim(len(names)-.5, -.5)
        ax.set_yticks(range(len(names)), names if ax is left else [''] * len(names))
    for i, (arm, label, color) in enumerate(styles):
        values = [1000 * float(data[ds, arm]['matched_mae']) for ds in names]
        bars = left.barh([j+(i-1)*.235 for j in range(len(names))], values, height=.19,
                         color=color, label=label)
        left.bar_label(bars, fmt='%.3f', padding=3, fontsize=7)
    left.set_xlim(0, 1.42)
    left.set_xticks([0, .3, .6, .9, 1.2])
    rates = [float(data[ds, 'review']['retry_pct']) for ds in names]
    bars = right.barh(range(len(names)), rates, height=.33, color=styles[-1][2])
    right.bar_label(bars, fmt='%.2f%%', padding=4, fontsize=8)
    right.set_xlim(0, 30)
    right.set_xticks([0, 10, 20, 30])
    right.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    fig.legend(loc='upper center', ncol=3, frameon=False, handlelength=1.4, fontsize=9)
    fig.savefig(out, metadata={'Date': None})
    plt.close(fig)
    if out.suffix.lower() == '.svg':
        lines = out.read_text(encoding='utf-8').splitlines()
        out.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output file')
    draw(Path(__file__).parent / 'plain' / 'summary.csv', args.out)
