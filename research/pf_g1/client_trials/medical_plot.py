"""Draw paired changes across the 30 medical partitions. Input is the public per-seed table."""
import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import t

DATA = ('BreastMNIST', 'PneumoniaMNIST', 'VesselMNIST3D')
PANELS = (('overflow_1','unchecked_1','A   Checked vs. unchecked overflow'),
          ('within_flip','clean','B   Reversed vs. clean update'),
          ('label_shift','clean','C   Shifted vs. clean labels'))


def paired(values):
    n = len(values)
    if n != 30:
        raise ValueError('Expected 30 paired partitions')
    mid = mean(values)
    radius = t.ppf(.975, n-1)*stdev(values)/sqrt(n)
    return mid, radius


def draw(path):
    with (Path(__file__).parent/'medical30/runs.csv').open(encoding='utf-8-sig', newline='') as f:
        data = {(r['dataset'], int(r['seed']), r['case']): r for r in csv.DictReader(f)}
    mpl.rcParams.update({'svg.hashsalt':'fedfe-client-trials', 'axes.spines.top':False,
                         'axes.spines.left':False, 'axes.spines.right':False, 'font.size':9,
                         'axes.edgecolor':'#b7c1cd', 'text.color':'#143249'})
    fig, axes = plt.subplots(3, 1, figsize=(6.7, 5.35), sharex=True)
    fig.subplots_adjust(left=.212, right=.973, bottom=.11, top=.865, hspace=.5)
    for ax, (case, base, title) in zip(axes, PANELS, strict=True):
        ax.set_title(title, loc='left', fontsize=9.5, weight='bold', color='#15364a', pad=5)
        ax.set_xlim(-4.6, 4.6)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_ylim(2.55, -.55)
        ax.set_yticks(range(3), DATA)
        ax.tick_params(axis='both', length=0, colors='#243f53', pad=4, labelsize=8.5)
        ax.grid(axis='x', linewidth=.6, color='#d8e1e6')
        ax.axvline(0, color='#7b90a1', lw=1)
        for offset, metric, color, label, marker in (
                (-.14,'accuracy_pct','#006e87','Accuracy','o'),
                (.14,'macro_f1_pct','#b64d2a','Macro-F1','s')):
            effects = [paired([float(data[ds,s,case][metric])-float(data[ds,s,base][metric])
                               for s in range(101,131)]) for ds in DATA]
            x, err = zip(*effects, strict=True)
            ax.errorbar(x, [i+offset for i in range(3)], xerr=err, fmt=marker, ms=4.2,
                        capsize=2.5, linewidth=1.4, color=color, label=label)
    axes[-1].set_xlabel('Mean paired difference (percentage points), 95% CI', labelpad=5)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc='upper center')
    fig.savefig(path, metadata={'Date':None})
    plt.close(fig)
    if path.suffix.lower() == '.svg':
        lines = path.read_text(encoding='utf-8').splitlines()
        path.write_text(''.join(x.rstrip()+'\n' for x in lines), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a new output file')
    draw(args.out)
