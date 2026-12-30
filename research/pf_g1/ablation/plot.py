"""Publication figure from the two exported tables, no external plotting data."""
import argparse
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from common import ARMS, DATASETS, read

INK = "#152C45"
GREY = "#506379"
TEAL = "#007C70"
BLUE = "#386DB1"
GOLD = "#BF671E"


def make_figure(root):
    means = {(r["dataset"], r["arm"]): float(r["mae"])*1000
             for r in read(root/"summary.csv") if r["case"] == "reject5"}
    effects = {(r["dataset"], r["metric"]): r for r in read(root/"paired.csv")
               if r["case"] == "reject5" and r["arm"] == "review"}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "text.color":INK, "svg.hashsalt":"pf-g1-ablation",
                         "axes.labelcolor":GREY, "xtick.color":GREY, "ytick.color":INK})
    fig, (a,b) = plt.subplots(1,2,figsize=(11.6,4.3),sharey=True)
    fig.subplots_adjust(left=.166, right=.975, wspace=.19, top=.78, bottom=.24)
    for ax, title in zip((a,b),("A    Input quantization error", "B    Final validation change")):
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=33)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E6EC", linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
    a.set_yticks([2,1,0], DATASETS)
    a.set_ylim(-.51,2.51)
    a.set_xlim(0,4.02)
    a.xaxis.set_major_locator(MultipleLocator(1))
    a.set_xlabel("Mean absolute error  (× 10⁻³)", labelpad=8)
    b.set_xlim(-4.05,4.05)
    b.xaxis.set_major_locator(MultipleLocator(2))
    b.axvline(0, color=GREY, lw=1.15, ls="--")
    b.set_xlabel("Re-encoding − dynamic  (percentage points)", labelpad=8)
    bars = ["#B7C3D3", BLUE, TEAL]
    for i, ds in enumerate(DATASETS):
        for j, arm in enumerate(ARMS):
            y, v = 2-i+.23*(1-j), means[ds,arm]
            a.barh(y,v,.185,color=bars[j])
            a.text(v+.045,y,f"{v:.2f}",fontsize=9,va="center")
        for j,(metric,color,marker) in enumerate((("accuracy",BLUE,"o"),("macro_f1",GOLD,"D"))):
            r = effects[ds,metric]
            y = 2-i+.135*(1-2*j)
            mu, lo, hi = (float(r[k]) for k in ("mean_pp","low_pp","high_pp"))
            b.errorbar(mu,y,xerr=[[mu-lo],[hi-mu]],fmt=marker,color=color,markersize=6,
                       capsize=4,elinewidth=1.9,markeredgecolor="white",markeredgewidth=.9)
            side = -1 if mu < -.4 else 1
            b.text(mu+side*.25, y+.065, f"{mu:+.2f}" if mu else "0.00",
                   ha="left" if side==1 else "right", va="bottom", fontsize=9)
    options = dict(loc="lower left", bbox_to_anchor=(0,1.005), frameon=False,
                   borderaxespad=0, handlelength=1.2, columnspacing=1.2, fontsize=9.5)
    a.legend(handles=[Patch(color=c,label=l) for c,l in zip(bars,("Fixed 64","Dynamic","Re-encoding"))],
             ncol=3, **options)
    b.legend(handles=[Line2D([0],[0], marker=m, color=c, ls="",label=l)
                      for m,c,l in (("o",BLUE,"Accuracy"),("D",GOLD,"Macro F1"))],
             ncol=2, **options)
    fig.text(.515,.025,"Client 5 rejected in rounds 2–50    •    30 paired seeds per task    •    Intervals show 95% paired t confidence limits",
             color=GREY, fontsize=9.3, ha="center")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    svg = StringIO()
    make_figure(args.root).savefig(svg, format="svg", metadata={"Date": None})
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        for line in svg.getvalue().splitlines():
            print(line.rstrip(), file=f)
