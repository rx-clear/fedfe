"""输出可用于论文对照的图表。空的完成组以缺失标注。"""

from collections import defaultdict
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from fedfe.core.study import VARIANTS

INK = "#20374f"
TEAL = "#006e68"
BLUE = "#426B98"


def export(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def fedavg_curves(folder):
    measurements = defaultdict(list)
    with (folder / "rounds.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            measurements[row["dataset"], int(row["round"])].append(
                [float(row["accuracy"]), float(row["macro_f1"])]
            )
    for ds in dict.fromkeys(d for d, t in measurements):
        times = [t for d, t in measurements if ds == d]
        values = np.asarray([measurements[ds, t] for t in times])
        avg = values.mean(axis=1)
        runs = values.shape[1]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for i, (color, label) in enumerate(((TEAL, "Accuracy"), (BLUE, "Macro F1"))):
            ax.plot(
                times,
                avg[:, i],
                color=color,
                label=label,
                ls="-" if i == 0 else "--",
                lw=2.2,
                marker="o" if len(times) <= 5 else None,
            )
            if runs > 1:
                sd = values[:, :, i].std(axis=1, ddof=1)
                ax.fill_between(
                    times,
                    np.maximum(0, avg[:, i] - sd),
                    np.minimum(1, avg[:, i] + sd),
                    alpha=0.12,
                    color=color,
                )
        ax.set_title(
            f"{ds}   |   FedAvg   ·   {runs} {'run' if runs == 1 else 'runs'}",
            loc="left",
            color=INK,
            pad=15,
            weight="bold",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        if len(times) == 1:
            ax.set_xticks([1])
        ax.grid(axis="y", color="#e1e6ec")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel("Communication round")
        ax.legend(loc="lower right", frameon=False)
        if runs > 1:
            fig.text(
                0.125,
                -0.06,
                "Shaded bands show one sample standard deviation across seeds.",
                fontsize=9,
                color=INK,
            )
        export(fig, folder, f"fedavg_{ds}")


def comparison(folder, ds, rows):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"width_ratios": [2.2, 1]}
    )
    fig.subplots_adjust(wspace=0.15, top=0.82)
    fig.suptitle(
        f"{ds}    /    Clean training", x=0.06, ha="left", fontsize=15, color=INK, weight="bold"
    )
    colors = [
        TEAL if r["method"] == "personal_q" else BLUE if r["method"] == "fedavg" else "#8b9fb1"
        for r in rows
    ]
    row_ids = np.arange(len(rows))
    for i, r in enumerate(rows):
        score = r["accuracy_mean"]
        if score != "":
            x = score * 100
            err = r["accuracy_sd"]
            left.barh(i, x, height=0.53, color=colors[i])
            if err != "":
                left.errorbar(x, i, xerr=100 * err, fmt="none", capsize=2.4, lw=1.1, color=INK)
            left.text(122, i, f"{x:.2f}%", ha="right", va="center", fontsize=9, color=INK)
        else:
            left.text(1, i, "No completed run", va="center", color=INK, fontsize=9)
        right.barh(i, r["completion_pct"], height=0.53, color=colors[i])
        right.text(
            141, i, f"{r['completed']}/{r['runs']}", ha="right", va="center", fontsize=9, color=INK
        )
    left.set_yticks(row_ids, [VARIANTS[r["method"]].name for r in rows])
    left.invert_yaxis()
    for ax, title, max_value in [
        (left, "Test accuracy at the last round", 124),
        (right, "Completed runs", 144),
    ]:
        ax.set_xlim(0, max_value)
        ax.set_xticks([0, 25, 50, 75, 100] if ax == left else [0, 50, 100])
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x", color="#e2e9ed")
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=9)
    fig.text(
        0.05,
        -0.01,
        "Accuracy uses completed runs only. Whiskers show one sample SD when at least two runs finished.",
        color=INK,
        fontsize=9,
    )
    export(fig, folder, f"compare_{ds}")


def matrices(folder, ds, rows, task):
    methods = list(dict.fromkeys(r["method"] for r in rows))

    def col(r):
        if task == "robust":
            return r["scenario"]
        return "IID" if r["split"] == "iid" else f"α={r['alpha']:g}"

    columns = list(dict.fromkeys(col(r) for r in rows))
    table = {(r["method"], col(r)): r for r in rows}
    measures = [("accuracy_mean", "Final accuracy"), ("completion_pct", "Completed runs")]
    if task == "robust":
        measures.extend(
            [
                ("honest_reject_pct", "Honest updates rejected"),
                ("abnormal_reject_pct", "Abnormal updates rejected"),
            ]
        )
    fig, axes = plt.subplots(
        len(measures) // 2,
        2,
        figsize=(max(9, 2 * len(columns) + 3), 3.45 * len(measures) // 2 + 0.8),
        squeeze=False,
        layout="constrained",
    )
    cmap = LinearSegmentedColormap.from_list("rate", ["#edf5f3", "#6bb5ac", TEAL])
    cmap.set_bad("#f2f2f3")
    for ax, (field, title) in zip(axes.flat, measures, strict=True):
        cells = np.full((len(methods), len(columns)), np.nan)
        for i, m in enumerate(methods):
            for j, c in enumerate(columns):
                value = table[m, c][field]
                if value != "":
                    cells[i, j] = value * 100 if field == "accuracy_mean" else value
        ax.imshow(cells, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(columns)), columns)
        ax.set_yticks(range(len(methods)), [VARIANTS[m].name for m in methods])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold")
        for (i, j), v in np.ndenumerate(cells):
            row = table[methods[i], columns[j]]
            label = "—" if np.isnan(v) else f"{v:.2f}%"
            if field == "completion_pct":
                label = f"{row['completed']}/{row['runs']}"
            ax.text(
                j, i, label, va="center", ha="center", fontsize=9, color="white" if v > 70 else INK
            )
    fig.suptitle(
        f"{ds}   /   {'Update screening' if task=='robust' else 'Data heterogeneity'}",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
        color=INK,
    )
    export(fig, folder, f"{task}_{ds}")


def plot_results(folder, summary, task):
    if task == "fedavg":
        fedavg_curves(folder)
        return
    for ds in dict.fromkeys(r["dataset"] for r in summary):
        rows = [r for r in summary if r["dataset"] == ds]
        if task == "compare":
            comparison(folder, ds, rows)
        else:
            matrices(folder, ds, rows, task)


def plot_curves(folder, curves):
    from fedfe.core.study import CURVES

    styles = [("#7c748c", ":"), (BLUE, "-"), ("#bf722f", "--"), ("#9b4777", "-."), (TEAL, "-")]
    for ds in dict.fromkeys(row["dataset"] for row in curves):
        rows = [row for row in curves if row["dataset"] == ds]
        n, total = rows[0]["paired_n"], rows[0]["runs"]
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(9.1, 6.4), height_ratios=[2.5, 1], sharex=True
        )
        fig.subplots_adjust(top=0.85, bottom=0.15, hspace=0.34, left=0.10, right=0.78)
        fig.suptitle(
            f"{ds}   /   Training progress", fontsize=15, color=INK, weight="bold", ha="left", x=0.1
        )
        top.set_title(
            f"Test accuracy on the same {n} of {total} runs across all five methods",
            loc="left",
            color=INK,
            fontsize=11,
            pad=10,
        )
        if not n:
            top.set_yticks([])
            top.text(
                0.5,
                0.5,
                "No shared completed runs",
                transform=top.transAxes,
                ha="center",
                color=INK,
            )
        for method, (color, style) in zip(CURVES, styles, strict=True):
            series = [r for r in rows if r["method"] == method]
            ts = [r["round"] for r in series]
            top.plot(
                ts,
                [r["accuracy_mean"] if n else np.nan for r in series],
                color=color,
                ls=style,
                label=VARIANTS[method].name,
                lw=2,
            )
            if method == "personal_q":
                bottom.step(ts, [r["committed"] for r in series], where="post", color=color, lw=2)
        bottom.set_title(
            "Range-checked runs reaching each round", loc="left", color=INK, fontsize=11, pad=9
        )
        bottom.set_ylim(0, total * 1.08)
        bottom.set_yticks(sorted({0, total // 2, total}))
        bottom.set_xlabel("Communication round")
        bottom.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        if len(ts) <= 5:
            bottom.set_xticks(ts)
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        for ax in (top, bottom):
            ax.grid(axis="y", color="#e2e9ed")
            ax.tick_params(length=0, pad=7)
            ax.spines[:].set_visible(False)
            ax.set_xlim(1, ts[-1])
        fig.text(
            0.1,
            0.025,
            "The top panel uses completed runs only. The lower panel starts with all seeds.",
            fontsize=9,
            color=INK,
        )
        export(fig, folder, f"paired_curves_{ds}")
