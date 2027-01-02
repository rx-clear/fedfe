"""English paper assets backed by report CSVs. Percent and percentage point axes are separate."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import CORE

PALETTE = ["#125891", "#c67022", "#008670", "#96365e", "#7055b4", "#347a90", "#445366"]
NAMES = {
    "pf-g1": "PF-G1 (encrypted)",
    "review": "Review (simulation)",
    "initial": "Check only",
    "unchecked": "Unchecked",
    "fixed128": "Fixed 128",
}


def plot(folder, tables):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a4afb8",
            "text.color": "#142d46",
            "axes.labelcolor": "#142d46",
            "axes.titleweight": 600,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    raw = tables["per_seed"]
    use_core = len(tables["core_seeds"]) > 0 and set(raw.seed).issuperset({101, 102, 103})
    s = tables["core_seeds" if use_core else "summary"].copy()
    if "accuracy" not in s:
        s["accuracy"] = np.nan

    def finish(fig, name):
        fig.tight_layout(pad=1.5)
        fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    for alpha, g in s.groupby("alpha"):
        label = "IID" if alpha == 0 else f"Dirichlet {alpha:g}"
        suffix = "_" + str(alpha).replace(".", "p")
        scope = f"{g.iloc[0].model}  /  {g.iloc[0].split}  /  {label}  /  {g.iloc[0].rounds} rounds"
        if use_core:
            scope += "  /  seeds 101–103"
        clean = g[(g.case == "clean") & (g.task != "multi")]
        pivot = clean.pivot(index="dataset", columns="method", values="accuracy")
        cols = [
            k
            for k in ("FedAvg", "FedProx", "FedRep", "FedAWA", "FedBN", "FloatHead", "review", "pf-g1")
            if k in pivot
        ]
        if not cols:
            cols = list(pivot)[:8]
        if cols:
            a = pivot[cols].dropna(how="all")
            if len(a):
                fig, ax = plt.subplots(figsize=(max(5, 1.27 * len(cols) + 1.7), 2.3 + len(a) * 0.32))
                colors = LinearSegmentedColormap.from_list("ink", ["#f1f7fb", "#abdacf", "#006c70"])
                colors.set_bad("#f4f4f4")
                ax.imshow(a.values, aspect="auto", cmap=colors, vmin=0, vmax=100)
                ax.set_yticks(range(len(a)), a.index)
                ax.set_xticks(range(len(cols)), [NAMES.get(k, k).replace(" (", "\n(") for k in cols])
                for i, j in np.ndindex(a.shape):
                    v = a.iat[i, j]
                    ax.text(
                        j,
                        i,
                        "–" if pd.isna(v) else f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if v > 75 else "#16354f",
                    )
                ax.tick_params(length=0, pad=6)
                ax.set_title("Clean accuracy on fixed peer sites (%)\n" + scope, loc="left", pad=12)
                finish(fig, "accuracy" + suffix)
        rr = tables["rounds"]
        if use_core:
            rr = rr[rr.seed.isin([101, 102, 103])]
        verified = rr[(rr.alpha == alpha) & (rr.method == "pf-g1") & (rr.step > 1)]
        for ds, records in verified.groupby("dataset"):
            if not set(records.case).intersection(
                {
                    "bad_reply",
                    "invalid_proof",
                    "bad_share",
                    "bad_key",
                    "dropout",
                    "gauss_key",
                    "gauss_reply",
                }
            ):
                continue
            columns = ["Contributors", "Valid replies", "Key rows", "Committed"]
            grouped = records.assign(n_contributors=records.admitted.str.split().str.len()).groupby(
                "case"
            )
            counts = grouped[["n_contributors", "valid_replies", "key_rows", "committed"]].mean()
            fig, axes = plt.subplots(1, 4, figsize=(9.4, 1.9 + 0.4 * len(counts)), sharey=True)
            y = np.arange(len(counts))
            for j, ax in enumerate(axes):
                vals = counts.iloc[:, j]
                limit = (5, 5, 2, 1)[j]
                ax.set_xlim(0, 1.3 * limit)
                ax.set_ylim(len(counts) - 0.5, -0.5)
                ax.barh(y, np.full(len(vals), limit), color="#e9f0f3", height=0.44)
                ax.barh(y, vals, height=0.44, color=PALETTE[[0, 5, 4, 2][j]])
                ax.set_yticks(y, [i.replace("_", " ") for i in counts.index])
                ax.set_title(columns[j], loc="left", size=9, pad=7)
                ax.xaxis.set_visible(False)
                ax.tick_params(length=0)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                for i, v in enumerate(vals):
                    text = "–" if pd.isna(v) else (f"{v:.0%}" if j == 3 else f"{v:.2g}")
                    ax.text(
                        limit * 1.04,
                        i,
                        text,
                        va="center",
                        size=8,
                        color="#ae4926" if v == 0 else "#153946",
                    )
            fig.suptitle(
                f"PF-G1  /  {ds}  /  mean per attempted round after warm-up",
                x=0.02,
                ha="left",
                weight=600,
            )
            fig.text(
                0.02,
                -0.01,
                "An en dash marks a stage with no returned measurement. Failure stops the round before any update.",
                fontsize=8,
            )
            finish(fig, "verification_" + ds + suffix)
        if "gauss" in set(g.case):
            attack_curves(rr[rr.alpha == alpha], scope, finish, suffix)
        rr = rr[(rr.alpha == alpha) & (rr.case == "clean") & rr.dataset.isin(clean.dataset)]
        if "peer_acc" in rr and rr.step.nunique() > 1 and rr.peer_acc.notna().any():
            rr = rr[rr.peer_acc.notna()]
            select = [d for d in CORE if d in set(rr.dataset)] or sorted(set(rr.dataset))[:6]
            if select and rr.step.nunique() > 1:
                fig, axs = plt.subplots(
                    int(np.ceil(len(select) / 2)),
                    min(len(select), 2),
                    figsize=(9 if len(select) > 1 else 5, 3 * np.ceil(len(select) / 2) + 0.4),
                    squeeze=False,
                )
                for ax in axs.flat:
                    ax.set_visible(False)
                for d, ax in zip(select, axs.flat):
                    ax.set_visible(True)
                    for j, m in enumerate(cols):
                        line = rr[(rr.dataset == d) & (rr.method == m)].groupby("step").peer_acc.mean()
                        if len(line):
                            ax.plot(
                                line.index,
                                line,
                                label=NAMES.get(m, m),
                                color=PALETTE[j % len(PALETTE)],
                                ls="--" if m == "pf-g1" else "-",
                                lw=1.6,
                            )
                    ax.set(title=d, xlabel="Round", ylabel="Peer accuracy (%)")
                    ax.grid(alpha=0.16)
                handles = {}
                for ax in axs.flat:
                    h, n = ax.get_legend_handles_labels()
                    handles.update(zip(n, h))
                if handles:
                    fig.legend(
                        handles.values(),
                        handles.keys(),
                        ncol=min(4, len(handles)),
                        loc="lower center",
                        bbox_to_anchor=(0.5, -0.075),
                        frameon=False,
                    )
                fig.suptitle("Mean accuracy at logged rounds  /  " + scope)
                finish(fig, "convergence" + suffix)
        pp = tables["paired"]
        if "metric" in pp:
            if use_core:
                from .report import pairs

                pp = pairs(raw[raw.seed.isin([101, 102, 103])])
            d = pp[
                (pp.metric == "accuracy")
                & (pp.alpha == alpha)
                & (pp.n > 0)
                & (pp.method == "review")
                & pp.dataset.isin(clean.dataset)
            ]
            if len(d[d.case == "gauss"]):
                attack_map(d, scope, finish, suffix)
            for kind, sub in [
                (
                    "impact",
                    d[
                        (d.reference == "review")
                        & (d.ref_case == "clean")
                        & (d.case != "overflow_coarse")
                        & (~d.case.str.startswith("gauss") | d.case.isin(["gauss", "gauss_bound"]))
                    ],
                ),
                (
                    "gaussian_ablation",
                    d[
                        (d.case == "gauss")
                        & (d.ref_case == "gauss")
                        & d.reference.isin(["unchecked", "initial", "fixed128"])
                    ],
                ),
                (
                    "ablation",
                    d[
                        (d.case == "overflow_1")
                        & d.reference.isin(["unchecked", "initial", "fixed128"])
                    ],
                ),
                (
                    "recode",
                    d[(d.case == "overflow_coarse") & d.reference.isin(["initial", "unchecked"])],
                ),
            ]:
                if not len(sub):
                    continue
                col = "case" if kind == "impact" else "reference"
                labels = sorted(sub[col].unique())
                tasks = sorted(sub.dataset.unique())
                fig, ax = plt.subplots(figsize=(8.3, 2.1 + 0.6 * len(tasks)))
                ax.axvline(0, lw=1, c="#8c9aaa")
                for i, name in enumerate(labels):
                    a = sub[sub[col] == name].set_index("dataset").reindex(tasks)
                    y = np.arange(len(tasks)) + (i - (len(labels) - 1) / 2) * 0.22
                    ax.errorbar(
                        a.delta_pp,
                        y,
                        xerr=(a.hi95_pp - a.delta_pp).fillna(0).clip(lower=0),
                        fmt="o",
                        capsize=2,
                        label=name.replace("_", " "),
                        color=PALETTE[i % len(PALETTE)],
                        ms=4,
                    )
                ax.set_yticks(np.arange(len(tasks)), tasks)
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=0.15)
                title = (
                    "Scenario minus clean"
                    if kind == "impact"
                    else "Review minus comparator under one overflow"
                )
                if kind == "gaussian_ablation":
                    title = "Gaussian replacement, review minus comparator"
                if kind == "recode":
                    title = "Controlled coarse scale: review minus comparator"
                ax.set_title(title + "  /  " + scope, loc="left", pad=10)
                ax.set_xlabel("Paired accuracy change (pp), 95% t interval for n >= 2")
                ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.23), frameon=False)
                finish(fig, kind + suffix)
    s = tables["summary"].copy()
    if "accuracy" not in s:
        s["accuracy"] = np.nan
    lines = [
        r"% Uses longtable. Accuracy on peer sites. Multi-label accuracy is label-wise.",
        r"\begingroup\scriptsize\setlength{\tabcolsep}{2pt}",
        r"\begin{longtable}{lllrlll}",
        r"Dataset & Setting & Method & Done & Acc. (\%) & Macro-F1 & AUROC \\ \hline\endhead",
    ]

    def esc(x):
        return x.replace("_", r"\_")

    def fmt(v):
        return "--" if pd.isna(v) else f"{v:.2f}"

    for _, r in s.iterrows():
        acc = fmt(r.accuracy)
        if pd.notna(r.get("accuracy_sd")):
            acc += r" $\pm$ " + fmt(r.accuracy_sd)
        lines.append(
            " & ".join(
                [
                    r.dataset,
                    esc(r["case"]) + f"/{r.alpha:g}",
                    esc(r.method),
                    f"{r.complete}/{r.n}",
                    acc,
                    fmt(r.get("macro_f1")),
                    fmt(r.get("auroc")),
                ]
            )
            + r" \\"
        )
    (folder / "table.tex").write_text(
        "\n".join(lines + [r"\end{longtable}\endgroup"]) + "\n", encoding="utf8"
    )


def attack_curves(rr, scope, finish, suffix):
    if "peer_acc" not in rr:
        return
    z = rr[rr.peer_acc.notna() & rr.method.isin(("review", "unchecked"))]
    ds = [d for d in CORE[:3] if d in set(z.dataset)] or sorted(set(z.dataset))[:3]
    if not ds or z.step.nunique() < 2:
        return
    fig, axes = plt.subplots(1, len(ds), figsize=(max(5, 3.6 * len(ds)), 3.75), squeeze=False)
    handles = {}
    for dataset, ax in zip(ds, axes.flat):
        frame = z[z.dataset == dataset]
        for method, case, name, col, ls in [
            ("review", "clean", "Clean review", "#244668", "-"),
            ("unchecked", "gauss", "Unchecked Gaussian", "#b44825", "-"),
            ("review", "gauss", "Reviewed Gaussian", "#048870", "--"),
            ("review", "gauss_bound", "Reviewed truncated", "#7e4f99", ":"),
        ]:
            line = (
                frame[(frame["case"] == case) & (frame.method == method)]
                .groupby("step")
                .peer_acc.mean()
            )
            if len(line) > 1:
                handles[name] = ax.plot(line.index, line, color=col, ls=ls, lw=1.8)[0]
        ax.set(title=dataset, xlabel="Round", ylabel="Peer accuracy (%)")
        ax.grid(alpha=0.2)
    if handles:
        fig.legend(
            handles.values(),
            handles.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0),
            ncol=2,
            frameon=False,
        )
    fig.suptitle("Simulated admission policies  /  " + scope)
    finish(fig, "gaussian_curves" + suffix)


def attack_map(d, scope, finish, suffix):
    only = d[
        (d.reference == "review")
        & (d.ref_case == "clean")
        & d.case.isin(["gauss", "gauss_bound", "gauss_add", "gauss_low", "gauss_high", "gauss_fit"])
    ]
    if not len(only):
        return
    names = {
        "gauss": "Gaussian",
        "gauss_bound": "Truncated",
        "gauss_add": "Additive",
        "gauss_low": "Low",
        "gauss_high": "High",
        "gauss_fit": "Before fit",
    }
    table = only.pivot(index="dataset", columns="case", values="delta_pp")
    table = table[[k for k in names if k in table]].dropna(how="all")
    if not len(table):
        return
    limit = max(1, float(np.nanmax(abs(table.values))))
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(table.columns) + 2), 2.0 + len(table) * 0.34))
    colors = LinearSegmentedColormap.from_list("change", ["#ac462a", "#fcfafa", "#006c71"])
    colors.set_bad("#edf0f4")
    ax.imshow(table.values, cmap=colors, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.set_xticks(np.arange(len(table.columns)), [names[c] for c in table.columns])
    for i, j in np.ndindex(table.shape):
        v = table.iat[i, j]
        ax.text(
            j,
            i,
            "–" if pd.isna(v) else f"{v:+.2f}",
            ha="center",
            va="center",
            color="white" if abs(v) > limit * 0.65 else "#21364e",
        )
    ax.tick_params(length=0, pad=5)
    ax.set_title("Review simulation minus matched clean (pp)\n" + scope, loc="left", pad=10)
    finish(fig, "gaussian_changes" + suffix)
