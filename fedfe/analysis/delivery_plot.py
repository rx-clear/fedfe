"""Generate paper figures from audited, measured delivery sessions."""


def plot(out, summary):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

    summary = [r for r in summary if r["mode"] == "both"]
    colors = ["#455E81", "#047768"]
    sizes = [r["n"] for r in summary]

    def pair(k):
        return [("original_" + k, "Original"), (k, "Merkle + five holders")]

    specs = [
        ("(a)  Selected application messages", "Volume (MiB)", pair("selected_B"), 2**-20),
        ("(b)  Sealed shares sent to the relay", "Packets", pair("share_packets"), 1),
        ("(c)  Online share distribution", "Elapsed time (s)", pair("sharing_s"), 1),
        ("(d)  Total online computation", "Elapsed time (s)", pair("online_s"), 1),
    ]
    style = {
        "svg.hashsalt": "FedFE-delivery-1",
        "svg.fonttype": "path",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#728786",
        "axes.linewidth": 0.8,
        "axes.titlecolor": "#133338",
        "xtick.color": "#304448",
        "ytick.color": "#304448",
        "axes.labelcolor": "#263B3F",
        "axes.labelsize": 9,
        "axes.titlesize": 10.3,
    }
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(9.1, 7.5))
        fig.subplots_adjust(left=0.093, right=0.978, top=0.934, bottom=0.127, hspace=0.62, wspace=0.28)
        for ax, (title, ylabel, series, factor) in zip(axes.flat, specs):
            ax.grid(axis="y", lw=0.65, color="#E0E7E7")
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", pad=24, weight="semibold")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Candidate clients")
            ax.tick_params(length=3)
            ymax = 0
            handles = []
            for i, (metric, name) in enumerate(series):
                color, marker, ls = colors[i], ["o", "s", "D"][i], ["-", "--", "-."][i]
                vals = [r[metric] * factor for r in summary]
                lo = [(r[metric] - r["min_" + metric]) * factor for r in summary]
                hi = [(r["max_" + metric] - r[metric]) * factor for r in summary]
                ymax = max(ymax, max(y + dy for y, dy in zip(vals, hi)))
                if any(lo) or any(hi):
                    ax.errorbar(
                        sizes,
                        vals,
                        yerr=[lo, hi],
                        color=color,
                        ls="none",
                        capsize=2.3,
                        alpha=0.85,
                        elinewidth=0.94,
                        capthick=0.87,
                    )
                ax.plot(
                    sizes,
                    vals,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    lw=1.5,
                    markersize=4.6,
                    markerfacecolor="white",
                    markeredgewidth=1,
                    zorder=4,
                )
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        linestyle=ls,
                        marker=marker,
                        lw=1.4,
                        markersize=4.5,
                        markerfacecolor="white",
                        label=name,
                    )
                )
            ax.legend(
                handles=handles,
                ncol=len(series),
                bbox_to_anchor=(-0.01, 1.01),
                loc="lower left",
                frameon=False,
                fontsize=7.5,
                borderaxespad=0,
                handlelength=1.7,
                handletextpad=0.4,
                columnspacing=0.8,
                borderpad=0,
            )
            ax.set_xticks(sizes)
            margin = max(1, (max(sizes) - min(sizes)) * 0.05)
            ax.set_xlim(min(sizes) - margin, max(sizes) + margin)
            ax.set_ylim(0, max(ymax * 1.11, 0.01))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        count = summary[0]["pairs"]
        note = "16 coordinates  ·  Threshold 3  ·  One rejected client"
        if count > 1:
            note += "  ·  Medians and ranges across " + str(count) + " pairs per size"
        fig.text(0.5, 0.029, note, ha="center", color="#364E51", fontsize=8.7)
        fig.savefig(out / "delivery.svg", metadata={"Date": None, "Creator": "FedFE"})
        fig.savefig(out / "delivery.png", dpi=400, metadata={"Software": "FedFE"})
        plt.close(fig)
