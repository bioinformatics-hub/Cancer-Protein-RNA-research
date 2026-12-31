"""Descriptive coverage for the development cohorts only."""

from .io import *


def breadth(d):
    from .plots import plt, ink, blue, teal, grey

    a = d / "audit"
    if not (a / "proteins_breadth.csv").exists():
        print("Requires CCLE and 12 TMT studies.")
        return None
    tabs = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.35), layout="constrained")
    for ax, k in zip(axs, ["genes", "proteins"]):
        q = pd.read_csv(a / (k + "_breadth.csv"))
        q["class"] = k
        tabs.append(q)
        x = q.at_least
        y = q.also_CCLE
        ax.set_title(
            "RNA genes" if k == "genes" else "Protein targets",
            loc="left",
            weight="bold",
            pad=8,
        )
        ax.plot(x, y, "o-", lw=2.2, ms=4, color=teal)
        ax.fill_between(x, y, 0, color="#E7F5F1")
        ax.set(
            ylim=(0, 1.22 * y.max()),
            xlim=(0.5, 12.55),
            xticks=[1, 3, 6, 9, 12],
            xlabel="Minimum number of TMT cohorts",
        )
        ax.set_ylabel("Identifiers also present in CCLE")
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="y", color=grey, alpha=0.12)
        for j in [0, 5, 11]:
            ax.annotate(
                f"{y[j]:,}",
                (x[j], y[j]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=teal,
                weight="bold",
            )
    fig.suptitle(
        "How much is lost by requiring complete coverage?",
        weight="bold",
        color=ink,
        x=0.01,
        ha="left",
    )
    fig.supxlabel(
        "12 clinical TMT cohorts   /   observed identifiers   /   descriptive analysis only",
        fontsize=10,
        color=grey,
    )
    return fig, pd.concat(tabs)
