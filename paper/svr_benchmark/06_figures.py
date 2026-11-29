"""Step 6: figures for the write-up.

    uv run python paper/svr_benchmark/06_figures.py

Needs grid_{probe}.npz (step 3) and selection_{probe}.npz (step 4).
Output: paper/svr_benchmark/figures/{crossing,selection}.png
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import CACHE, PROBES  # noqa: E402
from sim import percentile_of  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]       # fixed order, validated
PAPER_SOURCE = {"sparse": 85, "medium": 79, "high": 76}
RULES = [("default (0.01, 0.1)", "default", "o"),
         ("rank rule, paper crossing (0.001 / 0.1)", "rank rule, paper", "s"),
         ("rank rule, tuned", "rank rule, tuned", "^"),
         ("per decile curve, gradient", "fitted curve per decile", "D")]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def at(grid, value):
    return int(np.argmin(np.abs(np.log10(grid) - np.log10(value))))


def crossing_figure(names):
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.7), sharey=True)
    edges = np.arange(0.0, 100.1, 5.0)
    mid = 0.5 * (edges[:-1] + edges[1:])
    for ax, name in zip(np.atleast_1d(axes), names):
        g = np.load(os.path.join(CACHE, f"grid_{name}.npz"))
        e = g["err"].mean(axis=0)[at(g["lam1"], 0.01)]
        d = e[at(g["lam2"], 1e-3)] - e[at(g["lam2"], 1.0)]
        rank = percentile_of(g["sens"], g["sens"])
        m = [d[(rank > a) & (rank <= b)].mean() for a, b in zip(edges[:-1], edges[1:])]
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.axvline(PAPER_SOURCE[name], color=MUTED, lw=0.8)
        ax.text(PAPER_SOURCE[name] - 2, 0.04, f"paper: {PAPER_SOURCE[name]}",
                transform=ax.get_xaxis_transform(), ha="right", va="bottom", color=MUTED,
                fontsize=9)
        ax.plot(mid, m, color=SERIES[0], lw=2, solid_capstyle="round", solid_joinstyle="round")
        ax.set_title(f"{name} probe")
        ax.set_xlabel("sensitivity percentile of the source")
        ax.set_xlim(0, 100)
    np.atleast_1d(axes)[0].set_ylabel("peak error at λ2 = 0.001\nminus at λ2 = 1 (mm)")
    fig.suptitle("Below zero the small λ2 localises better; above zero the large one",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "crossing.png"), dpi=200)
    plt.close(fig)


def selection_figure(names):
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        z = np.load(os.path.join(CACHE, f"selection_{name}.npz"))
        methods, E = [str(n) for n in z["names"]], z["errors"]
        test, dec = z["test"], z["decile"]
        for (key, label, marker), color in zip(RULES, SERIES):
            e = E[methods.index(key)]
            y = [e[test & (dec == b)].mean() for b in range(10)]
            ax.plot(np.arange(1, 11), y, color=color, lw=2, marker=marker, ms=6,
                    mec=SURFACE, mew=1.2, label=label, solid_capstyle="round",
                    solid_joinstyle="round")
        ax.set_yscale("log")
        ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
        ax.set_yticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.set_ylim(0.15, 130)
        ax.minorticks_off()
        ax.set_xticks(range(1, 11))
        ax.set_title(f"{name} probe")
        ax.set_xlabel("sensitivity decile of the source")
    np.atleast_1d(axes)[0].set_ylabel("held-out mean peak error (mm, log scale)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=4,
               frameon=False, labelcolor=INK, handlelength=2.2, columnspacing=1.6)
    fig.suptitle("Peak localisation error by source sensitivity and selection rule",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "selection.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    grids = [n for n in PROBES if os.path.exists(os.path.join(CACHE, f"grid_{n}.npz"))]
    done = [n for n in PROBES if os.path.exists(os.path.join(CACHE, f"selection_{n}.npz"))]
    crossing_figure(grids)
    selection_figure(done)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
