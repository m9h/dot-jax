"""Step 5: tables for the write-up (markdown on stdout).

E1  where the small and the large lam2 cross, against the paper's percentiles
E2  peak error and effective resolution at the default settings by network
E3  how the regularisation is chosen: held-out peak error of every rule

    uv run python paper/svr_benchmark/05_report.py [probe ...]

Needs grid_{probe}.npz (step 3) and selection_{probe}.npz (step 4).
"""

import json
import os
import sys

import numpy as np

from common import CACHE, COVERAGE, PROBES, parcel_networks
from sim import KINDS, percentile_of

PAPER_SOURCE = {"sparse": 85, "medium": 79, "high": 76}     # crossing, source distribution
PAPER_CORTEX = {"sparse": 96, "medium": 92, "high": 88}     # crossing, reached cortex
REACH = 1e-3            # a cortex node is reached above this fraction of the peak sensitivity
REFERENCE = "rank rule, tuned"


def at(grid, value):
    return int(np.argmin(np.abs(np.log10(grid) - np.log10(value))))


def crossing(g):
    """Percentile where lam2 = 0.001 stops beating lam2 = 1 (lam1 = 0.01)."""
    e = g["err"].mean(axis=0)[at(g["lam1"], 0.01)]
    d = e[at(g["lam2"], 1e-3)] - e[at(g["lam2"], 1.0)]          # < 0: the small lam2 wins
    rank = percentile_of(g["sens"], g["sens"])
    edges = np.arange(0.0, 100.1, 5.0)
    mid = 0.5 * (edges[:-1] + edges[1:])
    m = np.array([d[(rank > a) & (rank <= b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    k = len(m) - 1
    while k > 0 and m[k] > 0:
        k -= 1
    if k == len(m) - 1:                      # the small lam2 wins everywhere
        return 100.0, np.nan, m, m
    c = mid[k] + (mid[k + 1] - mid[k]) * (-m[k]) / (m[k + 1] - m[k])
    # the same sensitivity as a volume-weighted percentile of the reached cortex
    value = np.percentile(g["sens"], c)
    reached = g["cortex_sens"] >= REACH * g["cortex_sens"].max()
    c_cortex = percentile_of(np.array([value]), g["cortex_sens"][reached],
                             g["cortex_vol"][reached])[0]
    return c, c_cortex, m[:k + 1], m[k + 1:]


def e1(names, grids):
    print("## E1 Crossing of the small and the large lam2\n")
    print("| probe | crossing, source distribution | paper | crossing, reached cortex | paper "
          "| gain of the small lam2 below, typical / largest (mm) "
          "| gain of the large lam2 above, largest (mm) |")
    print("|---|---|---|---|---|---|---|")
    for name in names:
        c, cc, below, above = crossing(grids[name])
        print(f"| {name} | {c:.0f} | {PAPER_SOURCE[name]} | {cc:.0f} | {PAPER_CORTEX[name]} "
              f"| {-np.median(below):.1f} / {-below.min():.1f} | {above.max():.1f} |")
    print()


def e2(names, grids):
    net = parcel_networks()
    cover = np.array([COVERAGE[n] for n in net])
    print("## E2 Default settings (lam1 = 0.01, lam2 = 0.1), median peak error in mm\n")
    print("| probe | sources | well covered | moderate | poor | all |")
    print("|---|---|---|---|---|---|")
    for name in names:
        g = grids[name]
        e = g["err"][:, at(g["lam1"], 0.01), at(g["lam2"], 0.1)].reshape(2, 1000, 3)
        for k, kind in enumerate(KINDS):
            row = [np.median(e[:, cover == c, k]) for c in ("well", "moderate", "poor")]
            print(f"| {name} | {kind} | " + " | ".join(f"{v:.1f}" for v in row)
                  + f" | {np.median(e[:, :, k]):.1f} |")
    print("\nEffective resolution (mm), median-sensitivity sources, well-covered networks\n")
    print("| probe | median | 5th percentile |")
    print("|---|---|---|")
    for name in names:
        g = grids[name]
        r = g["res"][:, at(g["lam1"], 0.01), at(g["lam2"], 0.1)].reshape(2, 1000, 3)
        r = r[:, cover == "well", 1]
        print(f"| {name} | {np.median(r):.1f} | {np.percentile(r, 5):.1f} |")
    print("\nBy network, median-sensitivity sources\n")
    nets = sorted(set(net), key=lambda n: ("well", "moderate", "poor").index(COVERAGE[n]))
    print("| probe | " + " | ".join(nets) + " |")
    print("|---|" + "---|" * len(nets))
    for name in names:
        g = grids[name]
        e = g["err"][:, at(g["lam1"], 0.01), at(g["lam2"], 0.1)].reshape(2, 1000, 3)
        print(f"| {name} | " + " | ".join(f"{np.median(e[:, net == n, 1]):.1f}" for n in nets)
              + " |")
    print()


def bootstrap(diff, n_boot=5000, seed=0):
    """95 % interval of the mean of per-parcel differences."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])


def e3(names):
    print("## E3 Choosing the regularisation: held-out peak error in mm\n")
    for name in names:
        path = os.path.join(CACHE, f"selection_{name}.npz")
        if not os.path.exists(path):
            print(f"### {name} probe: step 4 has not been run\n")
            continue
        z = np.load(path)
        methods, E, test = [str(n) for n in z["names"]], z["errors"], z["test"]
        kind = np.tile(np.arange(3), 1000)
        ref = E[methods.index(REFERENCE)]
        parcels = np.unique(z["parcel"][test])
        print(f"### {name} probe ({test.sum()} sources in {len(parcels)} held-out parcels)\n")
        print("| rule | mean | median | mean, least | mean, median | mean, most "
              "| median, median | mean difference to the tuned rank rule (95 % interval) |")
        print("|---|---|---|---|---|---|---|---|")
        for m, e in zip(methods, E):
            by_kind = [e[test & (kind == k)].mean() for k in range(3)]
            d = (e - ref)[test].reshape(len(parcels), 3).mean(axis=1)
            lo, hi = bootstrap(d)
            delta = "" if m == REFERENCE else f"{d.mean():+.2f} ({lo:+.2f}, {hi:+.2f})"
            print(f"| {m} | {e[test].mean():.2f} | {np.median(e[test]):.2f} | "
                  + " | ".join(f"{v:.2f}" for v in by_kind)
                  + f" | {np.median(e[test & (kind == 1)]):.2f} | {delta} |")
        info = json.loads(str(z["info"]))
        print("\nChosen settings:\n")
        for key in ("global (lam1, lam2), grid", "rank rule, tuned", "rank rule, tuned with lam1",
                    "global (lam1, lam2), gradient"):
            print(f"- {key}: {info[key]}")
        for key in ("per decile (lam1, lam2), grid", "per decile (lam1, lam2), gradient"):
            picks = "; ".join(f"({a:.3g}, {b:.1e})" for a, b in info[key]["picks"])
            print(f"- {key}: {picks}")
        print()


PAIRS = [("per decile curve, gradient", "rank rule, paper crossing (0.001 / 0.1)"),
         ("per decile curve, gradient", "rank rule, tuned with lam1"),
         ("per decile curve, gradient", "per decile (lam1, lam2), grid"),
         ("per decile curve, gradient", "per decile (lam1, lam2), gradient"),
         ("global (lam1, lam2), gradient", "global (lam1, lam2), grid"),
         ("global curve, gradient", "global (lam1, lam2), gradient"),
         ("global (lam1, lam2), gradient", "rank rule, paper crossing (0.001 / 0.1)")]


def e3_pairs(names):
    """Paired differences between rules, bootstrapped over held-out parcels."""
    done = [n for n in names if os.path.exists(os.path.join(CACHE, f"selection_{n}.npz"))]
    print("### Paired differences in held-out mean peak error, mm (95 % interval)\n")
    print("| first rule minus second rule | " + " | ".join(done) + " |")
    print("|---|" + "---|" * len(done))
    cells = {pair: [] for pair in PAIRS}
    for name in done:
        z = np.load(os.path.join(CACHE, f"selection_{name}.npz"))
        methods, E, test = [str(n) for n in z["names"]], z["errors"], z["test"]
        for a, b in PAIRS:
            d = (E[methods.index(a)] - E[methods.index(b)])[test].reshape(-1, 3).mean(axis=1)
            lo, hi = bootstrap(d)
            cells[(a, b)].append(f"{d.mean():+.2f} ({lo:+.2f}, {hi:+.2f})")
    for (a, b), row in cells.items():
        print(f"| {a} minus {b} | " + " | ".join(row) + " |")
    print()


def main():
    names = sys.argv[1:] or list(PROBES)
    grids = {n: np.load(os.path.join(CACHE, f"grid_{n}.npz")) for n in names}
    e1(names, grids)
    e2(names, grids)
    e3(names)
    e3_pairs(names)


if __name__ == "__main__":
    main()
