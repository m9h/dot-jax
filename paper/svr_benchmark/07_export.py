"""Step 7: export the numbers the manuscript uses to a small JSON file.

    uv run python paper/svr_benchmark/07_export.py [--log DEVICE=PATH ...]

Reads grid_{probe}.npz (step 3) and selection_{probe}.npz (step 4) from the
cache and writes paper/results/svr.json, which is committed so that the
manuscript builds without the multi-gigabyte caches. With ``--log`` the
wall-clock times printed by step 4 are parsed from its log, one log per
device (``--log cpu=run_cpu.log --log gpu=run_gpu.log``).
"""

import json
import os
import re
import sys

import numpy as np

from common import CACHE, COVERAGE, PROBES, parcel_networks
from sim import KINDS, percentile_of

report = __import__("05_report")

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                    "results", "svr.json"))
N_BOOT = 5000


def crossing_block(name, g):
    c, cc, below, above = report.crossing(g)
    e = g["err"].mean(axis=0)[report.at(g["lam1"], 0.01)]
    d = e[report.at(g["lam2"], 1e-3)] - e[report.at(g["lam2"], 1.0)]
    rank = percentile_of(g["sens"], g["sens"])
    edges = np.arange(0.0, 100.1, 5.0)
    curve = [float(d[(rank > a) & (rank <= b)].mean()) for a, b in zip(edges[:-1], edges[1:])]
    return {"source": float(c), "cortex": float(cc),
            "paper_source": report.PAPER_SOURCE[name], "paper_cortex": report.PAPER_CORTEX[name],
            "percentile": (0.5 * (edges[:-1] + edges[1:])).tolist(), "difference_mm": curve,
            "gain_small_typical": float(-np.median(below)),
            "gain_small_largest": float(-below.min()),
            "gain_large_largest": float(above.max())}


def default_block(g):
    net = parcel_networks()
    cover = np.array([COVERAGE[n] for n in net])
    i, j = report.at(g["lam1"], 0.01), report.at(g["lam2"], 0.1)
    e = g["err"][:, i, j].reshape(2, 1000, 3)
    r = g["res"][:, i, j].reshape(2, 1000, 3)[:, cover == "well", 1]
    out = {"median_peak_error": {}, "resolution_median": float(np.median(r)),
           "resolution_p5": float(np.percentile(r, 5))}
    for k, kind in enumerate(KINDS):
        row = {c: float(np.median(e[:, cover == c, k])) for c in ("well", "moderate", "poor")}
        row["all"] = float(np.median(e[:, :, k]))
        out["median_peak_error"][kind] = row
    return out


def selection_block(z):
    methods, E, test, dec = [str(n) for n in z["names"]], z["errors"], z["test"], z["decile"]
    kind = np.tile(np.arange(3), 1000)
    ref = E[methods.index(report.REFERENCE)]
    n_parcels = len(np.unique(z["parcel"][test]))
    rules = {}
    for m, e in zip(methods, E):
        d = (e - ref)[test].reshape(n_parcels, 3).mean(axis=1)
        lo, hi = report.bootstrap(d, N_BOOT)
        rules[m] = {"mean": float(e[test].mean()), "median": float(np.median(e[test])),
                    "mean_by_kind": [float(e[test & (kind == k)].mean()) for k in range(3)],
                    "by_decile": [float(e[test & (dec == b)].mean()) for b in range(10)],
                    "minus_reference": [float(d.mean()), float(lo), float(hi)]}
    pairs = []
    for a, b in report.PAIRS:
        d = (E[methods.index(a)] - E[methods.index(b)])[test].reshape(-1, 3).mean(axis=1)
        lo, hi = report.bootstrap(d, N_BOOT)
        pairs.append({"first": a, "second": b, "mean": float(d.mean()),
                      "lo": float(lo), "hi": float(hi)})
    info = json.loads(str(z["info"]))
    chosen = {k: info[k] for k in ("global (lam1, lam2), grid", "rank rule, tuned",
                                   "rank rule, tuned with lam1", "global (lam1, lam2), gradient")}
    for k in ("per decile (lam1, lam2), grid", "per decile (lam1, lam2), gradient"):
        chosen[k] = info[k]["picks"]
    return {"n_test": int(test.sum()), "n_train": int(z["train"].sum()), "n_parcels": n_parcels,
            "reference": report.REFERENCE, "rules": rules, "pairs": pairs, "chosen": chosen}


def layout_block(name):
    """Optode positions and channel lengths, for the probe figure and table."""
    z = np.load(os.path.join(CACHE, f"probe_{name}.npz"))       # lazy: A is not read
    dist = z["dist"]
    return {"sources_mm": np.round(z["srcpos"], 1).tolist(),
            "detectors_mm": np.round(z["detpos"], 1).tolist(),
            "channel_mm": {"min": float(dist.min()), "median": float(np.median(dist)),
                           "max": float(dist.max())}}


def outline(node):
    """Convex outline of the head seen from above, for the probe figure."""
    from scipy.spatial import ConvexHull
    xy = node[:, :2]
    return np.round(xy[ConvexHull(xy).vertices], 1).tolist()


def parse_log(path):
    """Seconds to the basis kernels and to the last finished fit, per probe."""
    out, name = {}, None
    for line in open(path, errors="replace"):
        m = re.match(r"(\w+): basis kernels ready \[(\d+) s\]", line)
        if m:
            name = m.group(1)
            out[name] = {"kernels_s": int(m.group(2)), "total_s": int(m.group(2))}
            continue
        m = re.match(r"  (all targets|decile \d+): .*\[(\d+) s\]", line)
        if m and name:
            out[name]["total_s"] = max(out[name]["total_s"], int(m.group(2)))
    return out


def main():
    args = sys.argv[1:]
    logs = dict(a.split("=", 1) for a in args[1::2]) if args[:1] == ["--log"] else {}
    head = np.load(os.path.join(CACHE, "head.npz"))
    result = {"head": {"nodes": int(head["node"].shape[0]), "elements": int(head["elem"].shape[0]),
                       "brain_nodes": int(head["is_brain"].sum()), "parcels": 1000,
                       "outline_top_mm": outline(head["node"])},
              "probes": {}, "timings": {dev: parse_log(p) for dev, p in logs.items()}}
    for name, spec in PROBES.items():
        g = np.load(os.path.join(CACHE, f"grid_{name}.npz"))
        z = np.load(os.path.join(CACHE, f"selection_{name}.npz"))
        result["probes"][name] = {
            "sources": spec["n_src"], "detectors": spec["n_det"],
            "channels": spec["paper_channels"],
            "grid": {"lam1": len(g["lam1"]), "lam2": len(g["lam2"]),
                     "noise_realisations": int(g["err"].shape[0]),
                     "simulated_sources": int(g["err"].shape[-1])},
            "layout": layout_block(name),
            "crossing": crossing_block(name, g), "default": default_block(g),
            "selection": selection_block(z)}
        print(name, "done", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
