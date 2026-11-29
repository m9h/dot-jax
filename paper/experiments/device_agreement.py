"""Do two runs of the selection experiment return the same errors?

    python paper/experiments/device_agreement.py gpu=DIR_A cpu=DIR_B [more=DIR_C ...]

Each directory holds ``selection_<probe>.npz`` files written by
``paper/svr_benchmark/04_selection.py`` (copy them out of ``paper/cache/svr``
after a run, because the next run overwrites them). Every pair of runs is
compared on the probes both contain: the largest absolute difference of the
per-source localisation error over all rules and all sources, and the number of
entries that differ at all. Writes paper/results/device_agreement.json.
"""

import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "device_agreement.json")
PROBES = ("sparse", "medium", "high")


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    if len(runs) < 2:
        sys.exit(__doc__)
    result = {"runs": list(runs), "pairs": {}}
    for a, b in itertools.combinations(runs, 2):
        pair = {}
        for name in PROBES:
            fa, fb = (os.path.join(runs[k], f"selection_{name}.npz") for k in (a, b))
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            za, zb = np.load(fa), np.load(fb)
            assert list(za["names"]) == list(zb["names"]), "the runs scored different rules"
            ea, eb = za["errors"], zb["errors"]
            scored = ~np.isnan(ea)             # rules tuned on a source do not score it
            assert np.array_equal(scored, ~np.isnan(eb)), "the runs scored different sources"
            diff = np.abs(ea - eb)[scored]
            pair[name] = {"max_abs_diff_mm": float(diff.max()), "differing": int((diff > 0).sum()),
                          "entries": int(diff.size),
                          "max_abs_diff_of_means_mm": float(np.abs(
                              np.nanmean(ea, axis=1) - np.nanmean(eb, axis=1)).max())}
            print(a, b, name, pair[name], flush=True)
        result["pairs"][f"{a} vs {b}"] = pair
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
