"""Step 3: simulate sources and evaluate the SVR parameter grid.

For each probe: place a 12 mm FWHM blob on the least, median and most
sensitive node of each Schaefer parcel (3000 sources), add measurement noise
(two independent realisations), reconstruct with Tikhonov + SVR over a grid of
(lam1, lam2) and score the peak localisation error, depth error and effective
resolution.

    uv run python paper/svr_benchmark/03_grid.py [probe ...]

Output: paper/cache/svr/grid_{probe}.npz with arrays indexed
[noise realisation, lam1, lam2, source]; sources are ordered parcel-major,
(least, median, most) within a parcel.
"""

import os
import sys
import time

import numpy as np

from common import CACHE, PROBES, load_head
from sim import (LAM1_GRID, LAM2_GRID, add_noise, choose_targets, kernel, score,
                 setup, simulate, svr_prior)


def main():
    names = sys.argv[1:] or list(PROBES)
    head = load_head()
    for name in names:
        t0 = time.time()
        P = setup(name, head)
        tgt = choose_targets(P)
        Y, sigma = simulate(P, tgt.ravel())
        snr = np.abs(Y).max(axis=0) / sigma
        print(f"{name}: {P['A'].shape[0]} channels, {len(P['brain'])} brain nodes, "
              f"noise sigma {sigma:.3g}; peak-channel SNR of the least/median/most "
              f"sensitive sources: {np.median(snr.reshape(-1, 3), axis=0).round(1)}", flush=True)
        Yn = [add_noise(Y, sigma, seed) for seed in (0, 1)]

        shape = (2, len(LAM1_GRID), len(LAM2_GRID), tgt.size)
        err, derr, res = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        for j, lam2 in enumerate(LAM2_GRID):
            w = svr_prior(P, lam2)
            K, smax = kernel(P, w)
            for i, lam1 in enumerate(LAM1_GRID):
                for r in range(2):
                    err[r, i, j], derr[r, i, j], res[r, i, j] = score(
                        P, K, lam1 ** 2 * smax, w, Yn[r], tgt.ravel())
            print(f"  lam2={lam2:8.4f}  median peak error (lam1=0.01) by source kind "
                  f"{np.median(err[0, 1, j].reshape(-1, 3), axis=0).round(1)}  "
                  f"[{time.time() - t0:.0f} s]", flush=True)

        cortex = P["parcel"] > 0
        np.savez(os.path.join(CACHE, f"grid_{name}.npz"),
                 lam1=LAM1_GRID, lam2=LAM2_GRID, tgt=tgt, err=err, derr=derr, res=res,
                 sens=P["sens"][tgt.ravel()], depth=P["depth"][tgt.ravel()],
                 parcel=np.repeat(np.arange(1, 1001), 3), sigma=sigma, snr=snr,
                 cortex_sens=P["sens"][cortex],
                 cortex_vol=P["nvol"][P["brain"]][cortex])


if __name__ == "__main__":
    main()
