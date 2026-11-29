"""Simulated sources and SVR reconstruction scoring for the benchmark.

Everything here is numpy/scipy and works on the reconstruction nodes of one
probe (brain and scalp); images are scored on the brain nodes only.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.spatial import cKDTree

from common import load_head, load_probe

FWHM = 12.0
SIGMA = FWHM / (2.0 * np.sqrt(2.0 * np.log(2.0)))
NOISE_FRACTION = 0.002          # of the largest signal on ~30 mm channels
# Half-decade grids. Both ends are natural limits: lam1 = 10 is close to a
# weighted back-projection, lam2 = 1e-8 to a full sensitivity normalisation
# and lam2 = 10 to plain Tikhonov.
LAM1_GRID = 10.0 ** np.arange(-2.5, 1.01, 0.5)
LAM2_GRID = np.concatenate([[1e-8, 1e-7, 1e-6, 1e-5], 10.0 ** np.arange(-4.0, 0.01, 0.5), [10.0]])
KINDS = ("least", "median", "most")


def setup(name, head=None):
    """Everything the experiments need for one probe."""
    head = head or load_head()
    probe = load_probe(name)
    recon, group = head["recon"], head["group"]
    A = probe["A"]
    nvol = head["nvol"][recon]
    brain = np.flatnonzero(group == 0)                    # into recon nodes
    coords = head["node"][recon][brain]
    parcel = head["parcel"][recon][brain]

    sd2 = np.einsum("ij,ij->j", A, A) / nvol ** 2         # squared sensitivity density
    gmax = np.array([sd2[group == g].max() for g in (0, 1)])
    A_b = np.ascontiguousarray(A[:, brain])
    sens = np.abs(A_b).sum(axis=0) / nvol[brain]          # probe sensitivity density

    surface = np.unique(head["face"])
    depth = cKDTree(head["node"][surface]).query(coords)[0]

    return dict(name=name, A=A, A_b=A_b, nvol=nvol, group=group, brain=brain,
                coords=coords, parcel=parcel, sd2=sd2, gmax=gmax, sens=sens,
                depth=depth, dist=probe["dist"], net7=head["net7"])


def choose_targets(P):
    """Least, median and most sensitive node of each parcel: (1000, 3) indices
    into the brain nodes."""
    tgt = np.zeros((1000, 3), dtype=np.int64)
    for p in range(1, 1001):
        idx = np.flatnonzero(P["parcel"] == p)
        order = idx[np.argsort(P["sens"][idx])]
        tgt[p - 1] = order[0], order[len(order) // 2], order[-1]
    return tgt


def simulate(P, tgt):
    """Noise-free measurements of one blob per target and the noise level.

    Returns Y (n_meas, n_tgt) and sigma: 0.2 % of the largest signal seen by
    the channels with a 30 mm source-detector separation.
    """
    A_b = P["A_b"]
    tree = cKDTree(P["coords"])
    Y = np.zeros((A_b.shape[0], len(tgt)))
    for t, node in enumerate(tgt):
        near = np.array(tree.query_ball_point(P["coords"][node], 4.0 * SIGMA))
        d2 = np.sum((P["coords"][near] - P["coords"][node]) ** 2, axis=1)
        Y[:, t] = A_b[:, near] @ np.exp(-0.5 * d2 / SIGMA ** 2)
    ref = np.abs(P["dist"] - 30.0) <= 2.0
    if ref.sum() < 10:
        ref = np.argsort(np.abs(P["dist"] - 30.0))[:10]
    return Y, NOISE_FRACTION * np.abs(Y[ref]).max()


def add_noise(Y, sigma, seed):
    return Y + np.random.default_rng(seed).normal(scale=sigma, size=Y.shape)


def svr_prior(P, lam2, gamma=1.0):
    """Prior variance w = 1 / L^2 of the mesh-consistent SVR penalty.

    L = sqrt(V) * (s + lam2 * max s)^(gamma / 2) with the squared sensitivity
    density s = diag(A^T A) / V^2; brain and scalp nodes each use their own
    maximum (and their own lam2 if two values are given).
    """
    lam2 = np.broadcast_to(np.asarray(lam2, dtype=float), (2,))
    m = P["gmax"][P["group"]]
    return 1.0 / (P["nvol"] * (P["sd2"] + lam2[P["group"]] * m) ** gamma)


def kernel(P, w):
    """K = A diag(w) A^T and its largest eigenvalue."""
    Aw = P["A"] * np.sqrt(w)[None, :]
    K = Aw @ Aw.T
    return K, eigh(K, eigvals_only=True, subset_by_index=[len(K) - 1, len(K) - 1])[0]


def score(P, K, ridge, w, Y, tgt, chunk=250):
    """Peak error, depth error and effective resolution of each reconstruction.

    The image is x = diag(w) A^T (K + ridge I)^-1 y on the brain nodes.
    """
    alpha = cho_solve(cho_factor(K + ridge * np.eye(len(K))), Y)
    A_b, w_b, xyz = P["A_b"], w[P["brain"]], P["coords"]
    err, derr, res = (np.zeros(len(tgt)) for _ in range(3))
    for start in range(0, len(tgt), chunk):
        sl = slice(start, start + chunk)
        X = (A_b.T @ alpha[:, sl]) * w_b[:, None]
        peak = X.argmax(axis=0)
        err[sl] = np.linalg.norm(xyz[peak] - xyz[tgt[sl]], axis=1)
        derr[sl] = P["depth"][peak] - P["depth"][tgt[sl]]
        half = X >= 0.5 * X.max(axis=0, keepdims=True)
        for j, t in enumerate(tgt[sl]):
            res[start + j] = 2.0 * np.linalg.norm(xyz[half[:, j]] - xyz[t], axis=1).max()
    return err, derr, res


def percentile_of(values, reference, weights=None):
    """Percentile rank (0-100) of ``values`` within ``reference``."""
    order = np.argsort(reference)
    w = np.ones(len(reference)) if weights is None else np.asarray(weights)[order]
    cum = np.concatenate([[0.0], np.cumsum(w)])
    return 100.0 * cum[np.searchsorted(reference[order], values, side="right")] / cum[-1]
