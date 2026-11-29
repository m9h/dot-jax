"""Step 4: how should the SVR regularisation be chosen?

Compares, on held-out parcels with fresh noise,

* fixed settings: the field default, the best global lam2, the best global
  (lam1, lam2) of the grid;
* the sensitivity-rank rule of Harmening et al. (2026): a small lam2 for
  targets below a crossing percentile of the probe's source sensitivity
  distribution and the default above it, with the paper's crossing and
  with every part of the rule tuned on the training parcels;
* the same idea with one grid-tuned (lam1, lam2) per sensitivity decile;
* gradient fitting through the reconstruction (dot_jax.regopt): continuous
  (lam1, lam2) and a free-form penalty curve w(sensitivity), fitted once for
  all targets and once per sensitivity decile. Every step simulates the
  training sources with fresh measurement noise.

Everything is tuned on the sources of 500 parcels with one noise realisation
and scored on the sources of the other 500 parcels with another.

Rules that depend on the target's rank assume, as the paper's guideline
does, that the region of interest is known before reconstructing.

    uv run python paper/svr_benchmark/04_selection.py [probe ...]

Needs grid_{probe}.npz from step 3. Output: paper/cache/svr/selection_{probe}.npz
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from common import CACHE, PROBES, load_head  # noqa: E402
from sim import (add_noise, choose_targets, kernel, percentile_of, score,  # noqa: E402
                 setup, simulate, svr_prior)

from dot_jax.regopt import (adam, basis_reconstruct, hat_basis, kernel_basis,  # noqa: E402
                            peak_localization_error, soft_localization_error,
                            top_eigenvalue)

PAPER_CROSSING = {"sparse": 85.0, "medium": 79.0, "high": 76.0}   # source distribution
KNOTS = np.arange(-10.0, 0.01, 0.25)   # log10 of the normalised squared sensitivity density
N_BINS = 10
N_NODES_FIT = 15000                    # brain nodes on which the training loss is evaluated
STEPS = int(os.environ.get("SVR_STEPS", 120))
WORKERS = int(os.environ.get("SVR_WORKERS", 4))    # fits running side by side
BATCH = 300                            # training sources per step of a fit for all targets
STARTS = ((-2.0, -1.0), (-1.0, -3.0), (0.0, -5.0))   # log10 (lam1, lam2); the first is the default
BETA = 50.0
SMOOTH = 0.05                          # mm per unit squared second difference of log w


# ----------------------------------------------------------------------------
# grid-based rules
# ----------------------------------------------------------------------------

def grid_rules(g, rank, train, test, crossing):
    """Per-source test errors of every rule that only needs the grid."""
    e_tr, e_te = g["err"][0], g["err"][1]              # [lam1, lam2, source]
    lam1, lam2 = g["lam1"], g["lam2"]
    i1 = int(np.argmin(np.abs(lam1 - 0.01)))
    j = {v: int(np.argmin(np.abs(np.log10(lam2) - np.log10(v)))) for v in (1e-3, 0.1, 1.0)}
    out, info = {}, {}

    out["default (0.01, 0.1)"] = e_te[i1, j[0.1]]

    jb = int(np.argmin(e_tr[i1][:, train].mean(axis=1)))
    out["global lam2, grid"] = e_te[i1, jb]
    info["global lam2, grid"] = dict(lam2=float(lam2[jb]))

    m = e_tr[:, :, train].mean(axis=2)
    ib, jb = np.unravel_index(np.argmin(m), m.shape)
    out["global (lam1, lam2), grid"] = e_te[ib, jb]
    info["global (lam1, lam2), grid"] = dict(lam1=float(lam1[ib]), lam2=float(lam2[jb]))

    for high in (0.1, 1.0):
        key = f"rank rule, paper crossing (0.001 / {high:g})"
        out[key] = np.where(rank < crossing, e_te[i1, j[1e-3]], e_te[i1, j[high]])
        info[key] = dict(crossing=crossing)

    # rank rule with crossing, low and high lam2 tuned on the training parcels
    best = (np.inf,)
    for c in np.arange(5.0, 96.0, 5.0):
        lo, hi = train & (rank < c), train & (rank >= c)
        jl = int(np.argmin(e_tr[i1][:, lo].sum(axis=1)))
        jh = int(np.argmin(e_tr[i1][:, hi].sum(axis=1)))
        total = e_tr[i1, jl, lo].sum() + e_tr[i1, jh, hi].sum()
        if total < best[0]:
            best = (total, c, jl, jh)
    _, c, jl, jh = best
    out["rank rule, tuned"] = np.where(rank < c, e_te[i1, jl], e_te[i1, jh])
    info["rank rule, tuned"] = dict(crossing=float(c), low=float(lam2[jl]), high=float(lam2[jh]))

    # the same with lam1 free on either side of the crossing
    flat_tr = e_tr.reshape(-1, e_tr.shape[-1])
    flat_te = e_te.reshape(-1, e_te.shape[-1])
    best = (np.inf,)
    for c in np.arange(5.0, 96.0, 5.0):
        lo, hi = train & (rank < c), train & (rank >= c)
        kl = int(np.argmin(flat_tr[:, lo].sum(axis=1)))
        kh = int(np.argmin(flat_tr[:, hi].sum(axis=1)))
        total = flat_tr[kl, lo].sum() + flat_tr[kh, hi].sum()
        if total < best[0]:
            best = (total, c, kl, kh)
    _, c, kl, kh = best
    out["rank rule, tuned with lam1"] = np.where(rank < c, flat_te[kl], flat_te[kh])
    pair = lambda k: (float(lam1[k // len(lam2)]), float(lam2[k % len(lam2)]))  # noqa: E731
    info["rank rule, tuned with lam1"] = dict(crossing=float(c), low=pair(kl), high=pair(kh))

    # one (lam1, lam2) per sensitivity decile
    dec = np.minimum((rank / (100.0 / N_BINS)).astype(int), N_BINS - 1)
    e = np.zeros(e_te.shape[-1])
    picks = []
    for b in range(N_BINS):
        m = e_tr[:, :, train & (dec == b)].mean(axis=2)
        ib, jb = np.unravel_index(np.argmin(m), m.shape)
        e[dec == b] = e_te[ib, jb, dec == b]
        picks.append((float(lam1[ib]), float(lam2[jb])))
    out["per decile (lam1, lam2), grid"] = e
    info["per decile (lam1, lam2), grid"] = dict(picks=picks)

    # bound: the best grid point for every single source (needs the truth)
    out["oracle (lam1, lam2) per source (bound)"] = flat_te.min(axis=0)
    return out, info, dec


# ----------------------------------------------------------------------------
# gradient fitting
# ----------------------------------------------------------------------------

class Fitter:
    """Kernels of a hat basis over the sensitivity, shared by all fits of a probe.

    The kernels and the sensitivity columns are handed to the compiled
    functions as arguments: closed over they would be baked into the program
    as constants, 13 GB of them for the high-density probe.
    """

    def __init__(self, P):
        self.P = P
        group, A = P["group"], P["A"]
        u = P["sd2"] / P["gmax"][group]
        q = np.log10(np.clip(u, 10.0 ** KNOTS[0], 1.0))
        Bq = np.asarray(hat_basis(jnp.asarray(q), jnp.asarray(KNOTS)))
        K = len(KNOTS)
        B = np.zeros((len(q), 2 * K))
        for gi in (0, 1):
            B[group == gi, gi * K:(gi + 1) * K] = Bq[group == gi]
        # w = B @ c reproduces the SVR prior for c_k = 1 / (10^knot_k + lam2)
        self.B = B / (P["nvol"] * P["gmax"][group])[:, None]
        self.G = kernel_basis(A, self.B)
        # the training loss looks at a random subset of the brain nodes
        sub = np.sort(np.random.default_rng(3).choice(
            len(P["brain"]), size=N_NODES_FIT, replace=False))
        self.A_b = jnp.asarray(A[:, P["brain"][sub]])
        self.B_b = jnp.asarray(self.B[P["brain"][sub]])
        self.xyz = jnp.asarray(P["coords"][sub])
        self.uk = jnp.asarray(np.tile(10.0 ** KNOTS, 2))

    # -- parametrisations ----------------------------------------------------
    def coeff(self, params):
        if "logc" in params:
            return jnp.exp(params["logc"])
        return 1.0 / (self.uk + 10.0 ** params["log_lam2"])

    def images(self, params, Y, G, A_b, B_b):
        c = self.coeff(params)
        ridge = 10.0 ** (2.0 * params["log_lam1"]) * top_eigenvalue(
            jnp.tensordot(c, G, axes=1), iters=60)
        return basis_reconstruct(G, c, Y, None, A_b, B_b, ridge=ridge)

    def fit(self, Y_clean, Y_val, pos, sigma, init, batch_size=None, steps=STEPS,
            lr=0.05, seed=0, check=5):
        """Descend the soft localisation error with fresh measurement noise
        (and, with ``batch_size``, a fresh subset of the sources) at every
        step. Returns the iterate with the lowest peak error on the training
        sources with the validation noise ``Y_val``, checked every few steps,
        and that error at the start and at the end.
        """
        n = Y_clean.shape[1]
        size = min(batch_size or n, n)
        rng = np.random.default_rng(seed)

        def batch(step):
            idx = rng.choice(n, size=size, replace=False) if size < n else np.arange(n)
            noise = sigma * rng.standard_normal((Y_clean.shape[0], size))
            return (jnp.asarray(Y_clean[:, idx] + noise), jnp.asarray(pos[idx]),
                    self.G, self.A_b, self.B_b)

        def loss(params, Y, pos, G, A_b, B_b):
            value = jnp.mean(soft_localization_error(
                self.images(params, Y, G, A_b, B_b), self.xyz, pos, beta=BETA))
            if "logc" in params:
                d2 = jnp.diff(params["logc"].reshape(2, -1), n=2, axis=1)
                value = value + SMOOTH * jnp.mean(d2 ** 2)
            return value

        Y_val, pos_val = jnp.asarray(Y_val), jnp.asarray(pos)
        hard_fn = jax.jit(lambda params, G, A_b, B_b: jnp.mean(peak_localization_error(
            self.images(params, Y_val, G, A_b, B_b), self.xyz, pos_val)))
        hard = lambda params: hard_fn(params, self.G, self.A_b, self.B_b)  # noqa: E731
        best = [float(hard(init)), init]
        first = best[0]

        def callback(step, value, params):
            if step % check == 0:
                e = float(hard(params))
                if e < best[0]:
                    best[0], best[1] = e, params

        last, _ = adam(loss, init, steps=steps, lr=lr, callback=callback, batch=batch)
        callback(0, None, last)
        return best[1], first, best[0]

    def fit_svr(self, Y_clean, Y_val, pos, sigma, batch_size=None):
        """Best (lam1, lam2) over the starting points, then a free curve from it."""
        fits = [self.fit(Y_clean, Y_val, pos, sigma,
                         dict(log_lam1=jnp.asarray(a), log_lam2=jnp.asarray(b)),
                         batch_size=batch_size) for a, b in STARTS]
        p_svr, e0, e1 = min(fits, key=lambda f: f[2])
        p_cur, _, e2 = self.fit(Y_clean, Y_val, pos, sigma, self.curve_init(p_svr),
                                batch_size=batch_size)
        return p_svr, p_cur, (fits[0][1], e1, e2)

    def curve_init(self, params):
        return dict(log_lam1=params["log_lam1"],
                    logc=jnp.log(self.coeff(params)))

    # -- exact evaluation ------------------------------------------------------
    def evaluate(self, params, Y, tgt):
        """Peak error with all channels and all brain nodes."""
        if "logc" in params:
            w = self.B @ np.exp(np.asarray(params["logc"]))
        else:
            w = svr_prior(self.P, 10.0 ** float(params["log_lam2"]))
        K, smax = kernel(self.P, w)
        return score(self.P, K, 10.0 ** (2.0 * float(params["log_lam1"])) * smax, w, Y, tgt)[0]


def main():
    names = sys.argv[1:] or list(PROBES)
    head = load_head()
    for name in names:
        t0 = time.time()
        g = np.load(os.path.join(CACHE, f"grid_{name}.npz"))
        P = setup(name, head)
        tgt = choose_targets(P).ravel()
        assert np.array_equal(tgt, g["tgt"].ravel())
        Y, sigma = simulate(P, tgt)
        Y_train, Y_test = add_noise(Y, sigma, 0), add_noise(Y, sigma, 1)
        pos = P["coords"][tgt]

        parcels = np.random.default_rng(2026).permutation(1000) + 1
        train = np.isin(g["parcel"], parcels[:500])
        test = ~train
        rank = percentile_of(g["sens"], g["sens"])            # source distribution
        errors, info, dec = grid_rules(g, rank, train, test, PAPER_CROSSING[name])

        fitter = Fitter(P)
        print(f"{name}: basis kernels ready [{time.time() - t0:.0f} s]", flush=True)
        lam = lambda p: (10 ** float(p["log_lam1"]), 10 ** float(p["log_lam2"]))  # noqa: E731
        curve = lambda p: dict(lam1=10 ** float(p["log_lam1"]),                   # noqa: E731
                               logc=np.asarray(p["logc"]).tolist())

        # One fit for all targets (minibatches of sources), then one per
        # sensitivity decile of the target. The fits are independent and each
        # has its own random stream, so they run side by side.
        jobs = [("all targets", train, test, BATCH)]
        jobs += [(f"decile {b}", train & (dec == b), test & (dec == b), None)
                 for b in range(N_BINS)]

        def run(job):
            label, tr, te, batch_size = job
            tr, te = np.flatnonzero(tr), np.flatnonzero(te)
            p_svr, p_cur, e = fitter.fit_svr(Y[:, tr], Y_train[:, tr], pos[tr], sigma,
                                             batch_size)
            e_svr = fitter.evaluate(p_svr, Y_test[:, te], tgt[te])
            e_cur = fitter.evaluate(p_cur, Y_test[:, te], tgt[te])
            print(f"  {label}: {len(tr)} training sources, (lam1, lam2) = "
                  f"({lam(p_svr)[0]:.4f}, {lam(p_svr)[1]:.2e}), training peak error "
                  f"{e[0]:.2f} -> {e[1]:.2f} -> curve {e[2]:.2f} mm; held out "
                  f"{e_svr.mean():.2f} and {e_cur.mean():.2f} mm "
                  f"[{time.time() - t0:.0f} s]", flush=True)
            return te, p_svr, p_cur, e_svr, e_cur

        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(run, jobs))

        te, p_svr, p_cur, e_svr, e_cur = results[0]
        for key, e, setting in (("global (lam1, lam2), gradient", e_svr,
                                 dict(lam1=lam(p_svr)[0], lam2=lam(p_svr)[1])),
                                ("global curve, gradient", e_cur, curve(p_cur))):
            errors[key] = np.full(len(tgt), np.nan)
            errors[key][te] = e
            info[key] = setting
        e_svr, e_cur = np.full(len(tgt), np.nan), np.full(len(tgt), np.nan)
        for te, _, _, e1, e2 in results[1:]:
            e_svr[te], e_cur[te] = e1, e2
        errors["per decile (lam1, lam2), gradient"] = e_svr
        errors["per decile curve, gradient"] = e_cur
        info["per decile (lam1, lam2), gradient"] = dict(picks=[lam(r[1]) for r in results[1:]])
        info["per decile curve, gradient"] = dict(curves=[curve(r[2]) for r in results[1:]])

        print(f"  held-out peak error, mean / median (mm) over {test.sum()} sources")
        for key, e in errors.items():
            print(f"    {key:42s} {e[test].mean():6.2f} {np.median(e[test]):6.2f}", flush=True)
        np.savez(os.path.join(CACHE, f"selection_{name}.npz"),
                 names=np.array(list(errors)), errors=np.array(list(errors.values())),
                 train=train, test=test, rank=rank, decile=dec, parcel=g["parcel"],
                 knots=KNOTS, info=json.dumps(info))


if __name__ == "__main__":
    main()
