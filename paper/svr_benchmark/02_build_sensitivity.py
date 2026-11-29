"""Step 2: three whole-head probes and their FEM sensitivity matrices.

The paper's probes are defined by optode counts (sparse 34 + 32,
medium 58 + 144, high density 165 + 496). The exact layouts are not public,
so each probe is generated here as a quasi-uniform covering of the scalp
above MNI z = -15 mm with the same counts: farthest-point sampling, a few
Lloyd relaxation steps, then a source/detector assignment that maximises
the number of usable pairs. Sensitivities are computed for all
source-detector pairs up to 42 mm apart; the channels kept are the shortest
ones that the FEM models well, as many as the paper's probe has
(see ``common.prune_channels``).

    uv run python paper/svr_benchmark/02_build_sensitivity.py [probe ...]

Output: paper/cache/svr/probe_{sparse,medium,high}.npz
"""

import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from common import (CACHE, MAX_CHANNEL_MM, MUA, MUSP, N_IN, N_OUT, PROBES,
                    Z_CAP, load_head, prune_channels)


def scalp_cap(head):
    """Outer-surface nodes above the cap line, with their surface area."""
    face, node = head["face"], head["node"]
    tri = node[face]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    node_area = np.zeros(len(node))
    for k in range(3):
        np.add.at(node_area, face[:, k], area / 3.0)
    idx = np.flatnonzero((node_area > 0) & (node[:, 2] > Z_CAP))
    return idx, node_area[idx]


def layout(xyz, area, n_sites, n_lloyd=20):
    """Quasi-uniform sites on the cap: farthest-point sampling + Lloyd."""
    sites = [int(np.argmax(xyz[:, 2]))]
    dist = np.linalg.norm(xyz - xyz[sites[0]], axis=1)
    for _ in range(n_sites - 1):
        sites.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(xyz - xyz[sites[-1]], axis=1))
    sites = np.array(sites)
    tree = cKDTree(xyz)
    for _ in range(n_lloyd):
        owner = cKDTree(xyz[sites]).query(xyz)[1]
        cent = np.zeros((n_sites, 3))
        np.add.at(cent, owner, xyz * area[:, None])
        cent /= np.bincount(owner, weights=area, minlength=n_sites)[:, None]
        sites = tree.query(cent)[1]
    assert len(np.unique(sites)) == n_sites
    return sites


def assign(pos, n_src, d_max, rng, n_prop=40000):
    """Choose which sites are sources so that most pairs <= d_max are usable."""
    n = len(pos)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    W = ((d <= d_max) & (d > 0)).astype(float)
    # start from sources spread evenly (farthest-point sampling among sites)
    src = [0]
    dist = d[0].copy()
    for _ in range(n_src - 1):
        src.append(int(np.argmax(dist)))
        dist = np.minimum(dist, d[src[-1]])
    is_src = np.zeros(n, dtype=bool)
    is_src[src] = True

    def score(mask):
        return W[mask][:, ~mask].sum()

    best = score(is_src)
    for _ in range(n_prop):
        i = rng.choice(np.flatnonzero(is_src))
        j = rng.choice(np.flatnonzero(~is_src))
        is_src[i], is_src[j] = False, True
        new = score(is_src)
        if new > best:
            best = new
        else:
            is_src[i], is_src[j] = True, False
    return is_src


def main():
    from dot_jax.spectral import compute_sensitivity_sparse, factorize_cw_sparse

    head = load_head()
    mesh, node, recon = head["mesh"], head["node"], head["recon"]
    mua, musp = MUA[head["label"]], MUSP[head["label"]]
    cap, cap_area = scalp_cap(head)
    print(f"cap: {len(cap)} surface nodes, {cap_area.sum() / 100:.0f} cm^2; "
          f"reconstruction nodes: {len(recon)} "
          f"({(head['group'] == 0).sum()} brain, {(head['group'] == 1).sum()} scalp)")
    rng = np.random.default_rng(0)
    t0 = time.time()
    factor = factorize_cw_sparse(mesh, mua, musp, N_IN, N_OUT)
    print(f"factorised {mesh.nn} nodes in {time.time() - t0:.0f} s", flush=True)

    for name in (sys.argv[1:] or list(PROBES)):
        spec = PROBES[name]
        t0 = time.time()
        n_sites = spec["n_src"] + spec["n_det"]
        pos = node[cap[layout(node[cap], cap_area, n_sites)]]
        is_src = assign(pos, spec["n_src"], MAX_CHANNEL_MM, rng,
                        n_prop=40000 if n_sites < 300 else 4000)
        srcpos, detpos = pos[is_src], pos[~is_src]
        d = np.linalg.norm(srcpos[:, None] - detpos[None], axis=-1)
        channels = np.argwhere(d <= MAX_CHANNEL_MM)
        dist = d[channels[:, 0], channels[:, 1]]
        nn_dist = np.sort(np.linalg.norm(pos[:, None] - pos[None], axis=-1), axis=1)[:, 1]

        A, meas = compute_sensitivity_sparse(
            mesh, mua, musp, srcpos, detpos, channels=channels,
            n_in=N_IN, n_out=N_OUT, source_depth=1.0 / MUSP[1], nodes=recon,
            factor=factor)
        keep = prune_channels(A, meas, dist, spec["paper_channels"])
        print(f"{name}: {spec['n_src']} src + {spec['n_det']} det, "
              f"site spacing {np.median(nn_dist):.1f} mm, {len(channels)} pairs up to "
              f"{MAX_CHANNEL_MM:.0f} mm, min fluence {meas.min():.2e}", flush=True)
        A, meas, channels, dist = A[keep], meas[keep], channels[keep], dist[keep]
        neg = -np.minimum(A, 0.0).sum() / np.abs(A).sum()
        print(f"  kept {len(keep)} channels (paper {spec['paper_channels']}), separation "
              f"{dist.min():.0f}-{dist.max():.0f} mm (median {np.median(dist):.0f}); "
              f"min fluence {meas.min():.2e}, negative sensitivity mass {neg:.1e}; "
              f"{time.time() - t0:.0f} s", flush=True)
        np.savez(os.path.join(CACHE, f"probe_{name}.npz"),
                 A=A, meas=meas, srcpos=srcpos, detpos=detpos,
                 channels=channels, dist=dist)


if __name__ == "__main__":
    main()
