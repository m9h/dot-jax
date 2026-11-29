"""Shared pieces of the SVR benchmark (head model, probes, constants)."""

import os

import numpy as np

CACHE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "cache", "svr"))

SCALP, SKULL, CSF, GM, WM = 1, 2, 3, 4, 5

# Cedalion default tissue properties (cedalion/dot/tissue_properties.py), as
# used by Harmening et al. 2026, indexed by tissue label. The CSF scattering
# is raised from 0.01 to 0.3 /mm so that the diffusion approximation holds
# (Custo et al. 2006). Refractive index 1.0 everywhere, as in Cedalion.
MUA = np.array([0.0, 0.0191, 0.0136, 0.0026, 0.0186, 0.0186])
MUSP = np.array([0.0, 0.66, 0.86, 0.30, 1.10, 1.10])
N_IN, N_OUT = 1.0, 1.0

# Optode counts of the three whole-head probes in the paper
PROBES = {
    "sparse": dict(n_src=34, n_det=32, paper_channels=112),
    "medium": dict(n_src=58, n_det=144, paper_channels=592),
    "high": dict(n_src=165, n_det=496, paper_channels=4404),
}
Z_CAP = -15.0          # the cap covers the scalp above this MNI z (mm)
MAX_CHANNEL_MM = 42.0  # longest source-detector separation computed
MIN_CHANNEL_MM = 12.0  # shortest channel of the paper's high-density probe
MAX_NEGATIVE = 0.05    # largest negative share of a sensitivity row

# Yeo-17 network name -> the seven networks and coverage classes of the paper
NETWORK7 = {
    "VisCent": "Visual", "VisPeri": "Visual",
    "SomMotA": "Somatomotor", "SomMotB": "Somatomotor",
    "DorsAttnA": "DorsalAttention", "DorsAttnB": "DorsalAttention",
    "SalVentAttnA": "SalVentAttn", "SalVentAttnB": "SalVentAttn",
    "LimbicA": "Limbic", "LimbicB": "Limbic",
    "ContA": "Control", "ContB": "Control", "ContC": "Control",
    "DefaultA": "Default", "DefaultB": "Default", "DefaultC": "Default",
    "TempPar": "Default",
}
COVERAGE = {
    "Control": "well", "Somatomotor": "well", "DorsalAttention": "well",
    "Default": "moderate", "SalVentAttn": "moderate", "Visual": "moderate",
    "Limbic": "poor",
}


def parcel_networks(names=None):
    """Yeo 7-network name of each of the 1000 Schaefer parcels."""
    if names is None:
        names = np.load(os.path.join(CACHE, "head.npz"))["parcel_names"]
    return np.array([NETWORK7[str(n).split("_")[2]] for n in names])


def load_head():
    """Load the head mesh and derive the node sets used for reconstruction."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from dot_jax.mesh import FEMMesh

    h = np.load(os.path.join(CACHE, "head.npz"))
    node, elem, label = h["node"], h["elem"], h["label"]
    mesh = FEMMesh.create(node, elem)
    assert mesh.ne == len(elem), "degenerate elements were dropped"

    touches = np.zeros((len(node), 6), dtype=bool)
    for k in range(4):
        touches[elem[:, k], label] = True
    is_brain = touches[:, GM] | touches[:, WM]
    # scalp far below the cap carries no sensitivity: leave it out
    is_scalp = touches[:, SCALP] & ~is_brain & (node[:, 2] > Z_CAP - 25.0)
    recon = np.flatnonzero(is_brain | is_scalp)          # reconstruction nodes
    group = np.where(is_brain[recon], 0, 1)              # 0 brain, 1 scalp

    names = [str(n) for n in h["parcel_names"]]
    net7 = parcel_networks(names)
    return dict(
        mesh=mesh, node=node, elem=elem, label=label,
        nvol=np.asarray(mesh.nvol), face=np.asarray(mesh.face),
        is_brain=is_brain, is_scalp=is_scalp, recon=recon, group=group,
        parcel=h["parcel"], parcel_names=names, net7=net7,
    )


def prune_channels(A, meas, dist, n_keep):
    """Rows to keep: the ``n_keep`` shortest channels the FEM models well.

    A channel is dropped if it is shorter than MIN_CHANNEL_MM (the diffusion
    FEM with a nodal point source is unreliable there), if its predicted
    fluence is not positive, or if more than MAX_NEGATIVE of its sensitivity
    is negative. Of the rest the shortest ``n_keep`` are kept, which matches
    the channel count of the paper's probe.
    """
    negative = -np.minimum(A, 0.0).sum(axis=1) / np.abs(A).sum(axis=1)
    valid = np.flatnonzero((dist >= MIN_CHANNEL_MM) & (meas > 0) & (negative <= MAX_NEGATIVE))
    return np.sort(valid[np.argsort(dist[valid], kind="stable")[:n_keep]])


def load_probe(name):
    """Load a cached probe with its sensitivity matrix on the recon nodes."""
    return dict(np.load(os.path.join(CACHE, f"probe_{name}.npz")))
