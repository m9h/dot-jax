"""Step 1: five-tissue Colin27 head mesh for the SVR benchmark.

Meshes the segmented Colin27 atlas that ships with MCX
(``mcxlab/examples/colin27_v3.mat``) with CGAL through iso2mesh, maps it to
MNI space and labels every brain node with a Schaefer-2018 parcel
(1000 parcels, 17 networks).

    uv run python paper/svr_benchmark/01_build_head.py [--colin PATH]

Output: paper/cache/svr/head.npz
"""

import argparse
import os
import time

import numpy as np
import scipy.io as sio
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

CACHE = os.path.join(os.path.dirname(__file__), "..", "cache", "svr")
COLIN = os.path.expanduser("~/dev/debian/mcx/mcxlab/examples/colin27_v3.mat")

# Colin27 voxel index (0-based, 1 mm) of the MNI origin
MNI_ORIGIN = np.array([90.0, 126.0, 72.0])
Z_CUT = 15            # drop the neck and lower face below MNI z = -57 mm
SCALP, SKULL, CSF, GM, WM = 1, 2, 3, 4, 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colin", default=COLIN)
    ap.add_argument("--radbound", type=float, default=2.5,
                    help="max radius of the surface Delaunay balls (mm)")
    ap.add_argument("--cellsize", type=float, default=2.6,
                    help="max circumradius of the tetrahedra (mm); iso2mesh "
                         "hands its maxvol argument to CGAL as the cell size")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    import iso2mesh as i2m
    from nilearn import datasets
    import nibabel as nib

    vol = sio.loadmat(args.colin)["colin27"].astype(np.uint8)
    vol[vol == 6] = SCALP          # air cavities: sinuses, below the probe
    vol = vol[:, :, Z_CUT:].copy()
    # keep the largest connected component of the head
    lab, _ = ndi.label(vol > 0)
    vol[lab != np.argmax(np.bincount(lab.ravel())[1:]) + 1] = 0
    print("volume", vol.shape, "voxels per label", np.bincount(vol.ravel()))

    t0 = time.time()
    opt = {"radbound": args.radbound, "distbound": 1.0}
    node, elem, _ = i2m.v2m(vol, [], opt, args.cellsize, "cgalmesh")
    node = np.asarray(node)[:, :3].astype(np.float64)
    label = np.asarray(elem)[:, 4].astype(np.int32)
    elem = np.asarray(elem)[:, :4].astype(np.int32)
    if elem.min() == 1:
        elem -= 1
    print(f"cgalmesh: {len(node)} nodes, {len(elem)} elements, {time.time() - t0:.0f} s")

    # drop unreferenced nodes
    used = np.unique(elem)
    remap = -np.ones(len(node), dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    node, elem = node[used], remap[elem]

    # voxel -> world: find the offset convention by matching element labels
    cent = node[elem].mean(axis=1)
    best = None
    for off in (0.0, 0.5, 1.0):
        ijk = np.clip(np.floor(cent - off + 0.5).astype(int), 0, np.array(vol.shape) - 1)
        agree = np.mean(vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]] == label)
        print(f"  voxel offset {off}: element/voxel label agreement {agree:.4f}")
        if best is None or agree > best[1]:
            best = (off, agree)
    off = best[0]
    mni = node - off + np.array([0.0, 0.0, Z_CUT]) - MNI_ORIGIN

    # positive orientation
    v = mni[elem]
    det = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0])
    elem[det < 0] = elem[det < 0][:, [0, 1, 3, 2]]
    print("element volume: min %.3g median %.3g max %.3g mm^3" % tuple(
        np.percentile(np.abs(det) / 6.0, [0, 50, 100])))
    print("elements per tissue", np.bincount(label))

    # node tissue membership (a node belongs to every tissue it touches)
    touches = np.zeros((len(node), 6), dtype=bool)
    for k in range(4):
        touches[elem[:, k], label] = True
    is_brain = touches[:, GM] | touches[:, WM]
    is_gm = touches[:, GM]
    is_scalp = touches[:, SCALP] & ~touches[:, SKULL] & ~is_brain

    # Schaefer parcels for GM nodes: nearest labelled voxel within 4 mm
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=1000, yeo_networks=17, resolution_mm=1)
    img = nib.load(sch.maps)
    data = np.asarray(img.dataobj).astype(np.int32)
    lab_ijk = np.argwhere(data > 0)
    lab_xyz = nib.affines.apply_affine(img.affine, lab_ijk)
    dist, nearest = cKDTree(lab_xyz).query(mni[is_gm], distance_upper_bound=4.0)
    parcel = np.zeros(len(node), dtype=np.int32)
    ok = np.isfinite(dist)
    gm_idx = np.flatnonzero(is_gm)
    hit = lab_ijk[nearest[ok]]
    parcel[gm_idx[ok]] = data[hit[:, 0], hit[:, 1], hit[:, 2]]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in sch.labels]
    if len(names) == 1001:
        names = names[1:]
    print(f"GM nodes {is_gm.sum()}, with a parcel {np.sum(parcel > 0)}, "
          f"parcels hit {len(np.unique(parcel)) - 1} / 1000, "
          f"median distance to atlas {np.median(dist[ok]):.2f} mm")

    np.savez_compressed(
        os.path.join(CACHE, "head.npz"),
        node=mni, elem=elem, label=label,
        is_brain=is_brain, is_gm=is_gm, is_scalp=is_scalp,
        parcel=parcel, parcel_names=np.array(names),
    )
    print("nodes: total %d, brain %d, GM %d, scalp-only %d" % (
        len(node), is_brain.sum(), is_gm.sum(), is_scalp.sum()))


if __name__ == "__main__":
    main()
