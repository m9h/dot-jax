"""Verification experiments for the manuscript.

    uv run --no-sync python paper/experiments/verification.py [check ...]

Writes paper/results/verification.json; naming checks reruns only those and
keeps the rest of the file. The checks run on homogeneous slabs with
mua = 0.01 /mm and musp = 1 /mm, meshed with a conforming structured
tetrahedralisation (six tetrahedra per cube):

  redbirdpy    system matrix against redbirdpy's ``femlhs``
  analytical   FEM fluence against the semi-infinite image-source solution,
               at three mesh resolutions
  solvers      dense LU, sparse CG and sparse direct solves against each other
  jacobian     reverse-mode autodiff of the forward solve against central
               finite differences, and against the lumped adjoint formula
  time_domain  time integral of the time-domain fluence against the
               continuous-wave solve

A Delaunay triangulation of a regular grid is not used: its cubes are split
inconsistently, which leaves interior faces unmatched and makes them look
like boundary faces (the ``delaunay_grid`` entry records how many). The
``atlas_mesh`` entry counts the same defect in ``atlas.generate_head_mesh``,
which fills the head with grid points and triangulates them.
"""

import itertools
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import Delaunay

jax.config.update("jax_enable_x64", True)

from dot_jax.analytical import getreff, semi_infinite_cw  # noqa: E402
from dot_jax.assembly import (assemble_boundary, assemble_mass,  # noqa: E402
                              assemble_stiffness, assemble_system_cw)
from dot_jax.forward import assemble_rhs, forward_cw, forward_cw_sparse  # noqa: E402
from dot_jax.mesh import FEMMesh, compute_face_area  # noqa: E402
from dot_jax.spectral import compute_jacobian_mua, factorize_cw_sparse  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "verification.json")
MUA, MUSP, N_IN, N_OUT = 0.01, 1.0, 1.37, 1.0


def slab(size, dx):
    """Conforming tetrahedral slab, top face at z = 0, tissue at z > 0.

    Each grid cube is cut into six tetrahedra along the same body diagonal
    (Kuhn triangulation), so neighbouring cubes share their face diagonals.
    """
    n = [int(round(s / dx)) + 1 for s in size]
    axes = [np.linspace(0.0, s, k) for s, k in zip(size, n)]
    node = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    idx = np.arange(len(node)).reshape(n)
    base = np.stack([g.ravel() for g in np.meshgrid(*[np.arange(k - 1) for k in n],
                                                    indexing="ij")], axis=1)
    tets = []
    for perm in itertools.permutations(range(3)):
        corners = [base.copy()]
        for axis in perm:
            nxt = corners[-1].copy()
            nxt[:, axis] += 1
            corners.append(nxt)
        tets.append(np.stack([idx[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    return FEMMesh.create(node, np.concatenate(tets).astype(np.int32))


def check_delaunay_grid():
    """Boundary faces found on a Delaunay-triangulated grid against the true count."""
    size, dx = (30.0, 30.0, 20.0), 2.5
    axes = [np.arange(0.0, s + 1e-9, dx) for s in size]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    bad = FEMMesh.create(grid, Delaunay(grid).simplices.astype(np.int32))
    good = slab(size, dx)
    n = [int(round(s / dx)) for s in size]
    return {"nodes": int(good.nn), "true_boundary_faces": 4 * (n[0] * n[1] + n[0] * n[2] + n[1] * n[2]),
            "structured_boundary_faces": int(good.face.shape[0]),
            "delaunay_boundary_faces": int(bad.face.shape[0])}


def check_redbirdpy():
    from redbirdpy.forward import femlhs
    from redbirdpy.utility import deldotdel

    mesh = slab((30.0, 30.0, 20.0), 2.5)
    node, elem, face = (np.asarray(mesh.node), np.asarray(mesh.elem), np.asarray(mesh.face))
    cfg = {"node": node, "elem": elem + 1, "face": face + 1,
           "evol": np.asarray(mesh.evol),
           "area": np.asarray(compute_face_area(mesh.node, mesh.face)),
           "prop": np.column_stack([np.full(len(elem), MUA), np.full(len(elem), MUSP)]),
           "reff": float(getreff(N_IN, N_OUT)), "omega": 0.0}
    dd, _ = deldotdel(cfg)
    ref = femlhs(cfg, dd).toarray()
    ours = np.asarray(assemble_system_cw(mesh, MUA, MUSP, N_IN, N_OUT))
    return {"nodes": int(mesh.nn), "elements": int(mesh.ne),
            "max_rel_diff": float(np.abs(ours - ref).max() / np.abs(ref).max())}


def check_analytical():
    """Pencil beam on a 100 x 100 x 50 mm slab against the image-source solution.

    The analytical model places an isotropic source one transport length
    below the surface; the FEM source is placed at the same point.
    """
    size, rho = (100.0, 100.0, 50.0), np.arange(10.0, 30.1, 5.0)
    surface = np.array([[50.0, 50.0, 0.0]])
    src = surface + np.array([[0.0, 0.0, 1.0 / (MUA + MUSP)]])
    det = np.column_stack([50.0 + rho, np.full_like(rho, 50.0), np.zeros_like(rho)])
    exact = np.asarray(semi_infinite_cw(MUA, MUSP, N_IN, N_OUT, jnp.asarray(surface),
                                        jnp.asarray(det))).reshape(len(rho))
    rows = []
    for dx in (5.0, 2.5, 1.25):
        t0 = time.time()
        mesh = slab(size, dx)
        lu = factorize_cw_sparse(mesh, MUA, MUSP, N_IN, N_OUT)
        phi = lu.solve(np.asarray(assemble_rhs(mesh, jnp.asarray(src)))[:, 0])
        fem = np.asarray(assemble_rhs(mesh, jnp.asarray(det))).T @ phi
        err = fem / exact - 1.0
        rows.append({"dx": dx, "nodes": int(mesh.nn), "elements": int(mesh.ne),
                     "seconds": time.time() - t0, "rel_err": err.tolist(),
                     "max_abs_rel_err": float(np.abs(err).max())})
        print(f"  dx {dx}: {mesh.nn} nodes, rel err {np.round(err, 4)}", flush=True)
    return {"rho": rho.tolist(), "exact": exact.tolist(), "meshes": rows}


def optodes():
    src = jnp.array([[10.0, 15.0, 1.0], [20.0, 15.0, 1.0]])
    det = jnp.array([[15.0, 7.5, 0.0], [15.0, 22.5, 0.0], [25.0, 10.0, 0.0]])
    return src, det


def check_solvers():
    mesh, (src, det) = slab((30.0, 30.0, 20.0), 2.5), optodes()
    dense = np.asarray(forward_cw(mesh, MUA, MUSP, src, det, N_IN, N_OUT).detval)
    cg = np.asarray(forward_cw_sparse(mesh, MUA, MUSP, src, det, N_IN, N_OUT,
                                      rtol=1e-12, atol=1e-14).detval)
    lu = factorize_cw_sparse(mesh, MUA, MUSP, N_IN, N_OUT)
    direct = np.asarray(assemble_rhs(mesh, det)).T @ lu.solve(np.asarray(assemble_rhs(mesh, src)))
    return {"nodes": int(mesh.nn),
            "cg_vs_dense": float(np.abs(cg / dense - 1).max()),
            "direct_vs_dense": float(np.abs(direct / dense - 1).max())}


def check_jacobian():
    """d(detector values) / d(absorption), by autodiff, differences and adjoint formula.

    ``full`` differentiates the whole forward solve, including the dependence
    of the diffusion coefficient D = 1 / (3 (mua + musp)) on absorption.
    ``absorption`` holds D fixed, which is the quantity the adjoint formula
    -phi_s phi_d V approximates (it lumps the mass matrix onto the nodes).
    """
    out = []
    for dx in (5.0, 2.5, 1.25):
        mesh, (src, det) = slab((30.0, 30.0, 20.0), dx), optodes()
        mua0 = jnp.full((mesh.ne,), MUA)
        rhs_src, rhs_det = assemble_rhs(mesh, src), assemble_rhs(mesh, det)
        fixed = (assemble_stiffness(mesh, jnp.full((mesh.ne,), 1.0 / (3.0 * (MUA + MUSP))))
                 + assemble_boundary(mesh, N_IN, N_OUT))

        def full(mua):
            return forward_cw(mesh, mua, MUSP, src, det, N_IN, N_OUT).detval.ravel()

        def absorption(mua):
            phi = jnp.linalg.solve(fixed + assemble_mass(mesh, mua), rhs_src)
            return (rhs_det.T @ phi).ravel()

        t0 = time.time()
        J_full = np.asarray(jax.jacrev(full)(mua0))             # (n_meas, ne)
        seconds = time.time() - t0
        J_abs = np.asarray(jax.jacrev(absorption)(mua0))

        rng = np.random.default_rng(0)
        picks, h = rng.choice(mesh.ne, 25, replace=False), 1e-6

        def fd_error(fn, J):
            fd = np.stack([np.asarray(fn(mua0.at[e].add(h)) - fn(mua0.at[e].add(-h)))
                           / (2 * h) for e in picks], axis=1)
            return float(np.abs(J[:, picks] - fd).max() / np.abs(fd).max())

        # the adjoint formula lives on nodes: share each element equally
        elem = np.asarray(mesh.elem)
        J_node = np.zeros((mesh.nn, J_abs.shape[0]))
        for k in range(4):
            np.add.at(J_node, elem[:, k], 0.25 * J_abs.T)
        J_node = J_node.T
        adj = np.asarray(compute_jacobian_mua(mesh, MUA, MUSP, src, det, N_IN, N_OUT))
        rel_l2 = np.linalg.norm(J_node - adj, axis=1) / np.linalg.norm(adj, axis=1)
        cosine = np.sum(J_node * adj, axis=1) / (np.linalg.norm(J_node, axis=1)
                                                 * np.linalg.norm(adj, axis=1))
        total = np.abs(J_abs.sum(axis=1) / adj.sum(axis=1) - 1.0)
        diffusion = np.abs(J_full.sum(axis=1) / J_abs.sum(axis=1) - 1.0)
        out.append({"dx": dx, "nodes": int(mesh.nn), "elements": int(mesh.ne),
                    "measurements": int(J_abs.shape[0]), "jacrev_seconds": seconds,
                    "fd_max_rel_err_full": fd_error(full, J_full),
                    "fd_max_rel_err_absorption": fd_error(absorption, J_abs),
                    "adjoint_rel_l2_median": float(np.median(rel_l2)),
                    "adjoint_rel_l2_max": float(rel_l2.max()),
                    "adjoint_cosine_min": float(cosine.min()),
                    "adjoint_total_rel_diff_max": float(total.max()),
                    "diffusion_term_rel_max": float(diffusion.max()),
                    "diffusion_term_rel_median": float(np.median(diffusion))})
        print("  ", json.dumps(out[-1]), flush=True)
    return out


def check_time_domain():
    """Time integral of the time-domain fluence against the CW solve.

    The source pulse is a Gaussian centred on t = 0 and the integration
    starts at t = 0, so half of the pulse is injected: the expected ratio of
    the zeroth moment to the CW value is 0.5. The integrator is an explicit
    Runge-Kutta method with a fixed step (a tenth of the pulse width, 10 ps),
    which is stable only while step * rate stays below about 3, where rate
    is the fastest decay rate of the discrete system. Both are recorded.
    """
    from dot_jax.td_forward import assemble_mass_time, dtof_moments, td_forward_cw

    out = []
    for dx in (5.0, 2.5):
        mesh, (src, det) = slab((30.0, 30.0, 20.0), dx), optodes()
        src = src[:1]
        A = np.asarray(assemble_system_cw(mesh, MUA, MUSP, N_IN, N_OUT))
        Mt = np.asarray(assemble_mass_time(mesh, N_IN))
        rate = float(np.abs(np.linalg.eigvals(np.linalg.solve(Mt, A))).max())    # 1 / s
        t0 = time.time()
        td = td_forward_cw(mesh, MUA, MUSP, src, det, N_IN, N_OUT, t_max=5e-9, n_times=1001)
        m0, _, _ = dtof_moments(td.dtof, td.times)
        cw = np.asarray(forward_cw(mesh, MUA, MUSP, src, det, N_IN, N_OUT).detval)[:, 0]
        finite = bool(np.isfinite(np.asarray(td.dtof)).all())
        out.append({"dx": dx, "nodes": int(mesh.nn), "finite": finite,
                    "seconds": time.time() - t0, "step_ps": 10.0,
                    "fastest_rate_per_ps": rate * 1e-12, "step_times_rate": rate * 10e-12,
                    "m0_over_cw": (np.asarray(m0) / cw).tolist() if finite else None})
        print("  ", json.dumps(out[-1]), flush=True)
    return out


def check_atlas_mesh():
    """Boundary faces of the built-in atlas head mesh that lie inside the head."""
    from scipy import ndimage

    from dot_jax.atlas import fetch_mni152_seg, generate_head_mesh

    seg = fetch_mni152_seg()
    mask = seg.sum(axis=-1) > 0.3                    # the function's own tissue mask
    depth = ndimage.distance_transform_edt(mask)     # mm below the mask surface
    origin = np.array([-98.0, -134.0, -72.0])
    out = []
    for max_nodes in (3000, 5000, 20000):
        mesh = generate_head_mesh(seg=seg, max_nodes=max_nodes)
        centre = np.asarray(mesh.node)[np.asarray(mesh.face)].mean(axis=1) - origin
        idx = np.clip(np.round(centre).astype(int), 0, np.array(mask.shape) - 1)
        d = depth[idx[:, 0], idx[:, 1], idx[:, 2]]
        out.append({"max_nodes": max_nodes, "nodes": int(mesh.nn), "elements": int(mesh.ne),
                    "boundary_faces": int(len(d)), "deeper_than_5mm": int((d > 5).sum()),
                    "mask_volume_cm3": float(mask.sum() / 1000.0)})
        print("  ", json.dumps(out[-1]), flush=True)
    return out


CHECKS = {"delaunay_grid": check_delaunay_grid, "atlas_mesh": check_atlas_mesh,
          "redbirdpy": check_redbirdpy, "solvers": check_solvers, "jacobian": check_jacobian,
          "time_domain": check_time_domain, "analytical": check_analytical}


def main():
    names = sys.argv[1:] or list(CHECKS)
    result = {}
    if sys.argv[1:] and os.path.exists(OUT):
        with open(OUT) as f:
            result = json.load(f)
    result.update({"device": str(jax.devices()[0]), "jax": jax.__version__,
                   "mua": MUA, "musp": MUSP, "n_in": N_IN})
    for name in names:
        print(name, flush=True)
        result[name] = CHECKS[name]()
        print("  ", json.dumps(result[name])[:400], flush=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
