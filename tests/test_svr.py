"""Tests for spatially variant regularisation and differentiable
regularisation design (recon.svr_*, regopt, sparse sensitivity)."""

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

jax.config.update("jax_enable_x64", True)

from dot_jax.assembly import assemble_system_cw, assemble_system_cw_sparse
from dot_jax.mesh import FEMMesh
from dot_jax.recon import (
    probe_sensitivity, reconstruct_svr, select_lambda2_rank,
    sensitivity_rank, svr_inverse_operator, svr_penalty,
)
from dot_jax.regopt import (
    adam, basis_reconstruct, effective_resolution, gaussian_blob, hat_basis,
    kernel_basis, peak_localization_error, prior_reconstruct,
    soft_localization_error, top_eigenvalue,
)
from dot_jax.spectral import (
    compute_jacobian_mua, compute_sensitivity_sparse, factorize_cw_sparse,
)


@pytest.fixture
def problem():
    """Random underdetermined problem with a strong sensitivity gradient."""
    rng = np.random.default_rng(0)
    n_meas, n_nodes = 12, 40
    depth = np.linspace(0.0, 4.0, n_nodes)
    J = rng.normal(size=(n_meas, n_nodes)) * np.exp(-depth)[None, :]
    y = rng.normal(size=n_meas)
    return jnp.array(J), jnp.array(y)


@pytest.fixture(scope="module")
def box_mesh():
    """Structured box mesh, 30 x 30 x 20 mm, 2.5 mm spacing.

    Each cube is split into six Kuhn tetrahedra. A Delaunay triangulation
    of grid points is avoided on purpose: its sliver elements break the
    discrete maximum principle and give negative fluence.
    """
    import itertools

    nx, ny, nz, h = 12, 12, 8, 2.5
    grid = np.mgrid[0:nx + 1, 0:ny + 1, 0:nz + 1].reshape(3, -1).T
    cells = np.mgrid[0:nx, 0:ny, 0:nz].reshape(3, -1).T

    def index(ijk):
        return (ijk[:, 0] * (ny + 1) + ijk[:, 1]) * (nz + 1) + ijk[:, 2]

    elem = []
    for perm in itertools.permutations(range(3)):
        offset = np.zeros_like(cells)
        verts = [index(cells)]
        for axis in perm:
            offset = offset.copy()
            offset[:, axis] = 1
            verts.append(index(cells + offset))
        elem.append(np.column_stack(verts))
    return FEMMesh.create(grid * h, np.vstack(elem).astype(np.int32))


def _optodes(mesh):
    """Two sources and three detectors on mesh nodes of the z = 0 face."""
    node = np.asarray(mesh.node)

    def nearest(xy):
        return node[np.argmin(np.linalg.norm(node - np.array([*xy, 0.0]), axis=1))]

    src = np.array([nearest(p) for p in [(7.5, 15.0), (22.5, 15.0)]])
    det = np.array([nearest(p) for p in [(15.0, 7.5), (15.0, 22.5), (15.0, 15.0)]])
    return src, det


# ---------------------------------------------------------------------------
# SVR operator
# ---------------------------------------------------------------------------

class TestSvrPenalty:
    def test_standard_form(self, problem):
        J, _ = problem
        s = jnp.sum(J ** 2, axis=0)
        npt.assert_allclose(svr_penalty(J, 0.1), jnp.sqrt(s + 0.1 * s.max()))

    def test_groups_normalise_separately(self, problem):
        J, _ = problem
        groups = jnp.array([0] * 20 + [1] * 20)
        s = jnp.sum(J ** 2, axis=0)
        L = svr_penalty(J, jnp.array([0.1, 1.0]), groups)
        npt.assert_allclose(L[:20], jnp.sqrt(s[:20] + 0.1 * s[:20].max()))
        npt.assert_allclose(L[20:], jnp.sqrt(s[20:] + 1.0 * s[20:].max()))

    def test_gamma_and_floor(self, problem):
        J, _ = problem
        s = jnp.sum(J ** 2, axis=0)
        L = svr_penalty(J, 0.01, gamma=1.6, floor=1e-3)
        expect = (jnp.maximum(s, 1e-3 * s.max()) + 0.01 * s.max()) ** 0.8
        npt.assert_allclose(L, expect)


    def test_nvol_uniform_mesh_is_voxel_formula(self, problem):
        J, y = problem
        nvol = jnp.full(J.shape[1], 3.0)
        npt.assert_allclose(reconstruct_svr(J, y, 0.05, 0.1, nvol=nvol),
                            reconstruct_svr(J, y, 0.05, 0.1), rtol=1e-8)

    def test_nvol_makes_recon_invariant_to_node_splitting(self, problem):
        """Splitting a node into two half-volume nodes must not change the image."""
        J, y = problem
        rng = np.random.default_rng(3)
        nvol = jnp.array(rng.uniform(0.5, 4.0, J.shape[1]))
        k = 7
        J2 = jnp.concatenate([J.at[:, k].multiply(0.5), 0.5 * J[:, k:k + 1]], axis=1)
        nvol2 = jnp.concatenate([nvol.at[k].multiply(0.5), 0.5 * nvol[k:k + 1]])
        x = reconstruct_svr(J, y, 0.05, 0.01, nvol=nvol)
        x2 = reconstruct_svr(J2, y, 0.05, 0.01, nvol=nvol2)
        npt.assert_allclose(x2[:-1], x, rtol=1e-8)
        npt.assert_allclose(x2[-1], x[k], rtol=1e-8)
        # the plain voxel formula is not invariant
        y2 = reconstruct_svr(J2, y, 0.05, 0.01)
        assert not np.allclose(y2[:-1], reconstruct_svr(J, y, 0.05, 0.01), rtol=1e-3)


class TestReconstructSvr:
    def test_matches_primal_formula(self, problem):
        """Dual form equals W = L^-1 (At^T At + lam1^2 smax I)^-1 At^T."""
        J, y = problem
        lam1, lam2 = 0.05, 0.1
        L = svr_penalty(J, lam2)
        At = J / L[None, :]
        smax = jnp.linalg.eigvalsh(At.T @ At)[-1]
        W = jnp.linalg.solve(At.T @ At + lam1 ** 2 * smax * jnp.eye(J.shape[1]), At.T) / L[:, None]
        npt.assert_allclose(reconstruct_svr(J, y, lam1, lam2), W @ y, rtol=1e-8, atol=1e-12)
        npt.assert_allclose(svr_inverse_operator(J, lam1, lam2), W, rtol=1e-8, atol=1e-12)

    def test_large_lam2_is_tikhonov(self, problem):
        J, y = problem
        lam1 = 0.05
        smax = jnp.linalg.eigvalsh(J @ J.T)[-1]
        x_tik = J.T @ jnp.linalg.solve(J @ J.T + lam1 ** 2 * smax * jnp.eye(J.shape[0]), y)
        x = reconstruct_svr(J, y, lam1, lam2=1e8)
        npt.assert_allclose(x / jnp.abs(x).max(), x_tik / jnp.abs(x_tik).max(), atol=1e-6)

    def test_small_lam2_is_column_normalised(self, problem):
        J, y = problem
        lam1 = 0.05
        norms = jnp.linalg.norm(J, axis=0)
        Jn = J / norms[None, :]
        smax = jnp.linalg.eigvalsh(Jn @ Jn.T)[-1]
        x_cn = Jn.T @ jnp.linalg.solve(Jn @ Jn.T + lam1 ** 2 * smax * jnp.eye(J.shape[0]), y) / norms
        npt.assert_allclose(reconstruct_svr(J, y, lam1, lam2=1e-14), x_cn, rtol=1e-6)

    def test_small_lam2_lifts_deep_nodes(self, problem):
        J, y = problem
        deep = slice(30, 40)
        shallow = slice(0, 10)

        def ratio(lam2):
            x = jnp.abs(reconstruct_svr(J, y, 0.05, lam2))
            return x[deep].mean() / x[shallow].mean()

        assert ratio(1e-3) > ratio(1.0)

    def test_batched_data(self, problem):
        J, y = problem
        Y = jnp.stack([y, 2.0 * y, -y], axis=1)
        X = reconstruct_svr(J, Y, 0.01, 0.1)
        assert X.shape == (J.shape[1], 3)
        npt.assert_allclose(X[:, 1], 2.0 * reconstruct_svr(J, y, 0.01, 0.1), rtol=1e-9)

    def test_differentiable_in_both_parameters(self, problem):
        J, y = problem
        g = jax.grad(lambda p: jnp.sum(reconstruct_svr(J, y, jnp.exp(p[0]), jnp.exp(p[1])) ** 2))(
            jnp.log(jnp.array([0.01, 0.1])))
        assert jnp.all(jnp.isfinite(g)) and jnp.all(g != 0)


class TestSensitivityRank:
    def test_probe_sensitivity(self, problem):
        J, _ = problem
        npt.assert_allclose(probe_sensitivity(J), jnp.abs(J).sum(axis=0))
        nvol = jnp.full(J.shape[1], 2.0)
        npt.assert_allclose(probe_sensitivity(J, nvol), jnp.abs(J).sum(axis=0) / 2.0)

    def test_rank_extremes_and_median(self):
        sens = jnp.arange(1.0, 101.0)
        assert float(sensitivity_rank(sens, 99)) == 100.0
        assert float(sensitivity_rank(sens, 0)) == 1.0
        assert float(sensitivity_rank(sens, 49)) == 50.0

    def test_rank_against_reference_subset(self):
        sens = jnp.arange(1.0, 101.0)
        ref = jnp.arange(50, 100)          # top half defines the distribution
        assert float(sensitivity_rank(sens, 74, reference=ref)) == 50.0
        assert float(sensitivity_rank(sens, 10, reference=ref)) == 0.0

    def test_volume_weighted_rank(self):
        sens = jnp.array([1.0, 2.0, 3.0, 4.0])
        vol = jnp.array([1.0, 1.0, 1.0, 7.0])
        npt.assert_allclose(sensitivity_rank(sens, weights=vol), [10.0, 20.0, 30.0, 100.0])
        npt.assert_allclose(sensitivity_rank(sens, weights=jnp.ones(4)), sensitivity_rank(sens))

    def test_select_lambda2(self):
        lam2 = select_lambda2_rank(jnp.array([10.0, 89.9, 90.0, 99.0]), crossing=90.0)
        npt.assert_allclose(lam2, [1e-3, 1e-3, 0.1, 0.1])


# ---------------------------------------------------------------------------
# Sparse forward path
# ---------------------------------------------------------------------------

class TestSparseForward:
    def test_sparse_system_matches_dense(self, box_mesh):
        rng = np.random.default_rng(2)
        mua = rng.uniform(0.005, 0.02, box_mesh.ne)
        musp = rng.uniform(0.5, 1.5, box_mesh.ne)
        dense = np.asarray(assemble_system_cw(box_mesh, jnp.array(mua), jnp.array(musp)))
        sparse = assemble_system_cw_sparse(box_mesh, mua, musp).toarray()
        npt.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-14)

    def test_scalar_properties(self, box_mesh):
        dense = np.asarray(assemble_system_cw(box_mesh, 0.01, 1.0))
        npt.assert_allclose(assemble_system_cw_sparse(box_mesh, 0.01, 1.0).toarray(),
                            dense, rtol=1e-10, atol=1e-14)

    def test_bad_property_shape(self, box_mesh):
        with pytest.raises(ValueError):
            assemble_system_cw_sparse(box_mesh, np.ones(3), 1.0)

    def test_sensitivity_matches_dense_jacobian(self, box_mesh):
        src, det = _optodes(box_mesh)
        J = np.asarray(compute_jacobian_mua(box_mesh, 0.01, 1.0, jnp.array(src), jnp.array(det)))
        A, _ = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src, det, rytov=False)
        npt.assert_allclose(A, J, rtol=1e-7, atol=1e-16)

    def test_rytov_rows_and_channel_subset(self, box_mesh):
        src, det = _optodes(box_mesh)
        channels = np.array([[0, 2], [1, 0]])
        A, meas = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src, det, channels=channels)
        raw, _ = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src, det,
                                            channels=channels, rytov=False)
        assert A.shape == (2, box_mesh.nn)
        assert np.all(meas > 0) and A.min() > -1e-4 * A.max()
        npt.assert_allclose(A, -raw / meas[:, None], rtol=1e-10)

    def test_rytov_predicts_log_intensity_change(self, box_mesh):
        """A @ dmua approximates -log(I/I0) for a small absorption change."""
        from scipy.sparse.linalg import spsolve

        node = np.asarray(box_mesh.node)
        src, det = _optodes(box_mesh)
        s_node = int(np.argmin(np.linalg.norm(node - src[0], axis=1)))
        d_node = int(np.argmin(np.linalg.norm(node - det[0], axis=1)))
        A, _ = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src[:1], det[:1])

        def measure(mua_elem):
            rhs = np.zeros(box_mesh.nn)
            rhs[s_node] = 1.0
            return spsolve(assemble_system_cw_sparse(box_mesh, mua_elem, 1.0), rhs)[d_node]

        dmua = 1e-5
        od = -np.log(measure(np.full(box_mesh.ne, 0.01 + dmua)) / measure(np.full(box_mesh.ne, 0.01)))
        # nodal lumping of the mass matrix makes this approximate
        npt.assert_allclose(A.sum() * dmua, od, rtol=0.05)

    def test_node_subset(self, box_mesh):
        src, det = _optodes(box_mesh)
        keep = np.array([3, 30, 77])
        full, _ = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src[:1], det[:1])
        sub, _ = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src[:1], det[:1], nodes=keep)
        npt.assert_allclose(sub, full[:, keep])

    def test_reused_factorisation(self, box_mesh):
        src, det = _optodes(box_mesh)
        factor = factorize_cw_sparse(box_mesh, 0.01, 1.0)
        fresh, m0 = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src, det)
        reused, m1 = compute_sensitivity_sparse(box_mesh, 0.01, 1.0, src, det, factor=factor)
        npt.assert_allclose(reused, fresh)
        npt.assert_allclose(m1, m0)


# ---------------------------------------------------------------------------
# Differentiable regularisation design
# ---------------------------------------------------------------------------

class TestMetrics:
    def setup_method(self):
        g = np.mgrid[0:21:2, 0:21:2, 0:11:2].reshape(3, -1).T.astype(float)
        self.coords = jnp.array(g)

    def test_blob_fwhm(self):
        x = gaussian_blob(self.coords, jnp.array([[10.0, 10.0, 4.0]]), fwhm=12.0)[:, 0]
        i = int(jnp.argmin(jnp.linalg.norm(self.coords - jnp.array([16.0, 10.0, 4.0]), axis=1)))
        npt.assert_allclose(float(x.max()), 1.0)
        npt.assert_allclose(float(x[i]), 0.5, rtol=1e-6)

    def test_peak_error(self):
        centers = jnp.array([[10.0, 10.0, 4.0], [4.0, 6.0, 2.0]])
        X = gaussian_blob(self.coords, centers, fwhm=6.0)
        npt.assert_allclose(peak_localization_error(X, self.coords, centers), 0.0, atol=1e-9)
        shifted = centers + jnp.array([4.0, 0.0, 0.0])
        npt.assert_allclose(peak_localization_error(X, self.coords, shifted), 4.0, atol=1e-9)

    def test_effective_resolution_grows_with_width_and_shift(self):
        c = jnp.array([[10.0, 10.0, 4.0]])
        narrow = effective_resolution(gaussian_blob(self.coords, c, 6.0), self.coords, c)
        wide = effective_resolution(gaussian_blob(self.coords, c, 12.0), self.coords, c)
        moved = effective_resolution(gaussian_blob(self.coords, c, 6.0), self.coords,
                                     c + jnp.array([6.0, 0.0, 0.0]))
        assert float(wide[0]) > float(narrow[0])
        assert float(moved[0]) > float(narrow[0])
        npt.assert_allclose(float(wide[0]), 12.0, atol=2.1)   # grid spacing 2 mm

    def test_soft_error_tends_to_hard_error(self):
        c = jnp.array([[10.0, 10.0, 4.0]])
        X = gaussian_blob(self.coords, c, 6.0)
        true = c + jnp.array([6.0, 0.0, 0.0])
        soft = soft_localization_error(X, self.coords, true, beta=2000.0)
        npt.assert_allclose(soft, peak_localization_error(X, self.coords, true), atol=1e-3)
        g = jax.grad(lambda X: soft_localization_error(X, self.coords, true, 40.0)[0])(X)
        assert jnp.all(jnp.isfinite(g))


class TestPriorReconstruct:
    def test_equals_svr(self, problem):
        J, y = problem
        w = 1.0 / svr_penalty(J, 0.1) ** 2
        npt.assert_allclose(prior_reconstruct(J, w, y, 0.01), reconstruct_svr(J, y, 0.01, 0.1),
                            rtol=1e-8)

    def test_scale_invariant(self, problem):
        J, y = problem
        w = 1.0 / svr_penalty(J, 0.1) ** 2
        npt.assert_allclose(prior_reconstruct(J, 7.0 * w, y, 0.01),
                            prior_reconstruct(J, w, y, 0.01), rtol=1e-8)

    def test_output_subset(self, problem):
        J, y = problem
        w = 1.0 / svr_penalty(J, 0.1) ** 2
        full = prior_reconstruct(J, w, y, 0.01)
        sub = prior_reconstruct(J, w, y, 0.01, A_out=J[:, 5:15], w_out=w[5:15])
        npt.assert_allclose(sub, full[5:15], rtol=1e-10)

    def test_absolute_ridge(self, problem):
        J, y = problem
        w = 1.0 / svr_penalty(J, 0.1) ** 2
        ridge = 0.01 ** 2 * jnp.linalg.eigvalsh((J * w[None, :]) @ J.T)[-1]
        npt.assert_allclose(prior_reconstruct(J, w, y, ridge=ridge),
                            prior_reconstruct(J, w, y, 0.01), rtol=1e-8)

    def test_gradient_matches_finite_differences(self, problem):
        """The solve is differentiated implicitly; check prior, ridge and data."""
        J, y = problem
        Y = jnp.stack([y, y[::-1]], axis=1)

        def loss(p):
            w = 1.0 / (jnp.sum(J ** 2, axis=0) + jnp.exp(p[0]))
            K = (J * w[None, :]) @ J.T
            ridge = jnp.exp(p[1]) * top_eigenvalue(K, iters=300)
            return jnp.sum(prior_reconstruct(J, w, p[2] * Y, ridge=ridge) ** 3)

        p0 = jnp.array([-2.0, -3.0, 1.3])
        g = jax.grad(loss)(p0)
        h = 1e-5
        fd = jnp.array([(loss(p0.at[i].add(h)) - loss(p0.at[i].add(-h))) / (2 * h)
                        for i in range(3)])
        npt.assert_allclose(g, fd, rtol=1e-5)

    def test_top_eigenvalue_value_and_gradient(self, problem):
        J, _ = problem

        def kern(lam2):
            return (J / svr_penalty(J, lam2)[None, :] ** 2) @ J.T

        npt.assert_allclose(top_eigenvalue(kern(0.1), iters=300),
                            jnp.linalg.eigvalsh(kern(0.1))[-1], rtol=1e-9)
        g_power = jax.grad(lambda l: top_eigenvalue(kern(l), iters=300))(0.1)
        g_exact = jax.grad(lambda l: jnp.linalg.eigvalsh(kern(l))[-1])(0.1)
        npt.assert_allclose(g_power, g_exact, rtol=1e-6)

    def test_hat_basis_partition_of_unity_and_interpolation(self):
        knots = jnp.linspace(-6.0, 0.0, 7)
        q = jnp.array([-9.0, -6.0, -3.25, -0.5, 0.0, 2.0])
        B = hat_basis(q, knots)
        npt.assert_allclose(B.sum(axis=1), 1.0)
        assert jnp.all(B >= 0)
        npt.assert_allclose(B @ knots, jnp.clip(q, -6.0, 0.0), atol=1e-12)

    def test_basis_reconstruct_matches_direct(self, problem):
        J, y = problem
        Y = jnp.stack([y, y[::-1]], axis=1)
        q = jnp.log10(jnp.sum(J ** 2, axis=0) / jnp.sum(J ** 2, axis=0).max())
        knots = jnp.linspace(float(q.min()), 0.0, 5)
        B = hat_basis(q, knots)
        c = jnp.array([5.0, 3.0, 2.0, 1.5, 1.0])
        X = basis_reconstruct(kernel_basis(J, B), c, Y, 0.02, J, B)
        npt.assert_allclose(X, prior_reconstruct(J, B @ c, Y, 0.02), rtol=1e-8)


class TestAdam:
    def test_minimises_quadratic(self):
        target = jnp.array([1.5, -2.0])
        best, hist = adam(lambda p: jnp.sum((p["a"] - target) ** 2), {"a": jnp.zeros(2)},
                          steps=400, lr=0.05)
        npt.assert_allclose(best["a"], target, atol=1e-2)
        assert hist[-1] < hist[0]

    def test_per_step_batches(self):
        """Stochastic targets: the last iterate lands on their mean."""
        rng = np.random.default_rng(0)
        targets = 2.0 + 0.1 * rng.standard_normal((300, 1))
        seen = []

        def batch(step):
            seen.append(step)
            return (jnp.asarray(targets[step - 1]),)

        last, hist = adam(lambda p, t: jnp.sum((p - t) ** 2), jnp.zeros(1),
                          steps=300, lr=0.05, batch=batch)
        assert seen == list(range(1, 301))
        assert hist.shape == (300,)
        npt.assert_allclose(last, 2.0, atol=0.1)

    def test_fits_lambda2_on_localisation_loss(self, problem):
        """Gradient descent on lam2 does not end worse than where it started."""
        J, _ = problem
        coords = jnp.stack([jnp.arange(40.0), jnp.zeros(40), jnp.zeros(40)], axis=1)
        centers = coords[jnp.array([5, 20, 33])]
        Y = J @ gaussian_blob(coords, centers, fwhm=4.0)

        def loss(p):
            X = reconstruct_svr(J, Y, 0.05, jnp.exp(p))
            return jnp.mean(soft_localization_error(X, coords, centers, beta=20.0))

        p0 = jnp.log(0.1)
        best, _ = adam(loss, p0, steps=60, lr=0.1)
        assert float(loss(best)) <= float(loss(p0)) + 1e-12
