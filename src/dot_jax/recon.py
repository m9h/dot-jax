"""Gauss-Newton image reconstruction.

Linearised image reconstruction for nodal absorption coefficient
using the Born approximation with Tikhonov regularisation.

The adjoint Jacobian follows Arridge (1999) and the Levenberg-Marquardt
regularisation follows the standard formulation in Dehghani et al. (2009).

References
----------
.. [1] S. R. Arridge, "Optical tomography in medical imaging,"
       Inverse Problems, vol. 15, no. 2, pp. R41-R93, 1999.
.. [2] H. Dehghani et al., "Near infrared optical tomography using
       NIRFAST," Int. J. Numer. Methods Biomed. Eng., vol. 25,
       pp. 711-732, 2009.
.. [3] N. Harmening, D. A. Boas, and A. von Luhmann, "Improving DOT
       reconstruction accuracy without MRI: Practical guidelines from
       systematic head model evaluations," Imaging Neuroscience, 2026,
       doi:10.1162/imag.a.1445.

Functions:
    reconstruct_mua: Linearised mua reconstruction from perturbation data
    reconstruct_image: Single-shot reconstruction with depth weighting + L-curve
    solve_dual: Dual-formulation regularised solve (Kernel/Holoscan style)
    svr_penalty: Spatially variant regularisation penalty diag(L)
    svr_inverse_operator: Tikhonov + SVR inverse operator W (x = W y)
    reconstruct_svr: Tikhonov + SVR reconstruction (HD-DOT standard form)
    probe_sensitivity: Sensitivity of every node to the whole probe
    sensitivity_rank: Percentile of a target in the sensitivity distribution
    select_lambda2_rank: Rank-based choice of the SVR parameter
    compute_lcurve: L-curve for regularization parameter selection
    select_lambda_lcurve: Optimal lambda at L-curve corner
    select_lambda_gcv: Optimal lambda via Generalized Cross-Validation
"""

import jax.numpy as jnp

from ._types import ReconResult
from .forward import forward_cw
from .spectral import compute_jacobian_mua


def reconstruct_mua(mesh, data, srcpos, detpos, mua0, musp,
                     n_in=1.37, n_out=1.0, max_steps=1,
                     reg_param=1e-4):
    """Linearised reconstruction of nodal absorption coefficient.

    Single-step (Born approximation) or iterative Gauss-Newton
    reconstruction. At each step::

        delta_mua = (J^T J + lambda * diag(J^T J))^{-1} J^T (data - pred)

    Parameters
    ----------
    mesh : FEMMesh
    data : (n_det, n_src) — measured detector values.
    srcpos : (n_src, 3) — source positions.
    detpos : (n_det, 3) — detector positions.
    mua0 : float — initial/background absorption coefficient.
    musp : float — reduced scattering coefficient (fixed).
    n_in, n_out : float — refractive indices.
    max_steps : int — number of Gauss-Newton iterations.
    reg_param : float — Tikhonov regularisation parameter.

    Returns
    -------
    ReconResult(mua, musp, residuals)
        mua : (nn,) — reconstructed nodal absorption.
        musp : (nn,) — unchanged scattering (returned for completeness).
        residuals : (max_steps + 1,) — residual norm per iteration.
    """
    nn = mesh.nn
    mua_current = mua0  # scalar operating point
    mua_node = jnp.full(nn, mua0)
    residuals = []

    for step in range(max_steps):
        # Forward solve at current operating point
        result = forward_cw(mesh, mua_current, musp, srcpos, detpos, n_in, n_out)
        predicted = result.detval

        # Residual
        diff = data - predicted
        res_norm = jnp.sqrt(jnp.sum(diff ** 2))
        residuals.append(res_norm)

        # Jacobian at current operating point
        J = compute_jacobian_mua(mesh, mua_current, musp, srcpos, detpos, n_in, n_out)

        # Gauss-Newton update with Levenberg-Marquardt (LM) damping:
        #   delta_mua = (J^T J + lambda * diag(J^T J))^{-1} J^T (data - pred)
        # The diag(J^T J) scaling makes the regularisation adaptive to
        # the sensitivity at each node (larger penalty where sensitivity
        # is higher).
        diff_flat = diff.ravel()
        JtJ = J.T @ J
        reg = reg_param * jnp.diag(jnp.diag(JtJ) + 1e-20)
        rhs = J.T @ diff_flat

        delta_mua = jnp.linalg.solve(JtJ + reg, rhs)
        mua_node = mua_node + delta_mua

        # Update the scalar operating point (background mua) to the
        # mean of the current nodal field, clipped to stay positive.
        mua_current = jnp.clip(jnp.mean(mua_node), 1e-6, None)

    # Final residual
    result = forward_cw(mesh, mua_current, musp, srcpos, detpos, n_in, n_out)
    final_res = jnp.sqrt(jnp.sum((data - result.detval) ** 2))
    residuals.append(final_res)

    return ReconResult(
        mua=mua_node,
        musp=jnp.full(nn, musp),
        residuals=jnp.array(residuals),
    )


def reconstruct_image(J, data, depth_weight=True, depth_power=0.5,
                      reg_method="lcurve", reg_param=None):
    """Single-shot image reconstruction with depth weighting and regularization.

    Combines column-norm Jacobian normalization (depth weighting) with
    automatic regularization parameter selection (L-curve or GCV).

    Pipeline:
        1. Optionally apply depth weighting via column-norm^p scaling
        2. Select lambda via L-curve, GCV, or fixed value
        3. Solve (J^T J + lambda I)^{-1} J^T data
        4. Un-weight if depth weighting was applied

    Parameters
    ----------
    J : (n_meas, n_nodes) — Jacobian/sensitivity matrix.
    data : (n_meas,) — measurement perturbation vector.
    depth_weight : bool — apply column-norm depth weighting.
    depth_power : float — exponent for depth compensation (0–1).
        0 = no compensation, 0.5 = standard (Dehghani et al. 2009),
        1 = full column normalization. Default 0.5.
    reg_method : str — 'lcurve', 'gcv', or 'fixed'.
    reg_param : float, optional — fixed lambda (required if reg_method='fixed').

    Returns
    -------
    delta_x : (n_nodes,) — reconstructed parameter perturbation.
    """
    from .spectral import normalize_jacobian

    if depth_weight:
        _, col_norms = normalize_jacobian(J)
        # Partial depth compensation: scale columns by col_norms^p
        # p=0.5 is standard in DOT (balances depth sensitivity without
        # over-amplifying insensitive boundary/deep nodes).
        max_norm = jnp.max(col_norms)
        clamped = jnp.where(col_norms > 0.01 * max_norm,
                            col_norms, 0.01 * max_norm)
        weight = clamped ** depth_power
        J_work = J / weight[None, :]
    else:
        J_work = J
        weight = None

    if reg_method == "lcurve":
        # Use a lambda range scaled to the Jacobian's spectral norm
        # instead of the SVD-based default which fails on normalized J
        jtj_norm = jnp.linalg.norm(J_work.T @ J_work)
        lambdas = jnp.logspace(-6, 0, 50) * jtj_norm
        lam = select_lambda_lcurve(J_work, data, lambdas=lambdas)
    elif reg_method == "gcv":
        jtj_norm = jnp.linalg.norm(J_work.T @ J_work)
        lambdas = jnp.logspace(-6, 0, 50) * jtj_norm
        lam = select_lambda_gcv(J_work, data, lambdas=lambdas)
    elif reg_method == "fixed":
        if reg_param is None:
            raise ValueError("reg_param required when reg_method='fixed'")
        lam = float(reg_param)
    else:
        raise ValueError(f"Unknown reg_method: {reg_method}")

    nn = J_work.shape[1]
    JtJ = J_work.T @ J_work
    x_weighted = jnp.linalg.solve(JtJ + lam * jnp.eye(nn), J_work.T @ data)

    if depth_weight:
        return x_weighted / weight
    return x_weighted


def solve_dual(J, data, reg=0.01):
    """Dual-formulation regularised solve for underdetermined systems.

    Solves x = J^T (J J^T + lambda * sqrt(||JJ^T||) * I)^{-1} d

    This is more efficient than the primal form when n_nodes >> n_meas
    (underdetermined case typical in DOT). Based on the Kernel/NVIDIA
    Holoscan BCI reconstruction pipeline.

    Parameters
    ----------
    J : (n_meas, n_nodes) — Jacobian/sensitivity matrix.
    data : (n_meas,) — measurement vector.
    reg : float — regularization parameter.

    Returns
    -------
    x : (n_nodes,) — reconstructed parameter vector.
    """
    JJt = J @ J.T
    norm_scale = jnp.sqrt(jnp.linalg.norm(JJt))
    H_reg = JJt + reg * norm_scale * jnp.eye(J.shape[0])
    # Symmetrise for numerical stability
    H_reg = 0.5 * (H_reg + H_reg.T)
    alpha = jnp.linalg.solve(H_reg, data)
    return J.T @ alpha


# =============================================================================
# Spatially variant regularisation (SVR)
# =============================================================================
#
# The Tikhonov + SVR inverse used across HD-DOT (Dehghani et al. 2009;
# Eggebrecht et al. 2014) in the dimensionless form of Harmening, Boas &
# von Luhmann (2026, Imaging Neuroscience, doi:10.1162/imag.a.1445):
#
#     min_x ||y - A x||^2 + lam1^2 * s_max * ||L x||^2
#     diag(L) = sqrt(s + lam2 * max(s)),   s = diag(A^T A)
#     W = L^-1 (At^T At + lam1^2 s_max I)^-1 At^T,   At = A L^-1
#
# with s_max the largest eigenvalue of At^T At. lam2 -> 0 is full depth
# weighting (column-normalised A), lam2 -> inf is plain Tikhonov.


def svr_penalty(J, lam2=0.1, groups=None, nvol=None, gamma=1.0, floor=0.0):
    """Diagonal of the spatially variant regularisation operator L.

    ``diag(L) = (max(s, floor * max(s)) + lam2 * max(s)) ** (gamma / 2)``
    with ``s = diag(J^T J)``. The defaults ``gamma=1, floor=0`` give the
    standard HD-DOT operator ``sqrt(s + lam2 * max(s))``.

    The standard operator is written for a regular voxel grid. On an
    unstructured mesh the nodal sensitivity scales with the nodal volume,
    so the penalty would depend on the local mesh density. Passing
    ``nvol`` removes that dependence: ``s`` becomes the squared sensitivity
    *density* ``diag(J^T J) / nvol**2`` and the penalty is integrated over
    volume, ``diag(L) = sqrt(nvol) * (s + lam2 * max(s)) ** (gamma / 2)``.
    The reconstruction is then unchanged when a node is split in two, and
    reduces to the voxel formula when all nodal volumes are equal.

    Parameters
    ----------
    J : (n_meas, n_nodes) — sensitivity matrix.
    lam2 : float or (n_groups,) — SVR parameter (dimensionless). Small
        values lift poorly sensed (deep) nodes, large values flatten the
        penalty towards plain Tikhonov.
    groups : (n_nodes,) int, optional — compartment index per node (for
        example 0 = brain, 1 = scalp). Each compartment is normalised by
        its own ``max(s)`` and may have its own ``lam2``.
    nvol : (n_nodes,), optional — nodal volumes for the mesh-consistent
        form.
    gamma : float — exponent of the depth weighting (1 = standard).
    floor : float — sensitivity floor as a fraction of ``max(s)``.

    Returns
    -------
    L : (n_nodes,) — diagonal of the penalty operator.
    """
    s = jnp.sum(J ** 2, axis=0)
    if nvol is not None:
        s = s / nvol ** 2
    lam2 = jnp.asarray(lam2, dtype=s.dtype)
    if groups is None:
        smax = jnp.max(s)
    else:
        groups = jnp.asarray(groups)
        n_groups = int(groups.max()) + 1
        gmax = jnp.zeros(n_groups, dtype=s.dtype).at[groups].max(s)
        smax = gmax[groups]
        if lam2.ndim > 0:
            lam2 = lam2[groups]
    L = (jnp.maximum(s, floor * smax) + lam2 * smax) ** (0.5 * gamma)
    return L if nvol is None else jnp.sqrt(nvol) * L


def _svr_dual(J, penalty, lam1):
    """Shared dual-form pieces: weighted matrix and regularised kernel."""
    At = J / penalty[None, :]
    K = At @ At.T
    s_max = jnp.linalg.eigvalsh(K)[-1]
    K_reg = K + (lam1 ** 2) * s_max * jnp.eye(K.shape[0], dtype=K.dtype)
    return At, K_reg


def svr_inverse_operator(J, lam1=0.01, lam2=0.1, groups=None, nvol=None,
                         penalty=None):
    """Tikhonov + SVR inverse operator ``W`` such that ``x = W @ y``.

    Evaluated in the dual (measurement-space) form, which is exact and far
    cheaper than the primal form when ``n_nodes >> n_meas``.

    Parameters
    ----------
    J : (n_meas, n_nodes) — sensitivity matrix.
    lam1 : float — Tikhonov parameter, relative to the largest singular
        value of the SVR-weighted matrix (field default 0.01).
    lam2 : float — SVR parameter (field default 0.1), see :func:`svr_penalty`.
    groups : (n_nodes,) int, optional — compartments, see :func:`svr_penalty`.
    nvol : (n_nodes,), optional — nodal volumes for the mesh-consistent
        penalty, see :func:`svr_penalty`.
    penalty : (n_nodes,), optional — precomputed ``diag(L)``; overrides
        ``lam2``, ``groups`` and ``nvol``.

    Returns
    -------
    W : (n_nodes, n_meas) — inverse operator.
    """
    if penalty is None:
        penalty = svr_penalty(J, lam2, groups, nvol)
    At, K_reg = _svr_dual(J, penalty, lam1)
    return jnp.linalg.solve(K_reg, At).T / penalty[:, None]


def reconstruct_svr(J, data, lam1=0.01, lam2=0.1, groups=None, nvol=None,
                    penalty=None):
    """Image reconstruction with Tikhonov + spatially variant regularisation.

    Parameters
    ----------
    J : (n_meas, n_nodes) — sensitivity matrix.
    data : (n_meas,) or (n_meas, n_frames) — measurement changes.
    lam1, lam2, groups, nvol, penalty : see :func:`svr_inverse_operator`.

    Returns
    -------
    x : (n_nodes,) or (n_nodes, n_frames) — reconstructed image(s).
    """
    if penalty is None:
        penalty = svr_penalty(J, lam2, groups, nvol)
    At, K_reg = _svr_dual(J, penalty, lam1)
    alpha = jnp.linalg.solve(K_reg, data)
    x = At.T @ alpha
    return x / (penalty if x.ndim == 1 else penalty[:, None])


def probe_sensitivity(J, nvol=None):
    """Sensitivity of every node to the whole probe.

    Sum over channels of the absolute sensitivity. Pass the nodal volumes
    to get a sensitivity density (per mm^3), which is independent of the
    mesh resolution and comparable to a 1 mm^3 voxel grid.

    Parameters
    ----------
    J : (n_meas, n_nodes) — sensitivity matrix.
    nvol : (n_nodes,), optional — nodal volumes (mm^3).

    Returns
    -------
    sens : (n_nodes,) — probe sensitivity per node.
    """
    sens = jnp.sum(jnp.abs(J), axis=0)
    return sens if nvol is None else sens / nvol


def sensitivity_rank(sens, index=None, reference=None, weights=None):
    """Percentile rank of nodes within a probe's sensitivity distribution.

    Parameters
    ----------
    sens : (n_nodes,) — probe sensitivity, from :func:`probe_sensitivity`.
    index : int or (k,) int, optional — nodes to rank. Defaults to all.
    reference : (n_ref,) int or bool, optional — nodes that define the
        distribution (for example all cortex nodes). Defaults to all.
    weights : (n_nodes,), optional — weight of each node in the
        distribution. Pass the nodal volumes to rank by tissue volume,
        which is what a percentile over equal voxels means.

    Returns
    -------
    rank : float or (k,) — percentile in [0, 100]; 100 is the most
        sensitive node of the reference distribution.
    """
    ref = sens if reference is None else sens[reference]
    order = jnp.argsort(ref)
    ref = ref[order]
    query = sens if index is None else sens[index]
    pos = jnp.searchsorted(ref, query, side="right")
    if weights is None:
        return 100.0 * pos / ref.shape[0]
    w = (weights if reference is None else weights[reference])[order]
    cum = jnp.concatenate([jnp.zeros(1, dtype=w.dtype), jnp.cumsum(w)])
    return 100.0 * cum[pos] / cum[-1]


def select_lambda2_rank(rank, crossing=90.0, low=1e-3, high=0.1):
    """Rank-based choice of the SVR parameter (Harmening et al. 2026).

    Targets that rank above the crossing in the probe's sensitivity
    distribution are reconstructed best with weak depth compensation
    (``high``); targets below it with strong depth compensation (``low``).
    On the scale of all cortex the probe reaches, the reported crossing is
    the 96th, 92nd and 88th percentile for a sparse, medium- and
    high-density whole-head probe with subject-specific anatomy, and it
    moves up for a less accurate head model.

    Parameters
    ----------
    rank : float or array — percentile from :func:`sensitivity_rank`.
    crossing : float — percentile at which the optimum switches.
    low, high : float — SVR parameter below / above the crossing.

    Returns
    -------
    lam2 : same shape as ``rank``.
    """
    return jnp.where(jnp.asarray(rank) >= crossing, high, low)


# =============================================================================
# Regularization parameter selection
# =============================================================================


def compute_lcurve(J, data, lambdas):
    """Compute L-curve: residual norm vs solution norm for each lambda.

    Parameters
    ----------
    J : (n_meas, n_nodes) — Jacobian matrix.
    data : (n_meas,) — measurement vector.
    lambdas : (n_lambda,) — regularization parameters.

    Returns
    -------
    residual_norms : (n_lambda,) — ||J x - d||_2 for each lambda.
    solution_norms : (n_lambda,) — ||x||_2 for each lambda.
    """
    JtJ = J.T @ J
    Jtd = J.T @ data
    nn = J.shape[1]

    res_norms = []
    sol_norms = []
    for lam in lambdas:
        x = jnp.linalg.solve(JtJ + float(lam) * jnp.eye(nn), Jtd)
        res_norms.append(jnp.linalg.norm(J @ x - data))
        sol_norms.append(jnp.linalg.norm(x))

    return jnp.array(res_norms), jnp.array(sol_norms)


def _default_lambdas(J, n=50):
    """Generate a default logarithmically-spaced regularization range.

    The range spans from the square of the smallest non-negligible
    singular value to the square of the largest, which corresponds to
    the natural scale of ``J^T J``.

    Parameters
    ----------
    J : (n_meas, n_nodes) jnp.ndarray
        Jacobian matrix.
    n : int
        Number of candidate lambda values.

    Returns
    -------
    lambdas : (n,) jnp.ndarray
        Logarithmically-spaced regularization parameters.
    """
    s = jnp.linalg.svd(J, compute_uv=False)
    s_pos = s[s > 1e-15]
    if len(s_pos) < 2:
        return jnp.logspace(-6, 2, n)
    smin, smax = float(s_pos[-1]), float(s_pos[0])
    return jnp.logspace(jnp.log10(smin ** 2), jnp.log10(smax ** 2), n)


def select_lambda_lcurve(J, data, lambdas=None):
    """Select optimal regularization parameter at L-curve corner.

    Finds the point of maximum curvature on the log-log L-curve.

    Parameters
    ----------
    J : (n_meas, n_nodes) — Jacobian.
    data : (n_meas,) — measurements.
    lambdas : (n_lambda,) optional — candidate values.

    Returns
    -------
    lambda_opt : float — optimal regularization parameter.
    """
    if lambdas is None:
        lambdas = _default_lambdas(J)

    res_norms, sol_norms = compute_lcurve(J, data, lambdas)

    # Work in log-log space where the L-curve has a characteristic "L" shape.
    x = jnp.log(res_norms + 1e-30)
    y = jnp.log(sol_norms + 1e-30)

    # Discrete first and second differences for curvature estimation.
    dx = jnp.diff(x)
    dy = jnp.diff(y)
    d2x = jnp.diff(dx)
    d2y = jnp.diff(dy)

    # Discrete curvature formula (2D parametric curve):
    #   kappa = |x' y'' - y' x''| / (x'^2 + y'^2)^{3/2}
    # Central differences for first derivatives to match second-diff grid.
    xp = (dx[:-1] + dx[1:]) / 2
    yp = (dy[:-1] + dy[1:]) / 2
    kappa = jnp.abs(xp * d2y - yp * d2x) / (xp ** 2 + yp ** 2) ** 1.5

    # The optimal lambda is at the corner of maximum curvature.
    corner_idx = jnp.argmax(kappa) + 1  # +1 for the diff offset
    return float(lambdas[corner_idx])


def select_lambda_gcv(J, data, lambdas=None):
    """Select optimal regularization parameter via GCV.

    GCV(lambda) = ||Jx - d||^2 / trace(I - H)^2
    where H = J (J^T J + lambda I)^{-1} J^T.

    Parameters
    ----------
    J : (n_meas, n_nodes) — Jacobian.
    data : (n_meas,) — measurements.
    lambdas : (n_lambda,) optional — candidate values.

    Returns
    -------
    lambda_opt : float — optimal regularization parameter.
    """
    if lambdas is None:
        lambdas = _default_lambdas(J)

    m = J.shape[0]
    nn = J.shape[1]
    JtJ = J.T @ J
    Jtd = J.T @ data

    gcv_vals = []
    for lam in lambdas:
        A_inv = jnp.linalg.solve(JtJ + float(lam) * jnp.eye(nn), jnp.eye(nn))
        H = J @ A_inv @ J.T
        x = A_inv @ Jtd
        residual = J @ x - data
        denom = (jnp.trace(jnp.eye(m) - H) / m) ** 2
        gcv = jnp.sum(residual ** 2) / m / jnp.maximum(denom, 1e-30)
        gcv_vals.append(gcv)

    gcv_vals = jnp.array(gcv_vals)
    return float(lambdas[jnp.argmin(gcv_vals)])
