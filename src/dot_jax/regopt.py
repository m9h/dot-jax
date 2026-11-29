"""Differentiable design of the DOT regularisation.

The linear DOT inverse with a diagonal prior is

    x = diag(w) A^T (A diag(w) A^T + lam1^2 s_max I)^-1 y

where ``w`` is a prior variance per node and ``s_max`` the largest eigenvalue
of ``A diag(w) A^T``. Spatially variant regularisation is the special case
``w = 1 / (s + lam2 * max(s))`` with ``s = diag(A^T A)``
(see :func:`dot_jax.recon.svr_penalty`).

Because every step is differentiable, the regularisation can be *fitted*:
simulate sources with a forward model, reconstruct, and descend the gradient
of a localisation loss with respect to ``lam1``, ``lam2`` or a free-form
penalty curve ``w(s)``. This module provides the pieces:

    gaussian_blob: Synthetic activation on mesh nodes
    peak_localization_error: Distance of the image maximum from the source
    effective_resolution: 50 % containment diameter (White & Culver 2010)
    soft_localization_error: Differentiable surrogate of the peak error
    prior_reconstruct: Reconstruction with an arbitrary diagonal prior
    hat_basis: Piecewise-linear basis over a sensitivity coordinate
    kernel_basis: Precomputed kernels A diag(b_k) A^T for a basis
    basis_reconstruct: Reconstruction with w = sum_k c_k b_k (cheap to refit)
    top_eigenvalue: Largest eigenvalue by power iteration (cheap gradient)
    adam: Minimal Adam optimiser for small parameter pytrees
"""

import jax
import jax.numpy as jnp


# =============================================================================
# Synthetic sources and localisation metrics
# =============================================================================


def gaussian_blob(coords, centers, fwhm=12.0):
    """Gaussian activation blobs sampled on mesh nodes.

    Parameters
    ----------
    coords : (n_nodes, 3) — node coordinates (mm).
    centers : (n_src, 3) — blob centres (mm).
    fwhm : float — full width at half maximum (mm).

    Returns
    -------
    x : (n_nodes, n_src) — unit-amplitude blobs, one column per source.
    """
    sigma = fwhm / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0)))
    d2 = jnp.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-0.5 * d2 / sigma ** 2)


def peak_localization_error(X, coords, true_pos):
    """Euclidean distance between the image maximum and the true source.

    Parameters
    ----------
    X : (n_nodes, n_src) — reconstructed images, one column per source.
    coords : (n_nodes, 3) — node coordinates (mm).
    true_pos : (n_src, 3) — true source positions (mm).

    Returns
    -------
    err : (n_src,) — peak localisation error (mm).
    """
    peak = coords[jnp.argmax(X, axis=0)]
    return jnp.linalg.norm(peak - true_pos, axis=-1)


def effective_resolution(X, coords, true_pos, level=0.5):
    """Effective resolution: 50 % containment diameter around the source.

    Diameter of the smallest sphere centred on the true source that
    contains every node reaching at least ``level`` times the image
    maximum (White & Culver 2010). It grows when the reconstruction
    broadens and when it moves away from the source.

    Parameters
    ----------
    X : (n_nodes, n_src) — reconstructed images.
    coords : (n_nodes, 3) — node coordinates (mm).
    true_pos : (n_src, 3) — true source positions (mm).
    level : float — fraction of the maximum (default 0.5).

    Returns
    -------
    diameter : (n_src,) — effective resolution (mm).
    """
    def one(x, pos):
        dist = jnp.linalg.norm(coords - pos, axis=-1)
        return 2.0 * jnp.max(jnp.where(x >= level * jnp.max(x), dist, 0.0))

    return jax.vmap(one, in_axes=(1, 0))(X, true_pos)


def soft_localization_error(X, coords, true_pos, beta=40.0):
    """Differentiable surrogate of the peak localisation error.

    Expected distance to the true source under a softmax over the image,
    ``sum_v p_v ||r_v - r_true||`` with ``p = softmax(beta * x / max(x))``.
    It tends to the hard peak error as ``beta`` grows, and unlike a soft
    centroid it penalises image mass far from the source.

    Parameters
    ----------
    X : (n_nodes, n_src) — reconstructed images.
    coords : (n_nodes, 3) — node coordinates (mm).
    true_pos : (n_src, 3) — true source positions (mm).
    beta : float — softmax sharpness.

    Returns
    -------
    err : (n_src,) — soft localisation error (mm).
    """
    def one(x, pos):
        scale = jax.lax.stop_gradient(jnp.max(x)) + 1e-30
        p = jax.nn.softmax(beta * x / scale)
        return jnp.sum(p * jnp.linalg.norm(coords - pos, axis=-1))

    return jax.vmap(one, in_axes=(1, 0))(X, true_pos)


# =============================================================================
# Reconstruction with a diagonal prior
# =============================================================================


def top_eigenvalue(K, iters=100):
    """Largest eigenvalue of a symmetric positive semi-definite matrix.

    Power iteration with the eigenvector held fixed for differentiation
    (Hellmann-Feynman), so both the value and its gradient cost a few
    matrix-vector products instead of a full eigendecomposition.
    """
    def body(v, _):
        v = K @ v
        return v / jnp.linalg.norm(v), None

    v0 = jnp.ones(K.shape[0], dtype=K.dtype) / jnp.sqrt(K.shape[0])
    v, _ = jax.lax.scan(body, v0, None, length=iters)
    v = jax.lax.stop_gradient(v)
    return v @ (K @ v)


def _regularised_solve(K, Y, lam1, ridge=None):
    if ridge is None:
        ridge = (lam1 ** 2) * jnp.linalg.eigvalsh(K)[-1]
    K_reg = K + ridge * jnp.eye(K.shape[0], dtype=K.dtype)
    # Differentiate the solve implicitly: the gradient reuses the Cholesky
    # factor for one more solve instead of back-propagating through the
    # factorisation, which costs several n^3 operations per step.
    factor = jax.scipy.linalg.cho_factor(jax.lax.stop_gradient(K_reg))
    return jax.lax.custom_linear_solve(
        lambda x: K_reg @ x, Y,
        lambda _, b: jax.scipy.linalg.cho_solve(factor, b), symmetric=True)


def prior_reconstruct(A, w, Y, lam1=0.01, A_out=None, w_out=None, ridge=None):
    """Reconstruct with an arbitrary diagonal prior variance ``w``.

    ``x = diag(w) A^T (A diag(w) A^T + lam1^2 s_max I)^-1 y``. With
    ``w = 1 / svr_penalty(A, lam2) ** 2`` this equals
    :func:`dot_jax.recon.reconstruct_svr`.

    Parameters
    ----------
    A : (n_meas, n_nodes) — sensitivity matrix.
    w : (n_nodes,) — prior variance per node (only its shape matters; the
        overall scale cancels).
    Y : (n_meas,) or (n_meas, n_src) — measurements.
    lam1 : float — Tikhonov parameter relative to the largest eigenvalue.
    A_out, w_out : optional — columns of ``A`` and entries of ``w`` for the
        nodes to return (for example brain nodes only). Default: all.
    ridge : float, optional — absolute Tikhonov term added to the kernel
        instead of ``lam1^2 s_max``. Skips the eigendecomposition, which is
        the expensive part of a gradient step (pass
        ``lam1**2 * top_eigenvalue(K)`` for the same result); note that the
        scale of ``w`` then matters.

    Returns
    -------
    X : (n_out,) or (n_out, n_src) — reconstructed image(s).
    """
    alpha = _regularised_solve((A * w[None, :]) @ A.T, Y, lam1, ridge)
    if A_out is None:
        A_out, w_out = A, w
    X = A_out.T @ alpha
    return X * (w_out if X.ndim == 1 else w_out[:, None])


def hat_basis(q, knots):
    """Piecewise-linear (hat) basis functions over a 1-D coordinate.

    Parameters
    ----------
    q : (n,) — coordinate per node, for example log10 of the normalised
        sensitivity. Values outside the knots are clamped.
    knots : (K,) — increasing knot positions.

    Returns
    -------
    B : (n, K) — non-negative weights that sum to one in every row.
    """
    q = jnp.clip(q, knots[0], knots[-1])
    idx = jnp.clip(jnp.searchsorted(knots, q, side="right") - 1, 0, knots.shape[0] - 2)
    t = (q - knots[idx]) / (knots[idx + 1] - knots[idx])
    rows = jnp.arange(q.shape[0])
    B = jnp.zeros((q.shape[0], knots.shape[0]), dtype=q.dtype)
    return B.at[rows, idx].add(1.0 - t).at[rows, idx + 1].add(t)


def kernel_basis(A, B):
    """Kernels ``G_k = A diag(B[:, k]) A^T`` for every basis function.

    With a prior ``w = B @ c`` the measurement-space kernel is the cheap
    combination ``sum_k c_k G_k``, so refitting ``c`` never touches the
    node dimension again. Only the nodes where a basis function is
    non-zero are multiplied, so for a local basis such as
    :func:`hat_basis` the total cost is about two full kernels however
    many basis functions there are.

    Parameters
    ----------
    A : (n_meas, n_nodes) — sensitivity matrix.
    B : (n_nodes, K) — basis, e.g. from :func:`hat_basis`.

    Returns
    -------
    G : (K, n_meas, n_meas)
    """
    import numpy as np

    A = np.asarray(A)
    B = np.asarray(B)
    G = np.zeros((B.shape[1], A.shape[0], A.shape[0]), dtype=A.dtype)
    for k in range(B.shape[1]):
        idx = np.flatnonzero(B[:, k])
        if idx.size:
            Ak = A[:, idx]
            G[k] = (Ak * B[idx, k][None, :]) @ Ak.T
    return jnp.asarray(G)


def basis_reconstruct(G, c, Y, lam1, A_out, B_out, ridge=None):
    """Reconstruct with the prior ``w = B @ c`` using precomputed kernels.

    Parameters
    ----------
    G : (K, n_meas, n_meas) — from :func:`kernel_basis`.
    c : (K,) — positive basis coefficients.
    Y : (n_meas, n_src) — measurements.
    lam1 : float — Tikhonov parameter.
    A_out : (n_meas, n_out) — sensitivity columns of the nodes to return.
    B_out : (n_out, K) — basis rows of those nodes.
    ridge : float, optional — absolute Tikhonov term, see
        :func:`prior_reconstruct`.

    Returns
    -------
    X : (n_out, n_src) — reconstructed images.
    """
    alpha = _regularised_solve(jnp.tensordot(c, G, axes=1), Y, lam1, ridge)
    return (A_out.T @ alpha) * (B_out @ c)[:, None]


# =============================================================================
# Optimiser
# =============================================================================


def adam(loss_fn, params, steps=200, lr=0.05, b1=0.9, b2=0.999, eps=1e-8,
         callback=None, batch=None):
    """Minimise ``loss_fn(params)`` with Adam.

    A dependency-free optimiser for the handful of regularisation
    parameters fitted in this module.

    Parameters
    ----------
    loss_fn : callable — scalar loss of a parameter pytree.
    params : pytree — initial parameters.
    steps : int — number of updates.
    lr : float — step size.
    callback : callable, optional — called as ``callback(step, loss, params)``
        before every update.
    batch : callable, optional — ``batch(step)`` returns a tuple of extra
        arguments, and the loss is evaluated as ``loss_fn(params, *args)``.
        Use it for minibatches of sources or a fresh noise realisation at
        every step. Keep the array shapes fixed to avoid recompilation.

    Returns
    -------
    params : pytree — the parameters with the lowest loss seen, or the last
        iterate when ``batch`` is given (single-batch losses are too noisy to
        rank iterates; track a validation score in ``callback`` instead).
    history : (steps,) — loss per step.
    """
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    tmap = jax.tree_util.tree_map
    m = tmap(jnp.zeros_like, params)
    v = tmap(jnp.zeros_like, params)
    best, best_loss, history = params, jnp.inf, []

    for t in range(1, steps + 1):
        args = batch(t) if batch is not None else ()
        loss, g = value_and_grad(params, *args)
        history.append(float(loss))
        if loss < best_loss:
            best, best_loss = params, loss
        if callback is not None:
            callback(t, float(loss), params)
        m = tmap(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = tmap(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        params = tmap(
            lambda p, a, b: p - lr * (a / (1 - b1 ** t)) / (jnp.sqrt(b / (1 - b2 ** t)) + eps),
            params, m, v,
        )

    if batch is not None:
        return params, jnp.array(history)
    loss = float(jax.jit(loss_fn)(params))
    if loss < best_loss:
        best = params
    return best, jnp.array(history)
