"""Boundary (shape) velocity, two routes that must agree (owner: L2).

Pure JAX/NumPy only (see geomcap/diff/sdf.py header).

Notation: ``bp_fn = geometry.boundary_points(n)`` (theta -> (n, 3)),
``phi_fn = geometry.sdf()`` (phi(x, theta)), ``d = theta.shape[0]``.

FROZEN signatures:

    normals(phi_fn, points, theta) -> Array            # (n, 3), unit, z-component 0
        n = grad_x phi / |grad_x phi| at the points (outward: solid -> fluid).
    explicit_velocity(bp_fn, theta) -> Array           # (n, 3, d)
        jax.jacfwd(bp_fn)(theta): dX_i/dtheta_j.
    normal_velocity_explicit(bp_fn, phi_fn, theta) -> Array   # (n, d)
        (dX/dtheta_j) . n at each boundary point.
    normal_velocity_implicit(phi_fn, points, theta) -> Array  # (n, d)
        -(d phi / d theta_j) / |grad_x phi| at the given zero-level-set points.

Where the normal is undefined (``grad_x phi = 0``, e.g. exactly at a polygon vertex such
as the Naca4 trailing edge, or at a circle centre) ``normals`` returns the zero vector and
``normal_velocity_implicit`` returns 0 (no NaN). Callers that need those points must treat
them separately.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import geomcap  # noqa: F401  (enables x64)
from geomcap.diff.sdf import safe_norm


def _as3(points):
    p = jnp.asarray(points, dtype=jnp.float64)
    if p.shape[-1] == 2:
        p = jnp.concatenate([p, jnp.zeros(p.shape[:-1] + (1,))], axis=-1)
    return p


def _grads(phi_fn, points, theta):
    """Per point: (grad_x phi (n, 3), grad_theta phi (n, d))."""
    pts = _as3(points)
    theta = jnp.asarray(theta, dtype=jnp.float64)

    def one(p):
        return jax.grad(phi_fn, argnums=(0, 1))(p, theta)

    gx, gt = jax.vmap(one)(pts.reshape(-1, 3))
    return gx.at[:, 2].set(0.0), gt


def normals(phi_fn, points, theta):
    """Unit outward normals ``grad_x phi / |grad_x phi|``, shape (n, 3), z-component 0."""
    gx, _ = _grads(phi_fn, points, theta)
    nrm = safe_norm(gx)
    return gx / jnp.where(nrm > 0, nrm, 1.0)[:, None]


def explicit_velocity(bp_fn, theta):
    """``jax.jacfwd(bp_fn)(theta)``: (n, 3, d), ``V[i, :, j] = dX_i / dtheta_j``."""
    return jax.jacfwd(bp_fn)(jnp.asarray(theta, dtype=jnp.float64))


def normal_velocity_explicit(bp_fn, phi_fn, theta):
    """Route (a): ``(dX_i/dtheta_j) . n_i`` with ``X = bp_fn(theta)``; shape (n, d)."""
    theta = jnp.asarray(theta, dtype=jnp.float64)
    pts = bp_fn(theta)
    v = explicit_velocity(bp_fn, theta)
    n = normals(phi_fn, pts, theta)
    return jnp.einsum("nkd,nk->nd", v, n)


def normal_velocity_implicit(phi_fn, points, theta):
    """Route (b): ``-(d phi/d theta_j) / |grad_x phi|`` at zero-level-set ``points``; (n, d)."""
    gx, gt = _grads(phi_fn, points, theta)
    nrm = safe_norm(gx)
    return jnp.where(nrm[:, None] > 0, -gt / jnp.where(nrm > 0, nrm, 1.0)[:, None], 0.0)
