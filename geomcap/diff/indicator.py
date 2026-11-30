"""Smoothed solid indicator (owner: L2).

Pure JAX/NumPy only (see geomcap/diff/sdf.py header).

FROZEN signatures:

    indicator(phi, eps) -> Array
        chi = 0.5 * (1 - tanh(phi / eps)); 1 inside the solid (phi < 0), 0 outside.
    default_eps(h) -> float
        1.5 * h, where h is the uniform grid spacing.
    chi(phi_fn, x, theta, eps) -> Array
        indicator(phi_fn(x, theta), eps); shape x.shape[:-1]. Differentiable in theta.

Smoothing error (exact SDF, eps fixed): for a disc of radius r and r >> eps the area
integral of ``chi`` is ``pi r^2 + pi^3 eps^2 / 12`` (the O(eps) term cancels because
tanh is odd), so with ``eps = 1.5 h`` the area converges at second order in ``h``.
``tests/l2_diff/test_gate_mask.py`` checks this prediction against measurement.
"""

from __future__ import annotations

import jax.numpy as jnp

import geomcap  # noqa: F401  (enables x64)

#: Ratio eps / h of the default smoothing width.
EPS_PER_H: float = 1.5


def indicator(phi, eps):
    """``0.5 * (1 - tanh(phi / eps))``: 1 inside the solid (phi < 0), 0 outside."""
    phi = jnp.asarray(phi, dtype=jnp.float64)
    return 0.5 * (1.0 - jnp.tanh(phi / eps))


def default_eps(h: float) -> float:
    """``1.5 * h`` for uniform grid spacing ``h``."""
    return EPS_PER_H * float(h)


def chi(phi_fn, x, theta, eps):
    """``indicator(phi_fn(x, theta), eps)``, shape ``x.shape[:-1]``; differentiable in theta."""
    return indicator(phi_fn(x, theta), eps)
