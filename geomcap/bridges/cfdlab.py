"""Array contract a JAX solver will consume (owner: L6).

Must NOT import, vendor or read ``cfdlab`` or ``uq-twin-lab``, and imports no solver,
OCP, gmsh or foamlib. Uses only JAX/NumPy, ``geomcap.diff`` and the JAX parts of
``geomcap.shapes`` (``geometry.sdf()``, ``geometry.boundary_points(n)``).
``geometry`` is any Geometry; ``None`` means ``CylinderChannel()``.

FROZEN signatures (docs/CONTRACT.md §5.6):

    mask(grid_xy, theta, eps, geometry=None) -> Array
        grid_xy (..., 2) uniform Cartesian points -> chi in [0, 1], shape grid_xy.shape[:-1];
        differentiable in theta; jit-able, and vmap-able over theta.
    sdf_on_grid(grid_xy, theta, geometry=None) -> Array      # phi, shape grid_xy.shape[:-1]
    boundary_velocity(n_points, theta, geometry=None) -> tuple[Array, Array, Array]
        (points (n, 3), normals (n, 3), V (n, 3, d) = d points / d theta)
    shape_gradient(g_on_boundary, n_points, theta, geometry=None) -> Array   # (d,)
        dJ/dtheta_j = integral over the boundary of g * (V_j . n) ds (z = 0 section).

How a solver uses these
-----------------------
* Brinkman / immersed-boundary penalisation: ``chi = mask(grid, theta, eps)`` with
  ``eps = geomcap.diff.indicator.default_eps(h)`` (1.5 h). ``jax.grad`` through ``chi``
  gives the theta-sensitivity of any functional of the penalised solution.
* Level-set solvers: ``phi = sdf_on_grid(grid, theta)`` (negative inside the solid).
* Boundary-integral shape derivatives: given the shape-derivative density ``g`` of a
  functional ``J`` sampled at ``points`` (e.g. ``g = -(p n) . e_x`` contributions, or an
  adjoint product), ``shape_gradient(g, n, theta)`` returns ``dJ/dtheta``.

``geometry`` and ``n_points`` are Python-level (static) arguments; close over them (or mark
them static) when calling ``jax.jit``. ``theta`` (and ``grid_xy``, ``g_on_boundary``) may be
traced, so all four functions work under ``jax.jit``, ``jax.vmap`` and ``jax.grad``.

Quadrature of ``shape_gradient``: the boundary points ``X_i`` (in the order the geometry
returns them, closed curve) get trapezoid weights ``w_i = (|X_i - X_{i-1}| + |X_{i+1} -
X_i|) / 2``, i.e. the chord lengths of the closed polyline. For the circle with ``n``
equally spaced points ``sum(w) = 2 n r sin(pi / n) = 2 pi r (1 - pi^2 / (6 n^2) + ...)``.
``V_j . n`` is route (a) of ``geomcap.diff.velocity`` (``normal_velocity_explicit``).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

import geomcap  # noqa: F401  (enables x64)
from geomcap.diff import indicator as _indicator
from geomcap.diff import velocity as _velocity

_DEFAULT_GEOMETRY = None


def _geometry(geometry):
    global _DEFAULT_GEOMETRY
    if geometry is None:
        if _DEFAULT_GEOMETRY is None:
            from geomcap.shapes.cylinder_channel import CylinderChannel

            _DEFAULT_GEOMETRY = CylinderChannel()
        return _DEFAULT_GEOMETRY
    return geometry


@functools.lru_cache(maxsize=64)
def _kernels(geo, n_points: int):
    """jit-compiled boundary kernels for one (geometry instance, n_points).

    Geometry instances hash by identity (frozen dataclasses with ``eq=False``), so the cache
    holds one compiled set per instance. Nested inside a caller's jit they are inlined.
    """
    bp = geo.boundary_points(n_points)
    phi = geo.sdf()

    @jax.jit
    def bvel(theta):
        pts = bp(theta)
        return pts, _velocity.normals(phi, pts, theta), _velocity.explicit_velocity(bp, theta)

    @jax.jit
    def sgrad(g, theta):
        vn = _velocity.normal_velocity_explicit(bp, phi, theta)  # (n, d)
        w = boundary_weights(bp(theta))
        gb = jnp.broadcast_to(g, (n_points,))
        return jnp.einsum("n,n,nd->d", w, gb, vn)

    return bvel, sgrad


def _theta(theta):
    return jnp.asarray(theta, dtype=jnp.float64)


def mask(grid_xy, theta, eps, geometry=None):
    """Smoothed solid indicator ``chi = 0.5 (1 - tanh(phi / eps))`` on ``grid_xy``."""
    g = _geometry(geometry)
    return _indicator.chi(g.sdf(), jnp.asarray(grid_xy, dtype=jnp.float64), _theta(theta), eps)


def sdf_on_grid(grid_xy, theta, geometry=None):
    """Signed distance ``phi`` (negative inside the solid) on ``grid_xy``."""
    g = _geometry(geometry)
    return g.sdf()(jnp.asarray(grid_xy, dtype=jnp.float64), _theta(theta))


def boundary_velocity(n_points: int, theta, geometry=None):
    """``(points (n,3), normals (n,3), V (n,3,d))`` with ``V[i,:,j] = dX_i/dtheta_j``."""
    bvel, _ = _kernels(_geometry(geometry), int(n_points))
    return bvel(_theta(theta))


def boundary_weights(points):
    """Trapezoid arc-length weights of a closed polyline ``points`` (n, 2|3) -> (n,)."""
    p = jnp.asarray(points, dtype=jnp.float64)
    seg = jnp.sqrt(jnp.sum((jnp.roll(p, -1, axis=0) - p) ** 2, axis=-1))  # |X_{i+1} - X_i|
    return 0.5 * (seg + jnp.roll(seg, 1))


def shape_gradient(g_on_boundary, n_points: int, theta, geometry=None):
    """``dJ/dtheta_j = sum_i w_i g_i (V_ij . n_i)``, the boundary integral of g (V_j . n)."""
    _, sgrad = _kernels(_geometry(geometry), int(n_points))
    return sgrad(jnp.asarray(g_on_boundary, dtype=jnp.float64), _theta(theta))
