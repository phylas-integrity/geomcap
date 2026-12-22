"""NACA 4-digit airfoil, unit chord, closed trailing edge (architect-owned).

``theta = (m, p, t, alpha)``: max camber ``m`` (fraction of chord), camber position ``p``
(fraction of chord), thickness ``t`` (fraction of chord), angle of attack ``alpha`` in
RADIANS. Nominal NACA 2412 at zero incidence: ``(0.02, 0.4, 0.12, 0.0)``.

Placement and sign of alpha: before rotation the leading edge is at the origin and the
trailing edge at ``(1, 0)``. The section is then rotated by ``alpha`` about the quarter
chord ``(0.25, 0)``, with positive ``alpha`` = nose UP (leading edge moves to +y, trailing
edge to -y), i.e. a CLOCKWISE rotation by ``alpha`` in the x-y plane, so that a freestream
along +x sees angle of attack ``+alpha``:

    x' = 0.25 + (x - 0.25) cos(alpha) + y sin(alpha)
    y' =      - (x - 0.25) sin(alpha) + y cos(alpha)

Thickness: ``y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 - 0.1036 x^4)``
(closed TE). Camber line: standard NACA 4-digit, with the upper/lower surface offset
perpendicular to the camber line.

Point ordering of ``naca4_points(theta, n)`` (``n`` even, ``n >= 6``): ``nc = n/2 + 1``
cosine-spaced stations ``x_i = (1 - cos(pi i / (nc - 1))) / 2``. Points start at the
trailing edge, run along the UPPER surface to the leading edge, then along the LOWER
surface back towards the TE: ``[TE, upper(nc-2..1), LE, lower(1..nc-2)]``. TE and LE
appear once; the first point is not repeated at the end. Orientation is
counter-clockwise (positive shoelace area).

Extrusion ``z in [0, w]``. ``sdf`` = signed distance to the closed polyline
``naca4_points(theta, self.n_points)`` (2D, independent of z). ``boundary_points(n)``
returns ``n`` points equally spaced in arc length ON that same polyline (so they lie on
``phi = 0`` exactly), starting at the TE, z = 0. No fluid domain: ``fluid_brep()`` returns
``None`` (Route B builds its far field in OpenFOAM).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import jax.numpy as jnp

from geomcap.core.mesh import PatchRule
from geomcap.core.params import Param, ParamSpace
from geomcap.core.types import DEFAULT_W
from geomcap.diff.sdf import polygon_sdf, resample_closed_polyline
from geomcap.shapes._base import HeavyMixin

#: Rotation centre (quarter chord) before rotation.
ROTATION_CENTER: tuple[float, float] = (0.25, 0.0)
#: Thickness coefficients, closed trailing edge.
THICKNESS_COEFFS: tuple[float, ...] = (0.2969, -0.1260, -0.3516, 0.2843, -0.1036)

SPACE = ParamSpace(
    (
        Param("m", 0.02, 0.0, 0.09, "1"),
        Param("p", 0.4, 0.1, 0.9, "1"),
        Param("t", 0.12, 0.01, 0.30, "1"),
        Param("alpha", 0.0, -0.35, 0.35, "rad"),
    )
)


# --- JAX part (no OCP) ---------------------------------------------------------------------
def _thickness(x, t):
    a0, a1, a2, a3, a4 = THICKNESS_COEFFS
    return 5.0 * t * (a0 * jnp.sqrt(x) + a1 * x + a2 * x**2 + a3 * x**3 + a4 * x**4)


def _camber(x, m, p):
    """Camber line ``y_c`` and slope ``dy_c/dx`` (safe for m = 0)."""
    ps = jnp.where(p > 0, p, 1.0)
    qs = jnp.where(p < 1, 1.0 - p, 1.0)
    front = x < p
    yc = jnp.where(front, m / ps**2 * (2 * p * x - x**2),
                   m / qs**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    dyc = jnp.where(front, 2 * m / ps**2 * (p - x), 2 * m / qs**2 * (p - x))
    return yc, dyc


def naca4_points(theta, n: int):
    """Closed, CCW, cosine-spaced NACA 4-digit polyline, shape ``(n, 2)``. See module doc."""
    n = int(n)
    if n < 6 or n % 2:
        raise ValueError(f"n must be even and >= 6, got {n}")
    theta = jnp.asarray(theta, dtype=jnp.float64)
    m, p, t, alpha = theta[0], theta[1], theta[2], theta[3]
    nc = n // 2 + 1
    beta = jnp.pi * jnp.arange(nc, dtype=jnp.float64) / (nc - 1)
    x = 0.5 * (1.0 - jnp.cos(beta))  # 0 (LE) .. 1 (TE)
    yt = _thickness(x, t)
    yc, dyc = _camber(x, m, p)
    th = jnp.arctan(dyc)
    xu, yu = x - yt * jnp.sin(th), yc + yt * jnp.cos(th)
    xl, yl = x + yt * jnp.sin(th), yc - yt * jnp.cos(th)
    # TE: single point on the camber line at x = 1 (y_t(1) = 0, y_c(1) = 0).
    te = jnp.stack([x[-1:], yc[-1:]], axis=-1)
    upper = jnp.stack([xu[1:-1][::-1], yu[1:-1][::-1]], axis=-1)  # TE -> LE, excl. both
    le = jnp.stack([x[:1], yc[:1]], axis=-1)
    lower = jnp.stack([xl[1:-1], yl[1:-1]], axis=-1)  # LE -> TE, excl. both
    pts = jnp.concatenate([te, upper, le, lower], axis=0)
    cx, cy = ROTATION_CENTER
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    return jnp.stack([cx + dx * ca + dy * sa, cy - dx * sa + dy * ca], axis=-1)


def naca4_sdf(x, theta, n: int = 200):
    """Signed distance to ``naca4_points(theta, n)``; ``x`` (..., 2|3) -> (...)."""
    return polygon_sdf(x, naca4_points(theta, n))


def naca4_boundary_points(theta, n: int, n_poly: int = 200):
    """``n`` arc-length-equispaced points on the ``n_poly`` polyline, z = 0, shape (n, 3)."""
    p2 = resample_closed_polyline(naca4_points(theta, n_poly), int(n))
    return jnp.concatenate([p2, jnp.zeros((p2.shape[0], 1))], axis=-1)


def solid_patch_rules(w: float = DEFAULT_W, tol: float = 1e-6) -> tuple[PatchRule, ...]:
    """Patch rules of the section solid: front and back planes, everything else is ``body``."""
    return (
        PatchRule("back", "plane", axis=2, value=0.0, tol=tol),
        PatchRule("front", "plane", axis=2, value=w, tol=tol),
        PatchRule("body", "any", tol=tol),
    )


# --- Geometry class --------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Naca4(HeavyMixin):
    """``Geometry`` for a NACA 4-digit section. ``Naca4()`` is NACA 2412 at alpha = 0."""

    theta: jnp.ndarray = None  # type: ignore[assignment]
    space: ParamSpace = field(default=SPACE)
    w: float = DEFAULT_W
    n_points: int = 200

    name = "naca4"
    default_h = 0.01
    volume_domain = "solid"

    def __post_init__(self) -> None:
        t = self.space.nominal() if self.theta is None else self.theta
        object.__setattr__(self, "theta", self.space.check_shape(t))
        object.__setattr__(self, "w", float(self.w))
        n = int(self.n_points)
        if n < 6 or n % 2:
            raise ValueError(f"n_points must be even and >= 6, got {n}")
        object.__setattr__(self, "n_points", n)

    def with_theta(self, theta) -> Naca4:
        """A copy at a new ``theta = (m, p, t, alpha)``."""
        return replace(self, theta=theta)

    def points(self, n: int | None = None):
        """``naca4_points(self.theta, n or self.n_points)``."""
        return naca4_points(self.theta, self.n_points if n is None else n)

    def sdf(self):
        """The polygon SDF ``phi(x, theta)`` of the ``n_points`` section polyline."""
        n_poly = self.n_points

        def phi(x, theta):
            return naca4_sdf(x, theta, n_poly)

        return phi

    def boundary_points(self, n: int):
        """Function ``theta -> (n, 3)`` of ``n`` arc-length-equispaced boundary points, z = 0."""
        n, n_poly = int(n), self.n_points

        def bp(theta):
            return naca4_boundary_points(theta, n, n_poly)

        return bp

    def patch_rules(self, domain: str = "solid") -> tuple[PatchRule, ...]:
        """Patch rules; only the ``'solid'`` domain exists, others raise ``ValueError``."""
        if domain == "solid":
            return solid_patch_rules(self.w)
        raise ValueError(f"Naca4 has only the 'solid' domain, got {domain!r}")

    def fluid_brep(self) -> Any:
        """``None``: Naca4 has no fluid B-rep (Route B meshes the far field itself)."""
        return None

    def _build(self, domain: str) -> Any:
        if domain != "solid":
            raise ValueError(f"Naca4 has only the 'solid' domain, got {domain!r}")
        from geomcap.cad import build

        return build.naca4_solid(self.theta, self.w, self.n_points)

    def _key_extra(self) -> tuple[float, ...]:
        return (self.w, float(self.n_points))
