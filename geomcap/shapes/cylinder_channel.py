"""DFG 2D-1 benchmark (Schaefer & Turek): cylinder in a channel (architect-owned).

Geometry: channel ``[0, L] x [0, H] = [0, 2.2] x [0, 0.41]``, extruded ``z in [0, w]``.
``theta = (cx, cy, r)`` (metres), nominal ``(0.2, 0.2, 0.05)``.

* SOLID body = the cylinder ``(x-cx)^2 + (y-cy)^2 <= r^2``, ``0 <= z <= w``.
* FLUID domain = channel box minus the cylinder.
* ``sdf`` = circle SDF of the solid (negative inside the cylinder, positive in the fluid;
  independent of z; it ignores the channel walls).

Patch rules (fluid): inlet ``x=0``, outlet ``x=L``, walls ``y=0`` and ``y=H``, back
``z=0``, front ``z=w``, body = cylinder surface. Solid: back ``z=0``, front ``z=w``,
body = lateral cylinder surface.

The JAX part (``cylinder_sdf``, ``cylinder_boundary_points``) depends only on
``geomcap.diff``; everything else is lazily delegated (see ``shapes/_base.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import jax.numpy as jnp

from geomcap.core.mesh import PatchRule
from geomcap.core.params import Param, ParamSpace
from geomcap.core.types import DEFAULT_W
from geomcap.diff.sdf import circle_sdf
from geomcap.shapes._base import HeavyMixin

# --- DFG 2D-1 benchmark constants (spec Part A §4) ----------------------------------------
CHANNEL_L: float = 2.2
CHANNEL_H: float = 0.41
RHO: float = 1.0
NU: float = 1e-3
U_MAX: float = 0.3
U_MEAN: float = 0.2
D_REF: float = 0.1
RE: float = U_MEAN * D_REF / NU  # 20
#: Reference values: the FeatFlow DFG 2D-1 values C_D = 5.57953523384, C_L = 0.010618948146
#: (high-order spectral computations, Nabh 1998) rounded to four decimals; see
#: docs/conventions.md. The benchmark itself is defined in Schaefer et al. (1996).
CD_REF: float = 5.5795
CL_REF: float = 0.0106


def inlet_velocity(y):
    """``U(y) = 4 U_max y (H - y) / H^2`` (x-component), works on numpy or jax arrays."""
    return 4.0 * U_MAX * y * (CHANNEL_H - y) / CHANNEL_H**2


def force_coefficient(force_per_depth):
    """``C = 2 F / (rho U_mean^2 D)`` with F per unit depth (N/m)."""
    return 2.0 * force_per_depth / (RHO * U_MEAN**2 * D_REF)


SPACE = ParamSpace(
    (
        Param("cx", 0.2, 0.15, 0.25, "m"),
        Param("cy", 0.2, 0.15, 0.25, "m"),
        Param("r", 0.05, 0.04, 0.06, "m"),
    )
)


# --- JAX part (no OCP) ---------------------------------------------------------------------
def cylinder_sdf(x, theta):
    """phi(x, theta) of the solid cylinder; ``x`` (..., 2|3) -> (...)."""
    theta = jnp.asarray(theta, dtype=jnp.float64)
    return circle_sdf(x, theta[0:2], theta[2])


def cylinder_boundary_points(theta, n: int):
    """``n`` points on the circle, angles ``2 pi k / n`` (k = 0..n-1, CCW from +x), z = 0."""
    theta = jnp.asarray(theta, dtype=jnp.float64)
    a = 2.0 * jnp.pi * jnp.arange(n, dtype=jnp.float64) / n
    x = theta[0] + theta[2] * jnp.cos(a)
    y = theta[1] + theta[2] * jnp.sin(a)
    return jnp.stack([x, y, jnp.zeros_like(x)], axis=-1)


def fluid_patch_rules(theta, w: float = DEFAULT_W, tol: float = 1e-6) -> tuple[PatchRule, ...]:
    """Patch rules of the fluid domain: inlet, outlet, walls, body, front and back."""
    cx, cy, r = (float(v) for v in jnp.asarray(theta))
    return (
        PatchRule("back", "plane", axis=2, value=0.0, tol=tol),
        PatchRule("front", "plane", axis=2, value=w, tol=tol),
        PatchRule("inlet", "plane", axis=0, value=0.0, tol=tol),
        PatchRule("outlet", "plane", axis=0, value=CHANNEL_L, tol=tol),
        PatchRule("walls", "plane", axis=1, value=0.0, tol=tol),
        PatchRule("walls", "plane", axis=1, value=CHANNEL_H, tol=tol),
        PatchRule("body", "cylinder", axis=2, center=(cx, cy, 0.0), radius=r, tol=tol),
    )


def solid_patch_rules(theta, w: float = DEFAULT_W, tol: float = 1e-6) -> tuple[PatchRule, ...]:
    """Patch rules of the cylinder solid: body, front and back."""
    cx, cy, r = (float(v) for v in jnp.asarray(theta))
    return (
        PatchRule("back", "plane", axis=2, value=0.0, tol=tol),
        PatchRule("front", "plane", axis=2, value=w, tol=tol),
        PatchRule("body", "cylinder", axis=2, center=(cx, cy, 0.0), radius=r, tol=tol),
    )


# --- Geometry class --------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class CylinderChannel(HeavyMixin):
    """``Geometry`` for the DFG 2D-1 cylinder channel. ``CylinderChannel()`` is nominal."""

    theta: jnp.ndarray = None  # type: ignore[assignment]
    space: ParamSpace = field(default=SPACE)
    w: float = DEFAULT_W

    name = "cylinder_channel"
    default_h = 0.005
    volume_domain = "fluid"

    def __post_init__(self) -> None:
        t = self.space.nominal() if self.theta is None else self.theta
        object.__setattr__(self, "theta", self.space.check_shape(t))
        object.__setattr__(self, "w", float(self.w))

    def with_theta(self, theta) -> CylinderChannel:
        """A copy at a new ``theta = (cx, cy, r)``."""
        return replace(self, theta=theta)

    def sdf(self):
        """The cylinder SDF ``phi(x, theta)``."""
        return cylinder_sdf

    def boundary_points(self, n: int):
        """Function ``theta -> (n, 3)`` of ``n`` equispaced points on the circle, z = 0."""
        n = int(n)

        def bp(theta):
            return cylinder_boundary_points(theta, n)

        return bp

    def patch_rules(self, domain: str = "fluid") -> tuple[PatchRule, ...]:
        """Patch rules for ``'fluid'`` or ``'solid'``; other values raise ``ValueError``."""
        if domain == "fluid":
            return fluid_patch_rules(self.theta, self.w)
        if domain == "solid":
            return solid_patch_rules(self.theta, self.w)
        raise ValueError(f"domain must be 'solid' or 'fluid', got {domain!r}")

    def fluid_brep(self) -> Any:
        """OCCT shape of the fluid domain (``build123d.Solid``)."""
        return self._build("fluid")

    def _build(self, domain: str) -> Any:
        from geomcap.cad import build

        if domain == "solid":
            return build.cylinder_channel_solid(self.theta, self.w)
        if domain == "fluid":
            return build.cylinder_channel_fluid(self.theta, self.w)
        raise ValueError(f"domain must be 'solid' or 'fluid', got {domain!r}")

    def _key_extra(self) -> tuple[float, ...]:
        return (self.w,)
