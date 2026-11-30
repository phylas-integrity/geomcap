"""The ``Geometry`` protocol (frozen contract, spec Part A §4).

Semantics (normative, see docs/CONTRACT.md §3):

* ``brep()``        OCCT shape of the SOLID body, as a ``build123d.Shape`` (its
                    ``.wrapped`` is the ``OCP.TopoDS.TopoDS_Shape``).
* ``fluid_brep()``  OCCT shape of the fluid domain, or ``None`` if the shape has none.
* ``sdf()``         returns ``phi(x, theta)``: ``x`` has shape ``(..., 2)`` or ``(..., 3)``,
                    ``theta`` shape ``(dim,)``; result shape ``x.shape[:-1]``. It is the
                    2D signed distance of the x-y cross-section (independent of z), i.e.
                    the SDF of the infinite extrusion. Negative inside the solid.
* ``boundary_points(n)`` returns ``theta -> (n, 3)`` points on ``phi = 0`` with ``z = 0``.
* ``with_theta(theta)``  new geometry, same space/options, the given theta.
* Heavy methods (``brep`` ... ``to_glb``) import OCP/gmsh/foamlib lazily; the class and
  ``sdf``/``boundary_points`` must work with those packages absent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp

from geomcap.core.mesh import Mesh
from geomcap.core.params import ParamSpace
from geomcap.core.types import Array


@runtime_checkable
class Geometry(Protocol):
    space: ParamSpace
    theta: jnp.ndarray

    def brep(self) -> Any: ...  # OCCT shape of the SOLID body

    def fluid_brep(self) -> Any: ...  # OCCT shape of the fluid domain, if any (else None)

    def sdf(self) -> Callable[[Array, Array], Array]: ...  # phi(x, theta), JAX, batched over x

    def surface_mesh(self, h: float) -> Mesh: ...

    def volume_mesh(self, h: float, kind: str = "tet") -> Mesh: ...

    def boundary_points(self, n: int) -> Callable[[Array], Array]: ...  # theta -> (n,3), JAX

    def with_theta(self, theta) -> Geometry: ...

    def to_step(self, path): ...

    def to_stl(self, path, h): ...

    def to_openfoam(self, case_dir, **opts): ...

    def to_glb(self, path, fields: dict[str, Array] | None = None): ...
