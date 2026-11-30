"""Shared delegation of the heavy ``Geometry`` methods to lane modules (architect-owned).

Every lane import here is LAZY (inside the method) so that ``geomcap.shapes`` imports
without OCP, build123d, gmsh or foamlib. The target functions and their signatures are
frozen in docs/CONTRACT.md §5.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from geomcap.core.mesh import Mesh, PatchRule
from geomcap.core.types import Array, runs_dir, theta_key


class HeavyMixin:
    """Implements brep-based methods given ``_build(domain)`` and ``patch_rules(domain)``.

    Subclasses define: ``name`` (str), ``default_h`` (float), ``volume_domain`` (default
    ``domain`` of ``volume_mesh``), ``_build(domain)`` with ``domain in {"solid",
    "fluid"}``, ``patch_rules(domain)`` and ``_key_extra()`` (extra floats for the cache key).
    """

    name: str
    default_h: float
    volume_domain: str

    # --- to be provided by the subclass ------------------------------------------------
    def _build(self, domain: str) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def patch_rules(self, domain: str) -> tuple[PatchRule, ...]:  # pragma: no cover
        raise NotImplementedError

    def _key_extra(self) -> tuple[float, ...]:  # pragma: no cover
        raise NotImplementedError

    # --- B-rep -------------------------------------------------------------------------
    def brep(self) -> Any:
        """OCCT shape of the SOLID body (``build123d.Solid``)."""
        return self._build("solid")

    def cache_dir(self) -> Path:
        """``runs/cache/<name>/<theta_key(theta, *extra)>/`` (created)."""
        d = runs_dir() / "cache" / self.name / theta_key(self.theta, *self._key_extra())
        d.mkdir(parents=True, exist_ok=True)
        return d

    def cached_step(self, domain: str = "solid") -> Path:
        """STEP of ``domain`` in ``cache_dir()``; written atomically on first use."""
        path = self.cache_dir() / f"{domain}.step"
        if not path.exists():
            from geomcap.cad import io as cad_io

            fd, tmp = tempfile.mkstemp(suffix=".step", dir=path.parent)
            os.close(fd)
            cad_io.write_step(self._build(domain), tmp)
            os.replace(tmp, path)
        return path

    # --- exports -----------------------------------------------------------------------
    def to_step(self, path, *, domain: str = "solid") -> Path:
        from geomcap.cad import io as cad_io

        return Path(cad_io.write_step(self._build(domain), Path(path)))

    def to_stl(self, path, h, *, domain: str = "solid") -> Path:
        from geomcap.cad import io as cad_io

        return Path(cad_io.write_stl(self._build(domain), Path(path), float(h)))

    # --- meshes ------------------------------------------------------------------------
    def surface_mesh(self, h: float, *, domain: str = "solid") -> Mesh:
        from geomcap.discretize import surface

        return surface.surface_mesh(
            self.cached_step(domain), float(h), patch_rules=self.patch_rules(domain)
        )

    def volume_mesh(self, h: float, kind: str = "tet", *, domain: str | None = None) -> Mesh:
        from geomcap.discretize import volume

        domain = domain or self.volume_domain
        return volume.volume_mesh(
            self.cached_step(domain), float(h), kind=kind, patch_rules=self.patch_rules(domain)
        )

    # --- solver / viz ------------------------------------------------------------------
    def to_openfoam(self, case_dir, **opts) -> Path:
        from geomcap.discretize import openfoam

        return Path(openfoam.write_case(self, Path(case_dir), **opts))

    def to_glb(self, path, fields: dict[str, Array] | None = None, *,
               h: float | None = None) -> Path:
        """GLB of ``surface_mesh(h or default_h)``; ``fields`` are per-vertex of that mesh."""
        from geomcap.viz import gltf

        mesh = self.surface_mesh(self.default_h if h is None else float(h))
        return Path(gltf.write_glb(mesh, Path(path), fields))
