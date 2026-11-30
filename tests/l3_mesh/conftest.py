"""Tests for lane L3 (owner: L3; code under geomcap/discretize/{surface,volume,gmsh_worker}.py).
Only L3 edits this directory.

Logs go to runs/logs/l3/ (geomcap.core.log_dir("l3")).

Two STEP sources are exercised:

* ``geometry``: the real pipeline. ``Geometry.surface_mesh`` / ``volume_mesh`` on
  ``CylinderChannel`` / ``Naca4``, which write STEP through L1 (``geomcap.cad``) and
  delegate to L3. B-rep volumes come from L1's ``brep()`` / ``fluid_brep()``. L1 is
  implemented, so any L1 exception (including ``NotImplementedError``) FAILS these cases;
  there is no PENDING-DEPENDENCY skip (verifier F4.2, docs/decisions/continue.md C-002).
* ``fixture``: STEP built here directly with build123d (``export_step(unit=M)``), so L3
  is testable independently of L1.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from geomcap.core import log_dir, runs_dir
from geomcap.core.mesh import Mesh, PatchRule
from geomcap.shapes import CylinderChannel, Naca4

SOURCES = ("geometry", "fixture")


def write_gate_json(test_name: str, data: dict) -> Path:
    """``runs/logs/l3/<test_name>.json`` (``[``/``]``/``-`` of pytest ids made path-safe)."""
    safe = test_name.replace("[", "__").replace("]", "").replace("/", "_")
    p = log_dir("l3") / f"{safe}.json"

    def conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    p.write_text(json.dumps(data, indent=1, default=conv, allow_nan=True), encoding="utf-8",
                 newline="\n")
    return p


def _fixture_dir() -> Path:
    d = runs_dir() / "test" / "l3" / "fixtures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fixture_shape(shape: str, domain: str, geom):
    """build123d solid for the fixture source (independent of L1)."""
    import build123d as bd

    w = geom.w
    if shape == "cylinder_channel":
        cx, cy, r = (float(v) for v in geom.theta)
        cyl = bd.Pos(cx, cy, 0) * bd.Cylinder(
            r, w, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        if domain == "solid":
            return cyl
        box = bd.Box(2.2, 0.41, w, align=(bd.Align.MIN,) * 3)
        return box - cyl
    if shape == "naca4":
        pts = np.asarray(geom.points(), dtype=np.float64)
        face = bd.make_face(bd.Polyline(*[(float(x), float(y)) for x, y in pts[:, :2]],
                                        close=True))
        return bd.extrude(face, amount=w)
    raise ValueError(shape)


@dataclass
class Domain:
    """One meshable domain from one source, with cached meshes."""

    source: str
    shape: str
    domain: str
    geom: object
    _meshes: dict = field(default_factory=dict)
    _brep_volume: float | None = None

    @property
    def id(self) -> str:
        return f"{self.source}-{self.shape}-{self.domain}"

    @property
    def rules(self) -> tuple[PatchRule, ...]:
        return self.geom.patch_rules(self.domain)

    def step(self) -> Path:
        if self.source == "geometry":
            return self.geom.cached_step(self.domain)
        import build123d as bd

        p = _fixture_dir() / f"{self.shape}_{self.domain}.step"
        if not p.exists():
            bd.export_step(_fixture_shape(self.shape, self.domain, self.geom), p,
                           unit=bd.Unit.M)
        return p

    def brep_volume(self) -> float:
        if self._brep_volume is None:
            if self.source == "geometry":
                b = self.geom.brep() if self.domain == "solid" else self.geom.fluid_brep()
            else:
                b = _fixture_shape(self.shape, self.domain, self.geom)
            self._brep_volume = float(b.volume)
        return self._brep_volume

    def surface(self, h: float) -> Mesh:
        key = ("surface", float(h))
        if key not in self._meshes:
            if self.source == "geometry":
                self._meshes[key] = self.geom.surface_mesh(h, domain=self.domain)
            else:
                from geomcap.discretize import surface

                self._meshes[key] = surface.surface_mesh(self.step(), h,
                                                         patch_rules=self.rules)
        return self._meshes[key]

    def volume(self, h: float) -> tuple[Mesh, dict]:
        """Tet mesh and its route info (``<out>.route.json``)."""
        from geomcap.discretize import volume
        from geomcap.discretize.mesh_util import default_out_path

        key = ("volume", float(h))
        if key not in self._meshes:
            if self.source == "geometry":
                m = self.geom.volume_mesh(h, domain=self.domain)
            else:
                m = volume.volume_mesh(self.step(), h, patch_rules=self.rules)
            out = default_out_path(self.step(), h, 3, self.rules)
            route = json.loads(Path(str(out) + ".route.json").read_text(encoding="utf-8"))
            self._meshes[key] = (m, route)
        return self._meshes[key]


_REGISTRY: dict[tuple[str, str, str], Domain] = {}


def get_domain(source: str, shape: str, domain: str) -> Domain:
    """Session-cached ``Domain``. L1 errors propagate and fail the test (no skip)."""
    key = (source, shape, domain)
    if key not in _REGISTRY:
        geom = CylinderChannel() if shape == "cylinder_channel" else Naca4()
        _REGISTRY[key] = Domain(source, shape, domain, geom)
    return _REGISTRY[key]


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else math.inf


class _L3:
    """Helpers handed to tests through the ``l3`` fixture (tests cannot import conftest
    under ``--import-mode=importlib``)."""

    write_gate_json = staticmethod(write_gate_json)
    get_domain = staticmethod(get_domain)
    rel_err = staticmethod(rel_err)
    fixture_dir = staticmethod(_fixture_dir)
    fixture_shape = staticmethod(_fixture_shape)


@pytest.fixture(scope="session")
def l3() -> type[_L3]:
    return _L3
