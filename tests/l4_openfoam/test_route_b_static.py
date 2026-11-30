"""L4 Route B static tests (no solver): snappy case files for Naca4 from ``to_stl``."""

from __future__ import annotations

import numpy as np
import pytest

from geomcap.discretize import foam_snappy, openfoam
from geomcap.shapes import Naca4


@pytest.fixture(scope="module")
def case_b(tmp_path_factory):
    return openfoam.write_case(Naca4(), tmp_path_factory.mktemp("l4b") / "B1", level=1,
                               route="B")


def test_route_b_files_parse_and_lf(case_b):
    from foamlib import FoamFile

    for rel in ("snappy/system/blockMeshDict", "snappy/system/snappyHexMeshDict",
                "snappy/system/controlDict", "system/extrudeMeshDict",
                "system/createPatchDict", "system/controlDict", "0/U", "0/p"):
        f = FoamFile(case_b / rel)
        assert len(f.as_dict()) > 0, rel
    for p in case_b.rglob("*"):
        if p.is_file():
            assert b"\r" not in p.read_bytes(), p


def test_route_b_patches(case_b):
    from foamlib import FoamFile

    bmd = FoamFile(case_b / "snappy" / "system" / "blockMeshDict")
    names = {n: s["type"] for n, s in bmd["boundary"]}
    assert names == {"inlet": "patch", "outlet": "patch", "walls": "wall",
                     "symFront": "patch", "symBack": "patch"}
    cp = FoamFile(case_b / "system" / "createPatchDict")["patches"]
    assert {(p["name"], p["patchInfo"]["type"]) for p in cp} == {("front", "empty"),
                                                                  ("back", "empty")}
    shm = FoamFile(case_b / "snappy" / "system" / "snappyHexMeshDict")
    assert "body" in shm["castellatedMeshControls"]["refinementSurfaces"]
    u = FoamFile(case_b / "0" / "U")["boundaryField"]
    assert set(u.keys()) == {"inlet", "outlet", "walls", "body", "front", "back"}


def test_route_b_stl_section_preserved(case_b):
    """The snappy STL is the to_stl surface stretched in z only (x, y untouched) and
    pierces both slab faces."""
    tris = foam_snappy.read_stl(case_b / "snappy" / "constant" / "triSurface" / "body.stl")
    assert tris[..., 2].min() < 0.0 and tris[..., 2].max() > foam_snappy.H0
    xy = tris[..., :2].reshape(-1, 2)
    pts = np.asarray(Naca4().points())
    assert abs(xy[:, 0].min() - pts[:, 0].min()) < 1e-6
    assert abs(xy[:, 0].max() - pts[:, 0].max()) < 1e-6
    assert abs(xy[:, 1].max() - pts[:, 1].max()) < 1e-3
