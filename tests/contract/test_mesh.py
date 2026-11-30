"""Mesh container, meshio round trip, and patch rules (Phase 0 contract)."""

from __future__ import annotations

import numpy as np
import pytest

from geomcap.core import Mesh, PatchRule, classify_face
from geomcap.core.mesh import read_mesh, write_mesh
from geomcap.core.types import UNTAGGED
from geomcap.shapes import CylinderChannel


def _unit_cube_tets() -> Mesh:
    pts = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    tets = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                     [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])
    back = np.array([[0, 1, 3], [0, 3, 2]])
    front = np.array([[4, 5, 7], [4, 7, 6]])
    rest = np.array([[0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                     [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])
    return Mesh(pts, {"tetra": tets},
                {"back": {"triangle": back}, "front": {"triangle": front},
                 "walls": {"triangle": rest}},
                {"f": pts[:, 0] + 2 * pts[:, 1]})


def _same_rows(a, b):
    sa = {tuple(sorted(r)) for r in np.asarray(a).tolist()}
    sb = {tuple(sorted(r)) for r in np.asarray(b).tolist()}
    return sa == sb and len(a) == len(b)


def test_mesh_is_frozen_and_readonly():
    m = _unit_cube_tets()
    assert m.dim == 3 and m.n_points == 8 and m.n_cells == 6 and m.n_faces("walls") == 8
    assert m.points.dtype == np.float64 and m.cells["tetra"].dtype == np.int64
    with pytest.raises(ValueError):
        m.points[0, 0] = 5.0
    with pytest.raises(AttributeError):
        m.points = np.zeros((1, 3))  # type: ignore[misc]
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 2)), {})
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 3)), {"triangle": np.array([[0, 1, 3]])})


@pytest.mark.parametrize("suffix", [".msh", ".vtu"])
def test_volume_mesh_round_trip(tmp_path, suffix):
    m = _unit_cube_tets()
    p = write_mesh(m, tmp_path / f"cube{suffix}")
    r = read_mesh(p)
    np.testing.assert_array_equal(r.points, m.points)
    np.testing.assert_array_equal(r.cells["tetra"], m.cells["tetra"])
    if suffix == ".msh":
        assert set(r.patches) == {"back", "front", "walls"}
        for name in r.patches:
            np.testing.assert_array_equal(r.patches[name]["triangle"],
                                          m.patches[name]["triangle"])
        np.testing.assert_allclose(r.point_data["f"], m.point_data["f"])


def test_in_memory_round_trip_surface_mesh():
    m = _unit_cube_tets()
    tris = np.concatenate([m.patches[k]["triangle"] for k in ("back", "front", "walls")])
    s = Mesh(m.points, {"triangle": tris}, {"back": {"triangle": m.patches["back"]["triangle"]},
                                            "body": {"triangle": tris[2:]}})
    r = Mesh.from_meshio(s.to_meshio())
    assert r.dim == 2 and _same_rows(r.cells["triangle"], tris)
    assert _same_rows(r.patches["back"]["triangle"], s.patches["back"]["triangle"])
    assert _same_rows(r.patches["body"]["triangle"], s.patches["body"]["triangle"])


def test_untagged_faces_are_reported():
    import meshio

    m = _unit_cube_tets()
    mm = meshio.Mesh(m.points, [("tetra", m.cells["tetra"]),
                                ("triangle", m.patches["back"]["triangle"])])
    r = Mesh.from_meshio(mm)
    assert UNTAGGED in r.patches and r.n_faces(UNTAGGED) == 2


def test_patch_rules_classify_channel_faces():
    g = CylinderChannel()
    rules = g.patch_rules("fluid")
    w, L, H = g.w, 2.2, 0.41
    cx, cy, r = (float(v) for v in g.theta)
    ang = np.linspace(0, np.pi, 5)
    faces = {
        "inlet": [[0, 0, 0], [0, H, 0], [0, H, w], [0, 0.2, w / 2]],
        "outlet": [[L, 0, 0], [L, H, w], [L, 0.1, w / 2]],
        "walls": [[0, 0, 0], [L, 0, w], [1.0, 0, w / 2]],
        "back": [[0, 0, 0], [L, H, 0], [1.0, 0.2, 0]],
        "front": [[0, 0, w], [L, H, w], [1.0, 0.2, w]],
        "body": [[cx + r * np.cos(a), cy + r * np.sin(a), z] for a in ang for z in (0, w)],
    }
    for expected, pts in faces.items():
        assert classify_face(np.array(pts, float), rules) == expected
    top = np.array([[0, H, 0], [L, H, w], [1.0, H, w / 2]])
    assert classify_face(top, rules) == "walls"
    assert classify_face(np.array([[1.0, 0.2, 0.004]]), rules) is None


def test_patch_rule_json_round_trip():
    for rule in CylinderChannel().patch_rules("fluid"):
        assert PatchRule.from_dict(rule.to_dict()) == rule
