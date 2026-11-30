"""L6 gate 1: GLB written, reloaded with trimesh, geometry and every field identical to 1e-6.

trimesh is loaded with ``process=False``: with ``process=True`` trimesh merges coincident
vertices (seams) and drops unreferenced ones, which changes the vertex count (checked in
``test_trimesh_process_true_merges_seam_vertices``; see docs/decisions/L6.md L6-002).
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from geomcap.core.mesh import Mesh
from geomcap.viz.gltf import (
    attribute_name,
    colormap,
    glb_extras,
    parse_glb,
    read_glb,
    surface_triangles,
    write_glb,
)

TOL = 1e-6


def _cylinder_surface(cx=0.2, cy=0.2, r=0.05, w=0.01, n=48):
    """Closed triangulated cylinder (lateral + caps) with a duplicated seam column."""
    a = 2 * np.pi * np.arange(n + 1) / n  # k = n duplicates k = 0 (seam)
    ring = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
    bot = np.c_[ring, np.zeros(n + 1)]
    top = np.c_[ring, np.full(n + 1, w)]
    pts = np.vstack([bot, top, [[cx, cy, 0.0], [cx, cy, w]]])
    tri = []
    for k in range(n):
        b0, b1, t0, t1 = k, k + 1, n + 1 + k, n + 2 + k
        tri += [[b0, b1, t1], [b0, t1, t0]]
    cb, ct = 2 * (n + 1), 2 * (n + 1) + 1
    for k in range(n):
        tri += [[cb, k + 1, k], [ct, n + 1 + k, n + 2 + k]]
    return Mesh(pts, {"triangle": np.array(tri)})


def _fields(pts):
    x, y, z = pts.T
    return {
        # large magnitude: float32 alone would miss 1e-6 absolute here (needs the _LO part)
        "p": 101325.0 + 50.0 * np.cos(17.0 * x) * np.sin(23.0 * y) + 1e-3 * z,
        "wallShearStress_x": 1e-3 * np.sin(40.0 * x + 3.0 * y),
        "T": 300.0 + 0.123456789 * np.arange(pts.shape[0]),
    }


def _trimesh_reload(path):
    scene = trimesh.load(path, force="scene", process=False)
    geoms = list(scene.geometry.values())
    assert len(geoms) == 1
    return geoms[0]


def _check_round_trip(mesh, fields, path):
    pts_w, tri_w, kept = surface_triangles(mesh)
    write_glb(mesh, path, fields)
    g = _trimesh_reload(path)
    out = {"n_points": int(pts_w.shape[0]), "n_triangles": int(tri_w.shape[0])}
    out["trimesh_n_vertices"] = int(g.vertices.shape[0])
    out["trimesh_n_faces"] = int(g.faces.shape[0])
    assert g.vertices.shape == pts_w.shape
    assert g.faces.shape == tri_w.shape
    out["geometry_max_abs_err"] = float(np.abs(np.asarray(g.vertices) - pts_w).max())
    out["faces_identical"] = bool(np.array_equal(np.asarray(g.faces), tri_w))

    extras = glb_extras(path)
    va = g.vertex_attributes
    ferr, ferr32, rerr = {}, {}, {}
    for f in extras["fields"]:
        ref = np.asarray(fields[f["name"]], dtype=np.float64)[kept]
        hi = np.asarray(va[f["attribute"]], dtype=np.float64).reshape(-1)
        lo = np.asarray(va[f["residual_attribute"]], dtype=np.float64).reshape(-1)
        ferr[f["name"]] = float(np.abs(hi + lo - ref).max())
        ferr32[f["name"]] = float(np.abs(hi - ref).max())
    # own parser (independent of trimesh)
    P, T, F = read_glb(path)
    out["read_glb_geometry_max_abs_err"] = float(np.abs(P - pts_w).max())
    out["read_glb_faces_identical"] = bool(np.array_equal(T, tri_w))
    for name, v in fields.items():
        rerr[name] = float(np.abs(F[name] - np.asarray(v, float)[kept]).max())
    out["field_max_abs_err_trimesh"] = ferr
    out["field_max_abs_err_float32_only_trimesh"] = ferr32
    out["field_max_abs_err_read_glb"] = rerr

    # baked colour of the first field + its range in the asset extras
    first = next(iter(fields))
    v = np.asarray(fields[first], float)[kept]
    assert extras["color_field"] == first
    assert extras["color_range"] == [float(v.min()), float(v.max())]
    rgb_ref = np.round(colormap((v - v.min()) / (v.max() - v.min())) * 255).astype(int)
    col = np.asarray(g.visual.vertex_attributes["color"]).astype(int)
    out["color_max_abs_err_uint8"] = int(np.abs(col[:, :3] - rgb_ref).max())
    out["color_range"] = extras["color_range"]
    out["attributes"] = sorted(parse_glb(path)[0]["meshes"][0]["primitives"][0]["attributes"])
    return out


def test_glb_round_trip_trimesh_geometry_and_every_field_1e6(tmp_path, l6_log):
    """Gate: GLB written, reloaded with trimesh, geometry and every field identical to 1e-6."""
    results = {}
    tri_mesh = _cylinder_surface()
    results["triangles_with_seam"] = _check_round_trip(
        tri_mesh, _fields(tri_mesh.points), tmp_path / "cyl.glb")

    # quad surface (Route A body patch is quads): split into two triangles each
    n = 32
    a = 2 * np.pi * np.arange(n) / n
    pts = np.vstack([np.c_[0.2 + 0.05 * np.cos(a), 0.2 + 0.05 * np.sin(a), np.zeros(n)],
                     np.c_[0.2 + 0.05 * np.cos(a), 0.2 + 0.05 * np.sin(a), np.full(n, 0.01)]])
    quads = np.array([[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)])
    qmesh = Mesh(pts, {"quad": quads}).with_point_data(**_fields(pts))
    results["quads_point_data"] = _check_round_trip(qmesh, dict(qmesh.point_data),
                                                    tmp_path / "quad.glb")

    # volume mesh: only the boundary patches are written, vertices compacted
    vpts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0.3, 0.3, 0.3]],
                    float)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    patches = {"body": {"triangle": np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2]])},
               "walls": {"triangle": np.array([[1, 4, 3], [2, 3, 4], [1, 2, 4]])}}
    vmesh = Mesh(vpts, {"tetra": tets}, patches)  # point 5 is interior/unreferenced
    results["volume_boundary"] = _check_round_trip(vmesh, _fields(vpts), tmp_path / "vol.glb")
    assert results["volume_boundary"]["n_points"] == 5

    passed = all(
        r["geometry_max_abs_err"] <= TOL and r["faces_identical"]
        and r["read_glb_geometry_max_abs_err"] <= TOL and r["read_glb_faces_identical"]
        and max(r["field_max_abs_err_trimesh"].values()) <= TOL
        and max(r["field_max_abs_err_read_glb"].values()) <= TOL
        and r["color_max_abs_err_uint8"] == 0
        for r in results.values()
    )
    l6_log("test_glb_round_trip_trimesh_geometry_and_every_field_1e6", {
        "gate": "GLB written, reloaded with trimesh, geometry and every field identical to 1e-6",
        "tolerance_abs": TOL, "trimesh_version": trimesh.__version__,
        "trimesh_load": "trimesh.load(path, force='scene', process=False)",
        "field_reconstruction": "float64(_NAME) + float64(_NAME_LO)",
        "cases": results, "pass": passed,
    })
    for r in results.values():
        assert r["geometry_max_abs_err"] <= TOL
        assert r["faces_identical"]
        assert r["read_glb_geometry_max_abs_err"] <= TOL
        assert r["read_glb_faces_identical"]
        for name, e in r["field_max_abs_err_trimesh"].items():
            assert e <= TOL, (name, e)
        for name, e in r["field_max_abs_err_read_glb"].items():
            assert e <= TOL, (name, e)
        assert r["color_max_abs_err_uint8"] == 0
        assert len(r["field_max_abs_err_trimesh"]) == 3


def test_attribute_names_upper_case_and_collisions(tmp_path):
    assert attribute_name("p") == "_P"
    assert attribute_name("wallShearStress_x") == "_WALLSHEARSTRESS_X"
    assert attribute_name("U.mag") == "_U_MAG"
    m = _cylinder_surface(n=8)
    with pytest.raises(ValueError, match="collides"):
        write_glb(m, tmp_path / "c.glb", {"p": np.zeros(m.n_points), "P": np.ones(m.n_points)})
    with pytest.raises(ValueError, match="collides"):
        write_glb(m, tmp_path / "c.glb", {"a": np.zeros(m.n_points),
                                          "a_lo": np.ones(m.n_points)})
    with pytest.raises(ValueError, match="shape"):
        write_glb(m, tmp_path / "c.glb", {"p": np.zeros(3)})


def test_glb_without_fields_and_constant_field(tmp_path):
    m = _cylinder_surface(n=8)
    write_glb(m, tmp_path / "plain.glb")
    P, T, F = read_glb(tmp_path / "plain.glb")
    assert F == {} and glb_extras(tmp_path / "plain.glb")["color_range"] is None
    np.testing.assert_allclose(P, m.points, atol=TOL, rtol=0)
    write_glb(m, tmp_path / "const.glb", {"c": np.full(m.n_points, 2.5)})
    assert read_glb(tmp_path / "const.glb")[2]["c"].tolist() == [2.5] * m.n_points


def test_trimesh_process_true_merges_seam_vertices(tmp_path):
    """Documents why the gate reloads with process=False."""
    m = _cylinder_surface(n=16)
    write_glb(m, tmp_path / "s.glb", {"p": np.arange(m.n_points, dtype=float)})
    merged = list(trimesh.load(tmp_path / "s.glb", force="scene",
                               process=True).geometry.values())[0]
    kept = _trimesh_reload(tmp_path / "s.glb")
    assert kept.vertices.shape[0] == m.n_points
    assert merged.vertices.shape[0] < m.n_points
