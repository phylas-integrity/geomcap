"""L6 gate 2 (marker ``openfoam``): wall pressure on ``body`` from a converged case, exported
as a GLB field.

Written against L4's frozen API (docs/CONTRACT.md §5.4): ``write_case``, ``mesh_case``,
``run_case`` and the ``openfoam_runner`` fixture. The case is read on the host with foamlib
(``geomcap.discretize.foam_fields.read_patch_field``; ``geomcap/viz`` never imports foamlib)
and handed to
``geomcap.viz.fields.patch_surface`` as plain arrays.

``test_patch_reader_on_synthetic_ascii_case`` exercises the same reader without a solver.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from geomcap.core import runs_dir
from geomcap.discretize.foam_fields import read_patch_field
from geomcap.viz.fields import patch_surface
from geomcap.viz.gltf import glb_extras, read_glb, write_glb

TOL = 1e-6
#: Sanity bound (not a gate tolerance) on |radius - r| of body vertices: OpenFOAM's default
#: ASCII writePrecision 6 alone rounds coordinates near 0.25 m by up to 5e-7 m.
RADIUS_SANITY = 1e-5


# --- host-side reader: geomcap.discretize.foam_fields (moved at integration) --------


def _export_and_check(points, faces, pvals, glb_path):
    mesh = patch_surface(points, faces, {"p": pvals}, patch_name="body")
    # two fields: vertex-averaged wall pressure, and the vertex x coordinate
    fields = {"p": np.asarray(mesh.point_data["p"]), "x": np.asarray(mesh.points[:, 0])}
    write_glb(mesh, glb_path, fields)
    g = list(trimesh.load(glb_path, force="scene", process=False).geometry.values())[0]
    ex = glb_extras(glb_path)
    va = g.vertex_attributes
    ferr = {}
    for f in ex["fields"]:
        hi = np.asarray(va[f["attribute"]], float).reshape(-1)
        lo = np.asarray(va[f["residual_attribute"]], float).reshape(-1)
        ferr[f["name"]] = float(np.abs(hi + lo - fields[f["name"]]).max())
    P, T, F = read_glb(glb_path)
    return mesh, {
        "n_patch_faces": len(faces), "n_vertices": mesh.n_points,
        "geometry_max_abs_err_trimesh": float(np.abs(np.asarray(g.vertices) - mesh.points).max()),
        "geometry_max_abs_err_read_glb": float(np.abs(P - mesh.points).max()),
        "field_max_abs_err_trimesh": ferr,
        "field_max_abs_err_read_glb": {k: float(np.abs(F[k] - v).max())
                                       for k, v in fields.items()},
        "p_face_min": float(pvals.min()), "p_face_max": float(pvals.max()),
        "color_field": ex["color_field"], "color_range": ex["color_range"],
    }


# --- synthetic case (no solver) -----------------------------------------------------------
_HDR = ('FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n'
        '    object {obj};\n}}\n')


def _write_synthetic_case(case: Path, n: int = 24, cx=0.2, cy=0.2, r=0.05, w=0.01):
    """One-cell-thick ring of quads on the cylinder (the ``body`` patch) plus a p field."""
    poly = case / "constant" / "polyMesh"
    poly.mkdir(parents=True)
    a = 2 * np.pi * np.arange(n) / n
    pts = np.vstack([np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(n)],
                     np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.full(n, w)]])
    faces = [[k, n + k, n + (k + 1) % n, (k + 1) % n] for k in range(n)]
    am = a + np.pi / n
    p = 0.5 * np.cos(am) + 0.1  # face-centre pressure, any smooth non-constant field
    with open(poly / "points", "w", newline="\n") as fh:
        fh.write(_HDR.format(cls="vectorField", obj="points"))
        fh.write(f"{len(pts)}\n(\n" + "".join(f"({float(x)!r} {float(y)!r} {float(z)!r})\n"
                                                  for x, y, z in pts)
                 + ")\n")
    with open(poly / "faces", "w", newline="\n") as fh:
        fh.write(_HDR.format(cls="faceList", obj="faces"))
        fh.write(f"{n}\n(\n" + "".join(f"4({' '.join(map(str, f))})\n" for f in faces)
                 + ")\n")
    with open(poly / "boundary", "w", newline="\n") as fh:
        fh.write(_HDR.format(cls="polyBoundaryMesh", obj="boundary"))
        fh.write(f"1\n(\n    body\n    {{\n        type wall;\n        nFaces {n};\n"
                 f"        startFace 0;\n    }}\n)\n")
    t = case / "100"
    t.mkdir()
    with open(t / "p", "w", newline="\n") as fh:
        fh.write(_HDR.format(cls="volScalarField", obj="p"))
        fh.write("dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
                 "    body\n    {\n        type zeroGradient;\n"
                 f"        value nonuniform List<scalar> {n}("
                 + " ".join(repr(float(v)) for v in p) + ");\n    }\n}\n")
    (case / "0").mkdir()
    return pts, faces, p


def test_patch_reader_on_synthetic_ascii_case(tmp_path, l6_log):
    pts, faces, p = _write_synthetic_case(tmp_path / "case")
    P, F, vals, tdir = read_patch_field(tmp_path / "case")
    assert tdir.name == "100"
    np.testing.assert_array_equal(P, pts)
    assert [f.tolist() for f in F] == faces
    np.testing.assert_array_equal(vals, p)
    mesh, out = _export_and_check(P, F, vals, tmp_path / "body_p.glb")
    # each vertex touches two equal-area quads: its value is the mean of the two
    n = len(faces)
    expect = 0.5 * (p + np.roll(p, 1))  # vertex k touches faces k-1 and k
    np.testing.assert_allclose(mesh.point_data["p"][:n], expect, rtol=0, atol=1e-14)
    l6_log("test_patch_reader_on_synthetic_ascii_case", {**out, "pass": True})
    assert out["geometry_max_abs_err_trimesh"] <= TOL
    assert max(out["field_max_abs_err_trimesh"].values()) <= TOL
    assert max(out["field_max_abs_err_read_glb"].values()) <= TOL


# --- gate: converged OpenFOAM case ---------------------------------------------------------
@pytest.mark.openfoam
def test_openfoam_body_wall_pressure_exported_as_glb_field(openfoam_runner, l6_log):
    """Gate: wall pressure on ``body`` sampled from a converged case and exported as a field."""
    from geomcap.discretize import openfoam as of
    from geomcap.shapes import CylinderChannel

    geo = CylinderChannel()
    case = runs_dir() / "test" / "l6" / "foam_body_p"
    if case.exists():
        import shutil

        shutil.rmtree(case)
    case = Path(of.write_case(geo, case, level=1, route="A"))
    mesh_info = of.mesh_case(case, runner=openfoam_runner)
    assert mesh_info["ok"], mesh_info
    res = of.run_case(case, runner=openfoam_runner)
    assert res["converged"], res

    points, faces, pvals, tdir = read_patch_field(case, "body", "p")
    out_dir = runs_dir() / "test" / "l6"
    mesh, out = _export_and_check(points, faces, pvals, out_dir / "body_p.glb")

    # physical sanity of the sampled field: stagnation (max p) on the upstream side
    cx, cy, r = (float(v) for v in geo.theta)
    c = np.array([np.mean(points[np.asarray(f)], axis=0) for f in faces])
    upstream_at_max = bool(c[int(np.argmax(pvals)), 0] < cx)
    on_body = float(np.abs(np.hypot(mesh.points[:, 0] - cx, mesh.points[:, 1] - cy) - r).max())
    passed = (out["geometry_max_abs_err_trimesh"] <= TOL
              and max(out["field_max_abs_err_trimesh"].values()) <= TOL
              and max(out["field_max_abs_err_read_glb"].values()) <= TOL
              and upstream_at_max and pvals.max() > pvals.min() and on_body < RADIUS_SANITY)
    l6_log("test_openfoam_body_wall_pressure_exported_as_glb_field", {
        "gate": "wall pressure on body sampled from a converged case and exported as a field",
        "case_dir": str(case), "time_dir": tdir.name, "glb": str(out_dir / "body_p.glb"),
        "run_case": {k: res[k] for k in ("C_D", "C_L", "iterations", "converged",
                                         "flavour", "version") if k in res},
        "tolerance_abs": TOL, "max_p_upstream": upstream_at_max,
        "body_vertices_max_radius_err": on_body, **out, "pass": passed})
    assert out["geometry_max_abs_err_trimesh"] <= TOL
    for k, e in out["field_max_abs_err_trimesh"].items():
        assert e <= TOL, (k, e)
    for k, e in out["field_max_abs_err_read_glb"].items():
        assert e <= TOL, (k, e)
    assert pvals.max() > pvals.min()
    assert upstream_at_max
    assert on_body < RADIUS_SANITY
