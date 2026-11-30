"""L3 acceptance gate (docs/validation.md §5.3). Each test writes runs/logs/l3/<test>.json.

Every gate runs on two STEP sources (see conftest.py): ``geometry`` = the real pipeline
(Geometry API -> L1 STEP -> L3), and ``fixture`` = STEP built here with build123d.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from geomcap.core.types import PATCH_NAMES, UNTAGGED

SOURCES = ("geometry", "fixture")

#: Gate 1 sizes (m). Cylinder r = 0.05: h/r = 0.2, 0.1, 0.05. Naca4 chord 1.
SURFACE_SIZES = {"cylinder_channel": (0.01, 0.005, 0.0025), "naca4": (0.02, 0.01, 0.005)}

#: Gate 3 refinement sequences (m), finest last.
CONVERGENCE = {
    ("cylinder_channel", "solid"): (0.01, 0.005, 0.0025, 0.00125),
    ("cylinder_channel", "fluid"): (0.04, 0.02, 0.01),
}
CONV_TOL = 1e-3

#: Gate 2 size for the CylinderChannel fluid mesh.
H_FLUID = 0.01

#: Gate 4: every volume mesh the gate produces, (shape, domain, h).
QUALITY_MESHES = (
    [("cylinder_channel", "solid", h) for h in CONVERGENCE[("cylinder_channel", "solid")]]
    + [("cylinder_channel", "fluid", h) for h in CONVERGENCE[("cylinder_channel", "fluid")]]
    + [("naca4", "solid", 0.01)]
)


# ---------------------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("shape,h", [(s, h) for s, hs in SURFACE_SIZES.items() for h in hs])
def test_gate1_surface_watertight_manifold_3_sizes(l3, request, source, shape, h):
    """Surface meshes of both solids are watertight and manifold at 3 sizes, checked
    with manifold3d AND trimesh (plus an explicit edge count)."""
    from geomcap.discretize.surface import check_surface
    from geomcap.discretize.volume import mesh_quality

    d = l3.get_domain(source, shape, "solid")
    m = d.surface(h)
    chk = check_surface(m)
    q = mesh_quality(m)
    vb = d.brep_volume()
    ok = {
        "trimesh_is_watertight": chk["trimesh"]["is_watertight"],
        "trimesh_is_winding_consistent": chk["trimesh"]["is_winding_consistent"],
        "manifold3d_NoError": chk["manifold3d"]["status"] == "NoError",
        "no_boundary_edges": chk["n_boundary_edges"] == 0,
        "no_nonmanifold_edges": chk["n_nonmanifold_edges"] == 0,
        "watertight": chk["watertight"], "manifold": chk["manifold"],
    }
    passed = all(ok.values())
    l3.write_gate_json(request.node.name, {
        "gate": "L3-1 surface watertight+manifold", "source": source, "shape": shape,
        "domain": "solid", "h": h, "checks": ok, "check_surface": chk, "quality": q,
        "brep_volume": vb, "surface_volume_rel_err": l3.rel_err(chk["volume"], vb),
        "tolerance": "all checks true", "pass": passed})
    assert passed, ok


# ---------------------------------------------------------------------------------------
# Gate 2
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("source", SOURCES)
def test_gate2_fluid_six_patches_no_untagged(l3, request, source):
    """All six patches present and non-empty on the CylinderChannel fluid volume mesh;
    no untagged boundary face (boundary recomputed from the tets)."""
    d = l3.get_domain(source, "cylinder_channel", "fluid")
    m, route = d.volume(H_FLUID)
    counts = {p: m.n_faces(p) for p in m.patches}
    n_untagged = m.n_faces(UNTAGGED)
    missing = [p for p in PATCH_NAMES if m.n_faces(p) == 0]
    passed = (not missing and UNTAGGED not in m.patches and route["route"] == "gmsh"
              and route["n_untagged"] == 0 and not route["worker"]["untagged_faces"]
              and route["n_patch_faces_off_boundary"] == 0
              and sum(counts.values()) == route["n_boundary_faces"])
    l3.write_gate_json(request.node.name, {
        "gate": "L3-2 six patches, none untagged", "source": source, "h": H_FLUID,
        "patch_face_counts": counts, "missing_patches": missing,
        "n_untagged_faces": n_untagged, "n_boundary_faces": route["n_boundary_faces"],
        "worker_untagged_brep_faces": route["worker"]["untagged_faces"],
        "n_patch_faces_off_boundary": route["n_patch_faces_off_boundary"],
        "route": route["route"], "n_tets": m.n_cells,
        "tolerance": "6 non-empty patches, 0 untagged", "pass": passed})
    assert not missing, f"missing/empty patches: {missing}"
    assert UNTAGGED not in m.patches, f"{n_untagged} untagged boundary faces"
    assert passed, route


# ---------------------------------------------------------------------------------------
# Gate 3
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("shape,domain", list(CONVERGENCE))
def test_gate3_volume_converges_to_brep(l3, request, source, shape, domain):
    """Tet-mesh volume converges to the B-rep volume under refinement; relative error
    < 1e-3 at the finest size. The cylinder SOLID is the stringent case (its whole
    lateral boundary is curved, error ~ (h/r)^2); the FLUID is the domain used downstream
    (the same circle error, diluted by the fluid/cylinder area ratio ~ 115)."""
    from geomcap.discretize.volume import mesh_quality

    d = l3.get_domain(source, shape, domain)
    vb = d.brep_volume()
    seq = []
    for h in CONVERGENCE[(shape, domain)]:
        m, route = d.volume(h)
        q = mesh_quality(m)
        seq.append({"h": h, "volume": q["volume"], "rel_err": l3.rel_err(q["volume"], vb),
                    "n_tets": m.n_cells, "route": route["route"]})
    errs = [s["rel_err"] for s in seq]
    orders = [math.log(errs[i] / errs[i + 1]) / math.log(seq[i]["h"] / seq[i + 1]["h"])
              if errs[i + 1] > 0 and errs[i] > 0 else None for i in range(len(seq) - 1)]
    analytic = None
    if shape == "cylinder_channel":
        cx, cy, r = (float(v) for v in d.geom.theta)
        a = math.pi * r * r * d.geom.w
        analytic = a if domain == "solid" else 2.2 * 0.41 * d.geom.w - a
    # "Converges" (verifier F4.1): the error must strictly decrease at every refinement
    # step, not only end below the tolerance at the finest size.
    monotone = all(errs[i + 1] < errs[i] for i in range(len(errs) - 1))
    passed = (errs[-1] < CONV_TOL and monotone and len(errs) >= 2
              and all(s["route"] == "gmsh" for s in seq))
    l3.write_gate_json(request.node.name, {
        "gate": "L3-3 volume convergence", "source": source, "shape": shape,
        "domain": domain, "brep_volume": vb, "analytic_volume": analytic,
        "brep_vs_analytic_rel": None if analytic is None else l3.rel_err(vb, analytic),
        "sequence": seq, "observed_orders": orders, "finest_rel_err": errs[-1],
        "monotone_decreasing": monotone, "tolerance": CONV_TOL, "pass": passed})
    assert errs[-1] < CONV_TOL, seq
    assert len(errs) >= 2, seq
    assert monotone, f"volume error not monotonically decreasing under refinement: {errs}"
    assert passed, seq


# ---------------------------------------------------------------------------------------
# Gate 4
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("shape,domain,h", QUALITY_MESHES)
def test_gate4_quality_no_inverted(l3, request, source, shape, domain, h):
    """Minimum scaled Jacobian reported per mesh; no inverted cell (every tet signed
    volume > 0), recomputed here independently of mesh_quality."""
    from geomcap.discretize.volume import mesh_quality

    d = l3.get_domain(source, shape, domain)
    m, route = d.volume(h)
    q = mesh_quality(m)
    p = m.points[m.cells["tetra"]]
    vol = np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                    np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
    n_nonpos = int((vol <= 0).sum())
    passed = n_nonpos == 0 and q["n_inverted"] == 0 and q["min_scaled_jacobian"] > 0
    l3.write_gate_json(request.node.name, {
        "gate": "L3-4 quality, no inverted", "source": source, "shape": shape,
        "domain": domain, "h": h, "route": route["route"], "quality": q,
        "min_signed_volume": float(vol.min()), "n_nonpositive_volume": n_nonpos,
        "tolerance": "n_inverted == 0 (all signed volumes > 0); min SJ reported",
        "pass": passed})
    assert n_nonpos == 0 and q["n_inverted"] == 0, q
    assert q["min_scaled_jacobian"] > 0, q


# ---------------------------------------------------------------------------------------
# Gate 5
# ---------------------------------------------------------------------------------------
def _punched_step(l3, source):
    """STEP of the CylinderChannel solid with its ``front`` face removed (open shell)."""
    import build123d as bd

    d = l3.get_domain(source, "cylinder_channel", "solid")
    w = d.geom.w
    solid = (d.geom.brep() if source == "geometry"
             else l3.fixture_shape("cylinder_channel", "solid", d.geom))
    faces = [f for f in solid.faces() if not abs(f.center().Z - w) < 1e-9 or
             f.geom_type != bd.GeomType.PLANE]
    assert len(faces) == len(solid.faces()) - 1, "expected to drop exactly one face"
    path = l3.fixture_dir() / f"punched_cylinder_{source}.step"
    bd.export_step(bd.Shell(faces), path, unit=bd.Unit.M)
    return d, path


@pytest.mark.parametrize("source", SOURCES)
def test_gate5_tetwild_fallback_punched_step(l3, request, source):
    """``volume_mesh`` on an open-shell STEP (cylinder with its front face removed):
    the Gmsh surface is verified NOT watertight, the call routes to pytetwild, and the
    output tets all have positive volume."""
    from geomcap.discretize import volume
    from geomcap.discretize.surface import check_surface, surface_mesh
    from geomcap.discretize.volume import mesh_quality

    d, step = _punched_step(l3, source)
    h = 0.0025
    surf = surface_mesh(step, h, patch_rules=d.rules)
    schk = check_surface(surf)
    rep: dict = {}
    m = volume.volume_mesh(step, h, patch_rules=d.rules, report=rep)
    q = mesh_quality(m)
    vol = volume.tet_signed_volumes(m.points, m.cells["tetra"])
    bnd = check_surface(type(m)(m.points, {"triangle": volume.tet_boundary_faces(
        m.cells["tetra"])}))
    vb = d.brep_volume()
    passed = (not schk["watertight"] and schk["n_boundary_edges"] > 0
              and rep["route"] == "pytetwild" and m.n_cells > 0
              and int((vol <= 0).sum()) == 0 and q["n_inverted"] == 0)
    l3.write_gate_json(request.node.name, {
        "gate": "L3-5 pytetwild fallback (volume_mesh routing)", "source": source,
        "h": h, "input_surface_check": schk, "route": rep["route"],
        "route_reason": rep["reason"], "tetwild": rep.get("tetwild"), "quality": q,
        "n_nonpositive_volume": int((vol <= 0).sum()), "min_signed_volume": float(vol.min()),
        "output_boundary_watertight": bnd["watertight"],
        "output_boundary_manifold": bnd["manifold"],
        "output_volume": q["volume"], "closed_solid_brep_volume": vb,
        "output_volume_rel_err_vs_closed_solid": l3.rel_err(q["volume"], vb),
        "patch_face_counts": {p: m.n_faces(p) for p in m.patches},
        "tolerance": "input not watertight; route pytetwild; all tet volumes > 0",
        "pass": passed})
    assert not schk["watertight"] and schk["n_boundary_edges"] > 0, schk
    assert rep["route"] == "pytetwild", rep
    assert m.n_cells > 0
    assert int((vol <= 0).sum()) == 0 and q["n_inverted"] == 0, q
    assert passed


@pytest.mark.parametrize("source", SOURCES)
def test_gate5_tetwild_from_surface_punched_mesh(l3, request, source):
    """``tetwild_from_surface`` on a closed Gmsh surface (Naca4 solid) with triangles
    deliberately removed around a point on the upper surface."""
    from geomcap.discretize.surface import check_surface
    from geomcap.discretize.volume import mesh_quality, tet_signed_volumes, tetwild_from_surface

    d = l3.get_domain(source, "naca4", "solid")
    closed = d.surface(0.01)
    assert check_surface(closed)["watertight"]
    tris = np.asarray(closed.cells["triangle"])
    c = closed.points[tris].mean(axis=1)
    hole_centre = np.array([0.3, 0.06, 0.005])
    cut = np.linalg.norm(c - hole_centre, axis=1) < 0.02
    keep = tris[~cut]
    punched = type(closed)(closed.points, {"triangle": keep}, {
        n: {"triangle": f["triangle"][~np.isin(
            np.sort(f["triangle"], 1).view([("", f["triangle"].dtype)] * 3).ravel(),
            np.sort(tris[cut], 1).view([("", tris.dtype)] * 3).ravel())]}
        for n, f in closed.patches.items()})
    schk = check_surface(punched)
    rep: dict = {}
    m = tetwild_from_surface(punched, 0.01, patch_rules=d.rules, report=rep)
    q = mesh_quality(m)
    vol = tet_signed_volumes(m.points, m.cells["tetra"])
    vb = d.brep_volume()
    passed = (int(cut.sum()) > 0 and not schk["watertight"] and m.n_cells > 0
              and int((vol <= 0).sum()) == 0 and q["n_inverted"] == 0)
    l3.write_gate_json(request.node.name, {
        "gate": "L3-5 pytetwild from punched surface", "source": source,
        "n_triangles_removed": int(cut.sum()), "input_surface_check": schk,
        "tetwild": rep.get("tetwild"), "quality": q,
        "n_nonpositive_volume": int((vol <= 0).sum()), "output_volume": q["volume"],
        "closed_solid_brep_volume": vb,
        "output_volume_rel_err_vs_closed_solid": l3.rel_err(q["volume"], vb),
        "patch_face_counts": {p: m.n_faces(p) for p in m.patches},
        "tolerance": "input not watertight; all tet volumes > 0", "pass": passed})
    assert int(cut.sum()) > 0 and not schk["watertight"], schk
    assert int((vol <= 0).sum()) == 0 and q["n_inverted"] == 0, q
    assert passed
