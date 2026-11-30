"""L1 gate (SPEC Part A §5 L1). Each gate test writes runs/logs/l1/<test_name>.json.

Gate bullets:
1. STEP round trip (write, read back): volume and surface area agree to relative 1e-6.
2. CylinderChannel fluid volume matches (2.2 * 0.41 - pi r^2) * w to relative 1e-6 for
   5 values of theta.
3. Naca4 area matches the JAX polygon area of the same points to relative 1e-4.
4. Importing a deliberately unsewn shell through heal.py yields a valid closed solid and a
   non-empty report.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from geomcap.core import DEFAULT_W, log_dir
from geomcap.diff.sdf import polygon_area
from geomcap.shapes import CylinderChannel, Naca4, naca4_points
from geomcap.shapes.cylinder_channel import CHANNEL_H, CHANNEL_L

REL_ROUND_TRIP = 1e-6  # gate 1
REL_FLUID_VOLUME = 1e-6  # gate 2
REL_NACA_AREA = 1e-4  # gate 3
GPROP_EPS = 1e-10  # relative accuracy requested from BRepGProp adaptive integration

# Gate 2: 5 thetas spread over the CylinderChannel ParamSpace box
# cx, cy in [0.15, 0.25], r in [0.04, 0.06] (corners, nominal, mid-edges).
CYL_THETAS = [
    (0.20, 0.20, 0.05),  # nominal
    (0.15, 0.15, 0.04),  # all lower bounds
    (0.25, 0.25, 0.06),  # all upper bounds
    (0.15, 0.25, 0.06),
    (0.25, 0.15, 0.045),
]

# Gate 3: NACA thetas (m, p, t, alpha) incl. nonzero alpha and ParamSpace extremes.
NACA_THETAS = [
    (0.02, 0.4, 0.12, 0.0),  # NACA 2412 nominal
    (0.0, 0.4, 0.12, 0.0),  # NACA 0012 (symmetric, m = 0)
    (0.02, 0.4, 0.12, 0.2),  # nominal, nose up 0.2 rad
    (0.09, 0.9, 0.30, -0.35),  # upper bounds of m, p, t; lower bound of alpha
    (0.05, 0.1, 0.01, 0.35),  # thinnest section, extreme p, upper alpha
]
NACA_NS = [200, 60]


# --- helpers ----------------------------------------------------------------------------------
def _write_log(name: str, payload: dict) -> None:
    path = log_dir("l1") / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8",
                    newline="\n")


def _topods(shape):
    return getattr(shape, "wrapped", shape)


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(_topods(shape), p, GPROP_EPS, False)
    return float(p.Mass())


def _area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.SurfaceProperties_s(_topods(shape), p, GPROP_EPS, False)
    return float(p.Mass())


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    out = []
    exp = TopExp_Explorer(_topods(shape), TopAbs_FACE)
    while exp.More():
        out.append(TopoDS.Face(exp.Current()))
        exp.Next()
    return out


def _n_solids(shape) -> int:
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    n, exp = 0, TopExp_Explorer(_topods(shape), TopAbs_SOLID)
    while exp.More():
        n += 1
        exp.Next()
    return n


def _is_valid(shape) -> bool:
    from OCP.BRepCheck import BRepCheck_Analyzer

    return bool(BRepCheck_Analyzer(_topods(shape)).IsValid())


def _is_closed_solid(shape) -> bool:
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from geomcap.cad.heal import count_free_edges

    shells, exp = [], TopExp_Explorer(_topods(shape), TopAbs_SHELL)
    while exp.More():
        shells.append(TopoDS.Shell(exp.Current()))
        exp.Next()
    return (_n_solids(shape) >= 1 and bool(shells)
            and all(BRep_Tool.IsClosed_s(s) for s in shells)
            and count_free_edges(_topods(shape)) == 0)


def _build(shape_name: str, domain: str, theta):
    from geomcap.cad import build

    if shape_name == "cylinder_channel":
        fn = build.cylinder_channel_solid if domain == "solid" else build.cylinder_channel_fluid
        return fn(np.asarray(theta), DEFAULT_W)
    return build.naca4_solid(np.asarray(theta), DEFAULT_W, 200)


# --- gate 1: STEP round trip --------------------------------------------------------------------
ROUND_TRIP_CASES = [
    ("cylinder_channel", "solid", (0.2, 0.2, 0.05)),
    ("cylinder_channel", "fluid", (0.2, 0.2, 0.05)),
    ("cylinder_channel", "fluid", (0.25, 0.15, 0.045)),
    ("naca4", "solid", (0.02, 0.4, 0.12, 0.0)),
    ("naca4", "solid", (0.02, 0.4, 0.12, 0.2)),
]


@pytest.mark.parametrize("shape_name,domain,theta", ROUND_TRIP_CASES,
                         ids=[f"{s}-{d}-{i}" for i, (s, d, _) in enumerate(ROUND_TRIP_CASES)])
def test_gate1_step_round_trip_volume_and_area(shape_name, domain, theta, tmp_path):
    from build123d import Solid

    from geomcap.cad import io

    shape = _build(shape_name, domain, theta)
    path = io.write_step(shape, tmp_path / f"{shape_name}_{domain}.step")
    back = io.read_step(path)

    v0, a0 = _volume(shape), _area(shape)
    v1, a1 = _volume(back), _area(back)
    rv, ra = _rel(v1, v0), _rel(a1, a0)
    text = path.read_text(encoding="utf-8", errors="replace")
    metre_units = "SI_UNIT($,.METRE.)" in text
    ok = (rv <= REL_ROUND_TRIP and ra <= REL_ROUND_TRIP and isinstance(back, Solid)
          and _is_valid(back) and metre_units)
    case = ROUND_TRIP_CASES.index((shape_name, domain, theta))
    _write_log(f"test_gate1_step_round_trip_volume_and_area__{shape_name}_{domain}_{case}", {
        "gate": "STEP round trip: volume and area agree to relative 1e-6",
        "shape": shape_name, "domain": domain, "theta": list(theta), "w": DEFAULT_W,
        "volume_before": v0, "volume_after": v1, "rel_err_volume": rv,
        "area_before": a0, "area_after": a1, "rel_err_area": ra,
        "tolerance": REL_ROUND_TRIP, "read_back_type": type(back).__name__,
        "read_back_valid": _is_valid(back), "step_length_unit_metre": metre_units,
        "gprop_eps": GPROP_EPS, "pass": bool(ok),
    })
    assert isinstance(back, Solid)
    assert _is_valid(back)
    assert metre_units, "STEP file must declare metre length units"
    assert rv <= REL_ROUND_TRIP, f"volume rel err {rv:.3e} > {REL_ROUND_TRIP}"
    assert ra <= REL_ROUND_TRIP, f"area rel err {ra:.3e} > {REL_ROUND_TRIP}"


# --- gate 2: CylinderChannel fluid volume -------------------------------------------------------
def test_gate2_cylinder_channel_fluid_volume_5_thetas():
    from build123d import Solid

    from geomcap.cad import build

    space = CylinderChannel().space
    rows, ok_all = [], True
    for theta in CYL_THETAS:
        assert bool(space.in_bounds(np.asarray(theta))), theta
        fluid = build.cylinder_channel_fluid(np.asarray(theta), DEFAULT_W)
        r = theta[2]
        exact = (CHANNEL_L * CHANNEL_H - math.pi * r**2) * DEFAULT_W
        v = _volume(fluid)
        rel = _rel(v, exact)
        one = isinstance(fluid, Solid) and _n_solids(fluid) == 1
        valid, closed = _is_valid(fluid), _is_closed_solid(fluid)
        ok = rel <= REL_FLUID_VOLUME and one and valid and closed
        ok_all &= ok
        rows.append({"theta": list(theta), "volume": v, "exact": exact, "rel_err": rel,
                     "one_solid": one, "valid": valid, "closed": closed, "pass": bool(ok)})
    _write_log("test_gate2_cylinder_channel_fluid_volume_5_thetas", {
        "gate": "CylinderChannel fluid volume = (2.2*0.41 - pi r^2) w, relative 1e-6, 5 thetas",
        "w": DEFAULT_W, "tolerance": REL_FLUID_VOLUME, "gprop_eps": GPROP_EPS,
        "max_rel_err": max(r["rel_err"] for r in rows), "cases": rows, "pass": bool(ok_all),
    })
    for row in rows:
        assert row["one_solid"] and row["valid"] and row["closed"], row
        assert row["rel_err"] <= REL_FLUID_VOLUME, row


# --- gate 3: Naca4 area vs JAX polygon area ----------------------------------------------------
def test_gate3_naca4_area_matches_jax_polygon_area():
    from geomcap.cad import build

    rows, ok_all = [], True
    for n in NACA_NS:
        for theta in NACA_THETAS:
            pts = naca4_points(np.asarray(theta), n)
            a_jax = float(polygon_area(pts))
            solid = build.naca4_solid(np.asarray(theta), DEFAULT_W, n)
            back = [f for f in _faces(solid) if _face_on_plane_z(f, 0.0)]
            assert len(back) == 1, f"expected one back face, got {len(back)}"
            a_face = _area(back[0])
            a_vol = _volume(solid) / DEFAULT_W
            r_face, r_vol = _rel(a_face, a_jax), _rel(a_vol, a_jax)
            valid, closed = _is_valid(solid), _is_closed_solid(solid)
            ok = r_face <= REL_NACA_AREA and r_vol <= REL_NACA_AREA and valid and closed
            ok_all &= ok
            rows.append({"theta": list(theta), "n": n, "area_jax_polygon": a_jax,
                         "area_brep_back_face": a_face, "area_brep_volume_over_w": a_vol,
                         "rel_err_face": r_face, "rel_err_volume": r_vol,
                         "valid": valid, "closed": closed, "pass": bool(ok)})
    _write_log("test_gate3_naca4_area_matches_jax_polygon_area", {
        "gate": "Naca4 area = JAX polygon area of the same points, relative 1e-4",
        "cross_section": "polyline through naca4_points (straight edges), docs/decisions/L1.md",
        "w": DEFAULT_W, "tolerance": REL_NACA_AREA, "gprop_eps": GPROP_EPS,
        "max_rel_err": max(max(r["rel_err_face"], r["rel_err_volume"]) for r in rows),
        "cases": rows, "pass": bool(ok_all),
    })
    for row in rows:
        assert row["valid"] and row["closed"], row
        assert row["rel_err_face"] <= REL_NACA_AREA, row
        assert row["rel_err_volume"] <= REL_NACA_AREA, row


def _face_on_plane_z(face, z: float, tol: float = 1e-9) -> bool:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(face, box)
    zmin, zmax = box.CornerMin().Z(), box.CornerMax().Z()
    return abs(zmin - z) <= 1e-6 + tol and abs(zmax - z) <= 1e-6 + tol


# --- gate 4: heal an unsewn shell ---------------------------------------------------------------
BOX = (0.3, 0.2, 0.1)


def _unsewn_box_faces():
    """The 6 faces of a box, each deep-copied so that NO edge or vertex is shared."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopoDS import TopoDS

    box = BRepPrimAPI_MakeBox(*BOX).Shape()
    return [TopoDS.Face(BRepBuilderAPI_Copy(f, True, False).Shape()) for f in _faces(box)]


def _unsewn(kind: str, tmp_path):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shell

    from geomcap.cad import io

    faces = _unsewn_box_faces()
    b = BRep_Builder()
    if kind == "shell_in_memory":
        sh = TopoDS_Shell()
        b.MakeShell(sh)
        for f in faces:
            b.Add(sh, f)
        return sh
    comp = TopoDS_Compound()
    b.MakeCompound(comp)
    for f in faces:
        b.Add(comp, f)
    if kind == "faces_in_memory":
        return comp
    # "faces_via_step": write the loose faces to STEP and import them back
    return io.read_step(io.write_step(comp, tmp_path / "unsewn_box_faces.step"))


@pytest.mark.parametrize("kind", ["shell_in_memory", "faces_in_memory", "faces_via_step"])
def test_gate4_heal_unsewn_shell_gives_valid_closed_solid(kind, tmp_path):
    from build123d import Solid

    from geomcap.cad.heal import HealReport, count_free_edges, heal

    shape = _unsewn(kind, tmp_path)
    free_in = count_free_edges(_topods(shape))
    healed, report = heal(shape, tol=1e-6)
    exact = BOX[0] * BOX[1] * BOX[2]
    v = _volume(healed)
    valid, closed = _is_valid(healed), _is_closed_solid(healed)
    ok = (free_in > 0 and isinstance(healed, Solid) and valid and closed and v > 0
          and _rel(v, exact) <= 1e-9 and isinstance(report, HealReport)
          and not report.is_empty() and report.is_valid and report.is_closed
          and report.n_solids == 1 and report.n_free_edges_after == 0)
    _write_log(f"test_gate4_heal_unsewn_shell_gives_valid_closed_solid__{kind}", {
        "gate": "unsewn shell through heal.py -> valid closed solid + non-empty report",
        "input": kind, "input_free_edges": free_in, "healed_type": type(healed).__name__,
        "brepcheck_valid": valid, "closed": closed, "volume": v, "volume_exact": exact,
        "rel_err_volume": _rel(v, exact), "report": dataclasses.asdict(report),
        "report_is_empty": report.is_empty(), "pass": bool(ok),
    })
    assert free_in > 0, "input must really be unsewn"
    assert isinstance(healed, Solid)
    assert valid, "BRepCheck_Analyzer reports the healed solid invalid"
    assert closed
    assert v > 0
    assert _rel(v, exact) <= 1e-9
    assert not report.is_empty()
    assert report.messages
    assert report.is_valid and report.is_closed
    assert report.n_solids == 1
    assert report.n_free_edges_before == free_in
    assert report.n_free_edges_after == 0
    assert report.n_faces_fixed > 0


# --- supporting tests (not gate bullets) -----------------------------------------------------
def _face_sample_points(face) -> np.ndarray:
    """Every vertex of the face plus the point at its mid-parameter (CONTRACT §4)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    pts = []
    exp = TopExp_Explorer(face, TopAbs_VERTEX)
    while exp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex(exp.Current()))
        pts.append((p.X(), p.Y(), p.Z()))
        exp.Next()
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    p = BRep_Tool.Surface_s(face).Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    pts.append((p.X(), p.Y(), p.Z()))
    return np.asarray(pts)


@pytest.mark.parametrize("geom,domain", [
    (CylinderChannel(), "fluid"), (CylinderChannel(), "solid"),
    (CylinderChannel(theta=np.array([0.25, 0.15, 0.045])), "fluid"),
    (Naca4(), "solid"), (Naca4(theta=np.array([0.02, 0.4, 0.12, 0.2])), "solid"),
], ids=["cyl-fluid", "cyl-solid", "cyl-fluid-offnominal", "naca-solid", "naca-solid-alpha"])
def test_faces_classified_by_patch_rules(geom, domain):
    from geomcap.core import classify_face

    shape = geom.brep() if domain == "solid" else geom.fluid_brep()
    rules = geom.patch_rules(domain)
    names = [classify_face(_face_sample_points(f), rules) for f in _faces(shape)]
    assert None not in names, names
    expected = ({"back", "front", "inlet", "outlet", "walls", "body"} if domain == "fluid"
                else {"back", "front", "body"})
    assert set(names) == expected
    assert names.count("back") == 1 and names.count("front") == 1
    if domain == "fluid":
        assert names.count("inlet") == 1 and names.count("outlet") == 1
        assert names.count("walls") == 2


def test_brep_round_trip_and_geometry_exports(tmp_path):
    from build123d import Solid

    from geomcap.cad import io

    for geom, domain in [(CylinderChannel(), "fluid"), (Naca4(), "solid")]:
        shape = geom.brep() if domain == "solid" else geom.fluid_brep()
        back = io.read_brep(io.write_brep(shape, tmp_path / "sub" / f"{geom.name}.brep"))
        assert isinstance(back, Solid)
        assert _rel(_volume(back), _volume(shape)) <= 1e-12
        step = geom.to_step(tmp_path / f"{geom.name}.step", domain=domain)
        assert _rel(_volume(io.read_step(step)), _volume(shape)) <= REL_ROUND_TRIP
        # raw TopoDS_Shape input is accepted too
        io.write_step(shape.wrapped, tmp_path / f"{geom.name}_raw.step")


@pytest.mark.parametrize("binary", [True, False])
def test_stl_is_watertight_with_close_volume(binary, tmp_path):
    import trimesh

    geom = CylinderChannel()
    fluid = geom.fluid_brep()
    path = geom.to_stl(tmp_path / "fluid.stl", 1e-4, domain="fluid") if binary else None
    if not binary:
        from geomcap.cad import io

        path = io.write_stl(fluid, tmp_path / "fluid_ascii.stl", 1e-4, binary=False)
        assert path.read_bytes()[:5].lower() == b"solid"
    mesh = trimesh.load(path, force="mesh")
    assert mesh.is_watertight
    # tessellating the cylinder with chords removes at most ~pi r^2 w * (h/r) of area
    assert _rel(float(mesh.volume), _volume(fluid)) <= 1e-4


def test_iges_import_heals_to_solid(tmp_path):
    from OCP.IGESControl import IGESControl_Writer

    from geomcap.cad import io
    from geomcap.cad.heal import heal

    solid = CylinderChannel().brep()
    path = tmp_path / "cyl.igs"
    w = IGESControl_Writer("M", 1)  # BRep mode
    assert w.AddShape(solid.wrapped)
    w.ComputeModel()
    assert w.Write(str(path))
    back = io.read_iges(path)
    healed, report = heal(back)
    assert report.n_solids == 1 and report.is_valid and report.is_closed
    assert _rel(_volume(healed), _volume(solid)) <= 1e-6


def test_heal_leaves_valid_solid_valid():
    from geomcap.cad.heal import heal

    fluid = CylinderChannel().fluid_brep()
    healed, report = heal(fluid)
    assert report.n_free_edges_before == 0 and report.n_free_edges_after == 0
    assert report.is_valid and report.is_closed and report.n_solids == 1
    assert _rel(_volume(healed), _volume(fluid)) <= 1e-12


def test_readers_and_builders_reject_bad_input(tmp_path):
    from geomcap.cad import build, io

    with pytest.raises(FileNotFoundError):
        io.read_step(tmp_path / "missing.step")
    with pytest.raises(ValueError):
        build.cylinder_channel_fluid(np.array([0.02, 0.2, 0.05]), DEFAULT_W)  # pokes out
    with pytest.raises(ValueError):
        build.cylinder_channel_solid(np.array([0.2, 0.2]), DEFAULT_W)
    with pytest.raises(ValueError):
        build.naca4_solid(np.array([0.02, 0.4, 0.12, 0.0]), 0.0, 200)
