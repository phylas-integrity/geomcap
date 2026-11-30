"""L4 static (solver-free) tests: case writer, block topology, parsers, runner probe.

These run in CI without OpenFOAM (no ``openfoam`` marker).
"""

from __future__ import annotations

import itertools
import re
import time
from pathlib import Path

import numpy as np
import pytest

from geomcap.core.types import PATCH_NAMES
from geomcap.discretize import foam_blocks, foam_parse, foam_runner, openfoam
from geomcap.shapes import CylinderChannel
from geomcap.shapes.cylinder_channel import CHANNEL_H, SPACE, inlet_velocity

PATCH_TYPES = {"inlet": "patch", "outlet": "patch", "walls": "wall", "body": "wall",
               "front": "empty", "back": "empty"}
CASE_FILES = ("system/blockMeshDict", "system/controlDict", "system/fvSchemes",
              "system/fvSolution", "constant/transportProperties",
              "constant/turbulenceProperties", "0/U", "0/p")


def _bound_corners():
    lo, hi = (np.asarray(b) for b in SPACE.bounds())
    return [np.array(c) for c in itertools.product(*zip(lo, hi, strict=True))]


THETAS = [np.asarray(SPACE.nominal())] + _bound_corners()


def _foam(path):
    from foamlib import FoamFile

    return FoamFile(path)


@pytest.fixture(scope="module")
def nominal_cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("l4_static")
    g = CylinderChannel()
    return {lvl: openfoam.write_case(g, root / f"L{lvl}", level=lvl) for lvl in (0, 1, 2)}


@pytest.mark.parametrize("level", [0, 1, 2])
def test_case_files_parse_with_foamlib(nominal_cases, level):
    case = nominal_cases[level]
    for rel in CASE_FILES:
        f = _foam(case / rel)
        d = f.as_dict()
        assert len(d) > 0, rel
        assert f.object_ == Path(rel).name, rel
    assert (case / "Allmesh").exists() and (case / "Allsolve").exists()


@pytest.mark.parametrize("level", [0, 1, 2])
def test_all_text_files_have_lf_endings(nominal_cases, level):
    case = nominal_cases[level]
    files = [p for p in case.rglob("*") if p.is_file()]
    assert len(files) >= len(CASE_FILES) + 2
    for p in files:
        assert b"\r" not in p.read_bytes(), f"CR found in {p}"


@pytest.mark.parametrize("level", [0, 1, 2])
def test_patch_names_and_types(nominal_cases, level):
    case = nominal_cases[level]
    bmd = _foam(case / "system" / "blockMeshDict")
    boundary = bmd["boundary"]
    names = {name: spec["type"] for name, spec in boundary}
    assert names == PATCH_TYPES
    for field in ("U", "p"):
        bf = _foam(case / "0" / field)["boundaryField"]
        assert set(bf.keys()) == set(PATCH_NAMES)
        assert bf["front"]["type"] == "empty" and bf["back"]["type"] == "empty"
    u = _foam(case / "0" / "U")["boundaryField"]
    assert u["walls"]["type"] == "noSlip" and u["body"]["type"] == "noSlip"
    p = _foam(case / "0" / "p")["boundaryField"]
    assert p["outlet"]["type"] == "fixedValue" and float(p["outlet"]["value"]) == 0.0


@pytest.mark.parametrize("level", [0, 1, 2])
def test_inlet_is_nonuniform_list_of_parabola(nominal_cases, level):
    case = nominal_cases[level]
    text = (case / "0" / "U").read_text(encoding="utf-8")
    n = foam_blocks.level_spec(level).n_c
    assert f"nonuniform List<vector> {n}(" in text.replace("\n", " ")
    val = np.asarray(_foam(case / "0" / "U")["boundaryField"]["inlet"]["value"])
    y = foam_blocks.inlet_face_centres_y(level)
    assert val.shape == (n, 3)
    np.testing.assert_allclose(val[:, 0], inlet_velocity(y), rtol=0, atol=1e-14)
    assert np.all(val[:, 1:] == 0.0)
    # mean of the profile over uniform faces approaches U_mean = 0.2
    assert abs(val[:, 0].mean() - 0.2) < 0.3 / n


def test_force_coeffs_entries(nominal_cases):
    cd = _foam(nominal_cases[1] / "system" / "controlDict")
    fc = cd["functions"]["forceCoeffs"]
    w = CylinderChannel().w
    assert fc["type"] == "forceCoeffs"
    assert float(fc["magUInf"]) == 0.2
    assert float(fc["lRef"]) == 0.1
    assert float(fc["Aref"]) == pytest.approx(0.1 * w, rel=1e-15)
    assert list(fc["patches"]) == ["body"]
    assert list(np.asarray(fc["dragDir"], float)) == [1.0, 0.0, 0.0]
    assert list(np.asarray(fc["liftDir"], float)) == [0.0, 1.0, 0.0]
    assert float(fc["rhoInf"]) == 1.0
    assert cd["application"] == "simpleFoam"
    turb = _foam(nominal_cases[1] / "constant" / "turbulenceProperties")
    assert turb["simulationType"] == "laminar"
    assert float(_foam(nominal_cases[1] / "constant" / "transportProperties")["nu"].value) == 1e-3


def test_block_topology_identical_across_theta(tmp_path):
    """Same block list, arcs, cell counts, gradings and patches for every theta (nominal and
    all 8 corners of the parameter box), checked both on the numpy description and on the
    written blockMeshDict (everything except vertex coordinates)."""
    for level in (0, 1, 2):
        sigs = {foam_blocks.topology_signature(foam_blocks.route_a_blocks(t, level))
                for t in THETAS}
        assert len(sigs) == 1
    g0 = CylinderChannel()
    ref = None
    for i, t in enumerate(THETAS):
        case = openfoam.write_case(g0.with_theta(t), tmp_path / f"t{i}", level=1)
        bmd = _foam(case / "system" / "blockMeshDict")
        n_vert = len(bmd["vertices"])
        blocks = bmd["blocks"]
        # foamlib reads "arc 2 3 (x y z)" as a counted list "3(...)", so edges are
        # compared from the text: (kind, start vertex, end vertex)
        edges = re.findall(r"^\s*(arc|spline|polyLine)\s+(\d+)\s+(\d+)",
                           (case / "system" / "blockMeshDict").read_text(), re.M)
        assert len(edges) == 8
        boundary = [(name, spec["type"], [list(f) for f in spec["faces"]])
                    for name, spec in bmd["boundary"]]
        sig = (n_vert, repr(blocks), repr(edges), repr(boundary))
        if ref is None:
            ref = sig
        assert sig == ref, f"topology differs for theta={t}"


@pytest.mark.parametrize("level", [0, 1, 2])
def test_blocks_valid_over_parameter_box(level):
    """Every block quad is CCW (positive area) and convex for all bound corners, and
    arc midpoints lie on the circle."""
    for t in THETAS:
        cx, cy, r = t
        for b in foam_blocks.route_a_blocks(t, level):
            q = b.corners
            area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
            assert area > 0, (b.name, t)
            for k in range(4):
                a, bb, c = q[k], q[(k + 1) % 4], q[(k + 2) % 4]
                cross = (bb - a)[0] * (c - bb)[1] - (bb - a)[1] * (c - bb)[0]
                assert cross > 0, (b.name, k, t)
            for m in b.arc_mid:
                if m is not None:
                    assert abs(np.hypot(m[0] - cx, m[1] - cy) - r) < 1e-12


def test_cell_counts_double_per_level():
    n = [foam_blocks.n_cells(k) for k in (0, 1, 2)]
    assert n == [2240, 8960, 35840]
    assert n[1] == 4 * n[0] and n[2] == 4 * n[1]


def test_vertices_move_smoothly_with_theta():
    """Vertex positions are a smooth function of theta: second differences ~ h^2."""
    t0 = np.asarray(SPACE.nominal())
    for j in range(3):
        for h in (1e-4, 1e-5):
            e = np.zeros(3)
            e[j] = h
            c = [np.concatenate([b.corners.ravel() for b in foam_blocks.route_a_blocks(t, 1)])
                 for t in (t0 - e, t0, t0 + e)]
            d2 = np.abs(c[0] - 2 * c[1] + c[2]).max()
            assert d2 < 50 * h**2


def test_write_case_refuses_foreign_dir(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        openfoam.write_case(CylinderChannel(), d)


def test_to_openfoam_delegates(tmp_path):
    p = CylinderChannel().to_openfoam(tmp_path / "c", level=0)
    assert (p / "system" / "blockMeshDict").exists()


# --- parsers --------------------------------------------------------------------------
CHECKMESH_OK = """    cells:            8960
    Max aspect ratio = 4.4 OK.
    Mesh non-orthogonality Max: 45.2872 average: 16.1351
    Max skewness = 0.971207 OK.
    Min volume = 1.20359976566e-07. Max volume = 1e-06.  Total volume = 0.0089.  Cell volumes OK.

Mesh OK.

End
"""
CHECKMESH_BAD = """    cells:            10
 ***Number of non-orthogonality errors: 3.
  ***Error in face pyramids: 2 faces are incorrectly oriented.

Failed 2 mesh checks.

End
"""


def test_parse_check_mesh():
    ok = foam_parse.parse_check_mesh(CHECKMESH_OK)
    assert ok["ok"] and ok["check_mesh_failed"] == 0 and ok["n_cells"] == 8960
    assert ok["min_volume"] == pytest.approx(1.20359976566e-07)
    bad = foam_parse.parse_check_mesh(CHECKMESH_BAD)
    assert not bad["ok"] and bad["check_mesh_failed"] == 2 and bad["n_warnings"] == 2


def test_parse_solver_log():
    text = "".join(
        f"Time = {i}\n\nsmoothSolver:  Solving for Ux, Initial residual = {10.0**-i}, "
        f"Final residual = 1e-9, No Iterations 2\n"
        f"GAMG:  Solving for p, Initial residual = {2 * 10.0**-i}, Final residual = 1e-9, "
        f"No Iterations 3\nGAMG:  Solving for p, Initial residual = 0.5, Final residual = "
        f"1e-9, No Iterations 3\n\nExecutionTime = 1 s\n" for i in range(1, 5))
    text += "\nSIMPLE solution converged in 4 iterations\n\nEnd\n"
    r = foam_parse.parse_solver_log(text)
    assert r["iterations"] == 4
    assert r["final_residuals"]["Ux"] == pytest.approx(1e-4)
    assert r["final_residuals"]["p"] == pytest.approx(2e-4)   # first p solve per iteration
    assert r["residual_control_converged"] and r["ended"]


def test_convergence_criterion():
    flat = np.full(400, 5.58)
    assert openfoam.convergence(flat, {"Ux": 1e-7, "p": 1e-7})["converged"]
    drift = 5.58 + np.linspace(0, 2e-6, 400)
    c = openfoam.convergence(drift, {"Ux": 1e-7, "p": 1e-7})
    assert not c["converged"] and c["cd_change_last_window"] == pytest.approx(1e-6, rel=0.02)
    assert not openfoam.convergence(flat, {"Ux": 2e-6, "p": 1e-7})["converged"]
    assert not openfoam.convergence(flat[:150], {"Ux": 1e-7})["converged"]


def test_read_dat_series_concatenates_restarts(tmp_path):
    for start, rows in (("0", [(1, 5.0), (2, 5.1), (3, 5.2)]), ("3", [(3, 5.25), (4, 5.3)])):
        d = tmp_path / "postProcessing" / "forceCoeffs" / start
        d.mkdir(parents=True)
        body = "# Time Cd Cl\n" + "".join(f"{t} {cd} 0.01\n" for t, cd in rows)
        (d / "coefficient.dat").write_text(body)
    c = foam_parse.read_force_coeffs(tmp_path)
    assert list(c["Time"]) == [1, 2, 3, 4]
    assert list(c["Cd"]) == [5.0, 5.1, 5.25, 5.3]


def test_face_centre_matches_rectangle():
    pts = np.array([[0, 0, 0], [0, 0.1, 0], [0, 0.1, 0.01], [0, 0, 0.01]], float)
    np.testing.assert_allclose(foam_parse.face_centre(pts), [0, 0.05, 0.005])


# --- runner probe -----------------------------------------------------------------------
def test_flavour_from_version():
    assert foam_runner.flavour_from_version("v2512") == "openfoam.com"
    assert foam_runner.flavour_from_version("12") == "openfoam.org"
    assert foam_runner.flavour_from_version("") == "unknown"


def test_case_id_unique_and_safe(tmp_path):
    a = foam_runner.case_id(tmp_path / "a b")
    b = foam_runner.case_id(tmp_path / "a_b")
    assert a != b and " " not in a and "/" not in a


def test_get_runner_none_backend_is_fast(monkeypatch):
    monkeypatch.setenv("GEOMCAP_FOAM_BACKEND", "none")
    foam_runner.get_runner.cache_clear()
    try:
        t0 = time.perf_counter()
        assert foam_runner.get_runner() is None
        assert time.perf_counter() - t0 < 1.0
        assert "GEOMCAP_FOAM_BACKEND=none" in foam_runner.probe_log()
    finally:
        foam_runner.get_runner.cache_clear()


def test_inlet_analytic_centres_cover_inlet():
    for lvl in (0, 1, 2):
        y = foam_blocks.inlet_face_centres_y(lvl)
        n = len(y)
        assert y.max() < CHANNEL_H and y.min() > 0
        np.testing.assert_allclose(np.sort(y), (np.arange(n) + 0.5) * CHANNEL_H / n)


def test_module_paths():
    assert Path(openfoam.__file__).name == "openfoam.py"


def test_solve_script_extends_until_window_met(nominal_cases):
    """Allsolve: phase 1 to residualControl, then chunks of 200 iterations without
    residualControl until the C_D window criterion (1e-6) holds, capped."""
    text = (nominal_cases[1] / "Allsolve").read_text()
    assert "SIMPLE/residualControl -remove" in text
    assert "for chunk in $(seq 1 20)" in text
    assert "tail -n 201" in text and "x < 1e-06" in text
    assert "N + 200" in text
    fvs = _foam(nominal_cases[1] / "system" / "fvSolution")
    assert float(fvs["SIMPLE"]["residualControl"]["p"]) == 1e-8
    assert int(fvs["SIMPLE"]["nNonOrthogonalCorrectors"]) == 2
