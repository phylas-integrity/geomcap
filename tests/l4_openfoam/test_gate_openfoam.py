"""L4 acceptance gate (SPEC Part A §5 L4), marker ``openfoam``.

Each test writes its measured numbers to ``runs/logs/l4/<test_name>.json``. Cases are kept
under ``runs/test/l4/gate/`` (written fresh every session). At most
``geomcap.parallel.max_workers()`` solves run at once (``GEOMCAP_MAX_WORKERS``, default 4,
divided over pytest-xdist workers; verifier N5.4).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from geomcap import parallel
from geomcap.core.types import log_dir, runs_dir
from geomcap.discretize import foam_blocks, foam_parse, openfoam
from geomcap.shapes import CylinderChannel, Naca4
from geomcap.shapes.cylinder_channel import CD_REF, CL_REF

pytestmark = pytest.mark.openfoam

GATE_ROOT = runs_dir() / "test" / "l4" / "gate"
NOMINAL = (0.2, 0.2, 0.05)


def _dump(name: str, payload: dict) -> Path:
    p = log_dir("l4") / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8",
                 newline="\n")
    return p


def _slim(res: dict) -> dict:
    keep = ("C_D", "C_L", "final_residuals", "iterations", "phase1_iterations", "converged",
            "residuals_ok", "cd_change_last_window", "wall_time_s", "solve_wall_time_s",
            "solver_execution_time_s", "n_cells", "flavour", "version", "backend", "level",
            "theta", "log_paths")
    return {k: res[k] for k in keep if k in res}


def _solve(geom, case_dir: Path, level: int, runner) -> dict:
    openfoam.write_case(geom, case_dir, level=level)
    return openfoam.run_case(case_dir, runner)


@pytest.fixture(scope="module")
def route_a_levels(openfoam_runner):
    """Nominal theta solved on levels 0, 1, 2 (concurrently, up to 3 at once).

    Every test that uses this fixture carries ``xdist_group("l4_route_a_levels")`` and
    ``--dist loadgroup`` is the default (pyproject.toml), so under ``pytest -n`` they run in
    one worker and the fixture solves the fixed ``routeA_L*`` directories once. Split over
    two workers, each built its own fixture and both solved the same directories at once,
    each run's ``docker cp`` replacing the other's case mid-solve (docs/decisions/hygiene.md
    H-003)."""
    g = CylinderChannel()
    with ThreadPoolExecutor(max_workers=min(3, parallel.max_workers())) as ex:
        futs = {lvl: ex.submit(_solve, g, GATE_ROOT / f"routeA_L{lvl}", lvl, openfoam_runner)
                for lvl in (0, 1, 2)}
        return {lvl: f.result() for lvl, f in futs.items()}


def test_checkmesh_clean_route_a_and_b(openfoam_runner):
    """Gate 1: checkMesh clean ("Mesh OK.", 0 failed checks) on all Route A levels and on
    Route B (Naca4, levels 0-2)."""
    rows = {}
    jobs = []
    for lvl in (0, 1, 2):
        jobs.append((f"A_L{lvl}", CylinderChannel(), "A", lvl))
    for lvl in (0, 1, 2):
        jobs.append((f"B_L{lvl}", Naca4(), "B", lvl))

    def work(job):
        name, g, route, lvl = job
        case = openfoam.write_case(g, GATE_ROOT / f"mesh_{name}", level=lvl, route=route)
        return name, openfoam.mesh_case(case, openfoam_runner)

    with ThreadPoolExecutor(max_workers=parallel.max_workers()) as ex:
        for name, m in ex.map(work, jobs):
            rows[name] = {k: m.get(k) for k in (
                "ok", "mesh_ok_line", "check_mesh_failed", "n_warnings", "n_cells",
                "max_non_orthogonality", "max_skewness", "max_aspect_ratio", "min_volume",
                "n_inlet_faces", "inlet_analytic_same_order", "inlet_analytic_max_dev_sorted",
                "wall_time_s", "log_paths")}
    passed = all(r["ok"] and r["mesh_ok_line"] and r["check_mesh_failed"] == 0
                 for r in rows.values())
    for lvl in (0, 1, 2):
        r = rows[f"A_L{lvl}"]
        passed = passed and r["n_cells"] == foam_blocks.n_cells(lvl)
        passed = passed and r["inlet_analytic_max_dev_sorted"] < 1e-12
    _dump("test_checkmesh_clean_route_a_and_b", {
        "gate": "checkMesh clean on all Route A levels and on Route B",
        "tolerance": "Mesh OK. and 0 failed checks", "passed": bool(passed), "meshes": rows,
        "flavour": openfoam_runner.flavour, "version": openfoam_runner.version})
    for name, r in rows.items():
        assert r["mesh_ok_line"], f"{name}: no 'Mesh OK.' line"
        assert r["check_mesh_failed"] == 0, f"{name}: {r['check_mesh_failed']} failed checks"
        assert r["ok"], name
    for lvl in (0, 1, 2):
        r = rows[f"A_L{lvl}"]
        assert r["n_cells"] == foam_blocks.n_cells(lvl)
        assert r["inlet_analytic_max_dev_sorted"] < 1e-12


def test_route_b_extruded_geometry(openfoam_runner):
    """Route B sanity: the extruded mesh spans z in [0, w] and its volume / w equals the
    domain area minus the aerofoil area (polygon of the same points) to 0.5%."""
    from geomcap.diff.sdf import polygon_area

    g = Naca4()
    case = openfoam.write_case(g, GATE_ROOT / "routeB_geom", level=1, route="B")
    m = openfoam.mesh_case(case, openfoam_runner)
    assert m["ok"]
    pts = foam_parse.read_points(case / "constant" / "polyMesh" / "points")
    vol = m["total_volume"]
    from geomcap.discretize import foam_snappy as fs

    dom = (fs.X_MAX - fs.X_MIN) * (fs.Y_MAX - fs.Y_MIN)
    a_foil = abs(float(polygon_area(np.asarray(g.points())[:, :2])))
    expected = dom - a_foil
    rel = abs(vol / g.w - expected) / a_foil
    payload = {"z_min": float(pts[:, 2].min()), "z_max": float(pts[:, 2].max()), "w": g.w,
               "area_from_mesh": vol / g.w, "area_expected": expected,
               "aerofoil_area": a_foil, "aerofoil_area_rel_error": rel, "n_cells": m["n_cells"],
               "tolerance_aerofoil_area_rel": 0.05}
    payload["passed"] = bool(abs(pts[:, 2].min()) < 1e-12 and abs(pts[:, 2].max() - g.w) < 1e-12
                             and rel < 0.05)
    _dump("test_route_b_extruded_geometry", payload)
    assert abs(pts[:, 2].min()) < 1e-12 and abs(pts[:, 2].max() - g.w) < 1e-12
    assert rel < 0.05


@pytest.mark.xdist_group("l4_route_a_levels")
def test_route_a_finest_cd_cl(route_a_levels):
    """Gate 2: finest level C_D within 1% of 5.5795 and |C_L - 0.0106| < 0.002."""
    r = route_a_levels[2]
    cd_rel = abs(r["C_D"] - CD_REF) / CD_REF
    cl_abs = abs(r["C_L"] - CL_REF)
    passed = r["converged"] and cd_rel < 0.01 and cl_abs < 0.002
    _dump("test_route_a_finest_cd_cl", {
        "C_D": r["C_D"], "C_D_ref": CD_REF, "C_D_rel_error": cd_rel, "C_D_tol_rel": 0.01,
        "C_D_abs_error": abs(r["C_D"] - CD_REF),
        "C_L": r["C_L"], "C_L_ref": CL_REF, "C_L_abs_error": cl_abs, "C_L_tol_abs": 0.002,
        "passed": bool(passed), "result": _slim(r)})
    assert r["converged"], r
    assert cd_rel < 0.01
    assert cl_abs < 0.002


@pytest.mark.xdist_group("l4_route_a_levels")
def test_route_a_monotone_convergence(route_a_levels):
    """Gate 3: C_D converges monotonically over levels 0, 1, 2 (refinement ratio 2);
    report the Richardson-extrapolated value and the observed order."""
    f = [route_a_levels[k]["C_D"] for k in (0, 1, 2)]
    d01, d12 = f[0] - f[1], f[1] - f[2]
    monotone = d01 != 0 and d12 != 0 and np.sign(d01) == np.sign(d12) and abs(d12) < abs(d01)
    ratio = 2.0
    p = math.log(abs(d01 / d12)) / math.log(ratio) if monotone else float("nan")
    f_ext = f[2] + (f[2] - f[1]) / (ratio**p - 1.0) if monotone else float("nan")
    cl = [route_a_levels[k]["C_L"] for k in (0, 1, 2)]
    _dump("test_route_a_monotone_convergence", {
        "levels": [0, 1, 2],
        "n_cells": [route_a_levels[k]["n_cells"] for k in (0, 1, 2)],
        "C_D": f, "C_L": cl, "differences": [d01, d12], "refinement_ratio": ratio,
        "observed_order": p, "C_D_richardson": f_ext,
        "C_D_richardson_rel_error_vs_ref": abs(f_ext - CD_REF) / CD_REF if monotone else None,
        "wall_time_s": [route_a_levels[k]["wall_time_s"] for k in (0, 1, 2)],
        "solver_execution_time_s": [route_a_levels[k]["solver_execution_time_s"]
                                    for k in (0, 1, 2)],
        "iterations": [route_a_levels[k]["iterations"] for k in (0, 1, 2)],
        "converged": [route_a_levels[k]["converged"] for k in (0, 1, 2)],
        "tolerance": "same sign of successive differences, shrinking magnitude",
        "passed": bool(monotone and all(route_a_levels[k]["converged"] for k in (0, 1, 2))),
    })
    assert all(route_a_levels[k]["converged"] for k in (0, 1, 2))
    assert monotone, f


@pytest.mark.xdist_group("l4_route_a_levels")
def test_force_coeffs_definition_matches_raw_forces(route_a_levels):
    """C_D, C_L from forceCoeffs equal 2 F / (rho 0.2^2 0.1) per unit depth computed from the
    raw ``forces`` output of the same run (finest level)."""
    case = GATE_ROOT / "routeA_L2"
    c = foam_parse.read_force_coeffs(case)
    f = foam_parse.read_forces(case)
    w = CylinderChannel().w
    cd_raw = 2.0 * (f["total_x"][-1] / w) / (1.0 * 0.2**2 * 0.1)
    cl_raw = 2.0 * (f["total_y"][-1] / w) / (1.0 * 0.2**2 * 0.1)
    rel_d = abs(c["Cd"][-1] - cd_raw) / abs(cd_raw)
    rel_l = abs(c["Cl"][-1] - cl_raw) / abs(cl_raw)
    _dump("test_force_coeffs_definition_matches_raw_forces", {
        "Cd_forceCoeffs": c["Cd"][-1], "Cd_from_forces": cd_raw, "rel_diff_Cd": rel_d,
        "Cl_forceCoeffs": c["Cl"][-1], "Cl_from_forces": cl_raw, "rel_diff_Cl": rel_l,
        "F_x_N": f["total_x"][-1], "F_y_N": f["total_y"][-1], "w": w,
        "F_x_pressure_N": f["pressure_x"][-1], "F_x_viscous_N": f["viscous_x"][-1],
        "tolerance_rel": 1e-8, "passed": bool(rel_d < 1e-8 and rel_l < 1e-8)})
    assert rel_d < 1e-8 and rel_l < 1e-8


def test_cd_smoothness_in_radius(openfoam_runner):
    """Gate 4: C_D at 9 equally spaced r in 0.05 +/- 0.001 on the middle level; quadratic fit
    residual (max |residual|) at least 20x smaller than the total variation of C_D."""
    radii = np.linspace(0.049, 0.051, 9)
    g = CylinderChannel()

    def work(i_r):
        i, r = i_r
        geom = g.with_theta(np.array([NOMINAL[0], NOMINAL[1], r]))
        return _solve(geom, GATE_ROOT / f"smooth_r{i}", 1, openfoam_runner)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel.max_workers()) as ex:
        results = list(ex.map(work, enumerate(radii)))
    wall = time.perf_counter() - t0
    cd = np.array([r["C_D"] for r in results])
    coef = np.polyfit(radii, cd, 2)
    resid = cd - np.polyval(coef, radii)
    max_res = float(np.abs(resid).max())
    rms_res = float(np.sqrt(np.mean(resid**2)))
    tv = float(np.abs(np.diff(cd)).sum())
    lin = np.polyfit(radii, cd, 1)
    passed = all(r["converged"] for r in results) and 20.0 * max_res <= tv
    _dump("test_cd_smoothness_in_radius", {
        "level": 1, "n_cells": results[0]["n_cells"], "cx": NOMINAL[0], "cy": NOMINAL[1],
        "pairs_r_CD": [[float(r), float(c)] for r, c in zip(radii, cd, strict=True)],
        "C_L": [r["C_L"] for r in results],
        "quadratic_coefficients": coef.tolist(), "dCD_dr_at_0p05": float(
            2 * coef[0] * 0.05 + coef[1]), "linear_slope": float(lin[0]),
        "residuals": resid.tolist(), "max_abs_residual": max_res, "rms_residual": rms_res,
        "total_variation": tv, "ratio_tv_over_max_residual": tv / max_res if max_res else None,
        "required_ratio": 20.0, "converged": [r["converged"] for r in results],
        "cd_change_last_window": [r["cd_change_last_window"] for r in results],
        "wall_time_s_total": wall, "max_parallel": parallel.max_workers(), "passed": bool(passed)})
    assert all(r["converged"] for r in results)
    assert 20.0 * max_res <= tv, (max_res, tv)


def test_runner_survives_container_restart(openfoam_runner, tmp_path):
    """The runner re-starts a stopped container and re-creates /cases (no cached remote
    state). Uses a throwaway container so the shared one is not disturbed."""
    import subprocess

    from geomcap.discretize.foam_runner import DockerRunner

    if openfoam_runner.name != "docker":
        pytest.skip("docker-specific")
    name = "geomcap-foam-l4restart"
    r = DockerRunner(name, openfoam_runner.image, openfoam_runner.flavour,
                     openfoam_runner.version)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    events = []
    try:
        case = openfoam.write_case(CylinderChannel(), tmp_path / "c", level=0)
        m1 = openfoam.mesh_case(case, r)                 # container absent -> created
        events.append(("created", m1["ok"]))
        subprocess.run(["docker", "stop", "-t", "1", name], capture_output=True, check=True)
        m2 = openfoam.mesh_case(case, r)                 # stopped -> restarted
        events.append(("after_stop", m2["ok"]))
        subprocess.run(["docker", "restart", "-t", "1", name], capture_output=True,
                       check=True)
        subprocess.run(["docker", "exec", name, "rm", "-rf", "/cases"], capture_output=True,
                       check=True)
        m3 = openfoam.mesh_case(case, r)                 # /cases wiped -> recreated
        events.append(("after_wipe", m3["ok"]))
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    _dump("test_runner_survives_container_restart", {"events": events,
          "passed": all(ok for _, ok in events)})
    assert all(ok for _, ok in events), events
