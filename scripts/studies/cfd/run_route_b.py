"""Study 3: solve the Route B NACA 2412 snappyHexMesh case (never solved in v0.1.0).

    uv run python scripts/studies/cfd/run_route_b.py [level ...]      # route_b.json

Flow set-up is the one ``write_case(route="B")`` writes (L4-005): U_inf = 1 m/s uniform
inlet, chord c = 1 m, nu = 1e-3 m^2/s (the same transportProperties as Route A), so
Re = U_inf c / nu = 1000; steady laminar simpleFoam, slip walls at y = +-4 c, p = 0 at the
outlet (x = 6 c), NACA 2412 at alpha = 0. Solver settings are the Route A defaults.
"""
from __future__ import annotations

import sys

from common import RESULTS, STUDY, load_valid, rel, solve, write_json

U_INF, CHORD, NU = 1.0, 1.0, 1e-3


def name(level: int) -> str:
    return f"routeB_L{level}"


def summary() -> dict:
    rows = []
    for k in (0, 1, 2):
        d = load_valid(RESULTS / f"{name(k)}.json")
        if d is None:
            continue
        rows.append({"level": k, "n_cells": d["n_cells"], "C_D": d["C_D"], "C_L": d["C_L"],
                     "iterations": d["iterations"], "converged": d["converged"],
                     "final_residuals": d["final_residuals"],
                     "cd_change_last_window": d["cd_change_last_window"],
                     "solver_execution_time_s": d["solver_execution_time_s"],
                     "checkmesh_failed": d["checkmesh"].get("check_mesh_failed"),
                     "source": rel(RESULTS / f"{name(k)}.json")})
    out = {"study": "Route B NACA 2412, alpha = 0, steady laminar",
           "U_inf": U_INF, "chord": CHORD, "nu": NU, "Re": U_INF * CHORD / NU,
           "coefficients": "forceCoeffs with magUInf 1, lRef 1, Aref = w (per unit span)",
           "reference_comparison": None, "levels": rows}
    write_json(STUDY / "route_b.json", out)
    return out


def wall_cp() -> dict:
    """C_p = p / (0.5 U_inf^2) on the airfoil faces at the last written time of each
    solved level (kinematic p, p = 0 at the outlet). ``body`` p is zeroGradient, so the
    face value is the owner-cell value (``foam_fields.read_patch_field``)."""
    import numpy as np
    from common import CASES

    from geomcap.discretize import foam_fields

    levels = []
    for k in (0, 1, 2):
        case = CASES / name(k)
        if load_valid(RESULTS / f"{name(k)}.json") is None:
            continue
        pts, faces, vals, tdir = foam_fields.read_patch_field(case, "body", "p")
        xc = np.array([pts[f].mean(axis=0) for f in faces])
        levels.append({"level": k, "time": tdir.name, "n_faces": int(len(vals)),
                       "x": xc[:, 0].tolist(), "y": xc[:, 1].tolist(),
                       "cp": (vals / (0.5 * U_INF**2)).tolist()})
    out = {"definition": "C_p = p / (0.5 U_inf^2), kinematic p (owner-cell value), "
                         "p = 0 at the outlet x = 6c", "levels": levels}
    write_json(STUDY / "route_b_cp.json", out)
    return out


if __name__ == "__main__":
    from geomcap.shapes import Naca4

    for k in (int(a) for a in sys.argv[1:]):
        solve(name(k), k, route="B", geometry=Naca4(), max_iter=16000)
    summary()
    wall_cp()
