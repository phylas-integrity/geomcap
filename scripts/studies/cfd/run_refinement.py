"""Study 1: Route A refinement study, levels 0..4 (resumable).

    uv run python scripts/studies/cfd/run_refinement.py solve 3      # one level
    uv run python scripts/studies/cfd/run_refinement.py summary      # refinement.json

Default solver settings (those of the v0.1.0 gates); only ``max_iter`` is raised for
levels 3 and 4, which the gate defaults do not cover.
"""
from __future__ import annotations

import sys

from common import REF_CD, REF_CL, RESULTS, STUDY, load_valid, rel, solve, triplet, write_json

MAX_ITER = {0: 4000, 1: 8000, 2: 16000, 3: 32000, 4: 64000}
N_CELLS = {0: 2240, 1: 8960, 2: 35840, 3: 143360, 4: 573440}


def name(level: int) -> str:
    return f"refine_L{level}"


def summary() -> dict:
    rows = []
    for k in range(5):
        d = load_valid(RESULTS / f"{name(k)}.json")
        if d is None:
            continue
        rows.append({"level": k, "n_cells": d["n_cells"], "C_D": d["C_D"], "C_L": d["C_L"],
                     "iterations": d["iterations"], "converged": d["converged"],
                     "solver_execution_time_s": d["solver_execution_time_s"],
                     "solve_wall_time_s": d["solve_wall_time_s"],
                     "total_wall_time_s": d["total_wall_time_s"],
                     "cd_change_last_window": d["cd_change_last_window"],
                     "final_residuals": d["final_residuals"],
                     "source": rel(RESULTS / f"{name(k)}.json")})
    trip_cd, trip_cl = [], []
    for i in range(len(rows) - 2):
        a, b, c = rows[i:i + 3]
        t = triplet(a["C_D"], b["C_D"], c["C_D"])
        t["levels"] = [a["level"], b["level"], c["level"]]
        if t["richardson"] is not None:
            t["richardson_minus_ref"] = t["richardson"] - REF_CD
        trip_cd.append(t)
        t = triplet(a["C_L"], b["C_L"], c["C_L"])
        t["levels"] = [a["level"], b["level"], c["level"]]
        trip_cl.append(t)
    out = {"study": "route A refinement, nominal theta (0.2, 0.2, 0.05)",
           "reference": {"C_D": REF_CD, "C_L": REF_CL,
                         "source": "Schaefer & Turek (1996), DFG benchmark 2D-1"},
           "gci_safety_factor": 1.25, "refinement_ratio": 2.0,
           "levels": rows, "triplets_C_D": trip_cd, "triplets_C_L": trip_cl}
    write_json(STUDY / "refinement.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        for k in (int(a) for a in sys.argv[2:]):
            solve(name(k), k, max_iter=MAX_ITER[k])
    summary()
