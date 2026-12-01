"""Study 2: why is the observed order of C_D only ~0.6? Experiments at levels 0-2.

    uv run python scripts/studies/cfd/run_diagnosis.py solve [variant ...]
    uv run python scripts/studies/cfd/run_diagnosis.py summary     # diagnosis.json

Hypotheses and the experiment for each (all at the nominal theta):

(a) grading / O-grid layout
    a0  static check: every block's cell counts double from level to level
        (parsed from the written blockMeshDicts, levels 0-4), with expansions unchanged.
    uni family, levels 0-2: uniform cells in every block (g_r = g_d = 1).
    dir_* at level 1: double one direction only (n_r, n_c or n_d) to split the
        level-1 -> level-2 change into directional contributions.
(b) convection / gradient schemes, levels 0-2:
    lin  div(phi,U) Gauss linear (central)
    lup  div(phi,U) Gauss linearUpwind grad(U) (no "bounded")
    lsq  gradSchemes leastSquares (default Gauss linear)
(c) iterative convergence: levels 1 and 2 with residualControl 1e-11 instead of 1e-8.
(d) outlet cells: level 1 with uniform downstream cells (g_d = 1) and with n_d doubled
    (dir_d). The outlet position x = 2.2 is fixed by the benchmark.
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

from common import RESULTS, STUDY, load_valid, rel, solve, triplet, write_json

BASE_ITER = {0: 4000, 1: 8000, 2: 16000, 3: 32000}
B = {"n_c": 20, "n_r": 18, "n_d": 40}   # level-0 counts (foam_blocks.BASE)


def _variants() -> dict:
    v = {}
    for k in (0, 1, 2):
        v[f"uni_L{k}"] = dict(level=k, block_spec={"g_r": 1.0, "g_d": 1.0})
        v[f"lin_L{k}"] = dict(level=k, div_scheme=("Gauss", "linear"))
        v[f"lup_L{k}"] = dict(level=k, div_scheme=("Gauss", "linearUpwind", "grad(U)"))
        v[f"lsq_L{k}"] = dict(level=k, grad_scheme=("leastSquares",))
    v["dir_r_L1"] = dict(level=1, block_spec={"n_r": 4 * B["n_r"]})
    v["dir_c_L1"] = dict(level=1, block_spec={"n_c": 4 * B["n_c"]})
    v["dir_d_L1"] = dict(level=1, block_spec={"n_d": 4 * B["n_d"]})
    v["gd1_L1"] = dict(level=1, block_spec={"g_d": 1.0})
    v["tight_L1"] = dict(level=1, residual_control=1e-11)
    v["tight_L2"] = dict(level=2, residual_control=1e-11)
    # follow-up (b): the central family extrapolates above the reference while the default
    # extrapolates below it; level 3 tests whether the two approach a common limit.
    v["lin_L3"] = dict(level=3, div_scheme=("Gauss", "linear"))
    return v


VARIANTS = _variants()


def run(name: str) -> dict:
    opts = dict(VARIANTS[name])
    k = opts.pop("level")
    opts.setdefault("max_iter", BASE_ITER[k])
    return solve(name, k, **opts)


def block_counts() -> dict:
    """(a0) per-block hex counts from blockMeshDicts written by classy_blocks."""
    from geomcap.discretize import foam_blocks

    out = {}
    with tempfile.TemporaryDirectory() as td:
        for k in foam_blocks.EXTENDED_LEVELS:
            p = foam_blocks.write_block_mesh_dict((0.2, 0.2, 0.05), k, 0.01,
                                                 Path(td) / f"L{k}" / "blockMeshDict")
            text = p.read_text(encoding="utf-8")
            hexes = re.findall(r"hex\s*\(([^)]*)\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)\s*"
                               r"simpleGrading\s*\(([^)]*)\)", text)
            out[k] = [{"counts": [int(a), int(b), int(c)],
                       "grading": [float(x) for x in g.split()]} for _, a, b, c, g in hexes]
    checks = []
    for k in range(1, len(out)):
        for i, (lo, hi) in enumerate(zip(out[k - 1], out[k], strict=True)):
            checks.append({"level": k, "block": i,
                           "in_plane_doubled": hi["counts"][:2] == [2 * c for c in
                                                                    lo["counts"][:2]],
                           "grading_same": hi["grading"] == lo["grading"]})
    return {"per_level": out, "checks": checks,
            "all_doubled": all(c["in_plane_doubled"] for c in checks),
            "all_grading_same": all(c["grading_same"] for c in checks)}


def _family(prefix: str, levels=(0, 1, 2)) -> dict | None:
    rows = [load_valid(RESULTS / f"{prefix}_L{k}.json") for k in levels]
    if any(r is None for r in rows):
        return None
    t = triplet(*(r["C_D"] for r in rows))
    return {"C_D": [r["C_D"] for r in rows], "C_L": [r["C_L"] for r in rows],
            "n_cells": [r["n_cells"] for r in rows],
            "iterations": [r["iterations"] for r in rows],
            "converged": [r["converged"] for r in rows],
            "levels": list(levels), "triplet_C_D": t,
            "sources": [rel(RESULTS / f"{prefix}_L{k}.json") for k in levels]}


def summary() -> dict:
    out = {"a0_block_counts": block_counts(), "families": {}, "single": {}}
    out["families"]["default"] = _family("refine")
    for p in ("uni", "lin", "lup", "lsq"):
        out["families"][p] = _family(p)
    out["families_L123"] = {"default": _family("refine", (1, 2, 3)),
                            "lin": _family("lin", (1, 2, 3))}
    for name in ("dir_r_L1", "dir_c_L1", "dir_d_L1", "gd1_L1", "tight_L1", "tight_L2"):
        d = load_valid(RESULTS / f"{name}.json")
        if d is not None:
            out["single"][name] = {k: d[k] for k in ("C_D", "C_L", "n_cells", "iterations",
                                                     "converged", "final_residuals",
                                                     "cd_change_last_window",
                                                     "solver_execution_time_s")}
            out["single"][name]["options"] = d.get("options")
            out["single"][name]["source"] = rel(RESULTS / f"{name}.json")
    write_json(STUDY / "diagnosis.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        for n in sys.argv[2:] or [v for v in VARIANTS if not v.endswith("L3")]:
            run(n)
    summary()
