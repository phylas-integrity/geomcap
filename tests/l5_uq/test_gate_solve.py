"""L5 gate 3 (marker ``openfoam``): 64 Route A middle-level solves converge, and the
first-order std of C_D lies inside the bootstrap 95 % CI of the MC std, or within 25 % of
the MC std.

Independent of gate 2 (verifier F4.3): writes all 64 Route A cases afresh into its own
directory ``runs/test/l5/solve/<id>/case`` (``steps=("case",)``), solves them with
``geomcap.parallel.max_workers()`` workers (GEOMCAP_MAX_WORKERS), then evaluates the
first-order estimate with 7 Route A solves (theta_bar and +/- ``FD_STEPS``) under
``runs/test/l5/solve/fd/<theta_key>/``. It never writes ``runs/uq/``, which belongs to
``examples/run_uq.py``.
theta_bar and Sigma are the mean and covariance of the 4-sigma truncated prior.

Evidence: ``runs/logs/l5/test_first_order_std_within_mc_ci_or_25pct.json``, and
``solve_summary.json`` and ``summary.json`` under ``runs/test/l5/solve/``.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from geomcap import parallel
from geomcap.core import log_dir
from geomcap.shapes import CylinderChannel
from geomcap.uq import moments, sampling

REL_TOL = 0.25


@pytest.mark.openfoam
@pytest.mark.slow
def test_first_order_std_within_mc_ci_or_25pct(gate_log, openfoam_runner, l5_gate_root):
    prior, thetas, gs = sampling.default_study()
    root = l5_gate_root("solve")
    ids = [f"{i:04d}" for i in range(len(gs))]
    workers = parallel.max_workers()
    mats = sampling.materialise_all(gs, root, ids=ids, workers=workers,
                                    h=sampling.UQ_MESH_H, level=sampling.UQ_LEVEL,
                                    steps=("case",))
    bad_cases = {r["id"]: r.get("failed_steps") for r in mats if r["status"] != "ok"}
    assert not bad_cases, f"case writing failed: {bad_cases}"

    solves = sampling.solve_all(root, ids, workers=workers)
    failed = {r["id"]: r.get("steps") for r in solves if r["status"] != "ok"}
    out: dict = {"gate": "L5 gate 3: first-order std inside MC std bootstrap 95% CI or "
                         "within 25% of MC std (64 Route A middle-level solves)",
                 "tolerance": {"ci": 0.95, "rel": REL_TOL}, "runner": {
                     "name": getattr(openfoam_runner, "name", None),
                     "flavour": getattr(openfoam_runner, "flavour", None),
                     "version": getattr(openfoam_runner, "version", None)},
                 "root": str(root), "workers": workers,
                 "n_solves": len(solves), "n_failed_solves": len(failed),
                 "failed_solves": failed, "sobol_seed": sampling.SOBOL_SEED,
                 "level": sampling.UQ_LEVEL, "prior": prior.describe(),
                 "per_id": {r["id"]: {"C_D": r.get("C_D"), "C_L": r.get("C_L"),
                                      "status": r["status"]} for r in solves}}
    if failed:
        out["passed"] = False
        gate_log(out)
    assert not failed, f"{len(failed)} of {len(solves)} solves failed: {sorted(failed)}"

    cd = np.array([r["C_D"] for r in solves])
    mc = moments.mc_moments(cd, n_boot=2000, ci=0.95, seed=0)

    names = list(prior.space.names)
    steps = np.array([sampling.FD_STEPS[n] for n in names])
    objective = sampling.SolverObjective(CylinderChannel(), root / "fd",
                                         level=sampling.UQ_LEVEL)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        fo = moments.first_order(objective, prior.mean(), prior.cov(), steps,
                                 map_fn=pool.map, names=names)

    lo, hi = mc["std_ci"]
    inside = lo <= fo["std"] <= hi
    rel = abs(fo["std"] - mc["std"]) / mc["std"]
    passed = bool(inside or rel <= REL_TOL)
    smooth = sorted(str(p) for p in Path(log_dir("l4")).glob("*smooth*.json"))
    out.update({"mc": mc, "first_order": moments.to_jsonable(fo),
                "fd_steps": dict(zip(names, steps.tolist(), strict=True)),
                "measured": {"fo_std": fo["std"], "mc_std": mc["std"], "mc_std_ci": [lo, hi],
                             "fo_inside_ci": inside, "rel_diff": rel,
                             "fo_mean": fo["mean"], "mc_mean": mc["mean"],
                             "mc_mean_ci": mc["mean_ci"]},
                "l4_smoothness_logs": smooth, "passed": passed})
    log_path = gate_log(out)
    fo_j = moments.to_jsonable(fo)
    summary = {
        "quantity": f"C_D (Route A, level {sampling.UQ_LEVEL}, CylinderChannel)",
        "n_samples": int(cd.size), "sobol_seed": sampling.SOBOL_SEED, "prior": prior.describe(),
        "mc": {"mean": mc["mean"], "mean_ci95": mc["mean_ci"], "std": mc["std"],
               "std_ci95": mc["std_ci"], "bootstrap": {"method": mc["method"],
                                                       "n_boot": mc["n_boot"],
                                                       "seed": mc["seed"], "ddof": mc["ddof"]}},
        "first_order": {"mean": fo["mean"], "std": fo["std"], "var": fo["var"],
                        "grad": dict(zip(names, fo_j["grad"], strict=True)),
                        "var_contributions": dict(zip(names, fo_j["var_contributions"],
                                                      strict=True)),
                        "var_fractions": dict(zip(names, fo_j["var_fractions"], strict=True)),
                        "fd_steps": dict(zip(names, steps.tolist(), strict=True)),
                        "mean_second_order_diagnostic": fo["mean_second_order"],
                        "n_solves": fo["n_evaluations"]},
        "gate3": {"passed": passed, "fo_std_inside_mc_std_ci": inside,
                  "rel_diff_fo_vs_mc_std": rel, "tolerance_rel": REL_TOL},
        "C_D_samples": {r["id"]: r["C_D"] for r in solves},
        "sources": {"gate_log": str(log_path), "solve_summary": str(root / "solve_summary.json"),
                    "materialise_summary": str(root / "materialise_summary.json")},
    }
    sampling._write_json(root / "summary.json", summary)
    assert passed, out["measured"]
