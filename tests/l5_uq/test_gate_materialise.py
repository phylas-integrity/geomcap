"""L5 gate 2: all 64 realisations build, export and mesh with zero failures.

Materialises the demonstration study (``sampling.default_study()``: 64 scrambled-Sobol
draws of the 4-sigma truncated default prior, seed ``SOBOL_SEED``) under
``runs/test/l5/materialise/<id>/`` (its own directory: independent of gate 3 and of
``runs/uq/``, which belongs to ``examples/run_uq.py``; verifier F4.3)
with the steps STEP (solid + fluid), STL (solid), Gmsh tet mesh of the fluid domain at
``UQ_MESH_H``, and the Route A OpenFOAM case at ``UQ_LEVEL``. Needs L1 (cad), L3 (meshing)
and L4's ``write_case``; no solver run.

Evidence: ``runs/logs/l5/test_all_64_realisations_build_export_mesh.json`` (counts and
per-id status) plus ``materialise_summary.json``, ``<id>/manifest.json`` and
``materialise_failures.json`` under ``runs/test/l5/materialise/``. Concurrency:
``geomcap.parallel.max_workers()`` (GEOMCAP_MAX_WORKERS), one spawn process per job.
"""

from __future__ import annotations

import pytest

from geomcap import parallel
from geomcap.uq import sampling


@pytest.mark.slow
def test_all_64_realisations_build_export_mesh(gate_log, l5_gate_root):
    prior, thetas, gs = sampling.default_study()
    root = l5_gate_root("materialise")
    recs = sampling.materialise_all(gs, root, workers=parallel.max_workers(), isolate=True,
                                    h=sampling.UQ_MESH_H, level=sampling.UQ_LEVEL,
                                    steps=sampling.DEFAULT_STEPS)
    n_failed = sum(r["status"] != "ok" for r in recs)
    per_step = {s: sum(r.get("steps", {}).get(s, {}).get("status") == "ok" for r in recs)
                for s in sampling.DEFAULT_STEPS}
    gate_log({
        "gate": "L5 gate 2: all 64 realisations build, export and mesh with zero failures",
        "tolerance": "n_failed == 0", "measured_n_failed": n_failed,
        "n_total": len(recs), "n_ok": len(recs) - n_failed, "passed": n_failed == 0,
        "n_ok_per_step": per_step, "root": str(root), "sobol_seed": sampling.SOBOL_SEED,
        "h": sampling.UQ_MESH_H, "level": sampling.UQ_LEVEL, "prior": prior.describe(),
        "per_id": {r["id"]: {
            "status": r["status"], "failed_steps": r.get("failed_steps", []),
            "theta": r.get("theta"),
            "errors": {s: v.get("error") for s, v in r.get("steps", {}).items()
                       if v.get("status") != "ok"},
            "wall_time_s": r.get("wall_time_s"),
            "mesh_cells": r.get("steps", {}).get("mesh", {}).get("outputs", {}).get("n_cells"),
        } for r in recs},
    })
    assert len(recs) == 64
    assert n_failed == 0, {r["id"]: r.get("failed_steps") for r in recs if r["status"] != "ok"}
