"""Regenerate every documentation figure into docs/assets/figures/.

    uv run python scripts/figures/make_all.py [name ...]

Each ``fig_*.py`` module is run in turn. A figure whose input under ``runs/`` is missing
is skipped (never drawn from invented data) and reported; the status of every figure is
written to ``docs/assets/figures/index.json`` with its repo-relative data sources.
Exit code 1 if any figure failed for a reason other than missing data.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import traceback

from _common import OUT, MissingData

FIGURES = {
    "fig_sdf_mask": ["recomputed: geomcap.bridges.cfdlab.sdf_on_grid, cfdlab.mask"],
    "fig_shape_velocity": ["recomputed: geomcap.bridges.cfdlab.boundary_velocity"],
    "fig_mesh_route_a": ["runs/pipeline/case/constant/polyMesh",
                         "runs/pipeline/case/geomcap_case.json"],
    "fig_mesh_gmsh": ["runs/pipeline/fluid_volume.msh", "runs/pipeline/manifest.json"],
    "fig_mesh_route_b": ["runs/test/l4/gate/mesh_B_L1/constant/polyMesh",
                         "runs/test/l4/gate/mesh_B_L1/geomcap_case.json"],
    "fig_flow_field": ["runs/pipeline/case/400/p", "runs/pipeline/case/400/U",
                       "runs/pipeline/case/constant/polyMesh",
                       "runs/pipeline/case/geomcap_result.json"],
    "fig_mesh_convergence": ["runs/logs/l4/test_route_a_monotone_convergence.json"],
    "fig_smoothness": ["runs/logs/l4/test_cd_smoothness_in_radius.json"],
    "fig_uq_histogram": ["runs/uq/summary.json"],
    "fig_uq_variance": ["runs/uq/summary.json"],
    "fig_uq_sobol": ["runs/uq/summary.json", "runs/uq/materialise_summary.json"],
}


def main(argv: list[str]) -> int:
    names = argv or list(FIGURES)
    index_path = OUT / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    bad = 0
    for name in names:
        t0 = time.perf_counter()
        try:
            outputs = importlib.import_module(name).main()
            status = {"status": "ok", "outputs": outputs}
        except MissingData as exc:
            status = {"status": "missing-data", "detail": str(exc)}
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            status = {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
            bad += 1
        status["sources"] = FIGURES.get(name, [])
        index[name] = status
        print(f"{name}: {status['status']} ({time.perf_counter() - t0:.1f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
