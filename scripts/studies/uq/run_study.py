"""Extended shape-UQ study of C_D for ``CylinderChannel`` (N = 256, Route A).

    GEOMCAP_MAX_WORKERS=2 uv run python scripts/studies/uq/run_study.py <stage>

Stages (each resumable; a sample whose ``solve.json`` already holds a converged Route A
solve at exactly this sample's theta and level is skipped, anything else is re-solved):

``level1``  the 256 scrambled-Sobol points (prior and seed of v0.1.0,
            ``sampling.default_study(256)``) at level 1. Also checks that the first 64
            points equal v0.1.0's 64-point design bit for bit.
``fd``      the 2d+1 = 7 central-difference points (``sampling.FD_STEPS``) at level 1, for
            the first-order and second-order moment estimates.
``level2``  the first ``--n-l2`` (default 16) Sobol points at level 2.

Only the ``case`` materialisation step is run: Route A meshes the channel with
``blockMesh`` from the parameters alone, so the STEP, STL and Gmsh tet mesh written by
``examples/run_uq.py`` are not inputs to C_D (docs/decisions/uq-256.md, UQ256-002).

Raw outputs go to ``runs/studies/uq/`` (git-ignored); each stage also writes a compact,
path-free record to ``docs/assets/data/study_uq_<stage>.json`` that is committed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs" / "assets" / "data"
N_STUDY = 256
N_V010 = 64
THETA_ATOL = 1e-12


def study_root() -> Path:
    from geomcap.core.types import runs_dir

    d = runs_dir() / "studies" / "uq"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _valid(path: Path, theta: np.ndarray, level: int) -> dict | None:
    """The record at ``path`` if it is a converged Route A solve of ``theta`` at ``level``."""
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    res = rec.get("result") or {}
    th = np.asarray(res.get("theta", []), dtype=np.float64)
    ok = (rec.get("status") == "ok" and res.get("converged") is True
          and res.get("route") == "A" and int(res.get("level", -1)) == level
          and th.shape == theta.shape and np.allclose(th, theta, rtol=0, atol=THETA_ATOL)
          and np.isfinite(float(rec.get("C_D", np.nan))))
    return rec if ok else None


def _job(args: tuple) -> dict:
    """Write the Route A case for one theta and solve it (spawn worker)."""
    from geomcap.shapes import CylinderChannel
    from geomcap.uq import sampling

    sid, theta, out, level = args
    out = Path(out)
    theta = np.asarray(theta, dtype=np.float64)
    if out.exists():  # a partial or stale result: start from a clean directory
        shutil.rmtree(out)
    g = CylinderChannel().with_theta(theta)
    m = sampling.materialise(g, out, h=sampling.UQ_MESH_H, level=level, route="A",
                             steps=("case",), sample_id=sid,
                             meta={"purpose": "study_uq_256"})
    if m["status"] != "ok":
        return {"id": sid, "status": "failed", "stage": "case",
                "error": m["steps"]["case"].get("error")}
    r = sampling.solve(out / "case", sample_id=sid)
    return {"id": sid, "status": r["status"]}


def run_points(ids, thetas, root: Path, level: int, workers: int) -> dict:
    """Solve every (id, theta) not already valid under ``root/<id>/``; return records."""
    thetas = np.asarray(thetas, dtype=np.float64)
    todo, skipped = [], []
    for sid, th in zip(ids, thetas, strict=True):
        if _valid(root / sid / "solve.json", th, level):
            skipped.append(sid)
        else:
            todo.append((sid, th.tolist(), str(root / sid), level))
    print(f"[study] level {level}: {len(skipped)} valid on disk, {len(todo)} to solve "
          f"with {workers} workers", flush=True)
    t0 = time.perf_counter()
    failures = []
    if todo:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futs = {pool.submit(_job, j): j[0] for j in todo}
            for k, f in enumerate(as_completed(futs), 1):
                try:
                    r = f.result()
                except Exception as exc:  # recorded, the sample stays unsolved
                    r = {"id": futs[f], "status": "failed", "error": repr(exc)}
                if r["status"] != "ok":
                    failures.append(r)
                if k % 8 == 0 or k == len(todo):
                    print(f"[study] {k}/{len(todo)} done, {len(failures)} failed, "
                          f"{time.perf_counter() - t0:.0f} s", flush=True)
    wall = time.perf_counter() - t0
    recs = {}
    for sid, th in zip(ids, thetas, strict=True):
        rec = _valid(root / sid / "solve.json", th, level)
        if rec is None:
            continue
        res = rec["result"]
        recs[sid] = {"theta": th.tolist(), "C_D": float(rec["C_D"]), "C_L": rec.get("C_L"),
                     "iterations": res.get("iterations"), "n_cells": res.get("n_cells"),
                     "solve_wall_time_s": rec.get("wall_time_s"),
                     "solver_execution_time_s": res.get("solver_execution_time_s")}
    return {"records": recs, "n_skipped_valid": len(skipped), "n_solved_now": len(todo),
            "failures": failures, "wall_time_s": wall}


def _env() -> dict:
    import platform

    import scipy

    from geomcap.discretize.foam_runner import DEFAULT_IMAGE

    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "openfoam_image": DEFAULT_IMAGE}


def _write(name: str, obj: dict) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / f"study_uq_{name}.json"
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(f"[study] wrote {p.relative_to(ROOT).as_posix()}", flush=True)
    return p


def stage_level1(workers: int, n: int = N_STUDY) -> int:
    from geomcap.uq import sampling

    prior, thetas, _ = sampling.default_study(n)
    _, t64, _ = sampling.default_study(N_V010)
    prefix_identical = bool(np.array_equal(thetas[:N_V010], t64))
    root = study_root() / "l1"
    ids = [f"{i:04d}" for i in range(n)]
    out = run_points(ids, thetas, root, 1, workers)
    if out["failures"] or len(out["records"]) != n:
        print(f"[study] level1 incomplete: {len(out['records'])}/{n}, failures "
              f"{out['failures']}", file=sys.stderr)
        return 1
    _write("level1", {
        "quantity": "C_D (Route A, level 1, CylinderChannel)",
        "n_samples": n, "sobol_seed": sampling.SOBOL_SEED, "prior": prior.describe(),
        "names": list(prior.space.names),
        "sobol_prefix64_identical_to_v010_design": prefix_identical,
        "sobol_prefix_check": "default_study(256) rows 0-63 == default_study(64) (np.array_equal)",
        "materialise_steps": ["case"], "mesh_h": sampling.UQ_MESH_H,
        "run": {"n_skipped_valid": out["n_skipped_valid"],
                "n_solved_in_last_invocation": out["n_solved_now"],
                "last_invocation_wall_time_s": out["wall_time_s"], "workers": workers},
        "env": _env(), "script": "scripts/studies/uq/run_study.py level1",
        "raw_outputs": "runs/studies/uq/l1/<id>/solve.json (git-ignored)",
        "samples": out["records"],
    })
    return 0


def stage_fd(workers: int) -> int:
    from geomcap.uq import moments, sampling

    prior, _, _ = sampling.default_study(N_V010)
    names = list(prior.space.names)
    steps = np.array([sampling.FD_STEPS[k] for k in names])
    pts = moments.fd_points(prior.mean(), steps)
    labels = ["center"] + [f"{k}{s}" for k in names for s in ("+", "-")]
    out = run_points(labels, pts, study_root() / "fd", 1, workers)
    if out["failures"] or len(out["records"]) != len(labels):
        print(f"[study] fd incomplete: {out['failures']}", file=sys.stderr)
        return 1
    _write("fd", {
        "quantity": "C_D (Route A, level 1, CylinderChannel)", "names": names,
        "fd_steps": dict(zip(names, steps.tolist(), strict=True)),
        "point_order": "moments.fd_points: [theta_bar, +h0 e0, -h0 e0, +h1 e1, ...]",
        "run": {"n_skipped_valid": out["n_skipped_valid"],
                "n_solved_in_last_invocation": out["n_solved_now"],
                "last_invocation_wall_time_s": out["wall_time_s"], "workers": workers},
        "env": _env(), "script": "scripts/studies/uq/run_study.py fd",
        "raw_outputs": "runs/studies/uq/fd/<label>/solve.json (git-ignored)",
        "points": [{"label": lb, **out["records"][lb]} for lb in labels],
    })
    return 0


def stage_level2(workers: int, n: int) -> int:
    from geomcap.uq import sampling

    _, thetas, _ = sampling.default_study(N_STUDY)
    ids = [f"{i:04d}" for i in range(n)]
    out = run_points(ids, thetas[:n], study_root() / "l2", 2, workers)
    if out["failures"] or len(out["records"]) != n:
        print(f"[study] level2 incomplete: {out['failures']}", file=sys.stderr)
        return 1
    _write("level2", {
        "quantity": "C_D (Route A, level 2, CylinderChannel)", "n_samples": n,
        "subset": f"first {n} points of the N = {N_STUDY} Sobol design (a balanced prefix)",
        "run": {"n_skipped_valid": out["n_skipped_valid"],
                "n_solved_in_last_invocation": out["n_solved_now"],
                "last_invocation_wall_time_s": out["wall_time_s"], "workers": workers},
        "env": _env(), "script": "scripts/studies/uq/run_study.py level2",
        "raw_outputs": "runs/studies/uq/l2/<id>/solve.json (git-ignored)",
        "samples": out["records"],
    })
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("level1", "fd", "level2"))
    ap.add_argument("--n-l2", type=int, default=16)
    args = ap.parse_args(argv)

    from geomcap import parallel
    from geomcap.discretize.openfoam import get_runner

    if get_runner() is None:
        raise SystemExit("no OpenFOAM runner (start Docker Desktop)")
    workers = parallel.max_workers()
    if args.stage == "level1":
        return stage_level1(workers)
    if args.stage == "fd":
        return stage_fd(workers)
    return stage_level2(workers, args.n_l2)


if __name__ == "__main__":
    raise SystemExit(main())
