"""Scrambled Sobol sampling, the realisation driver and the solve stage (owner: L5).

FROZEN signatures:

    SOBOL_SEED: int                     # fixed scrambling seed (L5 sets the value)
    sobol_thetas(prior, n, seed=SOBOL_SEED) -> np.ndarray     # (n, d), scipy.stats.qmc
    realisations(geometry, thetas) -> list[Geometry]          # geometry.with_theta(t)
    materialise(geometry, out_dir, *, h, level=1, steps=("step", "stl", "mesh", "case"))
        -> dict   # writes under out_dir (runs/uq/<id>/), returns paths and status
    materialise_all(geometries, root, *, workers=4, **kw) -> list[dict]
        process-level parallelism only (spawn, <= 4 workers), runs/uq/<id>/ per sample.

Import isolation: this module never imports OCP, build123d, cadquery, gmsh, foamlib,
classy_blocks or pytetwild. CAD, meshing and OpenFOAM are reached only through the
``Geometry`` methods (``to_step``, ``to_stl``, ``volume_mesh``, ``to_openfoam``) and through
``geomcap.discretize`` functions imported lazily **inside** the step/worker functions
(``volume.mesh_quality``, ``openfoam.mesh_case``, ``openfoam.run_case``).

Parallelism (verifier N5.4): the requested ``workers`` must not exceed ``MAX_WORKERS``
(``ValueError``) and is then clamped to ``geomcap.parallel.max_workers()``, i.e. the
``GEOMCAP_MAX_WORKERS`` budget (default 4) divided over pytest-xdist workers. The
effective count is recorded in the summaries. ``isolate=True`` runs every job in its own
spawn process even when the effective count is 1 (crash isolation, L5-010).

Failure handling: every step of every realisation is wrapped; a failure is recorded with
its exception and traceback in ``<id>/manifest.json`` (written as ``"running"`` before any
work, so a hard crash is visible too), in ``<root>/failures.json`` (this run) and appended
to ``<root>/failures.jsonl`` (history). Nothing is dropped: ``materialise_all`` returns one
record per input, in input order, and a worker-process crash becomes a failed record.
"""

from __future__ import annotations

import datetime as _dt
import faulthandler
import json
import math
import multiprocessing
import os
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from geomcap import parallel
from geomcap.core.types import UNTAGGED, runs_dir, theta_key

#: Fixed seed of the scrambled Sobol sequence (scipy's LMS+shift scrambling; decision L5-001).
SOBOL_SEED: int = 1729

#: Hard cap on worker processes (spec Part B section 6: shared machine). The effective
#: count is further limited by ``geomcap.parallel.max_workers()`` (GEOMCAP_MAX_WORKERS).
MAX_WORKERS: int = parallel.HARD_CAP

#: Default number of realisations of the demonstration study (spec Part A section 5 L5).
UQ_N: int = 64

#: Gmsh target size (m) for the per-realisation tet mesh of the study (decision L5-006).
UQ_MESH_H: float = 0.01

#: Route A refinement level used for the study solves (spec: middle level).
UQ_LEVEL: int = 1

#: Central-difference half-steps for the first-order estimate (decision L5-007).
#: One prior sigma per parameter; justified from L4's r scan and a targeted cx/cy check.
FD_STEPS: dict[str, float] = {"cx": 0.001, "cy": 0.001, "r": 0.0005}

DEFAULT_STEPS: tuple[str, ...] = ("step", "stl", "mesh", "case")
KNOWN_STEPS: tuple[str, ...] = ("step", "stl", "mesh", "case", "foam_mesh")


class MaterialiseError(RuntimeError):
    """A step produced output that fails its own check."""


# --- sampling ----------------------------------------------------------------------------
def sobol_thetas(prior, n: int, seed: int = SOBOL_SEED) -> np.ndarray:
    """``n`` scrambled-Sobol points mapped through ``prior.ppf``; shape ``(n, d)``.

    ``scipy.stats.qmc.Sobol(d, scramble=True, seed=seed)``; for ``n`` a power of two the
    first ``n`` points are drawn with ``random_base2`` (balanced). Other ``n`` use
    ``random(n)`` (scipy warns that balance properties are lost).
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    d = prior.space.dim
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    m = int(round(math.log2(n)))
    u = sampler.random_base2(m) if 2**m == n else sampler.random(n)
    return np.asarray(prior.ppf(u), dtype=np.float64)


def realisations(geometry, thetas) -> list:
    """``[geometry.with_theta(t) for t in thetas]``; raises if any theta is out of bounds."""
    thetas = np.asarray(thetas, dtype=np.float64)
    if thetas.ndim != 2 or thetas.shape[1] != geometry.space.dim:
        raise ValueError(f"thetas must have shape (n, {geometry.space.dim}), got {thetas.shape}")
    bad = [i for i, t in enumerate(thetas) if not geometry.space.in_bounds(t)]
    if bad:
        raise ValueError(f"thetas outside the ParamSpace bounds at rows {bad}")
    return [geometry.with_theta(t) for t in thetas]


# --- helpers -----------------------------------------------------------------------------
def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def _write_json(path: Path, obj) -> Path:
    """Atomic JSON write (LF line endings)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".json.tmp", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, default=_json_default)
        f.write("\n")
    os.replace(tmp, path)
    return path


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    return repr(o)


def _theta_dict(geometry) -> dict[str, float]:
    return {n: float(v) for n, v in zip(geometry.space.names, np.asarray(geometry.theta),
                                        strict=True)}


def _volume_domain(geometry) -> str:
    return getattr(geometry, "volume_domain", "solid")


# --- individual steps (each returns an "outputs" dict or raises) --------------------------
def _step_step(geometry, out: Path, **_) -> dict:
    outputs = {"solid": str(geometry.to_step(out / "solid.step", domain="solid"))}
    dom = _volume_domain(geometry)
    if dom != "solid":
        outputs[dom] = str(geometry.to_step(out / f"{dom}.step", domain=dom))
    for k, p in outputs.items():
        if not Path(p).is_file() or Path(p).stat().st_size == 0:
            raise MaterialiseError(f"STEP for {k} missing or empty: {p}")
    return outputs


def _step_stl(geometry, out: Path, *, stl_deflection: float, **_) -> dict:
    p = Path(geometry.to_stl(out / "solid.stl", stl_deflection, domain="solid"))
    if not p.is_file() or p.stat().st_size == 0:
        raise MaterialiseError(f"STL missing or empty: {p}")
    return {"solid": str(p), "deflection": stl_deflection}


def _step_mesh(geometry, out: Path, *, h: float, **_) -> dict:
    from geomcap.core.mesh import write_mesh

    dom = _volume_domain(geometry)
    mesh = geometry.volume_mesh(h, "tet", domain=dom)
    path = write_mesh(mesh, out / f"{dom}.msh")
    info: dict = {"path": str(path), "domain": dom, "h": h, "dim": int(mesh.dim),
                  "n_points": int(mesh.points.shape[0]),
                  "n_cells": {k: int(v.shape[0]) for k, v in mesh.cells.items()},
                  "patch_faces": {k: int(sum(a.shape[0] for a in v.values()))
                                  for k, v in mesh.patches.items()}}
    problems = []
    if mesh.dim != 3:
        problems.append(f"mesh dim {mesh.dim} != 3")
    if UNTAGGED in mesh.patches and info["patch_faces"][UNTAGGED] > 0:
        problems.append(f"{info['patch_faces'][UNTAGGED]} untagged boundary faces")
    expected = sorted({r.name for r in geometry.patch_rules(dom)})
    empty = [p for p in expected if info["patch_faces"].get(p, 0) == 0]
    if empty:
        problems.append(f"empty or missing patches: {empty}")
    try:
        from geomcap.discretize.volume import mesh_quality

        q = mesh_quality(mesh)
        info["quality"] = q
        if int(q.get("n_inverted", 0)) > 0:
            problems.append(f"{q['n_inverted']} inverted cells")
    except NotImplementedError as exc:  # quality is part of the check: no quality, no pass
        problems.append(f"mesh_quality unavailable: {exc}")
    if problems:
        raise MaterialiseError("; ".join(problems))
    return info


def _step_case(geometry, out: Path, *, level: int, route: str, **_) -> dict:
    case = Path(geometry.to_openfoam(out / "case", level=level, route=route))
    control = case / "system" / "controlDict"
    if not control.is_file():
        raise MaterialiseError(f"case written without system/controlDict: {case}")
    return {"case_dir": str(case), "level": level, "route": route}


def _step_foam_mesh(geometry, out: Path, **_) -> dict:
    from geomcap.discretize.openfoam import mesh_case

    r = mesh_case(out / "case")
    if not r.get("ok") or int(r.get("check_mesh_failed", 0)) != 0:
        raise MaterialiseError(f"mesh_case not clean: ok={r.get('ok')} "
                               f"check_mesh_failed={r.get('check_mesh_failed')}")
    return dict(r)


_STEP_FUNCS: dict[str, Callable] = {
    "step": _step_step, "stl": _step_stl, "mesh": _step_mesh, "case": _step_case,
    "foam_mesh": _step_foam_mesh,
}


# --- driver ------------------------------------------------------------------------------
def materialise(geometry, out_dir, *, h: float, level: int = 1,
                steps: Sequence[str] = DEFAULT_STEPS, stl_deflection: float | None = None,
                route: str = "A", sample_id: str | None = None,
                meta: dict | None = None) -> dict:
    """Materialise one realisation under ``out_dir``; returns (and writes) its manifest.

    Steps (each independent; all requested steps run even if one fails, so the manifest
    shows every problem at once):

    * ``"step"``: ``solid.step`` and, for a fluid-domain shape, ``fluid.step``.
    * ``"stl"``: ``solid.stl`` with linear deflection ``stl_deflection`` (default ``h/10``).
    * ``"mesh"``: tet volume mesh of ``geometry.volume_domain`` at size ``h`` ->
      ``<domain>.msh``; fails on untagged faces, empty patches, inverted cells.
    * ``"case"``: ``geometry.to_openfoam(out_dir/"case", level=level, route=route)``.
    * ``"foam_mesh"`` (optional, needs a runner): ``openfoam.mesh_case`` must be clean.

    Never raises for a step failure; ``manifest["status"]`` is ``"ok"`` iff every step is.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = tuple(steps)
    unknown = [s for s in steps if s not in KNOWN_STEPS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}; known: {KNOWN_STEPS}")
    h = float(h)
    defl = float(stl_deflection) if stl_deflection is not None else h / 10.0
    manifest = {
        "id": sample_id if sample_id is not None else out.name,
        "shape": getattr(geometry, "name", type(geometry).__name__),
        "theta": _theta_dict(geometry),
        "theta_key": theta_key(geometry.theta, *getattr(geometry, "_key_extra", tuple)()),
        "w": getattr(geometry, "w", None),
        "h": h, "level": int(level), "route": route, "stl_deflection": defl,
        "steps_requested": list(steps),
        "status": "running", "started": _now(), "pid": os.getpid(),
        "steps": {},
        "meta": meta or {},
    }
    mpath = out / "manifest.json"
    _write_json(mpath, manifest)
    t_all = time.perf_counter()
    for s in steps:
        t0 = time.perf_counter()
        rec: dict = {"status": "running"}
        try:
            rec["outputs"] = _STEP_FUNCS[s](geometry, out, h=h, level=int(level), route=route,
                                            stl_deflection=defl)
            rec["status"] = "ok"
        except Exception as exc:  # recorded, never dropped
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
        rec["wall_time_s"] = time.perf_counter() - t0
        manifest["steps"][s] = rec
        _write_json(mpath, manifest)
    failed = [s for s, r in manifest["steps"].items() if r["status"] != "ok"]
    manifest.update(status="failed" if failed else "ok", failed_steps=failed,
                    finished=_now(), wall_time_s=time.perf_counter() - t_all)
    _write_json(mpath, manifest)
    return manifest


def _materialise_job(args: tuple) -> dict:
    """Top-level worker function (picklable under spawn)."""
    geometry, out_dir, sample_id, kw = args
    out = Path(out_dir)
    if multiprocessing.parent_process() is None:  # serial, in-process: leave faulthandler
        return materialise(geometry, out, sample_id=sample_id, **kw)
    out.mkdir(parents=True, exist_ok=True)
    # a native crash (segfault, access violation) leaves its Python stack here
    with open(out / "faulthandler.log", "w", encoding="utf-8") as fh:
        faulthandler.enable(file=fh, all_threads=True)
        try:
            return materialise(geometry, out, sample_id=sample_id, **kw)
        finally:
            faulthandler.disable()


def _check_workers(workers: int) -> int:
    workers = int(workers)
    if workers > MAX_WORKERS:
        raise ValueError(f"workers={workers} exceeds the cap of {MAX_WORKERS} (shared machine)")
    return max(min(workers, parallel.max_workers()), 1)


def _crash_record(sample_id: str, out_dir: Path, exc: BaseException, stage: str) -> dict:
    rec = {"id": sample_id, "status": "failed", "failed_steps": [stage],
           "steps": {stage: {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                             "traceback": "".join(traceback.format_exception(exc))}},
           "finished": _now()}
    mpath = Path(out_dir) / "manifest.json"
    try:  # keep what the worker wrote (it may hold the partial step list) and mark it
        prev = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    except Exception:
        prev = {}
    prev.update(rec)
    prev["steps"] = {**prev.get("steps", {}), **rec["steps"]}
    _write_json(mpath, prev)
    return prev


def _parallel_map(fn: Callable, jobs: list, ids: list[str], dirs: list[Path],
                  workers: int, stage: str, *, isolate: bool = False) -> list[dict]:
    """Run ``fn(job)`` for each job (serial in-process if workers == 1 and not ``isolate``,
    else one spawn process per job, at most ``workers`` at once), turning any exception
    that escapes ``fn`` (worker crash, pickling) into a record."""
    results: list[dict | None] = [None] * len(jobs)
    if workers <= 1 and not isolate:
        for i, job in enumerate(jobs):
            try:
                results[i] = fn(job)
            except Exception as exc:
                results[i] = _crash_record(ids[i], dirs[i], exc, stage)
        return results  # type: ignore[return-value]
    # One single-use spawn process per job (a 1-worker ProcessPoolExecutor), at most
    # ``workers`` alive at once; the parent threads only wait. A native crash in one job
    # (BrokenProcessPool) is then attributed to that job alone instead of breaking a
    # shared pool and failing every pending job (decision L5-010).
    ctx = multiprocessing.get_context("spawn")

    def run_one(i: int) -> dict:
        try:
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                return pool.submit(fn, jobs[i]).result()
        except Exception as exc:
            return _crash_record(ids[i], dirs[i], exc, stage)

    with ThreadPoolExecutor(max_workers=workers) as waiters:
        for i, r in enumerate(waiters.map(run_one, range(len(jobs)))):
            results[i] = r
    return results  # type: ignore[return-value]


def _record_failures(root: Path, kind: str, records: list[dict]) -> list[dict]:
    fails = [{"id": r.get("id"), "failed_steps": r.get("failed_steps", []),
              "errors": {s: v.get("error") for s, v in r.get("steps", {}).items()
                         if v.get("status") != "ok"}}
             for r in records if r.get("status") != "ok"]
    stamp = _now()
    _write_json(root / f"{kind}_failures.json",
                {"written": stamp, "n_total": len(records), "n_failed": len(fails),
                 "failures": fails})
    if fails:
        with open(root / "failures.jsonl", "a", encoding="utf-8", newline="\n") as f:
            for x in fails:
                f.write(json.dumps({"written": stamp, "kind": kind, **x},
                                   default=_json_default) + "\n")
    return fails


def materialise_all(geometries, root, *, workers: int = 4,
                    ids: Sequence[str] | None = None, isolate: bool = False,
                    **kw) -> list[dict]:
    """Materialise every geometry under ``root/<id>/`` (default ids ``0000``, ``0001``, ...).

    ``kw`` goes to ``materialise`` (``h`` required). ``workers <= 4``; ``1`` runs serially
    in-process, otherwise a ``ProcessPoolExecutor`` with the spawn context (callers must
    guard their entry point with ``if __name__ == "__main__"``). Writes
    ``root/materialise_summary.json`` and ``root/materialise_failures.json`` and appends
    failures to ``root/failures.jsonl``. Returns one manifest per geometry, input order.
    """
    geometries = list(geometries)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ids = [f"{i:04d}" for i in range(len(geometries))] if ids is None else list(ids)
    if len(ids) != len(geometries) or len(set(ids)) != len(ids):
        raise ValueError("ids must be unique and one per geometry")
    if "h" not in kw:
        raise TypeError("materialise_all needs h=<mesh size>")
    workers = _check_workers(workers)
    dirs = [root / i for i in ids]
    jobs = [(g, d, i, kw) for g, d, i in zip(geometries, dirs, ids, strict=True)]
    t0 = time.perf_counter()
    records = _parallel_map(_materialise_job, jobs, ids, dirs, workers, "worker",
                            isolate=isolate)
    fails = _record_failures(root, "materialise", records)
    _write_json(root / "materialise_summary.json", {
        "written": _now(), "n_total": len(records), "n_ok": len(records) - len(fails),
        "n_failed": len(fails), "workers": workers, "wall_time_s": time.perf_counter() - t0,
        "options": {k: v for k, v in kw.items()},
        "per_id": {r["id"]: {"status": r["status"], "failed_steps": r.get("failed_steps", []),
                             "theta": r.get("theta")} for r in records},
    })
    return records


# --- solve stage (needs L4's runner; not run by the non-openfoam tests) -------------------
def solve(case_dir, *, sample_id: str | None = None, out_path=None) -> dict:
    """``openfoam.run_case(case_dir)`` with the result written to ``<case_dir>/../solve.json``.

    ``status`` is ``"ok"`` iff the run converged and ``C_D`` is finite. Never raises for a
    solver failure; the exception is recorded instead.
    """
    case_dir = Path(case_dir)
    out_path = Path(out_path) if out_path is not None else case_dir.parent / "solve.json"
    rec: dict = {"id": sample_id if sample_id is not None else case_dir.parent.name,
                 "case_dir": str(case_dir), "started": _now(), "status": "running"}
    _write_json(out_path, rec)
    t0 = time.perf_counter()
    try:
        from geomcap.discretize.openfoam import run_case

        r = run_case(case_dir)
        rec["result"] = r
        cd = float(r.get("C_D", float("nan")))
        ok = bool(r.get("converged")) and math.isfinite(cd)
        rec.update(status="ok" if ok else "failed", C_D=cd, C_L=r.get("C_L"))
        if not ok:
            rec["failed_steps"] = ["solve"]
            rec["steps"] = {"solve": {"status": "failed",
                                      "error": f"converged={r.get('converged')} C_D={cd}"}}
    except Exception as exc:
        rec.update(status="failed", failed_steps=["solve"],
                   steps={"solve": {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()}})
    rec.update(finished=_now(), wall_time_s=time.perf_counter() - t0)
    _write_json(out_path, rec)
    return rec


def _solve_job(args: tuple) -> dict:
    case_dir, sample_id = args
    return solve(case_dir, sample_id=sample_id)


def solve_all(root, ids: Sequence[str], *, workers: int = 4,
              isolate: bool = False) -> list[dict]:
    """Solve ``root/<id>/case`` for every id. Writes ``root/solve_summary.json``,
    ``root/solve_failures.json`` and appends failures to ``root/failures.jsonl``."""
    root = Path(root)
    ids = list(ids)
    workers = _check_workers(workers)
    dirs = [root / i for i in ids]
    jobs = [(d / "case", i) for d, i in zip(dirs, ids, strict=True)]
    t0 = time.perf_counter()
    records = _parallel_map(_solve_job, jobs, ids, dirs, workers, "solve_worker",
                            isolate=isolate)
    fails = _record_failures(root, "solve", records)
    _write_json(root / "solve_summary.json", {
        "written": _now(), "n_total": len(records), "n_ok": len(records) - len(fails),
        "n_failed": len(fails), "workers": workers, "wall_time_s": time.perf_counter() - t0,
        "per_id": {r["id"]: {"status": r["status"], "C_D": r.get("C_D")} for r in records},
    })
    return records


@dataclass(frozen=True)
class SolverObjective:
    """``theta -> C_D`` by writing and solving a Route A case under
    ``root/<label or theta_key>/`` (picklable, for ``first_order(..., map_fn=pool.map)``).

    Raises if the case cannot be written or the solve does not converge: a first-order
    estimate must never be built on a failed evaluation.
    """

    geometry: object
    root: Path
    level: int = UQ_LEVEL
    route: str = "A"

    def __call__(self, theta) -> float:
        g = self.geometry.with_theta(np.asarray(theta, dtype=np.float64))
        out = Path(self.root) / theta_key(g.theta, *g._key_extra())
        m = materialise(g, out, h=UQ_MESH_H, level=self.level, route=self.route,
                        steps=("case",), meta={"purpose": "first_order_fd"})
        if m["status"] != "ok":
            raise RuntimeError(f"case write failed at theta={m['theta']}: "
                               f"{m['steps']['case'].get('error')}")
        r = solve(out / "case")
        if r["status"] != "ok":
            raise RuntimeError(f"solve failed at theta={m['theta']}: {r.get('steps')}")
        return float(r["C_D"])


def default_study(n: int = UQ_N, seed: int = SOBOL_SEED, geometry=None):
    """``(prior, thetas, geometries)`` for the demonstration study on ``CylinderChannel``."""
    from geomcap.shapes import CylinderChannel
    from geomcap.uq.priors import default_cylinder_prior

    geometry = CylinderChannel() if geometry is None else geometry
    prior = default_cylinder_prior(geometry.space)
    thetas = sobol_thetas(prior, n, seed=seed)
    return prior, thetas, realisations(geometry, thetas)


def uq_root() -> Path:
    """``runs/uq/`` (created). Used by ``examples/run_uq.py``; the L5 gate tests use their
    own directories under ``runs/test/l5/`` instead (verifier F4.3)."""
    d = runs_dir() / "uq"
    d.mkdir(parents=True, exist_ok=True)
    return d
