"""Shared helpers for the CFD accuracy studies (``docs/studies/cfd-accuracy.md``).

Every solve is resumable: its result is written to ``runs/studies/cfd/results/<name>.json``
as soon as it finishes, and a later call with the same name returns that file instead of
solving again (``force=True`` re-solves). Case directories live under
``runs/studies/cfd/cases/<name>``.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "runs" / "studies" / "cfd"
CASES = STUDY / "cases"
RESULTS = STUDY / "results"
REF_CD = 5.5795      # FeatFlow DFG 2D-1 reference (5.57953523384), rounded; docs/conventions.md
REF_CL = 0.0106      # FeatFlow DFG 2D-1 reference (0.010618948146), rounded
NOMINAL = (0.2, 0.2, 0.05)

os.environ.setdefault("GEOMCAP_MAX_WORKERS", "2")


def rel(p: Path) -> str:
    """Repo-relative POSIX path (no host paths in published files)."""
    return Path(p).resolve().relative_to(ROOT).as_posix()


def write_json(path: Path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                   newline="\n")
    tmp.replace(path)
    return path


def load_valid(path: Path) -> dict | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(d.get("C_D"), float) and "converged" in d:
        return d
    return None


def solve(name: str, level: int, *, runner=None, route: str = "A", force: bool = False,
          geometry=None, attempts: int = 3, **opts) -> dict:
    """``_solve`` with retries on transient Docker errors (a slow ``docker inspect`` under
    load raised ``TimeoutExpired`` once); every attempt starts the case from scratch."""
    import subprocess

    for i in range(attempts):
        try:
            return _solve(name, level, runner=runner, route=route, force=force,
                          geometry=geometry, **opts)
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            print(f"[retry] {name}: attempt {i + 1} failed: {type(exc).__name__}: "
                  f"{str(exc)[:200]}", flush=True)
            if i == attempts - 1:
                raise
            time.sleep(60)
    raise AssertionError("unreachable")


def _solve(name: str, level: int, *, runner=None, route: str = "A", force: bool = False,
           geometry=None, **opts) -> dict:
    """Write, mesh and solve one case (resumable by ``name``)."""
    from geomcap.discretize import openfoam

    out = RESULTS / f"{name}.json"
    if not force:
        d = load_valid(out)
        if d is not None:
            print(f"[skip] {name}: result exists (C_D {d['C_D']:.6f})", flush=True)
            return d
    if geometry is None:
        from geomcap.shapes import CylinderChannel

        geometry = CylinderChannel(NOMINAL)
    case = CASES / name
    t0 = time.perf_counter()
    openfoam.write_case(geometry, case, level=level, route=route, **opts)
    mesh = openfoam.mesh_case(case, runner)
    if not mesh["ok"]:
        raise RuntimeError(f"{name}: meshing failed: "
                           f"{ {k: mesh.get(k) for k in ('exit_code', 'error')} }")
    res = openfoam.run_case(case, runner)
    res["total_wall_time_s"] = time.perf_counter() - t0
    res["mesh_wall_time_s"] = mesh["wall_time_s"]
    res["checkmesh"] = {k: mesh.get(k) for k in mesh
                        if k not in ("log_paths", "wall_time_s", "exit_code")}
    res["name"] = name
    res["case_dir"] = rel(case)
    res["log_paths"] = [rel(p) for p in res.get("log_paths", [])]
    res["options"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in opts.items()}
    write_json(out, res)
    print(f"[done] {name}: C_D {res['C_D']:.6f} C_L {res['C_L']:.6f} it {res['iterations']} "
          f"conv {res['converged']} wall {res['total_wall_time_s']:.0f}s", flush=True)
    return res


# --- convergence analysis ----------------------------------------------------------------
def triplet(f1: float, f2: float, f3: float, r: float = 2.0, fs: float = 1.25) -> dict:
    """Observed order, Richardson value and GCI from coarse f1, medium f2, fine f3
    (constant ratio r). GCI after Roache (1998): GCI_fine = Fs |e21| / (r^p - 1), with
    e21 = (f3 - f2) / f3 relative, Fs = 1.25 for a three-grid study."""
    e32, e21 = f2 - f1, f3 - f2
    out = {"coarse": f1, "medium": f2, "fine": f3, "r": r, "Fs": fs,
           "d_coarse_medium": e32, "d_medium_fine": e21,
           "monotone": bool(e32 * e21 > 0 and abs(e21) < abs(e32))}
    if e32 * e21 <= 0 or e21 == 0:
        out.update(p=None, richardson=None, gci_fine_rel=None, gci_medium_rel=None,
                   asymptotic_ratio=None, note="oscillatory or stalled: no order")
        return out
    p = math.log(abs(e32 / e21)) / math.log(r)
    rich = f3 + e21 / (r**p - 1.0)
    gci_f = fs * abs(e21 / f3) / (r**p - 1.0)
    gci_m = fs * abs(e32 / f2) / (r**p - 1.0)
    out.update(p=p, richardson=rich, gci_fine_rel=gci_f, gci_medium_rel=gci_m,
               gci_fine_abs=gci_f * abs(f3),
               asymptotic_ratio=gci_m / (r**p * gci_f))
    return out


def load_json_or_none(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
