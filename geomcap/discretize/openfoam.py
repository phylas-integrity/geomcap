"""OpenFOAM case writing and running (owner: L4).

The ONLY module (with L4's ``discretize/foam_*.py`` helpers) allowed to import foamlib or
classy_blocks. All solver execution goes through a ``Runner`` (spec Part B section 4).

FROZEN signatures (CONTRACT §5.4):

    class Runner(Protocol): name, flavour, version,
        run(case_dir, argv, log_path, timeout=None) -> int
    get_runner() -> Runner | None                      # docker -> wsl -> None; cached
    write_case(geometry, case_dir, level=1, route="A", **opts) -> Path
    mesh_case(case_dir, runner=None) -> dict           # ok, check_mesh_failed, n_cells, log_paths
    run_case(case_dir, runner=None) -> dict            # C_D, C_L, final_residuals, iterations,
                                                       # converged, wall_time_s, log_paths, ...

Typical use (L5)::

    from geomcap.discretize import openfoam
    g = CylinderChannel(theta)
    openfoam.write_case(g, case_dir, level=1)          # Route A, middle level
    res = openfoam.run_case(case_dir)                  # meshes if needed, solves, parses
    res["C_D"], res["converged"]

Route A (``CylinderChannel``): classy_blocks O-grid, see ``foam_blocks``. Route B
(``Naca4``): blockMesh + snappyHexMesh around ``geometry.to_stl`` in a 3D slab, then
``extrudeMesh`` to one cell thick with ``front``/``back`` ``empty``, see ``foam_snappy``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from geomcap.discretize import foam_case, foam_parse
from geomcap.discretize.foam_runner import (  # noqa: F401  (re-exported)
    DockerRunner,
    Runner,
    WslRunner,
    docker_runner,
    get_runner,
    probe_log,
)

__all__ = ["Runner", "DockerRunner", "WslRunner", "get_runner", "docker_runner", "probe_log",
           "write_case",
           "mesh_case", "run_case", "solve_cd"]

ALLMESH = "Allmesh"
ALLSOLVE = "Allsolve"
SCRIPT_HEAD = '#!/bin/bash\ncd "$(dirname "$0")" || exit 1\n'


def solve_script(solver: str, window: int = foam_case.CD_WINDOW,
                 cd_tol: float = foam_case.CD_CHANGE_TOL,
                 max_chunks: int = foam_case.MAX_EXTEND_CHUNKS,
                 coeff_file: str = "coefficient.dat") -> str:
    """Phase 1: solve until residualControl (or max_iter). Phase 2: continue in chunks of
    ``window`` iterations with residualControl removed until max - min of C_D over the last
    ``window`` iterations is below ``cd_tol`` (at most ``max_chunks`` chunks). So at least
    ``window`` iterations always follow phase 1 and the window criterion is evaluable;
    ``coeff_file`` is the forceCoeffs output name (openfoam.org: ``forceCoeffs.dat``);
    ``run_case`` re-evaluates the full criterion in Python. Dictionaries are restored."""
    return SCRIPT_HEAD + rf"""for f in system/controlDict system/fvSolution; do
  if [ -f "$f.geomcap" ]; then cp "$f.geomcap" "$f"; else cp "$f" "$f.geomcap"; fi
done
rm -rf postProcessing log.{solver} log.{solver}.extend
find . -maxdepth 1 -regextype posix-extended -regex './[0-9]+(\.[0-9]+)?' ! -name 0 \
  -exec rm -rf {{}} +
{solver} > log.{solver} 2>&1 || exit $?
latest() {{ foamListTimes -latestTime -noFunctionObjects 2>/dev/null | tail -n 1; }}
cd_change() {{
  local files col
  files=$(ls -d postProcessing/forceCoeffs/*/ | sed 's|.*/\([^/]*\)/$|\1|' | sort -g \
          | sed 's|^|postProcessing/forceCoeffs/|; s|$|/{coeff_file}|')
  col=$(grep -h '^# *Time' $files | head -n 1 \
        | awk '{{for (i = 2; i <= NF; i++) if ($i == "Cd") print i - 1}}')
  cat $files | grep -v '^#' | tail -n {window + 1} \
    | awk -v c="$col" 'NR == 1 {{mn = $c; mx = $c}} {{if ($c < mn) mn = $c; if ($c > mx) mx = $c}}
                       END {{if (NR < {window + 1}) print "inf"; else printf "%.6e\n", mx - mn}}'
}}
foamDictionary system/fvSolution -entry SIMPLE/residualControl -remove > /dev/null
foamDictionary system/controlDict -entry writeInterval -set {window} > /dev/null
code=0
for chunk in $(seq 1 {max_chunks}); do
  N=$(latest)
  case "$N" in ''|*[!0-9]*) echo "cannot determine latest time: '$N'"; code=3; break;; esac
  foamDictionary system/controlDict -entry endTime -set $((N + {window})) > /dev/null
  {solver} >> log.{solver}.extend 2>&1 || {{ code=$?; break; }}
  d=$(cd_change)
  echo "geomcap: chunk $chunk end $((N + {window})) C_D change over last {window} = $d"
  if [ "$d" != inf ] && awk -v x="$d" 'BEGIN {{exit !(x < {cd_tol!r})}}'; then break; fi
done
for f in system/controlDict system/fvSolution; do cp "$f.geomcap" "$f"; done
exit $code
"""


def _require_runner(runner):
    runner = runner if runner is not None else get_runner()
    if runner is None:
        raise RuntimeError("no OpenFOAM runner backend available: "
                           + "; ".join(probe_log()))
    return runner


# --- case writing ------------------------------------------------------------------
def _block_spec(level: int, overrides):
    """``foam_blocks.LevelSpec`` for ``level``, with optional field overrides (dict)."""
    from geomcap.discretize import foam_blocks

    if overrides is None:
        return foam_blocks.level_spec(level)
    if isinstance(overrides, foam_blocks.LevelSpec):
        return overrides
    return foam_blocks.level_spec(level, **dict(overrides))


def write_case(geometry, case_dir, level: int = 1, route: str = "A", **opts) -> Path:
    """Write a complete case (runs nothing). Returns ``case_dir``.

    Options (keyword): ``max_iter`` (default by level), ``residual_control``
    (simpleFoam stop tolerance, default 1e-8), ``div_scheme`` (tuple of tokens),
    ``grad_scheme`` (tuple, default ``("Gauss", "linear")``), ``flavour`` (default
    ``"openfoam.com"``), and for route B ``stl_h``. Study-only route A option:
    ``block_spec``, a dict of ``foam_blocks.LevelSpec`` field overrides (``n_c``, ``n_r``,
    ``n_d``, ``g_r``, ``g_d``) applied to ``level_spec(level)``; levels 3 and 4 are
    accepted (``foam_blocks.EXTENDED_LEVELS``). Defaults are those of the v0.1.0 gates.
    """
    case_dir = Path(case_dir)
    route = route.upper()
    if case_dir.exists() and any(case_dir.iterdir()):
        if not (case_dir / "geomcap_case.json").exists():
            raise FileExistsError(f"{case_dir} is not empty and is not a geomcap case")
        import shutil

        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    flavour = opts.get("flavour", "openfoam.com")
    theta = [float(v) for v in np.asarray(geometry.theta)]
    w = float(geometry.w)
    if route == "A":
        from geomcap.discretize import foam_blocks

        spec = _block_spec(level, opts.get("block_spec"))
        foam_blocks.write_block_mesh_dict(theta, level, w,
                                          case_dir / "system" / "blockMeshDict", spec)
        cofr = theta[:2]
        inlet_y = foam_blocks.inlet_face_centres_y(level, spec)
        n_cells_expected = foam_blocks.n_cells(level, spec)
        force_ref = {"mag_u": 0.2, "l_ref": 0.1}
        walls_bc = "noSlip"
        mesh_script = ("set -e\n"
                       "blockMesh > log.blockMesh 2>&1\n"
                       "checkMesh > log.checkMesh 2>&1 || true\n")
    elif route == "B":
        from geomcap.discretize import foam_snappy

        info = foam_snappy.write_route_b(geometry, case_dir, level=level,
                                         stl_h=opts.get("stl_h"))
        cofr = (0.25, 0.0)
        inlet_y = info["inlet_y"]
        n_cells_expected = None
        mesh_script = foam_snappy.MESH_SCRIPT
        force_ref = {"mag_u": foam_snappy.U_INF, "l_ref": foam_snappy.CHORD}
        walls_bc = "slip"
    else:
        raise ValueError(f"route must be 'A' or 'B', got {route!r}")

    max_iter = int(opts.get("max_iter", foam_case.DEFAULT_MAX_ITER.get(level, 8000)))
    foam_case.write_system(
        case_dir, w=w, cofr=cofr, max_iter=max_iter,
        residual_control=float(opts.get("residual_control",
                                        foam_case.DEFAULT_RESIDUAL_CONTROL)),
        div_scheme=tuple(opts.get("div_scheme",
                                  ("bounded", "Gauss", "linearUpwind", "grad(U)"))),
        grad_scheme=tuple(opts.get("grad_scheme", ("Gauss", "linear"))),
        flavour=flavour, **force_ref,
        u_relax=float(opts.get("u_relax", foam_case.DEFAULT_U_RELAX)),
        n_non_orth=int(opts.get("n_non_orth", foam_case.DEFAULT_N_NON_ORTH)),
    )
    foam_case.write_constant(case_dir, flavour)
    if route == "B":
        from geomcap.discretize import foam_snappy

        foam_snappy.finish_route_b(case_dir)
    foam_case.write_fields(case_dir, inlet_y, walls=walls_bc,
                           u_inf=force_ref["mag_u"])
    foam_case.write_text_lf(case_dir / ALLMESH, SCRIPT_HEAD + mesh_script)
    solver = "foamRun" if flavour == "openfoam.org" else "simpleFoam"
    foam_case.write_text_lf(case_dir / ALLSOLVE, solve_script(
        solver, coeff_file="forceCoeffs.dat" if flavour == "openfoam.org"
        else "coefficient.dat"))
    foam_case.write_meta(case_dir, {
        "route": route, "level": int(level), "theta": theta, "w": w,
        "geometry": type(geometry).__name__, "flavour": flavour, "max_iter": max_iter,
        "n_cells_expected": n_cells_expected, "solver": solver, **force_ref,
        **({"block_spec": dict(opts["block_spec"]) if isinstance(opts["block_spec"], dict)
            else vars(opts["block_spec"])} if opts.get("block_spec") is not None else {}),
    })
    return case_dir


# --- meshing -----------------------------------------------------------------------
def mesh_case(case_dir, runner=None, *, timeout: float = 3600.0) -> dict:
    """Run the mesh script (blockMesh [+ snappy/extrude] + checkMesh), parse checkMesh,
    and rewrite the inlet list of ``0/U`` from the real inlet face centres."""
    case_dir = Path(case_dir).resolve()
    runner = _require_runner(runner)
    meta = foam_case.read_meta(case_dir)
    t0 = time.perf_counter()
    code = runner.run(case_dir, ["bash", ALLMESH], case_dir / "log.Allmesh", timeout=timeout)
    wall = time.perf_counter() - t0
    logs = sorted(str(p) for p in case_dir.glob("log.*"))
    cm_log = case_dir / "log.checkMesh"
    out: dict = {"exit_code": code, "wall_time_s": wall, "log_paths": logs}
    if not cm_log.exists():
        out.update(ok=False, check_mesh_failed=-1, n_cells=0,
                   error=f"no log.checkMesh (exit {code})")
        return out
    cm = foam_parse.parse_check_mesh(cm_log.read_text(encoding="utf-8", errors="replace"))
    out.update(cm)
    out["ok"] = bool(cm["ok"] and code == 0)
    # inlet profile from the real face centres (ordering = polyMesh patch order)
    centres = foam_parse.patch_face_centres(case_dir, "inlet")
    analytic = None
    if meta["route"] == "A":
        from geomcap.discretize import foam_blocks

        analytic = foam_blocks.inlet_face_centres_y(
            meta["level"], _block_spec(meta["level"], meta.get("block_spec")))
    if meta["route"] == "A":
        foam_case.rewrite_inlet(case_dir, centres[:, 1])
    out["n_inlet_faces"] = int(len(centres))
    out["inlet_x_max_abs"] = float(np.abs(centres[:, 0]).max())
    if analytic is not None and len(analytic) == len(centres):
        out["inlet_analytic_max_dev_sorted"] = float(
            np.abs(np.sort(analytic) - np.sort(centres[:, 1])).max())
        out["inlet_analytic_same_order"] = bool(
            np.allclose(analytic, centres[:, 1], atol=1e-9))
    meta.update(meshed=True, n_cells=out["n_cells"])
    foam_case.write_meta(case_dir, meta)
    (case_dir / "geomcap_mesh.json").write_text(json.dumps(out, indent=2) + "\n",
                                                encoding="utf-8", newline="\n")
    return out


# --- solving -----------------------------------------------------------------------
def convergence(cd: np.ndarray, final_residuals: dict, *,
                window: int = foam_case.CD_WINDOW, res_tol: float = foam_case.RESIDUAL_TOL,
                cd_tol: float = foam_case.CD_CHANGE_TOL) -> dict:
    """Spec criterion: all final initial residuals < 1e-6 AND C_D change < 1e-6 over the
    last ``window`` iterations (max - min of the C_D history in that window)."""
    res_ok = bool(final_residuals) and all(v < res_tol for v in final_residuals.values())
    if len(cd) >= window + 1:
        tail = cd[-(window + 1):]
        cd_change = float(tail.max() - tail.min())
    else:
        cd_change = float("inf")
    return {"residuals_ok": res_ok, "cd_change_last_window": cd_change,
            "cd_ok": cd_change < cd_tol, "converged": bool(res_ok and cd_change < cd_tol)}


def run_case(case_dir, runner=None, *, timeout: float = 4 * 3600.0) -> dict:
    """Mesh if needed, run the steady solver, parse residuals and force coefficients."""
    case_dir = Path(case_dir).resolve()
    runner = _require_runner(runner)
    meta = foam_case.read_meta(case_dir)
    t0 = time.perf_counter()
    mesh_info = None
    if not meta.get("meshed") or not (case_dir / "constant" / "polyMesh" / "faces").exists():
        mesh_info = mesh_case(case_dir, runner)
        if not mesh_info["ok"]:
            raise RuntimeError(f"meshing failed for {case_dir}: {mesh_info}")
        meta = foam_case.read_meta(case_dir)
    solver = meta.get("solver", "simpleFoam")
    t1 = time.perf_counter()
    code = runner.run(case_dir, ["bash", ALLSOLVE], case_dir / "log.Allsolve",
                      timeout=timeout)
    t2 = time.perf_counter()
    def _read(name):
        q = case_dir / name
        return q.read_text(encoding="utf-8", errors="replace") if q.exists() else ""

    sl1 = foam_parse.parse_solver_log(_read(f"log.{solver}"))
    text2 = _read(f"log.{solver}.extend")
    sl2 = foam_parse.parse_solver_log(text2)
    last = sl2 if sl2["iterations"] else sl1
    final = {k: v for k, v in last["final_residuals"].items() if k in ("Ux", "Uy", "Uz", "p")}
    coeffs = foam_parse.read_force_coeffs(case_dir)
    cd, cl = coeffs["Cd"], coeffs["Cl"]
    conv = convergence(cd, final)
    exec_times = [float(x) for t in (_read(f"log.{solver}"), text2)
                  for x in re.findall(r"ExecutionTime = ([0-9.eE+]+) s", t)[-1:]]
    fatal = sl1["fatal"] or sl2["fatal"]
    sl = {"iterations": last["iterations"],
          "residual_control_converged": sl1["residual_control_converged"],
          "phase1_iterations": sl1["iterations"]}
    res = {
        "C_D": float(cd[-1]),
        "C_L": float(cl[-1]),
        "final_residuals": final,
        "iterations": int(sl["iterations"]),
        "converged": bool(conv["converged"] and code == 0 and not fatal),
        **{k: v for k, v in conv.items() if k != "converged"},
        "residual_control_converged": sl["residual_control_converged"],
        "phase1_iterations": sl["phase1_iterations"],
        "exit_code": code,
        "wall_time_s": t2 - t0,
        "solve_wall_time_s": t2 - t1,
        "solver_execution_time_s": float(sum(exec_times)) if exec_times else None,
        "n_cells": meta.get("n_cells"),
        "log_paths": sorted(str(p) for p in case_dir.glob("log.*")),
        "flavour": runner.flavour,
        "version": runner.version,
        "backend": runner.name,
        "route": meta["route"],
        "level": meta["level"],
        "theta": meta["theta"],
    }
    if mesh_info is not None:
        res["mesh"] = {k: mesh_info[k] for k in ("ok", "check_mesh_failed", "n_cells")}
    (case_dir / "geomcap_result.json").write_text(json.dumps(res, indent=2) + "\n",
                                                  encoding="utf-8", newline="\n")
    return res


def solve_cd(geometry, case_dir, level: int = 1, runner=None, **opts) -> dict:
    """Convenience for L5: ``write_case`` (route A) then ``run_case``."""
    write_case(geometry, case_dir, level=level, route="A", **opts)
    return run_case(case_dir, runner)
