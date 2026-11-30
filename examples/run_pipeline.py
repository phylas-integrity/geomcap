"""Whole geomcap chain for ``CylinderChannel`` at nominal theta -> ``runs/pipeline/``.

    uv run python examples/run_pipeline.py [--h 0.005] [--level 1] [--skip-openfoam]

Stages (each one fails loudly: a failed check raises, the manifest records the failing
stage, and the process exits non-zero):

1. ``cad``      STEP of the solid and of the fluid domain, STL of the solid (L1).
2. ``surface``  Gmsh triangle mesh of the solid, watertight/manifold check (L3).
3. ``volume``   Gmsh tet mesh of the fluid domain, all six patches non-empty, no untagged
                face, no inverted tet (L3).
4. ``openfoam`` Route A case at ``--level`` (default 1, the middle level), meshed and
                solved via ``run_case`` (L4); the result JSON is ``case/geomcap_result.json``.
                Needs an OpenFOAM runner (Docker image ``foam_runner.DEFAULT_IMAGE``,
                ``opencfd/openfoam-default:2512`` pinned by digest).
5. ``glb``      GLB of the ``body`` patch with the wall pressure ``p`` (kinematic, m^2/s^2)
                as a per-vertex field (``discretize.foam_fields.read_patch_field`` +
                ``patch_surface`` + ``write_glb``).

``--skip-openfoam`` marks stages 4 and 5 as ``"skipped"`` in the manifest (explicitly, not
as passed). ``runs/pipeline/manifest.json`` lists every artefact and the key numbers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np


class StageError(RuntimeError):
    """A stage ran but its output failed a check."""


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, allow_nan=True) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def _patch_counts(mesh) -> dict[str, int]:
    return {k: int(sum(a.shape[0] for a in v.values())) for k, v in mesh.patches.items()}


# --- stages ---------------------------------------------------------------------------
def stage_cad(geo, out: Path, h_stl: float) -> dict:
    solid_step = geo.to_step(out / "solid.step", domain="solid")
    fluid_step = geo.to_step(out / "fluid.step", domain="fluid")
    stl = geo.to_stl(out / "solid.stl", h_stl, domain="solid")
    for p in (solid_step, fluid_step, stl):
        if not p.is_file() or p.stat().st_size == 0:
            raise StageError(f"missing or empty CAD export: {p}")
    return {"artifacts": {"solid_step": solid_step, "fluid_step": fluid_step,
                          "solid_stl": stl},
            "stl_linear_deflection_m": h_stl}


def stage_surface(geo, out: Path, solid_step: Path, h: float) -> dict:
    from geomcap.discretize import surface

    msh = out / "solid_surface.msh"
    mesh = surface.surface_mesh(solid_step, h, patch_rules=geo.patch_rules("solid"),
                                out_path=msh)
    chk = surface.check_surface(mesh)
    if not (chk.get("watertight") and chk.get("manifold")):
        raise StageError(f"solid surface mesh not watertight/manifold: {chk}")
    return {"artifacts": {"solid_surface_msh": msh},
            "h": h, "n_points": int(mesh.points.shape[0]),
            "n_triangles": int(mesh.cells["triangle"].shape[0]),
            "patch_faces": _patch_counts(mesh), "check_surface": chk}


def stage_volume(geo, out: Path, fluid_step: Path, h: float) -> dict:
    from geomcap.core.types import PATCH_NAMES, UNTAGGED
    from geomcap.discretize import volume

    msh = out / "fluid_volume.msh"
    report: dict = {}
    mesh = volume.volume_mesh(fluid_step, h, "tet", geo.patch_rules("fluid"), out_path=msh,
                              report=report)
    counts = _patch_counts(mesh)
    q = volume.mesh_quality(mesh)
    problems = []
    if counts.get(UNTAGGED, 0):
        problems.append(f"{counts[UNTAGGED]} untagged boundary faces")
    empty = [p for p in PATCH_NAMES if counts.get(p, 0) == 0]
    if empty:
        problems.append(f"empty/missing patches {empty}")
    if int(q.get("n_inverted", 0)) > 0:
        problems.append(f"{q['n_inverted']} inverted tets")
    if problems:
        raise StageError("; ".join(problems))
    return {"artifacts": {"fluid_volume_msh": msh},
            "h": h, "route": report.get("route"), "n_points": int(mesh.points.shape[0]),
            "n_tets": int(mesh.cells["tetra"].shape[0]), "patch_faces": counts,
            "quality": q}


def stage_openfoam(geo, out: Path, level: int, runner) -> dict:
    from geomcap.discretize import openfoam as of

    case = Path(of.write_case(geo, out / "case", level=level, route="A"))
    mesh_info = of.mesh_case(case, runner=runner)
    if not mesh_info.get("ok") or int(mesh_info.get("check_mesh_failed", 1)) != 0:
        raise StageError(f"mesh_case not clean: ok={mesh_info.get('ok')} "
                         f"check_mesh_failed={mesh_info.get('check_mesh_failed')}")
    res = of.run_case(case, runner=runner)
    result_json = case / "geomcap_result.json"
    if not res.get("converged"):
        raise StageError(f"run_case did not converge: iterations={res.get('iterations')} "
                         f"residuals={res.get('final_residuals')} "
                         f"cd_change={res.get('cd_change_last_window')}")
    if not result_json.is_file():
        raise StageError(f"run_case wrote no {result_json}")
    keep = ("C_D", "C_L", "converged", "iterations", "final_residuals",
            "cd_change_last_window", "n_cells", "wall_time_s", "solver_execution_time_s",
            "flavour", "version", "backend", "route", "level", "theta")
    return {"artifacts": {"case_dir": case, "result_json": result_json,
                          "mesh_json": case / "geomcap_mesh.json"},
            "check_mesh_failed": int(mesh_info["check_mesh_failed"]),
            "n_cells": int(mesh_info["n_cells"]),
            "result": {k: res[k] for k in keep if k in res}}


def stage_glb(geo, out: Path, case: Path) -> dict:
    from geomcap.discretize.foam_fields import read_patch_field
    from geomcap.viz.fields import patch_surface
    from geomcap.viz.gltf import read_glb, write_glb

    points, faces, pvals, tdir = read_patch_field(case, "body", "p")
    mesh = patch_surface(points, faces, {"p": pvals}, patch_name="body")
    p_vertex = np.asarray(mesh.point_data["p"])
    if not np.all(np.isfinite(p_vertex)):
        raise StageError("non-finite vertex pressure on body")
    glb = write_glb(mesh, out / "body_p.glb", {"p": p_vertex})
    P, _, F = read_glb(glb)
    geom_err = float(np.abs(P - mesh.points).max())
    field_err = float(np.abs(F["p"] - p_vertex).max())
    if geom_err > 1e-6 or field_err > 1e-6:
        raise StageError(f"GLB round trip error: geometry {geom_err}, p {field_err}")
    return {"artifacts": {"body_glb": glb},
            "time_dir": tdir.name, "n_body_faces": len(faces),
            "n_vertices": int(mesh.points.shape[0]),
            "p_face_min": float(pvals.min()), "p_face_max": float(pvals.max()),
            "p_units": "m^2/s^2 (kinematic)",
            "round_trip_max_abs_err": {"geometry": geom_err, "p": field_err}}


# --- driver ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--h", type=float, default=None,
                    help="Gmsh element size (m) for both meshes; default: shape default_h")
    ap.add_argument("--level", type=int, default=1, choices=(0, 1, 2),
                    help="Route A refinement level (default 1 = middle)")
    ap.add_argument("--skip-openfoam", action="store_true",
                    help="skip the solve and the GLB (recorded as skipped)")
    args = ap.parse_args(argv)

    from geomcap.core import runs_dir
    from geomcap.shapes import CylinderChannel

    geo = CylinderChannel()
    h = float(args.h) if args.h is not None else float(geo.default_h)
    out = runs_dir() / "pipeline"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest: dict = {
        "shape": "CylinderChannel",
        "theta": dict(zip(geo.space.names, (float(v) for v in geo.theta), strict=True)),
        "w": float(geo.w), "h": h, "level": args.level, "started": _now(),
        "status": "running", "stages": {}, "artifacts": {}, "key_numbers": {},
    }
    mpath = out / "manifest.json"
    _write_json(mpath, manifest)

    def run(name, fn, *a):
        print(f"[pipeline] {name} ...", flush=True)
        t0 = time.perf_counter()
        manifest["stages"][name] = {"status": "running"}
        try:
            info = fn(*a)
        except Exception as exc:
            manifest["stages"][name] = {"status": "failed",
                                        "error": f"{type(exc).__name__}: {exc}",
                                        "traceback": traceback.format_exc(),
                                        "wall_time_s": time.perf_counter() - t0}
            manifest.update(status="failed", failed_stage=name, finished=_now())
            _write_json(mpath, manifest)
            print(f"[pipeline] FAILED in stage {name}: {exc}", file=sys.stderr, flush=True)
            raise
        info["status"] = "ok"
        info["wall_time_s"] = time.perf_counter() - t0
        manifest["stages"][name] = info
        manifest["artifacts"].update(info.get("artifacts", {}))
        _write_json(mpath, manifest)
        print(f"[pipeline] {name} ok ({info['wall_time_s']:.1f} s)", flush=True)
        return info

    cad = run("cad", stage_cad, geo, out, h / 10.0)
    surf = run("surface", stage_surface, geo, out, cad["artifacts"]["solid_step"], h)
    vol = run("volume", stage_volume, geo, out, cad["artifacts"]["fluid_step"], h)
    kn = manifest["key_numbers"]
    kn["mesh_counts"] = {
        "solid_surface": {"n_points": surf["n_points"], "n_triangles": surf["n_triangles"]},
        "fluid_volume": {"n_points": vol["n_points"], "n_tets": vol["n_tets"],
                         "patch_faces": vol["patch_faces"]},
    }

    if args.skip_openfoam:
        for s in ("openfoam", "glb"):
            manifest["stages"][s] = {"status": "skipped", "reason": "--skip-openfoam"}
    else:
        from geomcap.discretize.openfoam import get_runner

        runner = get_runner()
        if runner is None:
            from geomcap.discretize.foam_runner import probe_log

            manifest["stages"]["openfoam"] = {"status": "failed",
                                              "error": "no OpenFOAM runner",
                                              "probe_log": probe_log()}
            manifest.update(status="failed", failed_stage="openfoam", finished=_now())
            _write_json(mpath, manifest)
            from geomcap.discretize.foam_runner import DEFAULT_IMAGE

            raise SystemExit("no OpenFOAM runner (start Docker Desktop with image "
                             f"{DEFAULT_IMAGE}, or pass --skip-openfoam); "
                             f"probe: {probe_log()}")
        foam = run("openfoam", stage_openfoam, geo, out, args.level, runner)
        r = foam["result"]
        kn.update(C_D=r["C_D"], C_L=r["C_L"], converged=r["converged"],
                  iterations=r["iterations"], cd_change_last_window=r.get("cd_change_last_window"),
                  final_residuals=r.get("final_residuals"))
        kn["mesh_counts"]["openfoam_route_a"] = {"level": args.level, "n_cells": foam["n_cells"],
                                                 "check_mesh_failed": foam["check_mesh_failed"]}
        glb = run("glb", stage_glb, geo, out, foam["artifacts"]["case_dir"])
        kn["mesh_counts"]["body_glb"] = {"n_vertices": glb["n_vertices"],
                                         "n_body_faces": glb["n_body_faces"]}

    manifest.update(status="ok", finished=_now())
    _write_json(mpath, manifest)
    print(json.dumps(_jsonable(kn), indent=1))
    print(f"[pipeline] manifest: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
