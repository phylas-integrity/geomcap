"""Gmsh subprocess worker (owner: L3). The ONLY module allowed to ``import gmsh``.

Invocation (from surface.py / volume.py, never in-process):

    [sys.executable, "-m", "geomcap.discretize.gmsh_worker", "--job", <job.json>]

Job JSON (FROZEN keys; L3 may add optional keys):

    {"step": str,            # input STEP path
     "out": str,             # output .msh path (physical names kept)
     "dim": 2 | 3,           # 2 = surface triangulation, 3 = tetrahedra
     "h": float,             # target size (MeshSizeMax), metres
     "h_min": float | null,  # optional MeshSizeMin
     "kind": "tet",
     "patch_rules": [PatchRule.to_dict(), ...]}

Optional keys added by L3:

    "occ_target_unit": str   # Gmsh ``Geometry.OCCTargetUnit``; default "M": coordinates
                             # come back in SI metres whatever length unit the STEP
                             # declares (L1's write_step declares metres; L3-002)
    "num_threads": int       # Gmsh General.NumThreads (default 1: shared machine)
    "algorithm": int         # Gmsh Mesh.Algorithm (2D), default 6 (Frontal-Delaunay)
    "algorithm3d": int       # Gmsh Mesh.Algorithm3D, default 1 (Delaunay)

Optional opt-in keys (CFD accuracy study, ``docs/decisions/cfd-accuracy.md``); when a key
is absent the Gmsh default is left untouched:

    "optimize": int              # Gmsh Mesh.Optimize (tet optimiser; Gmsh default 1)
    "optimize_netgen": int       # Gmsh Mesh.OptimizeNetgen (Gmsh default 0)
    "optimize_threshold": float  # Gmsh Mesh.OptimizeThreshold (Gmsh default 0.3)

Output: ``out`` (binary MSH 2.2, D-015) with one physical group per patch name (tag =
``patch_tag(name)``, see geomcap/core/mesh.py) plus the volume group ``domain`` (tag 100)
when dim == 3, readable by ``geomcap.core.mesh.read_mesh``. Surfaces that match no rule
go to a physical group named ``_untagged`` so they are never silently dropped. With no
rules at all and dim == 2, every surface goes to ``domain`` (tag 100). The report
``<out>.report.json`` has keys "ok", "n_nodes", "n_elements", "untagged_faces",
"gmsh_version", "wall_time_s", "log", plus "faces" (per B-rep face: tag, patch, number of
sample points), "n_volumes", "n_surfaces", "occ_target_unit", "error".
Exit code 0 iff ok. Entry point guarded by ``if __name__ == "__main__"`` (Windows spawn).

Face classification follows docs/CONTRACT.md §4: the sample points of a face are all its
vertices, the midpoint (in parameter space) of every bounding curve, and the point at the
face's mid-parameter; ``classify_face`` picks the first rule that all of them satisfy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from geomcap.core.mesh import PatchRule, classify_face, patch_tag
from geomcap.core.types import DOMAIN_NAME, DOMAIN_TAG, UNTAGGED

#: opt-in job keys -> Gmsh options (absent key: Gmsh default left untouched)
OPTIMIZE_OPTIONS = {"optimize": "Mesh.Optimize", "optimize_netgen": "Mesh.OptimizeNetgen",
                    "optimize_threshold": "Mesh.OptimizeThreshold"}


def _face_sample_points(gmsh, tag: int) -> list[list[float]]:
    """Vertices, bounding-curve midpoints and the mid-parameter point of surface ``tag``."""
    pts: list[list[float]] = []
    for d, t in gmsh.model.getBoundary([(2, tag)], combined=False, oriented=False,
                                       recursive=True):
        if d == 0:
            pts.append(list(gmsh.model.getValue(0, abs(t), [])))
    for d, t in gmsh.model.getBoundary([(2, tag)], combined=False, oriented=False):
        if d == 1:
            lo, hi = gmsh.model.getParametrizationBounds(1, abs(t))
            pts.append(list(gmsh.model.getValue(1, abs(t), [0.5 * (lo[0] + hi[0])])))
    lo, hi = gmsh.model.getParametrizationBounds(2, tag)
    mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
    pts.append(list(gmsh.model.getValue(2, tag, mid)))
    return pts


def run_job(job: dict) -> dict:
    """Run one meshing job in this process (call only from the worker process)."""
    import gmsh

    t0 = time.perf_counter()
    out = Path(job["out"])
    report: dict = {"ok": False, "n_nodes": 0, "n_elements": 0, "untagged_faces": [],
                    "gmsh_version": getattr(gmsh, "__version__", ""), "wall_time_s": 0.0,
                    "log": [], "faces": [], "n_volumes": 0, "n_surfaces": 0,
                    "occ_target_unit": job.get("occ_target_unit", "M"), "error": None,
                    "job": job}
    dim = int(job["dim"])
    rules = [PatchRule.from_dict(r) for r in job.get("patch_rules", [])]
    gmsh.initialize(["-noenv"], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.logger.start()
        gmsh.option.setNumber("General.NumThreads", int(job.get("num_threads", 1)))
        gmsh.option.setString("Geometry.OCCTargetUnit", report["occ_target_unit"])
        gmsh.model.add("geomcap")
        gmsh.model.occ.importShapes(str(Path(job["step"])))
        gmsh.model.occ.synchronize()

        vols = [t for _, t in gmsh.model.getEntities(3)]
        surfs = [t for _, t in gmsh.model.getEntities(2)]
        report["n_volumes"], report["n_surfaces"] = len(vols), len(surfs)
        if not surfs:
            raise RuntimeError("STEP contains no surfaces")
        if dim == 3 and not vols:
            raise RuntimeError("dim=3 requested but the STEP contains no volume "
                               "(open shell?)")

        groups: dict[str, list[int]] = {}
        for s in surfs:
            pts = _face_sample_points(gmsh, s)
            name = classify_face(pts, rules) if rules else None
            if rules and name is None:
                name = UNTAGGED
                report["untagged_faces"].append(s)
            report["faces"].append({"tag": s, "patch": name, "n_samples": len(pts)})
            if name is not None:
                groups.setdefault(name, []).append(s)
        names = list(groups)
        for name, tags in groups.items():
            gmsh.model.addPhysicalGroup(2, tags, tag=patch_tag(name, names), name=name)
        if dim == 3:
            gmsh.model.addPhysicalGroup(3, vols, tag=DOMAIN_TAG, name=DOMAIN_NAME)
        elif not rules:
            gmsh.model.addPhysicalGroup(2, surfs, tag=DOMAIN_TAG, name=DOMAIN_NAME)

        gmsh.option.setNumber("Mesh.MeshSizeMax", float(job["h"]))
        if job.get("h_min") is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMin", float(job["h_min"]))
        gmsh.option.setNumber("Mesh.Algorithm", int(job.get("algorithm", 6)))
        gmsh.option.setNumber("Mesh.Algorithm3D", int(job.get("algorithm3d", 1)))
        for key, opt in OPTIMIZE_OPTIONS.items():
            if job.get(key) is not None:
                gmsh.option.setNumber(opt, float(job[key]))
        gmsh.model.mesh.generate(dim)

        _, node_tags, _ = gmsh.model.mesh.getNodes()
        report["n_nodes"] = len(node_tags)
        types, etags, _ = gmsh.model.mesh.getElements(dim)
        report["n_elements"] = int(sum(len(e) for e in etags))
        if report["n_elements"] == 0:
            raise RuntimeError(f"Gmsh produced no dim-{dim} elements")

        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out))
        report["ok"] = True
    except Exception as exc:  # reported, never swallowed: exit code is non-zero
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        try:
            report["log"] = list(gmsh.logger.get())[-200:]
            gmsh.logger.stop()
        finally:
            gmsh.finalize()
    report["wall_time_s"] = time.perf_counter() - t0
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the job JSON given by ``--job``; write ``<out>.report.json``; exit 0 iff ok."""
    ap = argparse.ArgumentParser(prog="python -m geomcap.discretize.gmsh_worker")
    ap.add_argument("--job", required=True, type=Path, help="job JSON path")
    args = ap.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    report = run_job(job)
    rpath = Path(str(job["out"]) + ".report.json")
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
