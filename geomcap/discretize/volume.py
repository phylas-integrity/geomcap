"""Volume meshing via the Gmsh worker with pytetwild fallback (owner: L3).

FROZEN signatures:

    volume_mesh(step_path, h, kind="tet", patch_rules=(), *, out_path=None,
                fallback=True, timeout=1800.0) -> Mesh
        ``kind="tet"`` (required; L3 may add others). Returns ``cells={"tetra": ...}`` and
        ``patches`` = boundary triangles per rule (dim-2 faces of a dim-3 mesh). Every
        boundary face is tagged; faces matching no rule go under ``UNTAGGED`` and the L3
        gate asserts that key is absent. ``fallback``: if Gmsh fails or the surface is not
        watertight, use ``tetwild_from_surface``.
    tetwild_from_surface(mesh, h, *, patch_rules=()) -> Mesh
        pytetwild tet mesh from a (possibly non-watertight) triangle surface ``Mesh``.
    mesh_quality(mesh) -> dict
        Keys at least: "min_scaled_jacobian" (float), "n_inverted" (int), "volume" (float).

Routing in ``volume_mesh``: (1) Gmsh surface triangulation of the STEP and
``check_surface``; (2) if watertight, Gmsh tetrahedralisation; (3) if (1) is not
watertight, or (2) fails, and ``fallback`` is true, ``tetwild_from_surface`` on the
surface from (1). The route taken is written to ``<out>.route.json`` and, when the
keyword-only ``report`` dict is given, into it (keys "route", "reason", "surface_check",
"worker", ...).

Boundary faces of the final tet mesh are recomputed from the tets (faces with exactly
one tet), wound outward with respect to their tet, and matched to the worker's patch
triangles; any boundary face that no patch contains goes to ``UNTAGGED``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from geomcap.core.mesh import Mesh, PatchRule, classify_face, read_mesh
from geomcap.core.types import UNTAGGED
from geomcap.discretize.mesh_util import (
    MeshingError,
    atomic_replace,
    compact,
    default_out_path,
    row_key_bytes,
    run_worker,
    tet_boundary_faces,
    tet_signed_volumes,
)
from geomcap.discretize.surface import check_surface, surface_mesh


def _assemble(points, tets, patch_faces: dict[str, np.ndarray], rules=(),
              fallback_tag=None) -> tuple[Mesh, dict]:
    """Build the tet ``Mesh``: boundary faces from the tets, labelled from ``patch_faces``
    (name -> triangles) by vertex-set match; unmatched faces are tagged with
    ``fallback_tag(face_points) -> name | None`` if given, else ``UNTAGGED``."""
    tets = np.asarray(tets, dtype=np.int64)
    bnd = tet_boundary_faces(tets)
    bkeys = row_key_bytes(bnd)
    label = np.full(len(bnd), -1, dtype=np.int64)
    names = list(dict.fromkeys(patch_faces))
    key_to_b = {k: i for i, k in enumerate(bkeys)}
    n_off_boundary = 0
    for j, name in enumerate(names):
        for k in row_key_bytes(patch_faces[name]):
            i = key_to_b.get(k)
            if i is None:
                n_off_boundary += 1
            elif label[i] < 0:
                label[i] = j
    n_fallback_tagged = 0
    if fallback_tag is not None:
        for i in np.flatnonzero(label < 0):
            nm = fallback_tag(np.asarray(points)[bnd[i]])
            if nm is not None:
                if nm not in names:
                    names.append(nm)
                label[i] = names.index(nm)
                n_fallback_tagged += 1
    patches = {nm: {"triangle": bnd[label == j]} for j, nm in enumerate(names)
               if (label == j).any()}
    if (label < 0).any():
        patches[UNTAGGED] = {"triangle": bnd[label < 0]}
    pts, cells, patches = compact(points, {"tetra": tets}, patches)
    info = {"n_boundary_faces": int(len(bnd)), "n_untagged": int((label < 0).sum()),
            "n_patch_faces_off_boundary": int(n_off_boundary),
            "n_fallback_tagged": int(n_fallback_tagged)}
    return Mesh(pts, cells, patches), info


def _write_route(out: Path, info: dict) -> None:
    p = Path(str(out) + ".route.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    # atomic: concurrent jobs for the same ``out`` never expose a half-written file
    tmp = p.with_name(f".{p.name}.{os.getpid()}-{os.urandom(4).hex()}.tmp")
    tmp.write_text(json.dumps(info, indent=1, default=str), encoding="utf-8", newline="\n")
    atomic_replace(tmp, p)


def volume_mesh(step_path, h: float, kind: str = "tet", patch_rules=(), *, out_path=None,
                fallback: bool = True, timeout: float = 1800.0, h_min: float | None = None,
                report: dict | None = None, tetwild_options: dict | None = None,
                **worker_options) -> Mesh:
    """Tetrahedral mesh of a STEP solid at target size ``h``.

    ``kind`` must be ``'tet'``. If the Gmsh route fails and ``fallback`` is true, pytetwild is
    used. ``report`` is filled with what happened. Returns a :class:`~geomcap.core.mesh.Mesh`.
    """
    if kind != "tet":
        raise ValueError(f"kind must be 'tet', got {kind!r}")
    step_path = Path(step_path)
    rules = tuple(patch_rules)
    out = Path(out_path) if out_path is not None else default_out_path(step_path, h, 3, rules)
    info: dict = {"step": str(step_path), "h": float(h), "out": str(out)}

    surf_out = out.with_name(out.stem + ".surface.msh")
    srep: dict = {}
    surf = surface_mesh(step_path, h, patch_rules=rules, out_path=surf_out, timeout=timeout,
                        h_min=h_min, report=srep, **worker_options)
    schk = check_surface(surf)
    info["surface_check"] = {k: schk[k] for k in ("watertight", "manifold", "n_triangles",
                                                  "n_boundary_edges", "volume")}
    info["surface_untagged_faces"] = srep.get("untagged_faces")

    def _fallback(reason: str) -> Mesh:
        if not fallback:
            raise MeshingError(f"{reason} and fallback=False", info)
        info["route"], info["reason"] = "pytetwild", reason
        m = tetwild_from_surface(surf, h, patch_rules=rules, report=info,
                                 **(tetwild_options or {}))
        info["n_tets"] = m.n_cells
        _write_route(out, info)
        if report is not None:
            report.update(info)
        return m

    if not schk["watertight"]:
        return _fallback(f"Gmsh surface not watertight "
                         f"({schk['n_boundary_edges']} boundary edges)")
    try:
        wrep = run_worker(step_path, out, 3, h, h_min=h_min, patch_rules=rules,
                          timeout=timeout, **worker_options)
    except MeshingError as exc:
        info["worker_error"] = str(exc)
        return _fallback("Gmsh volume meshing failed")
    info["worker"] = {k: wrep.get(k) for k in ("n_nodes", "n_elements", "untagged_faces",
                                               "gmsh_version", "wall_time_s")}
    raw = read_mesh(out)
    if "tetra" not in raw.cells:
        info["worker_error"] = f"no tetra in {out}: {list(raw.cells)}"
        return _fallback("Gmsh produced no tets")
    pfaces = {n: f["triangle"] for n, f in raw.patches.items() if "triangle" in f}
    m, ainfo = _assemble(raw.points, raw.cells["tetra"], pfaces)
    info.update(ainfo)
    info["route"], info["reason"] = "gmsh", "surface watertight, Gmsh 3D succeeded"
    info["n_tets"] = m.n_cells
    _write_route(out, info)
    if report is not None:
        report.update(info)
    return m


def tetwild_from_surface(mesh: Mesh, h: float, *, patch_rules=(), report: dict | None = None,
                         epsilon_abs: float | None = None, num_threads: int = 2,
                         **tetwild_kw) -> Mesh:
    """fTetWild (pytetwild) tet mesh of a triangle surface, which may have holes.

    ``h`` is the absolute ideal edge length. ``epsilon_abs`` is the envelope (max distance
    of the output boundary from the input surface), default ``h / 10``. Tets come back
    positively oriented: if fTetWild's convention gives negative signed volumes for the
    majority, columns 1 and 2 are swapped for ALL tets (a convention change; any tet still
    non-positive afterwards is genuinely inverted and shows in ``mesh_quality``).

    Boundary faces are tagged with ``patch_rules`` (tolerance widened to ``epsilon_abs``)
    and, where no rule matches, with the patch of the nearest input triangle (by centroid)
    if the input carries patches; otherwise ``UNTAGGED``.
    """
    import pytetwild
    from scipy.spatial import cKDTree

    tris = np.asarray(mesh.cells["triangle"], dtype=np.int64)
    pts, cells, _ = compact(mesh.points, {"triangle": tris}, {})
    tris = cells["triangle"]
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    eps_abs = float(h) / 10.0 if epsilon_abs is None else float(epsilon_abs)
    kw = {"edge_length_abs": float(h), "epsilon": eps_abs / diag, "num_threads": num_threads,
          "quiet": True, **tetwild_kw}
    # fTetWild writes a scratch file "__tracked_surface.stl" into the current working
    # directory (relative path inside the compiled wrapper). Run it from a throwaway
    # directory so nothing is left in the caller's cwd. The inputs are arrays, so the
    # working directory does not affect the result. os.chdir is process-wide: callers must
    # not run this concurrently with cwd-relative work in other threads (integration fix).
    with tempfile.TemporaryDirectory(prefix="geomcap_tetwild_",
                                     ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp):
        v, t = pytetwild.tetrahedralize(np.ascontiguousarray(pts, dtype=np.float64),
                                        np.ascontiguousarray(tris, dtype=np.int32), **kw)
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if len(t) == 0:
        raise MeshingError("pytetwild returned no tets", {"tetwild_kw": kw})
    vol = tet_signed_volumes(v, t)
    swapped = bool((vol < 0).sum() > (vol > 0).sum())
    if swapped:
        t = t[:, [0, 2, 1, 3]]

    rules = [PatchRule(r.name, r.kind, r.axis, r.value, r.center, r.radius,
                       max(r.tol, eps_abs)) for r in patch_rules]
    src_names, src_lab, tree = [], None, None
    if mesh.patches:
        src_keys = {k: i for i, k in enumerate(row_key_bytes(tris))}
        orig = np.asarray(mesh.cells["triangle"], dtype=np.int64)
        okeys = row_key_bytes(orig)
        lab_orig = np.full(len(orig), -1)
        for j, (nm, f) in enumerate(mesh.patches.items()):
            src_names.append(nm)
            fk = set(row_key_bytes(f["triangle"])) if "triangle" in f else set()
            lab_orig[[i for i, k in enumerate(okeys) if k in fk]] = j
        src_lab = np.full(len(tris), -1)
        for i, k in enumerate(okeys):
            if k in src_keys:
                src_lab[src_keys[k]] = lab_orig[i]
        tree = cKDTree(pts[tris].mean(axis=1))

    def tag(fp: np.ndarray):
        if rules:
            sample = np.vstack([fp, fp.mean(axis=0)])
            nm = classify_face(sample, rules)
            if nm is not None:
                return nm
        if tree is not None:
            _, i = tree.query(fp.mean(axis=0))
            if src_lab[i] >= 0:
                return src_names[src_lab[i]]
        return None

    m, ainfo = _assemble(v, t, {}, fallback_tag=tag if (rules or tree is not None) else None)
    if report is not None:
        report["tetwild"] = {"kwargs": {k: kw[k] for k in kw}, "epsilon_abs": eps_abs,
                             "swapped_orientation": swapped, "n_tets": int(len(t)), **ainfo}
    return m


def _tri_quality(points, tris) -> dict:
    p = np.asarray(points)[np.asarray(tris, dtype=np.int64)]
    e = [p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]]
    L = [np.linalg.norm(x, axis=1) for x in e]
    cr = np.linalg.norm(np.cross(e[0], -e[2]), axis=1)  # 2 * area
    # sin of the angle at each corner = 2A / (product of the two adjacent edge lengths)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.stack([cr / (L[0] * L[2]), cr / (L[0] * L[1]), cr / (L[1] * L[2])], axis=1)
    sj = (2.0 / math.sqrt(3.0)) * np.nan_to_num(s.min(axis=1))
    vol = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)
    return {"dim": 2, "n_cells": int(len(tris)), "min_scaled_jacobian": float(sj.min()),
            "mean_scaled_jacobian": float(sj.mean()),
            "p01_scaled_jacobian": float(np.percentile(sj, 1)),
            "n_inverted": int((cr <= 0).sum()), "area": float(cr.sum() / 2.0),
            "volume": vol,
            "metric": "triangle scaled Jacobian = (2/sqrt3) * min corner sine; "
                      "n_inverted = zero-area triangles; volume = signed enclosed volume"}


def mesh_quality(mesh: Mesh) -> dict:
    """Tet meshes: signed volumes and scaled Jacobian. For a linear tet every corner
    Jacobian determinant equals ``6 V`` (signed), so the scaled Jacobian is
    ``sqrt(2) * 6 V / max_corner(product of the three edge lengths at that corner)``;
    1 for the regular tet, <= 0 for an inverted or degenerate tet. ``n_inverted`` counts
    tets with ``V <= 0``. Triangle meshes: see ``_tri_quality``."""
    if "tetra" not in mesh.cells:
        if "triangle" in mesh.cells:
            return _tri_quality(mesh.points, mesh.cells["triangle"])
        raise ValueError(f"mesh_quality supports tetra or triangle meshes, got {list(mesh.cells)}")
    t = np.asarray(mesh.cells["tetra"], dtype=np.int64)
    p = mesh.points[t]
    vol = tet_signed_volumes(mesh.points, t)
    ln = {(i, j): np.linalg.norm(p[:, i] - p[:, j], axis=1)
          for i in range(4) for j in range(i + 1, 4)}

    def L(i, j):
        return ln[(min(i, j), max(i, j))]

    prods = np.stack([L(c, a) * L(c, b) * L(c, d)
                      for c, (a, b, d) in enumerate([(1, 2, 3), (0, 2, 3), (0, 1, 3),
                                                     (0, 1, 2)])], axis=1)
    # min over corners: largest product for V > 0, smallest for V < 0
    sj = math.sqrt(2.0) * 6.0 * vol / np.where(vol > 0, prods.max(axis=1), prods.min(axis=1))
    return {"dim": 3, "n_cells": int(len(t)), "min_scaled_jacobian": float(sj.min()),
            "mean_scaled_jacobian": float(sj.mean()),
            "p01_scaled_jacobian": float(np.percentile(sj, 1)),
            "n_inverted": int((vol <= 0).sum()), "min_volume": float(vol.min()),
            "volume": float(vol.sum()),
            "metric": "tet scaled Jacobian = sqrt(2)*6V/max corner edge-length product; "
                      "n_inverted = tets with signed volume <= 0"}
