"""Surface triangulation via the Gmsh worker, plus checks (owner: L3).

FROZEN signatures:

    surface_mesh(step_path, h, *, patch_rules=(), out_path=None, timeout=600.0) -> Mesh
        Triangulate every B-rep face of ``step_path`` with target size ``h`` (metres,
        Gmsh MeshSizeMax). Returns a ``Mesh`` with ``cells={"triangle": ...}`` and, if
        ``patch_rules`` is non-empty, ``patches`` = triangles grouped by the rule that
        matches their B-rep face (dim-2 patches, see geomcap/core/mesh.py). ``out_path``
        (``.msh``) defaults to a file under ``runs/cache``.
    check_surface(mesh) -> dict
        Keys at least: "watertight" (bool), "manifold" (bool), "n_triangles" (int),
        "euler" (int), "volume" (float, enclosed volume if watertight else nan); checked
        with manifold3d and trimesh.

L3 additions (keyword-only, defaults keep the frozen behaviour): ``surface_mesh(...,
h_min=None, report=None, **worker_options)``; ``report`` (a dict) receives the worker
report. Unused Gmsh nodes are dropped, and triangles are re-wound consistently with
outward normals (trimesh ``fix_winding`` + ``fix_inversion``; this changes no vertex and
no connectivity, so it cannot make an open surface watertight).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from geomcap.core.mesh import Mesh, read_mesh
from geomcap.discretize.mesh_util import (
    compact,
    default_out_path,
    edge_counts,
    row_key_bytes,
    row_keys,
    run_worker,
)


def _orient(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    import trimesh

    tm = trimesh.Trimesh(points, tris.copy(), process=False, validate=False)
    trimesh.repair.fix_winding(tm)
    trimesh.repair.fix_inversion(tm)
    out = np.asarray(tm.faces, dtype=np.int64)
    if out.shape != tris.shape or not np.array_equal(row_keys(out), row_keys(tris)):
        raise RuntimeError("re-winding changed the triangle set")  # should be impossible
    return out


def surface_mesh(step_path, h: float, *, patch_rules=(), out_path=None,
                 timeout: float = 600.0, h_min: float | None = None,
                 report: dict | None = None, **worker_options) -> Mesh:
    """Triangulate the surface of a STEP file with Gmsh at target size ``h``.

    Gmsh runs in an isolated subprocess. ``patch_rules`` tag the boundary patches; ``report``,
    if given, is filled with the worker report. Returns a :class:`~geomcap.core.mesh.Mesh`.
    """
    step_path = Path(step_path)
    rules = tuple(patch_rules)
    out = Path(out_path) if out_path is not None else default_out_path(step_path, h, 2, rules)
    rep = run_worker(step_path, out, 2, h, h_min=h_min, patch_rules=rules, timeout=timeout,
                     **worker_options)
    if report is not None:
        report.update(rep)
    raw = read_mesh(out)
    if "triangle" not in raw.cells:
        raise RuntimeError(f"worker output {out} has no triangles: {list(raw.cells)}")
    pts, cells, patches = compact(raw.points, {"triangle": raw.cells["triangle"]},
                                  {n: dict(f) for n, f in raw.patches.items()})
    tris = _orient(pts, cells["triangle"])
    # re-wind patch triangles to match
    key_to_row = {k: i for i, k in enumerate(row_key_bytes(tris))}
    new_patches = {}
    for name, faces in patches.items():
        t = faces.get("triangle")
        if t is None or not len(t):
            continue
        new_patches[name] = {"triangle": tris[[key_to_row[k] for k in row_key_bytes(t)]]}
    return Mesh(pts, {"triangle": tris}, new_patches)


def check_surface(mesh: Mesh) -> dict:
    """Watertightness and manifoldness, checked independently with trimesh, manifold3d
    and an explicit edge count. ``watertight``: no boundary edge (every undirected edge
    shared by exactly two triangles) AND trimesh ``is_watertight`` AND manifold3d builds
    a valid Manifold. ``manifold``: no edge with more than two triangles, consistent
    winding (each directed edge used once; trimesh ``is_winding_consistent``) AND
    manifold3d status ``NoError``. Only referenced vertices count."""
    import manifold3d
    import trimesh

    tris = np.asarray(mesh.cells.get("triangle", np.zeros((0, 3))), dtype=np.int64)
    pts, cells, _ = compact(mesh.points, {"triangle": tris}, {})
    tris = cells["triangle"]
    n_bnd, n_nm, n_dir, n_edges = edge_counts(tris) if len(tris) else (0, 0, 0, 0)
    tm = trimesh.Trimesh(pts, tris, process=False, validate=False)
    tm_watertight = bool(tm.is_watertight)
    tm_winding = bool(tm.is_winding_consistent)
    try:
        mm = manifold3d.Manifold(manifold3d.Mesh64(
            vert_properties=np.ascontiguousarray(pts, dtype=np.float64),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint64)))
        m_status = str(mm.status()).split(".")[-1]
        m_ok = m_status == "NoError"
        m_volume = float(mm.volume()) if m_ok else math.nan
        m_genus = int(mm.genus()) if m_ok else None
    except Exception as exc:  # manifold3d rejects the input outright
        m_status, m_ok, m_volume, m_genus = f"exception: {exc}", False, math.nan, None
    watertight = n_bnd == 0 and tm_watertight and m_ok
    manifold = n_nm == 0 and n_dir == 0 and tm_winding and m_ok
    euler = int(len(pts) - n_edges + len(tris))
    volume = float(tm.volume) if watertight else math.nan
    return {
        "watertight": bool(watertight), "manifold": bool(manifold),
        "n_triangles": int(len(tris)), "n_vertices": int(len(pts)), "n_edges": n_edges,
        "euler": euler, "volume": volume, "area": float(tm.area),
        "n_boundary_edges": n_bnd, "n_nonmanifold_edges": n_nm,
        "n_duplicate_directed_edges": n_dir,
        "trimesh": {"is_watertight": tm_watertight, "is_winding_consistent": tm_winding,
                    "is_volume": bool(tm.is_volume) if tm_watertight else False},
        "manifold3d": {"status": m_status, "volume": m_volume, "genus": m_genus},
        "patches": {n: mesh.n_faces(n) for n in mesh.patches},
    }
