"""L3 helpers shared by surface.py and volume.py (owner: L3). Never imports gmsh.

* ``run_worker``: one Gmsh job in a fresh subprocess ``[sys.executable, "-m",
  "geomcap.discretize.gmsh_worker", "--job", job.json]``, files only.
* ``default_out_path``: where meshes go when the caller gives no ``out_path``.
* topology helpers: ``compact``, ``tet_signed_volumes``, ``tet_boundary_faces``,
  ``row_keys``, ``edge_counts``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from geomcap.core.mesh import PatchRule
from geomcap.core.types import runs_dir

WORKER_MODULE = "geomcap.discretize.gmsh_worker"


class MeshingError(RuntimeError):
    """The Gmsh worker failed; ``report`` is its JSON report (or a stub on timeout)."""

    def __init__(self, msg: str, report: dict | None = None):
        super().__init__(msg)
        self.report = report or {}


def _h_tag(h: float) -> str:
    return f"{float(h):.6g}".replace(".", "p").replace("-", "m")


def default_out_path(step_path: Path, h: float, dim: int, rules: Sequence[PatchRule]) -> Path:
    """``<step dir>/<stem>.<tri|tet>.h<h>.<rules hash>.msh`` when the STEP lives under
    ``runs/``; otherwise ``runs/cache/l3/<hash of the STEP path>/...``."""
    step_path = Path(step_path).resolve()
    root = runs_dir().resolve()
    rkey = hashlib.sha1(json.dumps([r.to_dict() for r in rules]).encode()).hexdigest()[:8]
    name = f"{step_path.stem}.{'tri' if dim == 2 else 'tet'}.h{_h_tag(h)}.{rkey}.msh"
    if root in step_path.parents:
        return step_path.parent / name
    pkey = hashlib.sha1(str(step_path).encode()).hexdigest()[:16]
    return root / "cache" / "l3" / pkey / name


def _unlink_quietly(*paths: Path) -> None:
    for p in paths:
        try:
            p.unlink()
        except OSError:
            pass


def atomic_replace(src: Path, dst: Path) -> None:
    """``os.replace``; on Windows a destination held open by a concurrent reader cannot be
    replaced. ``dst`` only ever appears through a completed replace, so an existing ``dst``
    is a finished result of the same job and is kept."""
    try:
        os.replace(src, dst)
    except PermissionError:
        if not dst.exists():
            raise


def run_worker(step_path, out_path: Path, dim: int, h: float, *, h_min: float | None = None,
               patch_rules: Sequence[PatchRule] = (), timeout: float = 600.0,
               **extra) -> dict:
    """Run one Gmsh job in a subprocess and return its report. Raises ``MeshingError`` when
    the worker exits non-zero or times out.

    The worker writes to a private temporary name next to ``out_path``; the mesh is moved
    into place with ``os.replace`` only on success. Concurrent jobs for the same
    ``out_path`` (for example two pytest-xdist workers meshing the same cached STEP)
    therefore never read a half-written file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(
        f".{out_path.stem}.{os.getpid()}-{os.urandom(4).hex()}.tmp{out_path.suffix}")
    job = {"step": str(Path(step_path).resolve()), "out": str(tmp_out.resolve()),
           "dim": int(dim), "h": float(h), "h_min": None if h_min is None else float(h_min),
           "kind": "tet", "patch_rules": [r.to_dict() for r in patch_rules], **extra}
    job_path = Path(str(tmp_out) + ".job.json")
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8", newline="\n")
    tmp_report = Path(str(tmp_out) + ".report.json")
    report_path = Path(str(out_path) + ".report.json")
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.run([sys.executable, "-m", WORKER_MODULE, "--job", str(job_path)],
                              capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        _unlink_quietly(tmp_out, tmp_report, job_path)
        raise MeshingError(f"gmsh worker timed out after {timeout} s",
                           {"ok": False, "error": "timeout", "job": job}) from exc
    report = (json.loads(tmp_report.read_text(encoding="utf-8"))
              if tmp_report.exists() else {"ok": False, "error": "no report written"})
    if tmp_report.exists():
        atomic_replace(tmp_report, report_path)
    if proc.returncode == 0 and report.get("ok"):
        atomic_replace(tmp_out, out_path)
    _unlink_quietly(tmp_out, tmp_report, job_path)
    report["returncode"] = proc.returncode
    report["stderr_tail"] = proc.stderr[-4000:]
    if proc.returncode != 0 or not report.get("ok"):
        raise MeshingError(f"gmsh worker failed (exit {proc.returncode}): "
                           f"{report.get('error')}\n{proc.stderr[-2000:]}", report)
    return report


# ---------------------------------------------------------------------------------------
# topology
# ---------------------------------------------------------------------------------------
def row_keys(a: np.ndarray) -> np.ndarray:
    """Orientation-independent hashable keys (sorted vertex ids) of connectivity rows."""
    s = np.ascontiguousarray(np.sort(np.asarray(a, dtype=np.int64), axis=1))
    return s.view(np.dtype((np.void, s.dtype.itemsize * s.shape[1]))).ravel()


def row_key_bytes(a: np.ndarray) -> list[bytes]:
    """Like ``row_keys`` but as ``bytes`` (hashable, for dict lookups)."""
    s = np.ascontiguousarray(np.sort(np.asarray(a, dtype=np.int64), axis=1))
    return [r.tobytes() for r in s]


def compact(points: np.ndarray, cells: dict, patches: dict):
    """Drop unreferenced points; return (points, cells, patches) re-indexed."""
    used = np.zeros(len(points), dtype=bool)
    for a in cells.values():
        used[np.asarray(a).ravel()] = True
    for faces in patches.values():
        for a in faces.values():
            used[np.asarray(a).ravel()] = True
    new = np.full(len(points), -1, dtype=np.int64)
    new[used] = np.arange(int(used.sum()))
    return (np.asarray(points)[used], {k: new[np.asarray(v)] for k, v in cells.items()},
            {n: {k: new[np.asarray(v)] for k, v in f.items()} for n, f in patches.items()})


def tet_signed_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Signed volume of each tetrahedron; negative means inverted.

    ``points`` is ``(n, 3)`` and ``tets`` is ``(m, 4)`` indices.
    """
    p = np.asarray(points)[np.asarray(tets)]
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0


#: Faces of tet (a, b, c, d) wound counter-clockwise seen from outside, for a positively
#: oriented tet (det(b-a, c-a, d-a) > 0).
TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def tet_boundary_faces(tets: np.ndarray) -> np.ndarray:
    """Faces that belong to exactly one tet, wound outward w.r.t. their tet."""
    tets = np.asarray(tets, dtype=np.int64)
    faces = tets[:, TET_FACES].reshape(-1, 3)
    keys = row_keys(faces)
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return faces[counts[inv] == 1]


def edge_counts(tris: np.ndarray):
    """(undirected edge -> count, directed edge -> count) as arrays: returns
    ``(n_boundary_edges, n_nonmanifold_edges, n_bad_directed, n_edges)``."""
    tris = np.asarray(tris, dtype=np.int64)
    d = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    und = row_keys(d)
    _, uc = np.unique(und, return_counts=True)
    dk = np.ascontiguousarray(d).view(np.dtype((np.void, 16))).ravel()
    _, dc = np.unique(dk, return_counts=True)
    return int((uc == 1).sum()), int((uc > 2).sum()), int((dc > 1).sum()), int(uc.size)
