"""Patch surfaces and face-to-vertex field transfer for GLB export (owner: L6).

Pure NumPy: no foamlib/OpenFOAM import (only discretize/openfoam.py and foam_*.py may
import foamlib). Callers read a solver's patch (points, face connectivity, face values)
with whatever reader they own and hand plain arrays to ``patch_surface``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from geomcap.core.mesh import Mesh


def _face_area_vectors(points: np.ndarray, faces: Sequence[np.ndarray]) -> np.ndarray:
    """Area vectors (F, 3) of planar-ish polygon faces (fan from vertex 0)."""
    out = np.zeros((len(faces), 3))
    for i, f in enumerate(faces):
        p = points[np.asarray(f)]
        out[i] = 0.5 * np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(axis=0)
    return out


def face_to_point(n_points: int, faces: Sequence[np.ndarray], face_values: np.ndarray,
                  weights: np.ndarray) -> np.ndarray:
    """Weighted average of face values over the faces sharing each vertex, shape (n_points,).

    Vertices touched by no face get NaN.
    """
    acc = np.zeros(n_points)
    wsum = np.zeros(n_points)
    for f, v, w in zip(faces, np.asarray(face_values, float), np.asarray(weights, float),
                       strict=True):
        f = np.asarray(f)
        np.add.at(acc, f, w * v)
        np.add.at(wsum, f, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, acc / np.where(wsum > 0, wsum, 1.0), np.nan)


def patch_surface(points, faces, face_fields: Mapping[str, np.ndarray] | None = None,
                  point_fields: Mapping[str, np.ndarray] | None = None, *,
                  patch_name: str | None = None) -> Mesh:
    """Surface ``Mesh`` of one boundary patch, vertices compacted to those the faces use.

    ``points`` (P, 3) global points; ``faces`` sequence of vertex-index arrays (any polygon
    size >= 3, e.g. an OpenFOAM patch slice of ``polyMesh/faces``). Triangles stay
    ``triangle``, quads stay ``quad``, larger polygons are fan-triangulated.
    ``face_fields`` (F,) are moved to the vertices by face-area-weighted averaging and
    stored in ``point_data`` under the same names; ``point_fields`` (P,) are sliced.
    ``patch_name`` (e.g. ``"body"``) also records all faces as that patch.
    """
    points = np.asarray(points, dtype=np.float64)
    faces = [np.asarray(f, dtype=np.int64) for f in faces]
    if not faces:
        raise ValueError("patch has no faces")
    if min(f.size for f in faces) < 3:
        raise ValueError("faces need at least 3 vertices")
    used = np.unique(np.concatenate(faces))
    remap = np.full(points.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    local = [remap[f] for f in faces]

    tris, quads = [], []
    for f in local:
        if f.size == 3:
            tris.append(f)
        elif f.size == 4:
            quads.append(f)
        else:
            tris += [np.array([f[0], f[k], f[k + 1]]) for k in range(1, f.size - 1)]
    cells = {}
    if tris:
        cells["triangle"] = np.array(tris)
    if quads:
        cells["quad"] = np.array(quads)

    pts = points[used]
    pdata: dict[str, np.ndarray] = {}
    if face_fields:
        area = np.linalg.norm(_face_area_vectors(pts, local), axis=1)
        for name, v in face_fields.items():
            v = np.asarray(v, dtype=np.float64)
            if v.shape != (len(faces),):
                raise ValueError(f"face field {name!r} must be ({len(faces)},), got {v.shape}")
            pdata[name] = face_to_point(pts.shape[0], local, v, area)
    for name, v in (point_fields or {}).items():
        pdata[name] = np.asarray(v, dtype=np.float64)[used]
    patches = {patch_name: dict(cells)} if patch_name else {}
    return Mesh(pts, cells, patches, pdata)
