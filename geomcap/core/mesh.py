"""Mesh container, patch-tagging rules, and meshio round-trip helpers (frozen contract).

``Mesh`` structure
------------------
``points``   ``(N, 3)`` float64, read-only.
``cells``    ``dict[str, ndarray]``: meshio cell-type name (``"tetra"``, ``"triangle"``,
             ``"hexahedron"``, ``"quad"``, ...) -> ``(M, k)`` int64 connectivity into
             ``points``. Holds only the top-dimensional cells of the mesh (tets for a
             volume mesh, triangles for a surface mesh).
``patches``  ``dict[str, dict[str, ndarray]]``: patch name -> {face cell type ->
             ``(F, k)`` int64 connectivity into ``points``}. For a volume mesh these are
             boundary faces (dimension ``dim - 1``). For a surface mesh (``dim == 2``)
             each patch is a subset of the triangles/quads in ``cells``. Patch names are
             from ``PATCH_NAMES``; faces that matched no rule go under ``UNTAGGED``.
``point_data`` ``dict[str, ndarray]``: per-vertex fields, each with leading dim ``N``.

All arrays are copied and made read-only on construction.

meshio mapping (``to_meshio`` / ``from_meshio``)
------------------------------------------------
Gmsh conventions: ``cell_data["gmsh:physical"]`` holds a physical tag per cell and
``field_data[name] = [tag, dim]``. Patch ``p`` has tag ``PATCH_NAMES.index(p) + 1``
(other names get 7, 8, ... in sorted order); domain cells have tag ``DOMAIN_TAG`` (100)
and name ``DOMAIN_NAME``. ``from_meshio`` also accepts any file whose field_data names
physical groups: top-dimensional blocks become ``cells`` (and, if their group name is not
``DOMAIN_NAME``, also a patch), named ``dim-1`` blocks become patches, unnamed ``dim-1``
blocks go to ``UNTAGGED``, lower-dimensional blocks are dropped.

Round trip preserves points exactly and each cell/patch set exactly; for ``dim == 2``
meshes with patches the order of rows in ``cells`` may change.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from geomcap.core.types import DOMAIN_NAME, DOMAIN_TAG, PATCH_NAMES, UNTAGGED

#: Topological dimension of meshio cell types used here.
_CELL_DIM: dict[str, int] = {
    "vertex": 0,
    "line": 1, "line3": 1,
    "triangle": 2, "triangle6": 2, "quad": 2, "quad8": 2, "quad9": 2, "polygon": 2,
    "tetra": 3, "tetra10": 3, "hexahedron": 3, "hexahedron20": 3, "hexahedron27": 3,
    "wedge": 3, "wedge15": 3, "pyramid": 3, "pyramid13": 3,
}


def cell_dim(cell_type: str) -> int:
    """Topological dimension of a meshio cell type name."""
    try:
        return _CELL_DIM[cell_type]
    except KeyError as exc:
        raise ValueError(f"unknown cell type {cell_type!r}") from exc


def _ro(a, dtype) -> np.ndarray:
    a = np.array(a, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Mesh:
    """Immutable unstructured mesh with named boundary patches. See module docstring."""

    points: np.ndarray
    cells: Mapping[str, np.ndarray]
    patches: Mapping[str, Mapping[str, np.ndarray]] = field(default_factory=dict)
    point_data: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pts = _ro(self.points, np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got {pts.shape}")
        n = pts.shape[0]

        def conn(ct: str, a) -> np.ndarray:
            cell_dim(ct)
            c = _ro(a, np.int64)
            if c.ndim != 2:
                raise ValueError(f"{ct} connectivity must be 2D, got {c.shape}")
            if c.size and (c.min() < 0 or c.max() >= n):
                raise ValueError(f"{ct} connectivity indexes outside [0, {n})")
            return c

        cells = {ct: conn(ct, a) for ct, a in self.cells.items()}
        dims = {cell_dim(ct) for ct in cells}
        if len(dims) > 1:
            raise ValueError(f"cells must share one topological dimension, got {dims}")
        patches = {
            name: {ct: conn(ct, a) for ct, a in faces.items()}
            for name, faces in self.patches.items()
        }
        pdata = {}
        for k, v in self.point_data.items():
            v = _ro(v, np.float64)
            if v.shape[:1] != (n,):
                raise ValueError(f"point_data[{k!r}] leading dim must be {n}, got {v.shape}")
            pdata[k] = v
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "patches", patches)
        object.__setattr__(self, "point_data", pdata)

    # --- properties ----------------------------------------------------------------
    @property
    def dim(self) -> int:
        """Topological dimension of ``cells`` (0 if there are no cells)."""
        return max((cell_dim(ct) for ct in self.cells), default=0)

    @property
    def n_points(self) -> int:
        """Number of points."""
        return int(self.points.shape[0])

    @property
    def n_cells(self) -> int:
        """Total number of cells over all cell types."""
        return int(sum(a.shape[0] for a in self.cells.values()))

    def patch_names(self) -> tuple[str, ...]:
        """Names of the tagged boundary patches, in insertion order."""
        return tuple(self.patches)

    def n_faces(self, patch: str) -> int:
        """Number of faces in ``patch`` (0 if the patch does not exist)."""
        return int(sum(a.shape[0] for a in self.patches.get(patch, {}).values()))

    def with_point_data(self, **fields: np.ndarray) -> Mesh:
        """Return a copy with extra/replaced point fields."""
        return Mesh(self.points, self.cells, self.patches, {**self.point_data, **fields})

    # --- meshio round trip -----------------------------------------------------------
    def to_meshio(self) -> Any:
        """Convert to a ``meshio.Mesh``; patches become physical groups."""
        return to_meshio(self)

    @classmethod
    def from_meshio(cls, m: Any) -> Mesh:
        """Build a :class:`Mesh` from a ``meshio.Mesh``."""
        return from_meshio(m)

    def write(self, path: str | Path, file_format: str | None = None) -> Path:
        """Write the mesh with meshio; ``file_format`` overrides the extension. Returns the path."""
        return write_mesh(self, path, file_format)

    @classmethod
    def read(cls, path: str | Path, file_format: str | None = None) -> Mesh:
        """Read a mesh file written by :meth:`write`."""
        return read_mesh(path, file_format)


def patch_tag(name: str, names: Iterable[str] = ()) -> int:
    """Physical tag of a patch name. ``PATCH_NAMES`` map to 1..6; other names get 7, 8, ...
    in sorted order among ``names``."""
    if name in PATCH_NAMES:
        return PATCH_NAMES.index(name) + 1
    others = sorted({n for n in names if n not in PATCH_NAMES} | {name})
    return len(PATCH_NAMES) + 1 + others.index(name)


def _row_keys(a: np.ndarray) -> np.ndarray:
    """Orientation-independent row keys (sorted vertex ids) as a structured view."""
    s = np.ascontiguousarray(np.sort(a, axis=1))
    return s.view(np.dtype((np.void, s.dtype.itemsize * s.shape[1]))).ravel()


def to_meshio(mesh: Mesh) -> Any:
    """Convert to ``meshio.Mesh`` with gmsh-style physical tags (see module docstring)."""
    import meshio

    names = list(mesh.patches)
    blocks: list[tuple[str, np.ndarray]] = []
    tags: list[np.ndarray] = []
    field_data: dict[str, np.ndarray] = {}
    d = mesh.dim
    for name in names:
        tag = patch_tag(name, names)
        for ct, a in mesh.patches[name].items():
            blocks.append((ct, a))
            tags.append(np.full(a.shape[0], tag, dtype=np.int64))
            field_data[name] = np.array([tag, cell_dim(ct)], dtype=np.int64)
    for ct, a in mesh.cells.items():
        keep = np.ones(a.shape[0], dtype=bool)
        # Surface meshes: patch faces are a subset of cells; do not write them twice.
        for faces in mesh.patches.values():
            if ct in faces and cell_dim(ct) == d and faces[ct].shape[0]:
                keep &= ~np.isin(_row_keys(a), _row_keys(faces[ct]))
        if keep.any():
            blocks.append((ct, a[keep]))
            tags.append(np.full(int(keep.sum()), DOMAIN_TAG, dtype=np.int64))
            field_data[DOMAIN_NAME] = np.array([DOMAIN_TAG, d], dtype=np.int64)
    return meshio.Mesh(
        points=np.asarray(mesh.points),
        cells=[(ct, np.asarray(a)) for ct, a in blocks],
        cell_data={"gmsh:physical": tags, "gmsh:geometrical": [t.copy() for t in tags]},
        field_data=field_data,
        point_data={k: np.asarray(v) for k, v in mesh.point_data.items()},
    )


def from_meshio(m: Any, tag_key: str | None = None) -> Mesh:
    """Convert a ``meshio.Mesh`` (e.g. read from a Gmsh ``.msh``) to ``Mesh``.

    ``tag_key`` is the cell_data key holding physical tags; default: ``"gmsh:physical"``
    if present, else ``"cell_tags"``, else none (then every dim-1 face is UNTAGGED).
    """
    if tag_key is None:
        tag_key = next((k for k in ("gmsh:physical", "cell_tags") if k in m.cell_data), None)
    by_tag: dict[tuple[int, int], str] = {
        (int(v[0]), int(v[1])): str(k) for k, v in m.field_data.items() if len(v) >= 2
    }
    blocks = [(cb.type, np.asarray(cb.data)) for cb in m.cells]
    top = max((cell_dim(ct) for ct, _ in blocks), default=0)
    cells: dict[str, list[np.ndarray]] = {}
    patches: dict[str, dict[str, list[np.ndarray]]] = {}
    for i, (ct, a) in enumerate(blocks):
        dim = cell_dim(ct)
        if dim < top - 1:
            continue
        tags = (np.asarray(m.cell_data[tag_key][i]).astype(np.int64)
                if tag_key is not None else np.zeros(a.shape[0], dtype=np.int64))
        if dim == top:
            cells.setdefault(ct, []).append(a)
        for t in np.unique(tags):
            name = by_tag.get((int(t), dim))
            sel = a[tags == t]
            if dim == top:
                if name is None or name == DOMAIN_NAME:
                    continue
            elif name is None:
                name = UNTAGGED
            patches.setdefault(name, {}).setdefault(ct, []).append(sel)
    pts = np.asarray(m.points, dtype=np.float64)
    if pts.shape[1] == 2:
        pts = np.pad(pts, ((0, 0), (0, 1)))
    return Mesh(
        points=pts[:, :3],
        cells={ct: np.concatenate(v) for ct, v in cells.items()},
        patches={n: {ct: np.concatenate(v) for ct, v in f.items()} for n, f in patches.items()},
        point_data={k: np.asarray(v) for k, v in m.point_data.items()
                    if not str(k).startswith("gmsh:")},
    )


def write_mesh(mesh: Mesh, path: str | Path, file_format: str | None = None) -> Path:
    """Write via meshio. For ``.msh`` the default is BINARY ``gmsh22``, which keeps physical
    names and point data. (meshio 5.3.5 cannot read back ASCII gmsh22 ``$NodeData``, and
    its gmsh 4.1 writer needs ``gmsh:dim_tags``: D-015.) Pass ``file_format`` to override."""
    import meshio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if file_format is None and path.suffix.lower() == ".msh":
        file_format = "gmsh22"
    kw = {"binary": True} if file_format and file_format.startswith("gmsh") else {}
    meshio.write(path, to_meshio(mesh), file_format=file_format, **kw)
    return path


def read_mesh(path: str | Path, file_format: str | None = None) -> Mesh:
    """Read any meshio-readable file and convert with ``from_meshio``."""
    import meshio

    return from_meshio(meshio.read(Path(path), file_format=file_format))


# ----------------------------------------------------------------------------------------
# Patch-tagging rules
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PatchRule:
    """Geometric rule assigning B-rep faces to a named patch.

    ``kind``:
      * ``"plane"``    every sample point has ``x[axis] == value`` within ``tol``.
      * ``"cylinder"`` every sample point lies at distance ``radius`` (within ``tol``)
                       from the line through ``center`` parallel to coordinate ``axis``.
      * ``"any"``      matches every face (catch-all; put it last).

    A face is tested with a set of sample points that includes at least its vertices and
    one interior point (e.g. the point at the mid-parameter of the face). Rules are tried
    in order and the first match wins (``classify_face``). ``tol`` is absolute, metres.
    """

    name: str
    kind: Literal["plane", "cylinder", "any"]
    axis: int = 2
    value: float = 0.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.0
    tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.kind not in ("plane", "cylinder", "any"):
            raise ValueError(f"unknown PatchRule kind {self.kind!r}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "center", tuple(float(c) for c in self.center))

    def matches(self, points) -> bool:
        """True iff every point of ``points`` lies on this rule's surface within ``tol``.

        ``kind`` is ``'plane'`` (``x[axis] == value``), ``'cylinder'`` (distance to the axis
        equals ``radius``) or ``'any'`` (always true). An empty point set never matches.
        """
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return False
        if self.kind == "any":
            return True
        if self.kind == "plane":
            return bool(np.all(np.abs(p[:, self.axis] - self.value) <= self.tol))
        others = [i for i in range(3) if i != self.axis]
        c = np.asarray(self.center)[others]
        dist = np.linalg.norm(p[:, others] - c, axis=1)
        return bool(np.all(np.abs(dist - self.radius) <= self.tol))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict; inverse of :meth:`from_dict`."""
        return {"name": self.name, "kind": self.kind, "axis": self.axis, "value": self.value,
                "center": list(self.center), "radius": self.radius, "tol": self.tol}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PatchRule:
        """Build a rule from the dict produced by :meth:`to_dict`."""
        return cls(name=d["name"], kind=d["kind"], axis=int(d.get("axis", 2)),
                   value=float(d.get("value", 0.0)),
                   center=tuple(d.get("center", (0.0, 0.0, 0.0))),
                   radius=float(d.get("radius", 0.0)), tol=float(d.get("tol", 1e-6)))


def classify_face(points, rules: Sequence[PatchRule]) -> str | None:
    """Name of the first rule matching all ``points`` of a face, or ``None``."""
    for r in rules:
        if r.matches(points):
            return r.name
    return None
