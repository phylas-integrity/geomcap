"""GLB export of a surface Mesh with per-vertex scalar fields (owner: L6).

FROZEN signatures (docs/CONTRACT.md §5.6):

    write_glb(mesh, path, fields=None) -> Path
    read_glb(path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]

Layout of the written file (glTF 2.0 binary, one scene / node / mesh / primitive):

* ``POSITION``: float32 VEC3, the mesh points unchanged (no axis conversion: geomcap
  coordinates, SI metres, z = extrusion axis; the viewer sets its camera ``up``).
* ``indices``: uint32 SCALAR, triangles. Quads are split ``(0,1,2), (0,2,3)``.
* For each field ``name`` (in insertion order):
  ``_<NAME>``: float32 SCALAR, ``float32(value)``; ``NAME`` is ``name`` upper-cased with
  every character outside ``[A-Z0-9_]`` replaced by ``_`` (glTF requires application
  attributes to start with ``_``; upper case follows the glTF semantic convention).
  ``_<NAME>_LO``: float32 SCALAR, the rounding residual ``value - float64(float32(value))``.
  ``hi + lo`` restores the float64 value to ~1e-14 relative (float32 alone gives only
  ~6e-8 relative, which misses an absolute 1e-6 for fields with magnitude above ~10).
* ``COLOR_0``: uint8 normalized VEC4 (RGBA), the first field through the colormap below,
  linearly mapped from ``[min, max]`` of that field.
* ``asset.extras.geomcap``: ``{"version": 1, "color_field", "color_range": [min, max],
  "colormap", "colormap_stops", "fields": [{"name", "attribute", "residual_attribute",
  "min", "max"}, ...], "n_points", "n_triangles", "source_dim"}``. ``name`` keeps the
  original (case-preserving) field name; ``read_glb`` uses this table.

Which vertices are written:

* ``mesh.dim == 2`` (surface mesh): every point of ``mesh.points`` in order, so fields
  aligned with ``mesh.points`` stay aligned. Triangles = ``mesh.cells`` triangles + split
  quads.
* ``mesh.dim == 3`` (volume mesh): only the boundary. Triangles/quads of all
  ``mesh.patches`` are collected and the points they reference are compacted (in
  increasing original index); fields are sliced the same way.

``read_glb`` parses the GLB itself (JSON chunk + BIN chunk) with numpy, so it does not
depend on trimesh's handling of custom attributes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from geomcap.core.mesh import Mesh

_GLB_MAGIC = 0x46546C67  # b"glTF"
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\0"
_FLOAT = 5126
_UBYTE = 5121
_UINT = 5125
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_TRIANGLES = 4

#: Sequential colormap "geomcap-blue-red": piecewise linear in RGB between these stops
#: (t in [0, 1]). Defined here; not a copy of any published colormap.
COLORMAP_NAME = "geomcap-blue-red"
COLORMAP_STOPS: tuple[tuple[float, float, float, float], ...] = (
    (0.00, 0.10, 0.20, 0.80),
    (0.25, 0.20, 0.60, 1.00),
    (0.50, 0.95, 0.95, 0.95),
    (0.75, 1.00, 0.65, 0.20),
    (1.00, 0.80, 0.10, 0.10),
)

_EXTRAS_KEY = "geomcap"
_LO_SUFFIX = "_LO"


def attribute_name(field_name: str) -> str:
    """glTF custom attribute name for a field: ``"_" + upper(sanitised name)``."""
    s = "".join(c if (c.isascii() and (c.isalnum() or c == "_")) else "_"
                for c in str(field_name).upper())
    if not s:
        raise ValueError("field name must be non-empty")
    return "_" + s


def colormap(t: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] for t in [0, 1] (clipped), shape ``t.shape + (3,)``."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    stops = np.asarray(COLORMAP_STOPS, dtype=np.float64)
    return np.stack([np.interp(t, stops[:, 0], stops[:, k]) for k in (1, 2, 3)], axis=-1)


def _triangulate(faces: dict[str, np.ndarray]) -> list[np.ndarray]:
    out = []
    for ct, a in faces.items():
        a = np.asarray(a, dtype=np.int64)
        if a.size == 0:
            continue
        if ct == "triangle":
            out.append(a)
        elif ct == "quad":
            out.append(a[:, [0, 1, 2]])
            out.append(a[:, [0, 2, 3]])
        else:
            raise ValueError(f"cannot export cell type {ct!r} to GLB (triangle/quad only)")
    return out


def surface_triangles(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(points, triangles, kept)`` written by ``write_glb``; ``kept`` indexes mesh.points."""
    if mesh.dim == 2:
        tris = _triangulate(dict(mesh.cells))
        kept = np.arange(mesh.n_points, dtype=np.int64)
    elif mesh.dim == 3:
        tris = []
        for faces in mesh.patches.values():
            tris += _triangulate(dict(faces))
        kept = None
    else:
        raise ValueError(f"mesh must have surface (dim 2) or volume (dim 3) cells, got {mesh.dim}")
    if not tris:
        raise ValueError("mesh has no triangle/quad faces to export")
    tri = np.concatenate(tris, axis=0)
    if kept is None:
        kept = np.unique(tri)
        remap = np.full(mesh.n_points, -1, dtype=np.int64)
        remap[kept] = np.arange(kept.size, dtype=np.int64)
        tri = remap[tri]
    return np.asarray(mesh.points)[kept], tri, kept


class _Bin:
    """Accumulates 4-byte-aligned buffer views and accessors."""

    def __init__(self) -> None:
        self.blob = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add(self, data: np.ndarray, component: int, typ: str, target: int | None,
            *, normalized: bool = False, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(data).tobytes()
        pad = (-len(self.blob)) % 4
        self.blob += b"\0" * pad
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.blob += raw
        self.views.append(view)
        acc = {"bufferView": len(self.views) - 1, "componentType": component,
               "count": int(data.shape[0]), "type": typ}
        if normalized:
            acc["normalized"] = True
        if minmax:
            d = np.asarray(data, dtype=np.float64).reshape(data.shape[0], -1)
            acc["min"] = [float(v) for v in d.min(axis=0)]
            acc["max"] = [float(v) for v in d.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def write_glb(mesh: Mesh, path, fields=None) -> Path:
    """Write ``mesh`` (+ per-vertex ``fields``, default ``mesh.point_data``) as GLB."""
    path = Path(path)
    if fields is None:
        fields = dict(mesh.point_data)
    pts, tri, kept = surface_triangles(mesh)

    fvals: dict[str, np.ndarray] = {}
    attr_of: dict[str, str] = {}
    for name, v in fields.items():
        v = np.asarray(v, dtype=np.float64)
        if v.shape != (mesh.n_points,):
            raise ValueError(f"field {name!r} must have shape ({mesh.n_points},), got {v.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"field {name!r} has non-finite values")
        a = attribute_name(name)
        clash = [n for n, b in attr_of.items() if b in (a, a + _LO_SUFFIX) or a == b + _LO_SUFFIX]
        if clash:
            raise ValueError(f"field {name!r} -> {a} collides with field {clash[0]!r}")
        attr_of[name] = a
        fvals[name] = v[kept]

    b = _Bin()
    attributes = {"POSITION": b.add(pts.astype("<f4"), _FLOAT, "VEC3", _ARRAY_BUFFER,
                                    minmax=True)}
    field_meta = []
    for name, v in fvals.items():
        hi = v.astype("<f4")
        lo = (v - hi.astype(np.float64)).astype("<f4")
        a = attr_of[name]
        attributes[a] = b.add(hi, _FLOAT, "SCALAR", _ARRAY_BUFFER)
        attributes[a + _LO_SUFFIX] = b.add(lo, _FLOAT, "SCALAR", _ARRAY_BUFFER)
        field_meta.append({"name": str(name), "attribute": a,
                           "residual_attribute": a + _LO_SUFFIX,
                           "min": float(v.min()), "max": float(v.max())})

    extras = {"version": 1, "fields": field_meta, "n_points": int(pts.shape[0]),
              "n_triangles": int(tri.shape[0]), "source_dim": int(mesh.dim),
              "colormap": COLORMAP_NAME, "colormap_stops": [list(s) for s in COLORMAP_STOPS],
              "color_field": None, "color_range": None}
    if fvals:
        first = next(iter(fvals))
        v = fvals[first]
        lo, hi = float(v.min()), float(v.max())
        t = (v - lo) / (hi - lo) if hi > lo else np.full_like(v, 0.5)
        rgba = np.concatenate([colormap(t), np.ones((v.size, 1))], axis=1)
        rgba8 = np.round(rgba * 255.0).astype(np.uint8)
        attributes["COLOR_0"] = b.add(rgba8, _UBYTE, "VEC4", _ARRAY_BUFFER, normalized=True)
        extras["color_field"] = str(first)
        extras["color_range"] = [lo, hi]

    idx = b.add(tri.astype("<u4").reshape(-1), _UINT, "SCALAR", _ELEMENT_ARRAY_BUFFER)
    b.blob += b"\0" * ((-len(b.blob)) % 4)

    gltf = {
        "asset": {"version": "2.0", "generator": "geomcap.viz.gltf",
                  "extras": {_EXTRAS_KEY: extras}},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "geomcap"}],
        "materials": [{"name": "geomcap_vertex_color", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                "metallicFactor": 0.0,
                                                "roughnessFactor": 0.8}}],
        "meshes": [{"name": "geomcap", "primitives": [
            {"attributes": attributes, "indices": idx, "mode": _TRIANGLES, "material": 0}]}],
        "buffers": [{"byteLength": len(b.blob)}],
        "bufferViews": b.views,
        "accessors": b.accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(b.blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", _GLB_MAGIC, 2, total))
        fh.write(struct.pack("<II", len(js), _CHUNK_JSON))
        fh.write(js)
        fh.write(struct.pack("<II", len(b.blob), _CHUNK_BIN))
        fh.write(bytes(b.blob))
    return path


# --- reading -----------------------------------------------------------------------------
_NP_COMPONENT = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def parse_glb(path) -> tuple[dict, bytes]:
    """``(json_dict, bin_bytes)`` of a GLB file (validates header and chunk layout)."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2 or length != len(data):
        raise ValueError(f"not a glTF 2.0 GLB (magic={magic:#x}, version={version}, "
                         f"length={length} vs {len(data)})")
    off, js, binary = 12, None, b""
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == _CHUNK_JSON:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == _CHUNK_BIN:
            binary = chunk
        off += 8 + clen
    if js is None:
        raise ValueError("GLB has no JSON chunk")
    return js, binary


def accessor_array(gltf: dict, binary: bytes, index: int) -> np.ndarray:
    """Numpy array of accessor ``index`` (tightly packed buffer views only)."""
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_NP_COMPONENT[acc["componentType"]])
    k = _NCOMP[acc["type"]]
    if view.get("byteStride", dt.itemsize * k) != dt.itemsize * k:
        raise ValueError("interleaved buffer views are not supported")
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    a = np.frombuffer(binary, dtype=dt, count=acc["count"] * k, offset=start)
    return a.reshape(acc["count"], k) if k > 1 else a.copy()


def read_glb(path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """``(points (N,3) float64, triangles (M,3) int64, fields {name: (N,) float64})``.

    Field values are ``float64(_<NAME>) + float64(_<NAME>_LO)``; names come from
    ``asset.extras.geomcap.fields`` (original case). Without that table, every
    ``_``-prefixed SCALAR attribute is returned under its attribute name.
    """
    gltf, binary = parse_glb(path)
    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pts = accessor_array(gltf, binary, attrs["POSITION"]).astype(np.float64)
    tri = accessor_array(gltf, binary, prim["indices"]).astype(np.int64).reshape(-1, 3)
    meta = gltf.get("asset", {}).get("extras", {}).get(_EXTRAS_KEY)
    fields: dict[str, np.ndarray] = {}
    if meta is not None:
        for f in meta["fields"]:
            hi = accessor_array(gltf, binary, attrs[f["attribute"]]).astype(np.float64)
            lo = accessor_array(gltf, binary, attrs[f["residual_attribute"]]).astype(np.float64)
            fields[f["name"]] = hi + lo
    else:
        for a, i in attrs.items():
            if a.startswith("_"):
                fields[a] = accessor_array(gltf, binary, i).astype(np.float64).reshape(-1)
    return pts, tri, fields


def glb_extras(path) -> dict:
    """``asset.extras.geomcap`` of a GLB written by ``write_glb``."""
    return parse_glb(path)[0]["asset"]["extras"][_EXTRAS_KEY]
