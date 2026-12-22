# `geomcap.viz`

GLB export with per-vertex fields and field helpers.

## `geomcap.viz`

GLB export.

Source: [`geomcap/viz/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/__init__.py)

## `geomcap.viz.fields`

Patch surfaces and face-to-vertex field transfer for GLB export.

Pure NumPy: no foamlib/OpenFOAM import (only discretize/openfoam.py and foam_*.py may
import foamlib). Callers read a solver's patch (points, face connectivity, face values)
with whatever reader they own and hand plain arrays to `patch_surface`.

Source: [`geomcap/viz/fields.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/fields.py)

### `face_to_point`

```python
face_to_point(n_points: int, faces: Sequence[np.ndarray], face_values: np.ndarray, weights: np.ndarray) -> np.ndarray
```

Weighted average of face values over the faces sharing each vertex, shape (n_points,).

Vertices touched by no face get NaN.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/fields.py#L26)

### `patch_surface`

```python
patch_surface(points, faces, face_fields: Mapping[str, np.ndarray] | None=None, point_fields: Mapping[str, np.ndarray] | None=None, *, patch_name: str | None=None) -> Mesh
```

Surface `Mesh` of one boundary patch, vertices compacted to those the faces use.

`points` (P, 3) global points; `faces` sequence of vertex-index arrays (any polygon
size >= 3, e.g. an OpenFOAM patch slice of `polyMesh/faces`). Triangles stay
`triangle`, quads stay `quad`, larger polygons are fan-triangulated.
`face_fields` (F,) are moved to the vertices by face-area-weighted averaging and
stored in `point_data` under the same names; `point_fields` (P,) are sliced.
`patch_name` (e.g. `"body"`) also records all faces as that patch.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/fields.py#L43)

## `geomcap.viz.gltf`

GLB export of a surface Mesh with per-vertex scalar fields.

FROZEN signatures (docs/CONTRACT.md §5.6):

    write_glb(mesh, path, fields=None) -> Path
    read_glb(path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]

Layout of the written file (glTF 2.0 binary, one scene / node / mesh / primitive):

* `POSITION`: float32 VEC3, the mesh points unchanged (no axis conversion: geomcap
  coordinates, SI metres, z = extrusion axis; the viewer sets its camera `up`).
* `indices`: uint32 SCALAR, triangles. Quads are split `(0,1,2), (0,2,3)`.
* For each field `name` (in insertion order):
  `_<NAME>`: float32 SCALAR, `float32(value)`; `NAME` is `name` upper-cased with
  every character outside `[A-Z0-9_]` replaced by `_` (glTF requires application
  attributes to start with `_`; upper case follows the glTF semantic convention).
  `_<NAME>_LO`: float32 SCALAR, the rounding residual `value - float64(float32(value))`.
  `hi + lo` restores the float64 value to ~1e-14 relative (float32 alone gives only
  ~6e-8 relative, which misses an absolute 1e-6 for fields with magnitude above ~10).
* `COLOR_0`: uint8 normalized VEC4 (RGBA), the first field through the colormap below,
  linearly mapped from `[min, max]` of that field.
* `asset.extras.geomcap`: `{"version": 1, "color_field", "color_range": [min, max],
  "colormap", "colormap_stops", "fields": [{"name", "attribute", "residual_attribute",
  "min", "max"}, ...], "n_points", "n_triangles", "source_dim"}`. `name` keeps the
  original (case-preserving) field name; `read_glb` uses this table.

Which vertices are written:

* `mesh.dim == 2` (surface mesh): every point of `mesh.points` in order, so fields
  aligned with `mesh.points` stay aligned. Triangles = `mesh.cells` triangles + split
  quads.
* `mesh.dim == 3` (volume mesh): only the boundary. Triangles/quads of all
  `mesh.patches` are collected and the points they reference are compacted (in
  increasing original index); fields are sliced the same way.

`read_glb` parses the GLB itself (JSON chunk + BIN chunk) with numpy, so it does not
depend on trimesh's handling of custom attributes.

Source: [`geomcap/viz/gltf.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py)

### `attribute_name`

```python
attribute_name(field_name: str) -> str
```

glTF custom attribute name for a field: `"_" + upper(sanitised name)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L75)

### `colormap`

```python
colormap(t: np.ndarray) -> np.ndarray
```

RGB in [0, 1] for t in [0, 1] (clipped), shape `t.shape + (3,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L84)

### `surface_triangles`

```python
surface_triangles(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

`(points, triangles, kept)` written by `write_glb`; `kept` indexes mesh.points.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L107)

### `write_glb`

```python
write_glb(mesh: Mesh, path, fields=None) -> Path
```

Write `mesh` (+ per-vertex `fields`, default `mesh.point_data`) as GLB.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L160)

### `parse_glb`

```python
parse_glb(path) -> tuple[dict, bytes]
```

`(json_dict, bin_bytes)` of a GLB file (validates header and chunk layout).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L248)

### `accessor_array`

```python
accessor_array(gltf: dict, binary: bytes, index: int) -> np.ndarray
```

Numpy array of accessor `index` (tightly packed buffer views only).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L269)

### `read_glb`

```python
read_glb(path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]
```

`(points (N,3) float64, triangles (M,3) int64, fields {name: (N,) float64})`.

Field values are `float64(_<NAME>) + float64(_<NAME>_LO)`; names come from
`asset.extras.geomcap.fields` (original case). Without that table, every
`_`-prefixed SCALAR attribute is returned under its attribute name.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L282)

### `glb_extras`

```python
glb_extras(path) -> dict
```

`asset.extras.geomcap` of a GLB written by `write_glb`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/viz/gltf.py#L308)
