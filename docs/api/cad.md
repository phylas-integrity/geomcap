# `geomcap.cad`

Exact B-rep construction, STEP/IGES/BREP/STL I/O and healing (OCCT).

## `geomcap.cad`

Exact geometry through build123d / OCP.

Importing `geomcap.cad` itself must stay light; import OCP/build123d inside the
submodules `build`, `io`, `heal`. Frozen signatures: docs/CONTRACT.md section 5.1.

Source: [`geomcap/cad/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/__init__.py)

## `geomcap.cad.build`

build123d model functions `theta -> solid`.

FROZEN signatures (theta is a 1D float64 array ordered by the shape's ParamSpace;
`w` is the extrusion thickness, z in [0, w]):

    cylinder_channel_solid(theta, w) -> build123d.Solid
        Cylinder centre (cx, cy), radius r, axis +z, z in [0, w].
    cylinder_channel_fluid(theta, w) -> build123d.Solid
        Box [0, 2.2] x [0, 0.41] x [0, w] minus the cylinder; ONE solid.
    naca4_solid(theta, w, n) -> build123d.Solid
        Cross-section built from geomcap.shapes.naca4.naca4_points(theta, n)
        (polyline or interpolating spline through those points: L1's choice, recorded in
        docs/decisions/L1.md), extruded z in [0, w].

The returned solids must be valid (BRepCheck) and closed. Their faces must be
classifiable by the shape's `patch_rules` (docs/CONTRACT.md section 4).

Implementation (docs/decisions/L1.md, L1-001): the NACA cross-section is the closed
POLYLINE through `naca4_points` (straight edges), so the B-rep cross-section is exactly
the polygon used by the JAX SDF. Solids are built with OCP primitives and wrapped as
`build123d.Solid`; OCCT works in model units, which here are metres.

Source: [`geomcap/cad/build.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/build.py)

### `cylinder_channel_solid`

```python
cylinder_channel_solid(theta, w: float)
```

B-rep of the cylinder as a solid.

`theta = (cx, cy, r)` in metres, `w` the extrusion depth along z. Returns an OCCT solid.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/build.py#L81)

### `cylinder_channel_fluid`

```python
cylinder_channel_fluid(theta, w: float)
```

B-rep of the DFG channel with the cylinder cut out (the fluid domain).

`theta = (cx, cy, r)`; the cylinder must lie strictly inside the channel, otherwise
`ValueError` is raised. `w` is the depth along z.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/build.py#L91)

### `naca4_solid`

```python
naca4_solid(theta, w: float, n: int)
```

B-rep of a NACA 4-digit section as an extruded polygon solid.

`theta = (m, p, t, alpha)`; the section is the `n`-vertex polyline of
`naca4_points` extruded by `w` along z. Raises `ValueError` if an edge is shorter
than the OCCT confusion tolerance (reduce `n`).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/build.py#L116)

## `geomcap.cad.heal`

ShapeFix + sewing on import, with a report.

FROZEN signatures:

    heal(shape, *, tol=1e-6) -> tuple[build123d.Shape, HealReport]
        Sew faces (BRepBuilderAPI_Sewing at `tol`), ShapeFix, and make a solid when the
        sewn shell is closed. `shape` is a build123d.Shape or TopoDS_Shape.

`HealReport` below is frozen as a MINIMUM: L1 may add fields, not remove or rename.

Pipeline: measure (max sub-shape tolerance, free edges) -> `BRepBuilderAPI_Sewing(tol)`
-> `ShapeFix_Shape` -> every closed shell becomes a solid (`BRepBuilderAPI_MakeSolid`
+ `ShapeFix_Solid`, which orients it outward) -> measure again -> `BRepCheck_Analyzer`.
Input solids are kept as solids (their shells are not re-made). The result is a
`build123d.Solid` if exactly one solid results, otherwise a `Compound` (open shells
cannot become solids and stay as shells, with `is_closed = False`).

Free edge: a non-degenerated edge bounded by exactly one face and not a seam of that face.
`n_faces_fixed`: number of input faces that are no longer present (`IsSame`) in the
result, i.e. faces replaced by sewing or ShapeFix.

Source: [`geomcap/cad/heal.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py)

### `HealReport`

```python
class HealReport
```

What :func:`heal` found and changed.

Records the sewing tolerance, the maximum edge/vertex tolerance before and after, free
edge counts, the number of faces fixed, solid and shell counts, validity and closedness
of the result, the faces before and after, the volume of the result, and any messages.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py#L29)

#### `HealReport.is_empty`

```python
is_empty(self) -> bool
```

True iff nothing was found or changed (no messages, fixes, or free edges).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py#L52)

### `max_tolerance`

```python
max_tolerance(shape) -> float
```

Largest vertex/edge/face tolerance in `shape` (0.0 if it has none).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py#L78)

### `count_free_edges`

```python
count_free_edges(shape) -> int
```

Non-degenerated edges bounded by exactly one face, excluding seams of that face.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py#L90)

### `heal`

```python
heal(shape, *, tol: float=1e-06)
```

Sew and fix an OCCT shape, returning `(healed_shape, HealReport)`.

`tol` is the sewing tolerance in metres and must be positive. Accepts a build123d
shape or a non-null `TopoDS_Shape`; anything else raises `TypeError`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/heal.py#L127)

## `geomcap.cad.io`

STEP / BREP / STL export and STEP / IGES / BREP import through OCP.

"One reader or writer per process" is implemented as: every call constructs a fresh OCP
reader/writer object; no module-level reader/writer state.

`shape` arguments accept a `build123d.Shape` or an `OCP.TopoDS.TopoDS_Shape`.
Readers return a `build123d.Shape` (a `Solid` when the file holds exactly one solid,
otherwise a `Compound`). Paths are `str | pathlib.Path`; writers create parent dirs
and return the written `pathlib.Path`. Units: metres (STEP written with metre units;
readers return metres).

FROZEN signatures:

    write_step(shape, path) -> Path
    read_step(path) -> build123d.Shape
    write_brep(shape, path) -> Path
    read_brep(path) -> build123d.Shape
    write_stl(shape, path, h, *, angular_deflection=0.5, binary=True) -> Path
        h = linear deflection of the OCCT tessellation (metres).
    read_iges(path) -> build123d.Shape

Units (docs/decisions/L1.md, L1-003): OCCT 8 / OCP 8.0.1 does not expose per-writer unit
parameters to Python, so `write_step` sets the `write.step.unit` and
`xstep.cascade.unit` statics to `M` for the duration of the call and restores the
previous values afterwards. `read_step` uses the per-object
`STEPControl_Reader.SetSystemLengthUnit(1000.0)` (metres expressed in mm);
`IGESControl_Reader` has no such method in OCP 8, so `read_iges` sets
`xstep.cascade.unit = M` for the duration of the transfer and restores it. Files in any
unit come back in metres. NOTE for consumers: Gmsh converts STEP to millimetres unless
`Geometry.OCCTargetUnit = "M"` is set.

Source: [`geomcap/cad/io.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py)

### `write_step`

```python
write_step(shape, path)
```

Write `shape` to a STEP file in metres and return the path.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L130)

### `read_step`

```python
read_step(path)
```

Read a STEP file and return the shape. Raises `RuntimeError` if the read fails.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L149)

### `read_iges`

```python
read_iges(path)
```

Read an IGES file and return the shape. Raises `RuntimeError` if the read fails.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L157)

### `write_brep`

```python
write_brep(shape, path)
```

Write `shape` in OCCT's native BREP format (unitless, model units are metres).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L165)

### `read_brep`

```python
read_brep(path)
```

Read an OCCT BREP file and return the shape.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L176)

### `write_stl`

```python
write_stl(shape, path, h: float, *, angular_deflection: float=0.5, binary: bool=True)
```

Tessellate a COPY of `shape` (linear deflection `h` m) and write STL.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/cad/io.py#L190)
