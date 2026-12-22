# `geomcap.core`

Parameters, geometry protocol, mesh container and shared types.

## `geomcap.core`

Frozen contract types.

Re-exports the public names of `types`, `params`, `mesh` and `geometry`.

Source: [`geomcap/core/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/__init__.py)

## `geomcap.core.geometry`

The `Geometry` protocol (frozen contract, spec Part A §4).

Semantics (normative, see docs/CONTRACT.md §3):

* `brep()`        OCCT shape of the SOLID body, as a `build123d.Shape` (its
                    `.wrapped` is the `OCP.TopoDS.TopoDS_Shape`).
* `fluid_brep()`  OCCT shape of the fluid domain, or `None` if the shape has none.
* `sdf()`         returns `phi(x, theta)`: `x` has shape `(..., 2)` or `(..., 3)`,
                    `theta` shape `(dim,)`; result shape `x.shape[:-1]`. It is the
                    2D signed distance of the x-y cross-section (independent of z), i.e.
                    the SDF of the infinite extrusion. Negative inside the solid.
* `boundary_points(n)` returns `theta -> (n, 3)` points on `phi = 0` with `z = 0`.
* `with_theta(theta)`  new geometry, same space/options, the given theta.
* Heavy methods (`brep` ... `to_glb`) import OCP/gmsh/foamlib lazily; the class and
  `sdf`/`boundary_points` must work with those packages absent.

Source: [`geomcap/core/geometry.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py)

### `Geometry`

```python
class Geometry(Protocol)
```

Structural interface every geometry implements (frozen in docs/CONTRACT.md).

A geometry is a parameter vector `theta` plus the means to turn it into a B-rep,
a differentiable SDF, boundary points, meshes and solver cases.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L31)

#### `Geometry.brep`

```python
brep(self) -> Any
```

OCCT shape of the solid body.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L40)

#### `Geometry.fluid_brep`

```python
fluid_brep(self) -> Any
```

OCCT shape of the fluid domain, or `None` if the geometry has none.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L43)

#### `Geometry.sdf`

```python
sdf(self) -> Callable[[Array, Array], Array]
```

The signed distance function `phi(x, theta)` in JAX, batched over `x`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L46)

#### `Geometry.surface_mesh`

```python
surface_mesh(self, h: float) -> Mesh
```

Triangulated surface mesh with target size `h` and tagged patches.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L49)

#### `Geometry.volume_mesh`

```python
volume_mesh(self, h: float, kind: str='tet') -> Mesh
```

Tetrahedral volume mesh with target size `h` and tagged patches.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L52)

#### `Geometry.boundary_points`

```python
boundary_points(self, n: int) -> Callable[[Array], Array]
```

Return a JAX function `theta -> (n, 3)` of points on the boundary.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L55)

#### `Geometry.with_theta`

```python
with_theta(self, theta) -> Geometry
```

A copy of the geometry at a new parameter vector.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L58)

#### `Geometry.to_step`

```python
to_step(self, path)
```

Write the B-rep to a STEP file.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L61)

#### `Geometry.to_stl`

```python
to_stl(self, path, h)
```

Write an STL surface with chordal deflection `h`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L64)

#### `Geometry.to_openfoam`

```python
to_openfoam(self, case_dir, **opts)
```

Write a ready-to-run OpenFOAM case into `case_dir`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L67)

#### `Geometry.to_glb`

```python
to_glb(self, path, fields: dict[str, Array] | None=None)
```

Write a GLB with optional per-vertex `fields`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/geometry.py#L70)

## `geomcap.core.mesh`

Mesh container, patch-tagging rules, and meshio round-trip helpers (frozen contract).

`Mesh` structure
------------------
`points`   `(N, 3)` float64, read-only.
`cells`    `dict[str, ndarray]`: meshio cell-type name (`"tetra"`, `"triangle"`,
             `"hexahedron"`, `"quad"`, ...) -> `(M, k)` int64 connectivity into
             `points`. Holds only the top-dimensional cells of the mesh (tets for a
             volume mesh, triangles for a surface mesh).
`patches`  `dict[str, dict[str, ndarray]]`: patch name -> {face cell type ->
             `(F, k)` int64 connectivity into `points`}. For a volume mesh these are
             boundary faces (dimension `dim - 1`). For a surface mesh (`dim == 2`)
             each patch is a subset of the triangles/quads in `cells`. Patch names are
             from `PATCH_NAMES`; faces that matched no rule go under `UNTAGGED`.
`point_data` `dict[str, ndarray]`: per-vertex fields, each with leading dim `N`.

All arrays are copied and made read-only on construction.

meshio mapping (`to_meshio` / `from_meshio`)
------------------------------------------------
Gmsh conventions: `cell_data["gmsh:physical"]` holds a physical tag per cell and
`field_data[name] = [tag, dim]`. Patch `p` has tag `PATCH_NAMES.index(p) + 1`
(other names get 7, 8, ... in sorted order); domain cells have tag `DOMAIN_TAG` (100)
and name `DOMAIN_NAME`. `from_meshio` also accepts any file whose field_data names
physical groups: top-dimensional blocks become `cells` (and, if their group name is not
`DOMAIN_NAME`, also a patch), named `dim-1` blocks become patches, unnamed `dim-1`
blocks go to `UNTAGGED`, lower-dimensional blocks are dropped.

Round trip preserves points exactly and each cell/patch set exactly; for `dim == 2`
meshes with patches the order of rows in `cells` may change.

Source: [`geomcap/core/mesh.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py)

### `cell_dim`

```python
cell_dim(cell_type: str) -> int
```

Topological dimension of a meshio cell type name.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L54)

### `Mesh`

```python
class Mesh
```

Immutable unstructured mesh with named boundary patches. See module docstring.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L69)

#### `Mesh.dim`

```python
@property
dim(self) -> int
```

Topological dimension of `cells` (0 if there are no cells).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L113)

#### `Mesh.n_points`

```python
@property
n_points(self) -> int
```

Number of points.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L118)

#### `Mesh.n_cells`

```python
@property
n_cells(self) -> int
```

Total number of cells over all cell types.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L123)

#### `Mesh.patch_names`

```python
patch_names(self) -> tuple[str, ...]
```

Names of the tagged boundary patches, in insertion order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L127)

#### `Mesh.n_faces`

```python
n_faces(self, patch: str) -> int
```

Number of faces in `patch` (0 if the patch does not exist).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L131)

#### `Mesh.with_point_data`

```python
with_point_data(self, **fields: np.ndarray) -> Mesh
```

Return a copy with extra/replaced point fields.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L135)

#### `Mesh.to_meshio`

```python
to_meshio(self) -> Any
```

Convert to a `meshio.Mesh`; patches become physical groups.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L140)

#### `Mesh.from_meshio`

```python
@classmethod
from_meshio(cls, m: Any) -> Mesh
```

Build a :class:`Mesh` from a `meshio.Mesh`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L145)

#### `Mesh.write`

```python
write(self, path: str | Path, file_format: str | None=None) -> Path
```

Write the mesh with meshio; `file_format` overrides the extension. Returns the path.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L149)

#### `Mesh.read`

```python
@classmethod
read(cls, path: str | Path, file_format: str | None=None) -> Mesh
```

Read a mesh file written by :meth:`write`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L154)

### `patch_tag`

```python
patch_tag(name: str, names: Iterable[str]=()) -> int
```

Physical tag of a patch name. `PATCH_NAMES` map to 1..6; other names get 7, 8, ...
in sorted order among `names`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L159)

### `to_meshio`

```python
to_meshio(mesh: Mesh) -> Any
```

Convert to `meshio.Mesh` with gmsh-style physical tags (see module docstring).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L174)

### `from_meshio`

```python
from_meshio(m: Any, tag_key: str | None=None) -> Mesh
```

Convert a `meshio.Mesh` (e.g. read from a Gmsh `.msh`) to `Mesh`.

`tag_key` is the cell_data key holding physical tags; default: `"gmsh:physical"`
if present, else `"cell_tags"`, else none (then every dim-1 face is UNTAGGED).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L208)

### `write_mesh`

```python
write_mesh(mesh: Mesh, path: str | Path, file_format: str | None=None) -> Path
```

Write via meshio. For `.msh` the default is BINARY `gmsh22`, which keeps physical
names and point data. (meshio 5.3.5 cannot read back ASCII gmsh22 `$NodeData`, and
its gmsh 4.1 writer needs `gmsh:dim_tags`: D-015.) Pass `file_format` to override.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L252)

### `read_mesh`

```python
read_mesh(path: str | Path, file_format: str | None=None) -> Mesh
```

Read any meshio-readable file and convert with `from_meshio`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L267)

### `PatchRule`

```python
class PatchRule
```

Geometric rule assigning B-rep faces to a named patch.

`kind`:
  * `"plane"`    every sample point has `x[axis] == value` within `tol`.
  * `"cylinder"` every sample point lies at distance `radius` (within `tol`)
                   from the line through `center` parallel to coordinate `axis`.
  * `"any"`      matches every face (catch-all; put it last).

A face is tested with a set of sample points that includes at least its vertices and
one interior point (e.g. the point at the mid-parameter of the face). Rules are tried
in order and the first match wins (`classify_face`). `tol` is absolute, metres.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L278)

#### `PatchRule.matches`

```python
matches(self, points) -> bool
```

True iff every point of `points` lies on this rule's surface within `tol`.

`kind` is `'plane'` (`x[axis] == value`), `'cylinder'` (distance to the axis
equals `radius`) or `'any'` (always true). An empty point set never matches.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L309)

#### `PatchRule.to_dict`

```python
to_dict(self) -> dict[str, Any]
```

JSON-ready dict; inverse of :meth:`from_dict`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L327)

#### `PatchRule.from_dict`

```python
@classmethod
from_dict(cls, d: Mapping[str, Any]) -> PatchRule
```

Build a rule from the dict produced by :meth:`to_dict`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L333)

### `classify_face`

```python
classify_face(points, rules: Sequence[PatchRule]) -> str | None
```

Name of the first rule matching all `points` of a face, or `None`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/mesh.py#L341)

## `geomcap.core.params`

Shape parameters (frozen contract).

`ParamSpace` is an ordered tuple of `Param`. `theta` is the 1D float64 array whose
i-th entry is the value of `space.names[i]`.

Source: [`geomcap/core/params.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py)

### `Param`

```python
class Param
```

One scalar shape parameter. `lower <= nominal <= upper` is enforced.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L18)

### `ParamSpace`

```python
class ParamSpace
```

Ordered, immutable collection of `Param` with dict <-> theta conversion.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L37)

#### `ParamSpace.params`

```python
@property
params(self) -> tuple[Param, ...]
```

The parameters, in order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L54)

#### `ParamSpace.names`

```python
@property
names(self) -> tuple[str, ...]
```

Parameter names, in order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L59)

#### `ParamSpace.units`

```python
@property
units(self) -> tuple[str, ...]
```

Parameter units, in order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L64)

#### `ParamSpace.dim`

```python
@property
dim(self) -> int
```

Number of parameters.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L69)

#### `ParamSpace.index`

```python
index(self, name: str) -> int
```

Position of `name` in theta.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L82)

#### `ParamSpace.nominal`

```python
nominal(self) -> jax.Array
```

Nominal theta, shape `(dim,)`, float64.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L96)

#### `ParamSpace.bounds`

```python
bounds(self) -> tuple[jax.Array, jax.Array]
```

`(lower, upper)`, each shape `(dim,)`, float64.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L100)

#### `ParamSpace.pack`

```python
pack(self, values: Mapping[str, float]) -> jax.Array
```

dict -> theta. Keys must equal `names` exactly (no missing, no extra).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L106)

#### `ParamSpace.unpack`

```python
unpack(self, theta) -> dict[str, jax.Array]
```

theta -> dict of 0-d float64 arrays (traceable; use `float()` if concrete).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L114)

#### `ParamSpace.check_shape`

```python
check_shape(self, theta) -> jax.Array
```

Return `theta` as float64 `jnp` array, raising if its shape is not `(dim,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L119)

#### `ParamSpace.in_bounds`

```python
in_bounds(self, theta) -> bool
```

True iff `lower <= theta <= upper` componentwise (concrete theta only).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/params.py#L126)

## `geomcap.core.types`

Shared constants, the array alias, and run-directory conventions (frozen contract).

Conventions (spec Part A §4):

* SI units, float64 everywhere, right-handed axes.
* 2D problems live in the x-y plane and are extruded along +z from `z = 0` (patch
  `back`) to `z = w` (patch `front`); default thickness `DEFAULT_W = 0.01` m.
* SDF sign: `phi < 0` inside the solid body, `phi > 0` in the fluid or void.
* Solid indicator `chi`: 1 inside the solid, 0 outside.
* Outward normal `n = grad(phi) / |grad(phi)|` points from solid into fluid.
* `theta` is a 1D float64 `jnp.ndarray` ordered by a `ParamSpace`.

Source: [`geomcap/core/types.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/types.py)

### `runs_dir`

```python
runs_dir() -> Path
```

Root for all generated artefacts: `$GEOMCAP_RUNS_DIR` if set, else `./runs`.

Layout (see docs/CONTRACT.md §7): `runs/logs/<lane>/`, `runs/cache/<shape>/<key>/`,
`runs/pipeline/`, `runs/uq/<id>/`, `runs/test/<lane>/`. The directory is created
on demand. Never hard-code separators; always build paths with `pathlib`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/types.py#L57)

### `log_dir`

```python
log_dir(lane: str) -> Path
```

`runs/logs/<lane>/` (created). `lane` is e.g. `"l3"`, `"phase0"`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/types.py#L69)

### `theta_key`

```python
theta_key(theta, *extra: float) -> str
```

Deterministic 16-hex-character key of `theta` (float64 bytes) plus extra floats.

Used for cache directories: `runs/cache/<shape>/<theta_key(theta, w)>/`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/core/types.py#L76)
