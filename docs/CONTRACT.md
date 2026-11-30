# geomcap contract (frozen at Phase 0)

This contract was frozen before the subpackages were built in parallel lanes (L1 to L6, one per
subpackage). References to "the spec" ("spec Part A §N", "Part B §N", "SPEC L2") are to the original build specification; its technical content and a section map are in `docs/validation.md` (§9). The ownership rules below (§8) record
how the build was split; for contributing today, see `CONTRIBUTING.md`.

This is the document every lane codes against. `geomcap/core/`, `geomcap/shapes/`,
`tests/contract/`, `tests/conftest.py`, `pyproject.toml` and this file are
**architect-owned**: lanes may not edit them. Interface change requests go to the
conductor (spec Part A §3), who has the architect amend the contract once and notifies
all lanes. Where this document and a module docstring disagree, raise it with the
conductor; do not pick one silently.

Contents: 1 conventions · 2 parameter spaces · 3 Geometry semantics · 4 patch tagging ·
5 frozen lane signatures · 6 Mesh structure · 7 files and directories · 8 ownership ·
9 tests · 10 decisions.

## 1. Conventions (spec Part A §4)

| item | rule | where |
|---|---|---|
| units | SI (metres, seconds, kg; angles in **radians**) | everywhere |
| precision | float64; `geomcap/__init__.py` sets `jax_enable_x64=True` | `geomcap/__init__.py` |
| axes | right-handed; 2D problems in x-y, extruded along **+z** from `z=0` (`back`) to `z=w` (`front`) | `core/types.py` |
| thickness | `DEFAULT_W = 0.01` m | `core/types.py` |
| SDF sign | `phi < 0` inside the solid, `phi > 0` in fluid/void (`SDF_INSIDE_SIGN = -1`) | `core/types.py` |
| indicator | `chi = 1` inside the solid, `0` outside (`CHI_INSIDE`, `CHI_OUTSIDE`) | `core/types.py` |
| normal | `n = grad(phi)/norm(grad(phi))`, from solid into fluid | `diff/velocity.py` |
| patch names | `PATCH_NAMES = ("inlet", "outlet", "walls", "body", "front", "back")` | `core/types.py` |
| theta | 1D float64 `jnp.ndarray`, ordering defined by the shape's `ParamSpace` | `core/params.py` |
| arrays | `Array`: `jax.Array` or `np.ndarray` (a type union) | `core/types.py` |
| paths | `pathlib.Path` only; no hard-coded separators; `sys.executable` for subprocesses | all |
| processes | multiprocessing uses spawn: guard entry points with `if __name__ == "__main__"`; <= 4 workers | all |
| line endings | LF for all text, including every OpenFOAM dictionary (`.gitattributes`: `* text=auto eol=lf`); write files with `newline="\n"` | all |

`geomcap/__init__.py` must not import OCP, build123d, cadquery, gmsh or foamlib. Heavy
back-ends are imported lazily inside functions.

## 2. Parameter spaces

`Param(name, nominal, lower, upper, unit)` (frozen; `lower <= nominal <= upper`).
`ParamSpace(params)`: `names`, `units`, `dim`, `len()`, iteration, `space[name]`,
`index(name)`, `nominal() -> (dim,)`, `bounds() -> (lower, upper)`,
`pack(dict) -> theta` (keys must match `names` exactly), `unpack(theta) -> dict` of 0-d
arrays (jit-traceable), `check_shape(theta)`, `in_bounds(theta)`.

| shape | theta order | nominal | bounds | units |
|---|---|---|---|---|
| `CylinderChannel` | `(cx, cy, r)` | `(0.2, 0.2, 0.05)` | cx, cy in `[0.15, 0.25]`; r in `[0.04, 0.06]` | m |
| `Naca4` | `(m, p, t, alpha)` | `(0.02, 0.4, 0.12, 0.0)` = NACA 2412 at 0 incidence | m `[0, 0.09]`, p `[0.1, 0.9]`, t `[0.01, 0.30]`, alpha `[-0.35, 0.35]` | 1, 1, 1, rad |

Bounds are validity bounds of the parametrisation (cylinder well inside the channel; the
L4 O-grid topology must hold over them), not priors.

## 3. Geometry semantics (`core/geometry.py`, `shapes/`)

The `Geometry` Protocol is exactly spec Part A §4, `@runtime_checkable`. Normative meaning:

| member | meaning |
|---|---|
| `space`, `theta` | instance attributes; `theta` float64 `(dim,)` |
| `brep()` | SOLID body as a `build123d.Solid` (`.wrapped` is the `TopoDS_Shape`) |
| `fluid_brep()` | fluid domain as a `build123d.Solid`, or `None` (Naca4 returns `None`) |
| `sdf()` | returns `phi(x, theta)`; `x` `(..., 2)` or `(..., 3)`, result `x.shape[:-1]`. It is the **2D** signed distance of the x-y cross-section, independent of z (the SDF of the infinite extrusion). Pure JAX, jit/grad/vmap-able |
| `boundary_points(n)` | returns `theta -> (n, 3)` points on `phi = 0`, z = 0. Pure JAX |
| `surface_mesh(h, *, domain="solid")` | triangle `Mesh` of the domain's B-rep with patches |
| `volume_mesh(h, kind="tet", *, domain=None)` | tet `Mesh`; default domain: CylinderChannel `"fluid"`, Naca4 `"solid"` |
| `with_theta(theta)` | new instance, same space/options (`w`, `n_points`), given theta |
| `to_step(path, *, domain="solid")` | STEP of the domain; returns `Path` |
| `to_stl(path, h, *, domain="solid")` | STL, `h` = linear deflection (m); returns `Path` |
| `to_openfoam(case_dir, **opts)` | `openfoam.write_case(self, case_dir, **opts)`; returns `Path` |
| `to_glb(path, fields=None, *, h=None)` | GLB of `surface_mesh(h or default_h)`; fields per vertex of that mesh |

Extra members on both shapes: `patch_rules(domain)`, `cache_dir()`, `cached_step(domain)`
(STEP in `runs/cache/<name>/<theta_key>/<domain>.step`, written atomically), `name`,
`default_h` (CylinderChannel 0.005, Naca4 0.01), `w`. Naca4 adds `n_points` (default
200, even) and `points(n=None)`.

### CylinderChannel (DFG 2D-1)
Solid = cylinder centre `(cx, cy)`, radius `r`, `z in [0, w]`. Fluid = box
`[0, 2.2] x [0, 0.41] x [0, w]` minus the cylinder. `sdf` = circle SDF of the solid (it
ignores the channel walls). `boundary_points(n)`: angles `2 pi k / n`, k = 0..n-1, CCW
from +x. Module constants in `shapes/cylinder_channel.py`: `CHANNEL_L = 2.2`,
`CHANNEL_H = 0.41`, `RHO = 1`, `NU = 1e-3`, `U_MAX = 0.3`, `U_MEAN = 0.2`, `D_REF = 0.1`,
`RE = 20`, `CD_REF = 5.5795`, `CL_REF = 0.0106`, `inlet_velocity(y)`,
`force_coefficient(F_per_depth) = 2 F / (rho U_mean^2 D)`.

### Naca4
Unit chord, LE at the origin and TE at `(1, 0)` before rotation; closed TE (last
thickness coefficient `-0.1036`). `alpha` in radians, rotation about the **quarter chord
(0.25, 0)**, **positive alpha = nose up** (clockwise in x-y; freestream along +x sees
angle of attack +alpha):
`x' = 0.25 + (x-0.25) cos a + y sin a`, `y' = -(x-0.25) sin a + y cos a`.

`naca4_points(theta, n)` (`n` even, >= 6), importable from `geomcap.shapes`: `nc = n/2+1`
cosine stations `x_i = (1 - cos(pi i/(nc-1)))/2`; order `[TE, upper (TE->LE, interior),
LE, lower (LE->TE, interior)]`; TE and LE appear once; first point not repeated;
counter-clockwise. `sdf` = `polygon_sdf` of `naca4_points(theta, n_points)`.
`boundary_points(n)` = `n` points equally spaced in arc length **on that same polyline**
starting at the TE (so they lie on `phi = 0` to round-off for any n).

## 4. Patch tagging

`PatchRule(name, kind, axis=2, value=0.0, center=(0,0,0), radius=0.0, tol=1e-6)` in
`core/mesh.py`; `kind` in `{"plane", "cylinder", "any"}`. A B-rep face matches a rule when
**all** its sample points satisfy it within `tol` (absolute, m). Sample points must include
every vertex of the face plus at least one interior point (e.g. the point at the face's
mid-parameter). Rules are ordered; the first match wins (`classify_face(points, rules)`).
`to_dict`/`from_dict` give the JSON form used by the Gmsh worker.

CylinderChannel fluid (`patch_rules("fluid")`), in this order:

| patch | rule |
|---|---|
| back | plane z = 0 |
| front | plane z = w |
| inlet | plane x = 0 |
| outlet | plane x = 2.2 |
| walls | plane y = 0, and plane y = 0.41 (two rules, same name) |
| body | cylinder, axis z, centre (cx, cy), radius r |

CylinderChannel solid: back z = 0, front z = w, body = cylinder. Naca4 solid: back z = 0,
front z = w, body = `any` (every remaining face). Physical tags: `PATCH_NAMES.index(name)+1`
(inlet 1 ... back 6); volume group `domain`, tag 100 (`patch_tag()` in `core/mesh.py`).
OpenFOAM patch types (L4): inlet `patch`, outlet `patch`, walls `wall`, body `wall`,
front/back `empty` (Route A).

## 5. Frozen lane signatures

Lanes may add functions, modules (inside their own files/prefixes, see §8) and
keyword-only options with defaults. They may not rename, remove, reorder positional
arguments, or change return types of what is listed here. Each stub's module docstring
repeats its signatures; stubs raise `NotImplementedError("L<n>: <qualname>")`.

### 5.1 L1 `geomcap.cad`
```
build.cylinder_channel_solid(theta, w) -> build123d.Solid
build.cylinder_channel_fluid(theta, w) -> build123d.Solid      # one solid
build.naca4_solid(theta, w, n) -> build123d.Solid              # from naca4_points(theta, n)
io.write_step(shape, path) -> Path
io.read_step(path) -> build123d.Shape
io.write_brep(shape, path) -> Path
io.read_brep(path) -> build123d.Shape
io.write_stl(shape, path, h, *, angular_deflection=0.5, binary=True) -> Path   # h = linear deflection
io.read_iges(path) -> build123d.Shape
heal.heal(shape, *, tol=1e-6) -> tuple[build123d.Shape, HealReport]
heal.HealReport   # frozen dataclass, minimum fields in geomcap/cad/heal.py
```
`shape` args accept `build123d.Shape` or `TopoDS_Shape`. One fresh OCP reader/writer per
call. Writers create parent dirs.

### 5.2 L2 `geomcap.diff` (pure JAX/NumPy)
Already implemented at Phase 0 in `diff/sdf.py` (L2 takes ownership, must keep these):
```
safe_norm(v, axis=-1); circle_sdf(x, center, r); box_sdf(x, center, half_size)
polygon_sdf(x, vertices); union(a, b); intersection(a, b); difference(a, b)
polygon_area(vertices); resample_closed_polyline(vertices, n)
```
Stubs:
```
indicator.indicator(phi, eps) -> Array          # 0.5 * (1 - tanh(phi / eps))
indicator.default_eps(h) -> float               # 1.5 * h
indicator.chi(phi_fn, x, theta, eps) -> Array
velocity.normals(phi_fn, points, theta) -> (n, 3)
velocity.explicit_velocity(bp_fn, theta) -> (n, 3, d)            # jacfwd of boundary_points
velocity.normal_velocity_explicit(bp_fn, phi_fn, theta) -> (n, d)
velocity.normal_velocity_implicit(phi_fn, points, theta) -> (n, d)   # -(dphi/dtheta)/|grad phi|
```
L2 adds smooth booleans, half-space, transforms in `sdf.py`.

### 5.3 L3 `geomcap.discretize` (meshing)
```
surface.surface_mesh(step_path, h, *, patch_rules=(), out_path=None, timeout=600.0) -> Mesh
surface.check_surface(mesh) -> dict     # watertight, manifold, n_triangles, euler, volume
volume.volume_mesh(step_path, h, kind="tet", patch_rules=(), *, out_path=None,
                   fallback=True, timeout=1800.0) -> Mesh
volume.tetwild_from_surface(mesh, h, *, patch_rules=()) -> Mesh
volume.mesh_quality(mesh) -> dict       # min_scaled_jacobian, n_inverted, volume
gmsh_worker.main(argv=None) -> int      # python -m geomcap.discretize.gmsh_worker --job job.json
```
`h` = target element size (Gmsh `MeshSizeMax`, m). Job JSON keys (frozen): `step`, `out`,
`dim` (2|3), `h`, `h_min`, `kind`, `patch_rules` (list of `PatchRule.to_dict()`); output
`.msh` with physical names per §4, readable by `geomcap.core.mesh.read_mesh`, and
`<out>.report.json` (`ok`, `n_nodes`, `n_elements`, `untagged_faces`, `gmsh_version`,
`wall_time_s`, `log`). Exit 0 iff ok.

### 5.4 L4 `geomcap.discretize.openfoam`
```
class Runner(Protocol): name; flavour; version;
    run(case_dir, argv, log_path, timeout=None) -> int
get_runner() -> Runner | None                  # docker -> wsl -> None; cached; never UAC/reboot
write_case(geometry, case_dir, level=1, route="A", **opts) -> Path   # levels 0, 1 (middle), 2
mesh_case(case_dir, runner=None) -> dict       # ok, check_mesh_failed, n_cells, log_paths
run_case(case_dir, runner=None) -> dict        # C_D, C_L, final_residuals, iterations,
                                               # converged, wall_time_s, log_paths, flavour, version
```
`forceCoeffs`: `magUInf 0.2`, `lRef 0.1`, `Aref 0.1 * w`. Inlet as `nonuniform List` from
inlet face centres using `inlet_velocity`.

### 5.5 L5 `geomcap.uq`
```
priors.Prior (Protocol): space; ppf(u) -> (n, d); mean() -> (d,); cov() -> (d, d)
priors.normal(space, sigma) / truncated_normal(space, sigma, k=4.0) / uniform(space, tol)
priors.default_cylinder_prior(space) -> Prior
sampling.SOBOL_SEED: int
sampling.sobol_thetas(prior, n, seed=SOBOL_SEED) -> (n, d)
sampling.realisations(geometry, thetas) -> list[Geometry]
sampling.materialise(geometry, out_dir, *, h, level=1, steps=("step","stl","mesh","case")) -> dict
sampling.materialise_all(geometries, root, *, workers=4, **kw) -> list[dict]
moments.mc_moments(values, *, n_boot=2000, ci=0.95, seed=0) -> dict   # mean, std, mean_ci, std_ci, n
moments.first_order(J, theta_bar, Sigma, steps) -> dict   # mean, std, grad, var_contributions, evaluations
```

### 5.6 L6 `geomcap.viz`, `geomcap.bridges`
```
viz.gltf.write_glb(mesh, path, fields=None) -> Path    # attributes _<FIELD>, COLOR_0 from first field
viz.gltf.read_glb(path) -> (points, triangles, fields)
bridges.cfdlab.mask(grid_xy, theta, eps, geometry=None) -> chi
bridges.cfdlab.sdf_on_grid(grid_xy, theta, geometry=None) -> phi
bridges.cfdlab.boundary_velocity(n_points, theta, geometry=None) -> (points, normals, V)
bridges.cfdlab.shape_gradient(g_on_boundary, n_points, theta, geometry=None) -> (d,)
```
`geometry=None` means `CylinderChannel()`. No import of `cfdlab` or `uq-twin-lab`.

## 6. Mesh structure (`core/mesh.py`)

`Mesh(points, cells, patches={}, point_data={})`, frozen, arrays copied and read-only.

* `points`: `(N, 3)` float64.
* `cells`: `dict[str, ndarray]`, meshio cell-type name -> `(M, k)` int64. Only the
  top-dimensional cells (one dimension per mesh). `mesh.dim` is that dimension.
* `patches`: `dict[str, dict[str, ndarray]]`, patch name -> {face cell type -> `(F, k)`
  int64}. Volume mesh: boundary faces (dim 2). Surface mesh: subsets of the triangles in
  `cells`. Unmatched boundary faces go under `UNTAGGED = "_untagged"`; a correct mesh has
  no such key.
* `point_data`: `dict[str, ndarray]`, leading dim N.

Helpers: `to_meshio(mesh)`, `from_meshio(m, tag_key=None)`, `write_mesh(mesh, path,
file_format=None)` (`.msh` defaults to binary `gmsh22`, D-015), `read_mesh(path)`,
`Mesh.with_point_data(**f)`, `n_faces(patch)`, `patch_tag(name)`, `cell_dim(type)`.
meshio mapping: `cell_data["gmsh:physical"]` and `field_data[name] = [tag, dim]`.
`from_meshio` accepts Gmsh 2.2 and 4.1 files produced with physical names.

## 7. Files and directories

* `runs/` is git-ignored. Root: `geomcap.core.runs_dir()` = `$GEOMCAP_RUNS_DIR` or
  `./runs`. Layout:
  * `runs/logs/<lane>/` (`log_dir("l1")` ... `log_dir("l6")`, `log_dir("phase0")`)
  * `runs/cache/<shape name>/<theta_key(theta, ...)>/` (STEP cache, L3 default outputs)
  * `runs/test/<lane>/` scratch for slow tests that keep artefacts (else use `tmp_path`)
  * `runs/pipeline/`, `runs/uq/<id>/`, `runs/uq/summary.json` (conductor/L5)
* Gate evidence (numbers quoted in REPORT.md) must be written by tests or scripts to
  files under `runs/logs/<lane>/`, e.g. JSON with the measured value and tolerance.
* No network access at test time; fixed seeds.

## 8. Ownership

| path | owner |
|---|---|
| `geomcap/__init__.py`, `geomcap/core/**`, `geomcap/shapes/**` | architect (frozen) |
| `geomcap/cad/**` | L1 |
| `geomcap/diff/**` | L2 |
| `geomcap/discretize/{surface,volume,gmsh_worker}.py`, new `discretize/mesh_*.py` | L3 |
| `geomcap/discretize/openfoam.py`, new `discretize/foam_*.py` | L4 |
| `geomcap/uq/**` | L5 |
| `geomcap/viz/**`, `geomcap/bridges/**`, `examples/viewer.html` | L6 |
| `examples/run_pipeline.py`, `examples/run_uq.py`, `.github/`, `README.md`, `REPORT.md`, `DECISIONS.md` | conductor |
| `tests/contract/`, `tests/conftest.py`, `pyproject.toml`, `uv.lock`, `tools/`, `LICENSES.md`, `docs/CONTRACT.md` | architect |
| `tests/l1_cad/` ... `tests/l6_viz/` | L1 ... L6 respectively |
| `docs/decisions/L<n>.md` | lane L<n> |

Dependencies: a lane that needs a new package asks the conductor (architect edits
`pyproject.toml`/`uv.lock`).

Allowed imports: only `discretize/gmsh_worker.py` imports `gmsh`; only
`discretize/openfoam.py` and `discretize/foam_*.py` import `foamlib`/`classy_blocks`;
`diff/**` imports only jax, numpy, stdlib, `geomcap`/`geomcap.diff`; `uq/**` never imports
OCP/build123d/cadquery/gmsh/foamlib/classy_blocks/pytetwild. All enforced by
`tests/contract/test_import_isolation.py`.

## 9. Tests

* Run: `uv run pytest tests/<dir> -q`. `--import-mode=importlib` is on, so test file
  basenames may repeat across lane dirs; tests cannot import each other.
* Marker `openfoam`: any test needing a solver. Not deselected by default; the root
  `tests/conftest.py` skips them (with the reason) unless `get_runner()` returns a runner.
  Fixture `openfoam_runner` gives the runner. CI uses `-m "not openfoam"`.
* Marker `slow`: optional, for multi-minute tests.
* `--strict-markers` is on: register new markers with the architect.
* Never weaken, xfail or mock an acceptance test (spec Part A §2).

## 10. Decisions

Lanes write their decision entries to `docs/decisions/L<n>.md` (format of DECISIONS.md:
`## L<n>-NNN <title>`, then **Decision**, **Reason**, **Evidence**, **Owner**). The
conductor merges them into `DECISIONS.md`. Phase 0 decisions are D-006 onwards in
`DECISIONS.md`.
