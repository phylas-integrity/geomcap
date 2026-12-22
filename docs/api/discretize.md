# `geomcap.discretize`

Gmsh meshing, patch tagging, and the OpenFOAM case writers and runners.

## `geomcap.discretize`

Meshing (owner L3: surface.py, volume.py, gmsh_worker.py) and OpenFOAM coupling
(owner L4: openfoam.py).

Gmsh is used ONLY through the subprocess worker `python -m
geomcap.discretize.gmsh_worker`; only gmsh_worker.py may `import gmsh`. foamlib and
classy_blocks are imported ONLY by openfoam.py (and L4's `foam_*.py` helpers).

Source: [`geomcap/discretize/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/__init__.py)

## `geomcap.discretize.foam_blocks`

Route A: parametric structured O-grid for `CylinderChannel`.

Topology (identical for every theta inside the `CylinderChannel` bounds; only vertex
positions move, smoothly in theta):

    NW ------------------- NE ------------------------------- NE_out
    |  \       N       /  |                                     |
    |   P_NW ------ P_NE   |                                     |
    | W  |  cylinder  | E  |               D (downstream)        |
    |   P_SW ------ P_SE   |                                     |
    |  /       S       \  |                                     |
    SW ------------------- SE ------------------------------- SE_out

* The O-grid square is `[0, xb] x [0, H]` with `xb = cx + XB_OFFSET`; its left side is
  the inlet. The four O-grid blocks (S, E, N, W) run from the square to the circle; the
  inner corners `P_*` are the points of the circle in the direction of the square's
  corners, so the diagonals are radial.
* Block D spans `[xb, L] x [0, H]`, graded towards the outlet.
* Cell counts and total expansion ratios depend only on the refinement level, never on
  theta. Level `k` doubles every count of level `k - 1` (refinement ratio 2) at the
  same total expansion ratios, so the levels are geometrically similar.

The pure-numpy description (`route_a_blocks`) is separated from the classy_blocks writer
(`write_block_mesh_dict`) so the topology can be tested without classy_blocks.

Source: [`geomcap/discretize/foam_blocks.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py)

### `LevelSpec`

```python
class LevelSpec
```

Cell counts and expansion ratios of one Route A refinement level.

`n_c` cells along each O-grid side, `n_r` radial cells, `n_d` downstream cells,
`g_r` and `g_d` the total radial and downstream expansion ratios.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L45)

### `level_spec`

```python
level_spec(level: int, base: LevelSpec | None=None, **overrides) -> LevelSpec
```

Counts and expansions of `level`: every count of `base` (default `BASE`)
times `2**level`, at the same total expansion ratios. Keyword `overrides`
(`n_c`, `n_r`, `n_d`, `g_r`, `g_d`) replace fields of the result; they are
for studies only (the defaults are those of the v0.1.0 gates).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L61)

### `Block`

```python
class Block
```

Quadrilateral (CCW from +z) extruded in +z. `arc_mid[i]`: midpoint of edge i
(corner i -> i+1) if that edge is a circular arc, else None. `chops[axis]` =
(count, total_expansion). `patches`: block side -> patch name.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L84)

### `route_a_blocks`

```python
route_a_blocks(theta, level: int=1, spec: LevelSpec | None=None) -> list[Block]
```

Block list for `theta = (cx, cy, r)` at `level` (see module docstring).
`spec` replaces `level_spec(level)` (studies only).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L105)

### `n_cells`

```python
n_cells(level: int, spec: LevelSpec | None=None) -> int
```

Total 2D cell count of the Route A mesh at `level`: `4 n_c n_r + n_d n_c`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L142)

### `topology_signature`

```python
topology_signature(blocks: list[Block]) -> tuple
```

Everything except vertex coordinates: names, arc layout, chops, patches.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L148)

### `inlet_face_centres_y`

```python
inlet_face_centres_y(level: int, spec: LevelSpec | None=None) -> np.ndarray
```

y of the inlet face centres in the analytic (top -> bottom) order of block W.

The inlet edge (NW -> SW) is straight and uniformly divided, so this is exact up to
face ordering; `mesh_case` rewrites the list from the real polyMesh face centres.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L157)

### `write_block_mesh_dict`

```python
write_block_mesh_dict(theta, level: int, w: float, path: Path, spec: LevelSpec | None=None) -> Path
```

Write `system/blockMeshDict` with classy_blocks (LF line endings).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_blocks.py#L167)

## `geomcap.discretize.foam_case`

OpenFOAM case dictionaries written with foamlib.

Steady, laminar, incompressible: `simpleFoam` with `simulationType laminar` on the
openfoam.com flavour (v2512 verified). Every file is written with LF line endings
(foamlib writes bytes; scripts are written with `newline="\n"`).

Source: [`geomcap/discretize/foam_case.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py)

### `write_text_lf`

```python
write_text_lf(path: Path, text: str) -> Path
```

Write `text` as UTF-8 with LF line endings, creating parent directories.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L51)

### `force_function_objects`

```python
force_function_objects(w: float, cofr, patches=('body',), *, mag_u: float=U_MEAN, l_ref: float=D_REF, flavour: str='openfoam.com') -> dict
```

`forceCoeffs` (route A: spec values magUInf 0.2, lRef 0.1, Aref 0.1 w) plus raw
`forces` (for the coefficient-definition check).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L60)

### `write_system`

```python
write_system(case_dir: Path, *, w: float, cofr, max_iter: int, residual_control: float=DEFAULT_RESIDUAL_CONTROL, div_scheme: tuple=('bounded', 'Gauss', 'linearUpwind', 'grad(U)'), grad_scheme: tuple=('Gauss', 'linear'), flavour: str='openfoam.com', patches=('body',), mag_u: float=U_MEAN, l_ref: float=D_REF, u_relax: float=DEFAULT_U_RELAX, n_non_orth: int=DEFAULT_N_NON_ORTH) -> None
```

Write `system/` (controlDict, fvSchemes, fvSolution, force coefficients).

`w` is the case depth, `cofr` the centre of rotation, `max_iter` the SIMPLE
iteration cap; the remaining keywords set schemes, relaxation and reference values.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L90)

### `write_constant`

```python
write_constant(case_dir: Path, flavour: str='openfoam.com') -> None
```

Write `constant/` (transport and turbulence properties) for the given `flavour`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L155)

### `inlet_values`

```python
inlet_values(y: np.ndarray) -> np.ndarray
```

(n, 3) inlet velocity vectors at face-centre heights `y`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L174)

### `write_fields`

```python
write_fields(case_dir: Path, inlet_y: np.ndarray | None, *, front_back: str='empty', walls: str='noSlip', u_inf: float=1.0) -> None
```

`0/U` and `0/p`. Inlet: `nonuniform List<vector>` of the channel profile at
`inlet_y` (route A), or `uniform (u_inf 0 0)` when `inlet_y` is None (route B).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L181)

### `rewrite_inlet`

```python
rewrite_inlet(case_dir: Path, inlet_y: np.ndarray) -> None
```

Replace the inlet `value` list of `0/U` (after the real mesh exists).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L217)

### `write_meta`

```python
write_meta(case_dir: Path, meta: dict) -> Path
```

Write `geomcap_case.json` (case provenance) into `case_dir`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L226)

### `read_meta`

```python
read_meta(case_dir: Path) -> dict
```

Read `geomcap_case.json` from `case_dir`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_case.py#L232)

## `geomcap.discretize.foam_fields`

Host-side reader of an OpenFOAM patch field (L4 foam boundary; moved from L6's
gate test `tests/l6_viz/test_foam_glb.py` at integration, behaviour unchanged).

foamlib is imported lazily inside `read_patch_field`; this module may import it
(CONTRACT section 8: `discretize/foam_*.py`). `geomcap/viz` stays foamlib-free and
takes the plain arrays this returns (`geomcap.viz.fields.patch_surface`).

Source: [`geomcap/discretize/foam_fields.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_fields.py)

### `read_patch_field`

```python
read_patch_field(case_dir, patch: str='body', field: str='p')
```

`(points (P,3), faces [arrays], face_values (F,), time_dir)` of a patch field.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_fields.py#L42)

## `geomcap.discretize.foam_parse`

Parsers for OpenFOAM logs and outputs, and polyMesh face centres.

Pure Python/numpy (plus foamlib for polyMesh files), so they are testable without a solver.

Source: [`geomcap/discretize/foam_parse.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py)

### `parse_check_mesh`

```python
parse_check_mesh(text: str) -> dict
```

checkMesh log -> ok, failed checks, cell count, quality numbers.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L22)

### `parse_solver_log`

```python
parse_solver_log(text: str) -> dict
```

simpleFoam log -> per-iteration initial residuals and summary.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L47)

### `read_dat`

```python
read_dat(path: Path) -> tuple[list[str], np.ndarray]
```

Read an OpenFOAM function-object .dat file: (column names, data (n, k)).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L73)

### `read_dat_series`

```python
read_dat_series(case_dir: Path, fo_name: str, file_name: str) -> tuple[list[str], np.ndarray]
```

Concatenate `postProcessing/<fo>/<startTime>/<file>` over restarts, ordered by
start time; rows of a later restart replace overlapping times of an earlier one.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L97)

### `read_force_coeffs`

```python
read_force_coeffs(case_dir: Path, fo_name: str='forceCoeffs') -> dict[str, np.ndarray]
```

Column arrays (`Time`, `Cd`, `Cl`, ...) of the forceCoeffs output.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L124)

### `read_forces`

```python
read_forces(case_dir: Path, fo_name: str='forces') -> dict[str, np.ndarray]
```

Columns of `forces` output force.dat: Time, total_x.., pressure_x.., viscous_x..

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L133)

### `read_points`

```python
read_points(path: Path) -> np.ndarray
```

Read an OpenFOAM `polyMesh/points` file into an `(n, 3)` array.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L165)

### `read_faces`

```python
read_faces(path: Path) -> list[list[int]]
```

Read an OpenFOAM `polyMesh/faces` file into a list of vertex-index lists.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L172)

### `read_boundary`

```python
read_boundary(path: Path) -> dict[str, dict]
```

polyMesh/boundary -> {patch: {type, nFaces, startFace, ...}} (order preserved).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L178)

### `face_centre`

```python
face_centre(pts: np.ndarray) -> np.ndarray
```

OpenFOAM face centre: area-weighted centroid of the fan about the point average.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L195)

### `patch_face_centres`

```python
patch_face_centres(case_dir: Path, patch: str) -> np.ndarray
```

(nFaces, 3) face centres of `patch` from `constant/polyMesh` (ascii).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_parse.py#L209)

## `geomcap.discretize.foam_runner`

OpenFOAM execution backends.

One runner interface (`Runner` protocol, CONTRACT §5.4) with interchangeable backends,
tried in the order of spec Part B §4:

* `DockerRunner`: one long-lived container (default name `geomcap-foam`, started with
  `sleep infinity` from the official image), commands via `docker exec ... bash -lc`.
  Cases live on the container filesystem under `/cases/<case id>`, never on a bind mount;
  they are copied in and out with `docker cp`. Each host case directory maps to its own
  container directory, so several cases can run concurrently.
* `WslRunner`: `wsl -d Ubuntu -u root`; cases copied to `/root/geomcap_cases`. Only
  used when Docker is unavailable and an OpenFOAM install is found inside the distribution.

`get_runner()` is cached, never pulls an image, never launches Docker Desktop, and never
does anything that could raise UAC. Environment overrides:

* `GEOMCAP_FOAM_BACKEND`: `none` (always None), `docker` or `wsl` (only that one).
* `GEOMCAP_FOAM_IMAGE`: image reference (default `DEFAULT_IMAGE`, i.e.
  `opencfd/openfoam-default:2512@sha256:33fb575a...f319`: the tag is kept for readable
  logs, the digest is what Docker resolves). When the reference carries a digest, the
  probe checks that the local image's RepoDigests contain it and that an existing
  container was created from that same image id; otherwise the backend is rejected with
  the reason in `probe_log()` (verifier N5.3).
* `GEOMCAP_FOAM_CONTAINER`: container name (default `geomcap-foam`).

Source: [`geomcap/discretize/foam_runner.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py)

### `Runner`

```python
class Runner(Protocol)
```

Frozen interface (CONTRACT §5.4).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L52)

#### `Runner.run`

```python
run(self, case_dir: Path, argv: list[str], log_path: Path, timeout: float | None=None) -> int
```

Run `argv` in `case_dir`, log to `log_path`, return the exit code.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L59)

### `flavour_from_version`

```python
flavour_from_version(version: str) -> str
```

`v2512` -> `openfoam.com`; `12` -> `openfoam.org`; else `unknown`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L64)

### `case_id`

```python
case_id(case_dir: Path) -> str
```

Stable, unique, filesystem-safe id of a host case directory.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L74)

### `DockerRunner`

```python
class DockerRunner
```

`docker exec` into one long-lived container; cases copied with `docker cp`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L109)

#### `DockerRunner.exec`

```python
exec(self, script: str, timeout: float | None=None) -> subprocess.CompletedProcess
```

Run a bash script in a login shell (OpenFOAM environment loaded).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L133)

#### `DockerRunner.remote_dir`

```python
remote_dir(self, case_dir: Path) -> str
```

Path of the case inside the container.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L138)

#### `DockerRunner.ensure_running`

```python
ensure_running(self) -> None
```

Start the container again if it stopped (e.g. Docker restarted after a host
sleep); recreate it from the image if it was removed. No remote state is assumed:
every `run` copies the case in afresh and recreates `/cases`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L142)

#### `DockerRunner.copy_in`

```python
copy_in(self, case_dir: Path) -> str
```

Copy the case into the container and return its remote path.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L161)

#### `DockerRunner.copy_out`

```python
copy_out(self, case_dir: Path) -> None
```

Copy the case back from the container into `case_dir`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L174)

#### `DockerRunner.cleanup`

```python
cleanup(self, case_dir: Path) -> None
```

Remove the case from the container.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L182)

#### `DockerRunner.run`

```python
run(self, case_dir: Path, argv: list[str], log_path: Path, timeout: float | None=None, *, copy_in: bool=True, copy_out: bool=True, cleanup: bool=True) -> int
```

Copy the case in, run `argv` in it, copy the whole case (and log) back, then
delete the container copy (`cleanup`; every run copies the case in afresh).

`log_path` is a host path; the command's stdout+stderr go there. Returns the
exit code (137 if the in-container `timeout` killed it).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L187)

### `WslRunner`

```python
class WslRunner
```

`wsl -d <distro> -u root`; cases copied to `/root/geomcap_cases/<case id>`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L222)

#### `WslRunner.exec`

```python
exec(self, script: str, timeout: float | None=None) -> subprocess.CompletedProcess
```

Run a bash script in a WSL login shell with the OpenFOAM environment sourced.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L233)

#### `WslRunner.run`

```python
run(self, case_dir: Path, argv: list[str], log_path: Path, timeout: float | None=None) -> int
```

Copy the case into WSL, run `argv`, copy the case back, return the exit code.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L245)

### `probe_log`

```python
probe_log() -> list[str]
```

Messages recorded by the last `get_runner()` probe (why a backend was rejected).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L272)

### `docker_runner`

```python
docker_runner(image: str, container: str, *, env_script: str='', user: str='', probe_timeout: float=120.0) -> DockerRunner | None
```

A `DockerRunner` for another image (e.g. an openfoam.org image), in its own
container, probed like the default backend (never pulls; a digest in `image` is
enforced). `env_script` is sourced before every command and `user` is passed to
`docker exec -u` (the openfoam.org images need `/opt/openfoam<N>/etc/bashrc` and
`root`, because their default user cannot create `/cases`). Not cached and
independent of `get_runner()`, whose default image is unchanged. Returns None, with
the reason in `probe_log()`, if unavailable.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L368)

### `get_runner`

```python
get_runner() -> Runner | None
```

First available backend, docker -> wsl, else None. Cached per process.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_runner.py#L388)

## `geomcap.discretize.foam_snappy`

Route B: blockMesh + snappyHexMesh around an STL (`Naca4`), extruded to 2D.

Layout of a route-B case directory::

    case/                 2D case (front/back `empty`) produced by extrudeMesh
      snappy/             3D slab case: blockMesh background + snappyHexMesh

Steps (`MESH_SCRIPT`): blockMesh and snappyHexMesh in `snappy/` (slab `z in [0, h0]`
around the STL, which is stretched in z only so that it pierces both slab faces; the
section in x-y is untouched); `extrudeMesh` of the slab's back patch by one layer of
thickness `w`; `createPatch` turns the extruded faces into `front`/`back`
(`empty`); `transformPoints` puts the mesh at `z in [0, w]`; `checkMesh`.
The template is the OpenFOAM tutorial `incompressible/pimpleFoam/RAS/wingMotion`.

Source: [`geomcap/discretize/foam_snappy.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py)

### `read_stl`

```python
read_stl(path: Path) -> np.ndarray
```

Triangles `(n, 3, 3)` from a binary or ascii STL.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py#L46)

### `write_stl_ascii`

```python
write_stl_ascii(tris: np.ndarray, path: Path, solid: str='body') -> Path
```

Write triangles `(n, 3, 3)` as an ASCII STL named `solid` and return the path.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py#L60)

### `stretch_z`

```python
stretch_z(tris: np.ndarray, w: float, z_lo: float, z_hi: float) -> np.ndarray
```

Affine map z in [0, w] -> [z_lo, z_hi]; x, y unchanged (extrusion-direction only).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py#L77)

### `write_route_b`

```python
write_route_b(geometry, case_dir: Path, *, level: int=1, stl_h: float | None=None) -> dict
```

Write `snappy/` (blockMeshDict, snappyHexMeshDict, STL) and the 2D extrude
dictionaries. Returns info for `write_case`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py#L162)

### `finish_route_b`

```python
finish_route_b(case_dir: Path) -> None
```

Nothing extra at present (hook kept for symmetry with route A).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/foam_snappy.py#L229)

## `geomcap.discretize.gmsh_worker`

Gmsh subprocess worker. The ONLY module allowed to `import gmsh`.

Invocation (from surface.py / volume.py, never in-process):

    [sys.executable, "-m", "geomcap.discretize.gmsh_worker", "--job", <job.json>]

Job JSON (FROZEN keys; L3 may add optional keys):

    {"step": str,            # input STEP path
     "out": str,             # output .msh path (physical names kept)
     "dim": 2 | 3,           # 2 = surface triangulation, 3 = tetrahedra
     "h": float,             # target size (MeshSizeMax), metres
     "h_min": float | null,  # optional MeshSizeMin
     "kind": "tet",
     "patch_rules": [PatchRule.to_dict(), ...]}

Optional keys added by L3:

    "occ_target_unit": str   # Gmsh `Geometry.OCCTargetUnit`; default "M": coordinates
                             # come back in SI metres whatever length unit the STEP
                             # declares (L1's write_step declares metres; L3-002)
    "num_threads": int       # Gmsh General.NumThreads (default 1: shared machine)
    "algorithm": int         # Gmsh Mesh.Algorithm (2D), default 6 (Frontal-Delaunay)
    "algorithm3d": int       # Gmsh Mesh.Algorithm3D, default 1 (Delaunay)

Optional opt-in keys (CFD accuracy study, `docs/decisions/cfd-accuracy.md`); when a key
is absent the Gmsh default is left untouched:

    "optimize": int              # Gmsh Mesh.Optimize (tet optimiser; Gmsh default 1)
    "optimize_netgen": int       # Gmsh Mesh.OptimizeNetgen (Gmsh default 0)
    "optimize_threshold": float  # Gmsh Mesh.OptimizeThreshold (Gmsh default 0.3)

Output: `out` (binary MSH 2.2, D-015) with one physical group per patch name (tag =
`patch_tag(name)`, see geomcap/core/mesh.py) plus the volume group `domain` (tag 100)
when dim == 3, readable by `geomcap.core.mesh.read_mesh`. Surfaces that match no rule
go to a physical group named `_untagged` so they are never silently dropped. With no
rules at all and dim == 2, every surface goes to `domain` (tag 100). The report
`<out>.report.json` has keys "ok", "n_nodes", "n_elements", "untagged_faces",
"gmsh_version", "wall_time_s", "log", plus "faces" (per B-rep face: tag, patch, number of
sample points), "n_volumes", "n_surfaces", "occ_target_unit", "error".
Exit code 0 iff ok. Entry point guarded by `if __name__ == "__main__"` (Windows spawn).

Face classification follows docs/CONTRACT.md §4: the sample points of a face are all its
vertices, the midpoint (in parameter space) of every bounding curve, and the point at the
face's mid-parameter; `classify_face` picks the first rule that all of them satisfy.

Source: [`geomcap/discretize/gmsh_worker.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/gmsh_worker.py)

### `run_job`

```python
run_job(job: dict) -> dict
```

Run one meshing job in this process (call only from the worker process).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/gmsh_worker.py#L82)

### `main`

```python
main(argv: list[str] | None=None) -> int
```

Run the job JSON given by `--job`; write `<out>.report.json`; exit 0 iff ok.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/gmsh_worker.py#L167)

## `geomcap.discretize.mesh_util`

L3 helpers shared by surface.py and volume.py. Never imports gmsh.

* `run_worker`: one Gmsh job in a fresh subprocess `[sys.executable, "-m",
  "geomcap.discretize.gmsh_worker", "--job", job.json]`, files only.
* `default_out_path`: where meshes go when the caller gives no `out_path`.
* topology helpers: `compact`, `tet_signed_volumes`, `tet_boundary_faces`,
  `row_keys`, `edge_counts`.

Source: [`geomcap/discretize/mesh_util.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py)

### `MeshingError`

```python
class MeshingError(RuntimeError)
```

The Gmsh worker failed; `report` is its JSON report (or a stub on timeout).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L28)

### `default_out_path`

```python
default_out_path(step_path: Path, h: float, dim: int, rules: Sequence[PatchRule]) -> Path
```

`<step dir>/<stem>.<tri|tet>.h<h>.<rules hash>.msh` when the STEP lives under
`runs/`; otherwise `runs/cache/l3/<hash of the STEP path>/...`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L40)

### `atomic_replace`

```python
atomic_replace(src: Path, dst: Path) -> None
```

`os.replace`; on Windows a destination held open by a concurrent reader cannot be
replaced. `dst` only ever appears through a completed replace, so an existing `dst`
is a finished result of the same job and is kept.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L61)

### `run_worker`

```python
run_worker(step_path, out_path: Path, dim: int, h: float, *, h_min: float | None=None, patch_rules: Sequence[PatchRule]=(), timeout: float=600.0, **extra) -> dict
```

Run one Gmsh job in a subprocess and return its report. Raises `MeshingError` when
the worker exits non-zero or times out.

The worker writes to a private temporary name next to `out_path`; the mesh is moved
into place with `os.replace` only on success. Concurrent jobs for the same
`out_path` (for example two pytest-xdist workers meshing the same cached STEP)
therefore never read a half-written file.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L72)

### `row_keys`

```python
row_keys(a: np.ndarray) -> np.ndarray
```

Orientation-independent hashable keys (sorted vertex ids) of connectivity rows.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L120)

### `row_key_bytes`

```python
row_key_bytes(a: np.ndarray) -> list[bytes]
```

Like `row_keys` but as `bytes` (hashable, for dict lookups).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L126)

### `compact`

```python
compact(points: np.ndarray, cells: dict, patches: dict)
```

Drop unreferenced points; return (points, cells, patches) re-indexed.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L132)

### `tet_signed_volumes`

```python
tet_signed_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray
```

Signed volume of each tetrahedron; negative means inverted.

`points` is `(n, 3)` and `tets` is `(m, 4)` indices.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L146)

### `tet_boundary_faces`

```python
tet_boundary_faces(tets: np.ndarray) -> np.ndarray
```

Faces that belong to exactly one tet, wound outward w.r.t. their tet.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L161)

### `edge_counts`

```python
edge_counts(tris: np.ndarray)
```

(undirected edge -> count, directed edge -> count) as arrays: returns
`(n_boundary_edges, n_nonmanifold_edges, n_bad_directed, n_edges)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/mesh_util.py#L170)

## `geomcap.discretize.openfoam`

OpenFOAM case writing and running.

The ONLY module (with L4's `discretize/foam_*.py` helpers) allowed to import foamlib or
classy_blocks. All solver execution goes through a `Runner` (spec Part B section 4).

FROZEN signatures (CONTRACT §5.4):

    class Runner(Protocol): name, flavour, version,
        run(case_dir, argv, log_path, timeout=None) -> int
    get_runner() -> Runner | None                      # docker -> wsl -> None; cached
    write_case(geometry, case_dir, level=1, route="A", **opts) -> Path
    mesh_case(case_dir, runner=None) -> dict           # ok, check_mesh_failed, n_cells, log_paths
    run_case(case_dir, runner=None) -> dict            # C_D, C_L, final_residuals, iterations,
                                                       # converged, wall_time_s, log_paths, ...

Typical use (L5)::

    from geomcap.discretize import openfoam
    g = CylinderChannel(theta)
    openfoam.write_case(g, case_dir, level=1)          # Route A, middle level
    res = openfoam.run_case(case_dir)                  # meshes if needed, solves, parses
    res["C_D"], res["converged"]

Route A (`CylinderChannel`): classy_blocks O-grid, see `foam_blocks`. Route B
(`Naca4`): blockMesh + snappyHexMesh around `geometry.to_stl` in a 3D slab, then
`extrudeMesh` to one cell thick with `front`/`back` `empty`, see `foam_snappy`.

Source: [`geomcap/discretize/openfoam.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py)

### `solve_script`

```python
solve_script(solver: str, window: int=foam_case.CD_WINDOW, cd_tol: float=foam_case.CD_CHANGE_TOL, max_chunks: int=foam_case.MAX_EXTEND_CHUNKS, coeff_file: str='coefficient.dat') -> str
```

Phase 1: solve until residualControl (or max_iter). Phase 2: continue in chunks of
`window` iterations with residualControl removed until max - min of C_D over the last
`window` iterations is below `cd_tol` (at most `max_chunks` chunks). So at least
`window` iterations always follow phase 1 and the window criterion is evaluable;
`coeff_file` is the forceCoeffs output name (openfoam.org: `forceCoeffs.dat`);
`run_case` re-evaluates the full criterion in Python. Dictionaries are restored.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L57)

### `write_case`

```python
write_case(geometry, case_dir, level: int=1, route: str='A', **opts) -> Path
```

Write a complete case (runs nothing). Returns `case_dir`.

Options (keyword): `max_iter` (default by level), `residual_control`
(simpleFoam stop tolerance, default 1e-8), `div_scheme` (tuple of tokens),
`grad_scheme` (tuple, default `("Gauss", "linear")`), `flavour` (default
`"openfoam.com"`), and for route B `stl_h`. Study-only route A option:
`block_spec`, a dict of `foam_blocks.LevelSpec` field overrides (`n_c`, `n_r`,
`n_d`, `g_r`, `g_d`) applied to `level_spec(level)`; levels 3 and 4 are
accepted (`foam_blocks.EXTENDED_LEVELS`). Defaults are those of the v0.1.0 gates.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L122)

### `mesh_case`

```python
mesh_case(case_dir, runner=None, *, timeout: float=3600.0) -> dict
```

Run the mesh script (blockMesh [+ snappy/extrude] + checkMesh), parse checkMesh,
and rewrite the inlet list of `0/U` from the real inlet face centres.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L208)

### `convergence`

```python
convergence(cd: np.ndarray, final_residuals: dict, *, window: int=foam_case.CD_WINDOW, res_tol: float=foam_case.RESIDUAL_TOL, cd_tol: float=foam_case.CD_CHANGE_TOL) -> dict
```

Spec criterion: all final initial residuals < 1e-6 AND C_D change < 1e-6 over the
last `window` iterations (max - min of the C_D history in that window).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L252)

### `run_case`

```python
run_case(case_dir, runner=None, *, timeout: float=4 * 3600.0) -> dict
```

Mesh if needed, run the steady solver, parse residuals and force coefficients.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L267)

### `solve_cd`

```python
solve_cd(geometry, case_dir, level: int=1, runner=None, **opts) -> dict
```

Convenience for L5: `write_case` (route A) then `run_case`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/openfoam.py#L331)

## `geomcap.discretize.surface`

Surface triangulation via the Gmsh worker, plus checks.

FROZEN signatures:

    surface_mesh(step_path, h, *, patch_rules=(), out_path=None, timeout=600.0) -> Mesh
        Triangulate every B-rep face of `step_path` with target size `h` (metres,
        Gmsh MeshSizeMax). Returns a `Mesh` with `cells={"triangle": ...}` and, if
        `patch_rules` is non-empty, `patches` = triangles grouped by the rule that
        matches their B-rep face (dim-2 patches, see geomcap/core/mesh.py). `out_path`
        (`.msh`) defaults to a file under `runs/cache`.
    check_surface(mesh) -> dict
        Keys at least: "watertight" (bool), "manifold" (bool), "n_triangles" (int),
        "euler" (int), "volume" (float, enclosed volume if watertight else nan); checked
        with manifold3d and trimesh.

L3 additions (keyword-only, defaults keep the frozen behaviour): `surface_mesh(...,
h_min=None, report=None, **worker_options)`; `report` (a dict) receives the worker
report. Unused Gmsh nodes are dropped, and triangles are re-wound consistently with
outward normals (trimesh `fix_winding` + `fix_inversion`; this changes no vertex and
no connectivity, so it cannot make an open surface watertight).

Source: [`geomcap/discretize/surface.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/surface.py)

### `surface_mesh`

```python
surface_mesh(step_path, h: float, *, patch_rules=(), out_path=None, timeout: float=600.0, h_min: float | None=None, report: dict | None=None, **worker_options) -> Mesh
```

Triangulate the surface of a STEP file with Gmsh at target size `h`.

Gmsh runs in an isolated subprocess. `patch_rules` tag the boundary patches; `report`,
if given, is filled with the worker report. Returns a :class:`~geomcap.core.mesh.Mesh`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/surface.py#L53)

### `check_surface`

```python
check_surface(mesh: Mesh) -> dict
```

Watertightness and manifoldness, checked independently with trimesh, manifold3d
and an explicit edge count. `watertight`: no boundary edge (every undirected edge
shared by exactly two triangles) AND trimesh `is_watertight` AND manifold3d builds
a valid Manifold. `manifold`: no edge with more than two triangles, consistent
winding (each directed edge used once; trimesh `is_winding_consistent`) AND
manifold3d status `NoError`. Only referenced vertices count.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/surface.py#L85)

## `geomcap.discretize.volume`

Volume meshing via the Gmsh worker with pytetwild fallback.

FROZEN signatures:

    volume_mesh(step_path, h, kind="tet", patch_rules=(), *, out_path=None,
                fallback=True, timeout=1800.0) -> Mesh
        `kind="tet"` (required; L3 may add others). Returns `cells={"tetra": ...}` and
        `patches` = boundary triangles per rule (dim-2 faces of a dim-3 mesh). Every
        boundary face is tagged; faces matching no rule go under `UNTAGGED` and the L3
        gate asserts that key is absent. `fallback`: if Gmsh fails or the surface is not
        watertight, use `tetwild_from_surface`.
    tetwild_from_surface(mesh, h, *, patch_rules=()) -> Mesh
        pytetwild tet mesh from a (possibly non-watertight) triangle surface `Mesh`.
    mesh_quality(mesh) -> dict
        Keys at least: "min_scaled_jacobian" (float), "n_inverted" (int), "volume" (float).

Routing in `volume_mesh`: (1) Gmsh surface triangulation of the STEP and
`check_surface`; (2) if watertight, Gmsh tetrahedralisation; (3) if (1) is not
watertight, or (2) fails, and `fallback` is true, `tetwild_from_surface` on the
surface from (1). The route taken is written to `<out>.route.json` and, when the
keyword-only `report` dict is given, into it (keys "route", "reason", "surface_check",
"worker", ...).

Boundary faces of the final tet mesh are recomputed from the tets (faces with exactly
one tet), wound outward with respect to their tet, and matched to the worker's patch
triangles; any boundary face that no patch contains goes to `UNTAGGED`.

Source: [`geomcap/discretize/volume.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/volume.py)

### `volume_mesh`

```python
volume_mesh(step_path, h: float, kind: str='tet', patch_rules=(), *, out_path=None, fallback: bool=True, timeout: float=1800.0, h_min: float | None=None, report: dict | None=None, tetwild_options: dict | None=None, **worker_options) -> Mesh
```

Tetrahedral mesh of a STEP solid at target size `h`.

`kind` must be `'tet'`. If the Gmsh route fails and `fallback` is true, pytetwild is
used. `report` is filled with what happened. Returns a :class:`~geomcap.core.mesh.Mesh`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/volume.py#L103)

### `tetwild_from_surface`

```python
tetwild_from_surface(mesh: Mesh, h: float, *, patch_rules=(), report: dict | None=None, epsilon_abs: float | None=None, num_threads: int=2, **tetwild_kw) -> Mesh
```

fTetWild (pytetwild) tet mesh of a triangle surface, which may have holes.

`h` is the absolute ideal edge length. `epsilon_abs` is the envelope (max distance
of the output boundary from the input surface), default `h / 10`. Tets come back
positively oriented: if fTetWild's convention gives negative signed volumes for the
majority, columns 1 and 2 are swapped for ALL tets (a convention change; any tet still
non-positive afterwards is genuinely inverted and shows in `mesh_quality`).

Boundary faces are tagged with `patch_rules` (tolerance widened to `epsilon_abs`)
and, where no rule matches, with the patch of the nearest input triangle (by centroid)
if the input carries patches; otherwise `UNTAGGED`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/volume.py#L166)

### `mesh_quality`

```python
mesh_quality(mesh: Mesh) -> dict
```

Tet meshes: signed volumes and scaled Jacobian. For a linear tet every corner
Jacobian determinant equals `6 V` (signed), so the scaled Jacobian is
`sqrt(2) * 6 V / max_corner(product of the three edge lengths at that corner)`;
1 for the regular tet, <= 0 for an inverted or degenerate tet. `n_inverted` counts
tets with `V <= 0`. Triangle meshes: see `_tri_quality`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/discretize/volume.py#L265)
