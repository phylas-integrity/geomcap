# Technical requirements and validation

This document states what geomcap 0.1.0 is required to do, the acceptance gates that
decide whether it does, and how each gate is tested. Measured results for the 0.1.0 build
are in [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md); every number quoted here is taken from it. The judgement
calls that define some gates precisely are in [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md).

Contents: 1 scope · 2 engineering rules · 3 environment · 4 conventions and interfaces ·
5 acceptance gates · 6 integration requirements · 7 evidence and reporting · 8 running the
validation · 9 section map.

## 1. Scope

geomcap turns parametric CAD into analysis-ready geometry with shape-parameter uncertainty:

```
theta (shape params)
  -> exact B-rep (build123d / OCCT) -> STEP, STL
  -> differentiable SDF + solid mask + boundary velocity (pure JAX)
  -> surface and volume meshes with tagged patches (Gmsh, fTetWild)
  -> OpenFOAM case, mesh, steady solve, force coefficients
  -> 64 Sobol geometry realisations -> C_D mean/std vs first-order estimate
  -> GLB export with per-vertex fields
```

Boundaries of 0.1.0:

- geomcap does not import, vendor or read any downstream solver package. The only contact
  point for solvers is `geomcap/bridges/cfdlab.py`, which exposes plain arrays and callables
  and is tested against a synthetic grid.
- Out of scope: free-form deformation, reality capture (photogrammetry, point clouds,
  splatting), Bayesian scan inversion, isogeometric analysis, neural operators, GPU work and
  custom C++.
- geomcap does not implement a geometry kernel. It wraps existing libraries.

## 2. Engineering rules

These rules apply to every acceptance test and to every reported number.

1. An acceptance test is never weakened, deleted, mocked or marked xfail to make it pass.
   A failing test is investigated until the cause is found.
2. A tolerance is never changed silently. If a tolerance is believed to be wrong, the test
   stays failing and the evidence (numbers, log paths) is recorded in [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md).
3. No mechanism or explanation is stated unless it has been checked against data.
   Unverified ideas are listed under "Hypotheses, untested".
4. Every number in [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) comes from a file written by the run, cited next to it.
5. Absolute magnitudes are reported alongside any ratio or percentage.
6. Skips are explicit and listed. A skipped test is not a passed test.
7. No network access at test time. Tests are deterministic: fixed seeds, fixed Sobol
   scrambling seed.
8. Licence hygiene: Gmsh and foamlib/OpenFOAM are copyleft. Each is kept behind a module
   boundary. Gmsh is invoked only through a subprocess worker
   (`python -m geomcap.discretize.gmsh_worker`) that exchanges files, so it can be swapped
   out. Nothing in `geomcap/diff/` or `geomcap/uq/` imports OCP, gmsh or foamlib.
9. `geomcap/diff/` is pure JAX and NumPy, enforced by an import-isolation test.

## 3. Environment

### 3.1 Python and dependencies

- CPU only, headless: no GUI calls and no on-screen rendering.
- Python 3.12, environment and lockfile managed by uv. Every dependency is pinned exactly in
  `pyproject.toml`, and `uv.lock` is committed.
- JAX runs on CPU with `jax_enable_x64=True`, set on `import geomcap`.
- Pinned versions of the main dependencies: build123d 0.13.0, cadquery-ocp 8.0.1.1.0,
  gmsh 4.15.2, manifold3d 3.5.5, pytetwild 0.4.2, foamlib 1.10.6, classy-blocks 1.12.2,
  jax/jaxlib 0.12.1, numpy 2.5.5, scipy 1.18.1, trimesh 5.2.2, meshio 5.3.5, pyvista 0.49.3.
  Dev: pytest 9.2.0, pytest-xdist 3.8.0, pytest-cov 7.1.0, coverage 7.17.5, ruff 0.17.6.
  (0.1.0 was validated with manifold3d 3.5.2, foamlib 1.10.5 and classy-blocks 1.12.1; the
  bumps were checked with the full suite including OpenFOAM, see `CHANGELOG.md`.)

### 3.2 Platform

geomcap runs natively on Linux and Windows. On Windows:

- `pathlib` everywhere, no hard-coded path separators, and `sys.executable` to start the
  Gmsh worker;
- multiprocessing uses spawn, so entry points are guarded with `if __name__ == "__main__"`;
- every OpenFOAM dictionary and script is written with LF line endings, and `.gitattributes`
  enforces LF in the repository.

### 3.3 OpenFOAM

OpenFOAM is optional. All solver execution goes through one runner interface with
interchangeable backends, tried in order:

1. **Docker**, official OpenFOAM image (tag and digest recorded). One long-lived container,
   commands through `docker exec`. Cases live on the container filesystem, not a bind
   mount, and are copied in and out with `docker cp`. foamlib writes cases on the host; only
   OpenFOAM commands run in the container.
2. **WSL**, an Ubuntu distribution with OpenFOAM installed, driven as root.
3. **None.** Solver tests carry the `openfoam` marker and report as SKIPPED with the reason.

The runner never pulls an image, never triggers an elevation prompt or a reboot, and detects
the flavour (openfoam.com `vNNNN` or openfoam.org) from `$WM_PROJECT_VERSION`. Dictionaries
are written for the detected flavour. Details: [`openfoam-backend.md`](openfoam-backend.md).

### 3.4 Parallelism

Process-level parallelism only, at most 4 workers in total: `GEOMCAP_MAX_WORKERS` (default
and hard cap 4) is divided across pytest-xdist workers by `geomcap.parallel`. Gmsh runs with
one thread.

### 3.5 Continuous integration

Lint plus the full suite without the `openfoam` marker, on Python 3.12, on both
`ubuntu-latest` and `windows-latest`, installed with `uv sync --locked`
(`.github/workflows/ci.yml`).

## 4. Conventions and interfaces

The conventions and interfaces are frozen in [`CONTRACT.md`](CONTRACT.md) and summarised in
[`conventions.md`](conventions.md). In short:

- SI units, float64 everywhere. Right-handed axes; 2D problems live in the x-y plane and are
  extruded along +z with thickness `w` (default 0.01 m).
- SDF sign: negative inside the solid body, positive in the fluid or void.
- Solid indicator `chi`: 1 inside the solid, 0 outside.
- Normal `n = grad(phi) / |grad(phi)|`, pointing from solid into fluid.
- Patch names are fixed strings: `inlet`, `outlet`, `walls`, `body`, `front`, `back`.
- `theta` is a 1D array whose ordering is defined by a `ParamSpace`.

### 4.1 Package layout

```
geomcap/
  core/        geometry.py  params.py  mesh.py  types.py
  cad/         build.py  io.py  heal.py
  diff/        sdf.py  indicator.py  velocity.py
  discretize/  surface.py  volume.py  gmsh_worker.py  openfoam.py  foam_*.py  mesh_util.py
  uq/          priors.py  sampling.py  moments.py
  bridges/     cfdlab.py
  viz/         gltf.py  fields.py
  shapes/      cylinder_channel.py  naca4.py
```

### 4.2 Geometry protocol

```python
class Geometry(Protocol):
    space: ParamSpace
    theta: jnp.ndarray
    def brep(self): ...                                   # OCCT shape of the SOLID body
    def fluid_brep(self): ...                             # OCCT shape of the fluid domain, if any
    def sdf(self) -> Callable[[Array, Array], Array]: ... # phi(x, theta), JAX, batched over x
    def surface_mesh(self, h: float) -> Mesh: ...
    def volume_mesh(self, h: float, kind: str = "tet") -> Mesh: ...
    def boundary_points(self, n: int) -> Callable[[Array], Array]: ...  # theta -> (n,3), JAX
    def with_theta(self, theta) -> "Geometry": ...
    def to_step(self, path): ...
    def to_stl(self, path, h): ...
    def to_openfoam(self, case_dir, **opts): ...
    def to_glb(self, path, fields: dict[str, Array] | None = None): ...
```

`sdf` and `boundary_points` must be importable and callable without OCP installed. The JAX
definitions of each shape depend only on `geomcap.diff`.

### 4.3 Reference shapes

1. **`CylinderChannel`**: the DFG 2D-1 benchmark (Schäfer et al. 1996, see `NOTICE`).
   Channel `[0, 2.2] x [0, 0.41]`, cylinder centre `(0.2, 0.2)`, radius `0.05`,
   `theta = (cx, cy, r)`. Fluid `rho = 1`, `nu = 1e-3`. Inlet
   `U(y) = 4 * 0.3 * y * (0.41 - y) / 0.41**2`, mean velocity 0.2, `Re = 20`. Coefficients
   `C_D = 2 F_D / (rho * 0.2**2 * 0.1)` per unit depth, and likewise `C_L`. Reference values
   `C_D = 5.5795`, `C_L = 0.0106` (the FeatFlow DFG 2D-1 values rounded to four decimals; see
   `docs/conventions.md`).
2. **`Naca4`**: `theta = (m, p, t, alpha)`, unit chord, closed trailing edge (last
   thickness coefficient `-0.1036`), cosine-spaced points. Its SDF is the signed distance to
   the closed polyline built from those points inside JAX, so it is differentiable in theta.

### 4.4 Contract gate

- `uv sync` succeeds from scratch, and `pytest tests/contract` passes: protocol conformance,
  pack/unpack round trip, and import isolation for `diff/` and `uq/`.
- `LICENSES.md` is generated from installed package metadata (not written by hand): one row
  per dependency with its SPDX id, the source of the claim, and a "verify before shipping"
  flag where the metadata is missing or ambiguous.

0.1.0 result: 51 contract tests passed; `LICENSES.md` has 115 runtime and 6 dev rows, 24
flagged VERIFY.

## 5. Acceptance gates

Each gate is an ordinary pytest test with a real assertion of the stated quantity at the
stated tolerance (or tighter). Each test writes its measured value, tolerance, inputs and
pass flag to `runs/logs/<area>/<test>.json`. Gate IDs (L1.1 ... L6.4) match the rows of
[`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) §1. "Measured" is the 0.1.0 result from that table.

### 5.1 Exact geometry (`geomcap/cad/`), tests in `tests/l1_cad/`

Requirements: build123d model functions `theta -> shape` for both reference shapes (solid
body and fluid domain); STEP, BREP and STL export and STEP and IGES import through OCP, one
reader or writer per call; healing (ShapeFix and sewing) on import with a report of
tolerances, free edges and fixed faces.

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L1.1 | STEP round trip (write, read back): volume and surface area agree | rel 1e-6 | max rel 1.3e-13 (vol), 4.0e-13 (area) |
| L1.2 | `CylinderChannel` fluid volume equals `(2.2 * 0.41 - pi r^2) * w`, for 5 values of theta | rel 1e-6 | max rel 1.9e-16 |
| L1.3 | `Naca4` area equals the JAX polygon area of the same points | rel 1e-4 | max rel 9.2e-15 |
| L1.4 | A deliberately unsewn shell, imported through `heal`, becomes a valid closed solid with a non-empty report | valid, closed, V > 0 | 24 free edges in, 0 out |

### 5.2 Differentiable geometry (`geomcap/diff/`), tests in `tests/l2_diff/`

Requirements: SDF primitives (circle/cylinder, box, half-space), an exact polygon SDF,
union/intersection/difference and smooth variants with a blend radius, transforms; the
indicator `chi(x, theta; eps) = 0.5 * (1 - tanh(phi / eps))` with default
`eps = 1.5 * grid spacing`; boundary velocity by two routes that must agree:
(a) explicit, `jax.jacfwd` of `boundary_points` with respect to theta;
(b) implicit, `V.n = -(d phi / d theta) / |grad phi|` on the zero level set.

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L2.1 | Eikonal: `abs(norm(grad phi) - 1)` for circle and box away from the medial axis; for the polygon SDF away from vertices | 1e-8 / 1e-8 / 1e-6 | 2.2e-16 each |
| L2.2 | Circle: `V.n` for r equals 1, for cx equals `n_x`, for cy equals `n_y`, by both routes | 1e-10 | 5.6e-16 |
| L2.3 | Integral of `chi` over a uniform grid converges to `pi r^2` (observed order reported); `jax.grad` of it w.r.t. r is within 1 % of `2 pi r` at spacing `r / 40` | converge; 1 % | order 2.000; rel err 9.1e-8 |
| L2.4 | `jax.grad` of a mask functional matches central finite differences for every parameter of both shapes | rel 1e-5 | 1.9e-10 (cylinder), 8.5e-9 (NACA) |
| L2.5 | `max abs(phi(x) - d(x)) < h / 10`, with `d` the distance to the OCCT tessellation at size h, on 10^4 points, both shapes, 3 values of theta | h/10 | cylinder 1.22e-4 m vs 5e-4 m |

Precise definitions (exclusion radii near the medial axis and vertices, the tessellation
deflection used for "size h", the FD step) are in [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) L2-001 to L2-005.

### 5.3 Meshing (`geomcap/discretize/`), tests in `tests/l3_mesh/`

Requirements: a Gmsh subprocess worker (input: STEP path, sizes, patch tagging rules, output
path; output: a mesh with physical groups named by the patch convention); surface
triangulation with watertightness and manifold checks (manifold3d and trimesh); tet meshing
with a pytetwild fallback when the surface is not watertight.

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L3.1 | Surface meshes of both solids are watertight and manifold, at 3 sizes | all true | 0 boundary, 0 non-manifold edges |
| L3.2 | All six patches present and non-empty on the `CylinderChannel` fluid mesh; no untagged boundary face | 0 untagged | 0 of 44488 faces untagged |
| L3.3 | Mesh volume converges to the B-rep volume under refinement | rel < 1e-3 at the finest size | solid 7.78e-5, fluid 4.18e-5 |
| L3.4 | Minimum scaled Jacobian reported per mesh; no inverted cells | 0 inverted | 0 inverted |
| L3.5 | The pytetwild fallback gives a valid tet mesh from a surface with a punched hole | valid tet mesh | 0 tets with V <= 0 |

L3.3 asserts the finest-level error and that the error decreases strictly at every
refinement step (added after the 0.1.0 verification, finding F4.1).

### 5.4 OpenFOAM coupling (`geomcap/discretize/openfoam.py`, `foam_*.py`), tests in `tests/l4_openfoam/`

Requirements:

- **Route A (required)**: a structured parametric mesh for `CylinderChannel` built with
  classy_blocks, one cell thick, an O-grid around the cylinder. The block topology is
  identical for every theta so the mesh deforms smoothly with the parameters. `front` and
  `back` are `empty`. Three refinement levels.
- **Route B (mesh required, solve optional)**: background `blockMesh` plus `snappyHexMesh`
  around the STL from `to_stl`, for `Naca4`. Must pass `checkMesh` with no failed checks.
- Case writing with foamlib: laminar, steady, incompressible. Inlet profile as a
  `nonuniform List` computed from the inlet face centres (no runtime-compiled boundary
  conditions). Fixed pressure at the outlet. No-slip on `walls` and `body`. Force
  coefficients from the `forceCoeffs` function object with `magUInf 0.2`, `lRef 0.1`,
  `Aref 0.1 * w`.
- `run_case(case_dir) -> dict` returns `C_D`, `C_L`, final residuals, iteration count, wall
  time and log paths. Converged means residuals below 1e-6 and `C_D` changing by less than
  1e-6 over the last 200 iterations (plus exit code 0 and no FATAL in the log).

Gates (marker `openfoam`):

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L4.1 | `checkMesh` clean on all Route A levels and on Route B | 0 failed checks | "Mesh OK" on all 6 meshes |
| L4.2 | Route A finest level: `C_D` within 1 % of 5.5795; `abs(C_L - 0.0106)` | 1 %; 0.002 | C_D 5.584499 (abs err 0.0050); C_L 0.010277 (abs err 0.00032) |
| L4.3 | Monotone convergence of `C_D` across the three levels; Richardson value and observed order reported | monotone | Richardson 5.575901, order 0.585 |
| L4.4 | `C_D` at 9 equally spaced radii in `r = 0.05 +/- 0.001` (middle level) is fitted by a quadratic whose max residual is at least 20 times smaller than the total variation of `C_D`; both numbers reported | ratio >= 20 | residual 3.98e-6, variation 0.2583 |

The solve protocol that reaches the convergence criterion (residualControl, then extensions
of 200 iterations) is in [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) L4-003.

### 5.5 Shape-parameter uncertainty (`geomcap/uq/`), tests in `tests/l5_uq/`

Requirements: normal, truncated normal and uniform priors on a `ParamSpace`, built from
explicit plus/minus tolerances (no tolerance-standard tables are embedded); scrambled Sobol
sampling (`scipy.stats.qmc`, fixed seed) returning `Geometry` realisations; a driver that
materialises each realisation (STEP, STL, mesh, OpenFOAM case) under `runs/uq/<id>/` with
process-level parallelism only; Monte Carlo mean and standard deviation with bootstrap
confidence intervals; and the first-order estimate `mean ~ J(theta_bar)`,
`Var ~ grad J^T Sigma grad J`, with `grad J` from central finite differences of the solver
output (6 extra solves for 3 parameters, step size justified from the L4.4 smoothness data).

Default prior: `r ~ N(0.05, 0.0005^2)`, `cx ~ N(0.2, 0.001^2)`, `cy ~ N(0.2, 0.001^2)`,
truncated at 4 sigma.

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L5.1 | Sample mean and covariance of 4096 Sobol points match the prior | 2 % | worst mean 1.4e-5 sigma, std 4.5e-4 rel |
| L5.2 | All 64 realisations build, export and mesh; a failure is a bug, never a dropped sample | 0 failures | 64/64 |
| L5.3 (`openfoam`) | 64 Route A middle-level solves converge; first-order std lies inside the bootstrap 95 % interval of the MC std, or within 25 % of it | inside CI or 25 % | FO 0.064795 in [0.053125, 0.073301] |

"Match to 2 %" and the choice of Sigma (the truncated-prior covariance) are defined in
[`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) L5-008 and L5-003; the FD step is L5-007.

### 5.6 Visualisation and solver bridge (`geomcap/viz/`, `geomcap/bridges/`), tests in `tests/l6_viz/`

Requirements: GLB export of a surface mesh with any number of per-vertex scalar fields,
stored as custom attributes (`_FIELDNAME`) and as a baked vertex colour for the first field,
with the colour range in the asset extras; a static `examples/viewer.html` using three.js
from a local file with no build step; and the solver array contract in
`bridges/cfdlab.py` (see [`bridge-api.md`](bridge-api.md)).

| Gate | Requirement | Tolerance | Measured (0.1.0) |
|---|---|---|---|
| L6.1 | GLB written, reloaded with trimesh: geometry and every field identical | 1e-6 | geometry 7.4e-9, fields <= 1.2e-10 |
| L6.2 (`openfoam`) | Wall pressure on `body` sampled from a converged case and exported as a GLB field | 1e-6 | 320 vertices, err 1.7e-16 |
| L6.3 | `shape_gradient` with `g = 1`: for the circle, `dA/dr = 2 pi r` with 2000 boundary points | 1e-4 | -1.29e-7 |
| L6.4 | `mask` and `sdf_on_grid` are jit-compilable and vmap-compatible over theta | jit/vmap work | <= 1e-12 vs a loop |

## 6. Integration requirements

- `examples/run_pipeline.py`: one command, nominal theta, runs the whole chain for
  `CylinderChannel` and writes `runs/pipeline/` with STEP, STL, meshes, the OpenFOAM case and
  result, and a GLB. A failed stage is recorded in `manifest.json` and the script exits
  non-zero.
- `examples/run_uq.py`: the 64-sample study plus the first-order comparison, writing
  `runs/uq/summary.json` and a PNG histogram of `C_D` with both estimates marked.
- CI: lint and the full suite without the `openfoam` marker, on Python 3.12 (section 3.5).

0.1.0 result: both examples ran end to end (exit 0). `run_uq.py` reproduced the L5.3
numbers with a maximum absolute difference of 0.0 over 64 samples.

## 7. Evidence and reporting

[`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) is the validation record. Its sections, in order:

1. **Status**: one row per gate with result, measured value, tolerance and log path.
2. **Environment**: OS, Python, resolved versions, OpenFOAM flavour and version.
3. **Key numbers**: `C_D`, `C_L`, the mesh convergence table, and Monte Carlo against
   first order, as absolute values with paths.
4. **Deviations** from these requirements, with reason and evidence.
5. **Hypotheses, untested.**
6. **Independent verification**: a reviewer who had not seen the build reinstalls from the
   lockfile in a clean clone, runs the full suite, re-derives every reported number from the
   logs, and reads the tests for weakened assertions. The findings are reproduced verbatim.
7. **Next-step hooks**: the bridge functions a JAX solver should call, and what is still
   needed for free-form deformation and a structural adapter.

For 0.1.0 the independent check found 0 blocker and 0 major issues, 6 minor and 12 notes,
and the full suite gave 232 passed, 0 failed, 0 skipped (all 9 `openfoam` tests ran).
The minor test-design findings were addressed after verification: L3.3 now asserts
monotone convergence (F4.1), L1 errors fail the dependent L3 and L2.5 gates instead of
skipping them (F4.2), the L5 gates no longer share a working directory (F4.3), the
OpenFOAM image is pinned by digest (N5.3), and combined parallelism is capped (N5.4). See
[`docs/decisions/continue.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/continue.md).

## 8. Running the validation

```bash
uv sync --locked
uv run ruff check geomcap tests tools examples
uv run pytest -m "not openfoam" -n 2 -rA      # what CI runs
docker pull opencfd/openfoam-default:2512     # once, for the solver gates
uv run pytest -rA                             # full suite including `openfoam` gates
```

Measured values land in `runs/logs/<area>/*.json`. Each L5 gate works in its own directory
under `runs/test/l5/`, so `-n` is safe.

## 9. Section map

Code comments, [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md), [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) and the decision logs refer to sections of the
original build specification ("spec Part A §N", "Part B §N", "SPEC L2"). Its technical
content is reproduced in this document:

| Reference | Topic | Here |
|---|---|---|
| Part A §0 | mission, pipeline, scope boundary | §1 |
| Part A §1 | environment, versions, OpenFOAM detection | §3.1, §3.3 |
| Part A §2 (rules 1 to 10) | engineering rules | §2 (rule 8 of the original, local commits, is a process rule and is omitted) |
| Part A §3 | how the build work was organised | not a technical requirement; see [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) |
| Part A §4 | conventions, layout, core abstractions, reference shapes, contract gate | §4 |
| Part A §5 L1 ... L6 | acceptance gates | §5.1 ... §5.6 |
| Part A §6 | integration | §6 |
| Part A §7 | report structure | §7 |
| Part B §3 | Windows-native platform | §3.2 |
| Part B §4 | OpenFOAM runner backends | §3.3 |
| Part B §5 | CI on Ubuntu and Windows | §3.5 |
| Part B §6 | parallelism cap (at most 4 workers) | §3.4 |
