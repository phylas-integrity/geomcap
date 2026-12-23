# geomcap

**Parametric CAD to analysis-ready geometry, with shape-parameter uncertainty.**
geomcap takes a vector of shape parameters θ and produces everything a simulation needs
from it: an exact B-rep (STEP, STL), a differentiable signed distance function, solid mask
and boundary velocity in pure JAX, tagged surface and volume meshes, a ready-to-run OpenFOAM
case with force coefficients, Monte Carlo and first-order uncertainty estimates over
manufacturing tolerances, and GLB files with per-vertex fields for viewing. It is validated
end to end against the DFG 2D-1 cylinder benchmark, and every gate is an ordinary test.
The mathematics behind each stage is written up in the
[theory book](https://phylas-integrity.github.io/geomcap/theory/).

[![CI](https://github.com/phylas-integrity/geomcap/actions/workflows/ci.yml/badge.svg)](https://github.com/phylas-integrity/geomcap/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Docs](https://img.shields.io/badge/docs-site-blue.svg)](https://phylas-integrity.github.io/geomcap/)

**Documentation:** [phylas-integrity.github.io/geomcap](https://phylas-integrity.github.io/geomcap/) · [tutorials](https://phylas-integrity.github.io/geomcap/tutorial/) · [API reference](https://phylas-integrity.github.io/geomcap/api/) · [theory book](https://phylas-integrity.github.io/geomcap/theory/) · [gallery](https://phylas-integrity.github.io/geomcap/gallery/) · [FAQ](https://phylas-integrity.github.io/geomcap/faq/)

<p align="center">
  <img src="docs/assets/img/pipeline.svg" alt="geomcap pipeline: shape parameters θ to an exact B-rep (STEP, STL), Gmsh meshes with tagged patches, OpenFOAM Route A (O-grid from θ) and Route B (snappyHexMesh from STL), 64-sample shape UQ and GLB output; a differentiable SDF, mask and boundary velocity in JAX feed external JAX solvers through bridges/cfdlab.py" width="900">
</p>

<p align="center">
  <img src="docs/assets/img/anim_shape_sweep.gif" alt="Sweeping the cylinder radius: the SDF and its zero level set, the smoothed mask near the wall, and C_D moving along its curve through 9 OpenFOAM solves" width="800">
</p>

<p align="center"><sub>Radius r swept over 49–51 mm. φ and χ are recomputed every frame with <code>geomcap.bridges.cfdlab</code>. The dots are the 9 converged OpenFOAM solves (Route A level 1); the moving marker is interpolated along their quadratic fit, not solved per frame. Data: <code>runs/logs/l4/test_cd_smoothness_in_radius.json</code>.</sub></p>

## Features

- **Exact geometry.** build123d / OCP solids and fluid domains, STEP, BREP and STL export,
  STEP, IGES and BREP import, healing with a report.
- **Differentiable geometry.** Exact polygon and primitive SDFs, smooth booleans, a smoothed
  solid indicator, and boundary velocity `dX/dθ` by two independent routes that agree to
  round-off. Works under `jax.jit`, `jax.grad` and `jax.vmap`.
- **Meshing.** Surface and tet meshes through an isolated Gmsh subprocess, patches tagged by
  geometric rules (`inlet`, `outlet`, `walls`, `body`, `front`, `back`), watertight and
  manifold checks, quality metrics, and a pytetwild fallback for leaky surfaces.
- **OpenFOAM.** A parametric structured O-grid whose topology is identical for every θ
  (Route A), snappyHexMesh from STL (Route B), case writing with foamlib, and one runner
  interface with Docker and WSL backends.
- **Shape uncertainty.** Priors from explicit tolerances, scrambled Sobol sampling with a
  fixed seed, a per-realisation process driver, Monte Carlo moments with bootstrap intervals,
  and the first-order (delta-method) estimate with per-parameter variance contributions.
- **Output.** GLB with any number of float64-accurate per-vertex fields, and a static
  three.js viewer with no build step.
- **Solver bridge.** Plain-array functions for JAX solvers (`mask`, `sdf_on_grid`,
  `boundary_velocity`, `shape_gradient`) with no solver, CAD or meshing import.

## Learn

| You want to | Go to |
|---|---|
| Run something in five minutes with no solver | [Tutorials](https://phylas-integrity.github.io/geomcap/tutorial/): four executed walk-throughs on a laptop CPU |
| Understand the equations | [Theory in brief](https://phylas-integrity.github.io/geomcap/theory/) and the [theory book](https://phylas-integrity.github.io/geomcap/theory/) (executed notebooks, proofs, exercises) |
| Look up a function | [API reference](https://phylas-integrity.github.io/geomcap/api/): every public module, function and class |
| Do a specific job | [How-to guides](https://phylas-integrity.github.io/geomcap/howto/), [FAQ](https://phylas-integrity.github.io/geomcap/faq/), [glossary](https://phylas-integrity.github.io/geomcap/glossary/) |
| Plug it into a JAX solver | [Bridge API](https://phylas-integrity.github.io/geomcap/bridge-api/) |
| Know what is and is not validated | [Validation](https://phylas-integrity.github.io/geomcap/validation/) and [limitations](https://phylas-integrity.github.io/geomcap/limitations/) |

## Install

geomcap uses [uv](https://docs.astral.sh/uv/) and Python 3.12. All versions are pinned in
`uv.lock`.

```bash
git clone https://github.com/phylas-integrity/geomcap
cd geomcap
uv sync --locked
uv run pytest tests/contract -q
```

It runs on Linux and natively on Windows (no WSL needed for Python). OpenFOAM is optional:
everything except solving works without it. For solves, install Docker and pull the
validated image once:

```bash
docker pull opencfd/openfoam-default:2512
```

geomcap never pulls the image itself, and it checks that the local image matches the
validated digest. See [docs/openfoam-backend.md](docs/openfoam-backend.md)
for the runner backends, environment variables and Windows notes.

## Quickstart

```bash
uv run python examples/run_pipeline.py     # whole chain at nominal θ -> runs/pipeline/
uv run python examples/run_uq.py           # 64-realisation UQ study  -> runs/uq/
```

`run_uq.py` needs OpenFOAM (the Docker image above) for its solves, and matplotlib for the
histogram: install it with `uv sync --group examples`.

**`run_pipeline.py`** runs `CylinderChannel` (DFG 2D-1) at nominal θ and writes
`runs/pipeline/`: STEP of the solid and fluid, STL, a Gmsh surface mesh and fluid tet mesh,
the solved Route A OpenFOAM case, `body_p.glb` with wall pressure per vertex, and
`manifest.json` with every path and C_D, C_L, convergence and mesh counts. Options:
`--h`, `--level 0|1|2`, `--skip-openfoam`. A failed stage is recorded in the manifest and the
script exits non-zero. To view the GLB, run `uv run python -m http.server 8000 --bind
127.0.0.1 -d examples` and open `http://localhost:8000/viewer.html`.

**`run_uq.py`** samples the default prior (`r ~ N(0.05, 0.0005²)`, `cx, cy ~ N(0.2,
0.001²)`, truncated at 4σ) with 64 Sobol points, builds and meshes each realisation, solves
them (at most 4 at once), and compares Monte Carlo moments with the first-order estimate
from 7 extra solves. It writes `runs/uq/summary.json` and `runs/uq/cd_histogram.png`.
Options: `--workers N` (N ≤ 4), `--reuse` (reuse converged solves already on disk, checked
against θ to 1e-12 m).

### Using geomcap from a JAX solver

This snippet was run as written; its output is in
[docs/bridge-api.md](docs/bridge-api.md#example).

```python
import jax
import jax.numpy as jnp

import geomcap  # sets jax_enable_x64
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()
theta = geo.theta                                   # (cx, cy, r) = (0.2, 0.2, 0.05) m

# uniform Cartesian grid over the channel, shape (ny, nx, 2)
h = 0.41 / 164
x = (jnp.arange(880) + 0.5) * h
y = (jnp.arange(164) + 0.5) * h
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)

eps = default_eps(h)                                # 1.5 h
chi = cfdlab.mask(grid, theta, eps)                 # 1 in the solid, 0 in the fluid
phi = cfdlab.sdf_on_grid(grid, theta)               # < 0 in the solid

# a differentiable functional of the mask: solid area, and its theta-gradient
area = lambda t: jnp.sum(cfdlab.mask(grid, t, eps)) * h * h
print("area", float(area(theta)), "d area/d theta", jax.grad(area)(theta))

# batched over theta (e.g. UQ samples), jit-compiled
thetas = jnp.stack([theta, theta.at[2].set(0.051)])
chis = jax.jit(jax.vmap(lambda t: cfdlab.mask(grid, t, eps)))(thetas)
print("vmap chi", chis.shape)

# boundary data and a boundary-integral shape gradient
pts, nrm, V = cfdlab.boundary_velocity(2000, theta)  # (n,3), (n,3), (n,3,3)
g = jnp.ones(pts.shape[0])                           # shape-derivative density of J
print("dJ/dtheta for g = 1:", cfdlab.shape_gradient(g, 2000, theta))  # ~ (0, 0, 2 pi r)
```

In a real solver, `g` is the shape-derivative density of your objective sampled at `pts`
(for example an adjoint product), and `shape_gradient` turns it into `dJ/dθ`.

## Validated results

All numbers below are copied from [REPORT.md](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) (§1 and §3), which cites the log
file each one was read from. They were produced with OpenFOAM v2512 (openfoam.com) in Docker
and independently re-derived from the logs in a clean clone (REPORT §6: 232 tests passed,
0 failed, 0 skipped, at the independent verification). CI currently runs 245 non-OpenFOAM
tests per OS, all passing on ubuntu-latest and windows-latest
([run 46490403079](https://github.com/phylas-integrity/geomcap/actions/runs/46490403079)).

**DFG 2D-1 at nominal θ = (0.2, 0.2, 0.05), Route A, finest level.** The benchmark is
defined in Schäfer et al. (1996). The reference values 5.5795 and 0.0106 are
the FeatFlow DFG 2D-1 reference values (C_D = 5.57953523384, C_L = 0.010618948146, computed with high-order spectral methods by Nabh, Heidelberg preprint 42/98, 1998) rounded to four decimals ([FeatFlow benchmark page](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html)):

| Quantity | geomcap | Reference | Absolute error | Gate |
|---|---|---|---|---|
| C_D | 5.584499 | 5.5795 | 0.0050 (0.090 %) | within 1 % |
| C_L | 0.010277 | 0.0106 | 0.00032 | within 0.002 |

**Mesh convergence (Route A):**

| Level | Cells | C_D | C_L | Iterations |
|---|---|---|---|---|
| 0 | 2240 | 5.595243 | 0.007844 | 355 |
| 1 | 8960 | 5.588796 | 0.009622 | 414 |
| 2 | 35840 | 5.584499 | 0.010277 | 846 |
| Richardson (ratio 2, observed order 0.585) | | 5.575901 | | |
| Reference (FeatFlow, rounded) | | 5.5795 | 0.0106 | |

C_D decreases monotonically. The Richardson value is 0.0036 below the reference (0.064 %).

**Shape uncertainty: 64 Sobol realisations at level 1 against the first-order estimate:**

| Estimate | Mean C_D | 95 % CI (mean) | Std C_D | 95 % CI (std) |
|---|---|---|---|---|
| Monte Carlo (64 solves) | 5.589317 | [5.574054, 5.605874] | 0.064361 | [0.053125, 0.073301] |
| First order (7 solves) | 5.588796 | | 0.064795 | |

The first-order std lies inside the Monte Carlo bootstrap interval (difference 4.3e-4,
0.67 %). The radius carries 99.17 % of the first-order variance (∂C_D/∂r = 129.118 per
metre), cx 0.83 % and cy 0.0001 %.

Other gates (exact volumes to ≤ 1.3e-13 relative, Eikonal to 2.2e-16, mesh watertightness and patch
tagging, GLB round trip, shape gradient, jit/vmap) are listed with their tolerances in
[docs/validation.md](docs/validation.md) and REPORT §1.

## Results at a glance

The figures are generated from build artefacts; the `runs/...` data paths in the captions refer to files the build wrote, which are not shipped in the repository. Regenerate with `scripts/visuals2d/` and `scripts/figures/`.

<p align="center">
  <img src="docs/assets/img/anim_uq_samples.gif" alt="The 64 Sobol realisations of the cylinder appear one by one while the C_D histogram builds up, ending with the Monte Carlo and first-order mean and standard deviation" width="800">
</p>

*Shape uncertainty: 64 Sobol realisations (outlines on 8 mm windows at the east and north points) and the C_D histogram, ending with Monte Carlo 5.5893 ± 0.0644 against first order 5.5888 ± 0.0648 (7 solves). Data: `runs/uq/materialise_summary.json`, `runs/uq/summary.json`.*

![Pressure and velocity magnitude around the cylinder](docs/assets/img/fig_flow_field.png)

*Pressure and |U| around the cylinder, Re = 20, Route A level 1 (8960 cells): C_D = 5.588796, C_L = 0.009622 after 414 iterations. Data: `runs/pipeline/case/` (fields, polyMesh, `geomcap_result.json`).*

![C_D against cell count with the reference and Richardson values](docs/assets/img/fig_mesh_convergence.png)

*Mesh convergence of Route A: C_D falls monotonically from 5.595243 to 5.584499 over 2240–35840 cells; Richardson 5.575901 against the reference 5.5795. Data: `runs/logs/l4/test_route_a_monotone_convergence.json`.*

![C_D histogram with Monte Carlo and first-order estimates](docs/assets/img/fig_uq_histogram.png)

*C_D over 64 realisations: the first-order std 0.064795 lies inside the Monte Carlo 95 % interval [0.053125, 0.073301]. Data: `runs/uq/summary.json`.*

![First-order variance contributions per parameter](docs/assets/img/fig_uq_variance.png)

*First-order variance contributions: r carries 99.17 %, cx 0.83 %, cy 0.0001 % (∂C_D/∂r = 129.118 per metre). Data: `runs/uq/summary.json`.*

![SDF and smoothed mask for both reference shapes](docs/assets/img/fig_sdf_mask.png)

*Signed distance φ and smoothed mask χ = ½(1 − tanh(φ/ε)) for `CylinderChannel` and `Naca4` (NACA 2412), with ε = 1.5h. Data: recomputed with `geomcap.bridges.cfdlab` (`scripts/figures/fig_sdf_mask.py`).*

![Normal shape velocity for each shape parameter](docs/assets/img/fig_shape_velocity.png)

*Normal shape velocity V·n = (∂X/∂θ)·n on the boundary for every θ component of both shapes. Data: recomputed with `geomcap.bridges.cfdlab.boundary_velocity` (`scripts/figures/fig_shape_velocity.py`).*

![Route A structured O-grid around the cylinder](docs/assets/img/fig_mesh_route_a.png)

*Route A structured O-grid (classy_blocks), level 1, 8960 cells with one layer in z: same block topology for every θ. Data: `runs/pipeline/case/constant/polyMesh`.*

## 3D views

Every view is rendered from artefacts this build wrote to disk (meshes, OpenFOAM fields, the UQ summary) or rebuilt through the geomcap API. The `runs/...` sources in the captions are build artefacts and are not shipped in the repository. Regenerate with `uv run python scripts/visuals3d/make_all.py` (PyVista/VTK off-screen). Where the 10 mm extrusion thickness is drawn exaggerated, the factor is given in the caption.

![CylinderChannel fluid domain coloured by boundary patch](docs/assets/img/3d_channel_patches.png)

*CylinderChannel fluid domain with every boundary patch (inlet, outlet, walls, body, front, back), front cut away upstream and thickness drawn x10. Source: `runs/pipeline/fluid_volume.msh`.*

![Rotating view of the channel patches and surface mesh around the cylinder.](docs/assets/img/anim_channel_orbit.gif)

*Orbit around the cylinder region: boundary triangles by patch, front removed upstream of the axis, thickness drawn x4. Source: `runs/pipeline/fluid_volume.msh`.*

![Gmsh tetrahedral mesh cut away at the cylinder](docs/assets/img/3d_tet_cutaway.png)

*Gmsh tet mesh (405,625 tets) around the cylinder with one quadrant cut away, thickness drawn x4. Source: `runs/pipeline/fluid_volume.msh`.*

![Route A hex O-grid around the cylinder](docs/assets/img/3d_route_a_mesh.png)

*Route A blockMesh O-grid (8,960 hex cells, one cell through the thickness), read back with VTK's OpenFOAM reader. Source: `runs/pipeline/case/constant/polyMesh`.*

![Pressure on the cylinder with velocity magnitude and streamlines](docs/assets/img/3d_pressure_body.png)

*Kinematic pressure on the cylinder wall, |U| on the back plane and mid-plane streamlines from the Route A simpleFoam run at iteration 400. Source: `runs/pipeline/case/400/p`, `runs/pipeline/case/400/U`.*

![Rotating view of the cylinder coloured by pressure with the flow plane.](docs/assets/img/anim_pressure_orbit.gif)

*Orbit around the cylinder coloured by pressure, with the |U| plane and streamlines. Source: `runs/pipeline/case/400/`.*

![NACA 2412 extruded solid](docs/assets/img/3d_naca_solid.png)

*NACA 2412 extruded solid built by `Naca4().to_stl`, thickness drawn x10. Source: `geomcap/shapes/naca4.py`.*

![Route B snappyHexMesh around the NACA 2412](docs/assets/img/3d_naca_snappy.png)

*Route B snappyHexMesh around the airfoil, cropped to the near field, thickness drawn x10. Source: `runs/test/l4/gate/mesh_B_L1/constant/polyMesh`.*

![Geometric spread of the 64 UQ realisations](docs/assets/img/3d_uq_overlay.png)

*The 64 UQ realisation cylinders, stacked along z in id order, with deviations from the nominal theta drawn x12 and radius in colour. Source: `runs/uq/materialise_summary.json`.*

## Studies

Two studies were run after the 0.1.0 release. Neither changed a default or a gate; their
pages on the [docs site](https://phylas-integrity.github.io/geomcap/) give every number with
its data file.

### Shape uncertainty with 256 realisations

**Shape uncertainty, extended to N = 256** ([study page](https://phylas-integrity.github.io/geomcap/studies/uq-256/)). Using the same prior and Sobol seed, the first 64 points and their C_D values reproduce v0.1.0 exactly. At N = 256 the Monte Carlo C_D is mean 5.589266 [5.580852, 5.597588] and std 0.065378 [0.059418, 0.071239] (95 % percentile bootstrap). The 7-solve first-order std, 0.064795, lies inside the std CI at every N from 16 to 256. The second-order mean shift, +0.00039, agrees in sign with the MC shift of +0.00047, but it is about 43 times smaller than the MC mean-CI width. Over 16 shapes, level 1 sits 0.0043 above level 2 in the mean, which is 0.26 times the mean-CI width; the std differs by only 2.4e-5.

![Convergence of the MC mean and std with N](docs/assets/img/study_uq_convergence.png)

*Data: `docs/assets/data/study_uq_summary.json`.*

### CFD accuracy

A post-release study ([docs/studies/cfd-accuracy.md](docs/studies/cfd-accuracy.md)) refined
the DFG 2D-1 Route A mesh to level 3 (143,360 cells): C_D = 5.582079, 0.046% above the
reference 5.5795. The observed order rises from 0.585 (levels 0-2) to 0.829 (levels 1-3),
and the Richardson value moves to 5.578965 (GCI 0.070%, Fs = 1.25), so levels 0-2 were
pre-asymptotic. One-direction refinements change C_D with opposite signs and partly
cancel. Iterative error, the `bounded` keyword and the convection scheme are ruled out:
the central-differencing and default solutions converge towards each other at second order
(5.581547 vs 5.582079 at level 3). The Route B NACA 2412 case now solves (Re = 1000,
α = 0, laminar: C_D 0.1201, C_L 0.0245 on level 2). The openfoam.org dictionaries run on OpenFOAM 11 and match v2512 to
5e-11 relative. Gmsh slivers in the thin fluid go away at h ≤ w/2 (minimum scaled Jacobian 0.176). The
opt-in Netgen optimiser raises the minimum from 4.65e-5 to 0.0269 at h = 0.04.

## Conventions

| Item | Rule |
|---|---|
| Units | SI (m, s, kg); angles in radians; float64 everywhere (`import geomcap` enables JAX x64) |
| Axes | right-handed; 2D problems in x-y, extruded along +z from `z = 0` (`back`) to `z = w` (`front`), `w = 0.01` m |
| SDF sign | `φ < 0` inside the solid, `φ > 0` in fluid or void; 2D distance of the x-y section |
| Indicator | `χ = 0.5 (1 - tanh(φ / ε))`: 1 in the solid, 0 outside; default `ε = 1.5 h` |
| Normal | `n = ∇φ / ‖∇φ‖`, from solid into fluid |
| Patches | `inlet`, `outlet`, `walls`, `body`, `front`, `back` (Gmsh physical tags 1 to 6; volume 100) |
| `CylinderChannel` θ | `(cx, cy, r)`, nominal `(0.2, 0.2, 0.05)` m |
| `Naca4` θ | `(m, p, t, alpha)`, nominal NACA 2412 `(0.02, 0.4, 0.12, 0.0)`; alpha in rad, nose up, about the quarter chord |

`space.pack({...})` and `space.unpack(theta)` convert between a dict and θ. Full details:
[docs/conventions.md](docs/conventions.md).

## Package layout

| Subpackage | Role | Heavy dependencies |
|---|---|---|
| `geomcap.core` | `Param`, `ParamSpace`, the `Geometry` protocol, `Mesh`, `PatchRule`, constants | none |
| `geomcap.shapes` | `CylinderChannel` (DFG 2D-1) and `Naca4` | none to import; CAD and meshing are loaded lazily |
| `geomcap.cad` | exact B-rep build, STEP, BREP, STL and IGES I/O, healing | build123d, OCP |
| `geomcap.diff` | SDFs, smooth booleans, the mask, boundary velocity | JAX only |
| `geomcap.discretize` | Gmsh worker, surface and volume meshes, OpenFOAM cases and runners | Gmsh (subprocess), foamlib, classy_blocks, pytetwild |
| `geomcap.uq` | priors, Sobol sampling, the realisation driver, Monte Carlo and first-order moments | NumPy, SciPy |
| `geomcap.viz` | GLB export with float64-accurate per-vertex fields | NumPy |
| `geomcap.bridges` | `cfdlab.py`: plain-array interface for JAX solvers | JAX only |

Every public function and class has a docstring, and the [API reference](https://phylas-integrity.github.io/geomcap/api/)
is generated from them.

Repository map:

```
geomcap/        the package above
tests/          contract/, one directory per subpackage, and docs/ (acceptance gates and unit tests)
examples/       run_pipeline.py, run_uq.py, viewer.html, vendor/ (three.js r170)
book/           the theory book (Jupyter Book), notebooks committed with outputs
docs/           site pages: tutorials, theory, how-to, API reference, gallery, demos, studies
scripts/        figures/, visuals2d/, visuals3d/, studies/, docs/: regenerate media and docs
tools/          gen_licenses.py
mkdocs.yml      docs site (MkDocs Material), deployed to GitHub Pages with the book at /theory/
```

More: [architecture](docs/architecture.md) · [validation](docs/validation.md) ·
[contract](docs/CONTRACT.md) · [contributing](CONTRIBUTING.md) · [changelog](CHANGELOG.md).

## Licence boundary

geomcap is Apache-2.0. Its copyleft dependencies are kept behind narrow boundaries, enforced
by `tests/contract/test_import_isolation.py`:

- **Gmsh** (GPL-2.0-or-later per its metadata): `import gmsh` appears only in
  `geomcap/discretize/gmsh_worker.py`, which runs as a separate process
  (`python -m geomcap.discretize.gmsh_worker`) and exchanges files, so it can be swapped out.
- **foamlib** (GPL-3.0-only) and **classy_blocks**: imported only by
  `geomcap/discretize/openfoam.py` and `geomcap/discretize/foam_*.py`.
- **OpenFOAM** (GPL) is not a Python dependency. It runs in Docker or an external install
  through the runner interface and is never linked or vendored.
- `geomcap/diff/` and `geomcap/uq/` import none of OCP, build123d, Gmsh, foamlib,
  classy_blocks or pytetwild; `geomcap/bridges/` imports no solver or CAD back-end.

`examples/vendor/` holds three.js r170 (MIT) for the viewer. [NOTICE](NOTICE) has the
details, and [LICENSES.md](LICENSES.md) lists every Python dependency's declared licence,
generated from installed metadata (rows marked VERIFY have not been checked against the
upstream licence text).

## How it is verified

- **Every acceptance gate is an ordinary test.** Tolerances are fixed in the test, and a test
  that fails stays failing: the rules in [CONTRIBUTING.md](CONTRIBUTING.md) forbid loosening
  a tolerance, skipping or mocking a gate.
- **Independent routes must agree.** Boundary velocity is computed explicitly and implicitly,
  mask gradients are checked against central differences, the SDF against the OCCT
  tessellation, and the B-rep volume against closed forms.
- **Numbers carry their source.** Gate results are written as JSON by the tests, and the
  figures and tables cite the file they came from. The tutorials print their numbers from code
  that CI runs.
- **CI.** Lint and the non-OpenFOAM suite run on Ubuntu and Windows; a weekly workflow runs the
  OpenFOAM suite; the docs workflow builds the site and the theory book with warnings as errors.
- **Reference.** The solver chain is checked against the published DFG 2D-1 drag and lift.

## Limitations

- Two reference shapes only (`CylinderChannel`, `Naca4`), both 2D extrusions.
- Route B (snappyHexMesh from STL) is solved only in the CFD study (NACA 2412, Re = 1000),
  with no published reference to compare against; the 0.1.0 gates mesh it but do not solve it.
- The gates and examples are validated on openfoam.com v2512 in Docker. The openfoam.org
  dictionaries run on OpenFOAM 11 in the CFD study (level-1 C_D equal to v2512's to 5e-11
  relative); the WSL backend has not been run.
- On the 0.1.0 levels 0-2 the observed order of C_D convergence is 0.585. The CFD study's
  level 3 gives 0.829 on levels 1-3, so levels 0-2 are pre-asymptotic.
- With the default Gmsh options, sliver tets (minimum scaled Jacobian about 5e-5, none
  inverted) appear in the thin extruded fluid domain. They go away at h ≤ w/2, or with the
  opt-in `volume_mesh(..., optimize_netgen=1)` (CFD study).
- The pytetwild fallback mesh for open surfaces has valid tets (all volumes > 0, the gate),
  but its boundary is not guaranteed watertight: in the gate-5 case it has 4 non-manifold
  edges near the open face (REPORT §6b).
- GLB positions are float32 (glTF has no float64), so the 1e-6 geometry guarantee holds per
  coordinate only within 32 m of the origin (theory book ch. VIII.1; L6-001 said 8 m).
- `examples/viewer.html` has been checked statically only, not in a browser. The docs-site
  3D demo viewer has been rendered in headless Chrome.

The [limitations page](https://phylas-integrity.github.io/geomcap/limitations/) repeats these with detail; the
0.2.0 validation report in the git history lists every deviation and untested hypothesis.

## Status

Status as of 2026-12-22 (release v0.2.1, 2026-12-22).

| Area | State |
|---|---|
| Exact geometry, SDF, meshing, UQ, GLB export | Released in 0.2.x; covered by the non-OpenFOAM CI suite |
| OpenFOAM Route A (O-grid) on the DFG 2D-1 benchmark | Validated; scheduled `openfoam` workflow last passed 2026-12-21 |
| OpenFOAM Route B (snappyHexMesh), NACA 2412 | Solved; no published reference to compare against yet |
| WSL runner backend | Implemented, not yet validated |
| Free-form deformation, structural adapter | Planned (see Roadmap) |

## Roadmap

Next-step hooks:

- **Free-form deformation.** A `ParamSpace` of lattice control-point displacements; a shape
  whose `sdf` and `boundary_points` are JAX functions of them (for example FFD of the NACA
  polyline), so both velocity routes apply unchanged; a way back to an exact B-rep (such as
  a B-spline fit of the deformed section) for STEP, meshing and OpenFOAM; and a check that
  the Route A topology stays valid under deformation.
- **Structural adapter.** Solid-domain tet meshes with tagged patches already exist
  (`volume_mesh(..., domain="solid")`). Still needed: mapping the `body` wall-pressure field
  onto the solid's surface faces as tractions, and export to a structural solver's input
  format.
- A published reference for the Route B (NACA 2412) solution, and validating the WSL backend.

## How to cite

If you use geomcap, please cite it using [CITATION.cff](CITATION.cff) (GitHub shows a "Cite
this repository" button). If you use the cylinder case, please also cite the benchmark:

> M. Schäfer, S. Turek, F. Durst, E. Krause and R. Rannacher, *Benchmark computations of
> laminar flow around a cylinder*, in Flow Simulation with High-Performance Computers II,
> Notes on Numerical Fluid Mechanics, Vieweg+Teubner, 1996, pp. 547-566.
> doi:[10.1007/978-3-322-89849-4_39](https://doi.org/10.1007/978-3-322-89849-4_39)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
