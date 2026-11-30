# geomcap

[![CI](https://github.com/phylas-integrity/geomcap/actions/workflows/ci.yml/badge.svg)](https://github.com/phylas-integrity/geomcap/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

**Parametric CAD to analysis-ready geometry, with shape-parameter uncertainty.**
geomcap takes a vector of shape parameters θ and produces everything a simulation needs
from it: an exact B-rep (STEP, STL), a differentiable signed distance function, solid mask
and boundary velocity in pure JAX, tagged surface and volume meshes, a ready-to-run OpenFOAM
case with force coefficients, Monte Carlo and first-order uncertainty estimates over
manufacturing tolerances, and GLB files with per-vertex fields for viewing. It is validated
end to end against the DFG 2D-1 cylinder benchmark, and every gate is an ordinary test.

```mermaid
flowchart LR
    T["θ<br/>shape parameters"] --> B["exact B-rep<br/>build123d / OCCT<br/>STEP, STL"]
    T --> S["SDF, mask χ,<br/>boundary velocity<br/>(pure JAX)"]
    B -->|STEP| M["surface and volume meshes<br/>tagged patches<br/>(Gmsh worker, fTetWild)"]
    T --> RA["Route A<br/>O-grid from θ<br/>(classy_blocks)"]
    B -->|STL| RB["Route B<br/>snappyHexMesh"]
    RA --> F["OpenFOAM case<br/>mesh, steady solve,<br/>C_D, C_L"]
    RB --> F
    F --> U["UQ<br/>64 Sobol realisations<br/>MC vs first order"]
    M --> G["GLB<br/>per-vertex fields"]
    F -->|wall p| G
    S --> J["JAX solvers<br/>bridges/cfdlab.py"]
```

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

All numbers below are copied from [REPORT.md](REPORT.md) (§1 and §3), which cites the log
file each one was read from. They were produced with OpenFOAM v2512 (openfoam.com) in Docker
and independently re-derived from the logs in a clean clone (REPORT §6: 232 tests passed,
0 failed, 0 skipped, at the independent verification). CI currently runs 245 non-OpenFOAM
tests per OS, all passing on ubuntu-latest and windows-latest
([run 46490403079](https://github.com/phylas-integrity/geomcap/actions/runs/46490403079)).

**DFG 2D-1 at nominal θ = (0.2, 0.2, 0.05), Route A, finest level, against Schäfer et al.
(1996):**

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
| Reference (Schäfer and Turek) | | 5.5795 | 0.0106 | |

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

## Project layout

```
geomcap/
  core/         contract: Param, ParamSpace, Geometry protocol, Mesh, constants
  shapes/       CylinderChannel (DFG 2D-1), Naca4
  cad/          exact B-rep build, STEP/BREP/STL/IGES I/O, healing   (build123d, OCP)
  diff/         SDFs, indicator, boundary velocity                    (pure JAX)
  discretize/   Gmsh worker, surface/volume meshes, OpenFOAM cases and runners
  uq/           priors, Sobol sampling, realisation driver, moments
  viz/          GLB export with per-vertex fields
  bridges/      cfdlab.py: array contract for JAX solvers
tests/          contract/ plus one directory per subpackage (acceptance gates and unit tests)
examples/       run_pipeline.py, run_uq.py, viewer.html, vendor/ (three.js r170)
tools/          gen_licenses.py
docs/           architecture, conventions, bridge API, OpenFOAM backend, validation,
                CONTRACT.md, decisions/
REPORT.md       validation report for 0.1.0
DECISIONS.md    every judgement call and deviation, with reason and evidence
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

## Limitations

- Two reference shapes only (`CylinderChannel`, `Naca4`), both 2D extrusions.
- Route B (snappyHexMesh from STL) is meshed and passes `checkMesh`, but is not solved.
- Only openfoam.com v2512 in Docker has been validated. The openfoam.org dictionaries and
  the WSL backend have not been run.
- The observed order of C_D convergence (0.585) is low; no refinement beyond three levels
  was run.
- Sliver tets (minimum scaled Jacobian about 5e-5, none inverted) appear in the thin
  extruded fluid domain.
- GLB positions are float32 (glTF has no float64), so the 1e-6 geometry guarantee holds only
  within about 8 m of the origin.
- The viewer has been checked statically only, not in a browser.

REPORT §4 and §5 list every deviation and untested hypothesis.

## Roadmap

From REPORT §7 (next-step hooks):

- **Free-form deformation.** A `ParamSpace` of lattice control-point displacements; a shape
  whose `sdf` and `boundary_points` are JAX functions of them (for example FFD of the NACA
  polyline), so both velocity routes apply unchanged; a way back to an exact B-rep (such as
  a B-spline fit of the deformed section) for STEP, meshing and OpenFOAM; and a check that
  the Route A topology stays valid under deformation.
- **Structural adapter.** Solid-domain tet meshes with tagged patches already exist
  (`volume_mesh(..., domain="solid")`). Still needed: mapping the `body` wall-pressure field
  onto the solid's surface faces as tractions, and export to a structural solver's input
  format.
- Solving Route B, and validating the openfoam.org flavour and the WSL backend.

## How to cite

If you use geomcap, please cite it using [CITATION.cff](CITATION.cff) (GitHub shows a "Cite
this repository" button). If you use the cylinder case, please also cite the benchmark:

> M. Schäfer, S. Turek, F. Durst, E. Krause and R. Rannacher, *Benchmark computations of
> laminar flow around a cylinder*, in Flow Simulation with High-Performance Computers II,
> Notes on Numerical Fluid Mechanics, Vieweg+Teubner, 1996, pp. 547-566.
> doi:[10.1007/978-3-322-89849-4_39](https://doi.org/10.1007/978-3-322-89849-4_39)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
