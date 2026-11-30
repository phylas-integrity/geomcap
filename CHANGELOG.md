# Changelog

All notable changes to geomcap are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
change public interfaces.

## [Unreleased]

## [0.1.0] - 2026-11-30

First public release.

### Added

- **Core contract** (`geomcap.core`): `Param`, `ParamSpace` (pack/unpack between dicts and
  theta), the `Geometry` protocol, the `Mesh` container with named patches, and frozen
  conventions (SI units, float64, SDF sign, normal direction, patch names). See
  `docs/CONTRACT.md` and `docs/conventions.md`.
- **Reference shapes** (`geomcap.shapes`): `CylinderChannel` (DFG 2D-1 benchmark, theta =
  (cx, cy, r)) and `Naca4` (theta = (m, p, t, alpha), closed trailing edge).
- **Exact geometry** (`geomcap.cad`): build123d/OCP solids and fluid domains, STEP, BREP and
  STL export, STEP, IGES and BREP import, and healing with a report.
- **Differentiable geometry** (`geomcap.diff`, pure JAX): primitive and polygon SDFs,
  booleans and smooth booleans, the smoothed solid indicator, and boundary velocity by an
  explicit and an implicit route that agree.
- **Meshing** (`geomcap.discretize`): surface and tet meshes through a Gmsh subprocess
  worker with rule-based patch tagging, watertight and manifold checks, a quality report, and
  a pytetwild fallback for non-watertight surfaces.
- **OpenFOAM coupling** (`geomcap.discretize.openfoam`): a parametric classy_blocks O-grid
  (Route A, three levels), blockMesh plus snappyHexMesh from an STL (Route B, meshed only),
  case writing with foamlib, `run_case` with a convergence check, and a runner interface with
  Docker and WSL backends.
- **Uncertainty** (`geomcap.uq`): normal, truncated normal and uniform priors, scrambled
  Sobol sampling with a fixed seed, a per-realisation process driver, Monte Carlo moments with
  bootstrap intervals, and the first-order (delta-method) estimate.
- **Visualisation and bridge**: GLB export with any number of per-vertex fields
  (`geomcap.viz`), a static three.js viewer (`examples/viewer.html`), and the array contract
  for JAX solvers (`geomcap.bridges.cfdlab`: `mask`, `sdf_on_grid`, `boundary_velocity`,
  `shape_gradient`).
- **Examples**: `examples/run_pipeline.py` (whole chain at nominal theta) and
  `examples/run_uq.py` (64-sample study against the first-order estimate).
- **Hardening after the build verification**: L3.3 also asserts monotone volume
  convergence; L1 errors fail the L3 and L2.5 gates instead of skipping them; the L5 gates
  use separate working directories under `runs/test/l5/` and can run concurrently; the
  OpenFOAM image is pinned by digest (`opencfd/openfoam-default:2512@sha256:33fb575a...`);
  combined parallelism is capped by `GEOMCAP_MAX_WORKERS` (`geomcap.parallel`); matplotlib
  is pinned in the `examples` dependency group. See `docs/decisions/continue.md`.
- **Validation**: acceptance tests for every gate in `docs/validation.md`; results in
  `REPORT.md`. CI runs lint and the non-OpenFOAM suite on Ubuntu and Windows.

- **Documentation site**: https://phylas-integrity.github.io/geomcap/ (MkDocs Material),
  with a figure gallery and interactive 2D SDF and 3D GLB demos.

### Fixed

- Gmsh mesh outputs and their sidecar files are written under a temporary name and moved
  into place atomically, so concurrent jobs for the same cache key (for example under
  pytest-xdist) never read a half-written `.msh` file.

### Known limitations

- Route B (snappyHexMesh) is meshed and passes `checkMesh` but is not solved.
- The openfoam.org dictionary variants have never been run against an openfoam.org install.
- See `REPORT.md` §4 and §5 for the full list of deviations and untested hypotheses.

[Unreleased]: https://github.com/phylas-integrity/geomcap/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/phylas-integrity/geomcap/releases/tag/v0.1.0
