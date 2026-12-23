# Changelog

All notable changes to geomcap are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
change public interfaces.

## [Unreleased]

## [0.2.1] - 2026-12-22

Documentation and packaging release. No default, gate or tolerance changed.

### Added

- Social-preview image (`docs/assets/img/social-preview.png`, built by `scripts/make_social_preview.py`) and a dated
  status table in the README.
- **Docs site**: four executed tutorials (`docs/tutorial/`), theory in brief with references,
  how-to guides, FAQ, glossary, limitations, changelog page, and an API reference for every
  public module generated from the source (`scripts/docs/gen_api.py`, checked by a test).
  Three figures computed from the API alone (`scripts/docs/make_docs_figures.py`) in the gallery.
- Docstrings for every public function, class and method (97 added).
- `tests/docs/`: API reference freshness, docstring coverage, tutorial execution, figure data,
  and repository hygiene checks.
- README: documentation links near the top, a learning table, a package layout table and a
  "How it is verified" section.

### Changed

- `DECISIONS.md`, `REPORT.md` and `docs/decisions/` are removed from the current tree. They
  remain in the git history (see tag `v0.2.0`); links point at commit `070f4eb`.
  `CONTRIBUTING.md` now asks for decisions in the pull request description.
- Module docstrings no longer name build lanes.

### Fixed

- Every reference in `docs/theory.md` was checked against Crossref or the NASA Technical Reports Server
  (title, authors, year); none needed correction.
- Lint: `scripts/make_social_preview.py` exceeded the line length, which turned the `ci`
  workflow red on main.

## [0.2.0] - 2026-12-01

No v0.1.0 default, gate or tolerance changed.

### Added

- **Post-release studies** (docs site, *Studies*): shape uncertainty extended to N = 256
  Sobol realisations, with a level-2 spot check (`docs/studies/uq-256.md`), and a CFD
  accuracy study: Route A refined to level 3, a diagnosis of the low observed order, Route B
  solved for NACA 2412 at Re = 1000, the openfoam.org dictionaries run on OpenFOAM 11, and
  sliver tets (`docs/studies/cfd-accuracy.md`). README "Studies" and REPORT §6b summarise
  them.
- **Theory book** (Jupyter Book, `book/`), published at
  [/theory/](https://phylas-integrity.github.io/geomcap/theory/).
- `geomcap.uq.moments.second_order(fo, Sigma, *, central_moment4=None)`: second-order mean
  and std from the diagonal of the finite-difference Hessian.
- Opt-in options, all with unchanged defaults: Route A levels 3 and 4
  (`foam_blocks.EXTENDED_LEVELS`), `foam_blocks.level_spec(level, **overrides)` and
  `write_case(..., block_spec=..., grad_scheme=...)`; `foam_runner.docker_runner(image,
  container, *, env_script=..., user=..., probe_timeout=...)` for a second image; the Gmsh
  optimiser keys `optimize`, `optimize_netgen` and `optimize_threshold` through
  `volume_mesh(..., **worker_options)`.
- PEP 561 marker `geomcap/py.typed` and the `Typing :: Typed` classifier.
- CI: an OpenFOAM workflow (`.github/workflows/openfoam.yml`; weekly, on demand and on
  pull requests that touch the runner) that pulls the image by digest and fails rather than
  skips when no runner is available; line coverage in the job summary (pytest-cov); a
  release workflow for PyPI trusted publishing, which stays skipped until the repository
  variable `PYPI_PUBLISH` is set (CONTRIBUTING, "Releasing"); `.zenodo.json`.
- Pre-commit hooks (`.pre-commit-config.yaml`): ruff check, whitespace, YAML and a 5 MB
  file limit; ruff format is a manual stage.
- `scripts/checks/tetwild_boundary.py`: repeatable check of the pytetwild fallback boundary.

### Changed

- Dependencies: manifold3d 3.5.2 → 3.5.5, foamlib 1.10.5 → 1.10.6, classy-blocks
  1.12.1 → 1.12.2. The full local suite, including the OpenFOAM tests, passed on the
  bumped lock: 273 passed, 0 failed, 0 skipped (`pytest -n 3`, Windows, Docker).
  `LICENSES.md` regenerated.
- pytest-xdist distributes by file (`--dist loadfile` in the default options), so tests
  that share a module fixture over fixed case directories run in one worker
  ([`docs/decisions/hygiene.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/hygiene.md) H-003).
- `scripts/` is linted in CI. Mermaid 11.17.2 is vendored for the docs site (no CDN).
  `hatchling` is pinned in `build-system`. GitHub Actions: checkout v7, setup-uv v7,
  upload-artifact v7, download-artifact v8.
- The runtime import-isolation contract test also covers `geomcap.discretize.mesh_util`,
  `discretize.volume` and `discretize.foam_case`, which the theory book imports.

### Fixed

- openfoam.org flavour: `libs ("libforces.so")`, the `forceCoeffs.dat` file name and
  `Time = Ns` log lines (CFD-008).
- Under `pytest -n`, the route A gate tests could solve the same case directories in two
  workers at once and fail on a truncated solve (H-003).
- 3D demo viewer: the camera now frames each model beside the control panel; the 2D and 3D
  demo pages show a screenshot from a headless-browser render.

### Documentation

- L5-001 correction: scipy's scrambled Sobol uses LMS+shift, not Owen scrambling.
- Reference values: C_D = 5.5795 and C_L = 0.0106 are attributed to the FeatFlow DFG 2D-1
  values (Nabh 1998, rounded) instead of Schäfer et al. (1996), which defines the benchmark
  but whose attribution of these digits was not verified. Values and gates unchanged.
- L6-001 correction: float32 positions meet the 1e-6 gate within 32 m of the origin per
  coordinate, not only 8 m. L4: the `bounded` keyword is ruled out as a cause of the low
  order.
- REPORT §5 hypotheses on the low order, the openfoam.org dictionaries and the sliver tets
  are resolved by the CFD study; §4 deviation 12 notes that Route B is solved.
- Notes on the conservative bootstrap interval for the std, the `ddof=1` bias on a Sobol
  design, and the non-watertight boundary of the pytetwild fallback mesh (H-004).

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
  is pinned in the `examples` dependency group. See [`docs/decisions/continue.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/continue.md).
- **Validation**: acceptance tests for every gate in `docs/validation.md`; results in
  [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md). CI runs lint and the non-OpenFOAM suite on Ubuntu and Windows.

- **Documentation site**: https://phylas-integrity.github.io/geomcap/ (MkDocs Material),
  with a figure gallery and interactive 2D SDF and 3D GLB demos.

### Fixed

- Gmsh mesh outputs and their sidecar files are written under a temporary name and moved
  into place atomically, so concurrent jobs for the same cache key (for example under
  pytest-xdist) never read a half-written `.msh` file.

### Known limitations

- Route B (snappyHexMesh) is meshed and passes `checkMesh` but is not solved.
- The openfoam.org dictionary variants have never been run against an openfoam.org install.
- See [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) §4 and §5 for the full list of deviations and untested hypotheses.

[Unreleased]: https://github.com/phylas-integrity/geomcap/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/phylas-integrity/geomcap/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/phylas-integrity/geomcap/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/phylas-integrity/geomcap/releases/tag/v0.1.0
