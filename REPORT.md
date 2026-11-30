# geomcap Phase 1: build report

**OpenFOAM was available.** Every solver-marked test ran against OpenFOAM v2512 (openfoam.com) in Docker. Nothing in this report is skipped because the solver was missing.

Every number below is read from a file this run produced. Paths are relative to the repository root, and `runs/` is git-ignored, so the files exist only on the build machine. Lane decision logs are in `docs/decisions/L1.md` … `L6.md` and `docs/decisions/integration.md`. Cross-cutting decisions are in `DECISIONS.md`.

The build was organised in parallel lanes (L1 to L6, one per subpackage, followed by an integration pass), with an independent verification pass by a reviewer who had not seen the build (§6); "conductor" below is the role that coordinated the lanes and wrote this report. References to "the spec" ("spec Part A §N", "Part B §N", "SPEC L2") are to the original build specification; its technical content and a section map are in `docs/validation.md` (§9).

## 1. Status

| Gate | Result | Measured | Tolerance | Evidence |
|---|---|---|---|---|
| P0 `uv sync` + contract suite | PASS | 51 passed | all pass | `runs/logs/phase0/contract.txt` |
| P0 LICENSES.md from metadata | PASS | 115 runtime + 6 dev rows, 24 flagged VERIFY | generated, not from memory | `LICENSES.md`, `tools/gen_licenses.py` |
| L1.1 STEP round trip vol/area | PASS | max rel err 1.3e-13 vol, 4.0e-13 area (5 cases); the largest is on the NACA solid, whose volume is about 8.2e-4 m³, so about 1e-16 m³ absolute | 1e-6 | `runs/logs/l1/test_gate1_*.json` |
| L1.2 Fluid volume, 5 θ | PASS | max rel err 1.9e-16 on a fluid volume of about 8.94e-3 m³ (nominal B-rep 0.0089415 m³, `runs/logs/l3/test_gate3_*-fluid-geometry.json`), i.e. about 1.7e-18 m³ | 1e-6 | `runs/logs/l1/test_gate2_cylinder_channel_fluid_volume_5_thetas.json` |
| L1.3 NACA area vs JAX polygon | PASS | max rel err 9.2e-15 (10 cases); NACA 2412 area 0.0817639 m², so ≤ about 7.5e-16 m² absolute | 1e-4 | `runs/logs/l1/test_gate3_naca4_area_matches_jax_polygon_area.json` |
| L1.4 Heal unsewn shell | PASS | 24 free edges in, 0 out, valid closed solid (3 inputs) | valid, closed, V>0, non-empty report | `runs/logs/l1/test_gate4_*.json` |
| L2.1 Eikonal | PASS | circle 2.2e-16, box 2.2e-16, polygon 2.2e-16 | 1e-8 / 1e-8 / 1e-6 | `runs/logs/l2/test_eikonal_*.json` |
| L2.2 Circle V·n both routes | PASS | max err 5.6e-16 (3 θ); NACA routes agree to 3.3e-16 | 1e-10 | `runs/logs/l2/test_circle_velocity_both_routes__*.json` |
| L2.3 Mask convergence, d/dr | PASS | observed order 2.000; dA/dr rel err 9.1e-8 at h = r/40 (0.31415924 vs 2πr) | converge; 1% | `runs/logs/l2/test_mask_area_converges.json`, `test_mask_area_grad_r.json` |
| L2.4 grad vs central FD | PASS | worst rel err 1.9e-10 (cylinder, cy), 8.5e-9 (NACA, alpha). Only relative values are logged; absolute gradient magnitudes are not in the JSON | 1e-5 | `runs/logs/l2/test_mask_grad_matches_fd__*.json` |
| L2.5 SDF vs OCCT tessellation | PASS | cylinder max 1.22e-4 m; NACA ≤ 5.6e-17 | h/10 = 5e-4 m; 1e-3 m | `runs/logs/l2/test_sdf_matches_occt_tessellation__*.json` |
| L3.1 Surfaces watertight + manifold, 3 sizes | PASS | 0 boundary / 0 non-manifold edges, trimesh and manifold3d agree | all true | `runs/logs/l3/test_gate1_*.json` |
| L3.2 Six fluid patches, none untagged | PASS | 6 non-empty, 0 of 44488 boundary faces untagged (h = 0.01, 65671 tets) | 0 untagged | `runs/logs/l3/test_gate2_*__geometry.json` |
| L3.3 Mesh volume → B-rep | PASS | cylinder solid rel err 7.78e-5 at h = 0.00125 on 7.854e-5 m³ (about 6.1e-9 m³ absolute); fluid 4.18e-5 at h = 0.01 on 8.941e-3 m³ (about 3.7e-7 m³). Sequences: solid 4.76e-3 → 1.23e-3 → 3.19e-4 → 7.78e-5; fluid 8.76e-4 → 1.12e-4 → 4.18e-5. Only the finest value is asserted (verifier F4.1) | < 1e-3 at finest | `runs/logs/l3/test_gate3_*.json` |
| L3.4 Quality, no inverted cells | PASS | 0 inverted in all meshes; min scaled Jacobian down to 4.65e-5 (fluid, h = 0.04) | 0 inverted; metric reported | `runs/logs/l3/test_gate4_*.json` |
| L3.5 pytetwild fallback on punched surface | PASS | input 126 open edges → 53638 (fixture) / 54483 (geometry) tets, 0 with V ≤ 0. Counts vary run to run because pytetwild uses 2 threads; the verifier's clone gave 53354 / 54724 | valid tet mesh | `runs/logs/l3/test_gate5_*.json`; rerun after fix `runs/logs/integration/l3_gate5_after_fix.txt` |
| L4.1 checkMesh clean | PASS | "Mesh OK", 0 failed checks; Route A 2240/8960/35840 cells; Route B 2340/2769/5947 cells | 0 failed | `runs/logs/l4/test_checkmesh_clean_route_a_and_b.json` |
| L4.2 Finest C_D, C_L | PASS | C_D 5.584499 (abs err 0.0050, rel 0.090%); C_L 0.010277 (abs err 0.00032) | 1%; 0.002 | `runs/logs/l4/test_route_a_finest_cd_cl.json` |
| L4.3 Monotone mesh convergence | PASS | see §3 table; Richardson 5.575901, observed order 0.585 | monotone | `runs/logs/l4/test_route_a_monotone_convergence.json` |
| L4.4 Smoothness in r | PASS | max quadratic-fit residual 3.98e-6 vs total variation 0.2583 (ratio 6.49e4) | ratio ≥ 20 | `runs/logs/l4/test_cd_smoothness_in_radius.json` |
| L5.1 Sobol 4096 vs prior | PASS | worst: mean 1.4e-5 σ (about 1.4e-8 m on cy, σ = 1e-3 m), std 4.5e-4 rel (r, about 2.2e-7 m on σ = 5e-4 m), off-diagonal 4.0e-4 in units of σᵢσⱼ | 2% | `runs/logs/l5/test_sampler_statistics_match_prior_4096.json` |
| L5.2 64 realisations build/export/mesh | PASS (attempt 3) | 64/64, 0 failures | 0 failures | `runs/logs/l5/test_all_64_realisations_build_export_mesh.json`; failed attempts kept in `runs/logs/l5/gate2_attempt1_*.json` |
| L5.3 First-order std vs MC std | PASS | FO std 0.064795 inside MC std CI [0.053125, 0.073301]; MC std 0.064361; abs diff 4.3e-4 (0.67%) | inside CI or within 25% | `runs/uq/summary.json`, `runs/logs/l5/test_first_order_std_within_mc_ci_or_25pct.json` |
| L6.1 GLB round trip | PASS | geometry 7.4e-9, fields ≤ 1.2e-10 | 1e-6 | `runs/logs/l6/test_glb_round_trip_trimesh_geometry_and_every_field_1e6.json` |
| L6.2 Body wall pressure as GLB field | PASS | converged case (414 it.), 320 vertices, field err 1.7e-16 | 1e-6 | `runs/logs/l6/test_openfoam_body_wall_pressure_exported_as_glb_field.json`, `runs/logs/l6/gate_openfoam_pytest.txt` |
| L6.3 shape_gradient g = 1 | PASS | dA/dr − 2πr = −1.29e-7 at n = 2000; dA/dcx, dA/dcy ~1e-17 | 1e-4 | `runs/logs/l6/test_shape_gradient_g1_circle_dA_dtheta_2000_points.json` |
| L6.4 jit + vmap over θ | PASS | ≤ 1e-12 vs loop, both shapes | jit/vmap work | `runs/logs/l6/test_mask_and_sdf_on_grid_jit_and_vmap_over_theta.json` |
| Int. run_pipeline.py | PASS | exit 0; C_D 5.588796, converged, 414 it. | runs end to end | `runs/pipeline/manifest.json`, `runs/logs/integration/run_pipeline.txt` |
| Int. run_uq.py | PASS | exit 0; reproduces L5 gate numbers with max abs diff 0.0 over 64 samples | runs end to end | `runs/uq/summary.json`, `runs/uq/cd_histogram.png`, `runs/logs/integration/run_uq.txt` |
| Verifier: clean reinstall + full suite | PASS | `uv sync --locked` honoured; 232 passed, 0 failed, 0 skipped (all 9 openfoam tests ran); 0 BLOCKER, 0 MAJOR, 6 MINOR, 12 NOTE | — | `runs/verify/pytest_full.txt`, `runs/verify/FINDINGS.md` |
| CI workflow | WRITTEN, NOT RUN | not pushed (spec: no push) | — | `.github/workflows/ci.yml` |

Failures that occurred during the build and were resolved, not hidden:
- L3.5 failed once in the main gate run. The pytest timeout fired with −103469 s remaining while the host slept (D-017). The rerun passed with no code change. Both logs: `runs/logs/l3/gate_pytest.txt` and `runs/logs/l3/gate_pytest_rerun_gate5.txt`.
- L5.2 failed twice before passing. Attempt 1 gave 4/64 after one pool worker died. Attempt 2 gave 62/64, with two Gmsh jobs stalled across the host sleep. See `docs/decisions/L5.md`, L5-010.
- L6.2 first failed with `converged=False` because the C_D window was too short. L4 made the solve continue in 200-iteration blocks until the unchanged criterion is met (`docs/decisions/L4.md`).

## 2. Environment

- **OS.** Windows 11 Home 10.0.26200, native, not WSL2 (D-001). 8 logical cores, 15.7 GB RAM, shared with other workloads.
- **Python.** CPython 3.12.9 managed by uv. Lockfile `uv.lock`.
- **Direct pins.** These are in `pyproject.toml` and all match the spec targets: build123d 0.13.0, cadquery-ocp 8.0.1.1.0, gmsh 4.15.2, manifold3d 3.5.2, pytetwild 0.4.2, foamlib 1.10.5, classy-blocks 1.12.1, jax/jaxlib 0.12.1, numpy 2.5.5, scipy 1.18.1, trimesh 5.2.2, meshio 5.3.5, pyvista 0.49.3. Dev: pytest 9.2.0, pytest-xdist 3.8.0, ruff 0.17.6 (D-004, D-006).
- **OpenFOAM.** openfoam.com **v2512**, from the Docker image `opencfd/openfoam-default:2512` with digest `sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319`, on Docker engine 27.5.1 / Docker Desktop 4.38.0 (D-016; `runs/logs/openfoam_backend/`). Solver: `simpleFoam`, laminar.

## 3. Key numbers

**DFG 2D-1, Route A (classy_blocks O-grid), nominal θ = (0.2, 0.2, 0.05).** Source: `runs/logs/l4/test_route_a_monotone_convergence.json`.

| Level | Cells | C_D | C_L | Iterations | Solver time (s) |
|---|---|---|---|---|---|
| 0 | 2240 | 5.595243 | 0.007844 | 355 | 1.38 |
| 1 | 8960 | 5.588796 | 0.009622 | 414 | 8.12 |
| 2 | 35840 | 5.584499 | 0.010277 | 846 | 103.58 |
| Richardson (ratio 2, order 0.585) | — | 5.575901 | — | — | — |
| Reference (Schäfer & Turek) | — | 5.5795 | 0.0106 | — | — |

- The finest level is 0.0050 above the reference C_D (0.090%), and its C_L is 0.00032 below.
- The Richardson value is 0.0036 below the reference (0.064%).
- forceCoeffs agrees with C_D = 2F/(ρ·0.2²·0.1) computed from the raw forces to a relative 5.0e-11 (`runs/logs/l4/test_force_coeffs_definition_matches_raw_forces.json`).
- Smoothness: dC_D/dr = 129.1 per metre at r = 0.05 (`runs/logs/l4/test_cd_smoothness_in_radius.json`).

**UQ: 64 Sobol realisations, Route A level 1.** Sobol seed 1729. Prior truncated at 4σ: r ~ N(0.05, 0.0005²), cx and cy ~ N(0.2, 0.001²). Source: `runs/uq/summary.json`. Bootstrap: percentile method, B = 2000, seed 0.

| Estimate | Mean C_D | 95% CI (mean) | Std C_D | 95% CI (std) |
|---|---|---|---|---|
| Monte Carlo (64 solves) | 5.589317 | [5.574054, 5.605874] | 0.064361 | [0.053125, 0.073301] |
| First order (7 solves) | 5.588796 | — | 0.064795 | — |

**Per-parameter variance contributions** (first order, FD steps of 1σ each; `docs/decisions/L5.md` L5-007):

| Parameter | ∂C_D/∂θ | Variance contribution | Fraction |
|---|---|---|---|
| r | 129.118 /m | 4.163e-3 | 99.17% |
| cx | −5.913 /m | 3.49e-5 | 0.83% |
| cy | 0.0666 /m | 4.4e-9 | 0.0001% |

The histogram with both estimates marked is `runs/uq/cd_histogram.png`.

**Pipeline, nominal θ.** C_D 5.588796, C_L 0.009622. Fluid tet mesh: 405625 tets, 0 inverted. OpenFOAM mesh: 8960 cells, 0 failed checks. `runs/pipeline/body_p.glb` carries wall pressure on 320 vertices (`runs/pipeline/manifest.json`).

## 4. Deviations from the spec

1. **Platform.** Windows-native, with Docker for OpenFOAM, instead of WSL2 Ubuntu (owner instruction; D-001, D-005, D-016). Docker Desktop first failed with `Wsl/Service/RegisterDistro/CreateVm/ERROR_TIMEOUT` and recovered after `wsl --shutdown` (`runs/logs/openfoam_backend/`). A WSL Ubuntu distro was installed while probing route (b) and is still installed, unused.
2. **Separate repository**: geomcap has its own repository root (`git init`), not a subfolder of another project (D-002).
3. **Extra keyword-only `domain` argument** on `surface_mesh`, `volume_mesh`, `to_step` and `to_stl`. `Naca4.fluid_brep()` returns `None`: the spec defines no NACA fluid domain, and Route B meshes the fluid with snappyHexMesh from the STL (D-012).
4. **Mesh file format.** `.msh` files are binary Gmsh 2.2, because meshio 5.3.5 cannot round-trip the alternatives for these meshes (D-015).
5. **"Tessellation at size h" in L2.5** is not defined by the spec. It was taken as OCP BRepMesh with linear deflection h/20. With deflection = h the result would also pass (max 4.3e-4 m, logged for information) (`docs/decisions/L2.md` L2-004).
6. **GLB field precision.** glTF has no float64 type, so each field is stored as float32 plus a float32 residual attribute (`_NAME_LO`). With float32 alone the 1e-6 gate fails on pressure near 1e5 (miss of 3.8e-3, measured). Positions are float32, as glTF requires, so the 1e-6 geometry guarantee holds only within about 8 m of the origin (`docs/decisions/L6.md`).
7. **Viewer.** three.js r170 is vendored under `examples/vendor/` (MIT). The viewer must be served over HTTP (`uv run python -m http.server 8000 -d examples`) because browsers block ES modules on `file://`. It has been checked statically only, never opened in a browser. `LICENSES.md` covers Python packages only and does not list this vendored JavaScript.
8. **pytetwild stray file.** The compiled fTetWild wrapper writes `__tracked_surface.stl` into the current working directory (shown by experiment). `volume.py` now runs the call inside a temporary directory. That changes the process-wide cwd for the duration of the call, which is safe under geomcap's process-only parallelism (`docs/decisions/integration.md` INT-005).
9. **UQ driver** runs each realisation in its own process instead of a shared pool, after one pool worker died and failed 60 jobs at once (L5-010).
10. **Host sleep.** The host slept from 2026-11-29 02:40:52 to 2026-11-30 07:55:09 during the lane runs. A process-scoped keep-awake request was held afterwards (D-017).
11. **matplotlib** is used by `examples/run_uq.py` but is not pinned directly. It comes in transitively through pyvista and vtk at 3.11.2 in `uv.lock` (integration notes).
12. **Route B** is meshed and passes checkMesh, but is not solved. The spec makes solving it optional.
13. **CI** is written for ubuntu-latest and windows-latest but has never run, because the build does not push.
14. **The OpenFOAM/foamlib boundary is a module family, not a single module.** foamlib is imported in `geomcap/discretize/foam_case.py` and `foam_fields.py`, and OpenFOAM handling is spread over `openfoam.py` and the `foam_*.py` modules. The contract test enforces that family boundary: nothing outside `openfoam.py`/`foam_*.py` imports foamlib or classy_blocks (D-013; verifier F5.1). Rule 9 asks for a single module.
15. **Route B pipeline.** The STL is stretched in z, and the mesh is built with blockMesh, snappyHexMesh, `extrudeMesh`, `createPatch` and `transformPoints`, using slip walls and U_inf = 1 for meshing (`docs/decisions/L4.md` L4-005; verifier N5.1).
16. **Several definitions of PASS are lane decisions.** "Match to 2%" is defined in L5-008. Σ is the truncated-prior covariance (L5-003). The L2 "away from medial axis / vertex" exclusion radii are lane choices, as is the NACA velocity-route tolerance of 1e-9 relative (L2 decisions). The solve uses a two-phase protocol (L4-003): residualControl at 1e-8, then up to 20 extensions of 200 iterations until the unchanged spec criterion holds.
17. **The OpenFOAM image is selected by tag at runtime.** The digest is recorded (D-016) but not enforced (verifier N5.3).

## 5. Hypotheses, untested

- The low observed order of C_D convergence (0.585) may reflect a pre-asymptotic regime on these meshes, or the O-grid grading. No refinement study beyond 3 levels was run (`docs/decisions/L4.md`).
- The 3.98e-6 residual of the quadratic fit in L4.4 may come from mesh-coordinate rounding. L5 instead attributes most of it to a cubic term (L5-007). Neither explanation was isolated experimentally.
- Docker Desktop's VM-creation timeout coincided with low free memory (2.9 GB of 15.7 GB). No experiment separated that from stale WSL service state (D-005).
- The L5 attempt-1 pool worker death: the same realisations meshed fine serially, and no cause was identified (L5 decisions).
- Sliver tets on the thin extruded fluid (min scaled Jacobian ≈ 5e-5, none inverted). `Mesh.OptimizeNetgen` or h ≤ w/2 might fix them; neither was tried (`docs/decisions/L3.md` L3-007).
- The openfoam.org dictionary variants were written but never run against an openfoam.org install (`docs/decisions/L4.md`).

## 6. Verifier findings

Conductor's note (outside the verbatim block): the verifier checked the REPORT draft at commit `4ad2262`. After it finished, the conductor changed only REPORT §1 and §4. F3.1 was fixed (the real tet counts are cited). F3.2 was fixed (absolute scales were added where the logs allow; for L2.4 the logs hold only relative errors, and the row says so). F5.1, N5.1, N5.2 and N5.3 were added as deviations 14–17. **F4.1, F4.2 and F4.3 are open.** The test code was not changed after verification. The verbatim copy is also at `runs/verify/FINDINGS.md`. The full suite log is `runs/verify/pytest_full.txt`.

---- verbatim from the verifier (heading levels shifted down two so they nest under §6; text unchanged) ----

### Verifier findings (HEAD 4ad2262)

Verifier: fresh context. I had not seen the build before this check. I changed no tracked files and made no commits. All my work is under `runs/verify/`: the clean clone is in `runs/verify/repo/`, the suite output in `runs/verify/pytest_full.txt`, and the uv output in `runs/verify/uv_sync.txt`.

**Summary.** The clean reinstall from `uv.lock` works. The full suite, including every `openfoam` test, gives **232 passed, 0 failed, 0 skipped**. `ruff check` is clean. I re-derived every number in REPORT.md §1–§3, and all match their cited files except one tet count (F3.1). The clone's own run reproduces every C_D, C_L, Monte Carlo and first-order number **bit for bit**. I found no weakened, mocked or xfailed gate, no loosened tolerance, and no gate that tests the wrong quantity.

| Severity | Count |
|---|---|
| BLOCKER | 0 |
| MAJOR | 0 |
| MINOR | 6 |
| NOTE | 12 |

#### 1. Clean reinstall from the lockfile

**What I ran:** `git clone`, then `uv sync --locked --python 3.12` in the clone, using uv 0.6.12.

**The lock was honoured:**
- The clone is at `4ad2262`, and its `uv.lock` is byte-identical to the main repo's (sha256 `b0ec0ce7…4436`).
- `--locked` succeeded: 122 packages resolved, a new `.venv` on CPython 3.12.9, 117 packages installed.
- The lock was not modified, and `git status` in the clone is clean.
- 122 = 115 runtime + 6 dev + geomcap.

**Versions match REPORT §2 exactly:**
- build123d 0.13.0, cadquery-ocp 8.0.1.1.0, gmsh 4.15.2, manifold3d 3.5.2, pytetwild 0.4.2, foamlib 1.10.5, classy-blocks 1.12.1.
- jax and jaxlib 0.12.1, numpy 2.5.5, scipy 1.18.1, trimesh 5.2.2, meshio 5.3.5, pyvista 0.49.3.
- matplotlib 3.11.2 (transitive), pytest 9.2.0, pytest-xdist 3.8.0, ruff 0.17.6.
- All direct pins in `pyproject.toml` lines 6–24 use `==`.

**OpenFOAM backend matches REPORT:**
- The image digest is `sha256:33fb575a…f319`.
- The Docker server is 27.5.1.
- `$WM_PROJECT_VERSION` inside `geomcap-foam` is v2512.
- Docker Desktop 4.38.0 appears in `runs/logs/openfoam_backend/docker_attempt2.txt`.

**LICENSES.md:** 115 runtime rows, 6 dev rows and 24 VERIFY flags, as REPORT says.

**N1.1 (NOTE).** uv printed a harmless warning that the Anaconda `VIRTUAL_ENV` was ignored.

#### 2. Full test suite in the clone

**Command:** `pytest -n 3 -rA --durations=30` in the clone, with no marker deselected.

**Result:**
- 232 collected: 232 passed, 0 failed, 0 skipped, 0 xfail or xpass, 0 errors.
- Ran 09:17:40 to 09:45:08 PST (1646 s), exit code 0.
- All 9 `openfoam` tests ran on Docker; none skipped. There are no non-passes to list.

**Slowest tests:**

| Test | Time |
|---|---|
| L5 gate 2 (64 realisations) | 864 s |
| L5 gate 3 (64 + 7 solves) | 507 s |
| L3 gate 5 (pytetwild) | 114–238 s each |
| L4 three-level fixture | 109 s |

**Lint:** `ruff check .` reports "All checks passed!".

**N2.1 (NOTE).** `ruff format --check` would reformat 55 files. Neither the spec nor `ci.yml` requires formatting.

**N2.2 (NOTE).** The suite took 27 minutes, not the expected hours.

#### 3. Re-derivation of REPORT.md numbers

I recomputed everything from raw values, not from stored summaries. Each value was checked against both the main repo's `runs/` and the clone's `runs/`.

### Checked and correct

**Phase 0 and L1–L3:**
- **P0:** 51 passed.
- **L1.1:** maximum relative error 1.33e-13 on volume, 3.97e-13 on area.
- **L1.2:** 1.94e-16.
- **L1.3:** 9.23e-15 over 10 cases.
- **L1.4:** 24 free edges before, 0 after, across 3 inputs.
- **L2.1:** 2.22e-16 everywhere.
- **L2.2:** maximum 5.55e-16; NACA 3.33e-16.
- **L2.3:** observed order 1.999997; gradient 0.3141592369 against 0.3141592654 (relative 9.05e-8).
- **L2.4:** 1.91e-10 and 8.55e-9.
- **L2.5:** 1.218e-4 against a 5e-4 tolerance; NACA ≤ 5.6e-17.
- **L3.1:** 0 boundary and 0 non-manifold edges in 12 files.
- **L3.2:** 0 of 44488 faces untagged; 65671 tets.
- **L3.3:** 7.776e-5 and 4.182e-5.
- **L3.4:** 0 inverted cells; minimum scaled Jacobian 4.654e-5.

**L4:**
- **L4.1:** "Mesh OK" and 0 failed checks on all 6 meshes, with the reported cell counts.
- **L4.2:** C_D = 5.584498555, 0.0049986 above the reference (0.0896%); |ΔC_L| = 3.23e-4.
- **L4.3:** I recomputed from the three C_D values. The observed order is log2(0.0064463 / 0.0042978) = 0.58487. The Richardson value is 5.5759014, which is 0.0035986 (0.0645%) below 5.5795.
- **L4.4:** maximum residual 3.977e-6; total variation 0.25826; ratio 6.49e4; dC_D/dr = 129.126.
- **forceCoeffs check:** relative differences 5.03e-11 (C_D) and 4.96e-11 (C_L).

**L5, re-derived from the 64 samples in `runs/uq/summary.json`** (percentile bootstrap, B = 2000, `default_rng(0)`, ddof = 1):

| Quantity | Value |
|---|---|
| Monte Carlo mean | 5.589316546 |
| 95% CI of mean | [5.574054, 5.605874] |
| Monte Carlo std | 0.064360832 |
| 95% CI of std | [0.053125, 0.073301] |

**First-order estimate, from the 7 evaluations** with truncated-prior variances (0.998929 σ²):
- Gradients (/m): cx −5.91256, cy 0.066626, r 129.1184.
- Variance contributions: cx 3.492e-5, cy 4.43e-9, r 4.1634e-3. Total variance 4.19835e-3, so the first-order std is 0.0647947.
- Fractions: r 99.168%, cx 0.832%, cy 1.06e-4%.
- |first-order std − Monte Carlo std| = 4.339e-4 (0.674%). This is inside the CI.

**Other L5 and L6 rows:**
- **L5.1** and **L5.2** match.
- **L6.1:** geometry 7.45e-9; fields ≤ 1.16e-10.
- **L6.2:** 414 iterations, 320 vertices, error 1.67e-16.
- **L6.3:** −1.29e-7.
- **L6.4:** ≤ 5.6e-16.
- **Pipeline manifest:** C_D 5.588796, 405625 tets, 8960 cells, 0 failed checks, 320 GLB vertices.
- **`run_uq.py`:** a fresh run (mode "run"), not a reuse; difference from the gate result is 0.0.

**Independent reproduction in the clone:** every value above is identical, except the pytetwild tet counts and the solver times. The clone's 64 C_D samples differ from the main repo by a maximum of 0.0. Its Monte Carlo and first-order results (mean, std, gradient, contributions) are identical.

**F3.1 (MINOR): a number with no source.**
- REPORT.md line 26 says "→ 53690 tets".
- The cited files `runs/logs/l3/test_gate5_tetwild_fallback_punched_step__{fixture,geometry}.json` give 53638 and 54483.
- The number 53690 appears in no file under `runs/logs`, `docs` or `DECISIONS.md`. The 08:56 integration rerun overwrote the JSON files.
- The clone gives 53354 and 54724. The count varies because pytetwild runs with `num_threads=2` (`geomcap/discretize/volume.py:157`).
- The PASS itself holds: 126 open input edges and 0 tets with V ≤ 0 in every run.

**F3.2 (MINOR): relative values without absolute magnitudes.**
- Rule 5 asks for absolute magnitudes alongside ratios.
- REPORT §1 rows L1.1, L1.2, L1.3, L2.4, L3.3 and L5.1 give only relative errors. The absolute values are in the JSON files but not in REPORT.

**N3.1 (NOTE).** `runs/uq/summary.json` was last written by `examples/run_uq.py`, not by the L5 gate. The gate's own copy is `summary_l5_gate.json`. Both hold identical numbers.

**N3.2 (NOTE).** Solver times are specific to each run:

| Source | Level 0 | Level 1 | Level 2 |
|---|---|---|---|
| REPORT §3 | 1.38 s | 8.12 s | 103.58 s |
| Clone | 1.80 s | 10.38 s | 97.01 s |
| DECISIONS L4-006 | 4.7 s | 22.4 s | 204.8 s |

**N3.3 (NOTE).** The core count, RAM size and sleep window in §2 come from `DECISIONS.md` (D-001 and D-017), not from a file produced by the run.

#### 4. Tests read for weakened assertions

For every gate in §4 and §5, a test exists and asserts the spec's quantity at the spec's tolerance or tighter. Every logged pass flag is also asserted.

**L1–L3:**
- **L1:** `test_l1_gate.py`, lines 153–335. L1.4 also asserts that the input really is unsewn.
- **L2:** the eikonal and velocity checks hold to 1e-10 by both routes. Mask convergence and the 1% check are asserted. FD agreement to 1e-5 uses non-symmetric weights. The L2.5 distance is computed independently in NumPy.
- **L3:** each gate runs on two STEP sources. L3.5 asserts that the input is not watertight, that the pytetwild route was taken, and that every tet has V &gt; 0.

**L4:**
- Asserts "Mesh OK" and 0 failed checks on all 6 meshes; `converged`, 1% and 0.002; monotone convergence; and 20 × residual ≤ total variation, with 9 radii all converged.
- `converged` is the full spec criterion (`openfoam.py:226-238, 281`): residuals below 1e-6, C_D range below 1e-6 over the last 200 iterations, exit code 0, and no FATAL.

**L5 and L6:**
- **L5.1:** checks the mean to 2% relative to both μ and σ, the std to 2%, and off-diagonal correlation to ≤ 0.02.
- **L5.2:** asserts 64 records and 0 failures.
- **L5.3:** asserts no failed solves, and that the first-order std is inside the CI or within 25%. An FD solve that does not converge raises an error (`sampling.py:473-484`). Results are never cached: `openfoam.py:63-69` deletes the time directories.
- **L6:** 1e-6 against both trimesh and an independent parser; a converged case; 1e-4 at n = 2000; jit and vmap agree with a loop to 1e-12.

**Absent, as required:**
- No xfail anywhere.
- No mocked solver. The only monkeypatch is in a non-gate test of the "none" backend (`test_case_static.py:281`).
- No loosened tolerances.
- No test that cannot fail.

**Hard rules:**

| Rule | Status |
|---|---|
| `diff/` imports only jax, numpy, stdlib and `geomcap.diff` | Holds; an AST test also covers lazy imports |
| `diff/` and `uq/` do not import OCP, gmsh or foamlib | Holds; checked statically and with a runtime probe (`test_import_isolation.py:52-107`) |
| gmsh only through the worker | Holds; only `gmsh_worker.py:73` imports it, run via `sys.executable -m` |
| No cfdlab or uq-twin-lab | Holds |
| No out-of-scope items (FFD, GPU, C++, etc.) | Holds |
| Seeds fixed | Holds: Sobol seed 1729 (pinned by a test), bootstrap seed 0, every `default_rng` has a literal seed, Gmsh uses 1 thread |
| No network at test time | Holds; the runner never pulls an image (`foam_runner.py:257-261`) |

**F4.1 (MINOR): L3.3 does not assert convergence.**
- `test_l3_gate.py:121-137` asserts only that the finest error is below 1e-3. The observed orders are logged but never asserted.
- The data does converge: solid 4.76e-3 → 1.23e-3 → 3.19e-4 → 7.78e-5, and fluid 8.76e-4 → 1.12e-4 → 4.18e-5.

**F4.2 (MINOR): an L1 regression would show up as skips, not failures.**
- `tests/l3_mesh/conftest.py:52-60, 161-166` turns *any* L1 exception into a "PENDING-DEPENDENCY" skip of every geometry-source L3 gate.
- `test_gate_l1_crosscheck.py:47-51` skips L2.5 on `NotImplementedError`.
- Neither fired in this run.

**F4.3 (MINOR): the L5 gates depend on each other through `runs/uq/`.**
- `test_gate_solve.py:34-43` solves the cases that `test_gate_materialise` writes.
- `write_case` deletes existing case directories (`openfoam.py:116-121`), so the two tests can race if pytest-xdist runs them at the same time.
- In this run they ran one after the other: gate 2 ended at 09:36:34 and gate 3 ran 09:36:34–09:45:01. Nothing guarantees that order.

**N4.1 (NOTE).** The Naca4 B-rep is built from the same polyline as the SDF (L1-001). L1.3 and the NACA half of L2.5 therefore agree to round-off by construction. They catch orientation, scale and sign bugs, but not approximation error.

**N4.2 (NOTE).** L5.1 tests the covariance diagonal as std to 2%, which is about 4% on the variance (`test_sampling.py:41, 62`). The measured value is 4.5e-4.

**N4.3 (NOTE).** L2.5 at linear deflection h would give 4.30e-4 against 5e-4, which passes with only 14% margin.

**N4.4 (NOTE).** The NACA velocity tolerance of 1e-9 relative was the lane's own choice (`test_gate_velocity.py:7-9`). The measured value is 3.3e-16.

**N4.5 (NOTE).** `uq/sampling.py` reaches OCP, gmsh and foamlib transitively at runtime, through lazy imports of `geomcap.discretize` at lines 161, 181, 203 and 415. The AST test only checks top-level package names. The spec's driver requirement makes this unavoidable.

**N4.6 (NOTE).** Because pytetwild uses 2 threads, tet counts change from run to run. No assertion depends on them (see F3.1).

#### 5. Deviations: is REPORT.md §4 complete?

The 13 deviations in §4 are accurate as far as I checked. These are missing:

**F5.1 (MINOR): foamlib is spread over several modules.**
- Rule 9 asks for a "single module boundary".
- foamlib is imported in `foam_case.py` (lines 33, 147, 174, 208) and `foam_fields.py`. OpenFOAM handling is spread across `openfoam.py` and the `foam_*.py` modules.
- The contract test codifies this module family (`test_import_isolation.py:120-131`).
- This should be listed in §4.

**N5.1 (NOTE).** Route B goes beyond "blockMesh plus snappyHexMesh around the STL". It stretches the STL in z, then runs `extrudeMesh`, `createPatch` and `transformPoints`, and uses slip walls with U_inf = 1. This is recorded only in L4-005.

**N5.2 (NOTE).** Several decisions that define what "PASS" means are only in `DECISIONS.md`:
- L5-008: what "match to 2%" means.
- L5-003: Σ is the truncated-prior covariance.
- The L2 exclusion radii.
- The NACA velocity tolerance.
- L4-003: the two-phase convergence protocol (residualControl 1e-8 plus up to 20 extensions of 200 iterations).

A one-line pointer in §4 would help.

**N5.3 (NOTE).** The OpenFOAM image is pinned by tag at runtime (`foam_runner.py:35, 247`). The digest is recorded but not enforced.

**N5.4 (NOTE).** The L4 tests use up to 4 threads and L5 up to 4 processes per call. Under `pytest -n`, the total can exceed Part B's cap of 4 workers.

---- end verbatim ----

## 7. Next-step hooks

**What a JAX solver should call:** `geomcap/bridges/cfdlab.py`. Each of these imports only `geomcap.diff` and `geomcap.shapes`, never OCP, gmsh or foamlib.
- `mask(grid_xy, theta, eps)` returns χ on a uniform Cartesian grid. It is differentiable in θ and works under jit and vmap (L6.4).
- `sdf_on_grid(grid_xy, theta)` returns φ: negative inside the solid, positive in the fluid.
- `boundary_velocity(n_points, theta)` returns `(points, normals, V)`, with V = ∂x/∂θ on the boundary. Normals point from the solid into the fluid.
- `shape_gradient(g_on_boundary, n_points, theta)` returns dJ/dθ = ∫ g (V·n) ds. A solver supplies its boundary sensitivity `g`, for example from an adjoint, and gets the θ-gradient back.

**Still needed for FFD:**
- A `ParamSpace` of lattice control-point displacements.
- A shape whose `sdf` and `boundary_points` are JAX functions of those displacements, for example FFD applied to the NACA polyline, so that both velocity routes in `diff/velocity.py` apply unchanged.
- A way back to an exact B-rep, such as a B-spline fit of the deformed section in `cad/build.py`, so STEP, meshing and OpenFOAM can consume it.
- For Route A, a check that the classy_blocks topology stays valid under the deformation.

**Still needed for a structural adapter:**
- A solid-domain tet mesh from `volume_mesh(..., domain="solid")` with tagged patches. This exists (L3).
- A mapping of the `body` wall-pressure field (the `foam_fields` reader, as used by `examples/run_pipeline.py`) onto the solid's surface faces as tractions.
- An export to the structural solver's input format.
- None of this is implemented or tested here.
