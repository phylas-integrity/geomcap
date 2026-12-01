# CFD accuracy study decisions

Post-release study of the Route A (DFG 2D-1) C_D convergence, Route B solve, the
openfoam.org dictionaries and the Gmsh sliver tets. Entries are numbered CFD-001, ... in
the format of `DECISIONS.md`. Results and figures: `docs/studies/cfd-accuracy.md`.
Every number below comes from a JSON written by `scripts/studies/cfd/` under
`runs/studies/cfd/` (git-ignored; regenerate with the scripts). No default solver or
mesher setting used by the v0.1.0 gates was changed.

## CFD-001 Study-only Route A options
**Decision.** `foam_blocks.EXTENDED_LEVELS = (0, 1, 2, 3, 4)` (143360 and 573440 cells at
levels 3 and 4); `foam_blocks.level_spec(level, **overrides)` and
`write_case(..., block_spec={...})` override `n_c`, `n_r`, `n_d`, `g_r`, `g_d`;
`write_case(..., grad_scheme=...)` sets `gradSchemes default`. `LEVELS = (0, 1, 2)`, the
level-0 spec, the schemes and `DEFAULT_MAX_ITER` are unchanged.
**Reason.** The refinement study needs levels 3-4 and the order diagnosis needs one change
at a time.
**Evidence.** `tests/l4_openfoam/test_study_options.py` (gate levels and defaults
unchanged; counts double at every level; overrides reach blockMeshDict, the inlet list and
`geomcap_case.json`).
**Owner.** cfd-accuracy

## CFD-002 Refinement to level 3; level 4 not run
**Decision.** Levels 0-3 solved with the gate settings (`max_iter` 32000 at level 3).
Level 4 was not run.
**Reason.** Extrapolating the level 2 -> 3 growth (solver CPU per iteration x3.21,
iterations x2.84) gives about 37700 s of serial solver CPU for level 4, and 13300 s even at
level 3's iteration count; both exceed the 3 h limit (`refinement.json`,
`level4_cost_estimate`). The level-3 wall time (57885 s) includes a host hibernation of
about 10.8 h and is not a cost measure; its solver CPU time is 4142 s.
**Evidence.** `runs/studies/cfd/refinement.json`. Levels 0-2 reproduce the v0.1.0 gate
values to all printed digits (5.595243 / 5.588796 / 5.584499).
**Owner.** cfd-accuracy

## CFD-003 GCI convention
**Decision.** Roache's grid convergence index with safety factor Fs = 1.25 (three-grid
study), refinement ratio 2: `GCI_fine = Fs |(f_fine - f_med) / f_fine| / (r^p - 1)` with
the observed order p of the triplet; asymptotic-range check
`GCI_med / (r^p GCI_fine)`. With p from the same three grids that ratio equals
`f_fine / f_med` identically, so it is reported but not used as evidence; the drift of p
between the 0-1-2 and 1-2-3 triplets is.
**Evidence.** `scripts/studies/cfd/common.py::triplet`.
**Owner.** cfd-accuracy

## CFD-004 Order diagnosis: what the data refute and support
**Decision.** Reported in `docs/studies/cfd-accuracy.md` §2. Summary:
* Refuted: iterative convergence (residualControl 1e-11 changes C_D by -2.0e-12 at level 1
  and -3.5e-9 at level 2); the `bounded` keyword (bounded and unbounded linearUpwind agree
  to <= 1e-12 at levels 0-2); non-uniform refinement (every block's in-plane counts double
  at every level 0-4 with identical gradings).
* Supported: the level 0-2 solutions are not in the asymptotic range. The observed order
  of the default family rises from 0.585 (levels 0-1-2) to 0.829 (1-2-3), and the
  Richardson value moves from 5.575901 to 5.578965. Refining one direction at a time at
  level 1 gives contributions of opposite sign (n_r x2: +0.005238; n_c x2: -0.008701;
  n_d x2: +0.001110; all x2: -0.004297), so the level-to-level change is a difference of
  partly cancelling directional errors. Downstream grading matters: g_d = 1 instead of 5
  changes level-1 C_D by -0.006788, more than the whole level 1 -> 2 step.
* Refuted as the cause of the low order: the convection scheme. Central differencing
  (`Gauss linear`) gives order 2.934 over levels 0-1-2, but the gap between the central and
  default solutions converges at second order through level 3 (CFD-006). With
  `leastSquares` gradients the order is 0.045 and C_D is 0.049-0.072 above the reference
  at every level.
**Evidence.** `runs/studies/cfd/diagnosis.json` and `results/*.json`.
**Owner.** cfd-accuracy

## CFD-005 Central differencing: not proposed as a default
**Decision.** No default change. `div_scheme=("Gauss", "linear")` (central) remains an
existing `write_case` option. What the v0.1.0 gates would give with it: L4.3 monotone
convergence C_D 5.559908 / 5.579680 / 5.582267 (differences +0.019772, +0.002587: same
sign, shrinking, so the gate passes, with observed order 2.93); the L5 nominal (level 1)
C_D would move from 5.588796 to 5.579680, so the UQ, smoothness and pipeline numbers would
all change.
**Reason.** The level-1 C_D with central differencing is 0.00018 from the reference, but
that comes from a sequence that crosses the reference between levels 0 and 1 and is not
monotone over levels 1-2-3 (5.579680, 5.582267, 5.581547). At level 3 the two schemes
differ by only 5.3e-4 (CFD-006) and both are about 0.002 above the reference, so central
differencing is not a clear accuracy gain at the levels where the error is measurable.
A change would also alter every published gate number.
**Owner.** cfd-accuracy

## CFD-006 Central-scheme level 3: both schemes converge to a common limit
**Decision.** `lin_L3` (central div(phi, U), level 3) was solved to check whether the
central and default families approach a common limit. C_D 5.581547 (default 5.582079).
The central-minus-default gap is −0.035335, −0.009117, −0.002231, −0.000533 at levels 0-3:
it shrinks by a factor of 3.9, 4.1, 4.2 per level (log2 ratios 1.95, 2.03, 2.07), i.e.
at second order. So the convection-scheme difference is not what limits the observed
order of the default family.
**Evidence.** `runs/studies/cfd/results/lin_L3.json`, `diagnosis.json`
(`families_L123`: central levels 1-2-3 oscillatory, no order).
**Owner.** cfd-accuracy

## CFD-007 Route B solved (NACA 2412, Re = 1000)
**Decision.** Route B levels 0-2 solved with the case `write_case(route="B")` writes:
U_inf = 1 m/s, chord 1 m, nu = 1e-3 m^2/s (Re = 1000), alpha = 0, steady laminar
simpleFoam with the Route A solver settings, slip walls at y = +-4 c, p = 0 at x = 6 c.
No published reference is compared: none was verified for NACA 2412 at Re = 1000 and
alpha = 0.
**Evidence.** `runs/studies/cfd/route_b.json`, `route_b_cp.json`.
**Owner.** cfd-accuracy

## CFD-008 openfoam.org flavour runs on OpenFOAM 11
**Decision.** The openfoam.org dictionaries are fixed and run. Image
`openfoam/openfoam11-paraview510:11`, digest
`sha256:fd10956e0b1eb70f9808baf2857e4baf846a0f6f272f73b6d00546eae96be181` (image id
`sha256:7f8a8af7...4f93`). It is the newest openfoam.org image on Docker Hub at the time of
the study: the `openfoam` namespace has no openfoam12 or openfoam13 repository. Fixes,
each found by running: `libs ("libforces.so")` (openfoam.org reads `libs` as file
names; `libs (forces)` is a fatal IO error); the forceCoeffs file is `forceCoeffs.dat`
(not `coefficient.dat`) in both the Allsolve extension loop and
`foam_parse.read_force_coeffs`; the solver log prints `Time = Ns`, which
`foam_parse.parse_solver_log` now accepts. Runner: `docker_runner(image, container,
env_script=..., user=..., probe_timeout=...)`, because the image's login shell does not
load OpenFOAM (its `/etc/bash.bashrc` sources `/opt/openfoam11/etc/bashrc` only for
interactive shells) and its default user cannot create `/cases`. `get_runner()` and the
openfoam.com path are unchanged.
**Evidence.** `runs/studies/cfd/org.json`: level-1 C_D 5.588796357 against v2512's
5.588796357 (difference 2.8e-10, relative 5.0e-11), 414 iterations in both, converged.
Tests: `test_org_flavour_dictionaries`, `test_read_force_coeffs_org_file_name`,
`test_parse_solver_log_org_time_lines`, `test_exec_argv_env_script_and_user`.
**Owner.** cfd-accuracy

## CFD-009 Gmsh optimiser options (opt-in)
**Decision.** Optional job keys `optimize`, `optimize_netgen`, `optimize_threshold`
(Gmsh `Mesh.Optimize`, `Mesh.OptimizeNetgen`, `Mesh.OptimizeThreshold`) pass through
`volume_mesh(..., **worker_options)`. When a key is absent the Gmsh default is untouched.
Defaults not changed; see CFD-010.
**Evidence.** `tests/l3_mesh/test_gmsh_optimize_options.py`; `runs/studies/cfd/slivers.json`.
**Owner.** cfd-accuracy

## CFD-010 Gmsh defaults kept
**Decision.** The Gmsh defaults are not changed. `optimize_netgen=1` is documented as the
opt-in fix for slivers in thin extrusions, and h <= w/2 as the size rule that avoids them.
**Reason.** The v0.1.0 quality gate (no inverted tet, minimum SJ reported) already passes.
Netgen changes the tet counts (+0.3% to +24%) that the L3 volume-convergence gate and the
pipeline numbers are based on, meshes up to 8 times slower, and still leaves a
minimum SJ of 7.50e-4 on the Naca4 solid at h = 0.01. Whether every L3 gate still passes
with Netgen on was not run, so the evidence for a default change is incomplete.
**Evidence.** `runs/studies/cfd/slivers.json`: fluid h = 0.04 min SJ 4.65e-5 (default) ->
0.0269 (Netgen) -> 0.125 (Netgen + threshold 0.6); h = 0.01 6.27e-4 -> 0.0996; h = 0.005
(= w/2) 0.176 with the defaults (405625 tets); Naca4 solid 6.44e-5 -> 7.50e-4 -> 1.20e-3;
`optimize_threshold=0.6` alone leaves the minimum unchanged on the fluid.
**Owner.** cfd-accuracy

## Hypotheses, untested
* The maximum non-orthogonality of the O-grid stays at 45.3-46.1 degrees from level 1 to 3
  (checkMesh in `results/refine_L*.json`): the square-corner cells do not become more
  orthogonal under refinement. Whether the non-orthogonal correction in these cells limits
  the order was not isolated.
* Why the directional contributions have opposite signs (e.g. which part of the flow the
  radial and circumferential errors come from) was not investigated.
