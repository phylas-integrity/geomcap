# Integration decisions

Integration engineer (conductor's integration phase). Format of DECISIONS.md, numbered
INT-001, INT-002, .... The conductor merges them into DECISIONS.md.
References to "the spec" ("spec Part A §N", "Part B §N", "SPEC L2") are to the original build specification; its technical content and a section map are in `docs/validation.md` (§9).

## INT-001 `examples/run_pipeline.py` structure
**Decision.** Five stages (`cad`, `surface`, `volume`, `openfoam`, `glb`). Each one checks
its own output and raises on failure: STEP/STL non-empty; surface watertight and manifold
(`check_surface`); tet mesh with all six patches non-empty, no `_untagged` face and no
inverted tet (`mesh_quality`); `mesh_case` with 0 failed checkMesh checks; `run_case`
`converged`; GLB round trip within 1e-6. The manifest is rewritten after every stage, so a
failure leaves `status: failed`, `failed_stage` and the traceback in
`runs/pipeline/manifest.json`, and the process exits non-zero. Both meshes use
`h = CylinderChannel.default_h` (0.005 m) unless `--h` is given. STL linear deflection is
h/10, the same rule as L5. Meshes go to `runs/pipeline/` (explicit `out_path`), not to the
shared cache. `runs/pipeline/` is deleted and recreated at the start of each run, so the
manifest never lists stale files. With no OpenFOAM runner the script exits with the probe
log. `--skip-openfoam` records `openfoam` and `glb` as `skipped`, never as passed.
**Reason.** Spec §6 and the conductor's brief ("fail loudly").
**Evidence.** `runs/logs/integration/run_pipeline.txt`, `runs/pipeline/manifest.json`.
**Owner.** integration

## INT-002 OpenFOAM patch-field reader moved to `geomcap/discretize/foam_fields.py`
**Decision.** L6's host-side reader (`read_patch_field` and its helpers `_boundary_entries` and
`_latest_time_dir`) now lives in the new module `geomcap/discretize/foam_fields.py`. The
function bodies were moved verbatim, including the `assert`s that report malformed input, so
behaviour is unchanged. `tests/l6_viz/test_foam_glb.py` imports it from there. Its assertions
are unchanged; only the reader definitions and one docstring sentence about the reader's
location changed. `examples/run_pipeline.py` imports it the same way and passes the arrays to
`geomcap.viz.fields.patch_surface` and `geomcap.viz.gltf.write_glb`.
**Reason.** The reader uses foamlib, so it belongs inside the L4 foam boundary.
CONTRACT section 8 allows foamlib in `discretize/foam_*.py`, while `geomcap/viz` may not
import it. Authorised by the conductor. This replaces the first integration version, in which
the example loaded the test file by path and so depended on pytest.
**Evidence.** `runs/logs/integration/after_reader_move.txt` (`pytest
tests/l6_viz/test_foam_glb.py tests/contract -q`),
`runs/logs/integration/run_pipeline_after_reader_move.txt`,
`runs/logs/integration/ruff_after_reader_move.txt`.
**Owner.** integration (conductor-authorised; module inside L4's prefix)

## INT-003 `examples/run_uq.py` and `--reuse`
**Decision.** The default path runs the whole study through L5's API:
`default_study` -> `materialise_all(steps=DEFAULT_STEPS, h=UQ_MESH_H, level=UQ_LEVEL)` ->
`solve_all` -> `mc_moments(n_boot=2000, seed=0)` -> `first_order(SolverObjective, ...,
map_fn=spawn pool.map)`. That is the same call sequence and arguments as L5's gate-3 test.
Any materialise or solve failure aborts (exit 1). `summary.json` keeps L5's schema and
adds the FD evaluations, C_L samples, run timings and `comparison_with_l5_gate`.
`--reuse` reads `runs/uq/<id>/solve.json` and `runs/uq/fd/<theta_key>/solve.json`. A record
is accepted only if it has status ok, `converged`, Route A level 1, and a case theta equal
to the study theta to 1e-12 m. Otherwise the script aborts.
**Evidence.** Reuse run on L5's gate outputs: all 64 C_D values identical to
`runs/uq/summary_l5_gate.json` (max abs diff 0.0), with the same MC and first-order numbers.
Kept as `runs/uq/summary_reuse.json` and `runs/uq/cd_histogram_reuse.png`.
**Owner.** integration

## INT-004 matplotlib: no dependency change
**Decision.** No `examples` dependency group was added. matplotlib 3.11.2 is already in
`.venv` and in `uv.lock`, as a transitive dependency of pyvista 0.49.3 and vtk 9.6.2
(`uv tree --invert --package matplotlib`). `run_uq.py` imports it lazily with the `Agg`
backend.
**Reason.** The brief says to add it only if it is missing. If pyvista ever drops it, the
fix is `uv add --group examples matplotlib==3.11.2` (architect-owned files).
**Owner.** integration

## INT-005 Stray `__tracked_surface.stl`: cause and fix
**Decision.** `tetwild_from_surface` (L3, `geomcap/discretize/volume.py`; the conductor
authorised this fix only) now calls `pytetwild.tetrahedralize` inside
`tempfile.TemporaryDirectory()` + `contextlib.chdir(tmp)`. Inputs and outputs are in-memory
arrays, so the result does not depend on the cwd.
**Evidence (cause).** Experiment: `pytetwild.tetrahedralize` on a trimesh icosphere, run
with an empty scratch directory as cwd. The directory listing was `[]` before the call and
`['__tracked_surface.stl']` after. The compiled wrapper
`.venv/Lib/site-packages/pytetwild/PyfTetWildWrapper.pyd` contains the string
`_tracked_surface.stl` (appended to an empty output prefix, giving a cwd-relative path).
The Python sources of pytetwild do not contain it.
**Evidence (fix).** `runs/logs/integration/l3_gate5_after_fix.txt`: the gate-5 tests
re-run from the repo root, followed by a scan of the repo (excluding `.venv`) for
`*tracked_surface*`.
**Caveat.** `os.chdir` is process-wide. A thread doing cwd-relative file work during the
fTetWild call would see the temporary directory. geomcap's parallelism is process-based
(L5), so this does not occur in the current code.
**Owner.** integration (L3 file)

## INT-006 Integration run outcomes
**Pipeline** (`uv run python examples/run_pipeline.py`, exit 0, 1 min 54 s,
`runs/logs/integration/run_pipeline.txt`, `runs/pipeline/manifest.json`): Route A level 1,
C_D 5.588796356613, C_L 0.009622206456188, converged true, 414 iterations, C_D change over
the last window 3.57e-8, final residuals <= 8.6e-13. Mesh counts: solid surface 888 points
and 1772 triangles; fluid tets 405625 (Gmsh route, 110469 points, 0 inverted, min scaled
Jacobian 0.176, all six patches non-empty, no untagged face); OpenFOAM 8960 cells with 0
failed checkMesh checks; body GLB 320 vertices from 160 faces, round-trip error 7.4e-9
(geometry) and 1.7e-16 (p). The pipeline C_D equals L5's nominal first-order evaluation
to every printed digit (`runs/uq/summary_l5_gate.json`, `first_order.mean`).
**UQ** (`uv run python examples/run_uq.py`, full re-run, exit 0, 20 min 33 s,
`runs/logs/integration/run_uq.txt`, `runs/uq/summary.json`, `runs/uq/cd_histogram.png`):
materialise 64/64 ok (742 s), solves 64/64 converged (435 s), first-order 7 solves (50 s),
4 workers. MC mean 5.589317 (95 % CI 5.574054 to 5.605874), std 0.064361 (CI 0.053125 to
0.073301). First-order mean 5.588796, std 0.064795 (inside the MC std CI, 0.67 % from the MC
std). Variance fractions: r 0.9917, cx 0.0083, cy 1.1e-6.
**Comparison with L5's gate run.** All 64 per-sample C_D values, and the MC and
first-order mean and std, are bit-identical to `runs/uq/summary_l5_gate.json`
(`comparison_with_l5_gate` in `runs/uq/summary.json`: max abs diff 0.0, 64/64 identical).
The 71 solves were really re-run: `solve.json` start stamps run from 2026-11-30T17:02:14Z
to 17:09:57Z, whereas L5's gate solve of 0000 started at 16:34:56Z. Same Sobol seed, same
cases, and deterministic simpleFoam on identical meshes give identical output.
**Gate 5 after the INT-005 fix** (`runs/logs/integration/l3_gate5_after_fix.txt`): 4 passed
(619 s); 0 `*tracked_surface*` files in the repo outside `.venv` before and after.
**Lint/contract.** `uv run ruff check geomcap tests tools examples` clean;
`uv run pytest tests/contract -q` 51 passed (`runs/logs/integration/contract_pytest.txt`).
**Owner.** integration
