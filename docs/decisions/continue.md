# Continuation decisions (post-Phase-1 hardening)

Continuation pass, starting from HEAD `78539de` (pre-release development commit, not in public history). Entries are numbered C-001, C-002, ...
in the format of `DECISIONS.md`; the conductor merges them. Every change makes a test
stricter or more robust; no tolerance was changed and no gate assertion was removed
(spec Part A §2 rule 1).

## C-001 L3.3 asserts monotone convergence (verifier F4.1)
**Decision.** `tests/l3_mesh/test_l3_gate.py::test_gate3_volume_converges_to_brep` now also
asserts that the relative mesh-volume error strictly decreases at every refinement step
(`errs[i+1] < errs[i]` for all i) and that the sequence has at least 2 levels. The
existing finest-level assertion (`errs[-1] < 1e-3`) is kept. The flag is logged as
`monotone_decreasing` in `runs/logs/l3/test_gate3_*.json` and is part of `pass`.
**Reason.** The spec gate says "converges", not only "finest below 1e-3".
**Evidence.** Sequences already on disk were strictly decreasing before the change: solid
4.76e-3 → 1.23e-3 → 3.19e-4 → 7.78e-5; fluid 8.76e-4 → 1.12e-4 → 4.18e-5
(`runs/logs/l3/test_gate3_*.json`, both sources). Rerun: `runs/logs/continue/pytest_full.txt`.
**Owner.** continue

## C-002 No PENDING-DEPENDENCY skips for L1 (verifier F4.2)
**Decision.** L1 is implemented, so the skip paths are removed outright instead of being
narrowed to `NotImplementedError`. Any exception from L1, including `NotImplementedError`,
now fails the test.
- `tests/l3_mesh/conftest.py`: `l1_status()` deleted; `get_domain("geometry", ...)` no longer
  probes L1 or calls `pytest.skip`; L1 errors propagate from `cached_step` / `brep` /
  `surface_mesh` / `volume_mesh` into the test. `l1_status` removed from the `l3` helper
  fixture (no test used it).
- `tests/l2_diff/test_gate_l1_crosscheck.py`: `_brep_or_skip` deleted; the gate calls
  `g.brep()` directly.
**Reason.** Narrowing to `NotImplementedError` would still let a regression that
re-introduces a stub show up as a skip. With L1 complete, a skip here can only hide a
regression, and rule 6 says a skip is not a pass.
**Evidence.** `grep -rn "PENDING" tests` is empty; no skip appears in either suite log.
**Owner.** continue

## C-003 L5 gates are independent and never write `runs/uq/` (verifier F4.3)
**Decision.** Each L5 gate has its own working directory under `runs/test/l5/`
(`tests/l5_uq/conftest.py::gate_root`, fixture `l5_gate_root`):
- gate 2 (`test_gate_materialise.py`) materialises into `runs/test/l5/materialise/`;
- gate 3 (`test_gate_solve.py`) writes all 64 Route A cases afresh into
  `runs/test/l5/solve/` (`steps=("case",)`), solves them there, runs the 7 FD solves in
  `runs/test/l5/solve/fd/`, and writes its `summary.json` there.
The gates no longer share files, so pytest-xdist can run them in any order or at the same
time. `runs/uq/` (including `summary.json` from `examples/run_uq.py`) is never touched by
tests. Gate 3 additionally asserts that writing the 64 cases succeeded before solving
(previously a missing case only surfaced as a failed solve). The gate assertions
themselves (64 records, 0 failures; no failed solve; FO std inside the CI or within 25 %)
are unchanged. `examples/run_uq.py` compares against `runs/test/l5/solve/summary.json`,
falling back to the legacy `runs/uq/summary_l5_gate.json`.
**Reason.** `write_case` deletes existing case directories, so a shared root could race.
Separate directories remove the dependency instead of serialising it (an xdist group would
also need `--dist loadgroup`, which CI's `-n 2` does not pass).
**Cost.** Gate 3 now always rewrites its 64 cases (blockMesh dictionaries only; seconds).
**Evidence.** `runs/logs/continue/pytest_full.txt`; `runs/test/l5/{materialise,solve}/`.
**Owner.** continue

## C-004 OpenFOAM image pinned by digest (verifier N5.3)
**Decision.** `geomcap/discretize/foam_runner.py`: `DEFAULT_IMAGE` is now
`opencfd/openfoam-default:2512@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319`
(`DEFAULT_IMAGE_TAG` + `DEFAULT_IMAGE_DIGEST`). Docker resolves the digest; the tag stays
in the reference so logs and `repr(runner)` remain readable. The probe now
(a) rejects the backend if the local image's RepoDigests do not contain the pinned digest,
and (b) rejects an existing container whose image id differs from the pinned image's id,
with the reason in `probe_log()` (fix: `docker rm -f geomcap-foam`; it is recreated from the
pinned reference). `DockerRunner` gains `image_id`. Still never pulls.
`GEOMCAP_FOAM_IMAGE` can still override the reference. The example scripts print
`DEFAULT_IMAGE` in their "no runner" message.
**Evidence.** Live probe on this machine: runner accepted, image id
`sha256:f5080db3...c45b`, container `geomcap-foam` matches, `$WM_PROJECT_VERSION` = v2512.
Probe logic is tested without Docker in `tests/l4_openfoam/test_runner_pin.py` (pinned
digest accepted; other digest rejected; container from another image rejected; container
created from the pinned reference; `GEOMCAP_FOAM_BACKEND=none` never calls docker). All
openfoam tests pass in `runs/logs/continue/pytest_full.txt`.
**Owner.** continue

## C-005 matplotlib pinned in dependency group `examples` (deviation 11)
**Decision.** `pyproject.toml` gains `[dependency-groups] examples = ["matplotlib==3.11.2"]`,
the version already in `uv.lock`. `uv lock` added only the group metadata to `uv.lock`
(no package version changed; still 122 packages); `uv lock --check` passes. Install with
`uv sync --group examples`. CI's `uv sync --locked` installs the default `dev` group only;
matplotlib remains present there transitively through pyvista/vtk.
**Owner.** continue

## C-006 Combined parallelism capped by `GEOMCAP_MAX_WORKERS` (verifier N5.4)
**Decision.** New stdlib-only module `geomcap/parallel.py`:
- `total_budget()`: `GEOMCAP_MAX_WORKERS` (default 4), clamped to `HARD_CAP = 4`; values
  < 1 or non-integers raise `ValueError`.
- `max_workers()`: the budget divided over pytest-xdist workers
  (`PYTEST_XDIST_WORKER_COUNT`), at least 1. `pytest -n 3` → 1 heavy worker per xdist
  worker (3 in total); `-n 2` → 2 each (4); no xdist → 4.
Consumers: `geomcap.uq.sampling._check_workers` (still raises above 4, then clamps to
`max_workers()`; the effective count is written to the summaries), the L4 gate tests
(`ThreadPoolExecutor` sizes, previously hard-coded 3 and 4), the L5 gate 3 FD process
pool, and `examples/run_uq.py`. `materialise_all` / `solve_all` / `_parallel_map` gain
keyword `isolate=False`; L5 gate 2 passes `isolate=True` so each realisation still runs in
its own spawn process when only 1 worker is allowed (crash isolation, L5-010).
`geomcap.parallel` is added to the runtime import-isolation probe. Unit tests:
`tests/test_parallel.py`.
**Reason.** Part B §6 caps the machine at 4 workers; per-call caps of 4 multiplied by
`pytest -n 3` could reach 12.
**Trade-off.** Under `-n 3` the long L5/L4 gates run with 1 worker each, so the suite is
slower; raise throughput explicitly with e.g. `GEOMCAP_MAX_WORKERS=4` and fewer xdist
workers. Not covered: pytetwild's own 2 threads per call and OpenFOAM inside the
container are single jobs, counted as one worker each.
**Owner.** continue

## C-007 CI readiness without Docker / OpenFOAM
**Decision / check.** Simulated a CI machine on this host: Docker and WSL directories
removed from `PATH`, `GEOMCAP_FOAM_BACKEND=none` (already honoured by `get_runner()`), and
`GEOMCAP_RUNS_DIR` pointed at a new empty directory so no file from an earlier run under
`runs/` is available (as in a fresh clone). Ran `uv run pytest -m "not openfoam" -n 2 -rA`,
then `uv run pytest -m openfoam -n 2 -rs` to show the solver tests skip cleanly with the
reason. Script: `runs/logs/continue/run_nofoam.sh`; output
`runs/logs/continue/pytest_nofoam.txt`.
Static review for Linux breakers in the non-openfoam suite: no `.exe` names, no hard-coded
separators or drive letters, subprocesses use `sys.executable`; the only Windows-specific
call is `subprocess.CREATE_NO_WINDOW`, read with `getattr(..., 0)`. The `wsl` probe
decodes UTF-16 output but is reached only when a `wsl` executable exists.
**Not verified (no Linux machine here).** On ubuntu-latest the gmsh and cadquery-ocp
wheels load system X11/OpenGL libraries (e.g. `libGLU.so.1`, `libXcursor`, `libXft`,
`libXinerama`, `libGL`). If the runner image lacks them, `ci.yml` (publisher-owned) needs
an apt step such as
`sudo apt-get install -y libglu1-mesa libxcursor1 libxft2 libxinerama1 libgl1`.
`foam_runner.case_id` lower-cases the path before hashing (Windows semantics); harmless on
Linux, only theoretically colliding for paths differing solely in case.
**Owner.** continue

## C-008 Docstring references to the removed `docs/SPEC.md` (conductor request)
**Decision.** `tests/l3_mesh/test_l3_gate.py` line 1 now cites `docs/validation.md` §5.3
instead of `docs/SPEC.md` §5 L3. The new `geomcap/parallel.py` cites
`docs/validation.md` §3.4 (parallelism) for the 4-worker cap. A grep of `geomcap/`,
`tests/` and `examples/` finds no other reference to `docs/SPEC.md` or
`docs/LANE_RULES.md`. Docstrings/comments only; no behaviour change.
**Owner.** continue
