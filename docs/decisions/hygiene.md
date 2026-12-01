# Repository hygiene and infrastructure (0.2.0 cycle)

Decisions about lint, formatting, CI and packaging infrastructure. Numerical gates are
not affected by anything here.

## H-001 Lint `scripts/` in CI; per-file E501 ignores for two text templates

**Decision.** CI's ruff step now covers `scripts/` as well as `geomcap tests tools
examples`. The 41 findings in `scripts/visuals2d/` and `scripts/visuals3d/` were fixed in
code (import sorting, unused imports and one unused variable removed, `zip(...,
strict=True)` where both sides have the same length by construction, long lines wrapped),
except E501 in `scripts/visuals2d/make_snippet.py` and `make_pipeline_svg.py`, which is
ignored per file.

**Reason.** Those two files are Markdown and SVG templates. Their long lines are the
generated files' lines; wrapping the string literals would change the README snippet and
`pipeline.svg`.

**Evidence.** After the change, `scripts/visuals2d/make_all.py` regenerated every 2D
visual and `git status` showed no change to any of `docs/assets/img/pipeline.svg`,
`anim_shape_sweep.gif`, `anim_uq_samples.gif` or the seven `fig_*.png` (byte-identical),
and `runs/visuals/README_2d_snippet.md` compared equal (`cmp`) to the copy written by the
original build. The `scripts/visuals3d/` changes are import order, removed unused imports,
line wraps and `strict=True` on two zips of equal length; the 3D renders were not
regenerated.

**Owner.** hygiene.

## H-002 ruff-format is a manual pre-commit stage; no repository-wide reformat now

**Decision.** `.pre-commit-config.yaml` runs `ruff-check`, end-of-file, trailing
whitespace, check-yaml and a 5 MB added-file limit on every commit. `ruff-format` is
declared with `stages: [manual]`, and the codebase has not been reformatted.

**Reason.** `ruff format --check` would reformat 84 of 110 Python files. Two study branches
were adding code at the same time, so a repository-wide reformat would have turned their
rebases into conflicts on unrelated lines, for no behaviour change. A reformat can be done
as a separate "style: ruff format" commit once no other branch is open, after which the
hook can move to the default stage.

**Evidence.** `uv run ruff format --check geomcap tests tools examples scripts`: "84 files
would be reformatted, 26 files already formatted" (ruff 0.17.6).

**Owner.** hygiene.

## H-003 pytest-xdist distributes by file (`--dist loadfile`)

**Decision.** `--dist loadfile` is added to pytest's default options, so under `pytest -n`
all tests of one file run in the same worker. No test, assertion or tolerance changed.

**Reason.** Three tests in `tests/l4_openfoam/test_gate_openfoam.py`
(`test_route_a_finest_cd_cl`, `test_route_a_monotone_convergence`,
`test_force_coeffs_definition_matches_raw_forces`) share the module fixture
`route_a_levels`, which solves the fixed directories `runs/test/l4/gate/routeA_L{0,1,2}`.
With the default `load` distribution they can land on different workers; each worker then
builds its own fixture and both solve the same directories at once. The Docker runner maps
one host directory to one container directory and starts every run with `rm -rf` of it, so
the two runs can destroy each other's case.

**Evidence.**

- Runs 46566099085 and 46567720615 of `.github/workflows/openfoam.yml` (ubuntu-latest,
  `-n 2`) failed both route A gates: level 2 stopped after 387 iterations (initial residuals
  Ux 3.27e-6, Uy 3.11e-6, p 2.09e-6, not converged), `log.simpleFoam` ends inside iteration
  387, and `log.Allsolve` holds only the runner's placeholder "no log produced; exit 3".
  `test_force_coeffs_definition_matches_raw_forces`, on the same fixture, passed.
- A first fix marked the three tests `xdist_group` and used `--dist loadgroup`. Run
  46685651168 failed the same way (level 2 stopped after 494 iterations), with the two
  failing tests reported from different workers (gw0 and gw1). A five-test toy file showed
  why: with pytest 9.2.0 and pytest-xdist 3.8.0, `--dist loadgroup` ignored the
  `xdist_group` marks and split the group over both workers (node ids carried no `@group`
  suffix); with pytest 8.4.2 the same command kept the group in one worker. `--dist loadfile`
  kept each toy file in one worker with pytest 9.2.0.
- The fix is confirmed when the openfoam workflow passes with it (run id in the PR).

**Hypotheses, untested.** Which step of the two concurrent runs removes the other's files
(the `rm -rf` in `copy_in`, the final `cleanup`, or `docker cp` overwriting the directory)
was not isolated. The local 0.1.0 run with `-n 3` passed (REPORT §6), presumably because
those tests happened to share a worker.

**Owner.** hygiene.

## H-004 pytetwild fallback boundary: cause located, gate unchanged

**Decision.** The L3 gate-5 limitation (`output_boundary_watertight: false`) is documented
in README (Limitations) and REPORT §6b. Gate 5 and `volume_mesh` are not changed.
`scripts/checks/tetwild_boundary.py` is kept so the check can be repeated.

**Reason.** The question was whether the non-watertight boundary comes from pytetwild's
output or from the boundary-extraction tolerance. The extraction
(`mesh_util.tet_boundary_faces`) is exact, by vertex index, with no tolerance; the evidence
places the defect in the tet mesh.

**Evidence.** `runs/checks/tetwild_boundary.json` (re-mesh of
`runs/test/l3/fixtures/punched_cylinder_geometry.step`, h = 2.5 mm): 53437 tets, 11567
points, 9666 boundary triangles; 0 open edges; 4 non-manifold edges, each in 4 boundary
triangles, at z = 0.009697 to 0.01001 m and 0.0397 to 0.0461 m from the axis; distinct
points 11567 at merge tolerances 0, 1e-12, 1e-9 and 1e-7 m; 0 unreferenced points; 1
face-connected tet component. check_surface: trimesh `is_watertight` false, manifold3d
`NoError` (genus 0). The original gate log has 54529 tets, so fTetWild's output differs
between runs; the non-manifold edges were measured on the re-mesh only.

**Hypotheses, untested.** That the pinched edges come from fTetWild's envelope around the
open rim of the removed front face, where the input has 126 boundary edges.

**Owner.** hygiene.
