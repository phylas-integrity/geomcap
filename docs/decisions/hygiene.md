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

## H-003 Tests sharing the route A fixture run in one xdist worker

**Decision.** The three tests that use the module fixture `route_a_levels`
(`test_route_a_finest_cd_cl`, `test_route_a_monotone_convergence`,
`test_force_coeffs_definition_matches_raw_forces`) are marked
`xdist_group("l4_route_a_levels")`, and `--dist loadgroup` is added to pytest's default
options. No tolerance or assertion changed.

**Reason.** Under `pytest -n`, the default `load` distribution may place these tests on
different workers. Each worker then builds its own module fixture, and both solve the same
fixed directories `runs/test/l4/gate/routeA_L{0,1,2}` at the same time; the Docker runner maps
a host directory to one container directory and `copy_in` starts with `rm -rf` of it, so one
run can delete the other's case while it solves.

**Evidence.** The first two runs of `.github/workflows/openfoam.yml` (ubuntu-latest, `-n 2`,
runs 46566099085 and 46567720615) failed both route A gates with identical numbers: level 2
stopped after 387 iterations (initial residuals Ux 3.27e-6, Uy 3.11e-6, p 2.09e-6, not
converged); `log.simpleFoam` ends in the middle of iteration 387; `log.Allsolve` holds only
the runner's placeholder "no log produced; exit 3" (exit 3 is the solve script's "cannot
determine latest time" branch); and `test_force_coeffs_definition_matches_raw_forces`, which
uses the same fixture, passed in the same run. The local 0.1.0 run with `-n 3` passed
(REPORT §6), which is consistent with those tests having shared a worker there. The fix is
confirmed when the openfoam workflow passes with it (see the PR for the run id).

**Owner.** hygiene.
