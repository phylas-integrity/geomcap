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
