# Contributing to geomcap

Thanks for your interest. geomcap is small and validation-driven: every numerical claim is
pinned by a test with a stated tolerance, and the rules below exist to keep it that way.
Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

geomcap uses [uv](https://docs.astral.sh/uv/) with a committed lockfile and Python 3.12.

```bash
git clone https://github.com/phylas-integrity/geomcap
cd geomcap
uv sync --locked            # creates .venv (Python 3.12) with the dev group: pytest, pytest-xdist, pytest-cov, ruff
uv sync --locked --group examples   # optional: adds matplotlib for examples/run_uq.py
uv run pytest tests/contract -q
```

Optional git hooks (ruff check, end-of-file and trailing-whitespace fixes, YAML check, a
5 MB limit on added files) are configured in `.pre-commit-config.yaml`:

```bash
uvx pre-commit install             # once per clone
uvx pre-commit run --all-files     # run every hook by hand
```

`ruff format` is not applied to the codebase yet, so its hook only runs on request:
`uvx pre-commit run ruff-format --hook-stage manual --files <paths>`
([`docs/decisions/hygiene.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/hygiene.md), H-002).

`uv sync --locked` fails if `pyproject.toml` and `uv.lock` disagree; that is deliberate.
Every dependency is pinned with `==`. If you need a new dependency or a version change:

1. edit `pyproject.toml`, run `uv lock`, and check `uv lock --check`;
2. regenerate the licence table with `uv run python tools/gen_licenses.py` and review any new
   VERIFY rows in `LICENSES.md`;
3. record the reason in the pull request and in `CHANGELOG.md`.

geomcap is developed and tested on Linux and natively on Windows (no WSL needed for the
Python parts). On Windows, multiprocessing uses spawn, so every script that starts workers
must guard its entry point with `if __name__ == "__main__":`.

## Running the tests

| Command | What it runs |
|---|---|
| `uv run pytest -m "not openfoam" -n 2` | everything that does not need a solver (this is what CI runs) |
| `uv run pytest tests/contract -q` | the frozen contract: protocol conformance, pack/unpack, import isolation |
| `uv run pytest -m "not openfoam and not slow"` | a quicker local loop |
| `uv run pytest -rA` | the full suite, including `openfoam` tests (see below) |

CI measures line coverage of the `geomcap` package with pytest-cov and shows the total and a
per-file table in each run's job summary (no external coverage service). Locally:
`uv run pytest -m "not openfoam" -n 2 --cov --cov-report=term`. Code that runs in child
processes (the Gmsh worker, UQ realisation workers) is not measured.

Markers (registered in `pyproject.toml`, `--strict-markers` is on):

- **`openfoam`**: needs a working OpenFOAM backend. These tests are *not* deselected by
  default. When no backend is found they are reported as **SKIPPED** with the reason, never
  as passed.
- **`slow`**: long-running (minutes), e.g. the 64-realisation UQ gates.

Generated files go under `runs/` (git-ignored). Set `GEOMCAP_RUNS_DIR` to put them elsewhere.
Acceptance tests write their measured values to `runs/logs/<area>/<test>.json`.

### OpenFOAM tests with Docker

1. Install Docker (Docker Desktop on Windows or macOS, Docker Engine on Linux) and start it.
2. Pull the image once. geomcap never pulls images itself:

   ```bash
   docker pull opencfd/openfoam-default:2512
   ```

3. Run the solver tests:

   ```bash
   uv run pytest -m openfoam -rA
   ```

The runner creates and reuses one long-lived container named `geomcap-foam` and copies case
directories in and out with `docker cp` (no bind mounts). Force or disable a backend with
`GEOMCAP_FOAM_BACKEND=docker|wsl|none`; override the image or container name with
`GEOMCAP_FOAM_IMAGE` and `GEOMCAP_FOAM_CONTAINER`. Details: `docs/openfoam-backend.md`.

Notes:

- CI runs the solver suite in `.github/workflows/openfoam.yml` (weekly, on demand with
  `gh workflow run openfoam.yml`, and on pull requests that change the OpenFOAM runner or
  that workflow) on ubuntu-latest with the image pulled by digest. A missing runner fails
  that job instead of skipping the tests.
- The full solver suite took about 27 minutes on an 8-core machine; the two UQ gates
  dominate (64 meshes and 71 solves).
- Each UQ gate works in its own directory under `runs/test/l5/`, so the gates can run in
  any order under `pytest -n`. Tests never write `runs/uq/`.
- Heavy parallelism (UQ processes, OpenFOAM solves) is capped by `GEOMCAP_MAX_WORKERS`
  (default and hard cap 4) and divided across pytest-xdist workers (`geomcap.parallel`).

## Operating rules

These rules are not negotiable. A PR that breaks one will not be merged.

1. **Never weaken a gate.** Do not loosen a tolerance, delete, skip, xfail or mock an
   acceptance test to make it pass. If a test fails, find the cause. If you believe a
   tolerance is genuinely wrong, leave the test failing and make the case with numbers in
   the PR. The gates and their tolerances are listed in
   `docs/validation.md`.
2. **Record decisions.** Every judgement call or deviation from `docs/validation.md` or
   `docs/CONTRACT.md` is written down in the pull request description (the decision, the
   reason, the evidence as paths and numbers) and, if it changes behaviour, in
   `CHANGELOG.md`. Earlier decision records are in the git history at tag `v0.2.0`.
3. **No unchecked explanations.** Do not state a mechanism you have not tested against data.
   Unverified ideas go under a heading "Hypotheses, untested".
4. **Absolute magnitudes.** Report absolute values next to any ratio or percentage.
5. **Determinism.** Fixed seeds everywhere (the Sobol seed is 1729, bootstrap seed 0), no
   network access at test time, Gmsh with one thread.
6. **Lint.** `uv run ruff check geomcap tests tools examples scripts` must be clean.
7. **Line endings.** LF for every text file, including every OpenFOAM dictionary
   (`.gitattributes` enforces it). Write files with `newline="\n"`.

## Module boundaries

The boundaries are part of the licence story (see `NOTICE`) and of the design. They are
enforced by `tests/contract/test_import_isolation.py`; do not weaken that test either.

| Rule | Why |
|---|---|
| Only `geomcap/discretize/gmsh_worker.py` imports `gmsh`, and it runs as a separate process (`python -m geomcap.discretize.gmsh_worker`) that exchanges files | Gmsh is GPL; the mesher stays swappable |
| Only `geomcap/discretize/openfoam.py` and `geomcap/discretize/foam_*.py` import `foamlib` or `classy_blocks` | foamlib is GPL-3.0-only |
| OpenFOAM is never a Python dependency; it runs in Docker or an external install through the runner interface | OpenFOAM is GPL |
| `geomcap/diff/` imports only JAX, NumPy, the standard library and `geomcap.diff` | the differentiable layer must stay pure and importable without CAD back-ends |
| `geomcap/uq/` never imports OCP, build123d, cadquery, gmsh, foamlib, classy_blocks or pytetwild at module level | UQ stays independent of any back-end |
| `geomcap/bridges/` imports no solver, CAD or meshing back-end | it is the array contract for external solvers |
| `import geomcap` does not import OCP, build123d, cadquery, gmsh or foamlib | heavy back-ends are imported lazily inside functions |

The public interfaces in `docs/CONTRACT.md` §5 are frozen for 0.x: you may add functions and
keyword-only options with defaults, but not rename, remove or reorder positional arguments or
change return types without a decision entry and a changelog note.

## Pull requests

- Keep PRs focused. Fill in the PR template checklist.
- Add tests with the change. New acceptance-style tests write their measured values to
  `runs/logs/...` and assert the tolerance stated in the docs.
- Add an entry under "Unreleased" in `CHANGELOG.md` for user-visible changes.
- Do not use em-dashes in prose (house style).

## Releasing

Releases are cut by the maintainer.

1. Set `version` in `pyproject.toml` and `CITATION.cff`, move the "Unreleased" entries in
   `CHANGELOG.md` under the new version, and land that on `main`.
2. Create an annotated tag `vX.Y.Z` on that commit and publish a GitHub release for it.
3. `.github/workflows/release.yml` then builds the sdist and wheel with `uv build`, checks
   that the tag equals `v` + the `pyproject.toml` version, runs `twine check --strict`, and
   uploads the files as a workflow artifact. If publishing is enabled (below), a second job
   uploads them to PyPI with trusted publishing; otherwise the job summary says the upload
   was skipped. Running the workflow by hand (`gh workflow run release.yml`) only builds and
   checks.

One-time setup for PyPI (trusted publishing, no API token stored anywhere):

1. On PyPI, under *Your account → Publishing*, add a **pending publisher** (the project does
   not exist on PyPI yet): project name `geomcap`, owner `phylas-integrity`, repository
   `geomcap`, workflow `release.yml`, environment `pypi`.
2. On GitHub, under *Settings → Environments*, create an environment named `pypi`
   (optionally restricted to tags `v*` and with required reviewers).
3. Under *Settings → Secrets and variables → Actions → Variables*, add the repository
   variable `PYPI_PUBLISH` with the value `true`.

After the first upload the pending publisher becomes a normal trusted publisher for the
project.

Zenodo: `.zenodo.json` holds the archive metadata. Enable the repository once in Zenodo's
GitHub integration; every later GitHub release is then archived with a DOI. Zenodo reads
`.zenodo.json` in preference to `CITATION.cff`, so keep the two consistent.

## Licence

geomcap is licensed under Apache-2.0 (`LICENSE`, `NOTICE`). By contributing you agree that
your contribution is licensed the same way. Do not copy or paraphrase code from GPL projects.
