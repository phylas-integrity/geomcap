# `geomcap.uq`

Priors, Sobol sampling, the per-realisation driver and moment estimates.

## `geomcap.uq`

Shape-parameter uncertainty.

Must never import OCP, build123d, cadquery, gmsh or foamlib, directly or at import time
(contract test enforces). Heavy work goes through Geometry methods, which import lane
modules lazily.

Source: [`geomcap/uq/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/__init__.py)

## `geomcap.uq.moments`

Monte Carlo moments and the first-order (delta-method) estimate.

FROZEN signatures:

    mc_moments(values, *, n_boot=2000, ci=0.95, seed=0) -> dict
        Keys at least "mean", "std", "mean_ci" (lo, hi), "std_ci" (lo, hi), "n".
    first_order(J, theta_bar, Sigma, steps) -> dict
        J: callable theta -> float (e.g. one solver run). Central differences with
        per-parameter `steps` (2 d extra evaluations). Keys at least "mean"
        (J(theta_bar)), "std", "grad", "var_contributions" (per parameter), "evaluations".

Added after v0.1.0 (not frozen): `second_order(fo, Sigma, *, central_moment4=None)`,
diagonal-Hessian mean and variance from a `first_order` result (decision UQ256-004).

Bootstrap (decision L5-004): nonparametric, `n_boot` resamples of size n drawn with
replacement by `numpy.random.default_rng(seed)`; the CI is the **percentile** interval
`[q_{(1-ci)/2}, q_{(1+ci)/2}]` of the resampled statistic (numpy "linear" quantiles).
`std` is the sample standard deviation with `ddof=1` both for the point estimate and
inside every resample.

First order (decision L5-005): `mean ~ J(theta_bar)`, `Var ~ g^T Sigma g` with
`g_i = (J(theta_bar + h_i e_i) - J(theta_bar - h_i e_i)) / (2 h_i)`. The per-parameter
contribution is `g_i (Sigma g)_i` (equal to `g_i^2 Sigma_ii` for a diagonal Sigma);
contributions sum to the first-order variance. The same 2d+1 evaluations also give the
diagonal second differences `H_ii`, reported as a diagnostic together with the
second-order mean `J(theta_bar) + 0.5 sum_i H_ii Sigma_ii` (exact for a separable
quadratic). They are not used for the first-order estimate.

Source: [`geomcap/uq/moments.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py)

### `mc_moments`

```python
mc_moments(values, *, n_boot: int=2000, ci: float=0.95, seed: int=0) -> dict
```

Sample mean and std (ddof=1) with nonparametric percentile-bootstrap CIs.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py#L39)

### `fd_points`

```python
fd_points(theta_bar, steps) -> np.ndarray
```

The 2d+1 evaluation points: `[theta_bar, theta_bar + h_0 e_0, theta_bar - h_0 e_0,
theta_bar + h_1 e_1, ...]`, shape `(2d+1, d)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py#L77)

### `first_order`

```python
first_order(J: Callable, theta_bar, Sigma, steps, *, map_fn: Callable[[Callable, Iterable], Iterable] | None=None, names: Sequence[str] | None=None) -> dict
```

First-order moments of `J(theta)` from 2d+1 evaluations (central differences).

`steps`: scalar or `(d,)` FD half-steps. `map_fn(J, points)` (keyword-only,
default the builtin `map`) lets the caller evaluate the 2d+1 points in parallel,
e.g. `ProcessPoolExecutor.map`. `names` labels the per-parameter outputs.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py#L92)

### `second_order`

```python
second_order(fo: dict, Sigma, *, central_moment4=None) -> dict
```

Second-order (diagonal-Hessian) moments from a `first_order` result.

Uses the gradient `g` and the diagonal second differences `H_ii` that
`first_order` already computed from its 2d+1 evaluations (no new evaluations).
`Sigma` must be diagonal (independent parameters). With `x_i = theta_i - mean_i`
independent and symmetric about 0, and the model
`J ~ J0 + sum_i g_i x_i + 0.5 sum_i H_ii x_i^2`:

* `mean = J0 + 0.5 sum_i H_ii Sigma_ii`; this needs no off-diagonal Hessian terms
  because `E[x_i x_j] = 0` for `i != j`;
* `var = sum_i g_i^2 Sigma_ii + 0.25 sum_i H_ii^2 (m4_i - Sigma_ii^2)`, with
  `m4_i = E[x_i^4]` (`central_moment4`; default the Gaussian `3 Sigma_ii^2`).
  Mixed second derivatives are not estimated, so their variance terms
  `sum_{i<j} H_ij^2 Sigma_ii Sigma_jj` are omitted.

Both are exact for a separable quadratic J (central differences of a quadratic are
exact). `mean_shift` is `mean - J0`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py#L142)

### `to_jsonable`

```python
to_jsonable(d: dict) -> dict
```

Convert numpy arrays/scalars and tuples in a result dict to plain JSON types.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/moments.py#L192)

## `geomcap.uq.priors`

Priors on a ParamSpace from explicit tolerances.

FROZEN signatures:

    class Prior(Protocol):
        space: ParamSpace
        def ppf(self, u) -> np.ndarray     # (n, d) unit cube -> (n, d) theta
        def mean(self) -> np.ndarray       # (d,)
        def cov(self) -> np.ndarray        # (d, d)

    normal(space, sigma: dict[str, float]) -> Prior
    truncated_normal(space, sigma: dict[str, float], k: float = 4.0) -> Prior
    uniform(space, tol: dict[str, float]) -> Prior            # nominal +/- tol
    default_cylinder_prior(space) -> Prior
        r ~ N(0.05, 0.0005^2), cx ~ N(0.2, 0.001^2), cy ~ N(0.2, 0.001^2), truncated 4 sigma.

All priors here are products of independent 1D marginals centred on the nominal value of
each parameter, built from explicit tolerances supplied by the caller. No tolerance
tables (ISO 2768 or other) are embedded (decision L5-002).

A tolerance of exactly 0 makes that parameter deterministic (a point mass at nominal):
its `ppf` column is the nominal value and its variance is 0.

`cov()` is the covariance of the distribution actually sampled: for the truncated
normal it uses the variance of the truncated distribution, `sigma^2 * v(k)` with
`v(k) = 1 - 2 k phi(k) / (2 Phi(k) - 1)` (decision L5-003).

Source: [`geomcap/uq/priors.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py)

### `Prior`

```python
class Prior(Protocol)
```

Interface of a prior on a parameter space.

`ppf` maps the unit cube to parameters, `mean` and `cov` give the first two moments.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L44)

#### `Prior.ppf`

```python
ppf(self, u) -> np.ndarray
```

Map points `(n, d)` of the unit cube to parameter vectors `(n, d)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L51)

#### `Prior.mean`

```python
mean(self) -> np.ndarray
```

Mean parameter vector, shape `(d,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L54)

#### `Prior.cov`

```python
cov(self) -> np.ndarray
```

Covariance matrix, shape `(d, d)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L57)

### `Marginal`

```python
class Marginal
```

One independent 1D marginal.

`kind`: `"normal"` (loc, scale), `"truncated_normal"` (loc, scale, truncated to
`loc +/- k scale`), `"uniform"` (on `[loc - scale, loc + scale]`).
`scale == 0` is a point mass at `loc`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L62)

#### `Marginal.ppf`

```python
ppf(self, u: np.ndarray) -> np.ndarray
```

Inverse CDF at `u` in [0, 1]; a zero-scale marginal returns `loc`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L90)

#### `Marginal.mean`

```python
mean(self) -> float
```

Mean of the marginal (equal to `loc`; every marginal here is symmetric).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L96)

#### `Marginal.var`

```python
var(self) -> float
```

Variance of the distribution actually sampled (truncated for `truncated_normal`).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L100)

#### `Marginal.support`

```python
support(self) -> tuple[float, float]
```

`(lo, hi)` bounds of the support; infinite for an untruncated normal.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L106)

### `IndependentPrior`

```python
class IndependentPrior
```

Product of independent marginals, one per parameter, in `space` order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L116)

#### `IndependentPrior.dim`

```python
@property
dim(self) -> int
```

Number of parameters.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L127)

#### `IndependentPrior.ppf`

```python
ppf(self, u) -> np.ndarray
```

Map points of the open unit cube `(n, d)` to theta `(n, d)` (inverse CDF).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L131)

#### `IndependentPrior.mean`

```python
mean(self) -> np.ndarray
```

Mean vector, shape `(d,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L140)

#### `IndependentPrior.var`

```python
var(self) -> np.ndarray
```

Per-parameter variances, shape `(d,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L144)

#### `IndependentPrior.std`

```python
std(self) -> np.ndarray
```

Per-parameter standard deviations, shape `(d,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L148)

#### `IndependentPrior.cov`

```python
cov(self) -> np.ndarray
```

Diagonal covariance matrix, shape `(d, d)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L152)

#### `IndependentPrior.support`

```python
support(self) -> tuple[np.ndarray, np.ndarray]
```

Lower and upper support bounds, each of shape `(d,)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L156)

#### `IndependentPrior.describe`

```python
describe(self) -> dict
```

JSON-ready description (for manifests and logs).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L161)

### `normal`

```python
normal(space: ParamSpace, sigma: Mapping[str, float]) -> IndependentPrior
```

Independent `N(nominal_i, sigma_i^2)`.

Unbounded: a sample can in principle leave the ParamSpace bounds; `sampling`
checks every realisation and raises rather than clipping.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L194)

### `truncated_normal`

```python
truncated_normal(space: ParamSpace, sigma: Mapping[str, float], k: float=4.0) -> IndependentPrior
```

Independent `N(nominal_i, sigma_i^2)` truncated to `nominal_i +/- k sigma_i`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L205)

### `uniform`

```python
uniform(space: ParamSpace, tol: Mapping[str, float]) -> IndependentPrior
```

Independent `U[nominal_i - tol_i, nominal_i + tol_i]`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L214)

### `default_cylinder_prior`

```python
default_cylinder_prior(space: ParamSpace) -> IndependentPrior
```

`r ~ N(0.05, 0.0005^2)`, `cx, cy ~ N(0.2, 0.001^2)`, each truncated at 4 sigma.

Centred on `space`'s nominal values (0.2, 0.2, 0.05 for `CylinderChannel`).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/priors.py#L226)

## `geomcap.uq.sampling`

Scrambled Sobol sampling, the realisation driver and the solve stage.

FROZEN signatures:

    SOBOL_SEED: int                     # fixed scrambling seed (L5 sets the value)
    sobol_thetas(prior, n, seed=SOBOL_SEED) -> np.ndarray     # (n, d), scipy.stats.qmc
    realisations(geometry, thetas) -> list[Geometry]          # geometry.with_theta(t)
    materialise(geometry, out_dir, *, h, level=1, steps=("step", "stl", "mesh", "case"))
        -> dict   # writes under out_dir (runs/uq/<id>/), returns paths and status
    materialise_all(geometries, root, *, workers=4, **kw) -> list[dict]
        process-level parallelism only (spawn, <= 4 workers), runs/uq/<id>/ per sample.

Import isolation: this module never imports OCP, build123d, cadquery, gmsh, foamlib,
classy_blocks or pytetwild. CAD, meshing and OpenFOAM are reached only through the
`Geometry` methods (`to_step`, `to_stl`, `volume_mesh`, `to_openfoam`) and through
`geomcap.discretize` functions imported lazily **inside** the step/worker functions
(`volume.mesh_quality`, `openfoam.mesh_case`, `openfoam.run_case`).

Parallelism (verifier N5.4): the requested `workers` must not exceed `MAX_WORKERS`
(`ValueError`) and is then clamped to `geomcap.parallel.max_workers()`, i.e. the
`GEOMCAP_MAX_WORKERS` budget (default 4) divided over pytest-xdist workers. The
effective count is recorded in the summaries. `isolate=True` runs every job in its own
spawn process even when the effective count is 1 (crash isolation, L5-010).

Failure handling: every step of every realisation is wrapped; a failure is recorded with
its exception and traceback in `<id>/manifest.json` (written as `"running"` before any
work, so a hard crash is visible too), in `<root>/failures.json` (this run) and appended
to `<root>/failures.jsonl` (history). Nothing is dropped: `materialise_all` returns one
record per input, in input order, and a worker-process crash becomes a failed record.

Source: [`geomcap/uq/sampling.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py)

### `MaterialiseError`

```python
class MaterialiseError(RuntimeError)
```

A step produced output that fails its own check.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L78)

### `sobol_thetas`

```python
sobol_thetas(prior, n: int, seed: int=SOBOL_SEED) -> np.ndarray
```

`n` scrambled-Sobol points mapped through `prior.ppf`; shape `(n, d)`.

`scipy.stats.qmc.Sobol(d, scramble=True, seed=seed)`; for `n` a power of two the
first `n` points are drawn with `random_base2` (balanced). Other `n` use
`random(n)` (scipy warns that balance properties are lost).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L83)

### `realisations`

```python
realisations(geometry, thetas) -> list
```

`[geometry.with_theta(t) for t in thetas]`; raises if any theta is out of bounds.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L100)

### `materialise`

```python
materialise(geometry, out_dir, *, h: float, level: int=1, steps: Sequence[str]=DEFAULT_STEPS, stl_deflection: float | None=None, route: str='A', sample_id: str | None=None, meta: dict | None=None) -> dict
```

Materialise one realisation under `out_dir`; returns (and writes) its manifest.

Steps (each independent; all requested steps run even if one fails, so the manifest
shows every problem at once):

* `"step"`: `solid.step` and, for a fluid-domain shape, `fluid.step`.
* `"stl"`: `solid.stl` with linear deflection `stl_deflection` (default `h/10`).
* `"mesh"`: tet volume mesh of `geometry.volume_domain` at size `h` ->
  `<domain>.msh`; fails on untagged faces, empty patches, inverted cells.
* `"case"`: `geometry.to_openfoam(out_dir/"case", level=level, route=route)`.
* `"foam_mesh"` (optional, needs a runner): `openfoam.mesh_case` must be clean.

Never raises for a step failure; `manifest["status"]` is `"ok"` iff every step is.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L227)

### `materialise_all`

```python
materialise_all(geometries, root, *, workers: int=4, ids: Sequence[str] | None=None, isolate: bool=False, **kw) -> list[dict]
```

Materialise every geometry under `root/<id>/` (default ids `0000`, `0001`, ...).

`kw` goes to `materialise` (`h` required). `workers <= 4`; `1` runs serially
in-process, otherwise a `ProcessPoolExecutor` with the spawn context (callers must
guard their entry point with `if __name__ == "__main__"`). Writes
`root/materialise_summary.json` and `root/materialise_failures.json` and appends
failures to `root/failures.jsonl`. Returns one manifest per geometry, input order.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L376)

### `solve`

```python
solve(case_dir, *, sample_id: str | None=None, out_path=None) -> dict
```

`openfoam.run_case(case_dir)` with the result written to `<case_dir>/../solve.json`.

`status` is `"ok"` iff the run converged and `C_D` is finite. Never raises for a
solver failure; the exception is recorded instead.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L413)

### `solve_all`

```python
solve_all(root, ids: Sequence[str], *, workers: int=4, isolate: bool=False) -> list[dict]
```

Solve `root/<id>/case` for every id. Writes `root/solve_summary.json`,
`root/solve_failures.json` and appends failures to `root/failures.jsonl`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L451)

### `SolverObjective`

```python
class SolverObjective
```

`theta -> C_D` by writing and solving a Route A case under
`root/<label or theta_key>/` (picklable, for `first_order(..., map_fn=pool.map)`).

Raises if the case cannot be written or the solve does not converge: a first-order
estimate must never be built on a failed evaluation.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L473)

#### `SolverObjective.__call__`

```python
__call__(self, theta) -> float
```

*No docstring.*

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L486)

### `default_study`

```python
default_study(n: int=UQ_N, seed: int=SOBOL_SEED, geometry=None)
```

`(prior, thetas, geometries)` for the demonstration study on `CylinderChannel`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L500)

### `uq_root`

```python
uq_root() -> Path
```

`runs/uq/` (created). Used by `examples/run_uq.py`; the L5 gate tests use their
own directories under `runs/test/l5/` instead (verifier F4.3).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/uq/sampling.py#L511)
