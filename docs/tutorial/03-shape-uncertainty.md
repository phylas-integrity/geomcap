# 3. Shape uncertainty without a solver

Manufacturing tolerances make the real cylinder differ from the nominal one. geomcap turns
tolerances into a prior on `theta`, samples it with scrambled Sobol points, and summarises
the spread of any output `J(theta)` two ways: Monte Carlo with bootstrap intervals, and the
first-order (delta-method) estimate from `2 d + 1` evaluations.

To keep this tutorial solver-free the output is the solid area measured on a grid, which has
a known answer: with independent parameters `Var J ~ (2 pi r)^2 sigma_r^2` to first order.
The real study, with a C_D from 64 OpenFOAM solves, is on the
[UQ study page](../studies/uq-256.md).

```python
import jax
import jax.numpy as jnp
import numpy as np

import geomcap
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel
from geomcap.uq import moments, priors, sampling

geo = CylinderChannel()
prior = priors.default_cylinder_prior(geo.space)
print("prior std (cx, cy, r):", prior.std())

thetas = sampling.sobol_thetas(prior, 64)  # scrambled Sobol, fixed seed
print("samples:", thetas.shape, " mean:", thetas.mean(axis=0))
```

Output:

```text
prior std (cx, cy, r): [0.00099946 0.00099946 0.00049973]
samples: (64, 3)  mean: [0.1999957  0.20000581 0.05000091]
```

The prior is truncated at four standard deviations, so every sample is a valid geometry and
the standard deviation of the distribution actually sampled is slightly below the nominal
0.001 m and 0.0005 m.
Now the output. The area is evaluated for all 64 samples in one `vmap`.

```python
h = 0.41 / 164
x = (jnp.arange(880) + 0.5) * h
y = (jnp.arange(164) + 0.5) * h
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)
eps = default_eps(h)


def area(t):
    return jnp.sum(cfdlab.mask(grid, t, eps)) * h * h


areas = np.asarray(jax.jit(jax.vmap(area))(jnp.asarray(thetas)))
mc = moments.mc_moments(areas, n_boot=2000, seed=0)
print(f"Monte Carlo (64 samples): mean = {mc['mean']:.6e}  std = {mc['std']:.4e}")
print(f"  95 % bootstrap CI of std: [{mc['std_ci'][0]:.4e}, {mc['std_ci'][1]:.4e}]")
```

Output:

```text
Monte Carlo (64 samples): mean = 7.891366e-03  std = 1.5594e-04
  95 % bootstrap CI of std: [1.2842e-04, 1.7747e-04]
```

The first-order estimate needs only `2 * 3 + 1 = 7` evaluations: central differences around the
nominal `theta` give the gradient, and `Sigma` is the prior covariance.

```python
steps = 1e-4  # finite-difference half-step in metres
fo = moments.first_order(lambda t: float(area(jnp.asarray(t))), prior.mean(), prior.cov(),
                         steps, names=list(geo.space.names))
print(f"First order ({fo['n_evaluations']} evaluations): mean = {fo['mean']:.6e}  "
      f"std = {fo['std']:.4e}")
for name, frac in zip(fo["names"], fo["var_fractions"], strict=True):
    print(f"  variance share of {name}: {frac:.6f}")

analytic = 2 * np.pi * 0.05 * 0.0005  # (2 pi r) * sigma_r
print(f"Analytic first-order std 2 pi r sigma_r = {analytic:.4e}")
assert abs(fo["std"] - analytic) / analytic < 0.01
assert mc["std_ci"][0] < analytic < mc["std_ci"][1]
assert fo["var_fractions"][2] > 0.999
```

Output:

```text
First order (7 evaluations): mean = 7.890317e-03  std = 1.5700e-04
  variance share of cx: 0.000000
  variance share of cy: 0.000000
  variance share of r: 1.000000
Analytic first-order std 2 pi r sigma_r = 1.5708e-04
```

All of the variance comes from the radius: the area of a circle does not depend on where it
sits. A solver-based output such as the drag coefficient does depend on the centre, and the
[UQ study](../studies/uq-256.md) reports how much. The Monte Carlo interval contains the
analytic value, which is the same kind of agreement the full study shows between its two
estimators.
