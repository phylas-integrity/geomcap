# 1. From parameters to a mask

A geometry in geomcap is a short vector of parameters. The DFG 2D-1 benchmark has three:
the cylinder centre `(cx, cy)` and the radius `r`, all in metres.

```python
import jax.numpy as jnp
import numpy as np

import geomcap  # importing the package turns on jax_enable_x64
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()  # nominal theta
print(geo.space.names, geo.space.units, np.asarray(geo.theta))
```

Output:

```text
('cx', 'cy', 'r') ('m', 'm', 'm') [0.2  0.2  0.05]
```

The signed distance function `phi(x, theta)` is negative inside the solid, zero on its
boundary and positive in the fluid. For a circle it is `|x - c| - r`, exact to round-off, and
its gradient has unit length everywhere away from the centre (the eikonal property, see
[the theory book](https://phylas-integrity.github.io/geomcap/theory/p2_sdf/01_eikonal.html)).

```python
phi = geo.sdf()
pts = jnp.array([[0.2, 0.2], [0.25, 0.2], [0.3, 0.2], [0.2, 0.31]])
print(np.asarray(phi(pts, geo.theta)))
assert np.allclose(phi(pts, geo.theta), [-0.05, 0.0, 0.05, 0.06], atol=1e-14)
```

Output:

```text
[-5.00000000e-02 -1.38777878e-17  5.00000000e-02  6.00000000e-02]
```

A solver on a fixed grid needs a smooth stand-in for "inside the solid". geomcap uses
`chi = (1 - tanh(phi / eps)) / 2` with `eps = 1.5 h` for grid spacing `h`. It is 1 in the
solid, 0 in the fluid and differentiable in `theta`. Summing `chi` over cell centres gives
the solid area, which we can compare with the exact `pi r^2` while the grid is refined.

```python
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps

r = float(geo.theta[2])
exact = np.pi * r**2
errors = []
for n in (41, 82, 164):  # cells across the channel height 0.41 m
    h = 0.41 / n
    nx = int(round(2.2 / h))
    x = (jnp.arange(nx) + 0.5) * h
    y = (jnp.arange(n) + 0.5) * h
    grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)
    area = float(jnp.sum(cfdlab.mask(grid, geo.theta, default_eps(h))) * h * h)
    errors.append(area - exact)
    print(f"n = {n:3d}  h = {h:.5f} m  area = {area:.8f} m^2  error = {area - exact:+.3e} m^2")

orders = [np.log2(errors[i] / errors[i + 1]) for i in range(2)]
print("observed orders:", [round(float(o), 3) for o in orders])
print(f"exact pi r^2 = {exact:.8f} m^2")
assert all(1.8 < o < 2.2 for o in orders)  # second order, as gate L2.3 requires
```

Output:

```text
n =  41  h = 0.01000 m  area = 0.00843489 m^2  error = +5.809e-04 m^2
n =  82  h = 0.00500 m  area = 0.00799932 m^2  error = +1.453e-04 m^2
n = 164  h = 0.00250 m  area = 0.00789032 m^2  error = +3.634e-05 m^2
observed orders: [1.999, 2.0]
exact pi r^2 = 0.00785398 m^2
```

The error falls by a factor of about four per halving of `h`: the mask area converges at
second order. The width `eps` shrinks together with `h`, so the smoothing error vanishes in
the same limit. Because everything above is plain JAX, the same calls work under `jax.jit`,
`jax.vmap` over a batch of `theta` and `jax.grad`; that is the subject of the
[next tutorial](02-shape-derivatives.md).
