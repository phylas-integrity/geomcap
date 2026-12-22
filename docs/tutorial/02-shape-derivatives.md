# 2. Shape derivatives

How does a quantity that depends on the shape change when a parameter changes? geomcap gives
three answers that must agree, and agreement is what the tests check.

## Boundary velocity by two routes

The normal velocity `V_n = (dX/dtheta) . n` of boundary points `X(theta)` can be computed
from the parametrised boundary (explicit route) or from the signed distance function alone
(implicit route, `V_n = -d phi / d theta` on `phi = 0`). They share no code.

```python
import jax.numpy as jnp
import numpy as np

import geomcap
from geomcap.diff import velocity
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()
bp = geo.boundary_points(400)  # theta -> (400, 3) points on the circle
pts = bp(geo.theta)

v_explicit = velocity.normal_velocity_explicit(bp, geo.sdf(), geo.theta)
v_implicit = velocity.normal_velocity_implicit(geo.sdf(), pts, geo.theta)
print("shape of V_n:", v_explicit.shape, "(points, parameters cx, cy, r)")
print("max |explicit - implicit| =", float(jnp.max(jnp.abs(v_explicit - v_implicit))))
print("V_n at the point (0.25, 0.2):", np.asarray(v_implicit[0]))
assert float(jnp.max(jnp.abs(v_explicit - v_implicit))) < 1e-12
```

Output:

```text
shape of V_n: (400, 3) (points, parameters cx, cy, r)
max |explicit - implicit| = 3.3306690738754696e-16
V_n at the point (0.25, 0.2): [ 1. -0.  1.]
```

At the point `(cx + r, cy)` the outward normal is `+x`, so moving the centre in `x` or growing
the radius both push the wall out at unit speed: the first and last entries are 1, and moving
`cy` leaves the normal velocity there at 0.

## Differentiating a mask functional

The solid area computed from the mask is a function of `theta`, so `jax.grad` gives its
gradient. For a circle `dA/dr = 2 pi r` and the derivatives with respect to the centre are 0.

```python
import jax

from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps

h = 0.41 / 164
x = (jnp.arange(880) + 0.5) * h
y = (jnp.arange(164) + 0.5) * h
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)
eps = default_eps(h)

area = lambda t: jnp.sum(cfdlab.mask(grid, t, eps)) * h * h
grad = jax.grad(area)(geo.theta)
two_pi_r = 2 * np.pi * float(geo.theta[2])
print("jax.grad of the mask area:", np.asarray(grad))
print("2 pi r                   :", two_pi_r)
assert abs(float(grad[2]) - two_pi_r) < 1e-5
assert np.all(np.abs(np.asarray(grad[:2])) < 1e-12)
```

Output:

```text
jax.grad of the mask area: [-7.09941114e-17 -7.60480426e-17  3.14158532e-01]
2 pi r                   : 0.3141592653589793
```

## The boundary-integral shape gradient

An adjoint solver gives a shape-derivative density `g` on the boundary rather than a mask.
`shape_gradient` integrates `g * V_n` over the boundary. With `g = 1` it must equal the
gradient of the area, which is a check that does not involve a mask at all.

```python
n = 2000
points, normals, V = cfdlab.boundary_velocity(n, geo.theta)
g = jnp.ones(points.shape[0])
sg = cfdlab.shape_gradient(g, n, geo.theta)
print("boundary integral for g = 1:", np.asarray(sg))
print("difference from 2 pi r     :", float(sg[2]) - two_pi_r)
assert abs(float(sg[2]) - two_pi_r) < 1e-6
```

Output:

```text
boundary integral for g = 1: [-6.95244643e-17  4.06088771e-18  3.14159136e-01]
difference from 2 pi r     : -1.2919280290013546e-07
```

The same functions accept `Naca4()` as `geometry=`, where the boundary is a closed polyline
and the area has no closed form in `theta`; there the check is against `jax.grad` of the
polygon area (see the
[theory book chapter on explicit and implicit velocity](https://phylas-integrity.github.io/geomcap/theory/p4_shape/03_explicit_implicit.html)).
