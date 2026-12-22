# Bridge API for JAX solvers

`geomcap.bridges.cfdlab` is the array contract an external JAX solver consumes. It exposes
plain arrays and callables, and imports only JAX, NumPy, `geomcap.diff` and the JAX parts
of `geomcap.shapes`. It never imports a solver, OCP, Gmsh or foamlib, so a solver can depend
on it without pulling in any CAD or meshing back-end (`tests/contract/test_import_isolation.py`
enforces this).

The signatures are frozen for 0.x (`docs/CONTRACT.md` §5.6).

## Functions

`geometry=None` means `CylinderChannel()`. Pass any other `Geometry`, for example
`Naca4()`, as `geometry=`.

| Function | Returns | Typical use |
|---|---|---|
| `mask(grid_xy, theta, eps, geometry=None)` | `chi`, shape `grid_xy.shape[:-1]`, in [0, 1] | Brinkman or immersed-boundary penalisation; differentiable in theta |
| `sdf_on_grid(grid_xy, theta, geometry=None)` | `phi`, same shape; negative inside the solid | level-set or cut-cell solvers |
| `boundary_velocity(n_points, theta, geometry=None)` | `points (n, 3)`, `normals (n, 3)`, `V (n, 3, d)` with `V[i, :, j] = dX_i/dtheta_j` | moving-boundary conditions, mesh morphing |
| `shape_gradient(g_on_boundary, n_points, theta, geometry=None)` | `dJ/dtheta`, shape `(d,)` | adjoint or boundary shape derivatives |
| `boundary_weights(points)` | trapezoid arc-length weights `(n,)` of a closed polyline | your own boundary quadrature |

Arguments:

- `grid_xy`: points of shape `(..., 2)`, typically a uniform Cartesian grid. 3D points
  `(..., 3)` are accepted; the SDF ignores z.
- `theta`: 1D float64 array ordered by the geometry's `ParamSpace` (see
  [`conventions.md`](conventions.md)).
- `eps`: indicator width. Use `geomcap.diff.indicator.default_eps(h)` (= 1.5 h) for grid
  spacing `h`.
- `n_points`, `geometry`: static Python arguments. Close over them (or mark them static)
  when you `jax.jit`.

## Semantics

- `chi = 0.5 * (1 - tanh(phi / eps))`: 1 in the solid, 0 in the fluid.
- `phi` is the 2D signed distance of the x-y cross-section.
- `normals` point from the solid into the fluid.
- `shape_gradient` computes `dJ/dtheta_j = integral over the boundary of g * (V_j . n) ds`
  on the z = 0 section, with `V_j . n` from the explicit velocity route and trapezoid chord
  weights `w_i = (|X_i - X_{i-1}| + |X_{i+1} - X_i|) / 2` of the closed boundary polyline.
  For a circle with `n` equally spaced points the weights sum to `2 n r sin(pi / n)`.

All four main functions work under `jax.jit`, `jax.grad` and `jax.vmap` over theta
(`grid_xy` and `g_on_boundary` may also be traced).

## Example

The script below was run as written against geomcap 0.1.0; its output follows.

```python
import jax
import jax.numpy as jnp

import geomcap  # sets jax_enable_x64
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()
theta = geo.theta                                   # (cx, cy, r) = (0.2, 0.2, 0.05) m

# uniform Cartesian grid over the channel, shape (ny, nx, 2)
h = 0.41 / 164
x = (jnp.arange(880) + 0.5) * h
y = (jnp.arange(164) + 0.5) * h
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)

eps = default_eps(h)                                # 1.5 h
chi = cfdlab.mask(grid, theta, eps)                 # 1 in the solid, 0 in the fluid
phi = cfdlab.sdf_on_grid(grid, theta)               # < 0 in the solid

# a differentiable functional of the mask: solid area, and its theta-gradient
area = lambda t: jnp.sum(cfdlab.mask(grid, t, eps)) * h * h
print("area", float(area(theta)), "d area/d theta", jax.grad(area)(theta))

# batched over theta (e.g. UQ samples), jit-compiled
thetas = jnp.stack([theta, theta.at[2].set(0.051)])
chis = jax.jit(jax.vmap(lambda t: cfdlab.mask(grid, t, eps)))(thetas)
print("vmap chi", chis.shape)

# boundary data and a boundary-integral shape gradient
pts, nrm, V = cfdlab.boundary_velocity(2000, theta)  # (n,3), (n,3), (n,3,3)
g = jnp.ones(pts.shape[0])                           # shape-derivative density of J
print("dJ/dtheta for g = 1:", cfdlab.shape_gradient(g, 2000, theta))  # ~ (0, 0, 2 pi r)
```

Output:

```text
area 0.00789031737668792 d area/d theta [-7.09941114e-17 -7.60480426e-17  3.14158532e-01]
vmap chi (2, 164, 880)
dJ/dtheta for g = 1: [-6.95244643e-17  4.06088771e-18  3.14159136e-01]
```

For comparison, `pi r^2 = 7.853982e-3` m^2 and `2 pi r = 0.3141593` m. At this grid spacing
(h = 2.5e-3 m) the mask area is 3.6e-5 m^2 above `pi r^2`; under refinement it converges to
`pi r^2` with observed order 2 (gate L2.3). The r-derivative of the mask area (0.3141585)
and the boundary-integral gradient (0.3141591) are both within 1e-6 of `2 pi r`.

## Patterns

**Brinkman penalisation.** Add `-(chi / K) u` to the momentum equation with a small
permeability `K`. Because `chi` is a smooth function of theta, `jax.grad` of any functional
of the solution gives the theta-sensitivity directly, including through the solver if it is
written in JAX.

**Adjoint shape gradient.** If your adjoint gives the shape-derivative density `g` of an
objective `J` on the boundary, sample it at `pts` from `boundary_velocity` and call
`shape_gradient(g, n_points, theta)` to get `dJ/dtheta`. With `g = 1` the result is
`dA/dtheta`, which for the circle is `(0, 0, 2 pi r)` (gate L6.3: error -1.29e-7 at
n = 2000).

**Batched UQ.** `jax.vmap` over a stack of theta samples (for example from
`geomcap.uq.sampling.sobol_thetas`) evaluates masks for a whole ensemble in one call.

## What the bridge does not do

- It does not mesh, solve, or write files.
- It does not know about OpenFOAM. For mesh-based solvers use the meshes and cases from
  `geomcap.discretize`.
- Free-form deformation is not available yet; see [`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) §7 for what it would need.
