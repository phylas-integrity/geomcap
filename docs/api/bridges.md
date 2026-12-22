# `geomcap.bridges`

Plain-array functions for external JAX solvers.

## `geomcap.bridges`

Array contracts for external solvers. No solver imports.

Source: [`geomcap/bridges/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/__init__.py)

## `geomcap.bridges.cfdlab`

Array contract a JAX solver will consume.

Must NOT import, vendor or read `cfdlab` or `uq-twin-lab`, and imports no solver,
OCP, gmsh or foamlib. Uses only JAX/NumPy, `geomcap.diff` and the JAX parts of
`geomcap.shapes` (`geometry.sdf()`, `geometry.boundary_points(n)`).
`geometry` is any Geometry; `None` means `CylinderChannel()`.

FROZEN signatures (docs/CONTRACT.md §5.6):

    mask(grid_xy, theta, eps, geometry=None) -> Array
        grid_xy (..., 2) uniform Cartesian points -> chi in [0, 1], shape grid_xy.shape[:-1];
        differentiable in theta; jit-able, and vmap-able over theta.
    sdf_on_grid(grid_xy, theta, geometry=None) -> Array      # phi, shape grid_xy.shape[:-1]
    boundary_velocity(n_points, theta, geometry=None) -> tuple[Array, Array, Array]
        (points (n, 3), normals (n, 3), V (n, 3, d) = d points / d theta)
    shape_gradient(g_on_boundary, n_points, theta, geometry=None) -> Array   # (d,)
        dJ/dtheta_j = integral over the boundary of g * (V_j . n) ds (z = 0 section).

How a solver uses these
-----------------------
* Brinkman / immersed-boundary penalisation: `chi = mask(grid, theta, eps)` with
  `eps = geomcap.diff.indicator.default_eps(h)` (1.5 h). `jax.grad` through `chi`
  gives the theta-sensitivity of any functional of the penalised solution.
* Level-set solvers: `phi = sdf_on_grid(grid, theta)` (negative inside the solid).
* Boundary-integral shape derivatives: given the shape-derivative density `g` of a
  functional `J` sampled at `points` (e.g. `g = -(p n) . e_x` contributions, or an
  adjoint product), `shape_gradient(g, n, theta)` returns `dJ/dtheta`.

`geometry` and `n_points` are Python-level (static) arguments; close over them (or mark
them static) when calling `jax.jit`. `theta` (and `grid_xy`, `g_on_boundary`) may be
traced, so all four functions work under `jax.jit`, `jax.vmap` and `jax.grad`.

Quadrature of `shape_gradient`: the boundary points `X_i` (in the order the geometry
returns them, closed curve) get trapezoid weights `w_i = (|X_i - X_{i-1}| + |X_{i+1} -
X_i|) / 2`, i.e. the chord lengths of the closed polyline. For the circle with `n`
equally spaced points `sum(w) = 2 n r sin(pi / n) = 2 pi r (1 - pi^2 / (6 n^2) + ...)`.
`V_j . n` is route (a) of `geomcap.diff.velocity` (`normal_velocity_explicit`).

Source: [`geomcap/bridges/cfdlab.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py)

### `mask`

```python
mask(grid_xy, theta, eps, geometry=None)
```

Smoothed solid indicator `chi = 0.5 (1 - tanh(phi / eps))` on `grid_xy`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py#L94)

### `sdf_on_grid`

```python
sdf_on_grid(grid_xy, theta, geometry=None)
```

Signed distance `phi` (negative inside the solid) on `grid_xy`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py#L100)

### `boundary_velocity`

```python
boundary_velocity(n_points: int, theta, geometry=None)
```

`(points (n,3), normals (n,3), V (n,3,d))` with `V[i,:,j] = dX_i/dtheta_j`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py#L106)

### `boundary_weights`

```python
boundary_weights(points)
```

Trapezoid arc-length weights of a closed polyline `points` (n, 2|3) -> (n,).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py#L112)

### `shape_gradient`

```python
shape_gradient(g_on_boundary, n_points: int, theta, geometry=None)
```

`dJ/dtheta_j = sum_i w_i g_i (V_ij . n_i)`, the boundary integral of g (V_j . n).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/bridges/cfdlab.py#L119)
