# `geomcap.diff`

Differentiable SDFs, smoothed indicator and boundary velocity in pure JAX.

## `geomcap.diff`

Differentiable geometry, pure JAX/NumPy.

Must never import OCP, build123d, cadquery, gmsh or foamlib (contract test enforces).

Source: [`geomcap/diff/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/__init__.py)

## `geomcap.diff.indicator`

Smoothed solid indicator.

Pure JAX/NumPy only (see geomcap/diff/sdf.py header).

FROZEN signatures:

    indicator(phi, eps) -> Array
        chi = 0.5 * (1 - tanh(phi / eps)); 1 inside the solid (phi < 0), 0 outside.
    default_eps(h) -> float
        1.5 * h, where h is the uniform grid spacing.
    chi(phi_fn, x, theta, eps) -> Array
        indicator(phi_fn(x, theta), eps); shape x.shape[:-1]. Differentiable in theta.

Smoothing error (exact SDF, eps fixed): for a disc of radius r and r >> eps the area
integral of `chi` is `pi r^2 + pi^3 eps^2 / 12` (the O(eps) term cancels because
tanh is odd), so with `eps = 1.5 h` the area converges at second order in `h`.
`tests/l2_diff/test_gate_mask.py` checks this prediction against measurement.

Source: [`geomcap/diff/indicator.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/indicator.py)

### `indicator`

```python
indicator(phi, eps)
```

`0.5 * (1 - tanh(phi / eps))`: 1 inside the solid (phi < 0), 0 outside.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/indicator.py#L30)

### `default_eps`

```python
default_eps(h: float) -> float
```

`1.5 * h` for uniform grid spacing `h`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/indicator.py#L36)

### `chi`

```python
chi(phi_fn, x, theta, eps)
```

`indicator(phi_fn(x, theta), eps)`, shape `x.shape[:-1]`; differentiable in theta.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/indicator.py#L41)

## `geomcap.diff.sdf`

Pure-JAX signed distance primitives.

Allowed imports in `geomcap/diff/**`: jax, numpy, the standard library, geomcap.diff
(and the root `geomcap` package for x64). Enforced by tests/contract/test_import_isolation.

Sign convention: negative inside the solid, positive outside. All functions take points
`x` of shape `(..., D)` with `D >= 2` and use only `x[..., 0]` and `x[..., 1]`;
they return shape `x.shape[:-1]`, float64.

FROZEN signatures (L2 may add functions and keyword-only options, not change these):

    safe_norm(v, axis=-1) -> Array
    circle_sdf(x, center, r) -> Array
    box_sdf(x, center, half_size) -> Array
    polygon_sdf(x, vertices) -> Array
    union(a, b) -> Array
    intersection(a, b) -> Array
    difference(a, b) -> Array
    polygon_area(vertices) -> Array
    resample_closed_polyline(vertices, n) -> Array

Added by L2 (Phase 1): `polygon_sdf(..., *, chunk=None)`, `cylinder_sdf`,
`halfspace_sdf`, `smooth_union/intersection/difference(a, b, k)`, `translate`,
`rotate`, `scale_sdf`.

Source: [`geomcap/diff/sdf.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py)

### `safe_norm`

```python
safe_norm(v, axis: int=-1)
```

Euclidean norm with a finite (zero) gradient at `v = 0`; exact value elsewhere.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L35)

### `circle_sdf`

```python
circle_sdf(x, center, r)
```

Exact SDF of the disc `|p - center| <= r`. `center` shape (2,).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L50)

### `box_sdf`

```python
box_sdf(x, center, half_size)
```

Exact SDF of the axis-aligned box `|p - center| <= half_size` (componentwise).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L56)

### `polygon_sdf`

```python
polygon_sdf(x, vertices, *, chunk: int | None=None)
```

Exact signed distance to the closed polyline through `vertices` (shape (M, 2)).

The last vertex connects back to the first; do not repeat the first vertex. The
magnitude is the minimum point-segment distance. Sign: when the nearest point is
interior to a segment, phi is the signed perpendicular distance to that segment's
line, oriented by the polygon's orientation (sign of the shoelace area), which is
smooth across phi = 0 and gives the exact unit normal on the polyline; when the
nearest point is a vertex, the sign comes from the even-odd crossing rule. For a
simple polygon both rules agree (L2-001). Negative inside.

Differentiable in `x` and `vertices` almost everywhere (kinks only on the medial
axis). Query points are processed in chunks of `chunk` (default
`POLYGON_CHUNK`) with `lax.map`, so peak memory is O(chunk * M), not O(N * M).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L107)

### `cylinder_sdf`

```python
cylinder_sdf(x, center, r)
```

SDF of the infinite cylinder along z with axis through `center` (x-y), radius
`r`. Identical to `circle_sdf` (the 2D cross-section); points may be (..., 3).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L141)

### `halfspace_sdf`

```python
halfspace_sdf(x, point, normal)
```

Exact SDF of the half-plane `{p : (p - point) . n <= 0}`, `n = normal/|normal|`
(the solid lies on the side opposite to `normal`).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L147)

### `union`

```python
union(a, b)
```

Union of solids: `min(a, b)` (exact outside, bound inside).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L155)

### `intersection`

```python
intersection(a, b)
```

Intersection of solids: `max(a, b)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L160)

### `difference`

```python
difference(a, b)
```

Solid `a` minus solid `b`: `max(a, -b)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L165)

### `polygon_area`

```python
polygon_area(vertices)
```

Signed shoelace area of a closed polyline (positive for counter-clockwise).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L170)

### `resample_closed_polyline`

```python
resample_closed_polyline(vertices, n: int)
```

`n` points equally spaced in arc length along the closed polyline, starting at
`vertices[0]` and following vertex order. Every output point lies exactly on a
segment of the input polyline. Differentiable in `vertices` (segment selection is
piecewise constant). Returns shape `(n, 2)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L177)

### `smooth_union`

```python
smooth_union(a, b, k)
```

Polynomial smooth minimum with blend radius `k` (Quilez): equals `min(a, b)` when
`|a - b| >= k`; inside the blend it lies below the min by at most `k / 4`. C^1.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L194)

### `smooth_intersection`

```python
smooth_intersection(a, b, k)
```

Smooth `max(a, b)`, blend radius `k`: `-smooth_union(-a, -b, k)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L201)

### `smooth_difference`

```python
smooth_difference(a, b, k)
```

Smooth `a` minus `b`: `smooth_intersection(a, -b, k)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L206)

### `translate`

```python
translate(x, offset)
```

Local coordinates of `x` for a shape translated by `offset` (x-y): `x - offset`.
Use as `sdf(translate(x, t), ...)`. Extra coordinates (z) pass through unchanged.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L214)

### `rotate`

```python
rotate(x, angle, center=(0.0, 0.0))
```

Local coordinates of `x` for a shape rotated by `angle` (radians, CCW positive)
about `center`: the inverse rotation (by `-angle`) applied to `x`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L222)

### `scale_sdf`

```python
scale_sdf(sdf_fn, s)
```

SDF of a shape uniformly scaled by `s > 0` about the origin: `s * f(x / s)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/sdf.py#L233)

## `geomcap.diff.velocity`

Boundary (shape) velocity, two routes that must agree.

Pure JAX/NumPy only (see geomcap/diff/sdf.py header).

Notation: `bp_fn = geometry.boundary_points(n)` (theta -> (n, 3)),
`phi_fn = geometry.sdf()` (phi(x, theta)), `d = theta.shape[0]`.

FROZEN signatures:

    normals(phi_fn, points, theta) -> Array            # (n, 3), unit, z-component 0
        n = grad_x phi / |grad_x phi| at the points (outward: solid -> fluid).
    explicit_velocity(bp_fn, theta) -> Array           # (n, 3, d)
        jax.jacfwd(bp_fn)(theta): dX_i/dtheta_j.
    normal_velocity_explicit(bp_fn, phi_fn, theta) -> Array   # (n, d)
        (dX/dtheta_j) . n at each boundary point.
    normal_velocity_implicit(phi_fn, points, theta) -> Array  # (n, d)
        -(d phi / d theta_j) / |grad_x phi| at the given zero-level-set points.

Where the normal is undefined (`grad_x phi = 0`, e.g. exactly at a polygon vertex such
as the Naca4 trailing edge, or at a circle centre) `normals` returns the zero vector and
`normal_velocity_implicit` returns 0 (no NaN). Callers that need those points must treat
them separately.

Source: [`geomcap/diff/velocity.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/velocity.py)

### `normals`

```python
normals(phi_fn, points, theta)
```

Unit outward normals `grad_x phi / |grad_x phi|`, shape (n, 3), z-component 0.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/velocity.py#L53)

### `explicit_velocity`

```python
explicit_velocity(bp_fn, theta)
```

`jax.jacfwd(bp_fn)(theta)`: (n, 3, d), `V[i, :, j] = dX_i / dtheta_j`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/velocity.py#L60)

### `normal_velocity_explicit`

```python
normal_velocity_explicit(bp_fn, phi_fn, theta)
```

Route (a): `(dX_i/dtheta_j) . n_i` with `X = bp_fn(theta)`; shape (n, d).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/velocity.py#L65)

### `normal_velocity_implicit`

```python
normal_velocity_implicit(phi_fn, points, theta)
```

Route (b): `-(d phi/d theta_j) / |grad_x phi|` at zero-level-set `points`; (n, d).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/diff/velocity.py#L74)
