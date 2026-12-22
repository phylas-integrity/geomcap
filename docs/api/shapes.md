# `geomcap.shapes`

The shipped geometries: the DFG cylinder channel and NACA 4-digit sections.

## `geomcap.shapes`

Reference shapes. Importable without OCP/gmsh/foamlib.

Source: [`geomcap/shapes/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/__init__.py)

## `geomcap.shapes.cylinder_channel`

DFG 2D-1 benchmark (Schaefer & Turek): cylinder in a channel.

Geometry: channel `[0, L] x [0, H] = [0, 2.2] x [0, 0.41]`, extruded `z in [0, w]`.
`theta = (cx, cy, r)` (metres), nominal `(0.2, 0.2, 0.05)`.

* SOLID body = the cylinder `(x-cx)^2 + (y-cy)^2 <= r^2`, `0 <= z <= w`.
* FLUID domain = channel box minus the cylinder.
* `sdf` = circle SDF of the solid (negative inside the cylinder, positive in the fluid;
  independent of z; it ignores the channel walls).

Patch rules (fluid): inlet `x=0`, outlet `x=L`, walls `y=0` and `y=H`, back
`z=0`, front `z=w`, body = cylinder surface. Solid: back `z=0`, front `z=w`,
body = lateral cylinder surface.

The JAX part (`cylinder_sdf`, `cylinder_boundary_points`) depends only on
`geomcap.diff`; everything else is lazily delegated (see `shapes/_base.py`).

Source: [`geomcap/shapes/cylinder_channel.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py)

### `inlet_velocity`

```python
inlet_velocity(y)
```

`U(y) = 4 U_max y (H - y) / H^2` (x-component), works on numpy or jax arrays.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L48)

### `force_coefficient`

```python
force_coefficient(force_per_depth)
```

`C = 2 F / (rho U_mean^2 D)` with F per unit depth (N/m).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L53)

### `cylinder_sdf`

```python
cylinder_sdf(x, theta)
```

phi(x, theta) of the solid cylinder; `x` (..., 2|3) -> (...).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L68)

### `cylinder_boundary_points`

```python
cylinder_boundary_points(theta, n: int)
```

`n` points on the circle, angles `2 pi k / n` (k = 0..n-1, CCW from +x), z = 0.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L74)

### `fluid_patch_rules`

```python
fluid_patch_rules(theta, w: float=DEFAULT_W, tol: float=1e-06) -> tuple[PatchRule, ...]
```

Patch rules of the fluid domain: inlet, outlet, walls, body, front and back.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L83)

### `solid_patch_rules`

```python
solid_patch_rules(theta, w: float=DEFAULT_W, tol: float=1e-06) -> tuple[PatchRule, ...]
```

Patch rules of the cylinder solid: body, front and back.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L97)

### `CylinderChannel`

```python
class CylinderChannel(HeavyMixin)
```

`Geometry` for the DFG 2D-1 cylinder channel. `CylinderChannel()` is nominal.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L109)

#### `CylinderChannel.with_theta`

```python
with_theta(self, theta) -> CylinderChannel
```

A copy at a new `theta = (cx, cy, r)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L125)

#### `CylinderChannel.sdf`

```python
sdf(self)
```

The cylinder SDF `phi(x, theta)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L129)

#### `CylinderChannel.boundary_points`

```python
boundary_points(self, n: int)
```

Function `theta -> (n, 3)` of `n` equispaced points on the circle, z = 0.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L133)

#### `CylinderChannel.patch_rules`

```python
patch_rules(self, domain: str='fluid') -> tuple[PatchRule, ...]
```

Patch rules for `'fluid'` or `'solid'`; other values raise `ValueError`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L142)

#### `CylinderChannel.fluid_brep`

```python
fluid_brep(self) -> Any
```

OCCT shape of the fluid domain (`build123d.Solid`).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/cylinder_channel.py#L150)

## `geomcap.shapes.naca4`

NACA 4-digit airfoil, unit chord, closed trailing edge.

`theta = (m, p, t, alpha)`: max camber `m` (fraction of chord), camber position `p`
(fraction of chord), thickness `t` (fraction of chord), angle of attack `alpha` in
RADIANS. Nominal NACA 2412 at zero incidence: `(0.02, 0.4, 0.12, 0.0)`.

Placement and sign of alpha: before rotation the leading edge is at the origin and the
trailing edge at `(1, 0)`. The section is then rotated by `alpha` about the quarter
chord `(0.25, 0)`, with positive `alpha` = nose UP (leading edge moves to +y, trailing
edge to -y), i.e. a CLOCKWISE rotation by `alpha` in the x-y plane, so that a freestream
along +x sees angle of attack `+alpha`:

    x' = 0.25 + (x - 0.25) cos(alpha) + y sin(alpha)
    y' =      - (x - 0.25) sin(alpha) + y cos(alpha)

Thickness: `y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 - 0.1036 x^4)`
(closed TE). Camber line: standard NACA 4-digit, with the upper/lower surface offset
perpendicular to the camber line.

Point ordering of `naca4_points(theta, n)` (`n` even, `n >= 6`): `nc = n/2 + 1`
cosine-spaced stations `x_i = (1 - cos(pi i / (nc - 1))) / 2`. Points start at the
trailing edge, run along the UPPER surface to the leading edge, then along the LOWER
surface back towards the TE: `[TE, upper(nc-2..1), LE, lower(1..nc-2)]`. TE and LE
appear once; the first point is not repeated at the end. Orientation is
counter-clockwise (positive shoelace area).

Extrusion `z in [0, w]`. `sdf` = signed distance to the closed polyline
`naca4_points(theta, self.n_points)` (2D, independent of z). `boundary_points(n)`
returns `n` points equally spaced in arc length ON that same polyline (so they lie on
`phi = 0` exactly), starting at the TE, z = 0. No fluid domain: `fluid_brep()` returns
`None` (Route B builds its far field in OpenFOAM).

Source: [`geomcap/shapes/naca4.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py)

### `naca4_points`

```python
naca4_points(theta, n: int)
```

Closed, CCW, cosine-spaced NACA 4-digit polyline, shape `(n, 2)`. See module doc.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L79)

### `naca4_sdf`

```python
naca4_sdf(x, theta, n: int=200)
```

Signed distance to `naca4_points(theta, n)`; `x` (..., 2|3) -> (...).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L106)

### `naca4_boundary_points`

```python
naca4_boundary_points(theta, n: int, n_poly: int=200)
```

`n` arc-length-equispaced points on the `n_poly` polyline, z = 0, shape (n, 3).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L111)

### `solid_patch_rules`

```python
solid_patch_rules(w: float=DEFAULT_W, tol: float=1e-06) -> tuple[PatchRule, ...]
```

Patch rules of the section solid: front and back planes, everything else is `body`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L117)

### `Naca4`

```python
class Naca4(HeavyMixin)
```

`Geometry` for a NACA 4-digit section. `Naca4()` is NACA 2412 at alpha = 0.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L128)

#### `Naca4.with_theta`

```python
with_theta(self, theta) -> Naca4
```

A copy at a new `theta = (m, p, t, alpha)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L149)

#### `Naca4.points`

```python
points(self, n: int | None=None)
```

`naca4_points(self.theta, n or self.n_points)`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L153)

#### `Naca4.sdf`

```python
sdf(self)
```

The polygon SDF `phi(x, theta)` of the `n_points` section polyline.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L157)

#### `Naca4.boundary_points`

```python
boundary_points(self, n: int)
```

Function `theta -> (n, 3)` of `n` arc-length-equispaced boundary points, z = 0.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L166)

#### `Naca4.patch_rules`

```python
patch_rules(self, domain: str='solid') -> tuple[PatchRule, ...]
```

Patch rules; only the `'solid'` domain exists, others raise `ValueError`.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L175)

#### `Naca4.fluid_brep`

```python
fluid_brep(self) -> Any
```

`None`: Naca4 has no fluid B-rep (Route B meshes the far field itself).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/shapes/naca4.py#L181)
