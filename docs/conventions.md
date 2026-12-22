# Conventions

These conventions are frozen for 0.x. The normative text is [`CONTRACT.md`](CONTRACT.md)
§1 to §4; this page is the user-facing summary.

## Units, precision, axes

| Item | Rule |
|---|---|
| Units | SI: metres, seconds, kilograms. Angles in **radians**. |
| Precision | float64 everywhere. `import geomcap` sets `jax_enable_x64=True`. |
| Axes | Right-handed. 2D problems live in the x-y plane and are extruded along **+z** from `z = 0` (patch `back`) to `z = w` (patch `front`). |
| Thickness | `w = 0.01` m by default (`geomcap.core.types.DEFAULT_W`). |
| Paths | `pathlib.Path`; generated files go under `runs/` (`$GEOMCAP_RUNS_DIR` overrides). |
| Line endings | LF for all text, including OpenFOAM dictionaries. |

## Signed distance, indicator, normal

| Quantity | Definition |
|---|---|
| SDF `phi(x, theta)` | negative inside the solid, positive in fluid or void. It is the 2D signed distance of the x-y cross-section and ignores z (the SDF of the infinite extrusion). `x` may have shape `(..., 2)` or `(..., 3)`; the result has shape `x.shape[:-1]`. |
| Indicator `chi` | `chi = 0.5 * (1 - tanh(phi / eps))`: 1 inside the solid, 0 outside. Default `eps = 1.5 h` for grid spacing `h` (`geomcap.diff.indicator.default_eps`). |
| Normal `n` | `n = grad(phi) / norm(grad(phi))`, pointing **from solid into fluid**. |
| Boundary velocity `V` | `V[i, :, j] = dX_i / dtheta_j` for boundary point `X_i`. The normal velocity `V.n` is computed by an explicit route (`jax.jacfwd` of `boundary_points`) and an implicit route (`-(dphi/dtheta) / norm(grad phi)`), which agree to round-off. |

## Patches

Patch names are fixed strings. Gmsh physical tags follow the order below; the volume group
has tag 100.

| Patch | Gmsh tag | OpenFOAM type (Route A) | CylinderChannel fluid rule |
|---|---|---|---|
| `inlet` | 1 | `patch` | plane x = 0 |
| `outlet` | 2 | `patch` | plane x = 2.2 |
| `walls` | 3 | `wall` | planes y = 0 and y = 0.41 |
| `body` | 4 | `wall` | cylinder about z, centre (cx, cy), radius r |
| `front` | 5 | `empty` | plane z = w |
| `back` | 6 | `empty` | plane z = 0 |

Patches are assigned to B-rep faces by ordered geometric rules (`PatchRule`: plane, cylinder
or any; absolute tolerance 1e-6 m; every sample point of a face must match; first match
wins). A correct mesh has no `_untagged` patch.

## Parameter vectors

`theta` is a 1D float64 array whose order is defined by the shape's `ParamSpace`.

| Shape | theta | Nominal | Validity bounds | Units |
|---|---|---|---|---|
| `CylinderChannel` | `(cx, cy, r)` | `(0.2, 0.2, 0.05)` | cx, cy in [0.15, 0.25]; r in [0.04, 0.06] | m |
| `Naca4` | `(m, p, t, alpha)` | `(0.02, 0.4, 0.12, 0.0)` (NACA 2412 at zero incidence) | m [0, 0.09], p [0.1, 0.9], t [0.01, 0.30], alpha [-0.35, 0.35] | 1, 1, 1, rad |

Bounds are validity bounds of the parametrisation, not priors.

```python
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()
theta = geo.space.pack({"cx": 0.2, "cy": 0.2, "r": 0.051})
geo2 = geo.with_theta(theta)
geo.space.unpack(theta)        # dict of 0-d float64 arrays: cx 0.2, cy 0.2, r 0.051
```

### Naca4 specifics

- Unit chord, leading edge at the origin and trailing edge at (1, 0) before rotation; closed
  trailing edge (last thickness coefficient -0.1036).
- `alpha` rotates about the quarter chord (0.25, 0); **positive alpha is nose up** (clockwise
  in x-y, so a freestream along +x sees angle of attack +alpha).
- Points are cosine spaced, `n` even, ordered trailing edge, upper surface, leading edge,
  lower surface, counter-clockwise, with no repeated point. The SDF uses the polyline with
  `n_points = 200`; `boundary_points(n)` resamples that same polyline by arc length, so its
  points lie on `phi = 0` for any `n`.

## DFG 2D-1 constants (`geomcap.shapes.cylinder_channel`)

| Constant | Value |
|---|---|
| Channel | `[0, 2.2] x [0, 0.41]` m |
| `RHO`, `NU` | 1, 1e-3 |
| Inlet | `U(y) = 4 * 0.3 * y * (0.41 - y) / 0.41**2`, `U_MAX = 0.3`, `U_MEAN = 0.2` |
| `D_REF`, `RE` | 0.1 m, 20 |
| Coefficients | `C = 2 F / (rho * U_mean^2 * D)` per unit depth |
| `CD_REF`, `CL_REF` | 5.5795, 0.0106: the FeatFlow DFG 2D-1 reference values (C_D = 5.57953523384, C_L = 0.010618948146, computed with high-order spectral methods by Nabh, Heidelberg preprint 42/98, 1998) rounded to four decimals ([FeatFlow benchmark page](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html)); the benchmark is defined in Schäfer et al. 1996 |

## Mesh files

- `Mesh(points, cells, patches, point_data)`: points `(N, 3)` float64; `cells` maps a meshio
  cell type to connectivity; `patches` maps a patch name to its boundary faces.
- `.msh` files are written as **binary Gmsh 2.2**, the only variant meshio 5.3.5 round-trips
  exactly for these meshes ([`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) D-015). `read_mesh` reads anything meshio reads.
- STEP files are written in metres.
