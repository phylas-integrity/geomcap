# Gallery

Every figure is drawn by one script in `scripts/figures/` from a file the geomcap build
wrote under `runs/`, or recomputed from the geomcap API. Paths are relative to the repository
root. `runs/` is git-ignored, so the data files exist only where the build was run; the
figures themselves are committed. Units are SI; pressure is OpenFOAM's kinematic pressure
(m²/s²). Each image links to its full-resolution PNG; an SVG is next to it where the
figure is light enough.

## Geometry: SDF and mask

![φ and χ for CylinderChannel and Naca4](assets/figures/sdf_mask.png)

**SDF φ and smoothed solid indicator χ.** Top: `CylinderChannel` at θ = (0.2, 0.2, 0.05) m on
a 2.5 mm grid over x ∈ [0, 0.6] m. Bottom: `Naca4` (NACA 2412, α = 0, chord 1 m) on a 5 mm
grid. φ < 0 inside the solid; the zero level set is drawn black (left) and orange (middle).
χ = ½(1 − tanh(φ/ε)) with ε = 1.5h; the right column zooms on the boundary (on a grid 5×
finer, same ε) with φ = ±ε dashed. Data: recomputed with `geomcap.bridges.cfdlab.sdf_on_grid`
and `cfdlab.mask` (`scripts/figures/fig_sdf_mask.py`).
[PNG](assets/figures/sdf_mask.png) · [SVG](assets/figures/sdf_mask.svg)

## Geometry: shape velocity

![V·n on the boundary for each θ component](assets/figures/shape_velocity.png)

**Normal shape velocity V·n for every θ component.** V = ∂X/∂θ on boundary points; colour
is V·n and arrows are (V·n) n, with n = ∇φ/|∇φ| from solid into fluid. Cylinder: θ = (cx, cy,
r), 240 points (V·n in m/m). NACA 2412: θ = (m, p, t, α), 400 points (m per unit m, p, t;
m/rad for α; positive α is nose up, so the trailing edge moves down). Data: recomputed with
`geomcap.bridges.cfdlab.boundary_velocity` (`scripts/figures/fig_shape_velocity.py`).
[PNG](assets/figures/shape_velocity.png) · [SVG](assets/figures/shape_velocity.svg)

## Meshes

![Route A O-grid](assets/figures/mesh_route_a.png)

**Route A structured O-grid, middle level (level 1, 8960 hexahedra, one cell in z).** The
`back` patch faces (z = 0) are the cells' outlines; the `body` patch is orange. Data:
`runs/pipeline/case/constant/polyMesh/{points,faces,boundary}` and
`runs/pipeline/case/geomcap_case.json` (`scripts/figures/fig_mesh_route_a.py`).
[PNG](assets/figures/mesh_route_a.png)

![Gmsh tetrahedral mesh](assets/figures/mesh_gmsh.png)

**Gmsh tetrahedral fluid mesh (h = 0.005 m, 405625 tets).** Left: triangles of the `back`
patch near the cylinder. Right: a volume slice, the exact intersection polygons of every
tetrahedron cut by the mid-plane z = w/2 = 0.005 m. Data: `runs/pipeline/fluid_volume.msh`
(read with `geomcap.core.mesh.read_mesh`) and `runs/pipeline/manifest.json`
(`scripts/figures/fig_mesh_gmsh.py`). PNG only (the SVG would hold ~30 000 polygons).
[PNG](assets/figures/mesh_gmsh.png)

![Route B snappyHexMesh mesh](assets/figures/mesh_route_b.png)

**Route B snappyHexMesh mesh around NACA 2412 (level 1, 2769 cells).** Meshed from the STL
and `checkMesh`-clean; Route B is not solved (see the [report](build-report.md)). Data:
`runs/test/l4/gate/mesh_B_L1/constant/polyMesh` and
`runs/test/l4/gate/mesh_B_L1/geomcap_case.json` (`scripts/figures/fig_mesh_route_b.py`).
[PNG](assets/figures/mesh_route_b.png)

## Flow field

![Pressure and velocity magnitude](assets/figures/flow_field.png)

**Pressure p and velocity magnitude |U| around the cylinder** (steady laminar simpleFoam,
Re = 20, Route A level 1, C_D = 5.588796, C_L = 0.009622, converged after 414 iterations).
Cell-centre values are contoured with a Delaunay triangulation of the cell centres;
triangles inside the cylinder are masked. Data: internal fields `p` and `U` of
`runs/pipeline/case/400/`, the last time directory on disk (the solve ran on to iteration
414, where all initial residuals were below 1e-12; no 414 directory was written), cell
centres from `runs/pipeline/case/constant/polyMesh`, numbers from
`runs/pipeline/case/geomcap_result.json` (`scripts/figures/fig_flow_field.py`).
[PNG](assets/figures/flow_field.png)

## Mesh convergence

![C_D vs cells](assets/figures/mesh_convergence.png)

**C_D against cell count for Route A levels 0–2** with the benchmark value 5.5795 (Schäfer
and Turek) and the Richardson extrapolation 5.575901 (ratio 2, observed order 0.585). Data:
`runs/logs/l4/test_route_a_monotone_convergence.json`
(`scripts/figures/fig_mesh_convergence.py`).
[PNG](assets/figures/mesh_convergence.png) · [SVG](assets/figures/mesh_convergence.svg)

## Smoothness in the radius

![C_D vs r](assets/figures/smoothness.png)

**C_D against r for nine converged solves** (r = 49–51 mm, level 1) with the logged quadratic
fit and its residuals (max 3.98e-6 against a total variation of 0.2583). Data:
`runs/logs/l4/test_cd_smoothness_in_radius.json` (`scripts/figures/fig_smoothness.py`).
[PNG](assets/figures/smoothness.png) · [SVG](assets/figures/smoothness.svg)

## Shape uncertainty

![C_D histogram](assets/figures/uq_histogram.png)

**Distribution of C_D over 64 Sobol realisations** with the Monte Carlo mean ± std (blue)
and the first-order estimate from 7 solves (orange). Data: `runs/uq/summary.json`
(`C_D_samples`, `mc`, `first_order`) (`scripts/figures/fig_uq_histogram.py`).
[PNG](assets/figures/uq_histogram.png) · [SVG](assets/figures/uq_histogram.svg)

![Variance contributions](assets/figures/uq_variance.png)

**First-order variance contributions** per parameter (log scale) with the finite-difference
gradients: r carries 99.17 %. Data: `runs/uq/summary.json` (`first_order.var_contributions`,
`var_fractions`, `grad`) (`scripts/figures/fig_uq_variance.py`).
[PNG](assets/figures/uq_variance.png) · [SVG](assets/figures/uq_variance.svg)

![Sobol samples](assets/figures/uq_sobol.png)

**The 64 Sobol realisations in (cx, cy, r)**, coloured by their solved C_D; C_D follows r.
Data: θ from `runs/uq/materialise_summary.json` (`per_id.*.theta`), C_D from
`runs/uq/summary.json` (`C_D_samples`), joined on the realisation id
(`scripts/figures/fig_uq_sobol.py`).
[PNG](assets/figures/uq_sobol.png) · [SVG](assets/figures/uq_sobol.svg)

## How the figures are made

```bash
uv run python scripts/figures/make_all.py        # all figures -> docs/assets/figures/
uv run python scripts/figures/make_models.py     # GLB models  -> docs/assets/models/
uv run python scripts/figures/make_frames2d.py   # 2D frames   -> docs/demos/frames2d.json
```

`make_all.py` writes `docs/assets/figures/index.json` with each figure's status and data
sources. A figure whose input under `runs/` is missing is skipped and marked
`missing-data` there; nothing is drawn from invented data. Colours follow one palette:
blue/orange/aqua for categories, a one-hue blue (or orange) ramp for magnitudes, and a
blue–grey–red diverging map for signed quantities.
