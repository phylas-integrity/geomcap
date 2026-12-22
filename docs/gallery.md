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
and `checkMesh`-clean. The 0.1.0 gates do not solve Route B; the
[CFD accuracy study](studies/cfd-accuracy.md) does. Data:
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

**C_D against cell count for Route A levels 0–2** with the reference value 5.5795 (FeatFlow
DFG 2D-1 value, rounded; see [conventions](conventions.md)) and the Richardson extrapolation 5.575901 (ratio 2, observed order 0.585). Data:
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

## Animations

The `runs/...` sources below are build artefacts and are not shipped in the repository.

![Sweeping the cylinder radius: SDF, mask and C_D](assets/img/anim_shape_sweep.gif)

*Radius r swept over 49–51 mm: φ and χ recomputed per frame with `geomcap.bridges.cfdlab`; the dots are the 9 converged OpenFOAM solves (Route A level 1), the moving marker is interpolated along their quadratic fit. Data: `runs/logs/l4/test_cd_smoothness_in_radius.json` (`scripts/visuals2d/anim_shape_sweep.py`).*

![The 64 Sobol realisations and the C_D histogram](assets/img/anim_uq_samples.gif)

*The 64 Sobol realisations and the C_D histogram building up, ending with Monte Carlo 5.5893 ± 0.0644 against first order 5.5888 ± 0.0648. Data: `runs/uq/materialise_summary.json`, `runs/uq/summary.json` (`scripts/visuals2d/anim_uq_samples.py`).*

## 3D views

Rendered off-screen with PyVista/VTK (`uv run python scripts/visuals3d/make_all.py`).

![CylinderChannel fluid domain coloured by boundary patch](assets/img/3d_channel_patches.png)

*CylinderChannel fluid domain with every boundary patch (inlet, outlet, walls, body, front, back), front cut away upstream and thickness drawn x10. Source: `runs/pipeline/fluid_volume.msh`.*

![Rotating view of the channel patches and surface mesh around the cylinder.](assets/img/anim_channel_orbit.gif)

*Orbit around the cylinder region: boundary triangles by patch, front removed upstream of the axis, thickness drawn x4. Source: `runs/pipeline/fluid_volume.msh`.*

![Gmsh tetrahedral mesh cut away at the cylinder](assets/img/3d_tet_cutaway.png)

*Gmsh tet mesh (405,625 tets) around the cylinder with one quadrant cut away, thickness drawn x4. Source: `runs/pipeline/fluid_volume.msh`.*

![Route A hex O-grid around the cylinder](assets/img/3d_route_a_mesh.png)

*Route A blockMesh O-grid (8,960 hex cells, one cell through the thickness), read back with VTK's OpenFOAM reader. Source: `runs/pipeline/case/constant/polyMesh`.*

![Pressure on the cylinder with velocity magnitude and streamlines](assets/img/3d_pressure_body.png)

*Kinematic pressure on the cylinder wall, |U| on the back plane and mid-plane streamlines from the Route A simpleFoam run at iteration 400. Source: `runs/pipeline/case/400/p`, `runs/pipeline/case/400/U`.*

![Rotating view of the cylinder coloured by pressure with the flow plane.](assets/img/anim_pressure_orbit.gif)

*Orbit around the cylinder coloured by pressure, with the |U| plane and streamlines. Source: `runs/pipeline/case/400/`.*

![NACA 2412 extruded solid](assets/img/3d_naca_solid.png)

*NACA 2412 extruded solid built by `Naca4().to_stl`, thickness drawn x10. Source: `geomcap/shapes/naca4.py`.*

![Route B snappyHexMesh around the NACA 2412](assets/img/3d_naca_snappy.png)

*Route B snappyHexMesh around the airfoil, cropped to the near field, thickness drawn x10. Source: `runs/test/l4/gate/mesh_B_L1/constant/polyMesh`.*

![Geometric spread of the 64 UQ realisations](assets/img/3d_uq_overlay.png)

*The 64 UQ realisation cylinders, stacked along z in id order, with deviations from the nominal theta drawn x12 and radius in colour. Source: `runs/uq/materialise_summary.json`.*

## Computed from the API alone

These three figures need no solver output. `scripts/docs/make_docs_figures.py` computes every
plotted value from geomcap calls with fixed seeds and writes the numbers next to the images in
`docs/assets/data/tutorial_figures.json`.

![Mask area error against grid spacing for the nominal cylinder](assets/figures/tutorial_mask_convergence.png)

*Mask area error of the nominal cylinder (cx, cy, r) = (0.2, 0.2, 0.05) m on uniform grids of
20 to 328 cells across the 0.41 m channel, eps = 1.5 h. The dashed line has slope 2. Source:
`mask_convergence` in `scripts/docs/make_docs_figures.py`; [tutorial 1](tutorial/01-parameters-to-mask.md).*

![Error of the boundary-integral shape gradient against the number of boundary points](assets/figures/tutorial_gradient_check.png)

*Error of `shape_gradient(g = 1)` for dA/dr of the nominal cylinder against the exact 2 pi r, for
8 to 2048 boundary points. The error is that of the chord polygon and falls with slope -2.
Source: `gradient_check` in the same script; [tutorial 2](tutorial/02-shape-derivatives.md).*

![RMS error of the sample mean for Sobol and independent samples](assets/figures/tutorial_qmc_vs_mc.png)

*RMS error of the sample mean of pi r^2 under the default cylinder prior (truncated normals,
r ~ N(0.05, 0.0005^2) truncated at 4 sigma) for N = 16 to 1024, over 20 seeds each, scrambled Sobol
against independent uniform draws mapped through the same inverse CDF. The exact mean is by
quadrature of the truncated density. Source: `qmc_vs_mc` in the same script;
[tutorial 3](tutorial/03-shape-uncertainty.md).*
