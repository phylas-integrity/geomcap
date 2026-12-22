# CFD accuracy study

Post-release study of the OpenFOAM side of geomcap 0.1.0: how far the Route A drag on the
DFG 2D-1 cylinder is from the converged value, why its observed order was only 0.585, a
first solve of the Route B NACA case, the never-run openfoam.org dictionaries, and the
Gmsh sliver tets. Decisions are in
[`docs/decisions/cfd-accuracy.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/cfd-accuracy.md).

!!! note "Defaults unchanged"
    Every v0.1.0 default (solver, schemes, meshes, Gmsh options) is unchanged. New
    behaviour is opt-in: Route A levels 3-4 and block-spec overrides, `grad_scheme`,
    `docker_runner(...)` for a second image, and Gmsh optimiser keys.

All numbers come from JSON files written by the scripts in
[`scripts/studies/cfd/`](https://github.com/phylas-integrity/geomcap/tree/main/scripts/studies/cfd)
under `runs/studies/cfd/` (not committed; rerun the scripts to regenerate them). Every
solve is resumable: a case with a valid result JSON is not solved again. OpenFOAM v2512
(`opencfd/openfoam-default:2512`, pinned by digest) unless stated otherwise.

## 1. Refinement study (Route A, nominal θ = (0.2, 0.2, 0.05) m)

Each level doubles every block's cell counts at the same total expansion ratios (ratio 2).
Solver settings are the v0.1.0 gate settings (L4-003); only `max_iter` is raised at
level 3. Source: `runs/studies/cfd/refinement.json`.

| Level | Cells | C_D | C_L | Iterations | Solver CPU (s) | Solve wall (s) |
|---|---|---|---|---|---|---|
| 0 | 2240 | 5.595243 | 0.007844 | 355 | 4.7 | 116 |
| 1 | 8960 | 5.588796 | 0.009622 | 414 | 37.4 | 65 |
| 2 | 35840 | 5.584499 | 0.010277 | 846 | 455.2 | 623 |
| 3 | 143360 | 5.582079 | 0.010491 | 2400 | 4142.0 | 57885 |

| Levels | Observed order p | Richardson C_D | Richardson − ref | GCI fine (Fs 1.25) | Asymptotic ratio |
|---|---|---|---|---|---|
| 0-1-2 | 0.585 | 5.575901 | -0.003599 | 0.1924% (±0.010746) | 0.9992 |
| 1-2-3 | 0.829 | 5.578965 | -0.000535 | 0.0698% (±0.003894) | 0.9996 |

Reference: C_D = 5.5795, C_L = 0.0106, the FeatFlow DFG 2D-1 values rounded (see
[conventions](../conventions.md)). GCI
after Roache with safety factor Fs = 1.25; "asymptotic ratio" is
GCI_medium / (2^p GCI_fine). With three grids and p taken from the same triplet this ratio
equals C_D,fine / C_D,medium by construction, so its value near 1 is not evidence of
asymptotic behaviour; the change of p between triplets is. Wall times are shared-machine
times under concurrent load; the level-3 wall time also includes a host hibernation of
about 10.8 h. Use the solver CPU column for cost.

- Levels 0-2 reproduce the v0.1.0 gate values exactly (5.595243 / 5.588796 / 5.584499).
- Level 3 gives C_D = 5.582079, 0.00258 (0.046%) above the reference. The observed order
  rises from 0.585 (levels 0-1-2) to 0.829 (1-2-3), and the Richardson value moves from
  5.575901 (0.0036 below the reference) to 5.578965 (0.00054 below). The solutions are
  still pre-asymptotic: the order has not settled, so the Richardson value and the GCI band
  (±0.0039 on level 3) are estimates, not bounds.
- **Level 4 was not run.** The level 2 → 3 growth (solver CPU per iteration ×3.21,
  iterations ×2.84) projects about 37700 s of serial solver CPU for level 4, and 13300 s
  even at level 3's iteration count; both exceed the 3 h limit. The level-3 wall time
  includes a host hibernation and is not a cost measure; its solver CPU time is 4142 s.

![C_D versus cells](../assets/img/study_cfd_refinement.png)

![Level-3 O-grid](../assets/img/study_cfd_3d_ogrid_L3.png)

## 2. Why the observed order is low

Each hypothesis was tested by experiment at levels 0-2 (level 1 for one-at-a-time
changes). Source: `runs/studies/cfd/diagnosis.json` and `runs/studies/cfd/results/*.json`.

**Families (levels 0-1-2):**

| Family | C_D L0 | C_D L1 | C_D L2 | p (L0-2) | Richardson |
|---|---|---|---|---|---|
| default | 5.595243 | 5.588796 | 5.584499 | 0.585 | 5.575901 |
| lin | 5.559908 | 5.579680 | 5.582267 | 2.934 | 5.582657 |
| lsq | 5.651012 | 5.639408 | 5.628158 | 0.045 | 5.270875 |
| lup | 5.595243 | 5.588796 | 5.584499 | 0.585 | 5.575901 |
| uni | 5.517594 | 5.579342 | 5.582803 | 4.157 | 5.583008 |

**One change at a time (level 1 unless stated; default level-1 C_D 5.588796, level-2
5.584499):**

| Variant | C_D | C_L | Iterations | Final residuals (max) | C_D change, last 200 |
|---|---|---|---|---|---|
| dir_c_L1 | 5.580095 | 0.009582 | 639 | 2.8e-11 | 1.6e-07 |
| dir_d_L1 | 5.589906 | 0.009599 | 439 | 1.0e-12 | 6.9e-09 |
| dir_r_L1 | 5.594034 | 0.010254 | 617 | 1.8e-11 | 2.3e-07 |
| gd1_L1 | 5.582008 | 0.009771 | 410 | 7.8e-13 | 3.7e-08 |
| tight_L1 | 5.588796 | 0.009622 | 514 | 8.9e-13 | 1.4e-11 |
| tight_L2 | 5.584499 | 0.010277 | 1200 | 9.2e-13 | 5.6e-11 |

**Refuted by the data**

- *(c) Iterative convergence.* With residualControl 1e-11 instead of 1e-8 the C_D changes
  by −2.0e-12 (level 1) and −3.5e-9 (level 2), six orders of magnitude below the
  level-to-level changes.
- *(b) The `bounded` keyword.* Bounded and unbounded `linearUpwind` agree to ≤ 1e-12 in C_D
  at levels 0-2.
- *(a) Non-uniform refinement.* Every block's in-plane counts double from each level to
  the next (levels 0-4) with identical gradings, parsed from the blockMeshDicts written by
  classy_blocks.

**Supported by the data**

- *The level 0-2 meshes are pre-asymptotic.* The default family's order rises from 0.585 to
  0.829 when level 3 is added (§1).
- *(a) Directional errors of opposite sign.* At level 1, doubling only the radial count
  raises C_D by 0.005238, doubling only the circumferential count lowers it by 0.008701,
  and doubling only the downstream count raises it by 0.001110; doubling all of them lowers
  it by 0.004297. The level-to-level change is a difference of partly cancelling directional
  errors, which converge at different rates, so the observed order of their sum is not the
  scheme's order.
- *(d) Downstream cells.* Making the downstream block uniform (g_d = 1 instead of 5) changes
  level-1 C_D by −0.006788, more than the whole level 1 → 2 step.
- *(b) Convection scheme, as the cause of the low order: refuted.* With central differencing (`div(phi,U) Gauss linear`) the family
  approaches from below with observed order 2.93 (levels 0-1-2) and C_D 5.582267 at level 2.
  At level 3 it gives C_D 5.581547, against 5.582079 for the default scheme, so the central sequence is not monotone over levels 1-2-3 (5.579680, 5.582267, 5.581547) and has no observed order there. The gap between the two schemes, though, shrinks by a factor of 3.9, 4.1 and 4.2 per level (−0.035335, −0.009117, −0.002231, −0.000533 at levels 0-3), which is second order (log₂ ratios 1.95, 2.03, 2.07). The two schemes converge to a common limit, and the linearUpwind part of the error behaves as second order; the low observed order of the default family does not come from the convection scheme.
- *(b) Gradient scheme.* `leastSquares` gradients give C_D 0.049-0.072 above the reference
  at every level and an order of 0.045; the default `Gauss linear` is far better here.

![Order diagnosis](../assets/img/study_cfd_diagnosis.png)

**What the gates would give with central differencing** (an existing option, not proposed as a default; CFD-005):
L4.3 monotone convergence C_D 5.559908 / 5.579680 / 5.582267 (differences +0.019772,
+0.002587: same sign, shrinking, so the gate passes). The L5 nominal level-1 C_D would move
from 5.588796 to 5.579680, so the UQ, smoothness and pipeline numbers would all need a
rerun.

**Hypotheses, untested**

- The O-grid's maximum non-orthogonality stays at 45.3-46.1° from level 1 to level 3
  (checkMesh): the square-corner cells do not become more orthogonal under refinement.
  Whether this limits the order was not isolated.
- Why the radial and circumferential contributions have opposite signs (which part of the
  flow each comes from) was not investigated.

## 3. Route B: NACA 2412 solved

The snappyHexMesh case of v0.1.0 (meshed, never solved), with the flow set-up that
`write_case(route="B")` writes: U∞ = 1 m/s, chord c = 1 m, ν = 1e-3 m²/s, so **Re = 1000**;
α = 0; steady laminar `simpleFoam` with the Route A solver settings; slip walls at
y = ±4c; p = 0 at the outlet x = 6c. Coefficients per unit span (magUInf 1, lRef 1,
Aref = w). Source: `runs/studies/cfd/route_b.json`.

| Level | Cells | C_D | C_L | Iterations | Converged | checkMesh failed |
|---|---|---|---|---|---|---|
| 0 | 2340 | 0.111501 | -0.023175 | 433 | True | 0 |
| 1 | 2769 | 0.118025 | 0.020262 | 428 | True | 0 |
| 2 | 5947 | 0.120112 | 0.024483 | 424 | True | 0 |

C_D changes by 0.0065 from level 0 to 1 and by 0.0021 from 1 to 2; C_L changes sign between
levels 0 and 1. These meshes are coarse (snappyHexMesh surface levels 3-5, no layers), and
three levels are not enough for an error estimate. No published reference is compared: none
was verified for NACA 2412 at Re = 1000 and α = 0.

![Route B wall Cp](../assets/img/study_cfd_route_b_cp.png)

C_p uses the owner-cell pressure of each airfoil face (the `body` patch is zeroGradient in
p), with p = 0 at the outlet as reference; the scatter near the leading edge comes from the
snapped cells there. Source: `runs/studies/cfd/route_b_cp.json`.

![NACA flow](../assets/img/study_cfd_3d_naca_flow.png)

## 4. openfoam.org dictionaries

The `flavour="openfoam.org"` dictionaries were run for the first time, on the nominal
Route A level-1 case, in `openfoam/openfoam11-paraview510:11` (digest
`sha256:fd10956e0b1eb70f9808baf2857e4baf846a0f6f272f73b6d00546eae96be181`). That is the
newest openfoam.org image on Docker Hub: the `openfoam` namespace has no openfoam12 or 13
repository. Three fixes were needed, each found by running (CFD-008): quoted library names
(`libs ("libforces.so")`), the coefficient file name `forceCoeffs.dat`, and `Time = Ns` log
lines. The runner reaches the image through
`openfoam.docker_runner(image, container, env_script="/opt/openfoam11/etc/bashrc",
user="root")`; `get_runner()` is unchanged.

| Build | C_D | C_L | Iterations | Converged |
|---|---|---|---|---|
| openfoam.org 11 (`foamRun`, `incompressibleFluid`) | 5.588796357 | 0.009622206 | 414 | True |
| openfoam.com v2512 (`simpleFoam`) | 5.588796357 | 0.009622206 | 414 | True |

The two agree to 2.8e-10 in C_D (5.0e-11 relative) and 4.6e-13 in C_L, with the same
iteration count. Source: `runs/studies/cfd/org.json`.

## 5. Sliver tets (Gmsh, thin extrusions)

[`docs/decisions/L3.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/L3.md) L3-007 reported a minimum scaled Jacobian (SJ) near 5e-5 on the
CylinderChannel fluid. The meshes of the L3 quality gate that showed slivers, plus the
fluid at h = w/2 = 0.005 m, were re-meshed with the opt-in Gmsh optimiser keys. SJ is the
same metric as `volume.mesh_quality`. Source: `runs/studies/cfd/slivers.json`.

| Mesh | h (m) | Variant | Tets | Min SJ | p1 SJ | Median SJ | SJ < 1e-3 | Wall (s) |
|---|---|---|---|---|---|---|---|---|
| cylinder_channel fluid | 0.04 | default | 4182 | 4.65e-05 | 0.187 | 0.289 | 2 | 23 |
| cylinder_channel fluid | 0.04 | netgen | 5192 | 2.69e-02 | 0.157 | 0.284 | 0 | 9 |
| cylinder_channel fluid | 0.04 | netgen_thr06 | 5207 | 1.25e-01 | 0.158 | 0.284 | 0 | 22 |
| cylinder_channel fluid | 0.04 | thr06 | 4175 | 4.65e-05 | 0.192 | 0.289 | 1 | 9 |
| cylinder_channel fluid | 0.02 | default | 17192 | 2.11e-01 | 0.282 | 0.515 | 0 | 17 |
| cylinder_channel fluid | 0.02 | netgen | 18652 | 1.86e-01 | 0.283 | 0.513 | 0 | 26 |
| cylinder_channel fluid | 0.02 | netgen_thr06 | 18695 | 1.83e-01 | 0.286 | 0.512 | 0 | 59 |
| cylinder_channel fluid | 0.02 | thr06 | 17256 | 2.22e-01 | 0.261 | 0.508 | 0 | 20 |
| cylinder_channel fluid | 0.01 | default | 65671 | 6.27e-04 | 0.313 | 0.612 | 3 | 41 |
| cylinder_channel fluid | 0.01 | netgen | 69029 | 9.96e-02 | 0.403 | 0.612 | 0 | 342 |
| cylinder_channel fluid | 0.01 | netgen_thr06 | 68832 | 7.39e-02 | 0.405 | 0.612 | 0 | 186 |
| cylinder_channel fluid | 0.01 | thr06 | 65228 | 6.27e-04 | 0.400 | 0.612 | 3 | 92 |
| cylinder_channel fluid | 0.005 | default | 405625 | 1.76e-01 | 0.423 | 0.679 | 0 | 440 |
| cylinder_channel fluid | 0.005 | netgen | 406876 | 2.64e-01 | 0.494 | 0.684 | 0 | 913 |
| cylinder_channel fluid | 0.005 | netgen_thr06 | 406829 | 2.86e-01 | 0.498 | 0.684 | 0 | 2060 |
| cylinder_channel fluid | 0.005 | thr06 | 403099 | 1.76e-01 | 0.497 | 0.680 | 0 | 604 |
| naca4 solid | 0.01 | default | 14397 | 6.44e-05 | 0.217 | 0.466 | 3 | 15 |
| naca4 solid | 0.01 | netgen | 15779 | 7.50e-04 | 0.254 | 0.503 | 2 | 58 |
| naca4 solid | 0.01 | netgen_thr06 | 15718 | 1.20e-03 | 0.249 | 0.500 | 0 | 50 |
| naca4 solid | 0.01 | thr06 | 14252 | 2.51e-04 | 0.229 | 0.467 | 2 | 46 |

SJ < 1e-3 counts the sliver tets. Findings:

- **h ≤ w/2 removes the slivers.** At h = 0.005 m = w/2 the default Gmsh settings give a
  minimum SJ of 0.176 with no tet below 1e-3, but 405625 tets (6.2 times the 65671 at
  h = 0.01).
- **`optimize_netgen=1` raises the minimum by orders of magnitude where slivers occur:**
  4.65e-5 → 0.0269 at h = 0.04 and 6.27e-4 → 0.0996 at h = 0.01 on the fluid, and
  6.44e-5 → 7.50e-4 on the Naca4 solid. It adds 0.3-24% more tets and meshes up to
  8 times slower (342 s instead of 41 s at h = 0.01; 913 s instead of 440 s at h = 0.005). At h = 0.02, which has no slivers, it lowers
  the minimum slightly (0.211 → 0.186). With `optimize_threshold=0.6` in addition the
  minimum rises further at h = 0.04 (0.125) and on the Naca4 solid (1.20e-3, no tet below
  1e-3).
- **`optimize_threshold=0.6` alone does not touch the slivers** (minimum unchanged at
  4.65e-5 and 6.27e-4); it raises p1 only.
- **Defaults unchanged** (CFD-010). The v0.1.0 quality gate (no inverted tet, minimum SJ
  reported) already passes. Netgen changes the tet counts that the L3 volume-convergence
  gate and the pipeline numbers are based on, and it does not clear every sliver on the
  Naca4 solid. The keys are opt-in: `volume_mesh(step, h, optimize_netgen=1)`.

![SJ histograms](../assets/img/study_cfd_slivers.png)

## Reproduce

```bash
uv sync --group examples
uv run python scripts/studies/cfd/run_refinement.py solve 0 1 2 3
uv run python scripts/studies/cfd/run_diagnosis.py solve          # levels 0-2 variants
uv run python scripts/studies/cfd/run_diagnosis.py solve lin_L3
uv run python scripts/studies/cfd/run_route_b.py 0 1 2
uv run python scripts/studies/cfd/run_org.py                     # needs the OF-11 image
uv run python scripts/studies/cfd/run_slivers.py
uv run python scripts/studies/cfd/fig_study_cfd.py
uv run python scripts/studies/cfd/render_study_cfd.py
```
