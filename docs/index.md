# geomcap

**Parametric CAD to analysis-ready geometry, with shape-parameter uncertainty.**

geomcap takes a vector of shape parameters θ and produces everything a simulation needs from
it: an exact B-rep (STEP, STL), a differentiable signed distance function, solid mask and
boundary velocity in pure JAX, tagged surface and volume meshes, a ready-to-run OpenFOAM case
with force coefficients, Monte Carlo and first-order uncertainty estimates over manufacturing
tolerances, and GLB files with per-vertex fields for viewing. It is validated end to end
against the DFG 2D-1 cylinder benchmark, and every gate is an ordinary test.

```mermaid
flowchart LR
    T["θ<br/>shape parameters"] --> B["exact B-rep<br/>build123d / OCCT<br/>STEP, STL"]
    T --> S["SDF, mask χ,<br/>boundary velocity<br/>(pure JAX)"]
    B -->|STEP| M["surface and volume meshes<br/>tagged patches<br/>(Gmsh worker, fTetWild)"]
    T --> RA["Route A<br/>O-grid from θ<br/>(classy_blocks)"]
    B -->|STL| RB["Route B<br/>snappyHexMesh"]
    RA --> F["OpenFOAM case<br/>mesh, steady solve,<br/>C_D, C_L"]
    RB --> F
    F --> U["UQ<br/>64 Sobol realisations<br/>MC vs first order"]
    M --> G["GLB<br/>per-vertex fields"]
    F -->|wall p| G
    S --> J["JAX solvers<br/>bridges/cfdlab.py"]
```

![Pressure and velocity magnitude around the DFG 2D-1 cylinder](assets/figures/flow_field.png)

*Pressure and velocity magnitude of the converged nominal case (Route A, level 1). Data:
`runs/pipeline/case/400/` - see the [gallery](gallery.md#flow-field).*

## Validated results

Numbers are copied from the [validation report](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) (§1 and §3), which cites the log file
each one was read from. OpenFOAM v2512 (openfoam.com) in Docker.

| DFG 2D-1, nominal θ = (0.2, 0.2, 0.05) m, Route A finest level | geomcap | Reference ([conventions](conventions.md)) | Error |
|---|---|---|---|
| C_D | 5.584499 | 5.5795 | 0.0050 (0.090 %) |
| C_L | 0.010277 | 0.0106 | 0.00032 |

| Shape uncertainty, 64 Sobol realisations at level 1 | Mean C_D | Std C_D | 95 % CI (std) |
|---|---|---|---|
| Monte Carlo (64 solves) | 5.589317 | 0.064361 | [0.053125, 0.073301] |
| First order (7 solves) | 5.588796 | 0.064795 | |

The radius carries 99.17 % of the first-order variance (∂C_D/∂r = 129.118 per metre).

## Explore

<div class="grid cards" markdown>

- **[Getting started](getting-started.md)**: install with uv, run the pipeline and the UQ study.
- **[Tutorials](tutorial/index.md)**: four executed walk-throughs (mask, shape derivatives, shape
  uncertainty, CAD to GLB) that run on a laptop CPU with no solver.
- **[Theory in brief](theory.md)** and the **[how-to guides](howto.md)**: the equations
  geomcap implements, and recipes for common tasks.
- **[API reference](api/index.md)**: every public module, function and class with its docstring.
- **[FAQ](faq.md)**, **[glossary](glossary.md)** and **[limitations](limitations.md)**.
- **[Gallery](gallery.md)**: SDF and mask, shape velocity, meshes, flow field, convergence and
  UQ figures, each with the file it was drawn from.
- **[2D demo](demos/2d.md)**: scrub φ and χ of the cylinder over r and of the NACA 2412 over α.
- **[3D demo](demos/3d.md)**: wall pressure on the cylinder, the NACA 2412 solid and the
  fluid-domain patches in the browser.
- **[Bridge API](bridge-api.md)**: `mask`, `sdf_on_grid`, `boundary_velocity`,
  `shape_gradient` for JAX solvers.
- **[Validation](validation.md)**: every gate, tolerance and measured value; the original
  [validation report](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) is in the git history.
- **[Theory book](https://phylas-integrity.github.io/geomcap/theory/)**: the mathematics behind
  the pipeline (signed distance, smoothed masks, shape derivatives, meshing, flow and UQ), with
  definitions, proofs and executable notebooks.

</div>
