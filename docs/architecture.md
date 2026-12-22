# Architecture

geomcap is a pipeline of small subpackages around one frozen contract (`geomcap.core`).
Each stage consumes the previous one through plain files or arrays, so heavy or copyleft
back-ends stay behind narrow boundaries.

```mermaid
flowchart LR
    theta["theta<br/>(ParamSpace)"] --> shapes["geomcap.shapes<br/>CylinderChannel, Naca4"]
    shapes --> cad["geomcap.cad<br/>B-rep (build123d / OCP)"]
    shapes --> diff["geomcap.diff<br/>SDF, chi, V (pure JAX)"]
    cad -->|STEP| gmsh["gmsh_worker<br/>(separate process)"]
    gmsh -->|.msh| mesh["geomcap.discretize<br/>surface / volume Mesh"]
    cad -->|STL| foam
    shapes --> foam["discretize.openfoam<br/>case writing (foamlib, classy_blocks)"]
    foam -->|case dir| runner["Runner<br/>Docker / WSL"]
    runner -->|C_D, C_L, fields| uq["geomcap.uq<br/>Sobol, MC, first order"]
    mesh --> viz["geomcap.viz<br/>GLB + per-vertex fields"]
    runner -->|wall p| viz
    diff --> bridge["geomcap.bridges.cfdlab<br/>arrays for JAX solvers"]
```

## Subpackages

| Package | Responsibility | Key back-ends |
|---|---|---|
| `geomcap.core` | `Param`, `ParamSpace`, the `Geometry` protocol, `Mesh`, constants, `runs_dir()` | NumPy, JAX, meshio |
| `geomcap.shapes` | reference shapes; their JAX `sdf` and `boundary_points` depend only on `geomcap.diff`; heavy methods delegate lazily | none at import |
| `geomcap.cad` | exact solids and fluid domains, STEP/BREP/STL/IGES I/O, healing | build123d, OCP (OCCT) |
| `geomcap.diff` | SDF primitives, polygon SDF, booleans, indicator, boundary velocity (two routes) | JAX, NumPy only |
| `geomcap.discretize` (meshing) | Gmsh worker, surface and tet meshes, patch tagging, quality, pytetwild fallback | Gmsh (subprocess), trimesh, manifold3d, pytetwild |
| `geomcap.discretize` (OpenFOAM) | Route A O-grid, Route B snappyHexMesh, case writing, runners, log parsing, field reading | foamlib, classy_blocks, OpenFOAM (external) |
| `geomcap.uq` | priors, Sobol sampling, realisation driver, Monte Carlo and first-order moments | SciPy; back-ends only through lazy calls into `discretize` |
| `geomcap.viz` | GLB export and read-back, patch surfaces, face-to-vertex fields | trimesh |
| `geomcap.bridges` | the array contract for external JAX solvers | `geomcap.diff`, `geomcap.shapes` |

## Data flow

1. **Parameters.** A shape owns a `ParamSpace` that orders theta and gives nominal values
   and validity bounds. `space.pack` / `space.unpack` convert between dicts and theta.
2. **Exact geometry.** `geometry.brep()` and `fluid_brep()` build OCCT solids. Meshing goes
   through a STEP cache under `runs/cache/<shape>/<theta_key>/<domain>.step`, written
   atomically, so repeated meshing of the same theta reuses one file.
3. **Differentiable geometry.** `geometry.sdf()` returns `phi(x, theta)`, a pure JAX function
   of the 2D cross-section. The indicator, normals and boundary velocity are built on it.
   Nothing here needs OCP.
4. **Meshing.** The Gmsh worker is started with `sys.executable -m
   geomcap.discretize.gmsh_worker --job job.json`. It imports the STEP, classifies every
   B-rep face against ordered `PatchRule`s (plane, cylinder, any) and writes a mesh with
   named physical groups plus a JSON report. If a surface is not watertight, `volume_mesh`
   falls back to pytetwild and re-tags the boundary with the same rules.
5. **OpenFOAM.** `write_case` writes a complete case on the host with foamlib (Route A for
   `CylinderChannel`, Route B for STL input). `mesh_case` and `run_case` run OpenFOAM through
   a `Runner`; results come back as a dict (C_D, C_L, residuals, iterations, convergence,
   log paths). See [`openfoam-backend.md`](openfoam-backend.md).
6. **Uncertainty.** `uq.sampling` draws scrambled Sobol samples of a prior, materialises each
   realisation in its own process under `runs/uq/<id>/`, and solves them (at most 4 at a
   time). `uq.moments` computes Monte Carlo moments with bootstrap intervals and the
   first-order estimate from central finite differences.
7. **Output.** `viz.gltf.write_glb` writes a surface mesh with per-vertex fields (for example
   wall pressure sampled from the converged case). `examples/viewer.html` displays it.

## Design choices worth knowing

- **Patch tagging by geometric rules, not face indices.** Rules depend only on theta, so
  they are stable across theta and across meshers (Gmsh, pytetwild re-tagging,
  snappyHexMesh) ([`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) D-008).
- **One topology for every theta (Route A).** The classy_blocks O-grid keeps the same blocks,
  counts and gradings over the whole parameter box, so the mesh deforms smoothly and C_D is
  smooth in theta, which the first-order UQ estimate relies on (L4-002).
- **GLB precision.** glTF has no float64, so each field is stored as float32 plus a float32
  residual attribute (`_NAME_LO`); positions are float32 as glTF requires (L6-001).
- **Process-level parallelism only.** The UQ driver runs each realisation in its own
  process (L5-010), with at most 4 workers.
- **No caching of solver results.** `write_case` deletes existing time directories, so every
  reported number comes from a fresh solve.

## Licence boundary

| Component | Licence (declared) | Where it may appear |
|---|---|---|
| Gmsh | GPL-2.0-or-later | `import gmsh` only in `discretize/gmsh_worker.py`, run as a separate process |
| foamlib | GPL-3.0-only | only `discretize/openfoam.py` and `discretize/foam_*.py` |
| classy_blocks | MIT | kept with foamlib: only `discretize/openfoam.py` and `discretize/foam_*.py` |
| OpenFOAM | GPL | never imported; runs in Docker or an external install through the runner |
| three.js r170 | MIT | vendored under `examples/vendor/` for the viewer |

`tests/contract/test_import_isolation.py` enforces the import rules, statically (AST) and
with a runtime probe. See `NOTICE` and `LICENSES.md`.

## Directories

```
geomcap/            the package (layout in docs/validation.md §4.1)
tests/contract/     frozen contract: protocol, params, mesh, import isolation
tests/l1_cad/ ...   acceptance and unit tests per subpackage (l1_cad, l2_diff, l3_mesh,
tests/l6_viz/       l4_openfoam, l5_uq, l6_viz)
examples/           run_pipeline.py, run_uq.py, viewer.html, vendor/ (three.js)
tools/              gen_licenses.py
docs/               this documentation; decisions/ holds the per-area decision logs
runs/               generated output (git-ignored; GEOMCAP_RUNS_DIR overrides)
```
