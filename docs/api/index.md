# API reference

Every public module, function, class and method of `geomcap`, with its signature and
docstring. The pages are generated from the source by `scripts/docs/gen_api.py` and a
test fails if they are stale. Names that start with an underscore are private and are
not listed.

| Page | Contents | Public functions | Public classes |
|---|---|---|---|
| [core](core.md) | Parameters, geometry protocol, mesh container and shared types. | 10 | 5 |
| [shapes](shapes.md) | The shipped geometries: the DFG cylinder channel and NACA 4-digit sections. | 10 | 2 |
| [cad](cad.md) | Exact B-rep construction, STEP/IGES/BREP/STL I/O and healing (OCCT). | 12 | 1 |
| [diff](diff.md) | Differentiable SDFs, smoothed indicator and boundary velocity in pure JAX. | 24 | 0 |
| [discretize](discretize.md) | Gmsh meshing, patch tagging, and the OpenFOAM case writers and runners. | 59 | 6 |
| [uq](uq.md) | Priors, Sobol sampling, the per-realisation driver and moment estimates. | 17 | 5 |
| [viz](viz.md) | GLB export with per-vertex fields and field helpers. | 10 | 0 |
| [bridges](bridges.md) | Plain-array functions for external JAX solvers. | 5 | 0 |
| [parallel and top level](misc.md) | Top-level package and process-pool helpers. | 2 | 0 |

The theory behind these functions is in the
[theory book](https://phylas-integrity.github.io/geomcap/theory/); how they fit
together is in the [architecture](../architecture.md).
