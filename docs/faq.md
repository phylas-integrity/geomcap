# FAQ

**Do I need OpenFOAM or Docker to use geomcap?**
No. Geometry, the differentiable SDF and mask, meshing, UQ sampling, moments and GLB export
all run without a solver. The [tutorials](tutorial/index.md) need none. Solves need OpenFOAM,
which geomcap reaches through a Docker or WSL runner; see the
[OpenFOAM backend](openfoam-backend.md).

**Does it run on a GPU?**
Nothing in the test suite or the docs uses one. The JAX code is plain `jax.numpy` and is
validated on CPU in float64 only.

**Why is float64 forced on?**
Importing `geomcap` sets `jax_enable_x64`. The gradient checks against finite differences
and the two boundary-velocity routes agree to about 1e-16, which float32 cannot show.
Import `geomcap` before creating any JAX array.

**Which units?**
SI, metres, throughout. Parameters carry a unit string in `ParamSpace`.

**Why does my mask area differ from the exact area?**
The mask is a smoothed indicator of width `eps = 1.5 h`, so its area differs from the exact
area by an amount that falls at second order in `h`. At `h = 0.0025` m the cylinder's mask area is
3.6e-5 m² above `pi r²` ([tutorial 1](tutorial/01-parameters-to-mask.md)).

**Which gradient should I trust, `jax.grad` of the mask or the boundary integral?**
They agree to better than 1e-6 m (absolute, against 2 pi r = 0.314159 m) on the cylinder (tutorial 2). The boundary integral does not
depend on the grid; the mask gradient does. When they disagree, check that `eps` scales with
`h`.

**Can I differentiate through the OpenFOAM solve?**
No. OpenFOAM is a separate process. geomcap supplies `dX/dtheta` and the boundary-integral
`shape_gradient`; the first-order UQ estimate differentiates the solver output by central
finite differences, which costs `2 d + 1` solves.

**Why are there two meshing routes?**
Route A is a structured O-grid whose topology is identical for every `theta`, so the output
is smooth in the parameters. Route B meshes an STL with snappyHexMesh and works for shapes
with no block structure, such as the NACA section. See the [OpenFOAM backend](openfoam-backend.md).

**Why is Gmsh run in a subprocess?**
Gmsh is GPL-2.0-or-later per its metadata, so it runs as a separate process that exchanges
files with geomcap. Only `discretize/gmsh_worker.py` imports it, and
`tests/contract/test_import_isolation.py` enforces that. See the
[licence boundary in the README](https://github.com/phylas-integrity/geomcap#licence-boundary).

**Some mesh has sliver tetrahedra. Is that a bug?**
It is a known property of the thin extruded domain with default Gmsh options; see
[limitations](limitations.md).

**How do I cite it?**
See `CITATION.cff` and the "How to cite" section of the README.

**Where are the decision records that the code comments mention (`D-016`, `L4-003`)?**
In the git history at tag `v0.2.0`: `DECISIONS.md` and `docs/decisions/`.
