# How-to guides

Short recipes. Each one names the files it touches and the test or command that tells you it
worked.

## Evaluate a shape on your own grid

```python
import jax.numpy as jnp
import geomcap
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import Naca4

geo = Naca4()                          # NACA 2412 at alpha = 0
h = 0.01
x = (jnp.arange(120) + 0.5) * h
y = (jnp.arange(60) + 0.5) * h - 0.3
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)
chi = cfdlab.mask(grid, geo.theta, default_eps(h), geometry=geo)
```

`geometry=` takes any object that satisfies the `Geometry` protocol. See the
[bridge API](bridge-api.md) for the four array functions and their semantics.

## Choose the mask width and the mesh size

- Mask width: `eps = default_eps(h) = 1.5 h` for grid spacing `h`. Gate L2.3 measures second-order
- Surface and tetrahedral meshes: pass the target size `h` to `surface_mesh` and `volume_mesh`.
  The channel is `w = 0.01` m thick, and the default Gmsh options produce sliver tetrahedra
  unless `h <= w / 2` (see [limitations](limitations.md)).

## Add a geometry

1. Write the parameter space (`ParamSpace` of `Param` with name, nominal, bounds and unit) and
   a pure-JAX `sdf(x, theta)` that is differentiable in `theta`. Use the primitives in
   `geomcap.diff.sdf` (`circle_sdf`, `box_sdf`, `polygon_sdf`, `smooth_union`, ...).
2. Write the B-rep builder in `geomcap/cad/build.py` that takes the same `theta`.
3. Write a class that inherits `HeavyMixin` and defines `_build(domain)`, `patch_rules(domain)`
   and `_key_extra()`, and implements `with_theta`, `sdf` and `boundary_points`
   (copy `geomcap/shapes/naca4.py`, the shorter of the two).
4. Add tests next to the existing ones: SDF against the OCCT tessellation, `jax.grad` against
   central differences, and both boundary-velocity routes against each other
   (`tests/l2_diff/`). These are the gates every shipped shape passes.
5. Add the class to `geomcap/shapes/__init__.py` and run `uv run python scripts/docs/gen_api.py`
   so the [API reference](api/index.md) lists it.

## Run a solve with OpenFOAM

```bash
docker pull opencfd/openfoam-default:2512
uv run python examples/run_pipeline.py --level 1
```

Without Docker the pipeline stops after meshing (`--skip-openfoam`). The runner backends and
environment variables are on the [OpenFOAM backend](openfoam-backend.md) page, and the tests
that need a solver carry the `openfoam` marker and skip themselves when there is none.

## Run a small shape-UQ study

```bash
uv run python examples/run_uq.py --workers 2
```

This solves 64 realisations at level 1. For a study that needs no solver, follow
[tutorial 3](tutorial/03-shape-uncertainty.md). Use `--reuse` to continue from existing
realisation folders.

## Regenerate the figures, the API reference and the tutorial outputs

```bash
uv run python scripts/figures/make_all.py          # gallery figures (some need runs/ data)
uv run python scripts/docs/make_docs_figures.py    # figures that need only geomcap
uv run python scripts/docs/gen_api.py              # API reference pages
uv run python scripts/docs/run_tutorials.py        # tutorial outputs
```

`tests/docs/` fails if the API reference is stale and runs every tutorial block.

## Build the docs locally

```bash
uv run --no-project --with mkdocs-material==9.8.2 mkdocs build --strict
uv run --locked --only-group book jupyter-book build book/ --warningiserror --keep-going
```

The first builds this site, the second the theory book that is served under `/theory/`.

## Check a geometry for mesh problems

```python
from geomcap.discretize import mesh_util
from geomcap.shapes import CylinderChannel

mesh = CylinderChannel().volume_mesh(0.01)
tets = mesh.cells["tetra"]
print(mesh_util.tet_signed_volumes(mesh.points, tets).min())   # must be > 0
```

A negative signed volume is an inverted tetrahedron; the meshing gates require none.
