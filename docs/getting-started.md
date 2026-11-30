# Getting started

This page is a short version of the
[README](https://github.com/phylas-integrity/geomcap/blob/main/README.md).

## Install

geomcap uses [uv](https://docs.astral.sh/uv/) and Python 3.12. All versions are pinned in
`uv.lock`.

```bash
git clone https://github.com/phylas-integrity/geomcap
cd geomcap
uv sync --locked
uv run pytest tests/contract -q
```

It runs on Linux and natively on Windows. OpenFOAM is optional: everything except solving
works without it. For solves, install Docker and pull the validated image once
(geomcap never pulls it itself):

```bash
docker pull opencfd/openfoam-default:2512
```

See [OpenFOAM backend](openfoam-backend.md) for the runner backends and environment variables.

## Run the examples

```bash
uv run python examples/run_pipeline.py     # whole chain at nominal θ -> runs/pipeline/
uv run python examples/run_uq.py           # 64-realisation UQ study  -> runs/uq/
```

- `run_pipeline.py` builds `CylinderChannel` (DFG 2D-1) at nominal θ and writes STEP, STL,
  a Gmsh surface mesh and fluid tet mesh, the solved Route A OpenFOAM case, `body_p.glb` with
  wall pressure per vertex, and `manifest.json`. Options: `--h`, `--level 0|1|2`,
  `--skip-openfoam`.
- `run_uq.py` samples the default prior with 64 Sobol points, solves every realisation and
  compares Monte Carlo moments with the first-order estimate. Options: `--workers N`
  (N ≤ 4), `--reuse`.

## Use it from a JAX solver

```python
import jax.numpy as jnp

import geomcap  # sets jax_enable_x64
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()                 # theta = (cx, cy, r) = (0.2, 0.2, 0.05) m
h = 0.41 / 164
x = (jnp.arange(880) + 0.5) * h
y = (jnp.arange(164) + 0.5) * h
grid = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)

chi = cfdlab.mask(grid, geo.theta, default_eps(h))   # 1 in the solid, 0 in the fluid
phi = cfdlab.sdf_on_grid(grid, geo.theta)            # < 0 in the solid
```

The full example, with gradients, `vmap` and the boundary shape gradient, is in the
[Bridge API](bridge-api.md). The [2D demo](demos/2d.md) shows exactly these two arrays for a
sweep over the radius.

## Build these docs

```bash
uv run --with mkdocs-material==9.8.2 mkdocs build --strict
```

Figures, 3D models and 2D frames are committed under `docs/`. They are regenerated from the
files a full run writes under `runs/` (and from the geomcap API) with the scripts in
`scripts/figures/`; see the [gallery](gallery.md#how-the-figures-are-made).
