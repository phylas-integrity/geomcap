# Tutorials

Four short tutorials that run on a laptop CPU with no solver installed. Every code block on
these pages is executed by `scripts/docs/run_tutorials.py`, which writes the output shown under
it, and `tests/docs/test_tutorials.py` runs the same blocks in CI, so the pages cannot drift
from the code. Each block ends with `assert` lines that state what the numbers must satisfy.

| Tutorial | You learn | Needs |
|---|---|---|
| [1. From parameters to a mask](01-parameters-to-mask.md) | `ParamSpace`, the SDF, the smoothed solid mask, grid convergence | JAX |
| [2. Shape derivatives](02-shape-derivatives.md) | boundary velocity by two routes, `jax.grad` of a mask functional, the boundary-integral gradient | JAX |
| [3. Shape uncertainty without a solver](03-shape-uncertainty.md) | priors, scrambled Sobol sampling, Monte Carlo and first-order moments | JAX, SciPy |
| [4. CAD, meshes and GLB](04-cad-mesh-glb.md) | exact B-rep, STEP, tagged Gmsh meshes, GLB with a per-vertex field | OCP, Gmsh |

Tutorials 1 to 3 use only the differentiable part of geomcap. Tutorial 4 needs the CAD and
meshing dependencies, which `uv sync --locked` installs. None of them needs OpenFOAM; for
solves see the [OpenFOAM backend](../openfoam-backend.md), and for the mathematics behind each
step see the [theory book](https://phylas-integrity.github.io/geomcap/theory/).

Run the first block of any tutorial from the repository root with `uv run python`, or paste
the blocks into a notebook. The output shown was produced by the command

```bash
uv run python scripts/docs/run_tutorials.py
```

on the machine described in the [limitations](../limitations.md#how-the-numbers-were-produced).
Floating-point digits beyond the sixth can differ between machines; the asserts do not depend
on them.
