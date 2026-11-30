"""geomcap: parametric CAD to analysis-ready geometry with shape-parameter uncertainty.

Importing this package enables JAX float64 and nothing else. It must stay light: it must
NOT import OCP, build123d, gmsh, foamlib (or cadquery). Heavy back-ends are imported
lazily inside the functions that need them. See ``docs/CONTRACT.md``.
"""

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"

__all__ = ["__version__"]
