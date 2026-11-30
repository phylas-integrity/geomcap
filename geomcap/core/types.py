"""Shared constants, the array alias, and run-directory conventions (frozen contract).

Conventions (spec Part A §4):

* SI units, float64 everywhere, right-handed axes.
* 2D problems live in the x-y plane and are extruded along +z from ``z = 0`` (patch
  ``back``) to ``z = w`` (patch ``front``); default thickness ``DEFAULT_W = 0.01`` m.
* SDF sign: ``phi < 0`` inside the solid body, ``phi > 0`` in the fluid or void.
* Solid indicator ``chi``: 1 inside the solid, 0 outside.
* Outward normal ``n = grad(phi) / |grad(phi)|`` points from solid into fluid.
* ``theta`` is a 1D float64 ``jnp.ndarray`` ordered by a ``ParamSpace``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TypeAlias

import jax
import numpy as np

#: Anything array-like that JAX accepts. Functions returning arrays return ``jax.Array``
#: from JAX code paths and ``np.ndarray`` from mesh / I/O code paths.
Array: TypeAlias = jax.Array | np.ndarray  # noqa: UP040 (runtime-usable alias)

#: Fixed patch names, in canonical order. Physical-group tags written by the Gmsh worker
#: are ``PATCH_NAMES.index(name) + 1`` (inlet=1 ... back=6).
PATCH_NAMES: tuple[str, ...] = ("inlet", "outlet", "walls", "body", "front", "back")

#: Name used in ``Mesh.patches`` for boundary faces that matched no rule. A correctly
#: tagged mesh never contains this key.
UNTAGGED: str = "_untagged"

#: Name of the physical group holding the domain cells (top-dimensional cells).
DOMAIN_NAME: str = "domain"
#: Physical tag of ``DOMAIN_NAME``.
DOMAIN_TAG: int = 100

#: Sign of the SDF inside the solid body.
SDF_INSIDE_SIGN: float = -1.0
#: Sign of the SDF in the fluid / void.
SDF_OUTSIDE_SIGN: float = 1.0
#: Indicator value inside the solid.
CHI_INSIDE: float = 1.0
#: Indicator value outside the solid.
CHI_OUTSIDE: float = 0.0

#: Default extrusion thickness along z (metres).
DEFAULT_W: float = 0.01

#: Environment variable overriding the runs directory.
RUNS_ENV: str = "GEOMCAP_RUNS_DIR"


def runs_dir() -> Path:
    """Root for all generated artefacts: ``$GEOMCAP_RUNS_DIR`` if set, else ``./runs``.

    Layout (see docs/CONTRACT.md §7): ``runs/logs/<lane>/``, ``runs/cache/<shape>/<key>/``,
    ``runs/pipeline/``, ``runs/uq/<id>/``, ``runs/test/<lane>/``. The directory is created
    on demand. Never hard-code separators; always build paths with ``pathlib``.
    """
    root = Path(os.environ.get(RUNS_ENV, Path.cwd() / "runs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def log_dir(lane: str) -> Path:
    """``runs/logs/<lane>/`` (created). ``lane`` is e.g. ``"l3"``, ``"phase0"``."""
    d = runs_dir() / "logs" / lane
    d.mkdir(parents=True, exist_ok=True)
    return d


def theta_key(theta, *extra: float) -> str:
    """Deterministic 16-hex-character key of ``theta`` (float64 bytes) plus extra floats.

    Used for cache directories: ``runs/cache/<shape>/<theta_key(theta, w)>/``.
    """
    a = np.concatenate([np.asarray(theta, dtype=np.float64).ravel(),
                        np.asarray(extra, dtype=np.float64).ravel()])
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]
