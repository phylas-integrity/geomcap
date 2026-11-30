"""Frozen contract types (architect-owned; lanes may not edit ``geomcap/core``).

Re-exports the public names of ``types``, ``params``, ``mesh`` and ``geometry``.
"""

from geomcap.core.geometry import Geometry
from geomcap.core.mesh import Mesh, PatchRule, classify_face
from geomcap.core.params import Param, ParamSpace
from geomcap.core.types import (
    CHI_INSIDE,
    CHI_OUTSIDE,
    DEFAULT_W,
    PATCH_NAMES,
    SDF_INSIDE_SIGN,
    SDF_OUTSIDE_SIGN,
    Array,
    log_dir,
    runs_dir,
    theta_key,
)

__all__ = [
    "Array",
    "CHI_INSIDE",
    "CHI_OUTSIDE",
    "DEFAULT_W",
    "Geometry",
    "Mesh",
    "PATCH_NAMES",
    "Param",
    "ParamSpace",
    "PatchRule",
    "SDF_INSIDE_SIGN",
    "SDF_OUTSIDE_SIGN",
    "classify_face",
    "log_dir",
    "runs_dir",
    "theta_key",
]
