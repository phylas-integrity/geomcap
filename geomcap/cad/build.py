"""build123d model functions ``theta -> solid`` (owner: L1).

FROZEN signatures (theta is a 1D float64 array ordered by the shape's ParamSpace;
``w`` is the extrusion thickness, z in [0, w]):

    cylinder_channel_solid(theta, w) -> build123d.Solid
        Cylinder centre (cx, cy), radius r, axis +z, z in [0, w].
    cylinder_channel_fluid(theta, w) -> build123d.Solid
        Box [0, 2.2] x [0, 0.41] x [0, w] minus the cylinder; ONE solid.
    naca4_solid(theta, w, n) -> build123d.Solid
        Cross-section built from geomcap.shapes.naca4.naca4_points(theta, n)
        (polyline or interpolating spline through those points: L1's choice, recorded in
        docs/decisions/L1.md), extruded z in [0, w].

The returned solids must be valid (BRepCheck) and closed. Their faces must be
classifiable by the shape's ``patch_rules`` (docs/CONTRACT.md section 4).

Implementation (docs/decisions/L1.md, L1-001): the NACA cross-section is the closed
POLYLINE through ``naca4_points`` (straight edges), so the B-rep cross-section is exactly
the polygon used by the JAX SDF. Solids are built with OCP primitives and wrapped as
``build123d.Solid``; OCCT works in model units, which here are metres.
"""

from __future__ import annotations

import numpy as np


def _theta_np(theta, dim: int) -> np.ndarray:
    t = np.asarray(theta, dtype=np.float64).ravel()
    if t.shape != (dim,):
        raise ValueError(f"theta must have shape ({dim},), got {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"theta must be finite, got {t}")
    return t


def _check_w(w) -> float:
    w = float(w)
    if not (np.isfinite(w) and w > 0):
        raise ValueError(f"w must be a positive finite thickness, got {w}")
    return w


def _single_solid(shape):
    """The unique ``TopoDS_Solid`` in ``shape`` (raises if there is not exactly one)."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid(exp.Current()))
        exp.Next()
    if len(solids) != 1:
        raise RuntimeError(f"expected exactly one solid, found {len(solids)}")
    return solids[0]


def _checked(topods_solid):
    """Validate (BRepCheck) and wrap as ``build123d.Solid``."""
    from build123d import Solid
    from OCP.BRepCheck import BRepCheck_Analyzer

    if not BRepCheck_Analyzer(topods_solid).IsValid():
        raise RuntimeError("built solid failed BRepCheck_Analyzer")
    return Solid(topods_solid)


def _cylinder(cx: float, cy: float, r: float, w: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    if not r > 0:
        raise ValueError(f"radius must be positive, got {r}")
    ax = gp_Ax2(gp_Pnt(cx, cy, 0.0), gp_Dir(0.0, 0.0, 1.0), gp_Dir(1.0, 0.0, 0.0))
    return BRepPrimAPI_MakeCylinder(ax, r, w).Solid()


def cylinder_channel_solid(theta, w: float):
    """B-rep of the cylinder as a solid.

    ``theta = (cx, cy, r)`` in metres, ``w`` the extrusion depth along z. Returns an OCCT solid.
    """
    cx, cy, r = _theta_np(theta, 3)
    w = _check_w(w)
    return _checked(_cylinder(float(cx), float(cy), float(r), w))


def cylinder_channel_fluid(theta, w: float):
    """B-rep of the DFG channel with the cylinder cut out (the fluid domain).

    ``theta = (cx, cy, r)``; the cylinder must lie strictly inside the channel, otherwise
    ``ValueError`` is raised. ``w`` is the depth along z.
    """
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    from geomcap.shapes.cylinder_channel import CHANNEL_H, CHANNEL_L

    cx, cy, r = (float(v) for v in _theta_np(theta, 3))
    w = _check_w(w)
    if not (r < cx < CHANNEL_L - r and r < cy < CHANNEL_H - r):
        raise ValueError(f"cylinder (cx={cx}, cy={cy}, r={r}) must lie strictly inside "
                         f"the channel [0, {CHANNEL_L}] x [0, {CHANNEL_H}]")
    box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), CHANNEL_L, CHANNEL_H, w).Solid()
    cut = BRepAlgoAPI_Cut(box, _cylinder(cx, cy, r, w))
    cut.Build()
    if not cut.IsDone():
        raise RuntimeError("BRepAlgoAPI_Cut failed for the channel fluid domain")
    return _checked(_single_solid(cut.Shape()))


def naca4_solid(theta, w: float, n: int):
    """B-rep of a NACA 4-digit section as an extruded polygon solid.

    ``theta = (m, p, t, alpha)``; the section is the ``n``-vertex polyline of
    ``naca4_points`` extruded by ``w`` along z. Raises ``ValueError`` if an edge is shorter
    than the OCCT confusion tolerance (reduce ``n``).
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec

    from geomcap.shapes.naca4 import naca4_points

    t = _theta_np(theta, 4)
    w = _check_w(w)
    pts = np.asarray(naca4_points(t, int(n)), dtype=np.float64)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    if seg.min() <= 1e-7:  # OCCT Precision::Confusion
        raise ValueError(f"polyline edge of length {seg.min():.3g} <= 1e-7 (n={n}); "
                         "reduce n")
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        poly.Add(gp_Pnt(float(x), float(y), 0.0))
    poly.Close()
    if not poly.IsDone():
        raise RuntimeError("BRepBuilderAPI_MakePolygon failed")
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True)
    if not face.IsDone():
        raise RuntimeError("BRepBuilderAPI_MakeFace failed on the NACA polyline")
    prism = BRepPrimAPI_MakePrism(face.Face(), gp_Vec(0.0, 0.0, w))
    prism.Build()
    if not prism.IsDone():
        raise RuntimeError("BRepPrimAPI_MakePrism failed")
    return _checked(_single_solid(prism.Shape()))
