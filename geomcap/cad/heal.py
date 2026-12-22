"""ShapeFix + sewing on import, with a report (owner: L1).

FROZEN signatures:

    heal(shape, *, tol=1e-6) -> tuple[build123d.Shape, HealReport]
        Sew faces (BRepBuilderAPI_Sewing at ``tol``), ShapeFix, and make a solid when the
        sewn shell is closed. ``shape`` is a build123d.Shape or TopoDS_Shape.

``HealReport`` below is frozen as a MINIMUM: L1 may add fields, not remove or rename.

Pipeline: measure (max sub-shape tolerance, free edges) -> ``BRepBuilderAPI_Sewing(tol)``
-> ``ShapeFix_Shape`` -> every closed shell becomes a solid (``BRepBuilderAPI_MakeSolid``
+ ``ShapeFix_Solid``, which orients it outward) -> measure again -> ``BRepCheck_Analyzer``.
Input solids are kept as solids (their shells are not re-made). The result is a
``build123d.Solid`` if exactly one solid results, otherwise a ``Compound`` (open shells
cannot become solids and stay as shells, with ``is_closed = False``).

Free edge: a non-degenerated edge bounded by exactly one face and not a seam of that face.
``n_faces_fixed``: number of input faces that are no longer present (``IsSame``) in the
result, i.e. faces replaced by sewing or ShapeFix.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HealReport:
    """What :func:`heal` found and changed.

    Records the sewing tolerance, the maximum edge/vertex tolerance before and after, free
    edge counts, the number of faces fixed, solid and shell counts, validity and closedness
    of the result, the faces before and after, the volume of the result, and any messages.
    """
    sewing_tolerance: float
    max_tolerance_before: float
    max_tolerance_after: float
    n_free_edges_before: int
    n_free_edges_after: int
    n_faces_fixed: int
    n_solids: int
    is_valid: bool
    is_closed: bool
    messages: tuple[str, ...] = field(default_factory=tuple)
    # L1 additions (keyword fields with defaults; the minimum fields above are unchanged)
    n_faces_before: int = 0
    n_faces_after: int = 0
    n_shells_after: int = 0
    volume_after: float = 0.0

    def is_empty(self) -> bool:
        """True iff nothing was found or changed (no messages, fixes, or free edges)."""
        return (not self.messages and self.n_faces_fixed == 0
                and self.n_free_edges_before == 0)


# --- measurements ---------------------------------------------------------------------------
def _subshapes(shape, kind) -> list:
    from OCP.TopExp import TopExp_Explorer

    out = []
    exp = TopExp_Explorer(shape, kind)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _unique(shapes) -> list:
    out: list = []
    for s in shapes:
        if not any(s.IsSame(o) for o in out):
            out.append(s)
    return out


def max_tolerance(shape) -> float:
    """Largest vertex/edge/face tolerance in ``shape`` (0.0 if it has none)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS

    tols = [BRep_Tool.Tolerance_s(TopoDS.Vertex(v)) for v in _subshapes(shape, TopAbs_VERTEX)]
    tols += [BRep_Tool.Tolerance_s(TopoDS.Edge(e)) for e in _subshapes(shape, TopAbs_EDGE)]
    tols += [BRep_Tool.Tolerance_s(TopoDS.Face(f)) for f in _subshapes(shape, TopAbs_FACE)]
    return float(max(tols, default=0.0))


def count_free_edges(shape) -> int:
    """Non-degenerated edges bounded by exactly one face, excluding seams of that face."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    try:  # OCP >= 8 exposes NCollection maps under OCP.collections
        from OCP.collections import (
            IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeMap,
        )
    except ImportError:  # pragma: no cover - older OCP
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape as EdgeMap

    emap = EdgeMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    n = 0
    for i in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge(emap.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        faces = _unique(list(emap.FindFromIndex(i)))
        if len(faces) == 1 and not BRep_Tool.IsClosed_s(edge, TopoDS.Face(faces[0])):
            n += 1
    return n


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


# --- heal -----------------------------------------------------------------------------------
def heal(shape, *, tol: float = 1e-6):
    """Sew and fix an OCCT shape, returning ``(healed_shape, HealReport)``.

    ``tol`` is the sewing tolerance in metres and must be positive. Accepts a build123d
    shape or a non-null ``TopoDS_Shape``; anything else raises ``TypeError``.
    """
    from build123d import Compound, Solid
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape

    tol = float(tol)
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    src = getattr(shape, "wrapped", shape)
    if not isinstance(src, TopoDS_Shape) or src.IsNull():
        raise TypeError(f"expected a build123d.Shape or non-null TopoDS_Shape, got {shape!r}")

    msgs: list[str] = []
    faces_in = _unique(_subshapes(src, TopAbs_FACE))
    tol_before = max_tolerance(src)
    free_before = count_free_edges(src)
    msgs.append(f"input: {len(faces_in)} faces, {free_before} free edges, "
                f"max tolerance {tol_before:.3g}")
    if not faces_in:
        raise ValueError("shape has no faces to heal")

    # 1. sewing
    sewing = BRepBuilderAPI_Sewing(tol, True, True, True, False)
    sewing.Add(src)
    sewing.Perform()
    sewn = sewing.SewedShape()
    msgs.append(f"sewing at tol {tol:.3g}: {sewing.NbFreeEdges()} free, "
                f"{sewing.NbContigousEdges()} contiguous, {sewing.NbMultipleEdges()} "
                f"multiple, {sewing.NbDegeneratedShapes()} degenerated edges")

    # 2. generic ShapeFix
    sfs = ShapeFix_Shape(sewn)
    sfs.SetPrecision(tol)
    sfs.SetMaxTolerance(max(1e3 * tol, tol_before))
    sfs.Perform()
    fixed = sfs.Shape()

    # 3. closed shells -> solids; keep existing solids
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    solids = [TopoDS.Solid(s) for s in _subshapes(fixed, TopAbs_SOLID)]
    in_solid = [sh for so in solids for sh in _subshapes(so, TopAbs_SHELL)]
    loose = [TopoDS.Shell(sh) for sh in _unique(_subshapes(fixed, TopAbs_SHELL))
             if not any(sh.IsSame(o) for o in in_solid)]
    n_open = 0
    for sh in loose:
        if BRep_Tool.IsClosed_s(sh):
            mk = BRepBuilderAPI_MakeSolid(sh)
            if not mk.IsDone():
                msgs.append("BRepBuilderAPI_MakeSolid failed on a closed shell")
                builder.Add(comp, sh)
                continue
            fix = ShapeFix_Solid(mk.Solid())
            fix.SetPrecision(tol)
            fix.Perform()
            solids.append(TopoDS.Solid(_subshapes(fix.Solid(), TopAbs_SOLID)[0]))
            msgs.append("closed shell -> solid (ShapeFix_Solid oriented it)")
        else:
            n_open += 1
            builder.Add(comp, sh)
    if n_open:
        msgs.append(f"{n_open} open shell(s) could not be made solid")
    for so in solids:
        builder.Add(comp, so)
    # faces that ended up in no shell at all
    in_shell = _subshapes(comp, TopAbs_FACE)
    stray = [f for f in _unique(_subshapes(fixed, TopAbs_FACE))
             if not any(f.IsSame(o) for o in in_shell)]
    for f in stray:
        builder.Add(comp, f)
    if stray:
        msgs.append(f"{len(stray)} face(s) left outside any shell")

    result_ts = solids[0] if (len(solids) == 1 and n_open == 0 and not stray) else comp

    # 4. measure the result
    faces_out = _unique(_subshapes(result_ts, TopAbs_FACE))
    n_fixed = sum(1 for f in faces_in if not any(f.IsSame(o) for o in faces_out))
    free_after = count_free_edges(result_ts)
    shells_after = _unique(_subshapes(result_ts, TopAbs_SHELL))
    is_closed = (bool(solids) and n_open == 0 and not stray and free_after == 0
                 and all(BRep_Tool.IsClosed_s(TopoDS.Shell(s)) for s in shells_after))
    is_valid = bool(BRepCheck_Analyzer(result_ts).IsValid())
    vol = _volume(result_ts) if solids else 0.0
    if solids and vol <= 0:
        msgs.append(f"non-positive solid volume {vol:.6g}")
    msgs.append(f"output: {len(solids)} solid(s), {len(faces_out)} faces, "
                f"{free_after} free edges, valid={is_valid}, closed={is_closed}, "
                f"volume={vol:.12g}")

    report = HealReport(
        sewing_tolerance=tol,
        max_tolerance_before=tol_before,
        max_tolerance_after=max_tolerance(result_ts),
        n_free_edges_before=free_before,
        n_free_edges_after=free_after,
        n_faces_fixed=n_fixed,
        n_solids=len(solids),
        is_valid=is_valid,
        is_closed=is_closed,
        messages=tuple(msgs),
        n_faces_before=len(faces_in),
        n_faces_after=len(faces_out),
        n_shells_after=len(shells_after),
        volume_after=vol,
    )
    out = Solid(result_ts) if result_ts is not comp else Compound(comp)
    return out, report
