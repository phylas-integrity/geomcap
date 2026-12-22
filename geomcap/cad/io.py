"""STEP / BREP / STL export and STEP / IGES / BREP import through OCP (owner: L1).

"One reader or writer per process" is implemented as: every call constructs a fresh OCP
reader/writer object; no module-level reader/writer state.

``shape`` arguments accept a ``build123d.Shape`` or an ``OCP.TopoDS.TopoDS_Shape``.
Readers return a ``build123d.Shape`` (a ``Solid`` when the file holds exactly one solid,
otherwise a ``Compound``). Paths are ``str | pathlib.Path``; writers create parent dirs
and return the written ``pathlib.Path``. Units: metres (STEP written with metre units;
readers return metres).

FROZEN signatures:

    write_step(shape, path) -> Path
    read_step(path) -> build123d.Shape
    write_brep(shape, path) -> Path
    read_brep(path) -> build123d.Shape
    write_stl(shape, path, h, *, angular_deflection=0.5, binary=True) -> Path
        h = linear deflection of the OCCT tessellation (metres).
    read_iges(path) -> build123d.Shape

Units (docs/decisions/L1.md, L1-003): OCCT 8 / OCP 8.0.1 does not expose per-writer unit
parameters to Python, so ``write_step`` sets the ``write.step.unit`` and
``xstep.cascade.unit`` statics to ``M`` for the duration of the call and restores the
previous values afterwards. ``read_step`` uses the per-object
``STEPControl_Reader.SetSystemLengthUnit(1000.0)`` (metres expressed in mm);
``IGESControl_Reader`` has no such method in OCP 8, so ``read_iges`` sets
``xstep.cascade.unit = M`` for the duration of the transfer and restores it. Files in any
unit come back in metres. NOTE for consumers: Gmsh converts STEP to millimetres unless
``Geometry.OCCTargetUnit = "M"`` is set.
"""

from __future__ import annotations

from pathlib import Path

#: OCCT's "system length unit" is expressed in millimetres; metres = 1000 mm.
_METRE_IN_MM = 1000.0


# --- helpers --------------------------------------------------------------------------------
def _topods(shape):
    """``TopoDS_Shape`` of a build123d shape or a raw ``TopoDS_Shape``."""
    from OCP.TopoDS import TopoDS_Shape

    s = getattr(shape, "wrapped", shape)
    if not isinstance(s, TopoDS_Shape) or s.IsNull():
        raise TypeError(f"expected a build123d.Shape or non-null TopoDS_Shape, got {shape!r}")
    return s


def _wrap(topods):
    """build123d ``Solid`` if ``topods`` holds exactly one solid, else a ``Compound``."""
    from build123d import Compound, Solid
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    if topods is None or topods.IsNull():
        raise RuntimeError("reader returned a null shape")
    solids = []
    exp = TopExp_Explorer(topods, TopAbs_SOLID)
    while exp.More():
        solids.append(exp.Current())
        exp.Next()
    if len(solids) == 1:
        return Solid(TopoDS.Solid(solids[0]))
    if topods.ShapeType() == TopAbs_COMPOUND:
        return Compound(TopoDS.Compound(topods))
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, topods)
    return Compound(comp)


def _out_path(path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _in_path(path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def _set_statics(values: dict[str, str]) -> dict[str, str]:
    from OCP.Interface import Interface_Static

    old = {}
    for k, v in values.items():
        old[k] = Interface_Static.CVal_s(k) or ""
        if not Interface_Static.SetCVal_s(k, v):
            raise RuntimeError(f"could not set OCCT static {k}={v}")
    return old


def _restore_statics(old: dict[str, str]) -> None:
    from OCP.Interface import Interface_Static

    for k, v in old.items():
        if v:
            Interface_Static.SetCVal_s(k, v)


def _xs_read(reader, path: Path, kind: str):
    from OCP.IFSelect import IFSelect_RetDone

    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"{kind} reader failed on {path} (status {status})")
    if hasattr(reader, "SetSystemLengthUnit"):  # STEP: per-object unit, no global state
        reader.SetSystemLengthUnit(_METRE_IN_MM)
        old = {}
    else:  # IGES reader has no per-object unit in OCP 8: scope the static to this call
        old = _set_statics({"xstep.cascade.unit": "M"})
    try:
        if reader.TransferRoots() == 0:
            raise RuntimeError(f"{kind} reader transferred no roots from {path}")
        return _wrap(reader.OneShape())
    finally:
        _restore_statics(old)


# --- STEP -----------------------------------------------------------------------------------
def write_step(shape, path):
    """Write ``shape`` to a STEP file in metres and return the path."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    s = _topods(shape)
    p = _out_path(path)
    writer = STEPControl_Writer()  # constructing it initialises the STEP statics
    old = _set_statics({"write.step.unit": "M", "xstep.cascade.unit": "M"})
    try:
        if writer.Transfer(s, STEPControl_AsIs) != IFSelect_RetDone:
            raise RuntimeError("STEP transfer failed")
        if writer.Write(str(p)) != IFSelect_RetDone:
            raise RuntimeError(f"STEP write failed: {p}")
    finally:
        _restore_statics(old)
    return p


def read_step(path):
    """Read a STEP file and return the shape. Raises ``RuntimeError`` if the read fails."""
    from OCP.STEPControl import STEPControl_Reader

    return _xs_read(STEPControl_Reader(), _in_path(path), "STEP")


# --- IGES -----------------------------------------------------------------------------------
def read_iges(path):
    """Read an IGES file and return the shape. Raises ``RuntimeError`` if the read fails."""
    from OCP.IGESControl import IGESControl_Reader

    return _xs_read(IGESControl_Reader(), _in_path(path), "IGES")


# --- BREP (OCCT native, unitless: model units = metres) --------------------------------------
def write_brep(shape, path):
    """Write ``shape`` in OCCT's native BREP format (unitless, model units are metres)."""
    from OCP.BRepTools import BRepTools

    s = _topods(shape)
    p = _out_path(path)
    if not BRepTools.Write_s(s, str(p)):
        raise RuntimeError(f"BREP write failed: {p}")
    return p


def read_brep(path):
    """Read an OCCT BREP file and return the shape."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    p = _in_path(path)
    s = TopoDS_Shape()
    if not BRepTools.Read_s(s, str(p), BRep_Builder()):
        raise RuntimeError(f"BREP read failed: {p}")
    return _wrap(s)


# --- STL ------------------------------------------------------------------------------------
def write_stl(shape, path, h: float, *, angular_deflection: float = 0.5, binary: bool = True):
    """Tessellate a COPY of ``shape`` (linear deflection ``h`` m) and write STL."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer

    h = float(h)
    if not h > 0:
        raise ValueError(f"h (linear deflection) must be positive, got {h}")
    s = BRepBuilderAPI_Copy(_topods(shape), True, False).Shape()  # no stale triangulation
    p = _out_path(path)
    mesher = BRepMesh_IncrementalMesh(s, h, False, float(angular_deflection), False)
    mesher.Perform()
    if not mesher.IsDone():
        raise RuntimeError("BRepMesh_IncrementalMesh failed")
    writer = StlAPI_Writer()
    writer.ASCIIMode = not binary
    if not writer.Write(s, str(p)):
        raise RuntimeError(f"STL write failed: {p}")
    return p
