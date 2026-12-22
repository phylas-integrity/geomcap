"""Route B: blockMesh + snappyHexMesh around an STL (``Naca4``), extruded to 2D (owner: L4).

Layout of a route-B case directory::

    case/                 2D case (front/back ``empty``) produced by extrudeMesh
      snappy/             3D slab case: blockMesh background + snappyHexMesh

Steps (``MESH_SCRIPT``): blockMesh and snappyHexMesh in ``snappy/`` (slab ``z in [0, h0]``
around the STL, which is stretched in z only so that it pierces both slab faces; the
section in x-y is untouched); ``extrudeMesh`` of the slab's back patch by one layer of
thickness ``w``; ``createPatch`` turns the extruded faces into ``front``/``back``
(``empty``); ``transformPoints`` puts the mesh at ``z in [0, w]``; ``checkMesh``.
The template is the OpenFOAM tutorial ``incompressible/pimpleFoam/RAS/wingMotion``.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from geomcap.discretize import foam_case

# domain in chord units (unit chord, LE at the origin)
X_MIN, X_MAX, Y_MIN, Y_MAX = -4.0, 6.0, -4.0, 4.0
H0 = 0.25                                  # background cell size (cubic background)
BOX = (-0.5, 2.0, -0.6, 0.6)               # refinement box (x0, x1, y0, y1)
SURFACE_LEVEL = {0: 3, 1: 4, 2: 5}
BOX_LEVEL = {0: 2, 1: 2, 2: 3}
U_INF = 1.0
CHORD = 1.0

MESH_SCRIPT = """set -e
( cd snappy && blockMesh > ../log.blockMesh 2>&1 \\
  && snappyHexMesh -overwrite > ../log.snappyHexMesh 2>&1 )
( cd snappy && checkMesh > ../log.checkMesh3D 2>&1 || true )
extrudeMesh > log.extrudeMesh 2>&1
createPatch -overwrite > log.createPatch 2>&1
transformPoints -translate "(0 0 $(cat geomcap_dz))" > log.transformPoints 2>&1
checkMesh > log.checkMesh 2>&1 || true
"""


# --- STL io (numpy; binary or ascii) ----------------------------------------------------
def read_stl(path: Path) -> np.ndarray:
    """Triangles ``(n, 3, 3)`` from a binary or ascii STL."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                          ("a", "<u2")]), count=n)
            return rec["v"].astype(np.float64)
    text = data.decode("ascii", errors="replace")
    vals = [line.split()[1:4] for line in text.splitlines() if line.strip().startswith("vertex")]
    return np.array(vals, dtype=np.float64).reshape(-1, 3, 3)


def write_stl_ascii(tris: np.ndarray, path: Path, solid: str = "body") -> Path:
    """Write triangles ``(n, 3, 3)`` as an ASCII STL named ``solid`` and return the path."""
    lines = [f"solid {solid}"]
    for t in tris:
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        ln = np.linalg.norm(nrm)
        nrm = nrm / ln if ln > 0 else nrm
        lines.append(f"  facet normal {nrm[0]:.12e} {nrm[1]:.12e} {nrm[2]:.12e}")
        lines.append("    outer loop")
        for v in t:
            lines.append(f"      vertex {v[0]:.12e} {v[1]:.12e} {v[2]:.12e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid}")
    return foam_case.write_text_lf(Path(path), "\n".join(lines) + "\n")


def stretch_z(tris: np.ndarray, w: float, z_lo: float, z_hi: float) -> np.ndarray:
    """Affine map z in [0, w] -> [z_lo, z_hi]; x, y unchanged (extrusion-direction only)."""
    out = tris.copy()
    out[..., 2] = z_lo + (tris[..., 2] / w) * (z_hi - z_lo)
    return out


# --- dictionaries ---------------------------------------------------------------------------
def _block_mesh_dict(level: int) -> dict:
    nx = round((X_MAX - X_MIN) / H0)
    ny = round((Y_MAX - Y_MIN) / H0)
    v = [[X_MIN, Y_MIN, 0.0], [X_MAX, Y_MIN, 0.0], [X_MAX, Y_MAX, 0.0], [X_MIN, Y_MAX, 0.0],
         [X_MIN, Y_MIN, H0], [X_MAX, Y_MIN, H0], [X_MAX, Y_MAX, H0], [X_MIN, Y_MAX, H0]]
    return {
        "scale": 1,
        "vertices": v,
        "blocks": ["hex", [0, 1, 2, 3, 4, 5, 6, 7], [nx, ny, 1], "simpleGrading", [1, 1, 1]],
        "edges": [],
        "boundary": [
            ("inlet", {"type": "patch", "faces": [[0, 4, 7, 3]]}),
            ("outlet", {"type": "patch", "faces": [[2, 6, 5, 1]]}),
            ("walls", {"type": "wall", "faces": [[3, 7, 6, 2], [1, 5, 4, 0]]}),
            ("symFront", {"type": "patch", "faces": [[4, 5, 6, 7]]}),
            ("symBack", {"type": "patch", "faces": [[0, 3, 2, 1]]}),
        ],
        "mergePatchPairs": [],
    }


def _snappy_dict(level: int) -> dict:
    s = SURFACE_LEVEL[level]
    loc = [X_MIN + 0.37 * H0 + 0.0123, Y_MAX - 0.41 * H0 - 0.0137, 0.4321 * H0]
    return {
        "castellatedMesh": True,
        "snap": True,
        "addLayers": False,
        "geometry": {
            "body.stl": {"type": "triSurfaceMesh", "name": "body"},
            "refinementBox": {"type": "box", "min": [BOX[0], BOX[2], -1.0],
                              "max": [BOX[1], BOX[3], 1.0]},
        },
        "castellatedMeshControls": {
            "maxLocalCells": 2000000,
            "maxGlobalCells": 4000000,
            "minRefinementCells": 0,
            "maxLoadUnbalance": 0.1,
            "nCellsBetweenLevels": 3,
            "features": [],
            "refinementSurfaces": {"body": {"level": [s, s],
                                            "patchInfo": {"type": "wall"}}},
            "resolveFeatureAngle": 30,
            "refinementRegions": {"refinementBox": {"mode": "inside",
                                                    "levels": [[1e15, BOX_LEVEL[level]]]}},
            "locationInMesh": loc,
            "allowFreeStandingZoneFaces": True,
        },
        "snapControls": {
            "nSmoothPatch": 3,
            "tolerance": 2.0,
            "nSolveIter": 50,
            "nRelaxIter": 5,
            "nFeatureSnapIter": 10,
            "implicitFeatureSnap": True,
            "explicitFeatureSnap": False,
            "multiRegionFeatureSnap": False,
        },
        "addLayersControls": {
            "relativeSizes": True, "layers": {}, "expansionRatio": 1.2,
            "finalLayerThickness": 0.5, "minThickness": 0.1, "nGrow": 0,
            "featureAngle": 60, "nRelaxIter": 5, "nSmoothSurfaceNormals": 1,
            "nSmoothNormals": 3, "nSmoothThickness": 10, "maxFaceThicknessRatio": 0.5,
            "maxThicknessToMedialRatio": 0.3, "minMedialAxisAngle": 90,
            "nBufferCellsNoExtrude": 0, "nLayerIter": 50,
        },
        "meshQualityControls": {
            "maxNonOrtho": 65, "maxBoundarySkewness": 20, "maxInternalSkewness": 4,
            "maxConcave": 80, "minVol": 1e-13, "minTetQuality": 1e-15, "minArea": -1,
            "minTwist": 0.02, "minDeterminant": 0.001, "minFaceWeight": 0.05,
            "minVolRatio": 0.01, "minTriangleTwist": -1, "nSmoothScale": 4,
            "errorReduction": 0.75,
        },
        "mergeTolerance": 1e-6,
    }


def write_route_b(geometry, case_dir: Path, *, level: int = 1, stl_h: float | None = None
                  ) -> dict:
    """Write ``snappy/`` (blockMeshDict, snappyHexMeshDict, STL) and the 2D extrude
    dictionaries. Returns info for ``write_case``."""
    if level not in SURFACE_LEVEL:
        raise ValueError(f"level must be one of {tuple(SURFACE_LEVEL)}, got {level!r}")
    case_dir = Path(case_dir)
    snap = case_dir / "snappy"
    w = float(geometry.w)
    h = float(stl_h) if stl_h is not None else 1e-4
    raw = case_dir / "geomcap_body_raw.stl"
    geometry.to_stl(raw, h)
    tris = read_stl(raw)
    zmin, zmax = float(tris[..., 2].min()), float(tris[..., 2].max())
    if abs(zmin) > 1e-9 or abs(zmax - w) > 1e-9:
        raise ValueError(f"STL z range [{zmin}, {zmax}] is not [0, w={w}]")
    stretched = stretch_z(tris, w, -H0, 2.0 * H0)
    write_stl_ascii(stretched, snap / "constant" / "triSurface" / "body.stl", "body")
    w_ = foam_case._write
    w_(snap / "system" / "blockMeshDict", _block_mesh_dict(level), obj="blockMeshDict",
       location="system")
    w_(snap / "system" / "snappyHexMeshDict", _snappy_dict(level), obj="snappyHexMeshDict",
       location="system")
    w_(snap / "system" / "controlDict", {
        "application": "snappyHexMesh", "startFrom": "startTime", "startTime": 0,
        "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep",
        "writeInterval": 1, "writeFormat": "ascii", "writePrecision": 12,
        "timeFormat": "general", "timePrecision": 6, "runTimeModifiable": False,
    }, obj="controlDict", location="system")
    w_(snap / "system" / "fvSchemes", {
        "ddtSchemes": {"default": "steadyState"},
        "gradSchemes": {"default": ("Gauss", "linear")},
        "divSchemes": {"default": "none"},
        "laplacianSchemes": {"default": ("Gauss", "linear", "corrected")},
        "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": "corrected"},
    }, obj="fvSchemes", location="system")
    w_(snap / "system" / "fvSolution", {}, obj="fvSolution", location="system")
    # 2D case: extrude the slab's back patch (z = 0, normal -z) by w, giving z in [-w, 0];
    # geomcap_dz translates it to [0, w].
    w_(case_dir / "system" / "extrudeMeshDict", {
        "constructFrom": "patch",
        "sourceCase": '"snappy"',
        "sourcePatches": ["symBack"],
        "exposedPatchName": "symFront",
        "flipNormals": False,
        "extrudeModel": "linearNormal",
        "nLayers": 1,
        "expansionRatio": 1.0,
        "linearNormalCoeffs": {"thickness": w},
        "mergeFaces": False,
        "mergeTol": 0,
    }, obj="extrudeMeshDict", location="system")
    w_(case_dir / "system" / "createPatchDict", {
        "pointSync": False,
        "patches": [
            {"name": "front", "patchInfo": {"type": "empty"}, "constructFrom": "patches",
             "patches": ["symFront"]},
            {"name": "back", "patchInfo": {"type": "empty"}, "constructFrom": "patches",
             "patches": ["symBack"]},
        ],
    }, obj="createPatchDict", location="system")
    foam_case.write_text_lf(case_dir / "geomcap_dz", f"{w!r}\n")
    raw.unlink()
    return {"inlet_y": None, "n_triangles": int(len(tris)), "stl_h": h}


def finish_route_b(case_dir: Path) -> None:
    """Nothing extra at present (hook kept for symmetry with route A)."""
    return None
