"""Host-side reader of an OpenFOAM patch field (L4 foam boundary; moved from L6's
gate test ``tests/l6_viz/test_foam_glb.py`` at integration, behaviour unchanged).

foamlib is imported lazily inside ``read_patch_field``; this module may import it
(CONTRACT section 8: ``discretize/foam_*.py``). ``geomcap/viz`` stays foamlib-free and
takes the plain arrays this returns (``geomcap.viz.fields.patch_surface``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _boundary_entries(data) -> dict[str, dict]:
    """polyMesh/boundary as {name: {nFaces, startFace, ...}} from foamlib's parse."""
    if isinstance(data, dict) or hasattr(data, "items"):
        return {str(k): dict(v) for k, v in data.items()}
    out = {}
    seq = list(data)
    if len(seq) and not isinstance(seq[0], (tuple, list)):  # flat [name, dict, name, dict]
        seq = list(zip(seq[::2], seq[1::2], strict=True))
    for name, sub in seq:
        out[str(name)] = dict(sub)
    return out


def _latest_time_dir(case_dir: Path) -> Path:
    times = []
    for d in case_dir.iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if d.is_dir() and (d / "p").exists():
            times.append((t, d))
    assert times, f"no time directory with a p field under {case_dir}"
    return max(times)[1]


def read_patch_field(case_dir, patch: str = "body", field: str = "p"):
    """``(points (P,3), faces [arrays], face_values (F,), time_dir)`` of a patch field."""
    from foamlib import FoamFieldFile, FoamFile

    case_dir = Path(case_dir)
    poly = case_dir / "constant" / "polyMesh"
    points = np.asarray(FoamFile(poly / "points")[None], dtype=np.float64)
    faces_raw = FoamFile(poly / "faces")[None]
    bnd = _boundary_entries(FoamFile(poly / "boundary")[None])
    assert patch in bnd, f"patch {patch!r} not in {sorted(bnd)}"
    start, n = int(bnd[patch]["startFace"]), int(bnd[patch]["nFaces"])
    faces = [np.asarray(faces_raw[i], dtype=np.int64) for i in range(start, start + n)]
    tdir = _latest_time_dir(case_dir)
    ff = FoamFieldFile(tdir / field)
    entry = ff.boundary_field[patch]
    if "value" in entry:
        vals = np.asarray(entry["value"], dtype=np.float64)
    elif str(entry["type"]) == "zeroGradient":
        # zeroGradient writes no value: its patch value is the owner cell's value
        owner = np.asarray(FoamFile(poly / "owner")[None], dtype=np.int64)
        internal = np.asarray(ff.internal_field, dtype=np.float64)
        if internal.ndim == 0:
            internal = np.full(int(owner.max()) + 1, float(internal))
        vals = internal[owner[start:start + n]]
    else:
        raise ValueError(f"{field} on {patch}: type {entry['type']} has no value entry")
    if vals.ndim == 0:
        vals = np.full(n, float(vals))
    assert vals.shape == (n,), (vals.shape, n)
    return points, faces, vals, tdir
