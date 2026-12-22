"""Parsers for OpenFOAM logs and outputs, and polyMesh face centres (owner: L4).

Pure Python/numpy (plus foamlib for polyMesh files), so they are testable without a solver.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

FLOAT = r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"
_RES_RE = re.compile(
    r"Solving for (\w+), Initial residual = " + FLOAT + ", Final residual = " + FLOAT
    + r", No Iterations (\d+)"
)
# openfoam.com prints "Time = 12", openfoam.org (11) prints "Time = 12s"
_TIME_RE = re.compile(r"^Time = " + FLOAT + r"s?\s*$", re.M)


def parse_check_mesh(text: str) -> dict:
    """checkMesh log -> ok, failed checks, cell count, quality numbers."""
    m_fail = re.search(r"Failed (\d+) mesh checks", text)
    failed = int(m_fail.group(1)) if m_fail else 0
    mesh_ok = "Mesh OK." in text
    out: dict = {
        "mesh_ok_line": mesh_ok,
        "check_mesh_failed": failed,
        "n_warnings": len(re.findall(r"^\s*\*\*\*", text, re.M)),
        "ok": mesh_ok and failed == 0 and "FOAM FATAL" not in text,
    }
    m = re.search(r"^\s*cells:\s+(\d+)", text, re.M)
    out["n_cells"] = int(m.group(1)) if m else 0
    for key, pat in (
        ("max_non_orthogonality", r"Mesh non-orthogonality Max: " + FLOAT),
        ("max_skewness", r"Max skewness = " + FLOAT),
        ("max_aspect_ratio", r"Max aspect ratio = " + FLOAT),
        ("min_volume", r"Min volume = " + FLOAT),
        ("total_volume", r"Total volume = " + FLOAT),
    ):
        mm = re.search(pat, text)
        out[key] = float(mm.group(1)) if mm else None
    return out


def parse_solver_log(text: str) -> dict:
    """simpleFoam log -> per-iteration initial residuals and summary."""
    history: dict[str, list[float]] = {}
    iterations = 0
    blocks = _TIME_RE.split(text)
    # blocks = [preamble, t1, body1, t2, body2, ...]
    for i in range(1, len(blocks) - 1, 2):
        iterations = int(float(blocks[i]))
        seen: set[str] = set()
        for f, r0, _r1, _n in _RES_RE.findall(blocks[i + 1]):
            if f in seen:          # keep the first solve of a field in an iteration
                continue
            seen.add(f)
            history.setdefault(f, []).append(float(r0))
    final = {f: v[-1] for f, v in history.items() if v}
    m = re.search(r"SIMPLE solution converged in ([0-9.eE+]+) iterations", text)
    return {
        "iterations": iterations,
        "final_residuals": final,
        "residual_history": history,
        "residual_control_converged": m is not None,
        "fatal": "FOAM FATAL" in text,
        "ended": re.search(r"^End\s*$", text, re.M) is not None,
    }


def read_dat(path: Path) -> tuple[list[str], np.ndarray]:
    """Read an OpenFOAM function-object .dat file: (column names, data (n, k))."""
    names: list[str] = []
    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            toks = s[1:].split()
            if toks and toks[0] == "Time":
                names = toks
            continue
        s = s.replace("(", " ").replace(")", " ")
        try:
            rows.append([float(v) for v in s.split()])
        except ValueError:
            continue
    if not rows:
        return names, np.zeros((0, len(names)))
    k = min(len(r) for r in rows)
    return names, np.array([r[:k] for r in rows])


def read_dat_series(case_dir: Path, fo_name: str, file_name: str) -> tuple[list[str], np.ndarray]:
    """Concatenate ``postProcessing/<fo>/<startTime>/<file>`` over restarts, ordered by
    start time; rows of a later restart replace overlapping times of an earlier one."""
    root = Path(case_dir) / "postProcessing" / fo_name
    cands = []
    if root.is_dir():
        cands = sorted(root.glob(f"*/{file_name}"), key=lambda q: float(q.parent.name))
    if not cands:
        raise FileNotFoundError(f"no {fo_name}/*/{file_name} under {case_dir}")
    names: list[str] = []
    data = None
    for q in cands:
        n, d = read_dat(q)
        names = names or n
        if d.shape[0] == 0:
            continue
        if data is None:
            data = d
        else:
            k = min(data.shape[1], d.shape[1])
            keep = data[data[:, 0] < d[0, 0], :k]
            data = np.vstack([keep, d[:, :k]])
    if data is None:
        data = np.zeros((0, len(names)))
    return names, data


def read_force_coeffs(case_dir: Path, fo_name: str = "forceCoeffs") -> dict[str, np.ndarray]:
    """Column arrays (``Time``, ``Cd``, ``Cl``, ...) of the forceCoeffs output."""
    try:
        names, data = read_dat_series(case_dir, fo_name, "coefficient.dat")
    except FileNotFoundError:   # openfoam.org writes <name>/<time>/forceCoeffs.dat
        names, data = read_dat_series(case_dir, fo_name, "forceCoeffs.dat")
    return {n: data[:, i] for i, n in enumerate(names) if i < data.shape[1]}


def read_forces(case_dir: Path, fo_name: str = "forces") -> dict[str, np.ndarray]:
    """Columns of ``forces`` output force.dat: Time, total_x.., pressure_x.., viscous_x.."""
    names, data = read_dat_series(case_dir, fo_name, "force.dat")
    out: dict[str, np.ndarray] = {"Time": data[:, 0]}
    # header is e.g. "Time total_x total_y total_z pressure_x ... viscous_z"
    if len(names) == data.shape[1]:
        for i, n in enumerate(names):
            out[n] = data[:, i]
    else:  # older vector-grouped headers: Time (total) (pressure) (viscous)
        groups = ["total", "pressure", "viscous"]
        for g, gname in enumerate(groups):
            for j, ax in enumerate("xyz"):
                if 1 + 3 * g + j < data.shape[1]:
                    out[f"{gname}_{ax}"] = data[:, 1 + 3 * g + j]
    return out


# --- polyMesh ------------------------------------------------------------------------
def _strip_foam_list(text: str) -> str:
    """Body of the top-level list of a polyMesh file (after the FoamFile header)."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    i = text.find("}")  # end of FoamFile header
    body = text[i + 1:]
    m = re.search(r"\n\s*(\d+)\s*\n?\s*\(", body)
    if m is None:
        raise ValueError("cannot find list start")
    start = m.end()
    end = body.rfind(")")
    return body[start:end]


def read_points(path: Path) -> np.ndarray:
    """Read an OpenFOAM ``polyMesh/points`` file into an ``(n, 3)`` array."""
    body = _strip_foam_list(Path(path).read_text(encoding="utf-8"))
    vals = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=np.float64)
    return vals.reshape(-1, 3)


def read_faces(path: Path) -> list[list[int]]:
    """Read an OpenFOAM ``polyMesh/faces`` file into a list of vertex-index lists."""
    body = _strip_foam_list(Path(path).read_text(encoding="utf-8"))
    return [[int(v) for v in grp.split()] for grp in re.findall(r"\d+\s*\(([^)]*)\)", body)]


def read_boundary(path: Path) -> dict[str, dict]:
    """polyMesh/boundary -> {patch: {type, nFaces, startFace, ...}} (order preserved)."""
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    i = text.find("}")
    body = text[i + 1:]
    out: dict[str, dict] = {}
    for name, inner in re.findall(r"(\w+)\s*\{([^{}]*)\}", body):
        d: dict = {}
        for k, v in re.findall(r"(\w+)\s+([^;]+);", inner):
            v = v.strip()
            d[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
        out[name] = d
    return out


def face_centre(pts: np.ndarray) -> np.ndarray:
    """OpenFOAM face centre: area-weighted centroid of the fan about the point average."""
    if len(pts) == 3:
        return pts.mean(axis=0)
    pa = pts.mean(axis=0)
    total_a, acc = 0.0, np.zeros(3)
    for i in range(len(pts)):
        p0, p1 = pts[i], pts[(i + 1) % len(pts)]
        a = 0.5 * np.linalg.norm(np.cross(p1 - p0, pa - p0))
        acc += a * (p0 + p1 + pa) / 3.0
        total_a += a
    return acc / total_a if total_a > 0 else pa


def patch_face_centres(case_dir: Path, patch: str) -> np.ndarray:
    """(nFaces, 3) face centres of ``patch`` from ``constant/polyMesh`` (ascii)."""
    pm = Path(case_dir) / "constant" / "polyMesh"
    bnd = read_boundary(pm / "boundary")
    if patch not in bnd:
        raise KeyError(f"patch {patch!r} not in {list(bnd)}")
    n, start = int(bnd[patch]["nFaces"]), int(bnd[patch]["startFace"])
    points = read_points(pm / "points")
    faces = read_faces(pm / "faces")
    return np.array([face_centre(points[f]) for f in faces[start:start + n]])
