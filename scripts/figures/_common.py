"""Shared helpers for the documentation figures (``scripts/figures/``).

Every figure script reads only files under ``runs/`` produced by the geomcap build, or
recomputes from the geomcap API, and writes PNG (dpi 150+) and SVG into
``docs/assets/figures/``. A script whose input file is missing raises ``MissingData``;
``make_all.py`` records that and moves on, so no figure is ever drawn from invented data.

Colours: the dataviz reference palette (categorical blue / orange / aqua, a one-hue blue
sequential ramp and a blue <-> red diverging map with a grey midpoint).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "assets" / "figures"

# --- palette (dataviz reference instance) ---------------------------------------------
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
VIOLET = "#6a4ce2"
GREY = "#9c9c9c"
SEQ_STOPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("geomcap_seq", SEQ_STOPS)
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    "geomcap_seq_orange", ["#fde6d8", "#f9b98f", "#f47230", "#c4511a", "#7a2e0a"])
DIV = LinearSegmentedColormap.from_list(
    "geomcap_div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#9c1c1d"])


class MissingData(FileNotFoundError):
    """A required input under ``runs/`` does not exist."""


def rel(path: Path) -> str:
    """Repository-relative POSIX path (used in captions and the figure index)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def need(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise MissingData(f"missing input: {rel(path) if path.is_absolute() else path}")
    return path


def load_json(path: Path):
    return json.loads(need(path).read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 160, "font.size": 9.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "legend.frameon": False,
        "svg.fonttype": "none", "svg.hashsalt": "geomcap-docs",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig, name: str, svg: bool = True) -> list[str]:
    """Write ``<name>.png`` (and ``.svg``) into docs/assets/figures; return repo paths."""
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    png = OUT / f"{name}.png"
    fig.savefig(png, dpi=160, bbox_inches="tight", metadata={"Software": None})
    out.append(rel(png))
    if svg:
        p = OUT / f"{name}.svg"
        fig.savefig(p, bbox_inches="tight", metadata={"Date": None, "Creator": None})
        out.append(rel(p))
    plt.close(fig)
    return out


def latest_time_dir(case: Path, field: str = "p") -> Path:
    times = []
    for d in Path(case).iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if d.is_dir() and t > 0 and (d / field).exists():
            times.append((t, d))
    if not times:
        raise MissingData(f"no solved time directory in {rel(case)}")
    return max(times)[1]


def read_polymesh(case: Path):
    """``(points (P,3), faces list[array], owner (F,), boundary dict)`` of an ascii polyMesh."""
    from geomcap.discretize import foam_parse

    pm = need(Path(case) / "constant" / "polyMesh")
    pts = foam_parse.read_points(need(pm / "points"))
    faces = [list(f) for f in foam_parse.read_faces(need(pm / "faces"))]
    bnd = foam_parse.read_boundary(need(pm / "boundary"))
    return pts, faces, bnd


def patch_polygons(pts, faces, bnd, patch: str):
    start, n = int(bnd[patch]["startFace"]), int(bnd[patch]["nFaces"])
    return [pts[f][:, :2] for f in faces[start:start + n]], start, n
