"""3D renders of the CFD accuracy study (PyVista off-screen, style of scripts/visuals3d/).

    uv run --group examples python scripts/studies/cfd/render_study_cfd.py

* ``study_cfd_3d_ogrid_L3.png``: the level-3 Route A O-grid around the cylinder (close-up).
* ``study_cfd_3d_naca_flow.png``: Route B NACA 2412 (finest solved level), wall pressure on
  the airfoil plus a |U| slice.
Inputs: case directories under ``runs/studies/cfd/cases/``. A missing case is skipped.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "visuals3d"))
import common as c  # noqa: E402

CASES = c.ROOT / "runs" / "studies" / "cfd" / "cases"


def latest_time(case: Path) -> str:
    times = [p.name for p in case.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name)
             and p.name != "0"]
    return max(times, key=int)


def ogrid() -> None:
    case = CASES / "refine_L3"
    if not (case / "constant" / "polyMesh" / "faces").exists():
        print("ogrid: skipped (no level-3 case)")
        return
    foam = c.foam_case(case, "study_cfd_L3", ())
    m = c.read_foam(foam)
    n_cells = m["internalMesh"].n_cells
    clip = (0.19, 0.42, 0.19, 0.41, -1, 1)
    vol = m["internalMesh"].clip_box(clip, invert=False, crinkle=True)
    body = m["boundary"]["body"]
    p = c.plotter()
    p.add_mesh(vol.extract_surface(algorithm=None), color="#dde2e9", show_edges=True,
               **c.MAT, edge_color=c.EDGE, line_width=0.4, smooth_shading=False)
    a = p.add_mesh(body.extract_surface(algorithm=None), color=c.PATCH_COLORS["body"],
                   show_edges=False, smooth_shading=False)
    c.on_top(a)
    c.set_view(p, (0.15, -0.25, 0.95), up=(0, 1, 0), zoom=3.2, focal=(0.3, 0.3, 0.005))
    img = c.snap(p)
    p.close()
    out = c.compose(
        img,
        "Route A level 3: O-grid close-up",
        f"Level 3 of the refinement study: {n_cells} hex cells (every block count of level 2 "
        "doubled, same total expansion ratios). View: the upper-right quarter of the O-grid, "
        "from the cylinder (red) to the top wall and the O-grid square's corner at "
        "(0.4, 0.41) m, where the diagonal block edge meets the downstream block.",
        f"source: {c.rel(case)}/constant/polyMesh (scripts/studies/cfd/run_refinement.py)",
        legend=[("body (wall)", c.PATCH_COLORS["body"]), ("fluid hex cells", "#dde2e9")],
    )
    c.save_png(out, "study_cfd_3d_ogrid_L3.png")


def naca_flow() -> None:
    cases = sorted(CASES.glob("routeB_L*"))
    cases = [q for q in cases if (q / "geomcap_result.json").exists()]
    if not cases:
        print("naca_flow: skipped (no solved Route B case)")
        return
    case = cases[-1]
    t = latest_time(case)
    foam = c.foam_case(case, f"study_cfd_{case.name}", (t,))
    m = c.read_foam(foam, float(t))
    vol = m["internalMesh"]
    body = m["boundary"]["body"].extract_surface(algorithm=None)
    zs = 10.0
    box = (-0.6, 2.0, -0.6, 0.6, -1, 1)
    sl = vol.clip_box(box, invert=False, crinkle=False)
    sl = sl.slice(normal="z", origin=(0, 0, 0.0001))
    sl["|U|"] = np.linalg.norm(sl.point_data["U"], axis=1)
    body = body.scale((1, 1, zs), inplace=False)
    p = c.plotter()
    umax = float(sl["|U|"].max())
    p.add_mesh(sl, scalars="|U|", cmap="Blues", clim=(0, umax), show_scalar_bar=False,
               **c.MAT)
    pr = body.point_data["p"]
    plim = float(np.abs(pr).max())
    a = p.add_mesh(body, scalars="p", cmap="RdBu_r", clim=(-plim, plim),
                   show_scalar_bar=False, lighting=False)
    c.on_top(a)
    c.set_view(p, (0.2, -0.45, 0.9), up=(0, 1, 0), zoom=2.4, focal=(0.5, 0.0, 0.0))
    img = c.snap(p)
    p.close()
    lvl = case.name.split("_L")[-1]
    out = c.compose(
        img,
        "Route B: NACA 2412, α = 0, Re = 1000 (laminar, steady)",
        f"Level {lvl} snappyHexMesh case solved with simpleFoam: |U| on the mid-plane slice "
        f"(0 to {umax:.2f} m/s, U∞ = 1 m/s) and kinematic wall pressure p on the airfoil "
        f"(±{plim:.2f} m²/s², p = 0 at the outlet). Extrusion depth (z) drawn x{zs:.0f}.",
        f"source: {c.rel(case)} (scripts/studies/cfd/run_route_b.py)",
        colorbars=[{"cmap": "Blues", "clim": (0.0, umax), "title": "|U| (m/s)",
                    "fmt": "%.2f", "side": "left"},
                   {"cmap": "RdBu_r", "clim": (-plim, plim), "title": "p (m²/s²)",
                    "fmt": "%.2f", "side": "right"}],
    )
    c.save_png(out, "study_cfd_3d_naca_flow.png")


if __name__ == "__main__":
    c.silence_vtk()
    ogrid()
    naca_flow()
