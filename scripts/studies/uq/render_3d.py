"""study_uq_rings3d.png and study_uq_rings_orbit.gif: the 256 sampled cylinder outlines.

    uv run --group examples python scripts/studies/uq/render_3d.py [--no-gif]

Each realisation's cylinder cross-section (centre (cx, cy), radius r) is drawn as a ring,
with its deviation from the nominal (0.2, 0.2, 0.05) m multiplied by ``K``, and stacked
along z in order of increasing C_D. Ring colour is C_D. Style and helpers from
``scripts/visuals3d/common.py``. Data: ``docs/assets/data/study_uq_level1.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "visuals3d"))

import common as c  # noqa: E402
import numpy as np  # noqa: E402

SRC = ROOT / "docs" / "assets" / "data" / "study_uq_level1.json"
K = 12.0                      # deviation exaggeration about the nominal theta
NOMINAL = np.array([0.2, 0.2, 0.05])
STACK_H = 0.15                # m, total height of the C_D-ordered stack
CMAP = "plasma"


def load():
    s = json.loads(SRC.read_text(encoding="utf-8"))
    ids = sorted(s["samples"])
    th = np.array([s["samples"][i]["theta"] for i in ids])
    cd = np.array([s["samples"][i]["C_D"] for i in ids])
    return th, cd


def ring(cx, cy, r, z, n=180):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a), np.full(n, z)])
    return c.pv.lines_from_points(np.vstack([pts, pts[:1]]))


def scene(th, cd, size):
    order = np.argsort(cd)
    ex = NOMINAL + K * (th - NOMINAL)
    lo, hi = float(cd.min()), float(cd.max())
    dz = STACK_H / len(cd)
    p = c.plotter(size=size)
    for k, i in enumerate(order):
        m = ring(*ex[i], k * dz).tube(radius=0.0006, n_sides=8)
        p.add_mesh(m, scalars=np.full(m.n_points, cd[i]), cmap=CMAP, clim=(lo, hi),
                   show_scalar_bar=False, **c.MAT)
    for z in (-0.06 * STACK_H, 1.05 * STACK_H):  # nominal outline at both ends
        p.add_mesh(ring(*NOMINAL, z).tube(radius=0.0013, n_sides=8), color="#111111")
    return p, (lo, hi), STACK_H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args(argv)
    th, cd = load()
    p, clim, height = scene(th, cd, (c.W_IMG, 860))
    focal = (NOMINAL[0], NOMINAL[1], 0.5 * height)
    c.set_view(p, (0.9, -1.0, 0.75), up=(0, 0, 1), zoom=1.2, focal=focal)
    img = c.snap(p)
    p.close()
    sd = th.std(axis=0, ddof=1) * 1000
    out = c.compose(
        img,
        f"The {cd.size} sampled cylinder outlines, ordered by C_D",
        f"Each ring is one Sobol realisation's cross-section (centre cx, cy; radius r), with "
        f"its deviation from the nominal (0.2, 0.2, 0.05) m drawn x{K:.0f}. Rings are stacked "
        f"bottom to top in order of increasing C_D (level 1) and coloured by C_D "
        f"({clim[0]:.4f} to {clim[1]:.4f}); black rings: nominal outline. Sample std: "
        f"cx {sd[0]:.2f} mm, cy {sd[1]:.2f} mm, r {sd[2]:.2f} mm. Larger rings sit higher: "
        f"r carries almost all of the C_D variance.",
        f"source: {c.rel(SRC)} (theta and C_D per sample); "
        f"script: scripts/studies/uq/render_3d.py",
        colorbars=[dict(title="C_D", cmap=CMAP, clim=clim, fmt="%.3f", side="right")],
    )
    c.save_png(out, "study_uq_rings3d.png")
    if not args.no_gif:
        from PIL import ImageDraw

        p, clim, height = scene(th, cd, (640, 400))
        focal = (NOMINAL[0], NOMINAL[1], 0.5 * height)
        frames = []
        for pos, foc, up in c.orbit_cameras(focal, 0.95, 28.0, 36, start_deg=-50.0):
            p.camera_position = [pos, foc, up]
            p.camera.view_angle = 30
            f = c.snap(p)
            d = ImageDraw.Draw(f)
            txt = f"{cd.size} outlines, deviations x{K:.0f}, colour C_D {clim[0]:.3f}-{clim[1]:.3f}"
            ft = c._font(False, 13)
            d.rounded_rectangle([8, f.height - 28, 18 + d.textlength(txt, font=ft),
                                 f.height - 6], 5, fill=(255, 255, 255), outline=c.RULE)
            d.text((13, f.height - 25), txt, font=ft, fill=c.INK)
            frames.append(f)
        p.close()
        c.save_gif(frames, "study_uq_rings_orbit.gif", 90, limit=4_000_000)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
