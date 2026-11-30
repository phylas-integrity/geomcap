"""Precomputed phi / chi frames for the 2D demo (docs/demos/2d.md) -> docs/demos/frames2d.json.

    uv run python scripts/figures/make_frames2d.py

Two sweeps, each frame computed with ``geomcap.bridges.cfdlab`` on a uniform cell-centred
grid: CylinderChannel over r (cx = cy = 0.2 m) and Naca4 (NACA 2412) over alpha. phi is
stored as uint16 quantised linearly over the sweep's [min, max] (step stated in the file),
chi = mask(grid, theta, eps = 1.5 h) as uint8 (chi * 255), both little-endian base64,
row-major with y increasing. ``boundary`` holds ``cfdlab.boundary_velocity`` points (x, y)
and the normal velocity V.n for the swept parameter at the same theta.
"""

from __future__ import annotations

import base64
import json

import numpy as np
from _common import ROOT

import geomcap  # noqa: F401
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel, Naca4

OUT = ROOT / "docs" / "demos" / "frames2d.json"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def sweep(geo, idx: int, values, box, h, n_bnd, title, unit, scale_label):
    x0, x1, y0, y1 = box
    xs = np.arange(x0 + h / 2, x1, h)
    ys = np.arange(y0 + h / 2, y1, h)
    G = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1)
    eps = float(default_eps(h))
    phis, chis, bnds = [], [], []
    thetas = []
    for v in values:
        th = np.asarray(geo.theta, dtype=float).copy()
        th[idx] = v
        thetas.append(th.tolist())
        phis.append(np.asarray(cfdlab.sdf_on_grid(G, th, geo)))
        chis.append(np.asarray(cfdlab.mask(G, th, eps, geo)))
        pts, nrm, V = (np.asarray(a) for a in cfdlab.boundary_velocity(n_bnd, th, geo))
        vn = np.einsum("nk,nk->n", nrm, V[:, :, idx])
        bnds.append(np.round(np.c_[pts[:, :2], vn], 6).tolist())
    lo = float(min(p.min() for p in phis))
    hi = float(max(p.max() for p in phis))
    step = (hi - lo) / 65535.0
    frames = []
    for th, p, c, b in zip(thetas, phis, chis, bnds, strict=True):
        q = np.round((p - lo) / step).astype("<u2")
        frames.append({"theta": th, "phi": b64(q),
                       "chi": b64(np.round(c * 255).astype("u1")), "boundary": b})
    return {"title": title, "param": {"name": geo.space.names[idx], "unit": unit,
                                      "label": scale_label,
                                      "values": [float(v) for v in values]},
            "theta_names": list(geo.space.names),
            "grid": {"x0": float(xs[0]), "y0": float(ys[0]), "h": h, "nx": int(xs.size),
                     "ny": int(ys.size), "box": list(box)},
            "eps": eps, "phi_min": lo, "phi_max": hi, "phi_step": step,
            "frames": frames}


def main() -> None:
    cyl = sweep(CylinderChannel(), 2, np.linspace(0.04, 0.06, 21), (0.0, 0.6, 0.0, 0.41),
                0.005, 96, "CylinderChannel: radius sweep (cx = cy = 0.2 m)", "m", "r")
    naca = sweep(Naca4(), 3, np.linspace(-0.35, 0.35, 15), (-0.15, 1.15, -0.4, 0.4), 0.01,
                 160, "Naca4 (NACA 2412): angle-of-attack sweep (nose up = positive)", "rad",
                 "α")
    doc = {"generator": "scripts/figures/make_frames2d.py", "api": "geomcap.bridges.cfdlab",
           "sign": "phi < 0 inside the solid; chi = 0.5 (1 - tanh(phi / eps))",
           "datasets": {"cylinder": cyl, "naca": naca}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT).as_posix()}: {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
