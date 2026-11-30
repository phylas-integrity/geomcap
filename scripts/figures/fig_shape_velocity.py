"""Normal shape velocity V_j . n on the boundary for every theta component.

Output: docs/assets/figures/shape_velocity.{png,svg}. Data: recomputed with
``geomcap.bridges.cfdlab.boundary_velocity`` (points, normals, V = dX/dtheta) at nominal
theta for CylinderChannel (cx, cy, r) and Naca4 (m, p, t, alpha).
"""

from __future__ import annotations

import numpy as np
from _common import DIV, INK2, save, style
from matplotlib.colors import TwoSlopeNorm

import geomcap  # noqa: F401
from geomcap.bridges import cfdlab
from geomcap.shapes import CylinderChannel, Naca4

UNITS = {"cx": "m/m", "cy": "m/m", "r": "m/m", "m": "m per unit m", "p": "m per unit p",
         "t": "m per unit t", "alpha": "m/rad"}


def panel(fig, ax, pts, nrm, vn, name, scale):
    x, y = pts[:, 0], pts[:, 1]
    ax.plot(np.r_[x, x[:1]], np.r_[y, y[:1]], color=INK2, lw=0.6, zorder=1)
    lim = float(np.abs(vn).max()) or 1.0
    norm = TwoSlopeNorm(0.0, -lim, lim)
    step = max(1, len(x) // 48)
    s = slice(None, None, step)
    ax.quiver(x[s], y[s], (vn * nrm[:, 0])[s], (vn * nrm[:, 1])[s], vn[s], cmap=DIV,
              norm=norm, angles="xy", scale_units="xy", scale=1.0 / scale, width=0.006,
              zorder=2)
    sc = ax.scatter(x, y, c=vn, cmap=DIV, norm=norm, s=9, zorder=3, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label(f"V·n ({UNITS[name]})")
    ax.set_title(f"θ component {name}", fontsize=9.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    fig = plt.figure(figsize=(13, 10), layout="constrained")
    sub = fig.subfigures(2, 1, height_ratios=[0.8, 1.2])
    for sf, geo, n, title in ((sub[0], CylinderChannel(), 240,
                               "CylinderChannel, θ = (cx, cy, r) = (0.2, 0.2, 0.05) m"),
                              (sub[1], Naca4(), 400,
                               "Naca4 (NACA 2412), θ = (m, p, t, α) = (0.02, 0.4, 0.12, 0)")):
        pts, nrm, V = (np.asarray(a) for a in cfdlab.boundary_velocity(n, geo.theta, geo))
        vn = np.einsum("nk,nkd->nd", nrm, V)  # (n, d): V_j . n
        names = list(geo.space.names)
        axes = (sf.subplots(1, 4) if len(names) == 3 else sf.subplots(2, 2)).ravel()
        sf.suptitle(f"{title}: arrows (V·n) n, colour V·n, {n} boundary points",
                    fontsize=10.5, x=0.01, ha="left")
        size = float(np.ptp(pts[:, 0]))
        for j, ax in enumerate(axes):
            if j >= len(names):
                ax.axis("off")
                continue
            lim = float(np.abs(vn[:, j]).max()) or 1.0
            panel(sf, ax, pts, nrm, vn[:, j], names[j], 0.18 * size / lim)
            pad = 0.25 * size
            ypad = pad if len(names) == 3 else 0.2 * size
            ax.set_xlim(pts[:, 0].min() - pad / 2, pts[:, 0].max() + pad / 2)
            ax.set_ylim(pts[:, 1].min() - ypad, pts[:, 1].max() + ypad)
        if len(names) == 3:
            axes[3].text(0.0, 0.5, "Positive V·n: the boundary moves\noutward (into the fluid) as\n"
                         "θ_j increases. n = ∇φ/|∇φ|\npoints from solid into fluid.",
                         transform=axes[3].transAxes, va="center", fontsize=9, color=INK2)
    return save(fig, "shape_velocity")


if __name__ == "__main__":
    print(main())
