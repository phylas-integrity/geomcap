"""SDF phi and smoothed mask chi for CylinderChannel and Naca4 (recomputed via cfdlab).

Output: docs/assets/figures/sdf_mask.{png,svg}. Data: recomputed with
``geomcap.bridges.cfdlab.sdf_on_grid`` and ``cfdlab.mask`` at nominal theta; eps = 1.5 h
(``geomcap.diff.indicator.default_eps``).
"""

from __future__ import annotations

import numpy as np
from _common import DIV, INK, ORANGE, SEQ, save, style
from matplotlib.colors import TwoSlopeNorm

import geomcap  # noqa: F401  (x64)
from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel, Naca4


def grid(x0, x1, y0, y1, h):
    x = np.arange(x0 + h / 2, x1, h)
    y = np.arange(y0 + h / 2, y1, h)
    X, Y = np.meshgrid(x, y, indexing="xy")
    return X, Y, np.stack([X, Y], axis=-1)


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    cases = []
    cyl = CylinderChannel()
    h_c = 0.41 / 164  # the README example grid spacing (2.5 mm)
    X, Y, G = grid(0.0, 0.6, 0.0, 0.41, h_c)
    cases.append(("CylinderChannel, θ = (0.2, 0.2, 0.05) m", cyl, h_c, X, Y, G))
    naca = Naca4()
    h_n = 0.005
    X, Y, G = grid(-0.15, 1.15, -0.25, 0.25, h_n)
    cases.append(("Naca4 (NACA 2412, α = 0), chord 1 m",
                  naca, h_n, X, Y, G))

    zooms = [(0.14, 0.26, 0.14, 0.26), (-0.03, 0.09, -0.05, 0.05)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1.35, 0.8]})
    for row, (title, geo, h, X, Y, G) in enumerate(cases):
        phi = np.asarray(cfdlab.sdf_on_grid(G, geo.theta, geo))
        eps = float(default_eps(h))
        chi = np.asarray(cfdlab.mask(G, geo.theta, eps, geo))
        ax = axes[row, 0]
        norm = TwoSlopeNorm(0.0, float(phi.min()), float(phi.max()))
        im = ax.pcolormesh(X, Y, phi, cmap=DIV, norm=norm, shading="auto", rasterized=True)
        ax.contour(X, Y, phi, levels=np.arange(-0.5, 0.5, 0.025), colors="white",
                   linewidths=0.35, alpha=0.8)
        ax.contour(X, Y, phi, levels=[0.0], colors=INK, linewidths=1.6)
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01).set_label("φ (m)")
        ax.set_title(f"{title}\nφ (contours every 25 mm), φ = 0 in black", fontsize=9)
        ax2 = axes[row, 1]
        im2 = ax2.pcolormesh(X, Y, chi, cmap=SEQ, vmin=0, vmax=1, shading="auto",
                             rasterized=True)
        ax2.contour(X, Y, phi, levels=[0.0], colors=ORANGE, linewidths=1.0)
        fig.colorbar(im2, ax=ax2, shrink=0.85, pad=0.01).set_label("χ (1)")
        ax2.set_title(f"χ = ½(1 − tanh(φ/ε)), h = {h * 1e3:.2f} mm, ε = 1.5h = "
                      f"{eps * 1e3:.2f} mm\nφ = 0 in orange", fontsize=9)
        x0, x1, y0, y1 = zooms[row]
        Xz, Yz, Gz = grid(x0, x1, y0, y1, h / 5)
        ax3 = axes[row, 2]
        ax3.pcolormesh(Xz, Yz, np.asarray(cfdlab.mask(Gz, geo.theta, eps, geo)), cmap=SEQ,
                       vmin=0, vmax=1, shading="auto", rasterized=True)
        ax3.contour(Xz, Yz, np.asarray(cfdlab.sdf_on_grid(Gz, geo.theta, geo)),
                    levels=[-eps, 0.0, eps], colors=[INK, ORANGE, INK],
                    linewidths=[0.6, 1.0, 0.6], linestyles=["--", "-", "--"])
        ax3.set_title("zoom: χ with φ = ±ε dashed", fontsize=9)
        ax3.xaxis.set_major_locator(plt.MaxNLocator(4))
        for a in (ax, ax2, ax3):
            a.set_aspect("equal")
            a.set_xlabel("x (m)")
            a.set_ylabel("y (m)")
    return save(fig, "sdf_mask")


if __name__ == "__main__":
    print(main())
