"""Hero animation: sweep the cylinder radius r -> docs/assets/img/anim_shape_sweep.gif.

Left: SDF phi around the cylinder with its zero level set, recomputed every frame with
``geomcap.bridges.cfdlab.sdf_on_grid``. Middle: smoothed mask chi on a 16 mm window at the
east point of the cylinder, recomputed with ``cfdlab.mask`` (eps = 1.5 h for the README grid,
h = 0.41/164 m), with phi = 0 and phi = +-eps. Right: C_D against r from the 9 converged
Route A level-1 solves in ``runs/logs/l4/test_cd_smoothness_in_radius.json``; the dots are
the solves, the moving marker is interpolated along the logged quadratic fit
(``quadratic_coefficients``), not solved at every frame.

r follows 50 mm - 1 mm * cos(2 pi k / N) (the range of the 9 solves), so the loop is seamless.
"""

from __future__ import annotations

import numpy as np
from _vis import (BLUE, DIV, GRID, INK, INK2, ORANGE, RUNS, SEQ, fig_to_rgb, load_json,
                  save_gif, style)

SRC = RUNS / "logs" / "l4" / "test_cd_smoothness_in_radius.json"
N_FRAMES = 48
W_IN, H_IN, DPI = 8.0, 3.6, 100  # 800 x 360 px


def grid(x0, x1, y0, y1, h):
    x = np.arange(x0 + h / 2, x1, h)
    y = np.arange(y0 + h / 2, y1, h)
    X, Y = np.meshgrid(x, y, indexing="xy")
    return X, Y, np.stack([X, Y], axis=-1)


def main() -> list[str]:
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    import geomcap  # noqa: F401  (x64)
    from geomcap.bridges import cfdlab
    from geomcap.diff.indicator import default_eps

    style()
    d = load_json(SRC)
    rc = np.asarray(d["pairs_r_CD"], dtype=float)
    r_s, cd_s = rc[:, 0], rc[:, 1]
    coef = np.asarray(d["quadratic_coefficients"], dtype=float)
    cx, cy = float(d["cx"]), float(d["cy"])
    r_lo, r_hi = float(r_s.min()), float(r_s.max())
    r_mid, r_amp = (r_lo + r_hi) / 2, (r_hi - r_lo) / 2

    h_solver = 0.41 / 164                   # README example grid
    eps = float(default_eps(h_solver))      # 1.5 h
    Xa, Ya, Ga = grid(cx - 0.075, cx + 0.075, cy - 0.075, cy + 0.075, 0.00075)
    zx, zy, zh = cx + 0.05, cy, 0.008        # zoom window centre and half-width
    Xz, Yz, Gz = grid(zx - zh, zx + zh, zy - zh, zy + zh, 0.0001)
    sdf_a = jax.jit(lambda t: cfdlab.sdf_on_grid(jnp.asarray(Ga), t))
    sdf_z = jax.jit(lambda t: cfdlab.sdf_on_grid(jnp.asarray(Gz), t))
    mask_z = jax.jit(lambda t: cfdlab.mask(jnp.asarray(Gz), t, eps))
    th = np.linspace(0, 2 * np.pi, 361)
    rr = np.linspace(r_lo, r_hi, 200)
    norm = TwoSlopeNorm(0.0, -0.05, 0.06)

    frames = []
    for k in range(N_FRAMES):
        r = r_mid - r_amp * np.cos(2 * np.pi * k / N_FRAMES)
        theta = jnp.array([cx, cy, r])
        phi = np.asarray(sdf_a(theta))
        phiz = np.asarray(sdf_z(theta))
        chi = np.asarray(mask_z(theta))

        fig = plt.figure(figsize=(W_IN, H_IN))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], left=0.075, right=0.985,
                              bottom=0.15, top=0.80, wspace=0.42)
        a0, a1, a2 = (fig.add_subplot(gs[0, i]) for i in range(3))
        fig.text(0.012, 0.955, "Sweeping the radius r of the DFG 2D-1 cylinder",
                 fontsize=11.5, weight="bold", color=INK, va="top")
        fig.text(0.012, 0.885, f"r = {r * 1e3:6.3f} mm    cx = cy = {cx:g} m", fontsize=9.5,
                 color=INK2, va="top", family="monospace")

        a0.pcolormesh(Xa, Ya, phi, cmap=DIV, norm=norm, shading="auto", rasterized=True)
        a0.contour(Xa, Ya, phi, levels=np.arange(-0.04, 0.08, 0.01), colors="white",
                   linewidths=0.4, alpha=0.8)
        a0.contour(Xa, Ya, phi, levels=[0.0], colors=INK, linewidths=1.4)
        a0.add_patch(plt.Rectangle((zx - zh, zy - zh), 2 * zh, 2 * zh, fill=False,
                                   ec=ORANGE, lw=1.3))
        a0.set_title("SDF φ, φ = 0 black", fontsize=9)
        a0.set_xlim(cx - 0.075, cx + 0.075)
        a0.set_ylim(cy - 0.075, cy + 0.075)

        a1.pcolormesh((Xz - zx) * 1e3, (Yz - zy) * 1e3, chi, cmap=SEQ, vmin=0, vmax=1,
                      shading="auto", rasterized=True)
        a1.contour((Xz - zx) * 1e3, (Yz - zy) * 1e3, phiz, levels=[-eps, 0.0, eps],
                   colors=[INK, ORANGE, INK], linewidths=[0.7, 1.8, 0.7],
                   linestyles=["--", "-", "--"])
        a1.axvline((cx + r_mid - zx) * 1e3, color=INK2, lw=0.6, ls=":")  # r = 50 mm
        a1.set_title("mask χ (zoom), φ = 0, ±ε", fontsize=9)
        a1.set_xlabel("x − 0.25 m (mm)", fontsize=8)
        a1.set_ylabel("y − 0.2 m (mm)", fontsize=8)
        for a in (a0, a1):
            a.set_aspect("equal")
            a.tick_params(labelsize=7.5)
        a0.set_xlabel("x (m)", fontsize=8)
        a0.set_ylabel("y (m)", fontsize=8)
        a0.xaxis.set_major_locator(plt.MaxNLocator(3))
        a0.yaxis.set_major_locator(plt.MaxNLocator(3))

        cd_r = float(np.polyval(coef, r))
        a2.grid(axis="y", color=GRID)
        a2.plot(rr * 1e3, np.polyval(coef, rr), color=ORANGE, lw=1.6, zorder=2,
                label="quadratic fit")
        a2.plot(r_s * 1e3, cd_s, "o", color=BLUE, ms=6, mec="white", mew=1.4, zorder=3,
                label=f"{r_s.size} OpenFOAM solves")
        a2.axvline(r * 1e3, color=INK2, lw=0.8, ls="--", zorder=1)
        a2.plot([r * 1e3], [cd_r], "o", ms=10, mfc="none", mec=INK, mew=2, zorder=4)
        a2.text(0.04, 0.96, f"C_D ≈ {cd_r:.4f} (fit)", transform=a2.transAxes, fontsize=9,
                va="top", family="monospace", color=INK)
        a2.set_title("C_D(r), Route A level 1", fontsize=9)
        a2.set_xlabel("r (mm)", fontsize=8)
        a2.set_ylabel("C_D", fontsize=8)
        a2.tick_params(labelsize=7.5)
        a2.legend(loc="lower right", fontsize=7.5)
        fig.text(0.012, 0.025, "φ, χ recomputed per frame with geomcap.bridges.cfdlab; "
                 "marker interpolated along the fit through the 9 solves "
                 "(runs/logs/l4/test_cd_smoothness_in_radius.json)",
                 fontsize=6.8, color=INK2)
        frames.append(fig_to_rgb(fig, DPI))
        plt.close(fig)
    return [save_gif(frames, "anim_shape_sweep", [90] * N_FRAMES)]


if __name__ == "__main__":
    print(main())
