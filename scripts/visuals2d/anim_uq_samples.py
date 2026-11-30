"""The 64 Sobol realisations one by one -> docs/assets/img/anim_uq_samples.gif.

Left: each realisation's cylinder outline in (x, y), drawn exactly (circle of radius r about
(cx, cy)) and shown on two 8 mm windows at the nominal east and north points, where the
sub-millimetre perturbations are visible; a full view marks the windows. Right: the C_D
histogram builds up sample by sample; the last frame adds the Monte Carlo mean +- std and the
first-order mean +- std (7 solves).

Data: theta per realisation from ``runs/uq/materialise_summary.json`` (``per_id.*.theta``),
C_D from ``runs/uq/summary.json`` (``C_D_samples``, ``mc``, ``first_order``), joined on the
realisation id, in id (Sobol) order.
"""

from __future__ import annotations

import numpy as np
from _vis import (BLUE, GRID, INK, INK2, ORANGE, RUNS, fig_to_rgb, load_json, save_gif,
                  style)

SUMMARY = RUNS / "uq" / "summary.json"
MATER = RUNS / "uq" / "materialise_summary.json"
W_IN, H_IN, DPI = 8.0, 4.0, 100  # 800 x 400 px
ZH = 0.004                        # half-width of the zoom windows (m)
PAST = "#7fb2ec"


def main() -> list[str]:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    style()
    s = load_json(SUMMARY)
    per = load_json(MATER)["per_id"]
    ids = sorted(s["C_D_samples"])
    missing = [i for i in ids if i not in per]
    if missing:
        raise KeyError(f"realisations without theta: {missing}")
    theta = np.array([[per[i]["theta"][c] for c in ("cx", "cy", "r")] for i in ids], float)
    cd = np.array([s["C_D_samples"][i] for i in ids], dtype=float)
    mc, fo = s["mc"], s["first_order"]
    nom = (s["prior"]["cx"]["loc"], s["prior"]["cy"]["loc"], s["prior"]["r"]["loc"])
    n = cd.size

    edges = np.histogram_bin_edges(cd, bins=14)
    top = np.histogram(cd, edges)[0].max()
    th = np.linspace(0, 2 * np.pi, 2001)
    windows = [("east point", nom[0] + nom[2], nom[1]), ("north point", nom[0], nom[1] + nom[2])]

    def outline(t, wx, wy):
        """Exact circle of realisation t, in mm relative to the window centre."""
        cx, cy, r = t
        return np.column_stack([cx + r * np.cos(th) - wx, cy + r * np.sin(th) - wy]) * 1e3

    def draw(k: int, final: bool):
        fig = plt.figure(figsize=(W_IN, H_IN))
        gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 0.8, 1.7], left=0.07, right=0.985,
                              bottom=0.12, top=0.79, wspace=0.45, hspace=0.45)
        a_full = fig.add_subplot(gs[0, 0])
        a_txt = fig.add_subplot(gs[1, 0])
        a_z = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
        a_h = fig.add_subplot(gs[:, 2])
        fig.text(0.012, 0.965, "Shape uncertainty: 64 Sobol realisations of the cylinder",
                 fontsize=11.5, weight="bold", color=INK, va="top")
        pr = s["prior"]
        fig.text(0.012, 0.9, "; ".join(
                     f"{c} ~ N({pr[c]['loc'] * 1e3:g}, {pr[c]['scale'] * 1e3:g}²) mm"
                     for c in ("cx", "cy", "r"))
                 + f", truncated at {pr['r']['k']:g}σ; Sobol seed {s['sobol_seed']}",
                 fontsize=8.5,
                 color=INK2, va="top")

        a_full.plot(nom[0] + nom[2] * np.cos(th), nom[1] + nom[2] * np.sin(th), color=INK,
                    lw=1)
        for _, wx, wy in windows:
            a_full.add_patch(plt.Rectangle((wx - ZH, wy - ZH), 2 * ZH, 2 * ZH, fill=False,
                                           ec=ORANGE, lw=1.2))
        a_full.set_xlim(nom[0] - 0.065, nom[0] + 0.065)
        a_full.set_ylim(nom[1] - 0.065, nom[1] + 0.065)
        a_full.set_title("nominal, windows", fontsize=8.5)

        for ax, (name, wx, wy) in zip(a_z, windows):
            n_past = k if not final else k + 1
            ax.add_collection(LineCollection(
                [outline(theta[j], wx, wy) for j in range(n_past)], colors=PAST,
                linewidths=0.7, alpha=0.6, zorder=2))
            if not final:
                xy = outline(theta[k], wx, wy)
                ax.plot(xy[:, 0], xy[:, 1], color=ORANGE, lw=2.0, zorder=3)
            ax.plot((nom[0] + nom[2] * np.cos(th) - wx) * 1e3,
                    (nom[1] + nom[2] * np.sin(th) - wy) * 1e3, color=INK, lw=0.8, ls="--",
                    zorder=1)
            ax.set_xlim(-ZH * 1e3, ZH * 1e3)
            ax.set_ylim(-ZH * 1e3, ZH * 1e3)
            ax.set_title(f"{name} (mm)", fontsize=8.5)
        for ax in (a_full, *a_z):
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
        a_full.xaxis.set_major_locator(plt.MaxNLocator(3))
        a_full.yaxis.set_major_locator(plt.MaxNLocator(3))

        a_txt.axis("off")
        if final:
            lines = [f"all {n} realisations", "dashed: nominal", "", "MC: mean ± std",
                     "first order: mean ± std"]
        else:
            cx, cy, r = theta[k]
            lines = [f"realisation {ids[k]}  ({k + 1}/{n})", f"cx = {cx * 1e3:8.3f} mm",
                     f"cy = {cy * 1e3:8.3f} mm", f"r  = {r * 1e3:8.3f} mm",
                     f"C_D = {cd[k]:.5f}"]
        a_txt.text(0.0, 1.0, "\n".join(lines), transform=a_txt.transAxes, va="top",
                   fontsize=8, family="monospace", color=INK, linespacing=1.5)

        seen = cd[: k + 1]
        counts = np.histogram(seen, edges)[0]
        a_h.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#9dc8f7",
                edgecolor="white", linewidth=1.5, zorder=2)
        if not final:
            b = min(np.searchsorted(edges, cd[k], side="right") - 1, edges.size - 2)
            a_h.bar(edges[b], 1, bottom=counts[b] - 1, width=edges[b + 1] - edges[b],
                    align="edge", color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        else:
            for y, c, est, name in ((top * 1.2, BLUE, mc, f"Monte Carlo ({n} solves)"),
                                    (top * 1.45, ORANGE, fo,
                                     f"first order ({fo['n_solves']} solves)")):
                m, sd = est["mean"], est["std"]
                a_h.vlines(m, 0, y, color=c, lw=1.8, zorder=4)
                a_h.errorbar([m], [y], xerr=[[sd], [sd]], fmt="o", color=c, ms=6,
                             elinewidth=1.8, capsize=4, capthick=1.8, zorder=5,
                             label=f"{name}: {m:.4f} ± {sd:.4f}")
            a_h.legend(loc="upper left", fontsize=7.5)
        a_h.set_xlim(edges[0] - 0.02, edges[-1] + 0.02)
        a_h.set_ylim(0, top * 1.9)
        a_h.grid(axis="y", color=GRID, zorder=0)
        a_h.set_xlabel("C_D", fontsize=8.5)
        a_h.set_ylabel("count", fontsize=8.5)
        a_h.tick_params(labelsize=7.5)
        a_h.set_title(f"C_D histogram, n = {k + 1}", fontsize=9)
        fig.text(0.012, 0.02, "data: runs/uq/materialise_summary.json (θ), "
                 "runs/uq/summary.json (C_D, MC, first order)", fontsize=6.8, color=INK2)
        img = fig_to_rgb(fig, DPI)
        plt.close(fig)
        return img

    frames = [draw(k, final=False) for k in range(n)]
    frames.append(draw(n - 1, final=True))
    return [save_gif(frames, "anim_uq_samples", [110] * n + [4000])]


if __name__ == "__main__":
    print(main())
