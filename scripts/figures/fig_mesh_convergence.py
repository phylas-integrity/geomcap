"""C_D vs cell count for Route A (DFG 2D-1), with the reference and the Richardson value.

Output: docs/assets/figures/mesh_convergence.{png,svg}. Data:
``runs/logs/l4/test_route_a_monotone_convergence.json``. Reference C_D = 5.5795
(``geomcap.shapes.cylinder_channel.CD_REF``, the FeatFlow DFG 2D-1 value rounded).
"""

from __future__ import annotations

import numpy as np
from _common import AQUA, BLUE, GRID, INK, INK2, ORANGE, RUNS, load_json, save, style

from geomcap.shapes.cylinder_channel import CD_REF

SRC = RUNS / "logs" / "l4" / "test_route_a_monotone_convergence.json"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    d = load_json(SRC)
    n = np.asarray(d["n_cells"], dtype=float)
    cd = np.asarray(d["C_D"], dtype=float)
    rich = float(d["C_D_richardson"])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.axhline(CD_REF, color=ORANGE, lw=2, zorder=1)
    ax.text(n[0], CD_REF + 0.0006, f"reference {CD_REF} (FeatFlow DFG 2D-1, rounded)", color=INK,
            fontsize=8.5, va="bottom")
    ax.axhline(rich, color=AQUA, lw=2, ls="--", zorder=1)
    ax.text(n[0], rich + 0.0006, f"Richardson {rich:.6f} (ratio {d['refinement_ratio']:g}, "
            f"observed order {d['observed_order']:.3f})", color=INK, fontsize=8.5, va="bottom")
    ax.plot(n, cd, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
    for lv, x, y, it in zip(d["levels"], n, cd, d["iterations"], strict=True):
        ax.annotate(f"level {lv}: {y:.6f}\n{int(x)} cells, {it} it.", (x, y),
                    textcoords="offset points", xytext=(8, 6), fontsize=8, color=INK2)
    ax.set_ylim(min(rich, CD_REF) - 0.002, cd.max() + 0.003)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{int(v)}" for v in n])
    ax.minorticks_off()
    ax.set_xlim(n[0] / 1.5, n[-1] * 2.2)
    ax.set_xlabel("cells (log scale)")
    ax.set_ylabel("C_D (1)")
    ax.set_title("Route A mesh convergence of C_D, nominal θ = (0.2, 0.2, 0.05) m")
    return save(fig, "mesh_convergence")


if __name__ == "__main__":
    print(main())
