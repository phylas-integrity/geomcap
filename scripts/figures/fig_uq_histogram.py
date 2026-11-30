"""Histogram of the 64 Monte Carlo C_D samples with MC and first-order mean +/- std.

Output: docs/assets/figures/uq_histogram.{png,svg}. Data: ``runs/uq/summary.json``
(``C_D_samples``, ``mc``, ``first_order``), written by ``examples/run_uq.py``.
"""

from __future__ import annotations

import numpy as np
from _common import BLUE, GRID, INK, ORANGE, RUNS, load_json, save, style

SRC = RUNS / "uq" / "summary.json"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    s = load_json(SRC)
    cd = np.array([s["C_D_samples"][k] for k in sorted(s["C_D_samples"])], dtype=float)
    mc, fo = s["mc"], s["first_order"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    counts, _, _ = ax.hist(cd, bins=14, color="#9dc8f7", edgecolor="white", linewidth=2,
                           label=f"Monte Carlo samples (n = {cd.size})", zorder=2)
    top = counts.max()
    for y, c, est, name in ((top * 1.18, BLUE, mc, "Monte Carlo"),
                            (top * 1.34, ORANGE, fo, f"First order ({fo['n_solves']} solves)")):
        m, sd = est["mean"], est["std"]
        ax.vlines(m, 0, y, color=c, lw=2, zorder=3)
        ax.errorbar([m], [y], xerr=[[sd], [sd]], fmt="o", color=c, ms=8, elinewidth=2,
                    capsize=5, capthick=2, zorder=4, label=f"{name}: mean {m:.4f} ± std {sd:.4f}")
    lo, hi = mc["std_ci95"]
    ax.set_ylim(0, top * 1.9)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_xlabel("C_D (1), Route A level 1")
    ax.set_ylabel("count")
    ax.set_title(f"C_D under shape uncertainty (Sobol seed {s['sobol_seed']}); MC std 95% CI "
                 f"[{lo:.4f}, {hi:.4f}]", color=INK, fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.5)
    return save(fig, "uq_histogram")


if __name__ == "__main__":
    print(main())
