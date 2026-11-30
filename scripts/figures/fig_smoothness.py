"""C_D vs cylinder radius r with the quadratic fit and its residuals (L4.4 gate).

Output: docs/assets/figures/smoothness.{png,svg}. Data:
``runs/logs/l4/test_cd_smoothness_in_radius.json`` (9 converged solves, Route A level 1;
``quadratic_coefficients`` are numpy.polyfit order: highest power first; residuals are the
logged ones).
"""

from __future__ import annotations

import numpy as np
from _common import BLUE, GRID, INK2, ORANGE, RUNS, load_json, save, style

SRC = RUNS / "logs" / "l4" / "test_cd_smoothness_in_radius.json"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    d = load_json(SRC)
    rc = np.asarray(d["pairs_r_CD"], dtype=float)
    r, cd = rc[:, 0], rc[:, 1]
    coef = np.asarray(d["quadratic_coefficients"], dtype=float)
    res = np.asarray(d["residuals"], dtype=float)
    rr = np.linspace(r.min(), r.max(), 200)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.grid(axis="y", color=GRID)
    a1.plot(rr * 1e3, np.polyval(coef, rr), color=ORANGE, lw=2, label="quadratic fit", zorder=2)
    a1.plot(r * 1e3, cd, "o", color=BLUE, ms=8, mec="white", mew=2, label="solves", zorder=3)
    a1.set_ylabel("C_D (1)")
    a1.legend(loc="upper left")
    a1.set_title(f"C_D vs r, Route A level {d['level']} ({d['n_cells']} cells), cx = cy = 0.2 m: "
                 f"dC_D/dr = {d['dCD_dr_at_0p05']:.3f} /m at r = 0.05 m", fontsize=9.5)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.vlines(r * 1e3, 0, res * 1e6, color=BLUE, lw=2)
    a2.plot(r * 1e3, res * 1e6, "o", color=BLUE, ms=6, mec="white", mew=1.5)
    a2.grid(axis="y", color=GRID)
    a2.set_ylabel("residual (10⁻⁶)")
    a2.set_xlabel("r (mm)")
    a2.set_title(f"fit residuals: max |res| = {d['max_abs_residual']:.3g}, total variation "
                 f"{d['total_variation']:.4f}, ratio {d['ratio_tv_over_max_residual']:.3g} "
                 f"(gate ≥ {d['required_ratio']:g})", fontsize=9)
    return save(fig, "smoothness")


if __name__ == "__main__":
    print(main())
