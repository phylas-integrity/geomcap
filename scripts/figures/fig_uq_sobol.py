"""The 64 Sobol realisations in (cx, cy, r), coloured by their solved C_D.

Output: docs/assets/figures/uq_sobol.{png,svg}. Data: theta per realisation from
``runs/uq/materialise_summary.json`` (``per_id.<id>.theta``) and C_D from
``runs/uq/summary.json`` (``C_D_samples``), joined on the realisation id.
"""

from __future__ import annotations

import numpy as np
from _common import INK2, RUNS, SEQ, load_json, save, style

SUMMARY = RUNS / "uq" / "summary.json"
MATERIALISE = RUNS / "uq" / "materialise_summary.json"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    s = load_json(SUMMARY)
    m = load_json(MATERIALISE)["per_id"]
    ids = sorted(s["C_D_samples"])
    missing = [i for i in ids if i not in m]
    if missing:
        raise KeyError(f"theta missing for ids {missing}")
    th = np.array([[m[i]["theta"][k] for k in ("cx", "cy", "r")] for i in ids]) * 1e3
    cd = np.array([s["C_D_samples"][i] for i in ids])
    pr = s["prior"]
    fig = plt.figure(figsize=(12.5, 4.4), layout="constrained")
    axes = fig.subplots(1, 3)
    pairs = [(0, 1), (0, 2), (1, 2)]
    lab = ["cx (mm)", "cy (mm)", "r (mm)"]
    for ax, (a, b) in zip(axes, pairs, strict=True):
        sc = ax.scatter(th[:, a], th[:, b], c=cd, cmap=SEQ, s=46, edgecolors="white",
                        linewidths=1.2, zorder=3)
        for k, v in ((a, ax.axvline), (b, ax.axhline)):
            name = ("cx", "cy", "r")[k]
            v(pr[name]["loc"] * 1e3, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_xlabel(lab[a])
        ax.set_ylabel(lab[b])
    fig.colorbar(sc, ax=axes, pad=0.01).set_label("C_D (1)")
    desc = ", ".join(f"{k} ~ N({pr[k]['loc']}, {pr[k]['scale']}²) m" for k in ("cx", "cy", "r"))
    fig.suptitle(f"{len(ids)} scrambled Sobol realisations (seed {s['sobol_seed']}), prior "
                 f"truncated at 4σ: {desc}; dotted lines = nominal", fontsize=10, x=0.01,
                 ha="left")
    return save(fig, "uq_sobol")


if __name__ == "__main__":
    print(main())
