"""First-order variance contributions of C_D per shape parameter.

Output: docs/assets/figures/uq_variance.{png,svg}. Data: ``runs/uq/summary.json``
(``first_order.var_contributions``, ``var_fractions``, ``grad``).
"""

from __future__ import annotations

from _common import BLUE, GRID, INK, INK2, RUNS, load_json, save, style

SRC = RUNS / "uq" / "summary.json"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    fo = load_json(SRC)["first_order"]
    names = list(fo["var_contributions"])
    vc = [fo["var_contributions"][k] for k in names]
    fr = [fo["var_fractions"][k] for k in names]
    gr = [fo["grad"][k] for k in names]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    y = range(len(names))
    ax.barh(y, vc, color=BLUE, height=0.55, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(min(vc) / 3, max(vc) * 40)
    for i, (v, f, g) in enumerate(zip(vc, fr, gr, strict=True)):
        ax.text(v * 1.3, i, f"{v:.3g}  ({100 * f:.4g} %),  ∂C_D/∂{names[i]} = {g:.4g} /m",
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("variance contribution to C_D (1, log scale)")
    ax.set_title(f"First-order variance contributions; total var {fo['var']:.4g}, "
                 f"std {fo['std']:.4f}", color=INK)
    ax.tick_params(axis="y", colors=INK2)
    return save(fig, "uq_variance")


if __name__ == "__main__":
    print(main())
