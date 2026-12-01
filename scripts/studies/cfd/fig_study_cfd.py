"""2D figures of the CFD accuracy study (matplotlib Agg).

    uv run --group examples python scripts/studies/cfd/fig_study_cfd.py

Inputs (all produced by the scripts in this folder): ``runs/studies/cfd/refinement.json``,
``diagnosis.json``, ``route_b.json`` (+ the Route B case for Cp), ``slivers.json``.
Outputs: ``docs/assets/img/study_cfd_*.png``. A figure whose input is missing is skipped
and reported; nothing is drawn from invented data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "figures"))
from _common import (  # noqa: E402
    AQUA,
    BLUE,
    GREY,
    GRID,
    INK,
    INK2,
    ORANGE,
    VIOLET,
    style,
)

ROOT = HERE.parents[2]
STUDY = ROOT / "runs" / "studies" / "cfd"
OUT = ROOT / "docs" / "assets" / "img"
REF_CD, REF_BAND = 5.5795, (5.57, 5.59)


def _load(name: str):
    p = STUDY / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _save(fig, name: str) -> str:
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"study_cfd_{name}.png"
    fig.savefig(p, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return p.relative_to(ROOT).as_posix()


def fig_refinement() -> str | None:
    import matplotlib.pyplot as plt

    d = _load("refinement.json")
    if d is None:
        return None
    rows = d["levels"]
    n = np.array([r["n_cells"] for r in rows], float)
    cd = np.array([r["C_D"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.axhspan(*REF_BAND, color=ORANGE, alpha=0.10, lw=0, zorder=0)
    ax.axhline(REF_CD, color=ORANGE, lw=2, zorder=1)
    ax.text(n[0] / 1.4, REF_CD, f" reference {REF_CD}\n band [{REF_BAND[0]}, {REF_BAND[1]}]",
            color=INK, fontsize=8, va="center")
    last = [t for t in d["triplets_C_D"] if t.get("richardson") is not None]
    if last:
        t = last[-1]
        ax.axhline(t["richardson"], color=AQUA, lw=1.8, ls="--", zorder=1)
        lv = "-".join(str(v) for v in t["levels"])
        ax.text(n[-1] * 1.15, t["richardson"],
                f"Richardson L{lv}\n{t['richardson']:.5f} (p = {t['p']:.2f})",
                color=INK, fontsize=8, va="center")
        ax.errorbar([n[-1]], [cd[-1]], yerr=[[t["gci_fine_abs"]], [t["gci_fine_abs"]]],
                    color=VIOLET, capsize=5, lw=1.5, zorder=2,
                    label=f"GCI fine (Fs = {t['Fs']}): ±{t['gci_fine_abs']:.4f}")
    ax.plot(n, cd, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3,
            label="Route A O-grid, default settings")
    for r, x, y in zip(rows, n, cd, strict=True):
        ax.annotate(f"L{r['level']}: {y:.5f}", (x, y), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{int(v)}" for v in n])
    ax.minorticks_off()
    ax.set_xlim(n[0] / 1.6, n[-1] * 3.5)
    ax.set_xlabel("cells (log scale)")
    ax.set_ylabel("C_D")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("DFG 2D-1 C_D under refinement (ratio 2), nominal θ")
    fig.text(0.0, -0.02, "Data: runs/studies/cfd/refinement.json. Reference: Schäfer & "
             "Turek (1996).", fontsize=7, color=INK2)
    return _save(fig, "refinement")


def fig_diagnosis() -> str | None:
    import matplotlib.pyplot as plt

    d = _load("diagnosis.json")
    if d is None:
        return None
    fam = {k: v for k, v in d["families"].items() if v is not None}
    labels = {"default": "default: bounded linearUpwind, graded",
              "lin": "div Gauss linear (central)",
              "lup": "linearUpwind, not bounded",
              "lsq": "grad leastSquares",
              "uni": "uniform cells (g_r = g_d = 1)"}
    colors = {"default": BLUE, "lin": ORANGE, "lup": GREY, "lsq": VIOLET, "uni": AQUA}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    ax = axes[0]
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.axhline(REF_CD, color=ORANGE, lw=1, ls=":", zorder=1)
    l123 = {k: v for k, v in (d.get("families_L123") or {}).items() if v is not None}
    for k, v in fam.items():
        p = v["triplet_C_D"].get("p")
        ls = ":" if k == "lup" else "-"
        lw = 3.5 if k == "default" else 1.6
        n, c = list(v["n_cells"]), list(v["C_D"])
        lab = f"{labels.get(k, k)}; p(0-2) = {p:.2f}" if p else f"{labels.get(k, k)}"
        if k in l123:
            n.append(l123[k]["n_cells"][-1])
            c.append(l123[k]["C_D"][-1])
            p3 = l123[k]["triplet_C_D"].get("p")
            lab += f", p(1-3) = {p3:.2f}" if p3 else ", levels 1-3 not monotone"
        ax.plot(n, c, ls, color=colors.get(k, INK), marker="o", ms=5, lw=lw, label=lab,
                zorder=3 if k == "lup" else 2)
    ax.set_xscale("log")
    ticks = sorted({x for v in fam.values() for x in v["n_cells"]}
                   | {v["n_cells"][-1] for v in l123.values()})
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("cells (log scale)")
    ax.set_ylabel("C_D")
    ax.set_title("(a, b) C_D families (levels 0-2; default and central to level 3)")
    ax.legend(fontsize=7, loc="best")
    ax = axes[1]
    base = fam.get("default")
    single = d["single"]
    names = [("dir_r_L1", "n_r x2"), ("dir_c_L1", "n_c x2"), ("dir_d_L1", "n_d x2"),
             ("gd1_L1", "g_d = 1"), ("tight_L1", "resid. 1e-11 (L1)"),
             ("tight_L2", "resid. 1e-11 (L2)")]
    if base is not None:
        vals, labs = [], []
        for key, lab in names:
            if key in single:
                ref = base["C_D"][2] if key.endswith("L2") else base["C_D"][1]
                vals.append(single[key]["C_D"] - ref)
                labs.append(lab)
        full = base["C_D"][2] - base["C_D"][1]
        vals.append(full)
        labs.append("all x2 (L1 -> L2)")
        y = np.arange(len(vals))
        ax.barh(y, vals, color=[BLUE] * (len(vals) - 1) + [INK2], zorder=2)
        ax.set_yticks(y, labs, fontsize=8)
        for yi, val in zip(y, vals, strict=True):
            if abs(val) < 1e-6:
                ax.text(0.0002, yi, f"|ΔC_D| = {abs(val):.0e}", va="center", fontsize=7.5,
                        color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_xlabel("ΔC_D vs default at the same level")
        ax.set_title("(a, c, d) one change at a time")
    fig.text(0.0, -0.03, "Data: runs/studies/cfd/diagnosis.json (results/*.json).",
             fontsize=7, color=INK2)
    return _save(fig, "diagnosis")


def fig_slivers() -> str | None:
    import matplotlib.pyplot as plt

    d = _load("slivers.json")
    if d is None or not d["rows"]:
        return None
    rows = {(r["shape"], r["h"], r["variant"]): r for r in d["rows"]}
    panels = [("cylinder_channel", 0.04, "CylinderChannel fluid, h = 0.04 m"),
              ("cylinder_channel", 0.01, "CylinderChannel fluid, h = 0.01 m"),
              ("naca4", 0.01, "Naca4 solid, h = 0.01 m")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained", sharey=True)
    for ax, (shape, h, title) in zip(axes, panels, strict=True):
        for var, col, fill, lab in (("default", GREY, True, "defaults"),
                                    ("netgen", ORANGE, False, "Netgen")):
            r = rows.get((shape, h, var))
            if r is None:
                continue
            e = np.maximum(np.asarray(r["hist_edges"]), 1e-7)
            c = np.asarray(r["hist_counts"], float)
            ax.stairs(c, e, color=col, lw=1.8, fill=fill, alpha=0.45 if fill else 1.0,
                      label=f"{lab}: min {r['min_sj']:.2g}, p1 {r['p01_sj']:.2f}, "
                      f"med {r['median_sj']:.2f}\n{r['n_tets']} tets")
        ax.axvline(1e-3, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("tet scaled Jacobian")
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=6.5, loc="upper left")
    axes[0].set_ylabel("tets per bin (symlog)")
    fig.suptitle("Tet scaled Jacobian before (Gmsh defaults, grey) and after "
                 "optimize_netgen=1 (orange)", fontsize=10.5, x=0.0, ha="left")
    fig.text(0.0, -0.04, "Dotted line: SJ = 1e-3. Data: runs/studies/cfd/slivers.json.",
             fontsize=7, color=INK2)
    return _save(fig, "slivers")


def fig_route_b_cp() -> str | None:
    import matplotlib.pyplot as plt

    d = _load("route_b.json")
    cp = _load("route_b_cp.json")
    if d is None or cp is None:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ax.grid(color=GRID, zorder=0)
    cols = [GREY, AQUA, BLUE]
    for i, lv in enumerate(cp["levels"]):
        ax.plot(lv["x"], lv["cp"], ".", ms=3, color=cols[i % 3],
                label=f"level {lv['level']} ({lv['n_faces']} wall faces)")
    ax.invert_yaxis()
    ax.set_xlabel("x / c")
    ax.set_ylabel("C_p = p / (½ U∞²), p = 0 at the outlet")
    ax.legend(fontsize=8)
    ax.set_title(f"NACA 2412, α = 0, Re = {d['Re']:.0f}, laminar steady")
    fig.text(0.0, -0.03, "Data: runs/studies/cfd/route_b_cp.json (wall p of the Route B "
             "cases).", fontsize=7, color=INK2)
    return _save(fig, "route_b_cp")


def main() -> None:
    style()
    for f in (fig_refinement, fig_diagnosis, fig_slivers, fig_route_b_cp):
        out = f()
        print(f"{f.__name__}: {out or 'skipped (input missing)'}")


if __name__ == "__main__":
    main()
