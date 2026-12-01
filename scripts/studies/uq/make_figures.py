"""2D figures of the N = 256 UQ study -> ``docs/assets/img/study_uq_*.png``.

    uv run python scripts/studies/uq/make_figures.py

Data: ``docs/assets/data/study_uq_summary.json`` (``analyse.py``) and
``docs/assets/data/study_uq_level1.json`` (``run_study.py level1``). Palette and style
from ``scripts/figures/_common.py``. Every figure names its source in a footer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

import numpy as np  # noqa: E402
from _common import (  # noqa: E402
    AQUA,
    BLUE,
    GREY,
    GRID,
    INK,
    INK2,
    ORANGE,
    SEQ,
    plt,
    style,
)

DATA = ROOT / "docs" / "assets" / "data"
OUT = ROOT / "docs" / "assets" / "img"
SUMMARY = DATA / "study_uq_summary.json"
LEVEL1 = DATA / "study_uq_level1.json"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _foot(fig, text: str) -> None:
    fig.text(0.01, 0.005, f"data: {text}", fontsize=7, color=INK2, ha="left", va="bottom")


def _save(fig, name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"study_uq_{name}.png"
    fig.savefig(p, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return p.relative_to(ROOT).as_posix()


def fig_convergence(s: dict) -> str:
    conv = s["convergence"]
    n = np.array([c["n"] for c in conv])
    fo, so = s["first_order"], s["second_order"]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7), layout="constrained")
    for ax, key, ref, lab in ((axs[0], "mean", fo["mean"], "first order J(θ̄)"),
                              (axs[1], "std", fo["std"], "first order")):
        v = np.array([c[key] for c in conv])
        ci = np.array([c[f"{key}_ci95"] for c in conv])
        ax.fill_between(n, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.18, lw=0,
                        label="MC 95 % bootstrap CI")
        ax.plot(n, v, "o-", color=BLUE, lw=1.8, ms=5, label="MC (Sobol prefix)")
        ax.axhline(ref, color=ORANGE, lw=1.6, ls="-", label=lab)
        if key == "mean":
            ax.axhline(so["mean"], color=AQUA, lw=1.6, ls="--", label="second order")
        else:
            ax.axhline(so["std_truncnorm_m4"], color=AQUA, lw=1.6, ls="--",
                       label="second order")
        ax.set_xscale("log", base=2)
        ax.set_xticks(n, [str(k) for k in n])
        ax.set_xlabel("N (scrambled-Sobol prefix)")
        ax.set_title(f"C_D {key}")
        ax.grid(axis="y", color=GRID)
        ax.legend(fontsize=7.5, loc="best")
    ax = axs[2]
    wm = np.array([c["mean_ci95_width"] for c in conv])
    ws = np.array([c["std_ci95_width"] for c in conv])
    ax.loglog(n, wm, "o-", color=BLUE, lw=1.8, ms=5, label="mean CI width")
    ax.loglog(n, ws, "s-", color=ORANGE, lw=1.8, ms=5, label="std CI width")
    for w, c in ((wm, BLUE), (ws, ORANGE)):
        ax.loglog(n, w[0] * np.sqrt(n[0] / n), ":", color=c, lw=1.2)
    ax.plot([], [], ":", color=GREY, label="∝ N^-1/2 from N = 16")
    ax.set_xticks(n, [str(k) for k in n])
    ax.minorticks_off()
    ax.set_xlabel("N (scrambled-Sobol prefix)")
    ax.set_title("95 % CI width")
    ax.grid(color=GRID)
    ax.legend(fontsize=7.5)
    _foot(fig, "docs/assets/data/study_uq_summary.json (convergence, first_order, "
               "second_order); percentile bootstrap B = 2000, seed 0")
    return _save(fig, "convergence")


def fig_histogram(s: dict, cd: np.ndarray) -> str:
    mc, fo, so = s["mc"], s["first_order"], s["second_order"]
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    counts, _, _ = ax.hist(cd, bins=24, color="#9dc8f7", edgecolor="white", lw=1.5,
                           zorder=2, label=f"MC samples (N = {cd.size})")
    top = counts.max()
    rows = ((1.15, BLUE, mc["mean"], mc["std"], "Monte Carlo"),
            (1.29, ORANGE, fo["mean"], fo["std"], "First order"),
            (1.43, AQUA, so["mean"], so["std_truncnorm_m4"], "Second order"))
    for y, c, m, sd, name in rows:
        ax.vlines(m, 0, top * y, color=c, lw=1.6, zorder=3)
        ax.errorbar([m], [top * y], xerr=[[sd], [sd]], fmt="o", color=c, ms=7, elinewidth=2,
                    capsize=5, capthick=2, zorder=4,
                    label=f"{name}: mean {m:.4f} ± std {sd:.4f}")
    ax.set_ylim(0, top * 1.95)
    ax.set_xlabel("C_D (Route A, level 1)")
    ax.set_ylabel("count")
    ax.set_title("C_D under shape uncertainty, N = 256")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.legend(loc="upper left", fontsize=8)
    _foot(fig, "docs/assets/data/study_uq_level1.json (samples), study_uq_summary.json")
    return _save(fig, "histogram")


def fig_variance(s: dict) -> str:
    fo, so = s["first_order"], s["second_order"]
    names = list(fo["var_contributions"])
    lin = np.array([fo["var_contributions"][k] for k in names])
    quad = np.array([so["var_quadratic_truncnorm_m4"][k] for k in names])
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    y = np.arange(len(names))
    ax.barh(y - 0.18, lin, height=0.34, color=BLUE, zorder=2,
            label="linear g_i² var_i (first order)")
    ax.barh(y + 0.18, np.maximum(quad, 1e-30), height=0.34, color=ORANGE, zorder=2,
            label="quadratic ¼ H_ii² (m4_i − var_i²)")
    ax.set_xscale("log")
    lo = min(lin.min(), quad[quad > 0].min() if np.any(quad > 0) else lin.min())
    ax.set_xlim(lo / 5, lin.max() * 60)
    for i in range(len(names)):
        ax.text(lin[i] * 1.4, i - 0.18,
                f"{lin[i]:.3g} ({100 * fo['var_fractions'][names[i]]:.3g} % of first order)",
                va="center", fontsize=7.5, color=INK)
        ax.text(max(quad[i], 1e-30) * 1.4, i + 0.18, f"{quad[i]:.3g}", va="center",
                fontsize=7.5, color=INK)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("variance contribution to C_D (log scale)")
    ax.set_title(f"Variance contributions; first-order var {fo['var']:.4g}, MC var "
                 f"{s['mc']['std'] ** 2:.4g} (N = 256)")
    ax.legend(fontsize=7.5, loc="lower right")
    _foot(fig, "docs/assets/data/study_uq_summary.json (first_order, second_order), from "
               "study_uq_fd.json")
    return _save(fig, "variance")


def fig_scatter(s: dict, l1: dict) -> str:
    ids = sorted(l1["samples"])
    th = np.array([l1["samples"][i]["theta"] for i in ids])
    cd = np.array([l1["samples"][i]["C_D"] for i in ids])
    fo = s["first_order"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    sc = ax.scatter(th[:, 2] * 1e3, cd, c=th[:, 0] * 1e3, cmap=SEQ, s=22,
                    edgecolor=INK2, linewidth=0.3, zorder=3)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("cx [mm]")
    r = np.linspace(th[:, 2].min(), th[:, 2].max(), 50)
    ax.plot(r * 1e3, fo["mean"] + fo["grad"]["r"] * (r - 0.05), color=ORANGE, lw=1.6,
            label=f"first-order slope ∂C_D/∂r = {fo['grad']['r']:.4g} /m through J(θ̄)")
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("C_D (Route A, level 1)")
    ax.set_title(f"C_D against r, coloured by cx (N = 256); corr(C_D, r) = "
                 f"{s['corr_cd_theta']['r']:.4f}, corr(C_D, cx) = "
                 f"{s['corr_cd_theta']['cx']:.3f}", fontsize=9)
    ax.grid(color=GRID, zorder=0)
    ax.legend(fontsize=8, loc="upper left")
    _foot(fig, "docs/assets/data/study_uq_level1.json, study_uq_summary.json")
    return _save(fig, "scatter_r")


def fig_level2(s: dict) -> str | None:
    c = s.get("level2_check")
    if c is None:
        return None
    ids = c["ids"]
    a = np.array([c["samples"][i]["level1"] for i in ids])
    b = np.array([c["samples"][i]["level2"] for i in ids])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained",
                            gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    x = np.arange(len(ids))
    ax.vlines(x, b, a, color=GREY, lw=1.2, zorder=2)
    ax.plot(x, a, "o", color=BLUE, ms=6, zorder=3,
            label=f"level 1 ({c['n_cells']['level1']} cells)")
    ax.plot(x, b, "s", color=ORANGE, ms=6, zorder=3,
            label=f"level 2 ({c['n_cells']['level2']} cells)")
    ax.set_xticks(x, ids, rotation=60, fontsize=7)
    ax.set_xlabel("Sobol sample id")
    ax.set_ylabel("C_D")
    d = c["paired_diff_l2_minus_l1"]
    ax.set_title(f"Same {len(ids)} shapes at two levels; paired L2 − L1 = {d['mean']:.5f} "
                 f"[{d['mean_ci95'][0]:.5f}, {d['mean_ci95'][1]:.5f}], std {d['std']:.5f}",
                 fontsize=9)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.legend(fontsize=8)
    ax = axs[1]
    for k, (lev, col) in enumerate((("level1", BLUE), ("level2", ORANGE))):
        m = c[lev]
        ax.errorbar([k], [m["mean"]], yerr=[[m["mean"] - m["mean_ci95"][0]],
                                            [m["mean_ci95"][1] - m["mean"]]],
                    fmt="o", color=col, ms=7, capsize=5, elinewidth=2,
                    label=f"{lev}: mean {m['mean']:.4f}, std {m['std']:.4f}")
    ax.set_xticks([0, 1], ["level 1", "level 2"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("subset mean C_D (95 % CI)")
    ax.set_title(f"|Δmean| {c['abs_mean_bias']:.4f} = "
                 f"{c['abs_mean_bias_over_mc256_mean_ci_width']:.2f}× the N = 256 mean-CI "
                 f"width\n|Δstd| {c['abs_std_bias']:.5f} = "
                 f"{c['abs_std_bias_over_mc256_std_ci_width']:.2f}× the std-CI width",
                 fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.legend(fontsize=7.5, loc="lower center")
    _foot(fig, "docs/assets/data/study_uq_summary.json (level2_check), from "
               "study_uq_level1.json and study_uq_level2.json")
    return _save(fig, "level2")


def main() -> int:
    style()
    s, l1 = _load(SUMMARY), _load(LEVEL1)
    cd = np.array([l1["samples"][i]["C_D"] for i in sorted(l1["samples"])])
    out = [fig_convergence(s), fig_histogram(s, cd), fig_variance(s), fig_scatter(s, l1),
           fig_level2(s)]
    for p in out:
        if p:
            print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
