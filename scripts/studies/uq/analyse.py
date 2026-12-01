"""Moments, convergence, second-order and level-2 comparison for the N = 256 UQ study.

    uv run python scripts/studies/uq/analyse.py

Reads only the committed stage records ``docs/assets/data/study_uq_{level1,fd,level2}.json``
written by ``run_study.py`` (``level2`` is optional) and writes
``docs/assets/data/study_uq_summary.json``. No solver runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs" / "assets" / "data"
PREFIXES = (16, 32, 64, 128, 256)
BOOT = dict(n_boot=2000, ci=0.95, seed=0)


def load(name: str) -> dict | None:
    p = DATA / f"study_uq_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _mc(x) -> dict:
    from geomcap.uq import moments

    m = moments.mc_moments(np.asarray(x, dtype=np.float64), **BOOT)
    return {"n": m["n"], "mean": m["mean"], "mean_ci95": list(m["mean_ci"]),
            "mean_ci95_width": m["mean_ci"][1] - m["mean_ci"][0],
            "std": m["std"], "std_ci95": list(m["std_ci"]),
            "std_ci95_width": m["std_ci"][1] - m["std_ci"][0]}


def first_and_second_order(fd: dict) -> dict:
    from geomcap.shapes import CylinderChannel
    from geomcap.uq import moments, priors

    prior = priors.default_cylinder_prior(CylinderChannel().space)
    names = fd["names"]
    steps = np.array([fd["fd_steps"][k] for k in names])
    table = {tuple(np.round(p["theta"], 15)): p["C_D"] for p in fd["points"]}

    def J(t):  # the FD solves of this run, looked up by theta
        return table[tuple(np.round(np.asarray(t, dtype=np.float64), 15))]

    S = prior.cov()
    fo = moments.first_order(J, prior.mean(), S, steps, names=names)
    m4 = np.array([float(m._dist().expect(lambda y, mu=m.loc: (y - mu) ** 4))
                   for m in prior.marginals])
    so_g = moments.second_order(fo, S)
    so_t = moments.second_order(fo, S, central_moment4=m4)
    j = moments.to_jsonable
    d = dict
    return {
        "first_order": {"mean": fo["mean"], "std": fo["std"], "var": fo["var"],
                        "grad": d(zip(names, j(fo["grad"]), strict=True)),
                        "var_contributions": d(zip(names, j(fo["var_contributions"]),
                                                   strict=True)),
                        "var_fractions": d(zip(names, j(fo["var_fractions"]), strict=True)),
                        "second_diff": d(zip(names, j(fo["second_diff"]), strict=True)),
                        "mean_second_order_diagnostic": fo["mean_second_order"],
                        "fd_steps": d(zip(names, steps.tolist(), strict=True))},
        "second_order": {
            "method": "moments.second_order: diagonal Hessian from the same 7 central-"
                      "difference solves; mean = J0 + 0.5 sum H_ii var_i; var = sum g_i^2 "
                      "var_i + 0.25 sum H_ii^2 (m4_i - var_i^2); mixed H_ij not estimated",
            "mean": so_t["mean"], "mean_shift": so_t["mean_shift"],
            "mean_shift_contributions": d(zip(names, j(so_t["mean_shift_contributions"]),
                                              strict=True)),
            "std_truncnorm_m4": so_t["std"], "std_gaussian_m4": so_g["std"],
            "var_quadratic_truncnorm_m4": d(zip(names, j(so_t["var_quadratic"]),
                                                strict=True)),
            "central_moment4": d(zip(names, m4.tolist(), strict=True)),
        },
    }


def level2_compare(l1: dict, l2: dict, mc256: dict) -> dict:
    ids = sorted(l2["samples"])
    a = np.array([l1["samples"][i]["C_D"] for i in ids])
    b = np.array([l2["samples"][i]["C_D"] for i in ids])
    for i in ids:  # same theta at both levels
        assert np.allclose(l1["samples"][i]["theta"], l2["samples"][i]["theta"], rtol=0,
                           atol=1e-12)
    m1, m2, dd = _mc(a), _mc(b), _mc(b - a)
    dmean = m2["mean"] - m1["mean"]
    dstd = m2["std"] - m1["std"]
    return {
        "ids": ids, "n": len(ids),
        "level1": m1, "level2": m2, "paired_diff_l2_minus_l1": dd,
        "n_cells": {"level1": l1["samples"][ids[0]]["n_cells"],
                    "level2": l2["samples"][ids[0]]["n_cells"]},
        "mean_bias_l1_minus_l2": -dmean, "abs_mean_bias": abs(dmean),
        "std_bias_l1_minus_l2": -dstd, "abs_std_bias": abs(dstd),
        "std_ratio_l2_over_l1": m2["std"] / m1["std"],
        "corr_l1_l2": float(np.corrcoef(a, b)[0, 1]),
        "abs_mean_bias_over_mc256_mean_ci_width": abs(dmean) / mc256["mean_ci95_width"],
        "abs_std_bias_over_mc256_std_ci_width": abs(dstd) / mc256["std_ci95_width"],
        "samples": {i: {"level1": float(x), "level2": float(y)}
                    for i, x, y in zip(ids, a, b, strict=True)},
    }


def main() -> int:
    l1, fd, l2 = load("level1"), load("fd"), load("level2")
    if l1 is None or fd is None:
        raise SystemExit("need study_uq_level1.json and study_uq_fd.json")
    ids = sorted(l1["samples"])
    cd = np.array([l1["samples"][i]["C_D"] for i in ids])
    names = l1["names"]
    theta = np.array([l1["samples"][i]["theta"] for i in ids])
    orders = first_and_second_order(fd)
    fo, so = orders["first_order"], orders["second_order"]
    conv = []
    for n in PREFIXES:
        m = _mc(cd[:n])
        m["fo_std_inside_std_ci95"] = bool(m["std_ci95"][0] <= fo["std"] <= m["std_ci95"][1])
        m["fo_mean_inside_mean_ci95"] = bool(
            m["mean_ci95"][0] <= fo["mean"] <= m["mean_ci95"][1])
        m["so_mean_inside_mean_ci95"] = bool(
            m["mean_ci95"][0] <= so["mean"] <= m["mean_ci95"][1])
        conv.append(m)
    mc = conv[-1]
    # sample (Pearson) correlation of C_D with each parameter, for the scatter figure
    corr = {k: float(np.corrcoef(theta[:, j], cd)[0, 1]) for j, k in enumerate(names)}
    lo, hi = mc["mean_ci95"]
    out = {
        "quantity": l1["quantity"], "n_samples": len(ids), "sobol_seed": l1["sobol_seed"],
        "bootstrap": {"method": "percentile", **BOOT, "ddof": 1},
        "sobol_prefix64_identical_to_v010_design": l1["sobol_prefix64_identical_to_v010_design"],
        "mc": mc, "convergence": conv, **orders,
        "mean_shift": {
            "mc_mean_minus_J0": mc["mean"] - fo["mean"],
            "mc_mean_minus_J0_ci95": [lo - fo["mean"], hi - fo["mean"]],
            "second_order_shift": so["mean_shift"],
            "second_order_shift_inside_ci95": bool(lo - fo["mean"] <= so["mean_shift"]
                                                   <= hi - fo["mean"]),
        },
        "std_comparison": {
            "fo_minus_mc": fo["std"] - mc["std"],
            "rel_fo_vs_mc": (fo["std"] - mc["std"]) / mc["std"],
            "so_minus_mc": so["std_truncnorm_m4"] - mc["std"],
        },
        "corr_cd_theta": corr,
        "sources": ["docs/assets/data/study_uq_level1.json",
                    "docs/assets/data/study_uq_fd.json"]
                   + (["docs/assets/data/study_uq_level2.json"] if l2 else []),
        "script": "scripts/studies/uq/analyse.py",
    }
    if l2 is not None:
        out["level2_check"] = level2_compare(l1, l2, mc)
    p = DATA / "study_uq_summary.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"mc": {k: mc[k] for k in ("mean", "mean_ci95", "std", "std_ci95")},
                      "fo": {"mean": fo["mean"], "std": fo["std"]},
                      "so": {"mean": so["mean"], "std": so["std_truncnorm_m4"]},
                      "conv": [(c["n"], round(c["mean"], 6), round(c["std"], 6),
                                c["fo_std_inside_std_ci95"]) for c in conv]}, indent=None))
    print(f"wrote {p.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
