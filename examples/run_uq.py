"""64-sample shape-UQ study of C_D for ``CylinderChannel`` plus the first-order comparison.

    uv run python examples/run_uq.py [--workers 4] [--reuse]

Default (runs everything through L5's API, writing under ``runs/uq/``):

1. ``sampling.default_study()``: 4-sigma truncated normal prior, scrambled Sobol
   (seed ``SOBOL_SEED``), 64 realisations.
2. ``sampling.materialise_all``: STEP, STL, Gmsh tet mesh and Route A case per
   realisation (``runs/uq/<id>/``); any failure aborts.
3. ``sampling.solve_all``: 64 Route A middle-level solves; any unconverged solve aborts.
4. ``moments.mc_moments`` (percentile bootstrap, B = 2000, seed 0) and
   ``moments.first_order`` with ``sampling.SolverObjective`` (7 solves under
   ``runs/uq/fd/``, steps ``sampling.FD_STEPS``).
5. ``runs/uq/summary.json`` (same schema as L5's gate-3 summary, plus a comparison with
   the gate's own summary ``runs/test/l5/solve/summary.json``, or the legacy copy
   ``runs/uq/summary_l5_gate.json``, when one exists) and ``runs/uq/cd_histogram.png``.

The L5 gate tests never write ``runs/uq/`` (they use ``runs/test/l5/``). ``--workers`` is
clamped to ``geomcap.parallel.max_workers()`` (``GEOMCAP_MAX_WORKERS``, default 4).

``--reuse`` skips steps 2-3 and the 7 FD solves and reads the converged results already on
disk (``runs/uq/<id>/solve.json``, ``runs/uq/fd/<theta_key>/solve.json``). Each one is
checked against the study: status ok, converged, and its case theta equal to the Sobol theta
(or FD point) to 1e-12 m. Anything missing or mismatched aborts; nothing is filled in.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

THETA_ATOL = 1e-12  # m; reused results must belong to exactly this study


class StudyError(RuntimeError):
    pass


def _load_solve(path: Path, theta_expected: np.ndarray) -> dict:
    if not path.is_file():
        raise StudyError(f"--reuse: missing {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    res = rec.get("result") or {}
    if rec.get("status") != "ok" or not res.get("converged"):
        raise StudyError(f"--reuse: {path} is not a converged solve (status {rec.get('status')})")
    th = np.asarray(res.get("theta", []), dtype=np.float64)
    if th.shape != theta_expected.shape or not np.allclose(th, theta_expected, rtol=0,
                                                           atol=THETA_ATOL):
        raise StudyError(f"--reuse: theta in {path} = {th.tolist()} does not match the study "
                         f"theta {theta_expected.tolist()}")
    if int(res.get("level", -1)) != 1 or res.get("route") != "A":
        raise StudyError(f"--reuse: {path} is not Route A level 1")
    return rec


class _Cached:
    """``theta -> C_D`` from FD solves already on disk (``--reuse``)."""

    def __init__(self, geometry, root: Path):
        self.geometry, self.root, self.sources = geometry, root, []

    def __call__(self, theta) -> float:
        from geomcap.core.types import theta_key

        g = self.geometry.with_theta(np.asarray(theta, dtype=np.float64))
        path = self.root / theta_key(g.theta, *g._key_extra()) / "solve.json"
        rec = _load_solve(path, np.asarray(g.theta, dtype=np.float64))
        self.sources.append(str(path))
        return float(rec["C_D"])


def _compare_with_l5(summary: dict, l5_path: Path) -> dict | None:
    if not l5_path.is_file():
        return None
    l5 = json.loads(l5_path.read_text(encoding="utf-8"))
    ids = sorted(set(l5["C_D_samples"]) & set(summary["C_D_samples"]))
    d = np.array([summary["C_D_samples"][i] - l5["C_D_samples"][i] for i in ids])
    out = {"l5_summary": str(l5_path), "n_common_samples": len(ids),
           "per_sample_C_D_max_abs_diff": float(np.abs(d).max()) if ids else None,
           "per_sample_C_D_n_identical": int(np.sum(d == 0)) if ids else 0}
    for sec, keys in (("mc", ("mean", "std")), ("first_order", ("mean", "std"))):
        for k in keys:
            a, b = summary[sec][k], l5[sec][k]
            out[f"{sec}_{k}"] = {"this_run": a, "l5_gate": b, "abs_diff": abs(a - b)}
    return out


def plot_histogram(cd: np.ndarray, mc: dict, fo: dict, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    c_mc, c_fo, c_bar = "#1b64be", "#f47230", "#9dc8f7"  # reference palette (dataviz)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    counts, edges, _ = ax.hist(cd, bins=14, color=c_bar, edgecolor="white", linewidth=2,
                               label=f"MC samples (n = {cd.size})", zorder=2)
    top = counts.max()
    for y, c, est, name in ((top * 1.18, c_mc, mc, "Monte Carlo"),
                            (top * 1.32, c_fo, fo, "First order")):
        m, s = est["mean"], est["std"]
        ax.vlines(m, 0, y, color=c, linewidth=2, zorder=3)
        ax.errorbar([m], [y], xerr=[[s], [s]], fmt="o", color=c, markersize=8,
                    elinewidth=2, capsize=5, capthick=2, zorder=4,
                    label=f"{name}: mean {m:.4f} ± std {s:.4f}")
    ax.set_ylim(0, top * 1.85)
    ax.set_xlabel("C_D (Route A, level 1)", color=ink)
    ax.set_ylabel("count", color=ink)
    ax.set_title("C_D under shape uncertainty: MC vs first-order", color=ink, loc="left")
    ax.grid(axis="y", color=grid, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(ink2)
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4, help="process workers (<= 4)")
    ap.add_argument("--reuse", action="store_true",
                    help="read converged solves already on disk instead of re-running")
    args = ap.parse_args(argv)

    from geomcap import parallel
    from geomcap.shapes import CylinderChannel
    from geomcap.uq import moments, sampling

    t_start = time.perf_counter()
    prior, thetas, gs = sampling.default_study()
    root = sampling.uq_root()
    ids = [f"{i:04d}" for i in range(len(gs))]
    names = list(prior.space.names)
    steps = np.array([sampling.FD_STEPS[n] for n in names])
    timings: dict = {}

    if args.reuse:
        recs = [_load_solve(root / i / "solve.json", np.asarray(t, dtype=np.float64))
                for i, t in zip(ids, thetas, strict=True)]
        solves = [{"id": i, "C_D": r["C_D"], "C_L": r.get("C_L")}
                  for i, r in zip(ids, recs, strict=True)]
        objective = _Cached(CylinderChannel(), root / "fd")
        fo = moments.first_order(objective, prior.mean(), prior.cov(), steps, names=names)
        mode = {"mode": "reuse", "fd_sources": objective.sources}
    else:
        from geomcap.discretize.openfoam import get_runner

        if get_runner() is None:
            from geomcap.discretize.foam_runner import DEFAULT_IMAGE

            raise SystemExit("no OpenFOAM runner: start Docker Desktop with image "
                             f"{DEFAULT_IMAGE}, or use --reuse")
        t0 = time.perf_counter()
        mats = sampling.materialise_all(gs, root, ids=ids, workers=args.workers,
                                        h=sampling.UQ_MESH_H, level=sampling.UQ_LEVEL,
                                        steps=sampling.DEFAULT_STEPS)
        timings["materialise_s"] = time.perf_counter() - t0
        bad = [m["id"] for m in mats if m["status"] != "ok"]
        if bad:
            raise StudyError(f"{len(bad)} realisations failed to materialise: {bad} "
                             f"(see {root / 'materialise_failures.json'})")
        t0 = time.perf_counter()
        solves = sampling.solve_all(root, ids, workers=args.workers)
        timings["solve_all_s"] = time.perf_counter() - t0
        bad = [r["id"] for r in solves if r["status"] != "ok"]
        if bad:
            raise StudyError(f"{len(bad)} solves failed: {bad} "
                             f"(see {root / 'solve_failures.json'})")
        objective = sampling.SolverObjective(CylinderChannel(), root / "fd",
                                             level=sampling.UQ_LEVEL)
        t0 = time.perf_counter()
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, parallel.max_workers()),
                                 mp_context=ctx) as pool:
            fo = moments.first_order(objective, prior.mean(), prior.cov(), steps,
                                     map_fn=pool.map, names=names)
        timings["first_order_s"] = time.perf_counter() - t0
        mode = {"mode": "run"}

    cd = np.array([float(r["C_D"]) for r in solves])
    mc = moments.mc_moments(cd, n_boot=2000, ci=0.95, seed=0)
    fo_j = moments.to_jsonable(fo)
    lo, hi = mc["std_ci"]
    rel = abs(fo["std"] - mc["std"]) / mc["std"]
    summary = {
        "quantity": f"C_D (Route A, level {sampling.UQ_LEVEL}, CylinderChannel)",
        "n_samples": int(cd.size), "sobol_seed": sampling.SOBOL_SEED,
        "prior": prior.describe(),
        "mc": {"mean": mc["mean"], "mean_ci95": mc["mean_ci"], "std": mc["std"],
               "std_ci95": mc["std_ci"], "bootstrap": {"method": mc["method"],
                                                       "n_boot": mc["n_boot"],
                                                       "seed": mc["seed"], "ddof": mc["ddof"]}},
        "first_order": {"mean": fo["mean"], "std": fo["std"], "var": fo["var"],
                        "grad": dict(zip(names, fo_j["grad"], strict=True)),
                        "var_contributions": dict(zip(names, fo_j["var_contributions"],
                                                      strict=True)),
                        "var_fractions": dict(zip(names, fo_j["var_fractions"], strict=True)),
                        "fd_steps": dict(zip(names, steps.tolist(), strict=True)),
                        "mean_second_order_diagnostic": fo["mean_second_order"],
                        "n_solves": fo["n_evaluations"], "evaluations": fo_j["evaluations"]},
        "comparison": {"fo_std_inside_mc_std_ci95": bool(lo <= fo["std"] <= hi),
                       "rel_diff_fo_vs_mc_std": rel,
                       "fo_mean_inside_mc_mean_ci95": bool(
                           mc["mean_ci"][0] <= fo["mean"] <= mc["mean_ci"][1])},
        "C_D_samples": {r["id"]: float(r["C_D"]) for r in solves},
        "C_L_samples": {r["id"]: r.get("C_L") for r in solves},
        "run": {**mode, "workers": args.workers, "timings_s": timings,
                "wall_time_s": time.perf_counter() - t_start,
                "script": "examples/run_uq.py"},
        "sources": {"solve_summary": str(root / "solve_summary.json"),
                    "materialise_summary": str(root / "materialise_summary.json")},
    }
    from geomcap.core import runs_dir

    gate_summary = runs_dir() / "test" / "l5" / "solve" / "summary.json"
    if not gate_summary.is_file():
        gate_summary = root / "summary_l5_gate.json"
    cmp = _compare_with_l5(summary, gate_summary)
    if cmp is not None:
        summary["comparison_with_l5_gate"] = cmp
    png = plot_histogram(cd, mc, fo, root / "cd_histogram.png")
    summary["histogram_png"] = str(png)
    sampling._write_json(root / "summary.json", summary)
    print(json.dumps({"mc_mean": mc["mean"], "mc_std": mc["std"], "mc_std_ci95": mc["std_ci"],
                      "fo_mean": fo["mean"], "fo_std": fo["std"], "rel_diff_std": rel,
                      "vs_l5": cmp and {k: v for k, v in cmp.items()
                                        if k.startswith("per_sample")}}, indent=1))
    print(f"[uq] wrote {root / 'summary.json'} and {png}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StudyError as exc:
        print(f"[uq] FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
