"""Figures that need only the geomcap API (no solver output): three computed from real runs.

    uv run python scripts/docs/make_docs_figures.py

Writes docs/assets/figures/{tutorial_mask_convergence,tutorial_gradient_check,
tutorial_qmc_vs_mc}.{png,svg} and the numbers behind them to
docs/assets/data/tutorial_figures.json. Every plotted value is computed here from
``geomcap`` calls with fixed seeds; nothing is read from a file or typed in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from _common import BLUE, GREY, GRID, INK2, ORANGE, ROOT, save, style  # noqa: E402

DATA = ROOT / "docs" / "assets" / "data" / "tutorial_figures.json"


def mask_convergence() -> tuple[list[str], dict]:
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    import geomcap  # noqa: F401  (enables float64)
    from geomcap.bridges import cfdlab
    from geomcap.diff.indicator import default_eps
    from geomcap.shapes import CylinderChannel

    geo = CylinderChannel()
    exact = np.pi * float(geo.theta[2]) ** 2
    ns = [20, 41, 82, 164, 328]
    hs, errs = [], []
    for n in ns:
        h = 0.41 / n
        nx = int(round(2.2 / h))
        x = (jnp.arange(nx) + 0.5) * h
        y = (jnp.arange(n) + 0.5) * h
        g = jnp.stack(jnp.meshgrid(x, y, indexing="xy"), axis=-1)
        a = float(jnp.sum(cfdlab.mask(g, geo.theta, default_eps(h))) * h * h)
        hs.append(h)
        errs.append(abs(a - exact))
    hs, errs = np.array(hs), np.array(errs)
    orders = np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])

    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.grid(color=GRID)
    ax.loglog(hs * 1e3, errs, "o-", color=BLUE, ms=7, mec="white", mew=1.5, lw=2,
              label="mask area error")
    ref = errs[0] * (hs / hs[0]) ** 2
    ax.loglog(hs * 1e3, ref, "--", color=GREY, lw=1.5, label="slope 2")
    ax.set_xlabel("grid spacing h (mm)")
    ax.set_ylabel("|area - pi r^2| (m^2)")
    ax.set_title(f"Mask area error, cylinder r = 0.05 m, eps = 1.5 h; orders "
                 f"{', '.join(f'{o:.2f}' for o in orders)}", fontsize=9.5)
    ax.legend()
    out = save(fig, "tutorial_mask_convergence")
    return out, {"h": hs.tolist(), "abs_error_m2": errs.tolist(),
                 "observed_orders": orders.tolist(), "exact_area_m2": exact}


def gradient_check() -> tuple[list[str], dict]:
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    import geomcap  # noqa: F401
    from geomcap.bridges import cfdlab
    from geomcap.shapes import CylinderChannel

    geo = CylinderChannel()
    target = 2 * np.pi * float(geo.theta[2])
    ns = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    errs = []
    for n in ns:
        sg = cfdlab.shape_gradient(jnp.ones(n), n, geo.theta)
        errs.append(abs(float(sg[2]) - target))
    errs = np.array(errs)
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.grid(color=GRID)
    ax.loglog(ns, errs, "o-", color=ORANGE, ms=7, mec="white", mew=1.5, lw=2,
              label="boundary integral, g = 1")
    ax.loglog(ns, errs[0] * (np.array(ns) / ns[0]) ** -2.0, "--", color=GREY, lw=1.5,
              label="slope -2")
    ax.set_xlabel("boundary points n")
    ax.set_ylabel("|dA/dr from shape_gradient - 2 pi r|  (m)")
    ax.set_title("Chord-polygon error of the boundary-integral gradient", fontsize=9.5)
    ax.legend()
    out = save(fig, "tutorial_gradient_check")
    return out, {"n": ns, "abs_error_m": errs.tolist(), "target_2_pi_r": target}


def qmc_vs_mc() -> tuple[list[str], dict]:
    import matplotlib.pyplot as plt
    from scipy import integrate, stats

    import geomcap  # noqa: F401
    from geomcap.shapes import CylinderChannel
    from geomcap.uq import priors, sampling

    geo = CylinderChannel()
    prior = priors.default_cylinder_prior(geo.space)
    # Output J(theta) = pi r^2, whose exact prior mean follows from the truncated normal
    # on r: integrate against the density rather than sampling it.
    m = prior.marginals[2]
    dist = m._dist()
    exact, _ = integrate.quad(lambda r: np.pi * r * r * dist.pdf(r), *m.support(),
                              epsabs=1e-16, epsrel=1e-13)
    ms = [4, 5, 6, 7, 8, 9, 10]
    n_rep = 20
    sobol_err, mc_err = [], []
    for k in ms:
        n = 2**k
        es, em = [], []
        for rep in range(n_rep):
            th = sampling.sobol_thetas(prior, n, seed=1000 + rep)
            es.append(abs(np.mean(np.pi * th[:, 2] ** 2) - exact))
            rng = np.random.default_rng(2000 + rep)
            u = rng.random((n, geo.space.dim))
            em.append(abs(np.mean(np.pi * prior.ppf(u)[:, 2] ** 2) - exact))
        sobol_err.append(float(np.sqrt(np.mean(np.square(es)))))
        mc_err.append(float(np.sqrt(np.mean(np.square(em)))))
    ns = [2**k for k in ms]
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.grid(color=GRID)
    ax.loglog(ns, mc_err, "o-", color=GREY, ms=7, mec="white", mew=1.5, lw=2,
              label="independent uniform samples")
    ax.loglog(ns, sobol_err, "o-", color=BLUE, ms=7, mec="white", mew=1.5, lw=2,
              label="scrambled Sobol")
    ax.set_xlabel("samples N")
    ax.set_ylabel(f"RMS error of the mean of pi r^2 over {n_rep} seeds (m^2)")
    ax.set_title("Quasi-Monte Carlo against plain Monte Carlo, default cylinder prior",
                 fontsize=9.5)
    ax.legend()
    ax.tick_params(colors=INK2)
    _ = stats
    out = save(fig, "tutorial_qmc_vs_mc")
    return out, {"N": ns, "rms_error_sobol": sobol_err, "rms_error_mc": mc_err,
                 "exact_mean": exact, "n_replicates": n_rep}


def main() -> int:
    record = {}
    for fn in (mask_convergence, gradient_check, qmc_vs_mc):
        outs, data = fn()
        record[fn.__name__] = {"outputs": outs, "data": data}
        print(fn.__name__, "->", ", ".join(outs))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w", encoding="utf8", newline="\n") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
