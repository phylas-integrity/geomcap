"""Monte Carlo moments and the first-order (delta-method) estimate (owner: L5).

FROZEN signatures:

    mc_moments(values, *, n_boot=2000, ci=0.95, seed=0) -> dict
        Keys at least "mean", "std", "mean_ci" (lo, hi), "std_ci" (lo, hi), "n".
    first_order(J, theta_bar, Sigma, steps) -> dict
        J: callable theta -> float (e.g. one solver run). Central differences with
        per-parameter ``steps`` (2 d extra evaluations). Keys at least "mean"
        (J(theta_bar)), "std", "grad", "var_contributions" (per parameter), "evaluations".

Added after v0.1.0 (not frozen): ``second_order(fo, Sigma, *, central_moment4=None)``,
diagonal-Hessian mean and variance from a ``first_order`` result (decision UQ256-004).

Bootstrap (decision L5-004): nonparametric, ``n_boot`` resamples of size n drawn with
replacement by ``numpy.random.default_rng(seed)``; the CI is the **percentile** interval
``[q_{(1-ci)/2}, q_{(1+ci)/2}]`` of the resampled statistic (numpy "linear" quantiles).
``std`` is the sample standard deviation with ``ddof=1`` both for the point estimate and
inside every resample.

First order (decision L5-005): ``mean ~ J(theta_bar)``, ``Var ~ g^T Sigma g`` with
``g_i = (J(theta_bar + h_i e_i) - J(theta_bar - h_i e_i)) / (2 h_i)``. The per-parameter
contribution is ``g_i (Sigma g)_i`` (equal to ``g_i^2 Sigma_ii`` for a diagonal Sigma);
contributions sum to the first-order variance. The same 2d+1 evaluations also give the
diagonal second differences ``H_ii``, reported as a diagnostic together with the
second-order mean ``J(theta_bar) + 0.5 sum_i H_ii Sigma_ii`` (exact for a separable
quadratic). They are not used for the first-order estimate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

BOOTSTRAP_METHOD = "percentile"


def mc_moments(values, *, n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> dict:
    """Sample mean and std (ddof=1) with nonparametric percentile-bootstrap CIs."""
    x = np.asarray(values, dtype=np.float64).ravel()
    n = x.size
    if n < 2:
        raise ValueError(f"need at least 2 values, got {n}")
    if not np.all(np.isfinite(x)):
        raise ValueError("values contain non-finite entries; failed samples must not be "
                         "passed in silently")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    n_boot = int(n_boot)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    boot_mean = xb.mean(axis=1)
    boot_std = xb.std(axis=1, ddof=1)
    qlo, qhi = (1.0 - ci) / 2.0, (1.0 + ci) / 2.0
    mean = float(x.mean())
    std = float(x.std(ddof=1))
    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "mean_ci": (float(np.quantile(boot_mean, qlo)), float(np.quantile(boot_mean, qhi))),
        "std_ci": (float(np.quantile(boot_std, qlo)), float(np.quantile(boot_std, qhi))),
        "mean_se_boot": float(boot_mean.std(ddof=1)) if n_boot > 1 else float("nan"),
        "std_se_boot": float(boot_std.std(ddof=1)) if n_boot > 1 else float("nan"),
        "ci": float(ci),
        "n_boot": n_boot,
        "seed": seed,
        "method": BOOTSTRAP_METHOD,
        "ddof": 1,
    }


def fd_points(theta_bar, steps) -> np.ndarray:
    """The 2d+1 evaluation points: ``[theta_bar, theta_bar + h_0 e_0, theta_bar - h_0 e_0,
    theta_bar + h_1 e_1, ...]``, shape ``(2d+1, d)``."""
    t0 = np.asarray(theta_bar, dtype=np.float64).ravel()
    h = np.broadcast_to(np.asarray(steps, dtype=np.float64), t0.shape).copy()
    if not np.all(h > 0):
        raise ValueError(f"steps must be > 0, got {h}")
    pts = [t0.copy()]
    for i in range(t0.size):
        e = np.zeros_like(t0)
        e[i] = h[i]
        pts += [t0 + e, t0 - e]
    return np.stack(pts)


def first_order(J: Callable, theta_bar, Sigma, steps, *,
                map_fn: Callable[[Callable, Iterable], Iterable] | None = None,
                names: Sequence[str] | None = None) -> dict:
    """First-order moments of ``J(theta)`` from 2d+1 evaluations (central differences).

    ``steps``: scalar or ``(d,)`` FD half-steps. ``map_fn(J, points)`` (keyword-only,
    default the builtin ``map``) lets the caller evaluate the 2d+1 points in parallel,
    e.g. ``ProcessPoolExecutor.map``. ``names`` labels the per-parameter outputs.
    """
    t0 = np.asarray(theta_bar, dtype=np.float64).ravel()
    d = t0.size
    S = np.asarray(Sigma, dtype=np.float64)
    if S.shape != (d, d):
        raise ValueError(f"Sigma must have shape ({d}, {d}), got {S.shape}")
    if not np.allclose(S, S.T, rtol=0.0, atol=0.0):
        raise ValueError("Sigma must be symmetric")
    h = np.broadcast_to(np.asarray(steps, dtype=np.float64), (d,)).copy()
    pts = fd_points(t0, h)
    mapper = map if map_fn is None else map_fn
    vals = np.array([float(v) for v in mapper(J, [p for p in pts])], dtype=np.float64)
    if vals.shape != (2 * d + 1,):
        raise RuntimeError(f"expected {2 * d + 1} evaluations, got {vals.shape}")
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"non-finite J evaluations: {vals.tolist()}")
    j0, jp, jm = vals[0], vals[1::2], vals[2::2]
    grad = (jp - jm) / (2.0 * h)
    hdiag = (jp - 2.0 * j0 + jm) / h**2
    Sg = S @ grad
    contrib = grad * Sg
    var = float(grad @ Sg)
    if var < 0:
        raise ValueError(f"first-order variance is negative ({var}); Sigma is not PSD")
    names = list(names) if names is not None else [f"theta{i}" for i in range(d)]
    return {
        "mean": float(j0),
        "std": float(np.sqrt(var)),
        "var": var,
        "grad": grad,
        "var_contributions": contrib,
        "var_fractions": contrib / var if var > 0 else np.zeros(d),
        "second_diff": hdiag,
        "mean_second_order": float(j0 + 0.5 * np.sum(hdiag * np.diag(S))),
        "steps": h,
        "names": names,
        "evaluations": [{"theta": p.tolist(), "J": float(v)} for p, v in zip(pts, vals,
                                                                          strict=True)],
        "n_evaluations": int(vals.size),
    }


def second_order(fo: dict, Sigma, *, central_moment4=None) -> dict:
    """Second-order (diagonal-Hessian) moments from a ``first_order`` result.

    Uses the gradient ``g`` and the diagonal second differences ``H_ii`` that
    ``first_order`` already computed from its 2d+1 evaluations (no new evaluations).
    ``Sigma`` must be diagonal (independent parameters). With ``x_i = theta_i - mean_i``
    independent and symmetric about 0, and the model
    ``J ~ J0 + sum_i g_i x_i + 0.5 sum_i H_ii x_i^2``:

    * ``mean = J0 + 0.5 sum_i H_ii Sigma_ii``; this needs no off-diagonal Hessian terms
      because ``E[x_i x_j] = 0`` for ``i != j``;
    * ``var = sum_i g_i^2 Sigma_ii + 0.25 sum_i H_ii^2 (m4_i - Sigma_ii^2)``, with
      ``m4_i = E[x_i^4]`` (``central_moment4``; default the Gaussian ``3 Sigma_ii^2``).
      Mixed second derivatives are not estimated, so their variance terms
      ``sum_{i<j} H_ij^2 Sigma_ii Sigma_jj`` are omitted.

    Both are exact for a separable quadratic J (central differences of a quadratic are
    exact). ``mean_shift`` is ``mean - J0``.
    """
    S = np.asarray(Sigma, dtype=np.float64)
    g = np.asarray(fo["grad"], dtype=np.float64)
    hd = np.asarray(fo["second_diff"], dtype=np.float64)
    d = g.size
    if S.shape != (d, d):
        raise ValueError(f"Sigma must have shape ({d}, {d}), got {S.shape}")
    if np.any(S - np.diag(np.diag(S)) != 0.0):
        raise ValueError("second_order needs a diagonal Sigma (independent parameters)")
    v = np.diag(S)
    m4 = 3.0 * v**2 if central_moment4 is None else np.broadcast_to(
        np.asarray(central_moment4, dtype=np.float64), (d,))
    if np.any(m4 < v**2):
        raise ValueError("central_moment4 must be >= Sigma_ii^2 (Jensen)")
    j0 = float(fo["mean"])
    shift = 0.5 * hd * v
    lin = g**2 * v
    quad = 0.25 * hd**2 * (m4 - v**2)
    var = float(np.sum(lin) + np.sum(quad))
    return {
        "mean": float(j0 + shift.sum()),
        "mean_shift": float(shift.sum()),
        "mean_shift_contributions": shift,
        "std": float(np.sqrt(var)),
        "var": var,
        "var_linear": lin,
        "var_quadratic": quad,
        "second_diff": hd,
        "central_moment4": m4,
    }


def to_jsonable(d: dict) -> dict:
    """Convert numpy arrays/scalars and tuples in a result dict to plain JSON types."""
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v

    return conv(d)
