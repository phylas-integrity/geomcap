"""Moment estimators on analytic J (linear: first order exact; quadratic: known bias)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from geomcap.shapes import CylinderChannel
from geomcap.uq import moments, priors, sampling

PRIOR = priors.default_cylinder_prior(CylinderChannel().space)
MU = PRIOR.mean()
SIGMA = PRIOR.cov()
VAR = np.diag(SIGMA)
STEPS = np.array([0.001, 0.001, 0.0005])
A = np.array([100.0, -50.0, 400.0])   # 1/m
B = 5.5
C = 4.0e5                             # 1/m^2, curvature in r


def j_lin(t):
    return float(A @ np.asarray(t) + B)


def j_quad(t):
    t = np.asarray(t)
    return float(A @ t + B + C * (t[2] - MU[2]) ** 2)


def _quad_exact():
    m4 = stats.truncnorm(-4.0, 4.0).moment(4) * PRIOR.marginals[2].scale ** 4
    mean = A @ MU + B + C * VAR[2]
    var = A @ SIGMA @ A + C**2 * (m4 - VAR[2] ** 2)
    return float(mean), float(np.sqrt(var))


# --- mc_moments ------------------------------------------------------------------------
def test_mc_moments_point_estimates_and_keys():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    r = moments.mc_moments(x, n_boot=500, seed=3)
    assert r["n"] == 4 and r["mean"] == pytest.approx(3.5)
    assert r["std"] == pytest.approx(np.std(x, ddof=1))
    assert r["method"] == "percentile" and r["n_boot"] == 500 and r["ddof"] == 1
    assert r["mean_ci"][0] <= r["mean"] <= r["mean_ci"][1]
    assert r["std_ci"][0] <= r["std_ci"][1]
    assert moments.mc_moments(x, n_boot=500, seed=3) == r  # deterministic


def test_mc_moments_rejects_bad_input():
    with pytest.raises(ValueError):
        moments.mc_moments([1.0])
    with pytest.raises(ValueError):
        moments.mc_moments([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        moments.mc_moments([1.0, 2.0], ci=1.0)


def test_bootstrap_std_ci_coverage_iid_normal(gate_log):
    """Sanity: percentile CI of the std covers the true std near the nominal rate
    (n = 64, iid normal, 400 replicates). Percentile intervals for a std undercover
    slightly at small n; we only require 0.85..0.99."""
    rng = np.random.default_rng(11)
    hits_std = hits_mean = 0
    reps = 400
    for _ in range(reps):
        x = rng.normal(2.0, 0.5, size=64)
        r = moments.mc_moments(x, n_boot=1000, seed=int(rng.integers(1 << 30)))
        hits_std += r["std_ci"][0] <= 0.5 <= r["std_ci"][1]
        hits_mean += r["mean_ci"][0] <= 2.0 <= r["mean_ci"][1]
    cov_std, cov_mean = hits_std / reps, hits_mean / reps
    gate_log({"coverage_std": cov_std, "coverage_mean": cov_mean, "reps": reps, "n": 64,
              "n_boot": 1000, "nominal": 0.95})
    assert 0.85 <= cov_std <= 0.99
    assert 0.85 <= cov_mean <= 0.99


# --- first_order -----------------------------------------------------------------------
def test_fd_points_layout():
    p = moments.fd_points(MU, STEPS)
    assert p.shape == (7, 3)
    np.testing.assert_array_equal(p[0], MU)
    np.testing.assert_allclose(p[5] - MU, [0, 0, 0.0005])
    np.testing.assert_allclose(p[6] - MU, [0, 0, -0.0005])


def test_first_order_linear_is_exact(gate_log):
    fo = moments.first_order(j_lin, MU, SIGMA, STEPS, names=PRIOR.space.names)
    exact_std = float(np.sqrt(A @ SIGMA @ A))
    np.testing.assert_allclose(fo["grad"], A, rtol=1e-8)
    assert fo["mean"] == pytest.approx(j_lin(MU), rel=1e-14)
    assert fo["std"] == pytest.approx(exact_std, rel=1e-8)
    np.testing.assert_allclose(fo["var_contributions"], A**2 * VAR, rtol=1e-8)
    assert np.sum(fo["var_contributions"]) == pytest.approx(fo["var"], rel=1e-12)
    assert fo["n_evaluations"] == 7 and len(fo["evaluations"]) == 7
    out = {"exact_mean": j_lin(MU), "exact_std": exact_std,
           "fo": moments.to_jsonable(fo)}
    # MC must agree within its bootstrap CI, at the study size (64) and at 4096
    for n in (64, 4096):
        vals = np.array([j_lin(t) for t in sampling.sobol_thetas(PRIOR, n)])
        mc = moments.mc_moments(vals)
        out[f"mc_{n}"] = mc
        assert mc["mean_ci"][0] <= fo["mean"] <= mc["mean_ci"][1], (n, mc)
        assert mc["std_ci"][0] <= fo["std"] <= mc["std_ci"][1], (n, mc)
    gate_log(out)


def test_first_order_quadratic_bias_is_exact(gate_log):
    """J = a.theta + b + c (r - mu_r)^2: first-order mean misses exactly c Var(r);
    first-order std misses the c^2 (m4 - Var^2) term; the 2d+1 points recover H exactly."""
    fo = moments.first_order(j_quad, MU, SIGMA, STEPS, names=PRIOR.space.names)
    exact_mean, exact_std = _quad_exact()
    np.testing.assert_allclose(fo["grad"], A, rtol=1e-8)   # central FD exact on quadratics
    assert fo["mean"] == pytest.approx(A @ MU + B, rel=1e-14)
    assert exact_mean - fo["mean"] == pytest.approx(C * VAR[2], rel=1e-6)   # the bias
    assert fo["second_diff"][2] == pytest.approx(2 * C, rel=1e-6)
    assert fo["mean_second_order"] == pytest.approx(exact_mean, rel=1e-9)
    assert fo["std"] == pytest.approx(np.sqrt(A @ SIGMA @ A), rel=1e-8)
    assert fo["std"] < exact_std
    vals = np.array([j_quad(t) for t in sampling.sobol_thetas(PRIOR, 4096)])
    mc = moments.mc_moments(vals)
    gate_log({"exact_mean": exact_mean, "exact_std": exact_std,
              "first_order_bias_exact": C * VAR[2],
              "first_order_bias_measured_vs_exact_mean": exact_mean - fo["mean"],
              "fo": moments.to_jsonable(fo), "mc_4096": mc})
    assert mc["mean_ci"][0] <= exact_mean <= mc["mean_ci"][1]
    assert mc["std_ci"][0] <= exact_std <= mc["std_ci"][1]
    assert not (mc["mean_ci"][0] <= fo["mean"] <= mc["mean_ci"][1])  # bias is resolved


def test_first_order_full_sigma_contributions_sum():
    S = np.array([[1.0, 0.3, 0.0], [0.3, 2.0, 0.1], [0.0, 0.1, 0.5]]) * 1e-6
    fo = moments.first_order(j_lin, MU, S, STEPS)
    assert fo["var"] == pytest.approx(A @ S @ A, rel=1e-8)
    assert np.sum(fo["var_contributions"]) == pytest.approx(fo["var"], rel=1e-12)


def test_first_order_map_fn_and_validation():
    calls = []

    def mapper(f, pts):
        calls.append(len(pts))
        return [f(p) for p in pts]

    fo = moments.first_order(j_lin, MU, SIGMA, STEPS, map_fn=mapper)
    assert calls == [7] and fo["std"] > 0
    with pytest.raises(ValueError):
        moments.first_order(j_lin, MU, SIGMA[:2, :2], STEPS)
    with pytest.raises(ValueError):
        moments.first_order(j_lin, MU, SIGMA, [0.001, 0.0, 0.001])
    with pytest.raises(ValueError):
        moments.first_order(lambda t: float("nan"), MU, SIGMA, STEPS)
