"""``moments.second_order`` on analytic quadratics, where the answer is exact."""

from __future__ import annotations

import numpy as np
import pytest

from geomcap.shapes import CylinderChannel
from geomcap.uq import moments, priors

PRIOR = priors.default_cylinder_prior(CylinderChannel().space)
MU = PRIOR.mean()
SIGMA = PRIOR.cov()
VAR = np.diag(SIGMA)
STEPS = np.array([0.001, 0.001, 0.0005])
A = np.array([100.0, -50.0, 400.0])     # 1/m
B = 5.5
C = np.array([2.0e5, -1.0e5, 4.0e5])    # 1/m^2, diagonal Hessian of J


def j_sep(t):
    x = np.asarray(t) - MU
    return float(B + A @ x + 0.5 * np.sum(C * x**2))


def _m4():
    # exact fourth central moments of the truncated-normal marginals
    return np.array([float(m._dist().expect(lambda y, mu=m.loc: (y - mu) ** 4))
                     for m in PRIOR.marginals])


def test_separable_quadratic_gaussian_moments_exact():
    fo = moments.first_order(j_sep, MU, SIGMA, STEPS)
    so = moments.second_order(fo, SIGMA)
    mean = B + 0.5 * np.sum(C * VAR)
    var = np.sum(A**2 * VAR) + 0.5 * np.sum(C**2 * VAR**2)  # Gaussian: m4 = 3 sigma^4
    assert so["mean"] == pytest.approx(mean, rel=1e-12, abs=1e-12)
    assert so["mean_shift"] == pytest.approx(0.5 * np.sum(C * VAR), rel=1e-6)
    assert so["var"] == pytest.approx(var, rel=1e-6)
    assert so["std"] == pytest.approx(np.sqrt(var), rel=1e-6)
    np.testing.assert_allclose(so["second_diff"], C, rtol=1e-6)


def test_separable_quadratic_with_prior_fourth_moments_matches_quadrature():
    m4 = _m4()
    fo = moments.first_order(j_sep, MU, SIGMA, STEPS)
    so = moments.second_order(fo, SIGMA, central_moment4=m4)
    # exact moments of J under the truncated-normal prior, by 1D quadrature per parameter
    # (J is separable, so E[J] and Var[J] are sums of per-parameter terms)
    e, v = B, 0.0
    for i, m in enumerate(PRIOR.marginals):
        mu = m.mean()

        def f(y, i=i, mu=mu):
            x = y - mu
            return A[i] * x + 0.5 * C[i] * x**2

        e1 = m._dist().expect(f)
        e2 = m._dist().expect(lambda y, f=f: f(y) ** 2)
        e += e1
        v += e2 - e1**2
    assert so["mean"] == pytest.approx(e, rel=1e-10)
    assert so["var"] == pytest.approx(v, rel=1e-6)


def test_mean_is_exact_with_mixed_terms_variance_omits_them():
    def j_mix(t):
        x = np.asarray(t) - MU
        return j_sep(t) + 3.0e5 * x[0] * x[2]

    fo = moments.first_order(j_mix, MU, SIGMA, STEPS)
    so = moments.second_order(fo, SIGMA)
    assert so["mean"] == pytest.approx(B + 0.5 * np.sum(C * VAR), rel=1e-12)
    var_sep = np.sum(A**2 * VAR) + 0.5 * np.sum(C**2 * VAR**2)
    assert so["var"] == pytest.approx(var_sep, rel=1e-6)  # the x0 x2 term is not seen


def test_linear_reduces_to_first_order():
    def j_lin(t):
        return float(B + A @ (np.asarray(t) - MU))

    fo = moments.first_order(j_lin, MU, SIGMA, STEPS)
    so = moments.second_order(fo, SIGMA)
    assert so["mean_shift"] == pytest.approx(0.0, abs=1e-9)
    assert so["std"] == pytest.approx(fo["std"], rel=1e-9)


def test_validation():
    fo = moments.first_order(j_sep, MU, SIGMA, STEPS)
    full = SIGMA.copy()
    full[0, 1] = full[1, 0] = 1e-8
    with pytest.raises(ValueError, match="diagonal"):
        moments.second_order(fo, full)
    with pytest.raises(ValueError, match="shape"):
        moments.second_order(fo, np.eye(2))
    with pytest.raises(ValueError, match="central_moment4"):
        moments.second_order(fo, SIGMA, central_moment4=0.5 * VAR**2)
