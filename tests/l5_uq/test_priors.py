"""Unit tests for geomcap.uq.priors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from geomcap.shapes import CylinderChannel
from geomcap.uq import priors

SPACE = CylinderChannel().space
SIG = {"cx": 0.001, "cy": 0.001, "r": 0.0005}


def test_default_prior_is_spec_prior():
    p = priors.default_cylinder_prior(SPACE)
    assert isinstance(p, priors.Prior)
    np.testing.assert_array_equal(p.mean(), [0.2, 0.2, 0.05])
    assert [m.kind for m in p.marginals] == ["truncated_normal"] * 3
    assert [m.scale for m in p.marginals] == [0.001, 0.001, 0.0005]
    assert all(m.k == 4.0 for m in p.marginals)


def test_truncated_variance_is_used_in_cov():
    p = priors.default_cylinder_prior(SPACE)
    k = 4.0
    v = 1.0 - 2.0 * k * stats.norm.pdf(k) / (2.0 * stats.norm.cdf(k) - 1.0)
    expected = np.diag(np.array([0.001, 0.001, 0.0005]) ** 2 * v)
    np.testing.assert_allclose(p.cov(), expected, rtol=1e-12, atol=0.0)
    assert 0.998 < v < 0.999  # 4-sigma truncation removes ~0.11 % of the variance


def test_truncated_support_and_ppf_endpoints():
    p = priors.default_cylinder_prior(SPACE)
    lo, hi = p.support()
    np.testing.assert_allclose(lo, [0.196, 0.196, 0.048], rtol=1e-14)
    np.testing.assert_allclose(hi, [0.204, 0.204, 0.052], rtol=1e-14)
    t = p.ppf(np.array([[0.0, 0.5, 1.0], [1e-12, 0.5, 1 - 1e-12]]))
    assert np.all(t >= lo - 1e-15) and np.all(t <= hi + 1e-15)
    np.testing.assert_allclose(t[0], [0.196, 0.2, 0.052], rtol=1e-12)


def test_normal_and_uniform_ppf_match_scipy():
    u = np.array([[0.1, 0.5, 0.9], [0.025, 0.975, 0.3]])
    n = priors.normal(SPACE, SIG).ppf(u)
    for i, (name, s) in enumerate(SIG.items()):
        np.testing.assert_allclose(n[:, i], stats.norm.ppf(u[:, i], SPACE[name].nominal, s))
    tol = {"cx": 0.002, "cy": 0.003, "r": 0.001}
    un = priors.uniform(SPACE, tol)
    np.testing.assert_allclose(un.ppf(u)[:, 2], 0.05 - 0.001 + 0.002 * u[:, 2], rtol=1e-14)
    np.testing.assert_allclose(np.diag(un.cov()), np.array(list(tol.values())) ** 2 / 3.0)


def test_zero_tolerance_is_a_point_mass():
    p = priors.truncated_normal(SPACE, {"cx": 0.0, "cy": 0.001, "r": 0.0005})
    t = p.ppf(np.array([[0.01, 0.5, 0.5], [0.99, 0.5, 0.5]]))
    np.testing.assert_array_equal(t[:, 0], [0.2, 0.2])
    assert p.cov()[0, 0] == 0.0


def test_bad_tolerances_raise():
    with pytest.raises(KeyError):
        priors.normal(SPACE, {"cx": 0.001, "cy": 0.001})
    with pytest.raises(KeyError):
        priors.normal(SPACE, {**SIG, "z": 1.0})
    with pytest.raises(ValueError):
        priors.normal(SPACE, {**SIG, "r": -1e-3})
    with pytest.raises(ValueError):  # support r in 0.05 +/- 4*0.01 leaves [0.04, 0.06]
        priors.truncated_normal(SPACE, {**SIG, "r": 0.01})
    with pytest.raises(ValueError):
        priors.uniform(SPACE, {**SIG, "cx": 0.1})


def test_no_tolerance_tables_in_uq():
    """Decision L5-002: no ISO 2768 (or other) tolerance-class API or table in geomcap/uq."""
    from geomcap.uq import moments, sampling

    for mod in (priors, sampling, moments):
        bad = [n for n in dir(mod) if "iso" in n.lower() or "2768" in n
               or "grade" in n.lower() or "tolerance_class" in n.lower()]
        assert not bad, (mod.__name__, bad)
