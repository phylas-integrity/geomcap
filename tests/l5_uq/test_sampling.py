"""Sobol sampler tests, including L5 gate 1 (sampler statistics).

Definition of "match the prior to 2 %" (decision L5-008), with n = 4096 points of
``sobol_thetas(default_cylinder_prior, 4096)`` and the target moments taken from the
prior actually sampled (truncated at 4 sigma: ``prior.mean()``, ``prior.cov()``):

* means:        ``|m_i - mu_i| / |mu_i| <= 0.02`` (relative, as written in the brief), and
                also the much stricter ``|m_i - mu_i| / sigma_i <= 0.02``, because the
                relative-to-mean form is trivially loose for mu ~ 0.2 m, sigma ~ 1 mm;
* std devs:     ``|s_i - sigma_i| / sigma_i <= 0.02`` with ``s_i`` the ddof=1 sample std;
* covariances:  off-diagonal ``|C_ij - Sigma_ij| / (sigma_i sigma_j) <= 0.02`` (a
                correlation error of at most 0.02; the prior has ``Sigma_ij = 0``).
"""

from __future__ import annotations

import numpy as np
import pytest

from geomcap.shapes import CylinderChannel
from geomcap.uq import priors, sampling

TOL = 0.02
N_GATE = 4096


def _stats(prior, thetas):
    mu = prior.mean()
    sig = np.sqrt(np.diag(prior.cov()))
    m = thetas.mean(axis=0)
    C = np.cov(thetas, rowvar=False, ddof=1)
    s = np.sqrt(np.diag(C))
    off = ~np.eye(len(mu), dtype=bool)
    corr_err = np.abs(C - prior.cov()) / np.outer(sig, sig)
    return {
        "names": list(prior.space.names),
        "target_mean": mu, "sample_mean": m,
        "mean_rel_err": np.abs(m - mu) / np.abs(mu),
        "mean_err_over_sigma": np.abs(m - mu) / sig,
        "target_std": sig, "sample_std": s,
        "std_rel_err": np.abs(s - sig) / sig,
        "offdiag_cov_err_over_sigma_i_sigma_j": corr_err[off],
        "max_offdiag": float(corr_err[off].max()),
    }


def test_sampler_statistics_match_prior_4096(gate_log):
    """Gate 1: sample mean and covariance of 4096 points match the prior to 2 %."""
    prior = priors.default_cylinder_prior(CylinderChannel().space)
    thetas = sampling.sobol_thetas(prior, N_GATE)
    assert thetas.shape == (N_GATE, 3)
    st = _stats(prior, thetas)
    passed = bool(
        np.all(st["mean_rel_err"] <= TOL) and np.all(st["mean_err_over_sigma"] <= TOL)
        and np.all(st["std_rel_err"] <= TOL) and st["max_offdiag"] <= TOL
    )
    gate_log({"gate": "L5 gate 1: sampler statistics (4096 points) match prior to 2%",
              "tolerance": TOL, "n": N_GATE, "sobol_seed": sampling.SOBOL_SEED,
              "prior": prior.describe(), "definition": __doc__, "passed": passed, **st})
    assert np.all(st["mean_rel_err"] <= TOL), st["mean_rel_err"]
    assert np.all(st["mean_err_over_sigma"] <= TOL), st["mean_err_over_sigma"]
    assert np.all(st["std_rel_err"] <= TOL), st["std_rel_err"]
    assert st["max_offdiag"] <= TOL, st["offdiag_cov_err_over_sigma_i_sigma_j"]


@pytest.mark.parametrize("kind", ["normal", "uniform"])
def test_other_priors_match_to_2pct(kind):
    space = CylinderChannel().space
    sig = {"cx": 0.001, "cy": 0.001, "r": 0.0005}
    prior = priors.normal(space, sig) if kind == "normal" else priors.uniform(space, sig)
    st = _stats(prior, sampling.sobol_thetas(prior, N_GATE))
    assert np.all(st["mean_err_over_sigma"] <= TOL)
    assert np.all(st["std_rel_err"] <= TOL)
    assert st["max_offdiag"] <= TOL


def test_sobol_is_deterministic_and_seeded():
    prior = priors.default_cylinder_prior(CylinderChannel().space)
    a = sampling.sobol_thetas(prior, 64)
    b = sampling.sobol_thetas(prior, 64)
    c = sampling.sobol_thetas(prior, 64, seed=sampling.SOBOL_SEED + 1)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    assert sampling.SOBOL_SEED == 1729  # recorded in decision L5-001; change both together


def test_sobol_points_are_prefix_of_larger_draw():
    """random_base2(m) gives the first 2^m points, so n=64 is a prefix of n=4096."""
    prior = priors.default_cylinder_prior(CylinderChannel().space)
    np.testing.assert_array_equal(sampling.sobol_thetas(prior, 64),
                                  sampling.sobol_thetas(prior, 4096)[:64])


def test_realisations_carry_theta_and_check_bounds():
    g = CylinderChannel()
    prior = priors.default_cylinder_prior(g.space)
    thetas = sampling.sobol_thetas(prior, 8)
    gs = sampling.realisations(g, thetas)
    assert len(gs) == 8
    for gi, t in zip(gs, thetas, strict=True):
        assert type(gi) is type(g) and gi.w == g.w
        np.testing.assert_array_equal(np.asarray(gi.theta), t)
    bad = thetas.copy()
    bad[3, 2] = 0.07
    with pytest.raises(ValueError, match="rows \\[3\\]"):
        sampling.realisations(g, bad)


def test_default_study_64_inside_4_sigma_box():
    prior, thetas, gs = sampling.default_study()
    lo, hi = prior.support()
    assert thetas.shape == (64, 3) and len(gs) == 64
    assert np.all(thetas >= lo) and np.all(thetas <= hi)
