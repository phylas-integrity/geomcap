"""Worker budget (``geomcap.parallel``, verifier N5.4; docs/decisions/continue.md C-006)."""

from __future__ import annotations

import pytest

from geomcap import parallel
from geomcap.uq import sampling


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(parallel.ENV_VAR, raising=False)
    monkeypatch.delenv(parallel.XDIST_ENV, raising=False)
    return monkeypatch


def test_default_budget_is_four_without_xdist(env):
    assert parallel.total_budget() == 4
    assert parallel.max_workers() == 4


@pytest.mark.parametrize("n_xdist,expected", [(1, 4), (2, 2), (3, 1), (4, 1), (8, 1)])
def test_budget_split_over_xdist_workers_never_exceeds_four(env, n_xdist, expected):
    env.setenv(parallel.XDIST_ENV, str(n_xdist))
    assert parallel.max_workers() == expected
    assert n_xdist * parallel.max_workers() <= 4 or parallel.max_workers() == 1


@pytest.mark.parametrize("raw,expected", [("1", 1), ("2", 2), ("4", 4), ("16", 4)])
def test_env_budget_is_read_and_clamped_to_hard_cap(env, raw, expected):
    env.setenv(parallel.ENV_VAR, raw)
    assert parallel.total_budget() == expected
    assert parallel.max_workers() == expected


@pytest.mark.parametrize("raw", ["0", "-1", "four"])
def test_bad_env_budget_raises(env, raw):
    env.setenv(parallel.ENV_VAR, raw)
    with pytest.raises(ValueError):
        parallel.total_budget()


def test_sampling_clamps_requested_workers_to_budget(env):
    env.setenv(parallel.ENV_VAR, "2")
    assert sampling._check_workers(4) == 2
    assert sampling._check_workers(1) == 1
    with pytest.raises(ValueError):
        sampling._check_workers(5)  # above the hard cap is still an error
