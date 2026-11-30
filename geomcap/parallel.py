"""Machine-wide cap on concurrent heavy workers (docs/validation.md §3.4: <= 4; verifier N5.4).

``GEOMCAP_MAX_WORKERS`` is the TOTAL budget of concurrent heavy workers (meshing or solver
processes) for everything geomcap runs at once; default ``4``, never more than
``HARD_CAP``. Under pytest-xdist the budget is split evenly over the xdist workers
(``PYTEST_XDIST_WORKER_COUNT``, set by xdist in each worker), so ``pytest -n 3`` gives
each worker ``4 // 3 = 1`` and the run as a whole never exceeds the budget. Outside xdist
a single process gets the whole budget.

Stdlib only: imported by ``geomcap.uq`` (which must stay free of heavy back-ends) and by
the L4/L5 tests.
"""

from __future__ import annotations

import os

#: Absolute ceiling (docs/validation.md §3.4). ``GEOMCAP_MAX_WORKERS`` above this is clamped.
HARD_CAP: int = 4
#: Default total budget when ``GEOMCAP_MAX_WORKERS`` is unset.
DEFAULT_BUDGET: int = 4
ENV_VAR = "GEOMCAP_MAX_WORKERS"
XDIST_ENV = "PYTEST_XDIST_WORKER_COUNT"


def _positive_int(name: str, raw: str) -> int:
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if v < 1:
        raise ValueError(f"{name}={raw!r} must be >= 1")
    return v


def total_budget() -> int:
    """Total concurrent heavy workers allowed across all processes (1..HARD_CAP)."""
    raw = os.environ.get(ENV_VAR, "").strip()
    v = _positive_int(ENV_VAR, raw) if raw else DEFAULT_BUDGET
    return min(v, HARD_CAP)


def max_workers() -> int:
    """Heavy workers THIS process may run at once: the total budget divided over the
    pytest-xdist workers (if any), at least 1."""
    raw = os.environ.get(XDIST_ENV, "").strip()
    n = _positive_int(XDIST_ENV, raw) if raw else 1
    return max(1, total_budget() // n)
