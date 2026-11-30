"""Root conftest (architect-owned).

``openfoam``-marked tests are skipped, visibly, unless
``geomcap.discretize.openfoam.get_runner()`` returns a runner. The probe runs at most
once per session and only if an ``openfoam`` test was collected.
"""

from __future__ import annotations

import pytest

_RUNNER_PROBE: tuple[object | None, str] | None = None


def _probe_runner() -> tuple[object | None, str]:
    global _RUNNER_PROBE
    if _RUNNER_PROBE is None:
        try:
            from geomcap.discretize.openfoam import get_runner

            runner = get_runner()
            reason = "" if runner is not None else "no OpenFOAM runner backend available"
        except NotImplementedError as exc:
            runner, reason = None, f"OpenFOAM runner not implemented yet ({exc})"
        except Exception as exc:  # report the exact error in the skip reason
            runner, reason = None, f"OpenFOAM runner probe failed: {type(exc).__name__}: {exc}"
        _RUNNER_PROBE = (runner, reason)
    return _RUNNER_PROBE


def pytest_collection_modifyitems(config, items):
    of_items = [it for it in items if it.get_closest_marker("openfoam")]
    if not of_items:
        return
    runner, reason = _probe_runner()
    if runner is None:
        skip = pytest.mark.skip(reason=f"openfoam: {reason}")
        for it in of_items:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def openfoam_runner():
    """The runner object (only meaningful inside ``openfoam``-marked tests)."""
    runner, reason = _probe_runner()
    if runner is None:
        pytest.skip(f"openfoam: {reason}")
    return runner
