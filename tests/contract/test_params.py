"""ParamSpace pack/unpack round trip and validation (Phase 0 contract)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.core import Param, ParamSpace
from geomcap.shapes import CylinderChannel, Naca4


@pytest.mark.parametrize("space", [CylinderChannel().space, Naca4().space])
def test_pack_unpack_round_trip(space):
    rng = np.random.default_rng(0)
    lo, hi = (np.asarray(b) for b in space.bounds())
    for _ in range(10):
        theta = jnp.asarray(lo + (hi - lo) * rng.random(space.dim))
        d = space.unpack(theta)
        assert list(d) == list(space.names)
        back = space.pack(d)
        assert back.dtype == jnp.float64 and back.shape == (space.dim,)
        np.testing.assert_array_equal(np.asarray(back), np.asarray(theta))
        values = {n: float(v) for n, v in d.items()}
        np.testing.assert_array_equal(np.asarray(space.pack(values)), np.asarray(theta))
        assert space.in_bounds(theta)


def test_nominal_bounds_and_index():
    s = CylinderChannel().space
    lo, hi = s.bounds()
    assert bool(jnp.all(lo <= s.nominal())) and bool(jnp.all(s.nominal() <= hi))
    assert [s.index(n) for n in s.names] == list(range(s.dim))
    assert s["r"].unit == "m" and len(s) == 3


def test_pack_rejects_missing_or_extra():
    s = Naca4().space
    with pytest.raises(KeyError):
        s.pack({"m": 0.0, "p": 0.4, "t": 0.1})
    with pytest.raises(KeyError):
        s.pack({"m": 0.0, "p": 0.4, "t": 0.1, "alpha": 0.0, "chord": 1.0})


def test_param_validation_and_duplicates():
    with pytest.raises(ValueError):
        Param("a", 2.0, 0.0, 1.0, "m")
    with pytest.raises(ValueError):
        ParamSpace([Param("a", 0.5, 0.0, 1.0, "m"), Param("a", 0.5, 0.0, 1.0, "m")])


def test_pack_unpack_traceable():
    s = CylinderChannel().space

    def f(theta):
        d = s.unpack(theta)
        return s.pack({k: 2.0 * v for k, v in d.items()})

    out = jax.jit(f)(s.nominal())
    np.testing.assert_array_equal(np.asarray(out), 2.0 * np.asarray(s.nominal()))
