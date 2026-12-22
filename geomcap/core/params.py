"""Shape parameters (frozen contract).

``ParamSpace`` is an ordered tuple of ``Param``. ``theta`` is the 1D float64 array whose
i-th entry is the value of ``space.names[i]``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Param:
    """One scalar shape parameter. ``lower <= nominal <= upper`` is enforced."""

    name: str
    nominal: float
    lower: float
    upper: float
    unit: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Param.name must be non-empty")
        if not (self.lower <= self.nominal <= self.upper):
            raise ValueError(
                f"Param {self.name!r}: need lower <= nominal <= upper, got "
                f"{self.lower} <= {self.nominal} <= {self.upper}"
            )


class ParamSpace:
    """Ordered, immutable collection of ``Param`` with dict <-> theta conversion."""

    __slots__ = ("_params", "_index")

    def __init__(self, params: Sequence[Param]):
        params = tuple(params)
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate parameter names: {names}")
        if not params:
            raise ValueError("ParamSpace needs at least one Param")
        self._params: tuple[Param, ...] = params
        self._index: dict[str, int] = {n: i for i, n in enumerate(names)}

    # --- introspection -------------------------------------------------------------
    @property
    def params(self) -> tuple[Param, ...]:
        """The parameters, in order."""
        return self._params

    @property
    def names(self) -> tuple[str, ...]:
        """Parameter names, in order."""
        return tuple(p.name for p in self._params)

    @property
    def units(self) -> tuple[str, ...]:
        """Parameter units, in order."""
        return tuple(p.unit for p in self._params)

    @property
    def dim(self) -> int:
        """Number of parameters."""
        return len(self._params)

    def __len__(self) -> int:
        return len(self._params)

    def __iter__(self) -> Iterator[Param]:
        return iter(self._params)

    def __getitem__(self, name: str) -> Param:
        return self._params[self._index[name]]

    def index(self, name: str) -> int:
        """Position of ``name`` in theta."""
        return self._index[name]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ParamSpace) and self._params == other._params

    def __hash__(self) -> int:
        return hash(self._params)

    def __repr__(self) -> str:
        return f"ParamSpace({list(self.names)})"

    # --- vectors -------------------------------------------------------------------
    def nominal(self) -> jax.Array:
        """Nominal theta, shape ``(dim,)``, float64."""
        return jnp.asarray([p.nominal for p in self._params], dtype=jnp.float64)

    def bounds(self) -> tuple[jax.Array, jax.Array]:
        """``(lower, upper)``, each shape ``(dim,)``, float64."""
        lo = jnp.asarray([p.lower for p in self._params], dtype=jnp.float64)
        hi = jnp.asarray([p.upper for p in self._params], dtype=jnp.float64)
        return lo, hi

    def pack(self, values: Mapping[str, float]) -> jax.Array:
        """dict -> theta. Keys must equal ``names`` exactly (no missing, no extra)."""
        missing = [n for n in self.names if n not in values]
        extra = [k for k in values if k not in self._index]
        if missing or extra:
            raise KeyError(f"pack: missing={missing} extra={extra}")
        return jnp.stack([jnp.asarray(values[n], dtype=jnp.float64) for n in self.names])

    def unpack(self, theta) -> dict[str, jax.Array]:
        """theta -> dict of 0-d float64 arrays (traceable; use ``float()`` if concrete)."""
        theta = self.check_shape(theta)
        return {n: theta[i] for i, n in enumerate(self.names)}

    def check_shape(self, theta) -> jax.Array:
        """Return ``theta`` as float64 ``jnp`` array, raising if its shape is not ``(dim,)``."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        if theta.shape != (self.dim,):
            raise ValueError(f"theta must have shape ({self.dim},), got {theta.shape}")
        return theta

    def in_bounds(self, theta) -> bool:
        """True iff ``lower <= theta <= upper`` componentwise (concrete theta only)."""
        t = np.asarray(theta, dtype=np.float64)
        lo, hi = (np.asarray(b) for b in self.bounds())
        return bool(t.shape == (self.dim,) and np.all(t >= lo) and np.all(t <= hi))
