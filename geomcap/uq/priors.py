"""Priors on a ParamSpace from explicit tolerances (owner: L5).

FROZEN signatures:

    class Prior(Protocol):
        space: ParamSpace
        def ppf(self, u) -> np.ndarray     # (n, d) unit cube -> (n, d) theta
        def mean(self) -> np.ndarray       # (d,)
        def cov(self) -> np.ndarray        # (d, d)

    normal(space, sigma: dict[str, float]) -> Prior
    truncated_normal(space, sigma: dict[str, float], k: float = 4.0) -> Prior
    uniform(space, tol: dict[str, float]) -> Prior            # nominal +/- tol
    default_cylinder_prior(space) -> Prior
        r ~ N(0.05, 0.0005^2), cx ~ N(0.2, 0.001^2), cy ~ N(0.2, 0.001^2), truncated 4 sigma.

All priors here are products of independent 1D marginals centred on the nominal value of
each parameter, built from explicit tolerances supplied by the caller. No tolerance
tables (ISO 2768 or other) are embedded (decision L5-002).

A tolerance of exactly 0 makes that parameter deterministic (a point mass at nominal):
its ``ppf`` column is the nominal value and its variance is 0.

``cov()`` is the covariance of the distribution actually sampled: for the truncated
normal it uses the variance of the truncated distribution, ``sigma^2 * v(k)`` with
``v(k) = 1 - 2 k phi(k) / (2 Phi(k) - 1)`` (decision L5-003).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import stats

from geomcap.core.params import ParamSpace

KINDS = ("normal", "truncated_normal", "uniform")


@runtime_checkable
class Prior(Protocol):
    """Interface of a prior on a parameter space.

    ``ppf`` maps the unit cube to parameters, ``mean`` and ``cov`` give the first two moments.
    """
    space: ParamSpace

    def ppf(self, u) -> np.ndarray:
        """Map points ``(n, d)`` of the unit cube to parameter vectors ``(n, d)``."""

    def mean(self) -> np.ndarray:
        """Mean parameter vector, shape ``(d,)``."""

    def cov(self) -> np.ndarray:
        """Covariance matrix, shape ``(d, d)``."""


@dataclass(frozen=True)
class Marginal:
    """One independent 1D marginal.

    ``kind``: ``"normal"`` (loc, scale), ``"truncated_normal"`` (loc, scale, truncated to
    ``loc +/- k scale``), ``"uniform"`` (on ``[loc - scale, loc + scale]``).
    ``scale == 0`` is a point mass at ``loc``.
    """

    kind: str
    loc: float
    scale: float
    k: float = np.inf

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not (np.isfinite(self.loc) and np.isfinite(self.scale)) or self.scale < 0:
            raise ValueError(f"need finite loc and scale >= 0, got {self.loc}, {self.scale}")
        if self.kind == "truncated_normal" and not (self.k > 0 and np.isfinite(self.k)):
            raise ValueError(f"truncation k must be finite and > 0, got {self.k}")

    def _dist(self):
        if self.kind == "normal":
            return stats.norm(loc=self.loc, scale=self.scale)
        if self.kind == "truncated_normal":
            return stats.truncnorm(-self.k, self.k, loc=self.loc, scale=self.scale)
        return stats.uniform(loc=self.loc - self.scale, scale=2.0 * self.scale)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF at ``u`` in [0, 1]; a zero-scale marginal returns ``loc``."""
        if self.scale == 0.0:
            return np.full(np.shape(u), self.loc, dtype=np.float64)
        return np.asarray(self._dist().ppf(u), dtype=np.float64)

    def mean(self) -> float:
        """Mean of the marginal (equal to ``loc``; every marginal here is symmetric)."""
        return float(self.loc)  # every marginal here is symmetric about loc

    def var(self) -> float:
        """Variance of the distribution actually sampled (truncated for ``truncated_normal``)."""
        if self.scale == 0.0:
            return 0.0
        return float(self._dist().var())

    def support(self) -> tuple[float, float]:
        """``(lo, hi)`` bounds of the support; infinite for an untruncated normal."""
        if self.kind == "normal" and self.scale > 0.0:
            return (-np.inf, np.inf)
        half = {"truncated_normal": self.k * self.scale, "uniform": self.scale}.get(
            self.kind, 0.0)
        return (self.loc - half, self.loc + half)


@dataclass(frozen=True, eq=False)
class IndependentPrior:
    """Product of independent marginals, one per parameter, in ``space`` order."""

    space: ParamSpace
    marginals: tuple[Marginal, ...]

    def __post_init__(self) -> None:
        if len(self.marginals) != self.space.dim:
            raise ValueError(f"need {self.space.dim} marginals, got {len(self.marginals)}")

    @property
    def dim(self) -> int:
        """Number of parameters."""
        return self.space.dim

    def ppf(self, u) -> np.ndarray:
        """Map points of the open unit cube ``(n, d)`` to theta ``(n, d)`` (inverse CDF)."""
        u = np.asarray(u, dtype=np.float64)
        if u.ndim != 2 or u.shape[1] != self.dim:
            raise ValueError(f"u must have shape (n, {self.dim}), got {u.shape}")
        if np.any((u < 0.0) | (u > 1.0)):
            raise ValueError("u must lie in [0, 1]")
        return np.stack([m.ppf(u[:, i]) for i, m in enumerate(self.marginals)], axis=1)

    def mean(self) -> np.ndarray:
        """Mean vector, shape ``(d,)``."""
        return np.array([m.mean() for m in self.marginals], dtype=np.float64)

    def var(self) -> np.ndarray:
        """Per-parameter variances, shape ``(d,)``."""
        return np.array([m.var() for m in self.marginals], dtype=np.float64)

    def std(self) -> np.ndarray:
        """Per-parameter standard deviations, shape ``(d,)``."""
        return np.sqrt(self.var())

    def cov(self) -> np.ndarray:
        """Diagonal covariance matrix, shape ``(d, d)``."""
        return np.diag(self.var())

    def support(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper support bounds, each of shape ``(d,)``."""
        lo, hi = zip(*(m.support() for m in self.marginals), strict=True)
        return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)

    def describe(self) -> dict:
        """JSON-ready description (for manifests and logs)."""
        return {
            n: {"kind": m.kind, "loc": m.loc, "scale": m.scale,
                "k": None if not np.isfinite(m.k) else m.k, "var": m.var()}
            for n, m in zip(self.space.names, self.marginals, strict=True)
        }


def _per_param(space: ParamSpace, values: Mapping[str, float], what: str) -> list[float]:
    missing = [n for n in space.names if n not in values]
    extra = [k for k in values if k not in space.names]
    if missing or extra:
        raise KeyError(f"{what}: keys must equal {list(space.names)}; "
                       f"missing={missing} extra={extra}")
    out = [float(values[n]) for n in space.names]
    bad = [n for n, v in zip(space.names, out, strict=True) if not (np.isfinite(v) and v >= 0)]
    if bad:
        raise ValueError(f"{what} must be finite and >= 0; bad: {bad}")
    return out


def _check_support(prior: IndependentPrior) -> IndependentPrior:
    """Bounded priors must lie inside the parametrisation's validity bounds."""
    lo, hi = prior.support()
    blo, bhi = (np.asarray(b, dtype=np.float64) for b in prior.space.bounds())
    bad = [n for n, a, b, c, d in zip(prior.space.names, lo, hi, blo, bhi, strict=True)
           if np.isfinite(a) and (a < c or b > d)]
    if bad:
        raise ValueError(f"prior support leaves the ParamSpace bounds for {bad}")
    return prior


def normal(space: ParamSpace, sigma: Mapping[str, float]) -> IndependentPrior:
    """Independent ``N(nominal_i, sigma_i^2)``.

    Unbounded: a sample can in principle leave the ParamSpace bounds; ``sampling``
    checks every realisation and raises rather than clipping.
    """
    s = _per_param(space, sigma, "sigma")
    return IndependentPrior(space, tuple(
        Marginal("normal", p.nominal, si) for p, si in zip(space, s, strict=True)))


def truncated_normal(space: ParamSpace, sigma: Mapping[str, float],
                     k: float = 4.0) -> IndependentPrior:
    """Independent ``N(nominal_i, sigma_i^2)`` truncated to ``nominal_i +/- k sigma_i``."""
    s = _per_param(space, sigma, "sigma")
    return _check_support(IndependentPrior(space, tuple(
        Marginal("truncated_normal", p.nominal, si, float(k))
        for p, si in zip(space, s, strict=True))))


def uniform(space: ParamSpace, tol: Mapping[str, float]) -> IndependentPrior:
    """Independent ``U[nominal_i - tol_i, nominal_i + tol_i]``."""
    t = _per_param(space, tol, "tol")
    return _check_support(IndependentPrior(space, tuple(
        Marginal("uniform", p.nominal, ti) for p, ti in zip(space, t, strict=True))))


#: Demonstration prior of spec Part A section 5 L5 (standard deviations, metres).
DEFAULT_CYLINDER_SIGMA: dict[str, float] = {"cx": 0.001, "cy": 0.001, "r": 0.0005}
DEFAULT_CYLINDER_K: float = 4.0


def default_cylinder_prior(space: ParamSpace) -> IndependentPrior:
    """``r ~ N(0.05, 0.0005^2)``, ``cx, cy ~ N(0.2, 0.001^2)``, each truncated at 4 sigma.

    Centred on ``space``'s nominal values (0.2, 0.2, 0.05 for ``CylinderChannel``).
    """
    return truncated_normal(space, DEFAULT_CYLINDER_SIGMA, k=DEFAULT_CYLINDER_K)
