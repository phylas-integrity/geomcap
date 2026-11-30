"""L2 gates 3 and 4: smoothed mask ``chi``.

Gate 3 (circle, r = 0.05, centre (0.2, 0.2)): the integral of chi over a uniform
cell-centred grid (spacing h, eps = default_eps(h) = 1.5 h) converges to pi r^2 as
h = r/10 ... r/160; the observed order is the least-squares slope of log|error| against
log h. The measured error is also compared with the predicted smoothing error
pi^3 eps^2 / 12 (see geomcap/diff/indicator.py). ``jax.grad`` of the integral with
respect to r at h = r/40 must be within 1% of 2 pi r.

Gate 4: ``jax.grad`` of a weighted mask functional ``J(theta) = sum_ij g(x_ij)
chi(x_ij, theta) h^2`` matches central finite differences to relative 1e-5 for every
parameter of CylinderChannel (cx, cy, r) and Naca4 (m, p, t, alpha). A non-uniform weight
g is used so that no derivative is zero by symmetry. FD step (recorded in the JSON):
delta_j = 1e-5 * (upper_j - lower_j) of the parameter's bounds. FD at 10 delta and
delta / 10 is also logged to show that the result sits on the plateau between truncation
and round-off error.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.diff.indicator import chi, default_eps
from geomcap.shapes import CylinderChannel, Naca4

R, C = 0.05, (0.2, 0.2)
TOL_GRAD_R = 0.01
TOL_FD_REL = 1e-5
FD_REL_STEP = 1e-5


def _grid(lo, hi, h, shift=(0.31, 0.17)):
    """Cell-centred uniform grid on [lo, hi] (per axis), shifted by ``shift * h``."""
    axes = [lo[k] + (np.arange(int(round((hi[k] - lo[k]) / h))) + 0.5 + shift[k]) * h
            for k in range(2)]
    X, Y = np.meshgrid(*axes, indexing="ij")
    return jnp.asarray(np.stack([X, Y], -1))


def _area_fn(h):
    lo, hi = (C[0] - 2 * R, C[1] - 2 * R), (C[0] + 2 * R, C[1] + 2 * R)
    grid = _grid(lo, hi, h)
    phi = CylinderChannel().sdf()
    eps = default_eps(h)

    @jax.jit
    def area(r):
        theta = jnp.array([C[0], C[1], 0.0]).at[2].set(r)
        return jnp.sum(chi(phi, grid, theta, eps)) * h * h

    return area, eps


def test_mask_area_converges(gate_log):
    exact = np.pi * R**2
    rows = []
    for k in (10, 20, 40, 80, 160):
        h = R / k
        area, eps = _area_fn(h)
        a = float(area(R))
        rows.append(dict(h=h, r_over_h=k, eps=eps, area=a, abs_err=a - exact,
                         rel_err=(a - exact) / exact,
                         predicted_smoothing_err=np.pi**3 * eps**2 / 12))
    hs = np.array([r["h"] for r in rows])
    errs = np.abs(np.array([r["abs_err"] for r in rows]))
    order = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])
    monotone = bool(np.all(np.diff(errs) < 0))
    ok = monotone and order > 1.0
    gate_log(exact=exact, rows=rows, observed_order=order, monotone_decrease=monotone,
             passed=ok, criterion="|error| strictly decreasing and observed order > 1",
             eps_rule="eps = 1.5 h")
    assert ok, (errs, order)


def test_mask_area_grad_r(gate_log):
    h = R / 40
    area, eps = _area_fn(h)
    g = float(jax.grad(area)(R))
    target = 2 * np.pi * R
    rel = abs(g - target) / target
    ok = bool(rel < TOL_GRAD_R)
    gate_log(h=h, eps=eps, r=R, grad=g, target_2_pi_r=target, rel_err=rel,
             tolerance_rel=TOL_GRAD_R, passed=ok)
    assert ok, (g, target)


CASES = {
    "cylinder_channel": dict(
        geom=lambda: CylinderChannel(theta=jnp.array([0.2, 0.2, 0.05])),
        lo=(0.05, 0.05), hi=(0.35, 0.35), h=0.05 / 40,
        weight=lambda x: 1.0 + 10.0 * (x[..., 0] - 0.18) + 50.0 * (x[..., 1] - 0.21) ** 2,
        weight_str="1 + 10 (x - 0.18) + 50 (y - 0.21)^2",
    ),
    "naca4": dict(
        geom=lambda: Naca4(theta=jnp.array([0.02, 0.4, 0.12, 0.1])),
        lo=(-0.1, -0.3), hi=(1.1, 0.3), h=0.005,
        weight=lambda x: 1.0 + 0.5 * x[..., 0] + 2.0 * x[..., 1] + 3.0 * x[..., 0] ** 2
        * x[..., 1],
        weight_str="1 + 0.5 x + 2 y + 3 x^2 y",
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_mask_grad_matches_fd(name, gate_log):
    case = CASES[name]
    geom = case["geom"]()
    h = case["h"]
    grid = _grid(case["lo"], case["hi"], h)
    wgt = case["weight"](grid)
    phi = geom.sdf()
    eps = default_eps(h)

    @jax.jit
    def J(theta):
        return jnp.sum(wgt * chi(phi, grid, theta, eps)) * h * h

    theta0 = geom.theta
    grad = np.asarray(jax.jit(jax.grad(J))(theta0))
    lower, upper = (np.asarray(b) for b in geom.space.bounds())
    steps = FD_REL_STEP * (upper - lower)

    def fd(j, d):
        e = jnp.zeros_like(theta0).at[j].set(d)
        return (float(J(theta0 + e)) - float(J(theta0 - e))) / (2 * d)

    per = {}
    ok = True
    for j, pname in enumerate(geom.space.names):
        d = float(steps[j])
        f = fd(j, d)
        rel = abs(grad[j] - f) / abs(f)
        ok &= bool(rel < TOL_FD_REL)
        per[pname] = dict(grad=float(grad[j]), fd=f, rel_err=rel, step=d,
                          fd_10step=fd(j, 10 * d), fd_step_over_10=fd(j, d / 10))
    gate_log(shape=name, theta=theta0, grid_lo=case["lo"], grid_hi=case["hi"], h=h,
             n_grid=int(np.prod(grid.shape[:-1])), eps=eps, weight=case["weight_str"],
             fd_step_rule=f"delta_j = {FD_REL_STEP} * (upper_j - lower_j), central",
             J=float(J(theta0)), params=per, tolerance_rel=TOL_FD_REL, passed=ok)
    assert ok, per
