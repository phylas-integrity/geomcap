"""L2 gate 2, boundary velocity by two routes.

* Circle (CylinderChannel): ``V.n`` for r equals 1, for cx equals n_x, for cy equals n_y,
  each to 1e-10 (max abs), by route (a) jacfwd of ``boundary_points`` (+ normals) and by
  route (b) implicit ``-(dphi/dtheta)/|grad phi|``. Normals in the expected values are the
  analytic ``(cos a, sin a)`` of the boundary-point angles, not the computed ones.
* Naca4: routes (a) and (b) agree. The normal is undefined at polygon vertices (the
  trailing edge is boundary point 0), so boundary points within 1e-9 of a vertex are
  excluded and counted. Tolerance (L2 choice, recorded): max |a - b| <= 1e-9 * max |a|.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.diff import velocity as vel
from geomcap.shapes import CylinderChannel, Naca4, naca4_points

TOL_CIRCLE = 1e-10
TOL_NACA_REL = 1e-9
N_BP = 128

CYL_THETAS = [(0.2, 0.2, 0.05), (0.16, 0.24, 0.041), (0.247, 0.153, 0.059)]
NACA_THETAS = [(0.02, 0.4, 0.12, 0.0), (0.06, 0.3, 0.15, 0.25), (0.0, 0.5, 0.09, -0.3)]


@pytest.mark.parametrize("theta", CYL_THETAS, ids=lambda t: "_".join(map(str, t)))
def test_circle_velocity_both_routes(theta, gate_log):
    g = CylinderChannel(theta=jnp.array(theta))
    bp, phi = g.boundary_points(N_BP), g.sdf()
    pts = bp(g.theta)
    a = 2 * np.pi * np.arange(N_BP) / N_BP
    expected = np.stack([np.cos(a), np.sin(a), np.ones_like(a)], -1)  # (cx, cy, r)
    route_a = np.asarray(vel.normal_velocity_explicit(bp, phi, g.theta))
    route_b = np.asarray(vel.normal_velocity_implicit(phi, pts, g.theta))
    err_a = np.abs(route_a - expected).max(axis=0)
    err_b = np.abs(route_b - expected).max(axis=0)
    ok = bool(err_a.max() < TOL_CIRCLE and err_b.max() < TOL_CIRCLE)
    names = g.space.names
    gate_log(theta=theta, n_points=N_BP, tolerance=TOL_CIRCLE, passed=ok,
             explicit_max_abs_err=dict(zip(names, err_a.tolist(), strict=True)),
             implicit_max_abs_err=dict(zip(names, err_b.tolist(), strict=True)),
             expected="V.n_r = 1, V.n_cx = n_x, V.n_cy = n_y (analytic normals)")
    assert ok, (err_a, err_b)


@pytest.mark.parametrize("theta", NACA_THETAS, ids=lambda t: "_".join(map(str, t)))
def test_naca_velocity_routes_agree(theta, gate_log):
    g = Naca4(theta=jnp.array(theta))
    bp, phi = g.boundary_points(256), g.sdf()
    pts = np.asarray(bp(g.theta))
    verts = np.asarray(naca4_points(g.theta, g.n_points))
    dv = np.min(np.linalg.norm(pts[:, None, :2] - verts[None], axis=-1), axis=-1)
    keep = dv > 1e-9
    route_a = np.asarray(vel.normal_velocity_explicit(bp, phi, g.theta))[keep]
    route_b = np.asarray(vel.normal_velocity_implicit(phi, pts, g.theta))[keep]
    diff = np.abs(route_a - route_b)
    scale = float(np.abs(route_a).max())
    ok = bool(diff.max() <= TOL_NACA_REL * scale)
    per_param = dict(zip(g.space.names, diff.max(axis=0).tolist(), strict=True))
    gate_log(theta=theta, n_points=256, n_excluded_vertex_points=int((~keep).sum()),
             max_abs_diff=float(diff.max()), max_abs_diff_per_param=per_param,
             scale_max_abs_Vn=scale, tolerance_rel=TOL_NACA_REL, passed=ok)
    assert ok, (diff.max(axis=0), scale)
