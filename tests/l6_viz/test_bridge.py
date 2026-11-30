"""L6 gates 3 and 4: bridges/cfdlab.py on synthetic grids (no solver)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from geomcap.bridges import cfdlab
from geomcap.diff.indicator import default_eps
from geomcap.shapes import CylinderChannel, Naca4

TOL_SHAPE_GRAD = 1e-4
N_BOUNDARY = 2000

CIRCLE_THETAS = np.array([[0.2, 0.2, 0.05], [0.17, 0.23, 0.042], [0.24, 0.16, 0.058]])


def test_shape_gradient_g1_circle_dA_dtheta_2000_points(l6_log):
    """Gate: shape_gradient with g = 1 gives dA/dtheta; circle dA/dr = 2 pi r to 1e-4
    (n = 2000 boundary points); dA/dcx = dA/dcy = 0."""
    rows = []
    for th in CIRCLE_THETAS:
        d = np.asarray(cfdlab.shape_gradient(jnp.ones(N_BOUNDARY), N_BOUNDARY, th))
        expected = np.array([0.0, 0.0, 2 * np.pi * th[2]])
        err = np.abs(d - expected)
        rows.append({"theta": th, "dJ_dtheta": d, "expected": expected, "abs_err": err,
                     "rel_err_dr": float(err[2] / expected[2]),
                     "pass": bool(np.all(err <= TOL_SHAPE_GRAD))})
    # scalar g broadcasts to the same answer
    d_scalar = np.asarray(cfdlab.shape_gradient(1.0, N_BOUNDARY, CIRCLE_THETAS[0]))
    passed = all(r["pass"] for r in rows)
    l6_log("test_shape_gradient_g1_circle_dA_dtheta_2000_points", {
        "gate": "shape_gradient g=1 -> dA/dtheta; circle dA/dr = 2 pi r to 1e-4, n=2000",
        "tolerance_abs": TOL_SHAPE_GRAD, "n_points": N_BOUNDARY,
        "theta_order": ["cx", "cy", "r"], "cases": rows,
        "scalar_g_matches_vector_g": bool(np.allclose(d_scalar, rows[0]["dJ_dtheta"],
                                                      rtol=0, atol=1e-15)),
        "pass": passed})
    for r in rows:
        assert np.all(r["abs_err"] <= TOL_SHAPE_GRAD), r
    np.testing.assert_allclose(d_scalar, rows[0]["dJ_dtheta"], rtol=0, atol=1e-15)


def test_shape_gradient_g1_naca4_matches_grad_polygon_area(l6_log):
    """Consistency (not a gate): for Naca4, g = 1 gives d(area)/dtheta of the SDF polygon.

    Tolerance 1e-4 absolute (|dA/dt| = 0.68) is a sanity bound, set after a measurement of
    3.6e-5 (n=500) and 2.1e-5 (n=2000); the residual comes from resampled points that sit
    next to polygon vertices.
    """
    from geomcap.diff.sdf import polygon_area
    from geomcap.shapes import naca4_points

    g = Naca4()
    ref = np.asarray(jax.jit(jax.grad(
        lambda t: polygon_area(naca4_points(t, g.n_points))))(g.theta))
    sg = np.asarray(cfdlab.shape_gradient(1.0, N_BOUNDARY, g.theta, g))
    err = np.abs(sg - ref)
    l6_log("test_shape_gradient_g1_naca4_matches_grad_polygon_area", {
        "theta_order": ["m", "p", "t", "alpha"], "n_points": N_BOUNDARY,
        "shape_gradient": sg, "grad_polygon_area": ref, "abs_err": err,
        "tolerance_abs": 1e-4, "pass": bool(np.all(err <= 1e-4))})
    assert np.all(err <= 1e-4), err


def test_boundary_velocity_circle_layout():
    th = CIRCLE_THETAS[1]
    n = 64
    pts, nrm, V = cfdlab.boundary_velocity(n, th)
    assert pts.shape == (n, 3) and nrm.shape == (n, 3) and V.shape == (n, 3, 3)
    a = 2 * np.pi * np.arange(n) / n
    ca, sa = np.cos(a), np.sin(a)
    np.testing.assert_allclose(nrm, np.c_[ca, sa, 0 * a], atol=1e-12)
    np.testing.assert_allclose(V[:, :, 0], np.tile([1.0, 0, 0], (n, 1)), atol=1e-12)
    np.testing.assert_allclose(V[:, :, 1], np.tile([0, 1.0, 0], (n, 1)), atol=1e-12)
    np.testing.assert_allclose(V[:, :, 2], np.c_[ca, sa, 0 * a], atol=1e-12)


def _grid(lo, hi, n):
    x = jnp.linspace(lo[0], hi[0], n)
    y = jnp.linspace(lo[1], hi[1], n)
    X, Y = jnp.meshgrid(x, y, indexing="ij")
    return jnp.stack([X, Y], axis=-1), float(x[1] - x[0])


def _batch(geometry, k, rel=0.05, seed=0):
    rng = np.random.default_rng(seed)
    th0 = np.asarray(geometry.theta)
    lo, hi = (np.asarray(b) for b in geometry.space.bounds())
    span = hi - lo
    return np.clip(th0 + rel * span * rng.uniform(-1, 1, (k, th0.size)), lo, hi)


def test_mask_and_sdf_on_grid_jit_and_vmap_over_theta(l6_log):
    """Gate: mask and sdf_on_grid are jit-compilable and vmap-compatible over theta."""
    cases = {
        "cylinder_channel": (None, CylinderChannel(), _grid((0.1, 0.1), (0.3, 0.3), 41)),
        "naca4": (Naca4(), Naca4(), _grid((-0.1, -0.2), (1.1, 0.2), 41)),
    }
    out = {}
    for name, (geo_arg, geo, (grid, h)) in cases.items():
        eps = default_eps(h)
        thetas = jnp.asarray(_batch(geo, 5))

        def m(t, geo_arg=geo_arg, grid=grid, eps=eps):
            return cfdlab.mask(grid, t, eps, geo_arg)

        def s(t, geo_arg=geo_arg, grid=grid):
            return cfdlab.sdf_on_grid(grid, t, geo_arg)

        loop_m = np.stack([np.asarray(m(t)) for t in thetas])
        loop_s = np.stack([np.asarray(s(t)) for t in thetas])
        jit_m = np.stack([np.asarray(jax.jit(m)(t)) for t in thetas])
        jit_s = np.stack([np.asarray(jax.jit(s)(t)) for t in thetas])
        vm_m = np.asarray(jax.vmap(m)(thetas))
        vm_s = np.asarray(jax.vmap(s)(thetas))
        jvm_m = np.asarray(jax.jit(jax.vmap(m))(thetas))
        jvm_s = np.asarray(jax.jit(jax.vmap(s))(thetas))
        # grid and eps traced too (static geometry via closure)
        jit_all = np.asarray(jax.jit(lambda gxy, t, e, geo_arg=geo_arg:
                                     cfdlab.mask(gxy, t, e, geo_arg))(grid, thetas[0], eps))
        # differentiable in theta under jit
        gr = np.asarray(jax.jit(jax.grad(lambda t, h=h, m=m: jnp.sum(m(t)) * h * h))(thetas[0]))
        errs = {
            "jit_mask": float(np.abs(jit_m - loop_m).max()),
            "jit_sdf": float(np.abs(jit_s - loop_s).max()),
            "vmap_mask": float(np.abs(vm_m - loop_m).max()),
            "vmap_sdf": float(np.abs(vm_s - loop_s).max()),
            "jit_vmap_mask": float(np.abs(jvm_m - loop_m).max()),
            "jit_vmap_sdf": float(np.abs(jvm_s - loop_s).max()),
            "jit_traced_grid_eps_mask": float(np.abs(jit_all - loop_m[0]).max()),
        }
        out[name] = {"grid_shape": list(grid.shape), "h": h, "eps": eps,
                     "n_theta": int(thetas.shape[0]), "max_abs_diff_vs_loop": errs,
                     "vmap_shape": list(vm_m.shape), "grad_area_wrt_theta": gr,
                     "grad_finite": bool(np.all(np.isfinite(gr))),
                     "mask_in_0_1": bool(loop_m.min() >= 0 and loop_m.max() <= 1),
                     "sdf_sign_inside": bool(loop_s.min() < 0 < loop_s.max())}
        assert vm_m.shape == (5,) + grid.shape[:-1] == vm_s.shape
    TOL = 1e-12
    passed = all(max(r["max_abs_diff_vs_loop"].values()) <= TOL and r["grad_finite"]
                 for r in out.values())
    l6_log("test_mask_and_sdf_on_grid_jit_and_vmap_over_theta", {
        "gate": "mask and sdf_on_grid are jit-compilable and vmap-compatible over theta",
        "tolerance_abs_vs_python_loop": TOL, "cases": out, "pass": passed})
    for r in out.values():
        for k, e in r["max_abs_diff_vs_loop"].items():
            assert e <= TOL, (k, e)
        assert r["grad_finite"] and r["mask_in_0_1"] and r["sdf_sign_inside"]


def test_mask_grad_circle_area_close_to_2pir():
    """Sanity (not a gate): d/dr of the mask area ~ 2 pi r on a fine grid."""
    grid, h = _grid((0.1, 0.1), (0.3, 0.3), 201)
    eps = default_eps(h)
    th = jnp.asarray(CIRCLE_THETAS[0])
    g = jax.jit(jax.grad(lambda t: jnp.sum(cfdlab.mask(grid, t, eps)) * h * h))(th)
    assert abs(float(g[2]) - 2 * np.pi * 0.05) / (2 * np.pi * 0.05) < 1e-2
    assert abs(float(g[0])) < 1e-6 and abs(float(g[1])) < 1e-6
