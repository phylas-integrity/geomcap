"""Protocol conformance of the reference shapes (Phase 0 contract)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.core import PATCH_NAMES, Geometry, ParamSpace
from geomcap.diff.sdf import polygon_area
from geomcap.shapes import CylinderChannel, Naca4, naca4_points

SHAPES = [CylinderChannel, Naca4]


@pytest.mark.parametrize("cls", SHAPES)
def test_isinstance_geometry(cls):
    g = cls()
    assert isinstance(g, Geometry)
    assert isinstance(g.space, ParamSpace)
    assert g.theta.dtype == jnp.float64
    assert g.theta.shape == (g.space.dim,)
    np.testing.assert_array_equal(np.asarray(g.theta), np.asarray(g.space.nominal()))


def test_theta_orderings():
    assert CylinderChannel().space.names == ("cx", "cy", "r")
    np.testing.assert_array_equal(np.asarray(CylinderChannel().theta), [0.2, 0.2, 0.05])
    assert Naca4().space.names == ("m", "p", "t", "alpha")
    np.testing.assert_array_equal(np.asarray(Naca4().theta), [0.02, 0.4, 0.12, 0.0])


@pytest.mark.parametrize(
    "cls,theta",
    [(CylinderChannel, [0.21, 0.19, 0.052]), (Naca4, [0.04, 0.3, 0.15, 0.1])],
)
def test_with_theta_returns_new_geometry(cls, theta):
    g = cls()
    g2 = g.with_theta(jnp.asarray(theta))
    assert type(g2) is cls and g2 is not g
    np.testing.assert_array_equal(np.asarray(g2.theta), theta)
    np.testing.assert_array_equal(np.asarray(g.theta), np.asarray(g.space.nominal()))
    assert g2.space == g.space and g2.w == g.w
    with pytest.raises(ValueError):
        g.with_theta(jnp.zeros(g.space.dim + 1))


def test_cylinder_sdf_values():
    g = CylinderChannel()
    phi = g.sdf()
    x = jnp.array([[0.2, 0.2, 0.0], [0.3, 0.2, 0.005], [0.2, 0.26, 0.01], [0.0, 0.0, 0.0]])
    v = np.asarray(phi(x, g.theta))
    assert v.shape == (4,)
    np.testing.assert_allclose(v[:3], [-0.05, 0.05, 0.01], atol=1e-15)
    np.testing.assert_allclose(v[3], np.hypot(0.2, 0.2) - 0.05, rtol=1e-15)
    # batched over leading dims, 2D or 3D points, independent of z
    xg = jnp.zeros((5, 7, 2)) + jnp.array([0.25, 0.2])
    assert phi(xg, g.theta).shape == (5, 7)
    x3 = jnp.array([[0.25, 0.2, -3.0], [0.25, 0.2, 7.0]])
    np.testing.assert_allclose(np.asarray(phi(x3, g.theta)), [0.0, 0.0], atol=1e-15)


def test_naca_sdf_sign_and_shape():
    g = Naca4()
    phi = g.sdf()
    x = jnp.array([[0.3, 0.01, 0.0], [0.3, 0.5, 0.0], [-0.5, 0.0, 0.0], [2.0, 0.0, 0.0]])
    v = np.asarray(phi(x, g.theta))
    assert v.shape == (4,)
    assert v[0] < 0 and np.all(v[1:] > 0)
    np.testing.assert_allclose(v[3], 1.0, atol=1e-12)  # closed TE vertex at (1, 0)
    # Cambered upper surface reaches x_u = x - y_t sin(theta_c) < 0 near the LE, so the
    # distance from (-0.5, 0) is slightly below 0.5; for the symmetric 0012 the LE vertex
    # (0, 0) is the leftmost point and the distance is exactly 0.5.
    assert 0.49 < v[2] < 0.5
    v0012 = phi(jnp.array([[-0.5, 0.0]]), jnp.array([0.0, 0.4, 0.12, 0.0]))
    np.testing.assert_allclose(np.asarray(v0012), [0.5], atol=1e-12)
    assert phi(jnp.zeros((3, 4, 2)) + 0.5, g.theta).shape == (3, 4)


def test_naca_alpha_convention_nose_up():
    pts = np.asarray(naca4_points(jnp.array([0.0, 0.4, 0.12, 0.1]), 100))
    te, le = pts[0], pts[50]
    np.testing.assert_allclose(te, [0.25 + 0.75 * np.cos(0.1), -0.75 * np.sin(0.1)],
                               atol=1e-15)
    np.testing.assert_allclose(le, [0.25 - 0.25 * np.cos(0.1), 0.25 * np.sin(0.1)],
                               atol=1e-15)


def test_naca_points_layout():
    theta = Naca4().theta
    pts = np.asarray(naca4_points(theta, 200))
    assert pts.shape == (200, 2)
    np.testing.assert_allclose(pts[0], [1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(pts[100], [0.0, 0.0], atol=1e-15)
    assert np.all(pts[1:100, 1] > 0)  # upper surface of 2412 at zero incidence
    assert float(polygon_area(pts)) > 0  # counter-clockwise
    # NACA 0012 area at n=400 equals the closed-form integral 0.685 * t * chord to ~1e-4
    # (integral of 2*y_t over [0,1] = 10 t * (0.2969*2/3 - 0.126/2 - 0.3516/3
    #  + 0.2843/4 - 0.1036/5)).
    t = 0.12
    exact = 10 * t * (0.2969 * 2 / 3 - 0.126 / 2 - 0.3516 / 3 + 0.2843 / 4 - 0.1036 / 5)
    a = float(polygon_area(naca4_points(jnp.array([0.0, 0.4, t, 0.0]), 400)))
    assert abs(a - exact) / exact < 1e-4
    with pytest.raises(ValueError):
        naca4_points(theta, 201)


@pytest.mark.parametrize(
    "cls,theta",
    [(CylinderChannel, None), (CylinderChannel, [0.22, 0.18, 0.045]),
     (Naca4, None), (Naca4, [0.05, 0.5, 0.2, -0.2]), (Naca4, [0.0, 0.4, 0.12, 0.0])],
)
@pytest.mark.parametrize("n", [16, 257, 1000])
def test_boundary_points_on_zero_level_set(cls, theta, n):
    g = cls() if theta is None else cls().with_theta(jnp.asarray(theta))
    bp = g.boundary_points(n)
    pts = bp(g.theta)
    assert pts.shape == (n, 3) and pts.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(pts[:, 2]), 0.0)
    assert float(jnp.max(jnp.abs(g.sdf()(pts, g.theta)))) < 1e-12


@pytest.mark.parametrize("cls", SHAPES)
def test_sdf_and_boundary_points_are_jax_differentiable(cls):
    g = cls()
    x = jnp.array([[0.3, 0.05], [0.5, 0.4], [0.1, -0.2]])
    grad = jax.grad(lambda t: jnp.sum(g.sdf()(x, t)))(g.theta)
    jac = jax.jacfwd(g.boundary_points(32))(g.theta)
    assert grad.shape == (g.space.dim,) and bool(jnp.all(jnp.isfinite(grad)))
    assert jac.shape == (32, 3, g.space.dim) and bool(jnp.all(jnp.isfinite(jac)))
    jitted = jax.jit(g.sdf())(x, g.theta)
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(g.sdf()(x, g.theta)), rtol=0,
                               atol=1e-15)


def test_patch_rules_cover_patch_names():
    rules = CylinderChannel().patch_rules("fluid")
    assert {r.name for r in rules} == set(PATCH_NAMES)
    names = {r.name for r in CylinderChannel().patch_rules("solid")}
    assert names == {"body", "front", "back"}
    assert {r.name for r in Naca4().patch_rules("solid")} == {"body", "front", "back"}
    assert Naca4().fluid_brep() is None
