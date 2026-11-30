"""Unit tests for L2 additions to ``geomcap.diff`` (not SPEC gates): smooth booleans,
half-space, transforms, chunked polygon SDF, indicator, normals."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from geomcap.diff import indicator as ind
from geomcap.diff import sdf
from geomcap.diff import velocity as vel
from geomcap.shapes import naca4_points

RNG = np.random.default_rng(11)
X = jnp.asarray(RNG.uniform(-1.5, 1.5, size=(3000, 2)))


def test_smooth_booleans_reduce_to_sharp_outside_blend():
    a = sdf.circle_sdf(X, (0.0, 0.0), 0.6)
    b = sdf.box_sdf(X, (0.5, 0.0), (0.4, 0.3))
    k = 0.1
    far = np.abs(np.asarray(a - b)) >= k
    for smooth, sharp in ((sdf.smooth_union, sdf.union),
                          (sdf.smooth_intersection, sdf.intersection)):
        s, h = np.asarray(smooth(a, b, k)), np.asarray(sharp(a, b))
        np.testing.assert_allclose(s[far], h[far], rtol=0, atol=1e-15)
        assert np.all(np.abs(s - h) <= k / 4 + 1e-15)
    far_d = np.abs(np.asarray(a + b)) >= k  # difference blends a with -b
    np.testing.assert_allclose(np.asarray(sdf.smooth_difference(a, b, k))[far_d],
                               np.asarray(sdf.difference(a, b))[far_d], rtol=0, atol=1e-15)
    su = sdf.smooth_union(a, b, k)
    assert np.all(np.asarray(su) <= np.asarray(sdf.union(a, b)) + 1e-15)


def test_smooth_union_is_c1():
    f = jax.grad(lambda t: sdf.smooth_union(t, 0.0, 0.2))
    left, right = float(f(0.2 - 1e-12)), float(f(0.2 + 1e-12))
    assert abs(left - right) < 1e-9


def test_halfspace():
    phi = np.asarray(sdf.halfspace_sdf(X, (0.1, 0.2), (3.0, 4.0)))
    expected = ((np.asarray(X) - [0.1, 0.2]) @ np.array([0.6, 0.8]))
    np.testing.assert_allclose(phi, expected, rtol=0, atol=1e-15)


def test_rigid_transforms_match_moved_shape():
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]])
    ang, ctr, off = 0.37, np.array([0.2, -0.1]), np.array([0.3, 0.4])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    moved = (verts - ctr) @ R.T + ctr + off
    direct = sdf.polygon_sdf(X, jnp.asarray(moved))
    local = sdf.rotate(sdf.translate(X, off), ang, center=ctr)
    via = sdf.polygon_sdf(local, jnp.asarray(verts))
    np.testing.assert_allclose(np.asarray(via), np.asarray(direct), rtol=0, atol=1e-14)


def test_translate_keeps_z():
    x3 = jnp.array([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(np.asarray(sdf.translate(x3, (1.0, 1.0))), [[0.0, 1.0, 3.0]])


def test_scale_sdf():
    f = sdf.scale_sdf(lambda x: sdf.circle_sdf(x, (0.0, 0.0), 1.0), 0.25)
    np.testing.assert_allclose(np.asarray(f(X)),
                               np.asarray(sdf.circle_sdf(X, (0.0, 0.0), 0.25)), atol=1e-15)


def test_polygon_chunking_is_exact_and_differentiable():
    verts = naca4_points(jnp.array([0.02, 0.4, 0.12, 0.1]), 200)
    full = sdf.polygon_sdf(X, verts, chunk=10_000)
    chunked = sdf.polygon_sdf(X, verts, chunk=256)
    np.testing.assert_allclose(np.asarray(full), np.asarray(chunked), rtol=0, atol=1e-15)
    g1 = jax.grad(lambda v: jnp.sum(sdf.polygon_sdf(X, v, chunk=10_000)))(verts)
    g2 = jax.grad(lambda v: jnp.sum(sdf.polygon_sdf(X, v, chunk=256)))(verts)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), rtol=0, atol=1e-12)


def test_polygon_sign_matches_even_odd():
    """The segment-interior sign rule (L2-001) agrees with even-odd for simple polygons."""
    verts = np.asarray(naca4_points(jnp.array([0.06, 0.3, 0.15, 0.25]), 200))
    for v in (verts, verts[::-1]):  # both orientations
        phi = np.asarray(sdf.polygon_sdf(X, jnp.asarray(v)))
        a, b = v, np.roll(v, -1, 0)
        px, py = np.asarray(X)[:, :1], np.asarray(X)[:, 1:]
        straddle = (a[:, 1] > py) != (b[:, 1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = a[:, 0] + (b[:, 0] - a[:, 0]) * (py - a[:, 1]) / (b[:, 1] - a[:, 1])
        inside = (np.sum(straddle & (px < xc), -1) % 2) == 1
        assert np.array_equal(phi < 0, inside)


def test_indicator_values():
    assert ind.default_eps(0.01) == 0.015
    np.testing.assert_allclose(np.asarray(ind.indicator(jnp.array([-1.0, 0.0, 1.0]), 0.01)),
                               [1.0, 0.5, 0.0], atol=1e-15)
    phi = lambda x, t: sdf.circle_sdf(x, t[:2], t[2])  # noqa: E731
    c = ind.chi(phi, X, jnp.array([0.0, 0.0, 0.5]), 0.05)
    assert c.shape == X.shape[:-1]


def test_normals_unit_and_planar():
    phi = lambda x, t: sdf.circle_sdf(x, t[:2], t[2])  # noqa: E731
    pts = jnp.asarray(RNG.uniform(-1, 1, size=(50, 3)))
    n = np.asarray(vel.normals(phi, pts, jnp.array([0.1, 0.0, 0.5])))
    np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-14)
    assert np.all(n[:, 2] == 0.0)
