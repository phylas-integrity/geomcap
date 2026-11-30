"""L2 gate 1, Eikonal: ``| |grad phi| - 1 |`` for circle, box, polygon.

Tolerances (SPEC L2): circle and box ``< 1e-8`` away from the medial axis; polygon SDF
``< 1e-6`` away from vertices.

"Away" is defined as follows (all lengths in the shape's units):

* circle (centre c, radius r): the medial axis is the single point c; points with
  ``|x - c| < 0.05 r`` are excluded.
* box (centre c, half sizes (a, b)): the medial axis lies inside the box, where
  ``q = |x - c| - (a, b)`` has two equal maximal components; interior points with
  ``|q_x - q_y| < 1e-3 min(a, b)`` are excluded. Exterior points are all kept.
* polygon (Naca4 polylines and a non-convex star): points closer than ``1e-3`` (Naca4,
  unit chord) / ``1e-3`` (star, size ~1) to any vertex are excluded. Nothing else is
  excluded: samples include points exactly on the polyline and in a thin band around it.

Samples: 10^4 per shape (fixed seeds), half uniform in a bounding box and half in a band
``|offset| <= 0.02`` along the normal of points spread over the boundary.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.diff.sdf import box_sdf, circle_sdf, polygon_sdf, resample_closed_polyline
from geomcap.shapes import naca4_points

N = 10_000
TOL_SMOOTH = 1e-8
TOL_POLY = 1e-6


def _grad_norm(fn, pts):
    g = jax.jit(jax.vmap(jax.grad(fn)))(jnp.asarray(pts))
    return np.linalg.norm(np.asarray(g), axis=-1)


def test_eikonal_circle(gate_log):
    c, r = np.array([0.2, 0.2]), 0.05
    rng = np.random.default_rng(0)
    box = rng.uniform(c - 3 * r, c + 3 * r, size=(N // 2, 2))
    ang = rng.uniform(0, 2 * np.pi, N // 2)
    rad = r + rng.uniform(-0.02, 0.02, N // 2)
    band = c + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], -1)
    pts = np.concatenate([box, band])
    keep = np.linalg.norm(pts - c, axis=-1) >= 0.05 * r
    pts = pts[keep]
    err = np.abs(_grad_norm(lambda x: circle_sdf(x, c, r), pts) - 1.0)
    ok = bool(err.max() < TOL_SMOOTH)
    gate_log(measured_max_abs=float(err.max()), tolerance=TOL_SMOOTH, passed=ok,
             n_points=int(pts.shape[0]), n_excluded=int((~keep).sum()),
             exclusion="|x - c| < 0.05 r (medial axis = centre)", center=c, r=r, seed=0)
    assert ok, err.max()


def test_eikonal_box(gate_log):
    c, hs = np.array([0.3, 0.1]), np.array([0.2, 0.05])
    rng = np.random.default_rng(1)
    pts = rng.uniform(c - 2 * hs, c + 2 * hs, size=(N, 2))
    q = np.abs(pts - c) - hs
    interior = (q[:, 0] < 0) & (q[:, 1] < 0)
    near_axis = interior & (np.abs(q[:, 0] - q[:, 1]) < 1e-3 * hs.min())
    pts = pts[~near_axis]
    err = np.abs(_grad_norm(lambda x: box_sdf(x, c, hs), pts) - 1.0)
    ok = bool(err.max() < TOL_SMOOTH)
    gate_log(measured_max_abs=float(err.max()), tolerance=TOL_SMOOTH, passed=ok,
             n_points=int(pts.shape[0]), n_excluded=int(near_axis.sum()),
             exclusion="interior points with |q_x - q_y| < 1e-3 min(half_size)",
             center=c, half_size=hs, seed=1)
    assert ok, err.max()


def _star(n_tips=7):
    k = np.arange(2 * n_tips)
    rad = np.where(k % 2 == 0, 1.0, 0.45)
    a = np.pi * k / n_tips
    return np.stack([rad * np.cos(a), rad * np.sin(a)], -1)


POLYS = {
    "naca2412_a0": lambda: np.asarray(naca4_points(jnp.array([0.02, 0.4, 0.12, 0.0]), 200)),
    "naca6315_a0.3": lambda: np.asarray(naca4_points(jnp.array([0.06, 0.3, 0.15, 0.3]), 200)),
    "star7": _star,
}


@pytest.mark.parametrize("name", list(POLYS))
def test_eikonal_polygon(name, gate_log):
    verts = POLYS[name]()
    rng = np.random.default_rng(2)
    lo, hi = verts.min(0) - 0.2, verts.max(0) + 0.2
    box = rng.uniform(lo, hi, size=(N // 2, 2))
    # band around the polyline: points on it, offset along the local segment normal
    on = np.asarray(resample_closed_polyline(jnp.asarray(verts), N // 2))
    seg_dir = np.roll(on, -1, 0) - np.roll(on, 1, 0)
    nrm = np.stack([seg_dir[:, 1], -seg_dir[:, 0]], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    off = rng.uniform(-0.02, 0.02, N // 2)
    off[::10] = 0.0  # exactly on the polyline
    pts = np.concatenate([box, on + off[:, None] * nrm])
    dv = np.min(np.linalg.norm(pts[:, None, :] - verts[None], axis=-1), axis=-1)
    keep = dv >= 1e-3
    pts = pts[keep]
    vj = jnp.asarray(verts)
    err = np.abs(_grad_norm(lambda x: polygon_sdf(x, vj), pts) - 1.0)
    ok = bool(err.max() < TOL_POLY)
    gate_log(measured_max_abs=float(err.max()), tolerance=TOL_POLY, passed=ok,
             n_points=int(pts.shape[0]), n_excluded=int((~keep).sum()),
             n_vertices=int(verts.shape[0]),
             exclusion="distance to nearest vertex < 1e-3", seed=2)
    assert ok, err.max()
