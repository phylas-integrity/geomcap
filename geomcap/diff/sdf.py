"""Pure-JAX signed distance primitives (owner: L2 from Phase 1; seeded by the architect).

Allowed imports in ``geomcap/diff/**``: jax, numpy, the standard library, geomcap.diff
(and the root ``geomcap`` package for x64). Enforced by tests/contract/test_import_isolation.

Sign convention: negative inside the solid, positive outside. All functions take points
``x`` of shape ``(..., D)`` with ``D >= 2`` and use only ``x[..., 0]`` and ``x[..., 1]``;
they return shape ``x.shape[:-1]``, float64.

FROZEN signatures (L2 may add functions and keyword-only options, not change these):

    safe_norm(v, axis=-1) -> Array
    circle_sdf(x, center, r) -> Array
    box_sdf(x, center, half_size) -> Array
    polygon_sdf(x, vertices) -> Array
    union(a, b) -> Array
    intersection(a, b) -> Array
    difference(a, b) -> Array
    polygon_area(vertices) -> Array
    resample_closed_polyline(vertices, n) -> Array

Added by L2 (Phase 1): ``polygon_sdf(..., *, chunk=None)``, ``cylinder_sdf``,
``halfspace_sdf``, ``smooth_union/intersection/difference(a, b, k)``, ``translate``,
``rotate``, ``scale_sdf``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import geomcap  # noqa: F401  (enables x64)


def safe_norm(v, axis: int = -1):
    """Euclidean norm with a finite (zero) gradient at ``v = 0``; exact value elsewhere."""
    v = jnp.asarray(v, dtype=jnp.float64)
    s = jnp.sum(v * v, axis=axis)
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


def _xy(x):
    x = jnp.asarray(x, dtype=jnp.float64)
    if x.shape[-1] < 2:
        raise ValueError(f"points need >= 2 coordinates, got shape {x.shape}")
    return x[..., :2]


def circle_sdf(x, center, r):
    """Exact SDF of the disc ``|p - center| <= r``. ``center`` shape (2,)."""
    p = _xy(x) - jnp.asarray(center, dtype=jnp.float64)[:2]
    return safe_norm(p) - r


def box_sdf(x, center, half_size):
    """Exact SDF of the axis-aligned box ``|p - center| <= half_size`` (componentwise)."""
    q = jnp.abs(_xy(x) - jnp.asarray(center, dtype=jnp.float64)[:2]) - jnp.asarray(
        half_size, dtype=jnp.float64
    )[:2]
    outside = safe_norm(jnp.maximum(q, 0.0))
    inside = jnp.minimum(jnp.maximum(q[..., 0], q[..., 1]), 0.0)
    return outside + inside


#: Default number of query points per chunk in ``polygon_sdf`` (memory ~ chunk * M * 8 B
#: per temporary array).
POLYGON_CHUNK: int = 2048


def _polygon_sdf_flat(p, a, orient):
    """``p`` (N, 2) query points, ``a`` (M, 2) vertices -> (N,) signed distances."""
    b = jnp.roll(a, -1, axis=0)
    e = b - a  # (M, 2)
    w = p[:, None, :] - a  # (N, M, 2)
    ee = jnp.sum(e * e, axis=-1)
    t_raw = jnp.sum(w * e, axis=-1) / jnp.where(ee > 0, ee, 1.0)
    t = jnp.clip(t_raw, 0.0, 1.0)
    d = w - t[..., None] * e
    d2_all = jnp.sum(d * d, axis=-1)  # (N, M)
    k = jnp.argmin(d2_all, axis=-1)  # nearest segment
    d2 = jnp.take_along_axis(d2_all, k[:, None], axis=-1)[:, 0]
    dist = jnp.where(d2 > 0, jnp.sqrt(jnp.where(d2 > 0, d2, 1.0)), 0.0)

    # Even-odd sign (used in vertex regions, i.e. when the foot point is a vertex).
    px, py = p[:, 0:1], p[:, 1:2]
    ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    straddle = (ay > py) != (by > py)
    dy = by - ay
    xc = ax + (bx - ax) * (py - ay) / jnp.where(dy != 0, dy, 1.0)
    crossings = jnp.sum(straddle & (px < xc), axis=-1)
    inside = (crossings % 2) == 1
    vertex_branch = jnp.where(inside, -dist, dist)

    # Segment-interior branch: signed perpendicular distance to the nearest segment's line.
    # Smooth through phi = 0, so grad_x phi is the exact unit normal ON the polyline.
    ek = e[k]  # (N, 2)
    wk = jnp.take_along_axis(w, k[:, None, None], axis=1)[:, 0, :]
    tk = jnp.take_along_axis(t_raw, k[:, None], axis=-1)[:, 0]
    eek = ee[k]
    cross = ek[:, 0] * wk[:, 1] - ek[:, 1] * wk[:, 0]
    perp = -orient * cross / jnp.sqrt(jnp.where(eek > 0, eek, 1.0))
    interior = (tk > 0.0) & (tk < 1.0) & (eek > 0)
    return jnp.where(interior, perp, vertex_branch)


def polygon_sdf(x, vertices, *, chunk: int | None = None):
    """Exact signed distance to the closed polyline through ``vertices`` (shape (M, 2)).

    The last vertex connects back to the first; do not repeat the first vertex. The
    magnitude is the minimum point-segment distance. Sign: when the nearest point is
    interior to a segment, phi is the signed perpendicular distance to that segment's
    line, oriented by the polygon's orientation (sign of the shoelace area), which is
    smooth across phi = 0 and gives the exact unit normal on the polyline; when the
    nearest point is a vertex, the sign comes from the even-odd crossing rule. For a
    simple polygon both rules agree (L2-001). Negative inside.

    Differentiable in ``x`` and ``vertices`` almost everywhere (kinks only on the medial
    axis). Query points are processed in chunks of ``chunk`` (default
    ``POLYGON_CHUNK``) with ``lax.map``, so peak memory is O(chunk * M), not O(N * M).
    """
    xy = _xy(x)
    a = jnp.asarray(vertices, dtype=jnp.float64)[:, :2]
    orient = jnp.sign(jax.lax.stop_gradient(polygon_area(a)))
    orient = jnp.where(orient == 0, 1.0, orient)
    lead = xy.shape[:-1]
    p = xy.reshape(-1, 2)
    n = p.shape[0]
    c = POLYGON_CHUNK if chunk is None else int(chunk)
    if n <= c:
        out = _polygon_sdf_flat(p, a, orient)
    else:
        nc = -(-n // c)
        pad = nc * c - n
        pp = jnp.concatenate([p, jnp.broadcast_to(p[:1], (pad, 2))], axis=0)
        out = jax.lax.map(lambda q: _polygon_sdf_flat(q, a, orient), pp.reshape(nc, c, 2))
        out = out.reshape(-1)[:n]
    return out.reshape(lead)


def cylinder_sdf(x, center, r):
    """SDF of the infinite cylinder along z with axis through ``center`` (x-y), radius
    ``r``. Identical to ``circle_sdf`` (the 2D cross-section); points may be (..., 3)."""
    return circle_sdf(x, center, r)


def halfspace_sdf(x, point, normal):
    """Exact SDF of the half-plane ``{p : (p - point) . n <= 0}``, ``n = normal/|normal|``
    (the solid lies on the side opposite to ``normal``)."""
    nv = jnp.asarray(normal, dtype=jnp.float64)[:2]
    nv = nv / safe_norm(nv)
    return jnp.sum((_xy(x) - jnp.asarray(point, dtype=jnp.float64)[:2]) * nv, axis=-1)


def union(a, b):
    """Union of solids: ``min(a, b)`` (exact outside, bound inside)."""
    return jnp.minimum(a, b)


def intersection(a, b):
    """Intersection of solids: ``max(a, b)``."""
    return jnp.maximum(a, b)


def difference(a, b):
    """Solid ``a`` minus solid ``b``: ``max(a, -b)``."""
    return jnp.maximum(a, -b)


def polygon_area(vertices):
    """Signed shoelace area of a closed polyline (positive for counter-clockwise)."""
    v = jnp.asarray(vertices, dtype=jnp.float64)[:, :2]
    w = jnp.roll(v, -1, axis=0)
    return 0.5 * jnp.sum(v[:, 0] * w[:, 1] - w[:, 0] * v[:, 1])


def resample_closed_polyline(vertices, n: int):
    """``n`` points equally spaced in arc length along the closed polyline, starting at
    ``vertices[0]`` and following vertex order. Every output point lies exactly on a
    segment of the input polyline. Differentiable in ``vertices`` (segment selection is
    piecewise constant). Returns shape ``(n, 2)``."""
    v = jnp.asarray(vertices, dtype=jnp.float64)[:, :2]
    w = jnp.roll(v, -1, axis=0)
    seg = safe_norm(w - v)
    cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(seg)])
    total = cum[-1]
    s = total * jnp.arange(n, dtype=jnp.float64) / n
    idx = jnp.clip(jnp.searchsorted(cum, s, side="right") - 1, 0, v.shape[0] - 1)
    t = (s - cum[idx]) / jnp.where(seg[idx] > 0, seg[idx], 1.0)
    return v[idx] + t[:, None] * (w[idx] - v[idx])


# --- smooth booleans (blend radius k > 0) ---------------------------------------------------
def smooth_union(a, b, k):
    """Polynomial smooth minimum with blend radius ``k`` (Quilez): equals ``min(a, b)`` when
    ``|a - b| >= k``; inside the blend it lies below the min by at most ``k / 4``. C^1."""
    hh = jnp.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * hh - k * hh * (1.0 - hh)


def smooth_intersection(a, b, k):
    """Smooth ``max(a, b)``, blend radius ``k``: ``-smooth_union(-a, -b, k)``."""
    return -smooth_union(-a, -b, k)


def smooth_difference(a, b, k):
    """Smooth ``a`` minus ``b``: ``smooth_intersection(a, -b, k)``."""
    return smooth_intersection(a, -b, k)


# --- transforms ------------------------------------------------------------------------------
# Rigid transforms act on the query points (inverse map into the shape's local frame), so the
# distance property is preserved. Uniform scaling must rescale the value (``scale_sdf``).
def translate(x, offset):
    """Local coordinates of ``x`` for a shape translated by ``offset`` (x-y): ``x - offset``.
    Use as ``sdf(translate(x, t), ...)``. Extra coordinates (z) pass through unchanged."""
    x = jnp.asarray(x, dtype=jnp.float64)
    o = jnp.asarray(offset, dtype=jnp.float64)[:2]
    return x.at[..., :2].add(-o)


def rotate(x, angle, center=(0.0, 0.0)):
    """Local coordinates of ``x`` for a shape rotated by ``angle`` (radians, CCW positive)
    about ``center``: the inverse rotation (by ``-angle``) applied to ``x``."""
    x = jnp.asarray(x, dtype=jnp.float64)
    c = jnp.asarray(center, dtype=jnp.float64)[:2]
    q = x[..., :2] - c
    ca, sa = jnp.cos(angle), jnp.sin(angle)
    loc = jnp.stack([ca * q[..., 0] + sa * q[..., 1], -sa * q[..., 0] + ca * q[..., 1]], -1)
    return x.at[..., :2].set(loc + c)


def scale_sdf(sdf_fn, s):
    """SDF of a shape uniformly scaled by ``s > 0`` about the origin: ``s * f(x / s)``."""

    def f(x, *args, **kw):
        x = jnp.asarray(x, dtype=jnp.float64)
        return s * sdf_fn(x.at[..., :2].divide(s), *args, **kw)

    return f
