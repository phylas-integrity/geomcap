"""L2 gate 5, cross-check with L1: ``max |phi(x) - d(x)| < h / 10`` on 10^4 sample points,
for both shapes at 3 values of theta.

* ``phi`` = ``geometry.sdf()`` (pure JAX, this lane).
* ``d`` = signed distance to the OCCT tessellation of L1's solid (``geometry.brep()``,
  i.e. ``geomcap.cad.build``). The solid is meshed with OCP ``BRepMesh_IncrementalMesh``.
  The boundary polyline of the z = 0 cross-section is the set of boundary edges of the
  triangulation of the planar back face (all nodes at z = 0), ordered into a loop.
  ``d`` is computed here in NumPy, independently of ``geomcap.diff``: the magnitude is the
  minimum point-segment distance, and the sign comes from the even-odd rule, negative
  inside (``SDF_INSIDE_SIGN``).
* ``h`` = ``geometry.default_h`` (CylinderChannel 0.005 m, Naca4 0.01 chord).
* "Tessellation at size h" (L2-004): absolute linear deflection ``h / 20`` and angular
  deflection 0.5 rad. The OCCT chord error then stays below h/20, which leaves half the
  h/10 budget for any real CAD-vs-SDF mismatch (centre, radius, alpha sign, orientation,
  scale). The value at linear deflection ``h`` (the contract's STL meaning of h) is logged
  for information only.
* Samples (seed 5): 5000 uniform in the bounding box of the section grown by 2h, and
  5000 within +-h of the boundary along the normal.

L1 is implemented, so any L1 exception (including NotImplementedError) fails this gate;
there is no PENDING-DEPENDENCY skip (verifier F4.2, docs/decisions/continue.md C-002).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from geomcap.core.types import SDF_INSIDE_SIGN
from geomcap.shapes import CylinderChannel, Naca4

N = 10_000
LIN_DEFL_PER_H = 1.0 / 20.0
ANG_DEFL = 0.5

CASES = [
    ("cylinder_channel", CylinderChannel, (0.2, 0.2, 0.05)),
    ("cylinder_channel", CylinderChannel, (0.16, 0.24, 0.041)),
    ("cylinder_channel", CylinderChannel, (0.247, 0.153, 0.059)),
    ("naca4", Naca4, (0.02, 0.4, 0.12, 0.0)),
    ("naca4", Naca4, (0.06, 0.3, 0.15, 0.25)),
    ("naca4", Naca4, (0.0, 0.5, 0.09, -0.3)),
]


def _z0_polyline(solid, lin_defl: float, ang_defl: float) -> np.ndarray:
    """Ordered (M, 2) loop of the z = 0 face's triangulation boundary."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    def _to_face(sh):
        cast = getattr(TopoDS, "Face_s", None) or TopoDS.Face
        return cast(sh)

    shape = solid.wrapped if hasattr(solid, "wrapped") else solid
    BRepTools.Clean_s(shape)
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, False).Perform()
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    loops = []
    while exp.More():
        face = _to_face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        exp.Next()
        if tri is None:
            continue
        trsf = loc.Transformation()
        nodes = np.array([[c for c in (lambda q: (q.X(), q.Y(), q.Z()))(
            tri.Node(i).Transformed(trsf))] for i in range(1, tri.NbNodes() + 1)])
        if np.abs(nodes[:, 2]).max() > 1e-9:
            continue
        tris = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
        uniq, cnt = np.unique(edges, axis=0, return_counts=True)
        bnd = uniq[cnt == 1]
        nbr: dict[int, list[int]] = {}
        for a, b in bnd:
            nbr.setdefault(int(a), []).append(int(b))
            nbr.setdefault(int(b), []).append(int(a))
        assert all(len(v) == 2 for v in nbr.values()), "z=0 face boundary is not one loop"
        start = int(bnd[0, 0])
        order, prev, cur = [start], -1, start
        while True:
            nxt = nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1]
            if nxt == start:
                break
            order.append(nxt)
            prev, cur = cur, nxt
        assert len(order) == len(nbr), "z=0 face boundary has more than one loop"
        loops.append(nodes[order, :2])
    assert len(loops) == 1, f"expected one z=0 face, found {len(loops)}"
    return loops[0]


def _signed_distance_np(x: np.ndarray, poly: np.ndarray, chunk: int = 1000) -> np.ndarray:
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    ee = np.sum(e * e, axis=-1)
    out = np.empty(x.shape[0])
    for s in range(0, x.shape[0], chunk):
        p = x[s:s + chunk, None, :]
        w = p - a
        t = np.clip(np.sum(w * e, -1) / ee, 0.0, 1.0)
        dist = np.sqrt(np.min(np.sum((w - t[..., None] * e) ** 2, -1), -1))
        px, py = p[..., 0], p[..., 1]
        straddle = (a[:, 1] > py) != (b[:, 1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = a[:, 0] + e[:, 0] * (py - a[:, 1]) / e[:, 1]
        inside = (np.sum(straddle & (px < xc), -1) % 2) == 1
        out[s:s + chunk] = np.where(inside, SDF_INSIDE_SIGN * dist, -SDF_INSIDE_SIGN * dist)
    return out


def _samples(poly: np.ndarray, h: float, rng) -> np.ndarray:
    lo, hi = poly.min(0) - 2 * h, poly.max(0) + 2 * h
    box = rng.uniform(lo, hi, size=(N // 2, 2))
    seg = rng.integers(0, poly.shape[0], N // 2)
    a, b = poly[seg], np.roll(poly, -1, 0)[seg]
    t = rng.uniform(0, 1, N // 2)[:, None]
    e = b - a
    nrm = np.stack([e[:, 1], -e[:, 0]], -1) / np.linalg.norm(e, axis=-1, keepdims=True)
    band = a + t * e + rng.uniform(-h, h, N // 2)[:, None] * nrm
    return np.concatenate([box, band])


@pytest.mark.parametrize("name,cls,theta", CASES,
                         ids=[f"{c[0]}_{'_'.join(map(str, c[2]))}" for c in CASES])
def test_sdf_matches_occt_tessellation(name, cls, theta, gate_log):
    g = cls(theta=jnp.array(theta))
    h = float(g.default_h)
    solid = g.brep()  # L1 errors fail the gate (no skip; verifier F4.2)
    poly = _z0_polyline(solid, LIN_DEFL_PER_H * h, ANG_DEFL)
    x = _samples(poly, h, np.random.default_rng(5))
    phi = np.asarray(g.sdf()(jnp.asarray(x), g.theta))
    d = _signed_distance_np(x, poly)
    err = float(np.max(np.abs(phi - d)))
    sign_mismatch = int(np.sum(np.sign(phi) != np.sign(d)))
    seglen = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=-1)
    # informational: deflection = h (contract STL meaning of h); not asserted
    poly_h = _z0_polyline(cls(theta=jnp.array(theta)).brep(), h, ANG_DEFL)
    err_h = float(np.max(np.abs(phi - _signed_distance_np(x, poly_h))))
    tol = h / 10
    ok = err < tol
    gate_log(shape=name, theta=theta, h=h, tolerance=tol, measured_max_abs=err, passed=ok,
             n_samples=int(x.shape[0]), seed=5, linear_deflection=LIN_DEFL_PER_H * h,
             angular_deflection=ANG_DEFL, n_polyline=int(poly.shape[0]),
             max_segment_length=float(seglen.max()), sign_mismatches=sign_mismatch,
             info_linear_deflection_h=dict(measured_max_abs=err_h,
                                           n_polyline=int(poly_h.shape[0])))
    assert ok, (err, tol)
