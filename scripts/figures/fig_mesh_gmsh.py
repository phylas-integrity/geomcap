"""Gmsh tetrahedral fluid mesh of CylinderChannel: surface patch and a volume slice.

Output: docs/assets/figures/mesh_gmsh.{png,svg}. Data: ``runs/pipeline/fluid_volume.msh``
(written by ``examples/run_pipeline.py``, h from ``runs/pipeline/manifest.json``), read with
``geomcap.core.mesh.read_mesh``. Left: triangles of the ``back`` patch (z = 0). Right: the
cut of every tetrahedron by the plane z = w/2 (exact tet/plane intersection polygons).
"""

from __future__ import annotations

import numpy as np
from _common import BLUE, ORANGE, RUNS, load_json, need, rel, save, style
from matplotlib.collections import PolyCollection

from geomcap.core.mesh import read_mesh

MSH = RUNS / "pipeline" / "fluid_volume.msh"
MANIFEST = RUNS / "pipeline" / "manifest.json"
BOX = (0.08, 0.34, 0.08, 0.32)  # x0, x1, y0, y1 of the zoom (m)
EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def tet_plane_cut(P, tets, z0):
    """Polygons (3 or 4 vertices, x-y) where the plane z = z0 cuts each tetrahedron."""
    z = P[tets][:, :, 2] - z0
    cut = (z.min(axis=1) < 0) & (z.max(axis=1) > 0)
    T, Z = tets[cut], z[cut]
    out = []
    X = P[T]  # (m, 4, 3)
    pts = np.full((T.shape[0], 6, 2), np.nan)
    for k, (a, b) in enumerate(EDGES):
        za, zb = Z[:, a], Z[:, b]
        s = (za * zb) < 0
        t = za[s] / (za[s] - zb[s])
        pts[s, k] = X[s, a, :2] + t[:, None] * (X[s, b, :2] - X[s, a, :2])
    for poly in pts:
        q = poly[~np.isnan(poly[:, 0])]
        c = q.mean(axis=0)
        q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
        out.append(q)
    return out


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    man = load_json(MANIFEST)
    mesh = read_mesh(need(MSH))
    P = np.asarray(mesh.points)
    tets = np.asarray(mesh.cells["tetra"])
    w = float(man["w"])
    x0, x1, y0, y1 = BOX
    m = 0.02
    cen = P[tets].mean(axis=1)
    near = (cen[:, 0] > x0 - m) & (cen[:, 0] < x1 + m) & (cen[:, 1] > y0 - m) & (cen[:, 1] < y1 + m)
    cut = tet_plane_cut(P, tets[near], 0.5 * w)

    back = np.asarray(mesh.patches["back"]["triangle"])
    bc = P[back].mean(axis=1)
    sel = (bc[:, 0] > x0 - m) & (bc[:, 0] < x1 + m) & (bc[:, 1] > y0 - m) & (bc[:, 1] < y1 + m)
    tri = [P[t][:, :2] for t in back[sel]]
    body = np.asarray(mesh.patches["body"]["triangle"])
    bp = P[np.unique(body)]
    ang = np.arctan2(bp[:, 1] - 0.2, bp[:, 0] - 0.2)
    ring = bp[np.argsort(ang)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.9), layout="constrained")
    a1.add_collection(PolyCollection(tri, facecolors="#f4f8fe", edgecolors=BLUE, linewidths=0.3))
    a2.add_collection(PolyCollection(cut, facecolors="#f4f8fe", edgecolors=BLUE, linewidths=0.3))
    for ax in (a1, a2):
        ax.plot(np.r_[ring[:, 0], ring[:1, 0]], np.r_[ring[:, 1], ring[:1, 1]], color=ORANGE,
                lw=1.2)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    n_tet = tets.shape[0]
    a1.set_title(f"back patch (z = 0) triangles, h = {man['h']} m\n{rel(MSH)}: "
                 f"{n_tet} tets, {P.shape[0]} points", fontsize=9.5)
    a2.set_title(f"volume slice: {len(cut)} tetrahedra cut by z = w/2 = {0.5 * w} m "
                 "(in this window)\nbody patch outline (through its nodes) in orange", fontsize=9.5)
    return save(fig, "mesh_gmsh", svg=False)


if __name__ == "__main__":
    print(main())
