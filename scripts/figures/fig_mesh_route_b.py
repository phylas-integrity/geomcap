"""Route B snappyHexMesh mesh around NACA 2412 (meshed and checkMesh-clean, not solved).

Output: docs/assets/figures/mesh_route_b.{png,svg}. Data: the OpenFOAM polyMesh of the L4
gate case ``runs/test/l4/gate/mesh_B_L1/constant/polyMesh`` (``back`` patch faces in x-y,
``body`` patch faces drawn edge-on).
"""

from __future__ import annotations

from _common import BLUE, ORANGE, RUNS, load_json, patch_polygons, read_polymesh, rel, save, style
from matplotlib.collections import PolyCollection

CASE = RUNS / "test" / "l4" / "gate" / "mesh_B_L1"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    pts, faces, bnd = read_polymesh(CASE)
    info = load_json(CASE / "geomcap_case.json")
    back = min(("back", "front"), key=lambda p: float(
        pts[faces[int(bnd[p]["startFace"])]][:, 2].mean()))
    polys, _, n = patch_polygons(pts, faces, bnd, back)
    body, _, _ = patch_polygons(pts, faces, bnd, "body")
    xy = pts[:, :2]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, lw in ((a1, 0.25), (a2, 0.5)):
        ax.add_collection(PolyCollection(polys, facecolors="#f4f8fe", edgecolors=BLUE,
                                         linewidths=lw))
        for f in body:
            ax.plot(f[:, 0], f[:, 1], color=ORANGE, lw=1.4)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    a1.set_xlim(xy[:, 0].min(), xy[:, 0].max())
    a1.set_ylim(xy[:, 1].min(), xy[:, 1].max())
    a1.set_title(f"Route B, {info['geometry']} θ = {tuple(info['theta'])}, level "
                 f"{info['level']}: {n} cells")
    a2.set_xlim(-0.15, 1.15)
    a2.set_ylim(-0.4, 0.4)
    a2.set_title(f"zoom; body patch in orange ({rel(CASE)})", fontsize=9)
    return save(fig, "mesh_route_b", svg=False)  # SVG > 1 MB; PNG only


if __name__ == "__main__":
    print(main())
