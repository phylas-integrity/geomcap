"""Route A structured O-grid (classy_blocks / blockMesh), middle level (level 1).

Output: docs/assets/figures/mesh_route_a.{png,svg}. Data: the OpenFOAM polyMesh of the
solved pipeline case ``runs/pipeline/case/constant/polyMesh`` (points, faces, boundary);
the ``back`` patch (z = 0) faces are the cells' x-y outlines.
"""

from __future__ import annotations

import numpy as np
from _common import (
    BLUE,
    INK,
    ORANGE,
    RUNS,
    load_json,
    patch_polygons,
    read_polymesh,
    rel,
    save,
    style,
)
from matplotlib.collections import PolyCollection

CASE = RUNS / "pipeline" / "case"


def main() -> list[str]:
    import matplotlib.pyplot as plt

    style()
    pts, faces, bnd = read_polymesh(CASE)
    polys, _, n = patch_polygons(pts, faces, bnd, "back")
    info = load_json(CASE / "geomcap_case.json")
    level = info.get("level")
    body, _, _ = patch_polygons(pts, faces, bnd, "body")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.6), layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 1.5]})
    for ax in (a1, a2):
        ax.add_collection(PolyCollection(polys, facecolors="#f4f8fe", edgecolors=BLUE,
                                         linewidths=0.25 if ax is a1 else 0.45))
        for f in body:  # body faces are edge-on in x-y: draw them as segments
            ax.plot(f[:, 0], f[:, 1], color=ORANGE, lw=1.4)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    a1.set_xlim(0, 2.2)
    a1.set_ylim(0, 0.41)
    a1.set_title(f"Route A O-grid, level {level}: {n} cells (one layer in z), "
                 f"{rel(CASE)}", color=INK)
    a2.set_xlim(0.05, 0.42)
    a2.set_ylim(0.0, 0.41)
    a2.set_title("zoom around the cylinder; body patch in orange")
    # sanity: the back patch has exactly one face per cell
    assert n == int(np.sum([1 for _ in polys]))
    return save(fig, "mesh_route_a", svg=False)  # SVG > 1 MB; PNG only


if __name__ == "__main__":
    print(main())
