"""Pressure and velocity magnitude around the cylinder, converged nominal Route A case.

Output: docs/assets/figures/flow_field.{png,svg}. Data: ``runs/pipeline/case`` (level 1,
8960 cells): internal fields ``p`` (kinematic, m^2/s^2) and ``U`` (m/s) from the last time
directory, cell centres from ``constant/polyMesh`` (centroid of each cell's ``back``-patch
face, i.e. the cell centre projected on z = 0). Plotted with ``tricontourf`` on the cell
centres; triangles whose centroid lies inside the cylinder are masked.
"""

from __future__ import annotations

import numpy as np
from _common import (
    INK,
    RUNS,
    SEQ,
    SEQ_ORANGE,
    latest_time_dir,
    load_json,
    need,
    patch_polygons,
    read_polymesh,
    rel,
    save,
    style,
)
from matplotlib.tri import Triangulation

CASE = RUNS / "pipeline" / "case"


def polygon_centroid(q):
    x, y = q[:, 0], q[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cr = x * ys - xs * y
    a = cr.sum() / 2
    return np.array([((x + xs) * cr).sum() / (6 * a), ((y + ys) * cr).sum() / (6 * a)])


def main() -> list[str]:
    import matplotlib.pyplot as plt
    from foamlib import FoamFieldFile, FoamFile

    style()
    res = load_json(CASE / "geomcap_result.json")
    info = load_json(CASE / "geomcap_case.json")
    cx, cy, r = info["theta"]
    pts, faces, bnd = read_polymesh(CASE)
    polys, start, n = patch_polygons(pts, faces, bnd, "back")
    owner = np.asarray(FoamFile(need(CASE / "constant" / "polyMesh" / "owner"))[None],
                       dtype=np.int64)
    cells = owner[start:start + n]
    cen = np.empty((int(owner.max()) + 1, 2))
    cen[cells] = np.array([polygon_centroid(q) for q in polys])
    tdir = latest_time_dir(CASE, "p")
    p = np.asarray(FoamFieldFile(need(tdir / "p")).internal_field, dtype=np.float64)
    U = np.asarray(FoamFieldFile(need(tdir / "U")).internal_field, dtype=np.float64)
    umag = np.linalg.norm(U, axis=1)
    assert p.shape[0] == cen.shape[0] == umag.shape[0]

    tri = Triangulation(cen[:, 0], cen[:, 1])
    tc = cen[tri.triangles].mean(axis=1)
    tri.set_mask((tc[:, 0] - cx) ** 2 + (tc[:, 1] - cy) ** 2 < r ** 2)
    th = np.linspace(0, 2 * np.pi, 200)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), layout="constrained")
    c1 = axes[0].tricontourf(tri, p, levels=40, cmap=SEQ_ORANGE)
    axes[0].tricontour(tri, p, levels=[0.0], colors=INK, linewidths=0.6, linestyles="--")
    fig.colorbar(c1, ax=axes[0], pad=0.01, ticks=plt.MaxNLocator(6)).set_label(
        "p (kinematic, m²/s²)")
    c2 = axes[1].tricontourf(tri, umag, levels=40, cmap=SEQ)
    axes[1].tricontour(tri, umag, levels=[0.05, 0.1, 0.2, 0.3], colors="white",
                       linewidths=0.5)
    fig.colorbar(c2, ax=axes[1], pad=0.01).set_label("|U| (m/s)")
    for ax in axes:
        ax.fill(cx + r * np.cos(th), cy + r * np.sin(th), color="#d9d9d9", ec=INK, lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlim(0, 2.2)
        ax.set_ylim(0, 0.41)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    axes[0].set_title(
        f"Pressure p, steady laminar simpleFoam, Re = 20, Route A level {info['level']} "
        f"({res['n_cells']} cells), C_D = {res['C_D']:.6f}, C_L = {res['C_L']:.6f}, "
        f"{res['iterations']} iterations; p = 0 dashed", fontsize=9.5)
    axes[1].set_title(f"Velocity magnitude |U| (contours 0.05, 0.1, 0.2, 0.3 m/s); fields "
                      f"from {rel(tdir)}", fontsize=9.5)
    return save(fig, "flow_field", svg=False)  # SVG > 1 MB; PNG only


if __name__ == "__main__":
    print(main())
