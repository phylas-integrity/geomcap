"""README-ready static figures -> docs/assets/img/fig_*.png.

Most figures re-use the gallery scripts in ``scripts/figures/`` unchanged (same data, same
numbers): each module's ``save`` is swapped for one that enlarges the text for README
display, wraps long panel titles and writes a <= 1600 px, < 600 KB PNG. The Route A mesh
close-up is drawn here from the same polyMesh as ``fig_mesh_route_a.py``.

    uv run python scripts/visuals2d/static_figs.py [name ...]
"""

from __future__ import annotations

import importlib
import sys
import textwrap

from _vis import (BLUE, INK, INK2, ORANGE, RUNS, load_json, rel, save_png, style)

FONT_SCALE = 1.22

# README name -> (gallery module, data sources as repo-relative paths)
REUSED = {
    "fig_flow_field": ("fig_flow_field", ["runs/pipeline/case/400/p", "runs/pipeline/case/400/U",
                                           "runs/pipeline/case/constant/polyMesh",
                                           "runs/pipeline/case/geomcap_result.json"]),
    "fig_mesh_convergence": ("fig_mesh_convergence",
                             ["runs/logs/l4/test_route_a_monotone_convergence.json"]),
    "fig_uq_histogram": ("fig_uq_histogram", ["runs/uq/summary.json"]),
    "fig_uq_variance": ("fig_uq_variance", ["runs/uq/summary.json"]),
    "fig_sdf_mask": ("fig_sdf_mask",
                     ["recomputed: geomcap.bridges.cfdlab.sdf_on_grid, cfdlab.mask"]),
    "fig_shape_velocity": ("fig_shape_velocity",
                           ["recomputed: geomcap.bridges.cfdlab.boundary_velocity"]),
}
CLOSEUP_SOURCES = ["runs/pipeline/case/constant/polyMesh",
                   "runs/pipeline/case/geomcap_case.json"]


def restyle(fig):
    """Larger text for README display; wrap only titles wider than their panel."""
    from matplotlib.text import Text

    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * FONT_SCALE)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = fig.bbox.width
    for ax in fig.axes:
        for loc, tt in (("left", ax._left_title), ("center", ax.title)):
            text = tt.get_text()
            if not text:
                continue
            allowed = min(ax.bbox.width * 1.04, fig_w * 0.98)
            width = tt.get_window_extent(renderer).width
            if width <= allowed:
                continue
            lines = text.split("\n")
            chars = max(24, int(0.92 * max(len(line) for line in lines) * allowed / width))
            wrapped = "\n".join(textwrap.fill(line, chars) for line in lines)
            ax.set_title(wrapped, loc=loc, fontsize=tt.get_fontsize())
    return fig


def run_reused(name: str) -> list[str]:
    mod_name, _ = REUSED[name]
    mod = importlib.import_module(mod_name)
    mod.save = lambda fig, _n, svg=True: [save_png(restyle(fig), name)]
    return mod.main()


def mesh_closeup() -> list[str]:
    """Route A O-grid: full channel, the O-grid around the cylinder, and the wall grading."""
    import matplotlib.pyplot as plt
    from _common import patch_polygons, read_polymesh
    from matplotlib.collections import PolyCollection

    style()
    case = RUNS / "pipeline" / "case"
    pts, faces, bnd = read_polymesh(case)
    polys, _, n = patch_polygons(pts, faces, bnd, "back")
    body, _, _ = patch_polygons(pts, faces, bnd, "body")
    info = load_json(case / "geomcap_case.json")
    cx, cy, r = info["theta"]

    fig = plt.figure(figsize=(12, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.42, 1])
    a0 = fig.add_subplot(gs[0, :])
    a1 = fig.add_subplot(gs[1, 0])
    a2 = fig.add_subplot(gs[1, 1])
    zoom2 = (cx + r - 0.006, cx + r + 0.018, cy - 0.012, cy + 0.012)
    for ax, lw in ((a0, 0.2), (a1, 0.5), (a2, 0.8)):
        ax.add_collection(PolyCollection(polys, facecolors="#f4f8fe", edgecolors=BLUE,
                                         linewidths=lw))
        for f in body:
            ax.plot(f[:, 0], f[:, 1], color=ORANGE, lw=2.0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    a0.set_xlim(0, 2.2)
    a0.set_ylim(0, 0.41)
    a0.add_patch(plt.Rectangle((cx - 0.1, cy - 0.1), 0.2, 0.2, fill=False, ec=INK, lw=1.2))
    a0.set_title(f"Route A O-grid, level {info.get('level')}: {n} cells, one layer in z "
                 "(whole channel)", color=INK)
    a1.set_xlim(cx - 0.1, cx + 0.1)
    a1.set_ylim(cy - 0.1, cy + 0.1)
    a1.add_patch(plt.Rectangle((zoom2[0], zoom2[2]), zoom2[1] - zoom2[0], zoom2[3] - zoom2[2],
                               fill=False, ec=INK, lw=1.2))
    a1.set_title("O-grid blocks around the cylinder (body patch orange)")
    a2.set_xlim(zoom2[0], zoom2[1])
    a2.set_ylim(zoom2[2], zoom2[3])
    a2.set_title("near-wall cells at the east point")
    for ax in (a1, a2):
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.text(0.995, 0.0, f"data: {rel(case / 'constant' / 'polyMesh')}", ha="right",
             va="bottom", fontsize=7.5, color=INK2)
    assert n == len(polys)
    return [save_png(restyle(fig), "fig_mesh_route_a")]


FIGURES = {**{k: (lambda k=k: run_reused(k)) for k in REUSED}, "fig_mesh_route_a": mesh_closeup}
SOURCES = {**{k: v[1] for k, v in REUSED.items()}, "fig_mesh_route_a": CLOSEUP_SOURCES}


def main(names: list[str] | None = None) -> dict[str, list[str]]:
    out = {}
    for name in names or list(FIGURES):
        out[name] = FIGURES[name]()
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1:] or None)
