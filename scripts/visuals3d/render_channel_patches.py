"""3d_channel_patches.png: CylinderChannel fluid domain, boundary coloured by patch."""
from __future__ import annotations

import numpy as np

import common as c

ZSCALE = 10.0  # thickness exaggeration; stated in the caption
XCUT = 0.75   # front patch removed for x < XCUT (cutaway)


def patch_meshes(box=None):
    """{patch name: PolyData} from the Gmsh boundary triangles (physical tags 1..6)."""
    b = c.gmsh_boundary()
    tags = np.asarray(b.cell_data["tag"])
    out = {}
    for t, name in c.GMSH_TAGS.items():
        sub = b.extract_cells(np.flatnonzero(tags == t)).extract_surface(algorithm=None)
        if box is not None:
            sub = sub.clip_box(box, invert=False, crinkle=True).extract_surface(algorithm=None)
        out[name] = sub
    return out


def cut_front(patches, xcut):
    """Remove the front (z = w) triangles with centroid x < xcut: a cutaway window."""
    f = patches["front"]
    keep = np.flatnonzero(f.cell_centers().points[:, 0] >= xcut)
    out = dict(patches)
    out["front"] = f.extract_cells(keep).extract_surface(algorithm=None)
    return out


def add_patches(p, patches, zscale, edges=False, front_opacity=1.0, edge_width=0.4):
    for name in c.PATCH_ORDER:
        m = patches[name].scale((1.0, 1.0, zscale), inplace=False)
        if m.n_cells == 0:
            continue
        op = front_opacity if name == "front" else 1.0
        p.add_mesh(m, color=c.PATCH_COLORS[name], opacity=op, **c.MAT, smooth_shading=False,
                   show_edges=edges and name != "front", edge_color=c.EDGE, line_width=edge_width)
        if edges and name == "front":
            p.add_mesh(m.extract_all_edges(), color=c.EDGE, opacity=0.35, line_width=edge_width)


def main():
    patches = patch_meshes()
    n = {k: v.n_cells for k, v in patches.items()}
    p = c.plotter(size=(c.W_IMG, 580))
    add_patches(p, cut_front(patches, XCUT), ZSCALE)
    c.set_view(p, (0.75, -1.0, 0.6), up=(0, 0, 1), zoom=1.55)
    img = c.snap(p)
    p.close()
    man = c.manifest()
    th = man["theta"]
    out = c.compose(
        img,
        "CylinderChannel fluid domain, coloured by boundary patch",
        f"2.2 m x 0.41 m channel, cylinder at (cx, cy) = ({th['cx']}, {th['cy']}) m with r = "
        f"{th['r']} m, extruded w = {man['w'] * 1000:.0f} mm in z. Thickness drawn x{ZSCALE:.0f}; "
        f"the front patch is cut away for x < {XCUT} m to show the back, body and inlet. "
        f"{sum(n.values())} boundary triangles from the Gmsh volume mesh.",
        f"source: {c.rel(c.PIPE / 'fluid_volume.msh')} (physical groups 1-6), "
        f"{c.rel(c.PIPE / 'manifest.json')}",
        legend=[(f"{k} ({n[k]} tris)", c.PATCH_COLORS[k]) for k in c.PATCH_ORDER],
    )
    c.save_png(out, "3d_channel_patches.png")


if __name__ == "__main__":
    main()
