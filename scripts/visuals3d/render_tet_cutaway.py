"""3d_tet_cutaway.png: Gmsh tetrahedral fluid mesh, cut away near the cylinder, edges shown."""
from __future__ import annotations

import numpy as np

import common as c

ZSCALE = 4.0  # thickness exaggeration; stated in the caption


def main():
    vol = c.gmsh_volume()
    th = c.manifest()["theta"]
    cx, cy, r = th["cx"], th["cy"], th["r"]
    w = float(vol.bounds[5])
    # region around the cylinder, then remove the quadrant x > cx, y < cy (whole cells kept)
    cen = vol.cell_centers().points
    near = (np.abs(cen[:, 0] - cx) < 2.6 * r) & (np.abs(cen[:, 1] - cy) < 2.6 * r)
    cut = (cen[:, 0] > cx) & (cen[:, 1] < cy) & (cen[:, 2] > 0.5 * w)
    keep = np.flatnonzero(near & ~cut)
    sub = vol.extract_cells(keep)
    sub = sub.scale((1, 1, ZSCALE), inplace=False)
    n_tets = int(vol.n_cells)
    p = c.plotter()
    # shade each tet by its distance from the cylinder axis so the refinement reads
    sub.cell_data["dist"] = np.hypot(sub.cell_centers().points[:, 0] - cx,
                                     sub.cell_centers().points[:, 1] - cy) - r
    p.add_mesh(sub, scalars="dist", cmap="bone_r", clim=(-0.3 * r, 3.2 * r), show_edges=True,
               edge_color=c.EDGE, line_width=0.5, show_scalar_bar=False, **c.MAT,
               smooth_shading=False)
    # cylinder wall (body patch) of the same mesh for reference
    from render_channel_patches import patch_meshes
    body = patch_meshes()["body"].scale((1, 1, ZSCALE), inplace=False)
    p.add_mesh(body, color=c.PATCH_COLORS["body"], **c.MAT, smooth_shading=False)
    c.set_view(p, (0.55, -0.85, 0.75), up=(0, 0, 1), zoom=1.45,
               focal=(cx, cy, 0.5 * w * ZSCALE))
    img = c.snap(p)
    p.close()
    out = c.compose(
        img,
        "Gmsh tetrahedral fluid mesh, cut away at the cylinder",
        f"{n_tets:,} linear tets in the full domain (h = {c.manifest()['h'] * 1000:.0f} mm, "
        "refined towards the body). Shown: cells within 2.6 r of the axis, with the upper half "
        f"of one quadrant removed to expose the interior; thickness drawn x{ZSCALE:.0f}. "
        "Cylinder wall in red.",
        f"source: {c.rel(c.PIPE / 'fluid_volume.msh')} (Gmsh MSH 2.2, physical volume 'domain')",
        legend=[("body patch", c.PATCH_COLORS["body"]), ("tets (shade = distance to wall)",
                                                          "#9aa5b1")],
    )
    c.save_png(out, "3d_tet_cutaway.png")


if __name__ == "__main__":
    main()
