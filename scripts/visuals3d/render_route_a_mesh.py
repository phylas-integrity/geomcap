"""3d_route_a_mesh.png: OpenFOAM Route A hex O-grid around the cylinder, 3D perspective."""
from __future__ import annotations

import common as c


def load_region(time=None, box=(-0.01, 0.62, 0.0, 0.41)):
    foam = c.foam_case(c.CASE_A, "foam_routeA", ("0", "400"))
    m = c.read_foam(foam, time)
    x0, x1, y0, y1 = box
    clip = (x0, x1, y0 - 1, y1 + 1, -1, 1)
    vol = m["internalMesh"].clip_box(clip, invert=False, crinkle=True)
    body = m["boundary"]["body"]
    return foam, m, vol, body


def main():
    foam, m, vol, body = load_region()
    n_cells = m["internalMesh"].n_cells
    p = c.plotter()
    p.add_mesh(vol.extract_surface(algorithm=None), color="#dde2e9", show_edges=True, **c.MAT,
               edge_color=c.EDGE, line_width=0.6, smooth_shading=False)
    a = p.add_mesh(body.extract_surface(algorithm=None), color=c.PATCH_COLORS["body"],
               show_edges=True, edge_color="#5a1f1f", line_width=0.6, smooth_shading=False)
    c.on_top(a)
    c.set_view(p, (0.38, -0.55, 0.75), up=(0, 1, 0), zoom=1.45)
    img = c.snap(p)
    p.close()
    out = c.compose(
        img,
        "Route A: blockMesh hex O-grid around the cylinder",
        f"OpenFOAM polyMesh read back with VTK's OpenFOAM reader; {n_cells} hex cells, one cell "
        "through the 10 mm thickness (front/back are 'empty'). Cylinder wall ('body') in red; "
        "view cropped to x < 0.62 m of the 2.2 m channel.",
        f"source: {c.rel(c.CASE_A)}/constant/polyMesh (geomcap Route A, level 1)",
        legend=[("body (wall)", c.PATCH_COLORS["body"]), ("fluid hex cells", "#dde2e9")],
    )
    c.save_png(out, "3d_route_a_mesh.png")


if __name__ == "__main__":
    main()
