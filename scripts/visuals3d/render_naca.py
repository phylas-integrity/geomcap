"""3d_naca_solid.png (NACA 2412 extruded solid, built through the geomcap API) and
3d_naca_snappy.png (Route B snappyHexMesh mesh around the airfoil, cropped)."""
from __future__ import annotations

import numpy as np

import common as c

ZSCALE = 10.0  # thickness exaggeration; stated in both captions
STL = c.CACHE / "naca2412_solid.stl"
H = 0.002      # STL linear deflection [m]


def naca_stl():
    if not STL.exists():
        from geomcap.shapes.naca4 import Naca4

        STL.parent.mkdir(parents=True, exist_ok=True)
        Naca4().to_stl(STL, H)  # NACA 2412 at alpha = 0, w = 10 mm
    return c.pv.read(STL)


def solid():
    from geomcap.shapes.naca4 import Naca4

    g = Naca4()
    m = naca_stl()
    ms = m.scale((1, 1, ZSCALE), inplace=False)
    p = c.plotter(size=(c.W_IMG, 620))
    p.add_mesh(ms, color=c.SOLID, **c.MAT, smooth_shading=True, split_sharp_edges=True)
    p.add_mesh(ms.extract_feature_edges(feature_angle=40, boundary_edges=False), color=c.EDGE,
               line_width=1.5)
    # the airfoil section polyline on the front face, as a crisp outline
    c.set_view(p, (0.3, -0.6, 0.9), up=(0, 1, 0), zoom=1.75)
    img = c.snap(p)
    p.close()
    th = np.asarray(g.theta)
    out = c.compose(
        img,
        "NACA 2412 extruded solid",
        f"Naca4() nominal theta = (m, p, t, alpha) = ({th[0]:g}, {th[1]:g}, {th[2]:g}, {th[3]:g}): "
        f"unit chord, closed trailing edge, extruded w = {g.w * 1000:.0f} mm, built as an OCCT "
        f"B-rep and tessellated by Naca4().to_stl(h = {H * 1000:.0f} mm) into {m.n_cells} "
        f"triangles. Thickness drawn x{ZSCALE:.0f}.",
        "source: geomcap/shapes/naca4.py via Naca4().to_stl (rebuilt by "
        "scripts/visuals3d/render_naca.py)",
    )
    c.save_png(out, "3d_naca_solid.png")


def snappy():
    foam = c.foam_case(c.CASE_B, "foam_routeB", ("0",))
    m = c.read_foam(foam, None)
    vol = m["internalMesh"]
    n_cells = vol.n_cells
    box = (-0.35, 1.45, -0.42, 0.42, -1, 1)
    sub = vol.clip_box(box, invert=False, crinkle=True).scale((1, 1, ZSCALE), inplace=False)
    body = m["boundary"]["body"].scale((1, 1, ZSCALE), inplace=False)
    p = c.plotter(size=(c.W_IMG, 680))
    p.add_mesh(sub.extract_surface(algorithm=None), color="#dde2e9", show_edges=True,
               edge_color=c.EDGE, line_width=0.6, smooth_shading=False, **c.MAT)
    a = p.add_mesh(body.extract_surface(algorithm=None), color=c.PATCH_COLORS["body"],
                   show_edges=True, edge_color="#5a1f1f", line_width=0.6, smooth_shading=False,
                   **c.MAT)
    c.on_top(a)
    c.set_view(p, (0.3, -0.7, 0.85), up=(0, 0, 1), zoom=1.55, focal=(0.5, 0.0, 0.5 * 0.01 * ZSCALE))
    img = c.snap(p)
    p.close()
    out = c.compose(
        img,
        "Route B: snappyHexMesh around the NACA 2412",
        f"Background blockMesh refined and snapped to the airfoil STL, then extruded to one "
        f"cell in z ({n_cells} cells over the 10 x 8 chord far field). Cropped to "
        f"-0.35 < x < 1.45, |y| < 0.42 chords; thickness drawn x{ZSCALE:.0f}. Airfoil wall "
        "('body') in red.",
        f"source: {c.rel(c.CASE_B)}/constant/polyMesh (L4 gate, level 1)",
        legend=[("body (wall)", c.PATCH_COLORS["body"]), ("fluid cells", "#dde2e9")],
    )
    c.save_png(out, "3d_naca_snappy.png")


def main():
    solid()
    snappy()


if __name__ == "__main__":
    main()
