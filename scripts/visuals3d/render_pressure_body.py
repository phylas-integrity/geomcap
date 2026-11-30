"""3d_pressure_body.png: kinematic pressure on the cylinder wall, |U| on the back plane,
streamlines through the mid-plane. Route A simpleFoam result at iteration 400."""
from __future__ import annotations

import numpy as np

import common as c

TIME = 400.0
XMAX = 0.6
# colour bars are drawn by common.compose (Pillow): one label set each, fixed format
P_BAR = dict(title="p  [m^2/s^2]", cmap=c.CMAP_P, fmt="%.3f", side="right")
U_BAR = dict(title="|U|  [m/s]", cmap=c.CMAP_U, fmt="%.2f", side="left")


def load():
    foam = c.foam_case(c.CASE_A, "foam_routeA", ("0", "400"))
    m = c.read_foam(foam, TIME)
    vol = m["internalMesh"]
    vol.point_data["Umag"] = np.linalg.norm(vol.point_data["U"], axis=1)
    body = m["boundary"]["body"].extract_surface(algorithm=None).cell_data_to_point_data()
    return vol, body


def scene(p, vol, body, bars=True):
    """Add the pressure-on-body + |U| plane + streamlines scene to plotter ``p``."""
    w = float(vol.bounds[5])
    region = vol.clip_box((-1, XMAX, -1, 1, -1, 1), invert=False)
    back = region.slice(normal="z", origin=(0, 0, 1e-5 * w))
    umax = float(np.max(vol.point_data["Umag"]))
    p.add_mesh(back, scalars="Umag", cmap=c.CMAP_U, clim=(0, umax), **c.MAT,
               show_scalar_bar=False)
    pr = body.point_data["p"]
    p.add_mesh(body, scalars="p", cmap=c.CMAP_P, clim=(float(pr.min()), float(pr.max())), **c.MAT,
               show_scalar_bar=False)
    # streamlines seeded on an upstream vertical line at mid-thickness
    seeds = c.pv.Line((0.06, 0.012, 0.5 * w), (0.06, 0.398, 0.5 * w), resolution=26)
    sl = region.streamlines_from_source(seeds, vectors="U", integration_direction="forward",
                                        max_length=3.0, initial_step_length=0.2,
                                        integrator_type=45, surface_streamlines=False)
    if sl.n_points:
        p.add_mesh(sl.tube(radius=0.0012), color="#f7f7f7", **c.MAT)
    return dict(P_BAR, clim=(float(pr.min()), float(pr.max()))), dict(U_BAR, clim=(0.0, umax))


def main():
    vol, body = load()
    pr = body.point_data["p"]
    p = c.plotter()
    pbar, ubar = scene(p, vol, body)
    c.set_view(p, (0.55, -0.75, 0.42), up=(0, 0, 1), zoom=3.4, focal=(0.24, 0.2, 0.0))
    img = c.snap(p)
    p.close()
    out = c.compose(
        img,
        "Pressure on the cylinder and the flow around it",
        f"Route A simpleFoam result (iteration {int(TIME)}, |U_in| = 0.2 m/s, nu = 1e-3 m^2/s): "
        f"kinematic pressure on the 10 mm tall cylinder wall ({pr.min():.3f} to {pr.max():.3f} "
        "m^2/s^2), velocity magnitude on the back plane, and streamlines through the mid-plane "
        f"(white). Cropped to x < {XMAX} m.",
        f"source: {c.rel(c.CASE_A)}/400/{{p,U}} on {c.rel(c.CASE_A)}/constant/polyMesh",
        colorbars=[pbar, ubar],
    )
    c.save_png(out, "3d_pressure_body.png")


if __name__ == "__main__":
    main()
