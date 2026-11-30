"""anim_channel_orbit.gif and anim_pressure_orbit.gif: looping camera orbits about the cylinder."""
from __future__ import annotations

import numpy as np
from PIL import ImageDraw

import common as c

SIZE = (720, 405)
N_FRAMES = 40
FRAME_MS = 90


def label(img, text):
    d = ImageDraw.Draw(img)
    f = c._font(False, 14)
    tw = d.textlength(text, font=f)
    d.rounded_rectangle([10, img.height - 32, 22 + tw, img.height - 8], 5, fill=(255, 255, 255),
                        outline=c.RULE)
    d.text((16, img.height - 29), text, font=f, fill=c.INK)
    return img


def orbit(p, focal, radius, elev_deg, text):
    frames = []
    for pos, foc, up in c.orbit_cameras(focal, radius, elev_deg, N_FRAMES, start_deg=-70.0):
        p.camera_position = [pos, foc, up]
        p.camera.view_angle = 30
        frames.append(label(c.snap(p), text))
    return frames


def channel_orbit():
    from render_channel_patches import add_patches, cut_front, patch_meshes

    zs = 4.0
    th = c.manifest()["theta"]
    cx, cy, w = th["cx"], th["cy"], c.manifest()["w"]
    patches = patch_meshes(box=(-0.01, 0.62, -1, 1, -1, 1))
    patches = cut_front(patches, cx)  # front removed upstream of the axis: body + back visible
    p = c.plotter(size=SIZE)
    add_patches(p, patches, zs, edges=True, edge_width=0.3)
    frames = orbit(p, (cx + 0.08, cy, 0.5 * w * zs), 1.1, 38.0,
                   f"Gmsh boundary by patch, x < 0.62 m, thickness x{zs:.0f}")
    p.close()
    c.save_gif(frames, "anim_channel_orbit.gif", FRAME_MS)


def pressure_orbit():
    from render_pressure_body import load, scene

    vol, body = load()
    th = c.manifest()["theta"]
    p = c.plotter(size=SIZE)
    scene(p, vol, body, bars=False)
    frames = orbit(p, (th["cx"] + 0.02, th["cy"], 0.0), 0.42, 30.0,
                   "p on cylinder (coolwarm), |U| on back plane (viridis), iteration 400")
    p.close()
    c.save_gif(frames, "anim_pressure_orbit.gif", FRAME_MS)


def main():
    channel_orbit()
    pressure_orbit()


if __name__ == "__main__":
    main()
