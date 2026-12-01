"""3d_uq_overlay.png: the 64 UQ realisation cylinders overlaid, deviations exaggerated."""
from __future__ import annotations

import json

import common as c
import numpy as np

PITCH = 1.4    # realisation i drawn at z = i * PITCH * w (stacked for legibility)
K = 12.0       # deviation exaggeration about the nominal theta; stated in the caption
NOMINAL = dict(cx=0.2, cy=0.2, r=0.05)
SUMMARY = c.ROOT / "runs" / "uq" / "materialise_summary.json"


def thetas():
    s = json.loads(SUMMARY.read_text())
    ids = sorted(k for k, v in s["per_id"].items() if v["status"] == "ok")
    return ids, np.array([[s["per_id"][i]["theta"][k] for k in ("cx", "cy", "r")] for i in ids])


def main():
    ids, th = thetas()
    nom = np.array([NOMINAL["cx"], NOMINAL["cy"], NOMINAL["r"]])
    ex = nom + K * (th - nom)
    w = c.manifest()["w"]
    # check the STL on disk for one realisation agrees with its theta (max vertex radius)
    stl = c.ROOT / "runs" / "uq" / ids[0] / "solid.stl"
    pts = c.pv.read(stl).points
    r_stl = float(np.max(np.hypot(pts[:, 0] - th[0, 0], pts[:, 1] - th[0, 1])))
    p = c.plotter(size=(c.W_IMG, 600))
    rmin, rmax = float(th[:, 2].min()), float(th[:, 2].max())
    dz = PITCH * w
    for i, ((cx, cy, r), r_true) in enumerate(zip(ex, th[:, 2], strict=True)):
        cyl = c.pv.Cylinder(center=(cx, cy, i * dz + 0.5 * w), direction=(0, 0, 1), radius=r,
                            height=w, resolution=160, capping=True)
        p.add_mesh(cyl, scalars=np.full(cyl.n_points, r_true * 1000), cmap="plasma",
                   clim=(rmin * 1000, rmax * 1000), show_scalar_bar=False, **c.MAT)
    # nominal cylinder as a ghost disc at each end of the stack
    for zz in (-3 * dz, (len(ids) + 2) * dz):
        g = c.pv.Cylinder(center=(nom[0], nom[1], zz + 0.5 * w), direction=(0, 0, 1),
                          radius=nom[2], height=w, resolution=200)
        p.add_mesh(g, color="#c9ced6", **c.MAT)
        p.add_mesh(g.extract_feature_edges(feature_angle=60), color="#111111", line_width=2.5)
    # scalar bar via an invisible dummy actor
    dummy = c.pv.PolyData(np.array([[nom[0], nom[1], 0.0]]))
    dummy["r"] = [rmin * 1000]
    p.add_mesh(dummy, scalars="r", cmap="plasma", clim=(rmin * 1000, rmax * 1000),
               opacity=0.0, scalar_bar_args=dict(title="sampled r  [mm]", vertical=True,
                                                 position_x=0.86, position_y=0.12, height=0.7,
                                                 width=0.035, fmt="%.2f", n_labels=5,
                                                 title_font_size=18, label_font_size=15,
                                                 color="#212529"))
    c.set_view(p, (0.35, -0.6, 0.72), up=(1.0, 0.55, 0.0), zoom=2.15)
    img = c.snap(p)
    p.close()
    sd = th.std(axis=0) * 1000
    out = c.compose(
        img,
        "Geometric spread of the 64 UQ realisations",
        f"Each cylinder rebuilt from its sampled theta = (cx, cy, r); deviations from the nominal "
        f"(0.2, 0.2, 0.05) m are drawn x{K:.0f}. Sample std: cx {sd[0]:.2f} mm, cy {sd[1]:.2f} mm, "
        f"r {sd[2]:.2f} mm (r in colour, {rmin * 1000:.2f} to {rmax * 1000:.2f} mm). The 64 "
        f"10 mm discs are stacked along z in id order for legibility; grey discs with black "
        f"edges at both ends: nominal cylinder. Check: max vertex radius of {c.rel(stl)} = "
        f"{r_stl * 1000:.2f} mm vs "
        f"theta r = {th[0, 2] * 1000:.2f} mm.",
        f"source: {c.rel(SUMMARY)} (per_id theta, {len(ids)} ok), runs/uq/<id>/solid.stl",
    )
    c.save_png(out, "3d_uq_overlay.png")


if __name__ == "__main__":
    main()
