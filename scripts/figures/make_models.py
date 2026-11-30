"""GLB assets for the 3D demo page (docs/demos/3d.md) -> docs/assets/models/.

    uv run python scripts/figures/make_models.py

Every file is written by ``geomcap.viz.gltf.write_glb`` and listed, with its source and
field descriptions, in ``docs/assets/models/models.json`` (read by the viewer):

* ``cylinder_body_p.glb``: the body patch of the converged pipeline case, read back from
  ``runs/pipeline/body_p.glb`` (``read_glb``); fields ``p`` (as solved, kinematic
  m^2/s^2), ``Cp = p / (0.5 U_mean^2)`` with U_mean = 0.2 m/s, and ``z``.
* ``naca2412_solid.glb``: Gmsh surface mesh of ``Naca4()`` (NACA 2412, alpha = 0, chord
  1 m, span w = 0.01 m); fields ``thickness`` (section thickness at the vertex's chordwise
  station, the length of {y : phi(x, y) < 0} measured on the SDF), ``x`` and ``z``.
* ``cylinder_fluid_patches.glb``: Gmsh surface mesh of the CylinderChannel fluid domain;
  vertices are duplicated per patch so each vertex carries one ``patch`` id (index into
  ``geomcap.core.types.PATCH_NAMES``), plus ``x``.
"""

from __future__ import annotations

import json

import numpy as np
from _common import ROOT, RUNS, need, rel

import geomcap  # noqa: F401
from geomcap.core.mesh import Mesh
from geomcap.core.types import PATCH_NAMES
from geomcap.viz.gltf import glb_extras, read_glb, write_glb

OUT = ROOT / "docs" / "assets" / "models"
U_MEAN = 0.2  # m/s, DFG 2D-1 (geomcap.shapes.cylinder_channel.U_MEAN)


def body_p() -> dict:
    from geomcap.shapes.cylinder_channel import U_MEAN as um

    src = need(RUNS / "pipeline" / "body_p.glb")
    P, T, F = read_glb(src)
    p = F["p"]
    mesh = Mesh(P, {"triangle": T})
    path = write_glb(mesh, OUT / "cylinder_body_p.glb",
                     {"p": p, "Cp": p / (0.5 * um ** 2), "z": P[:, 2]})
    return {"file": path.name, "title": "Cylinder body: wall pressure",
            "source": f"{rel(src)} (Route A level 1, converged, written by "
                      "examples/run_pipeline.py)",
            "fields": {"p": "kinematic pressure p (m²/s²), as solved",
                       "Cp": "pressure coefficient p / (½ U_mean²), U_mean = 0.2 m/s (1)",
                       "z": "z coordinate (m)"}}


def section_thickness(geo, xs: np.ndarray, ny: int = 4001) -> np.ndarray:
    """Length of {y : phi(x, y) < 0} at each x, measured on the geomcap SDF."""
    import jax.numpy as jnp

    phi = geo.sdf()
    y = np.linspace(-0.25, 0.25, ny)
    dy = y[1] - y[0]
    out = []
    for chunk in np.array_split(xs, max(1, len(xs) // 25)):
        X, Y = np.meshgrid(chunk, y, indexing="ij")
        v = np.asarray(phi(jnp.stack([X, Y], axis=-1), geo.theta))
        out.append((v < 0).sum(axis=1) * dy)
    return np.concatenate(out)


def naca() -> dict:
    from geomcap.shapes import Naca4

    geo = Naca4()
    h = 0.01
    mesh = geo.surface_mesh(h)
    P = np.asarray(mesh.points)
    xs = np.linspace(P[:, 0].min(), P[:, 0].max(), 801)
    tk = section_thickness(geo, xs)
    thick = np.interp(P[:, 0], xs, tk)
    path = write_glb(mesh, OUT / "naca2412_solid.glb",
                     {"thickness": thick, "x": P[:, 0], "z": P[:, 2]})
    return {"file": path.name, "title": "NACA 2412 solid",
            "source": f"geomcap.shapes.Naca4().surface_mesh(h = {h} m) (Gmsh), "
                      "theta = (0.02, 0.4, 0.12, 0)",
            "fields": {"thickness": "section thickness at the vertex's chordwise station, "
                                    "length of {y : φ(x, y) < 0} on the SDF (m)",
                       "x": "x coordinate, chordwise (m)", "z": "z coordinate, span (m)"}}


def fluid() -> dict:
    from geomcap.shapes import CylinderChannel

    geo = CylinderChannel()
    h = 0.02
    mesh = geo.surface_mesh(h, domain="fluid")
    P = np.asarray(mesh.points)
    pts, tris, pid, counts = [], [], [], {}
    off = 0
    for name, faces in mesh.patches.items():
        t = np.concatenate([np.asarray(a) for ct, a in faces.items() if ct == "triangle"])
        used, inv = np.unique(t, return_inverse=True)
        pts.append(P[used])
        tris.append(inv.reshape(t.shape) + off)
        k = PATCH_NAMES.index(name) if name in PATCH_NAMES else len(PATCH_NAMES)
        pid.append(np.full(used.size, float(k)))
        counts[name] = int(t.shape[0])
        off += used.size
    pts = np.concatenate(pts)
    m2 = Mesh(pts, {"triangle": np.concatenate(tris)})
    path = write_glb(m2, OUT / "cylinder_fluid_patches.glb",
                     {"patch": np.concatenate(pid), "x": pts[:, 0]})
    return {"file": path.name, "title": "CylinderChannel fluid domain: patches",
            "source": f"geomcap.shapes.CylinderChannel().surface_mesh(h = {h} m, "
                      "domain='fluid') (Gmsh), nominal theta",
            "fields": {"patch": "patch id (categorical)", "x": "x coordinate (m)"},
            "categories": {"patch": list(PATCH_NAMES)}, "patch_triangles": counts}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models = [body_p(), naca(), fluid()]
    for m in models:
        f = OUT / m["file"]
        ex = glb_extras(f)
        m["bytes"] = f.stat().st_size
        m["n_points"], m["n_triangles"] = ex["n_points"], ex["n_triangles"]
        print(f"{m['file']}: {m['bytes']} bytes, {ex['n_points']} points, "
              f"{ex['n_triangles']} triangles")
    (OUT / "models.json").write_text(json.dumps({"models": models}, indent=2,
                                                ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
