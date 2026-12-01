"""Study 5: sliver tets in the thin extruded domains (docs/decisions/L3.md L3-007).

    uv run python scripts/studies/cfd/run_slivers.py [variant ...]   # slivers.json

For each mesh of the L3 quality gate that showed slivers (CylinderChannel fluid at
h = 0.04, 0.02, 0.01; Naca4 solid at h = 0.01) and for the fluid at h = w/2 = 0.005, it
meshes with Gmsh under several opt-in optimiser settings and records the tet scaled
Jacobian distribution (same formula as ``volume.mesh_quality``). Resumable per
(variant, mesh). The STEP comes from the geometry (L1), as in the gate's "geometry" source.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from common import STUDY, load_json_or_none, rel, write_json

VARIANTS = {
    "default": {},
    "netgen": {"optimize_netgen": 1},
    "thr06": {"optimize_threshold": 0.6},
    "netgen_thr06": {"optimize_netgen": 1, "optimize_threshold": 0.6},
}
MESHES = [("cylinder_channel", "fluid", 0.04), ("cylinder_channel", "fluid", 0.02),
          ("cylinder_channel", "fluid", 0.01), ("cylinder_channel", "fluid", 0.005),
          ("naca4", "solid", 0.01)]
OUT = STUDY / "slivers"
HIST_EDGES = np.concatenate([[0.0], np.logspace(-6, 0, 25)])


def scaled_jacobian(points, tets) -> np.ndarray:
    t = np.asarray(tets, dtype=np.int64)
    p = points[t]
    vol = np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                    np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
    ln = {(i, j): np.linalg.norm(p[:, i] - p[:, j], axis=1)
          for i in range(4) for j in range(i + 1, 4)}

    def L(i, j):
        return ln[(min(i, j), max(i, j))]

    prods = np.stack([L(c, a) * L(c, b) * L(c, d)
                      for c, (a, b, d) in enumerate([(1, 2, 3), (0, 2, 3), (0, 1, 3),
                                                     (0, 1, 2)])], axis=1)
    return math.sqrt(2.0) * 6.0 * vol / np.where(vol > 0, prods.max(axis=1),
                                                prods.min(axis=1))


def geometry(shape: str):
    from geomcap.shapes import CylinderChannel, Naca4

    return CylinderChannel() if shape == "cylinder_channel" else Naca4()


def run_one(variant: str, shape: str, domain: str, h: float) -> dict:
    key = f"{shape}-{domain}-{h:g}-{variant}"
    path = OUT / f"{key}.json"
    d = load_json_or_none(path)
    if d is not None and "min_sj" in d:
        print(f"[skip] {key}", flush=True)
        return d
    from geomcap.discretize import volume

    g = geometry(shape)
    step = g.cached_step(domain)
    work = STUDY / "slivers_work"
    info: dict = {}
    t0 = time.perf_counter()
    m = volume.volume_mesh(step, h, patch_rules=g.patch_rules(domain), fallback=False,
                           out_path=work / f"{key}.msh", report=info, **VARIANTS[variant])
    wall = time.perf_counter() - t0
    from geomcap.discretize.volume import mesh_quality

    q = mesh_quality(m)
    sj = scaled_jacobian(m.points, m.cells["tetra"])
    hist, _ = np.histogram(np.clip(sj, 0.0, 1.0), bins=HIST_EDGES)
    d = {"shape": shape, "domain": domain, "h": h, "w": float(g.w), "variant": variant,
         "options": VARIANTS[variant], "route": info.get("route"),
         "n_tets": int(len(sj)), "n_inverted": q["n_inverted"],
         "min_sj": float(sj.min()), "p01_sj": float(np.percentile(sj, 1)),
         "p001_sj": float(np.percentile(sj, 0.1)), "median_sj": float(np.median(sj)),
         "mean_sj": float(sj.mean()), "n_sj_below_1e-3": int((sj < 1e-3).sum()),
         "n_sj_below_1e-2": int((sj < 1e-2).sum()), "n_sj_below_0.1": int((sj < 0.1).sum()),
         "mesh_quality_min_sj": q["min_scaled_jacobian"], "volume": q["volume"],
         "hist_edges": HIST_EDGES.tolist(), "hist_counts": hist.tolist(),
         "wall_time_s": wall, "gmsh_version": (info.get("worker") or {}).get("gmsh_version")}
    write_json(path, d)
    print(f"[done] {key}: n {d['n_tets']} min {d['min_sj']:.3g} p1 {d['p01_sj']:.3g} "
          f"med {d['median_sj']:.3g} ({wall:.0f}s)", flush=True)
    return d


def summary() -> dict:
    rows = [load_json_or_none(p) for p in sorted(OUT.glob("*.json"))]
    rows = [r for r in rows if r is not None]
    for r in rows:
        r["source"] = rel(OUT / f"{r['shape']}-{r['domain']}-{r['h']:g}-{r['variant']}.json")
    out = {"study": "Gmsh optimiser settings vs sliver tets", "rows": rows}
    write_json(STUDY / "slivers.json", out)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    for v in names:
        for shape, domain, h in MESHES:
            run_one(v, shape, domain, h)
    summary()
