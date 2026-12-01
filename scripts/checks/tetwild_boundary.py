"""Why is the boundary of the pytetwild fallback mesh (L3 gate 5) not watertight?

    uv run python scripts/checks/tetwild_boundary.py \
        runs/test/l3/fixtures/punched_cylinder_geometry.step runs/checks

Re-meshes the gate-5 input (the open-shell cylinder STEP written by
``tests/l3_mesh/test_l3_gate.py``) through ``volume_mesh`` at h = 2.5 mm, extracts the tet
boundary exactly by vertex index, and counts open and non-manifold edges, coincident vertices
at several tolerances and face-connected tet components. Writes ``tetwild_boundary.json`` in
the output directory (docs/decisions/hygiene.md H-004).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from geomcap.discretize import volume
from geomcap.discretize.mesh_util import edge_counts, tet_boundary_faces
from geomcap.discretize.surface import check_surface
from geomcap.shapes import CylinderChannel

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
step = out / src.name
shutil.copy(src, step)
rules = CylinderChannel().patch_rules("solid")
rep: dict = {}
m = volume.volume_mesh(step, 0.0025, patch_rules=rules, report=rep)
tets = np.asarray(m.cells["tetra"], dtype=np.int64)
P = np.asarray(m.points)
bnd = tet_boundary_faces(tets)
res = {"route": rep["route"], "n_tets": len(tets), "n_points": len(P),
       "n_boundary_faces": len(bnd)}
nb, nm, ndir, ne = edge_counts(bnd)
res.update(n_boundary_edges=nb, n_nonmanifold_edges=nm, n_dup_directed=ndir)
chk = check_surface(type(m)(P, {"triangle": bnd}))
res["check_surface"] = {k: chk[k] for k in ("watertight", "manifold", "n_boundary_edges",
                                            "n_nonmanifold_edges", "trimesh", "manifold3d")}
# coincident but distinct vertices
for tol in (0.0, 1e-12, 1e-9, 1e-7):
    q = np.round(P / tol).astype(np.int64) if tol else P
    _, inv = np.unique(q, axis=0, return_inverse=True)
    res[f"n_distinct_points_tol_{tol:g}"] = int(inv.max() + 1)
# unreferenced points
res["n_unreferenced_points"] = int(len(P) - np.unique(tets).size)
# non-manifold edges: where are they (which coordinates)?
d = np.concatenate([bnd[:, [0, 1]], bnd[:, [1, 2]], bnd[:, [2, 0]]])
und = np.sort(d, axis=1)
keys, cnt = np.unique(und, axis=0, return_counts=True)
bad = keys[cnt > 2]
if len(bad):
    mid = 0.5 * (P[bad[:, 0]] + P[bad[:, 1]])
    res["nonmanifold_edge_z_values"] = sorted({round(float(z), 6) for z in mid[:, 2]})[:10]
    res["nonmanifold_edge_r_from_axis"] = [
        round(float(v), 6) for v in np.percentile(
            np.hypot(mid[:, 0] - 0.2, mid[:, 1] - 0.2), [0, 50, 100])]
    res["nonmanifold_edge_counts_hist"] = {int(c): int((cnt == c).sum()) for c in set(cnt[cnt > 2])}
# tet face-connectivity components
faces = tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
fk = np.sort(faces, axis=1)
_, finv = np.unique(fk, axis=0, return_inverse=True)
owner = np.repeat(np.arange(len(tets)), 4)
order = np.argsort(finv, kind="stable")
parent = np.arange(len(tets))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


fs = finv[order]
ow = owner[order]
for i in range(1, len(fs)):
    if fs[i] == fs[i - 1]:
        ra, rb = find(ow[i]), find(ow[i - 1])
        if ra != rb:
            parent[ra] = rb
roots = np.array([find(i) for i in range(len(tets))])
_, sizes = np.unique(roots, return_counts=True)
res["n_tet_components"] = int(len(sizes))
res["component_sizes_top"] = sorted(sizes.tolist(), reverse=True)[:5]
print(json.dumps(res, indent=1, default=float))
(out / "tetwild_boundary.json").write_text(json.dumps(res, indent=1, default=float))
