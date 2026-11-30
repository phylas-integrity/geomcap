"""L3 unit checks (not gate bullets): worker protocol, quality metric, import boundary."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from geomcap.core.mesh import Mesh

DISC = Path(__file__).resolve().parents[2] / "geomcap" / "discretize"


def test_regular_tet_scaled_jacobian_is_one_and_inverted_detected():
    from geomcap.discretize.volume import mesh_quality

    p = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    t = np.array([[0, 1, 2, 3]])
    from geomcap.discretize.mesh_util import tet_signed_volumes

    if tet_signed_volumes(p, t)[0] < 0:
        t = t[:, [0, 2, 1, 3]]
    q = mesh_quality(Mesh(p, {"tetra": t}))
    assert q["min_scaled_jacobian"] == pytest.approx(1.0, abs=1e-12)
    assert q["n_inverted"] == 0
    q2 = mesh_quality(Mesh(p, {"tetra": t[:, [0, 2, 1, 3]]}))
    assert q2["n_inverted"] == 1 and q2["min_scaled_jacobian"] == pytest.approx(-1.0)


def test_equilateral_triangle_quality_is_one():
    from geomcap.discretize.volume import mesh_quality

    p = np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0]])
    q = mesh_quality(Mesh(p, {"triangle": np.array([[0, 1, 2]])}))
    assert q["min_scaled_jacobian"] == pytest.approx(1.0, abs=1e-12)


def test_worker_fails_cleanly_on_missing_step(tmp_path):
    job = {"step": str(tmp_path / "nope.step"), "out": str(tmp_path / "o.msh"), "dim": 2,
           "h": 0.1, "h_min": None, "kind": "tet", "patch_rules": []}
    jp = tmp_path / "job.json"
    jp.write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "geomcap.discretize.gmsh_worker", "--job",
                           str(jp)], capture_output=True, text=True, timeout=600)
    assert proc.returncode != 0
    rep = json.loads((tmp_path / "o.msh.report.json").read_text(encoding="utf-8"))
    for k in ("ok", "n_nodes", "n_elements", "untagged_faces", "gmsh_version",
              "wall_time_s", "log"):
        assert k in rep
    assert rep["ok"] is False and rep["error"]


def test_worker_reports_untagged_faces(l3, tmp_path):
    """A rule set that cannot match the cylinder's lateral face leaves it under
    ``_untagged`` (never silently dropped)."""
    from geomcap.core.mesh import PatchRule
    from geomcap.discretize.surface import surface_mesh

    d = l3.get_domain("fixture", "cylinder_channel", "solid")
    rules = (PatchRule("back", "plane", axis=2, value=0.0),
             PatchRule("front", "plane", axis=2, value=d.geom.w))
    rep: dict = {}
    m = surface_mesh(d.step(), 0.01, patch_rules=rules, out_path=tmp_path / "u.msh",
                     report=rep)
    assert len(rep["untagged_faces"]) == 1
    assert m.n_faces("_untagged") > 0
    assert m.n_faces("_untagged") + m.n_faces("front") + m.n_faces("back") == m.n_cells


def test_gmsh_imported_only_in_worker():
    for path in sorted(DISC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        if path.name != "gmsh_worker.py":
            assert not any(m.split(".")[0] == "gmsh" for m in mods), path.name
