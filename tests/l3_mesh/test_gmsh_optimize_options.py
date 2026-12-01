"""Opt-in Gmsh optimiser keys of the worker job (docs/decisions/cfd-accuracy.md CFD-009).

Absent keys leave the Gmsh defaults untouched; ``optimize_netgen=1`` runs the Netgen
optimiser, which Gmsh announces in its log.
"""

from __future__ import annotations

import pytest

from geomcap.discretize import gmsh_worker
from geomcap.discretize.mesh_util import run_worker


@pytest.fixture(scope="module")
def box_step(tmp_path_factory):
    import build123d as bd

    p = tmp_path_factory.mktemp("opt") / "slab.step"
    bd.export_step(bd.Box(1.0, 0.5, 0.05, align=(bd.Align.MIN,) * 3), str(p),
                   unit=bd.Unit.M)
    return p


def test_option_map():
    assert gmsh_worker.OPTIMIZE_OPTIONS == {"optimize": "Mesh.Optimize",
                                            "optimize_netgen": "Mesh.OptimizeNetgen",
                                            "optimize_threshold": "Mesh.OptimizeThreshold"}


def test_netgen_runs_only_when_requested(box_step, tmp_path):
    base = run_worker(box_step, tmp_path / "base.msh", 3, 0.1)
    net = run_worker(box_step, tmp_path / "net.msh", 3, 0.1, optimize_netgen=1)
    assert base["ok"] and net["ok"]
    assert base["n_elements"] > 0 and net["n_elements"] > 0
    assert not any("Netgen" in line for line in base["log"])
    assert any("Netgen" in line for line in net["log"])
