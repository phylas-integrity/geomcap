"""Materialisation driver: manifests, failure log, no silent drops (no CAD needed)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np
import pytest

from geomcap.core.mesh import Mesh, PatchRule
from geomcap.shapes import CylinderChannel
from geomcap.uq import sampling


@dataclass(frozen=True)
class FakeGeometry:
    """Stand-in Geometry: writes tiny files, optionally fails one step."""

    theta: np.ndarray
    fail: str = ""
    space: object = CylinderChannel().space
    name = "fake"
    volume_domain = "fluid"
    w = 0.01

    def with_theta(self, theta):
        return replace(self, theta=np.asarray(theta))

    def _key_extra(self):
        return (self.w,)

    def _maybe_fail(self, what):
        if self.fail == what:
            raise RuntimeError(f"injected {what} failure")

    def to_step(self, path, *, domain="solid"):
        self._maybe_fail("step")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"ISO-10303-21; {domain}\n")
        return path

    def to_stl(self, path, h, *, domain="solid"):
        self._maybe_fail("stl")
        path.write_text(f"solid fake {h}\n")
        return path

    def patch_rules(self, domain="fluid"):
        return (PatchRule("body", "any"),)

    def volume_mesh(self, h, kind="tet", *, domain=None):
        self._maybe_fail("mesh")
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        tet = np.array([[0, 1, 2, 3]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        return Mesh(pts, {"tetra": tet}, patches={"_untagged": {"triangle": faces}})

    def to_openfoam(self, case_dir, **opts):
        self._maybe_fail("case")
        (case_dir / "system").mkdir(parents=True, exist_ok=True)
        (case_dir / "system" / "controlDict").write_text(json.dumps(opts))
        return case_dir


THETA = np.array([0.2, 0.2, 0.05])


def test_materialise_ok_writes_manifest(tmp_path):
    m = sampling.materialise(FakeGeometry(THETA), tmp_path / "0000", h=0.01,
                             steps=("step", "stl", "case"))
    assert m["status"] == "ok" and m["failed_steps"] == []
    disk = json.loads((tmp_path / "0000" / "manifest.json").read_text())
    assert disk["status"] == "ok" and disk["theta"] == {"cx": 0.2, "cy": 0.2, "r": 0.05}
    assert set(disk["steps"]) == {"step", "stl", "case"}
    assert (tmp_path / "0000" / "solid.step").is_file()
    assert (tmp_path / "0000" / "fluid.step").is_file()
    assert disk["stl_deflection"] == pytest.approx(0.001)
    assert json.loads((tmp_path / "0000" / "case" / "system" / "controlDict").read_text()) == {
        "level": 1, "route": "A"}


def test_step_failure_is_recorded_and_other_steps_still_run(tmp_path):
    m = sampling.materialise(FakeGeometry(THETA, fail="stl"), tmp_path / "x", h=0.01,
                             steps=("step", "stl", "case"))
    assert m["status"] == "failed" and m["failed_steps"] == ["stl"]
    assert "injected stl failure" in m["steps"]["stl"]["error"]
    assert "Traceback" in m["steps"]["stl"]["traceback"]
    assert m["steps"]["step"]["status"] == "ok" and m["steps"]["case"]["status"] == "ok"


def test_mesh_with_untagged_faces_fails(tmp_path):
    m = sampling.materialise(FakeGeometry(THETA), tmp_path / "m", h=0.01, steps=("mesh",))
    assert m["status"] == "failed"
    assert "untagged" in m["steps"]["mesh"]["error"]


def test_materialise_all_serial_never_drops_failures(tmp_path):
    gs = [FakeGeometry(THETA), FakeGeometry(THETA, fail="case"), FakeGeometry(THETA)]
    recs = sampling.materialise_all(gs, tmp_path, workers=1, h=0.01,
                                    steps=("step", "case"))
    assert [r["id"] for r in recs] == ["0000", "0001", "0002"]
    assert [r["status"] for r in recs] == ["ok", "failed", "ok"]
    summ = json.loads((tmp_path / "materialise_summary.json").read_text())
    assert summ["n_total"] == 3 and summ["n_failed"] == 1 and summ["n_ok"] == 2
    assert summ["per_id"]["0001"]["failed_steps"] == ["case"]
    fails = json.loads((tmp_path / "materialise_failures.json").read_text())
    assert [f["id"] for f in fails["failures"]] == ["0001"]
    hist = (tmp_path / "failures.jsonl").read_text().splitlines()
    assert len(hist) == 1 and json.loads(hist[0])["id"] == "0001"


def test_worker_exception_becomes_failed_record(tmp_path):
    def boom(job):
        raise MemoryError("worker died")

    recs = sampling._parallel_map(boom, [object()], ["0007"], [tmp_path / "0007"], 1, "worker")
    assert recs[0]["status"] == "failed" and recs[0]["failed_steps"] == ["worker"]
    assert "worker died" in json.loads((tmp_path / "0007" / "manifest.json").read_text())[
        "steps"]["worker"]["error"]


def test_hard_crash_in_one_parallel_job_fails_only_that_job(tmp_path):
    """A worker that dies abruptly (os._exit) must not take the other jobs down with it."""
    jobs = ["1 + 1", "__import__('os')._exit(7)", "2 + 2"]
    ids = ["a", "b", "c"]
    recs = sampling._parallel_map(eval, jobs, ids, [tmp_path / i for i in ids], 2, "worker")
    assert recs[0] == 2 and recs[2] == 4
    assert recs[1]["status"] == "failed" and "BrokenProcessPool" in recs[1]["steps"][
        "worker"]["error"]


def test_materialise_all_process_pool_real_geometry_no_steps(tmp_path):
    """Spawn pool with 2 workers, real (picklable) CylinderChannel realisations."""
    _, _, gs = sampling.default_study(n=4)
    recs = sampling.materialise_all(gs, tmp_path, workers=2, h=0.01, steps=())
    assert [r["status"] for r in recs] == ["ok"] * 4
    assert len({r["pid"] for r in recs}) >= 1
    for r, g in zip(recs, gs, strict=True):
        assert r["theta"] == {n: float(v) for n, v in zip(g.space.names, g.theta, strict=True)}


def test_worker_cap_and_argument_checks(tmp_path):
    with pytest.raises(ValueError, match="cap"):
        sampling.materialise_all([], tmp_path, workers=5, h=0.01)
    with pytest.raises(TypeError):
        sampling.materialise_all([], tmp_path, workers=1)
    with pytest.raises(ValueError, match="unknown steps"):
        sampling.materialise(FakeGeometry(THETA), tmp_path, h=0.01, steps=("solve",))
