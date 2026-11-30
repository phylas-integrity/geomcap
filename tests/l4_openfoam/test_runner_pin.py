"""Digest pinning of the OpenFOAM Docker image (verifier N5.3; continue.md C-004).

No Docker needed: ``foam_runner._run`` and ``shutil.which`` are replaced by a fake that
answers like the Docker CLI, so this runs in CI without the ``openfoam`` marker.
"""

from __future__ import annotations

import subprocess

import pytest

from geomcap.discretize import foam_runner as fr

PINNED_ID = "sha256:f5080db350a74a6130f248e2fd4d4fd1a8bd9309054b49ca160afe45a4d0c45b"


def test_default_image_is_tag_plus_digest():
    assert fr.DEFAULT_IMAGE == (
        "opencfd/openfoam-default:2512@sha256:"
        "33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319")
    assert fr.DEFAULT_IMAGE.startswith(fr.DEFAULT_IMAGE_TAG + "@")
    assert fr.DEFAULT_IMAGE.endswith(fr.DEFAULT_IMAGE_DIGEST)


def _fake_docker(monkeypatch, *, repo_digest: str, container_image: str | None):
    calls = []

    def run(argv, timeout=None, **kw):
        calls.append(argv)
        out, rc = "", 0
        if argv[:2] == ["docker", "version"]:
            out = "27.5.1"
        elif argv[:3] == ["docker", "image", "inspect"]:
            out = f'{PINNED_ID}|["opencfd/openfoam-default@{repo_digest}"]'
        elif argv[:2] == ["docker", "inspect"]:
            if container_image is None:
                rc = 1
            else:
                out = f"true|{container_image}"
        elif argv[:2] == ["docker", "run"]:
            out = "cid"
        elif argv[:2] == ["docker", "exec"]:
            out = "GEOMCAP|v2512|/usr/lib/openfoam/openfoam2512\n"
        return subprocess.CompletedProcess(argv, rc, out, "")

    monkeypatch.setattr(fr, "_run", run)
    monkeypatch.setattr(fr.shutil, "which", lambda name: "docker")
    monkeypatch.delenv("GEOMCAP_FOAM_IMAGE", raising=False)
    monkeypatch.delenv("GEOMCAP_FOAM_CONTAINER", raising=False)
    fr._PROBE_LOG.clear()
    return calls


def test_probe_accepts_pinned_digest_and_matching_container(monkeypatch):
    _fake_docker(monkeypatch, repo_digest=fr.DEFAULT_IMAGE_DIGEST, container_image=PINNED_ID)
    r = fr._probe_docker()
    assert r is not None, fr.probe_log()
    assert r.image == fr.DEFAULT_IMAGE and r.image_id == PINNED_ID and r.version == "v2512"


def test_probe_creates_container_from_pinned_reference(monkeypatch):
    calls = _fake_docker(monkeypatch, repo_digest=fr.DEFAULT_IMAGE_DIGEST,
                         container_image=None)
    assert fr._probe_docker() is not None, fr.probe_log()
    runs = [c for c in calls if c[:2] == ["docker", "run"]]
    assert runs and fr.DEFAULT_IMAGE in runs[0]


def test_probe_rejects_local_image_with_other_digest(monkeypatch):
    _fake_docker(monkeypatch, repo_digest="sha256:" + "0" * 64, container_image=PINNED_ID)
    assert fr._probe_docker() is None
    assert any("not the pinned" in m for m in fr.probe_log())


def test_probe_rejects_container_from_other_image(monkeypatch):
    _fake_docker(monkeypatch, repo_digest=fr.DEFAULT_IMAGE_DIGEST,
                 container_image="sha256:" + "1" * 64)
    assert fr._probe_docker() is None
    assert any("runs image" in m for m in fr.probe_log())


@pytest.mark.parametrize("backend", ["none", "NONE", " none "])
def test_backend_none_never_touches_docker(monkeypatch, backend):
    def boom(*a, **k):
        raise AssertionError("docker must not be called when GEOMCAP_FOAM_BACKEND=none")

    monkeypatch.setattr(fr, "_run", boom)
    monkeypatch.setattr(fr.shutil, "which", boom)
    monkeypatch.setenv("GEOMCAP_FOAM_BACKEND", backend)
    fr.get_runner.cache_clear()
    try:
        assert fr.get_runner() is None
    finally:
        fr.get_runner.cache_clear()
