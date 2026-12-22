"""OpenFOAM execution backends (owner: L4).

One runner interface (``Runner`` protocol, CONTRACT §5.4) with interchangeable backends,
tried in the order of spec Part B §4:

* ``DockerRunner``: one long-lived container (default name ``geomcap-foam``, started with
  ``sleep infinity`` from the official image), commands via ``docker exec ... bash -lc``.
  Cases live on the container filesystem under ``/cases/<case id>``, never on a bind mount;
  they are copied in and out with ``docker cp``. Each host case directory maps to its own
  container directory, so several cases can run concurrently.
* ``WslRunner``: ``wsl -d Ubuntu -u root``; cases copied to ``/root/geomcap_cases``. Only
  used when Docker is unavailable and an OpenFOAM install is found inside the distribution.

``get_runner()`` is cached, never pulls an image, never launches Docker Desktop, and never
does anything that could raise UAC. Environment overrides:

* ``GEOMCAP_FOAM_BACKEND``: ``none`` (always None), ``docker`` or ``wsl`` (only that one).
* ``GEOMCAP_FOAM_IMAGE``: image reference (default ``DEFAULT_IMAGE``, i.e.
  ``opencfd/openfoam-default:2512@sha256:33fb575a...f319``: the tag is kept for readable
  logs, the digest is what Docker resolves). When the reference carries a digest, the
  probe checks that the local image's RepoDigests contain it and that an existing
  container was created from that same image id; otherwise the backend is rejected with
  the reason in ``probe_log()`` (verifier N5.3).
* ``GEOMCAP_FOAM_CONTAINER``: container name (default ``geomcap-foam``).
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

DEFAULT_IMAGE_TAG = "opencfd/openfoam-default:2512"
DEFAULT_IMAGE_DIGEST = "sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319"
#: Pinned by digest (D-016, verifier N5.3); the tag only makes logs readable.
DEFAULT_IMAGE = f"{DEFAULT_IMAGE_TAG}@{DEFAULT_IMAGE_DIGEST}"
DEFAULT_CONTAINER = "geomcap-foam"
CONTAINER_ROOT = "/cases"
WSL_DISTRO = "Ubuntu"
WSL_ROOT = "/root/geomcap_cases"
_PROBE_TIMEOUT = 20.0


@runtime_checkable
class Runner(Protocol):
    """Frozen interface (CONTRACT §5.4)."""

    name: str
    flavour: str
    version: str

    def run(self, case_dir: Path, argv: list[str], log_path: Path,
            timeout: float | None = None) -> int:
        """Run ``argv`` in ``case_dir``, log to ``log_path``, return the exit code."""


def flavour_from_version(version: str) -> str:
    """``v2512`` -> ``openfoam.com``; ``12`` -> ``openfoam.org``; else ``unknown``."""
    v = version.strip()
    if re.fullmatch(r"v\d{4}", v):
        return "openfoam.com"
    if re.fullmatch(r"\d+(\.\d+)?", v):
        return "openfoam.org"
    return "unknown"


def case_id(case_dir: Path) -> str:
    """Stable, unique, filesystem-safe id of a host case directory."""
    p = Path(case_dir).resolve()
    h = hashlib.sha1(str(p).lower().encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", p.name)[:40] or "case"
    return f"{stem}-{h}"


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(argv: list[str], timeout: float | None = None, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, creationflags=_no_window(), **kw)


def _shell_cmd(argv: list[str], log_name: str, timeout: float | None) -> str:
    """bash snippet: run argv (a single ``bash -c`` string is passed through), log to file."""
    cmd = " ".join(shlex.quote(a) for a in argv)
    if timeout is not None:
        cmd = f"timeout -s KILL {int(max(1, timeout))} {cmd}"
    return f"{cmd} > {shlex.quote(log_name)} 2>&1"


def _exec_argv(container: str, script: str, env_script: str = "", user: str = "") -> list[str]:
    """``docker exec`` argv for a login-shell bash script; ``env_script`` is sourced first
    (images whose login shell does not load OpenFOAM, e.g. the openfoam.org images, whose
    ``/etc/bash.bashrc`` sources it only for interactive shells)."""
    if env_script:
        script = f"source {shlex.quote(env_script)} >/dev/null 2>&1; {script}"
    return ["docker", "exec", *(["-u", user] if user else []), container, "bash", "-lc",
            script]


class DockerRunner:
    """``docker exec`` into one long-lived container; cases copied with ``docker cp``."""

    name = "docker"

    def __init__(self, container: str, image: str, flavour: str, version: str,
                 project_dir: str = "", digest: str = "", image_id: str = "",
                 env_script: str = "", user: str = ""):
        self.env_script = env_script   # sourced before every command ("" = none)
        self.user = user               # docker exec -u ("" = the image's user)
        self.probe_timeout = _PROBE_TIMEOUT   # docker_runner() raises it
        self.container = container
        self.image = image
        self.flavour = flavour
        self.version = version
        self.project_dir = project_dir
        self.digest = digest
        self.image_id = image_id

    def __repr__(self) -> str:
        return (f"DockerRunner(container={self.container!r}, image={self.image!r}, "
                f"flavour={self.flavour!r}, version={self.version!r})")

    # -- low level ---------------------------------------------------------------------
    def exec(self, script: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run a bash script in a login shell (OpenFOAM environment loaded)."""
        return _run(_exec_argv(self.container, script, self.env_script, self.user),
                    timeout=timeout)

    def remote_dir(self, case_dir: Path) -> str:
        """Path of the case inside the container."""
        return f"{CONTAINER_ROOT}/{case_id(case_dir)}"

    def ensure_running(self) -> None:
        """Start the container again if it stopped (e.g. Docker restarted after a host
        sleep); recreate it from the image if it was removed. No remote state is assumed:
        every ``run`` copies the case in afresh and recreates ``/cases``."""
        r = _run(["docker", "inspect", "-f", "{{.State.Running}}", self.container],
                 timeout=self.probe_timeout)
        if r.returncode == 0 and r.stdout.strip() == "true":
            return
        if r.returncode == 0:
            r = _run(["docker", "start", self.container], timeout=120)
        else:
            r = _run(["docker", "run", "-d", "--name", self.container, "--entrypoint",
                      "sleep", self.image, "infinity"], timeout=120)
            if r.returncode != 0 and "already in use" in r.stderr:
                r = _run(["docker", "start", self.container], timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"cannot (re)start container {self.container}: "
                               f"{r.stderr.strip()[:300]}")

    def copy_in(self, case_dir: Path) -> str:
        """Copy the case into the container and return its remote path."""
        case_dir = Path(case_dir).resolve()
        self.ensure_running()
        rdir = self.remote_dir(case_dir)
        r = self.exec(f"rm -rf {shlex.quote(rdir)} && mkdir -p {CONTAINER_ROOT}", timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"docker exec (prepare {rdir}) failed: {r.stderr.strip()}")
        r = _run(["docker", "cp", str(case_dir), f"{self.container}:{rdir}"], timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"docker cp in failed: {r.stderr.strip()}")
        return rdir

    def copy_out(self, case_dir: Path) -> None:
        """Copy the case back from the container into ``case_dir``."""
        case_dir = Path(case_dir).resolve()
        rdir = self.remote_dir(case_dir)
        r = _run(["docker", "cp", f"{self.container}:{rdir}/.", str(case_dir)], timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"docker cp out failed: {r.stderr.strip()}")

    def cleanup(self, case_dir: Path) -> None:
        """Remove the case from the container."""
        self.exec(f"rm -rf {shlex.quote(self.remote_dir(case_dir))}", timeout=120)

    # -- frozen interface --------------------------------------------------------------
    def run(self, case_dir: Path, argv: list[str], log_path: Path,
            timeout: float | None = None, *, copy_in: bool = True,
            copy_out: bool = True, cleanup: bool = True) -> int:
        """Copy the case in, run ``argv`` in it, copy the whole case (and log) back, then
        delete the container copy (``cleanup``; every run copies the case in afresh).

        ``log_path`` is a host path; the command's stdout+stderr go there. Returns the
        exit code (137 if the in-container ``timeout`` killed it).
        """
        case_dir = Path(case_dir).resolve()
        log_path = Path(log_path)
        rdir = self.copy_in(case_dir) if copy_in else self.remote_dir(case_dir)
        log_name = ".geomcap_run.log"
        script = f"cd {shlex.quote(rdir)} && " + _shell_cmd(argv, log_name, timeout)
        sub_timeout = None if timeout is None else timeout + 120
        try:
            r = self.exec(script, timeout=sub_timeout)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = 124
        if copy_out:
            self.copy_out(case_dir)
            if cleanup:
                self.cleanup(case_dir)
        tmp_log = case_dir / log_name
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if tmp_log.exists():
            data = tmp_log.read_bytes()
            tmp_log.unlink()
            log_path.write_bytes(data)
        else:
            log_path.write_text(f"[geomcap] no log produced; exit {code}\n", newline="\n")
        return code


class WslRunner:
    """``wsl -d <distro> -u root``; cases copied to ``/root/geomcap_cases/<case id>``."""

    name = "wsl"

    def __init__(self, distro: str, bashrc: str, flavour: str, version: str):
        self.distro = distro
        self.bashrc = bashrc
        self.flavour = flavour
        self.version = version

    def exec(self, script: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run a bash script in a WSL login shell with the OpenFOAM environment sourced."""
        full = f"source {shlex.quote(self.bashrc)} >/dev/null 2>&1; {script}"
        return _run(["wsl", "-d", self.distro, "-u", "root", "--", "bash", "-lc", full],
                    timeout=timeout)

    @staticmethod
    def _wsl_path(p: Path) -> str:
        s = str(Path(p).resolve())
        drive, rest = s[0].lower(), s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"

    def run(self, case_dir: Path, argv: list[str], log_path: Path,
            timeout: float | None = None) -> int:
        """Copy the case into WSL, run ``argv``, copy the case back, return the exit code."""
        case_dir = Path(case_dir).resolve()
        rdir = f"{WSL_ROOT}/{case_id(case_dir)}"
        host = shlex.quote(self._wsl_path(case_dir))
        log_name = ".geomcap_run.log"
        script = (f"rm -rf {rdir} && mkdir -p {WSL_ROOT} && cp -r {host} {rdir} && "
                  f"cd {rdir} && {{ {_shell_cmd(argv, log_name, timeout)}; }}; c=$?; "
                  f"cp -r {rdir}/. {host}/; exit $c")
        try:
            code = self.exec(script, timeout=None if timeout is None else timeout + 300).returncode
        except subprocess.TimeoutExpired:
            code = 124
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_log = case_dir / log_name
        if tmp_log.exists():
            log_path.write_bytes(tmp_log.read_bytes())
            tmp_log.unlink()
        return code


# --- probing ----------------------------------------------------------------------------
_PROBE_LOG: list[str] = []


def probe_log() -> list[str]:
    """Messages recorded by the last ``get_runner()`` probe (why a backend was rejected)."""
    return list(_PROBE_LOG)


def _probe_docker(image: str | None = None, container: str | None = None,
                  env_script: str = "", user: str = "",
                  probe_timeout: float = _PROBE_TIMEOUT) -> DockerRunner | None:
    image = image or os.environ.get("GEOMCAP_FOAM_IMAGE", DEFAULT_IMAGE)
    container = container or os.environ.get("GEOMCAP_FOAM_CONTAINER", DEFAULT_CONTAINER)
    if shutil.which("docker") is None:
        _PROBE_LOG.append("docker: executable not on PATH")
        return None
    try:
        r = _run(["docker", "version", "--format", "{{.Server.Version}}"], timeout=probe_timeout)
        if r.returncode != 0 or not r.stdout.strip():
            _PROBE_LOG.append(f"docker: engine not answering: {r.stderr.strip()[:300]}")
            return None
        # never pull at probe time: the image must already be present
        r = _run(["docker", "image", "inspect", image, "--format",
                  "{{.Id}}|{{json .RepoDigests}}"], timeout=probe_timeout)
        if r.returncode != 0:
            _PROBE_LOG.append(f"docker: image {image} not present locally (not pulling)")
            return None
        image_id, _, digest = r.stdout.strip().partition("|")
        want = image.rpartition("@")[2] if "@" in image else ""
        if want and want not in digest:
            _PROBE_LOG.append(f"docker: local image has RepoDigests {digest}, "
                              f"not the pinned {want}")
            return None
        r = _run(["docker", "inspect", "-f", "{{.State.Running}}|{{.Image}}", container],
                 timeout=probe_timeout)
        running, _, cont_image = r.stdout.strip().partition("|")
        if r.returncode == 0 and cont_image != image_id:
            _PROBE_LOG.append(f"docker: container {container} runs image {cont_image}, not "
                              f"{image_id} ({image}); remove it (docker rm -f {container}) "
                              "so it is recreated from the pinned image")
            return None
        if r.returncode != 0:
            r = _run(["docker", "run", "-d", "--name", container, "--entrypoint", "sleep",
                      image, "infinity"], timeout=120)
            if r.returncode != 0 and "already in use" not in r.stderr:
                _PROBE_LOG.append(f"docker: cannot start container: {r.stderr.strip()[:300]}")
                return None
        elif running != "true":
            r = _run(["docker", "start", container], timeout=120)
            if r.returncode != 0:
                _PROBE_LOG.append(f"docker: cannot start container: {r.stderr.strip()[:300]}")
                return None
        for _ in range(10):  # a concurrent creator may still be starting it
            r = _run(_exec_argv(container,
                                'echo "GEOMCAP|$WM_PROJECT_VERSION|$WM_PROJECT_DIR"',
                                env_script, user), timeout=probe_timeout)
            if r.returncode == 0:
                break
            time.sleep(1.0)
        m = re.search(r"GEOMCAP\|([^|\n]*)\|([^\n]*)", r.stdout)
        if r.returncode != 0 or m is None or not m.group(1):
            _PROBE_LOG.append(f"docker: OpenFOAM environment not found: {r.stderr.strip()[:300]}")
            return None
        version, pdir = m.group(1).strip(), m.group(2).strip()
        return DockerRunner(container, image, flavour_from_version(version), version, pdir,
                            digest, image_id, env_script, user)
    except (subprocess.TimeoutExpired, OSError) as exc:
        _PROBE_LOG.append(f"docker: {type(exc).__name__}: {exc}")
        return None


def _probe_wsl() -> WslRunner | None:
    if shutil.which("wsl") is None:
        _PROBE_LOG.append("wsl: executable not on PATH")
        return None
    try:
        r = subprocess.run(["wsl", "-l", "-q"], capture_output=True, timeout=_PROBE_TIMEOUT,
                           creationflags=_no_window())
        names = r.stdout.decode("utf-16-le", errors="ignore").replace("\x00", "").split()
        if WSL_DISTRO not in names:
            _PROBE_LOG.append(f"wsl: distribution {WSL_DISTRO} not installed")
            return None
        script = ("for f in /usr/lib/openfoam/openfoam*/etc/bashrc /opt/openfoam*/etc/bashrc; "
                  'do [ -f "$f" ] && { echo "BASHRC|$f"; source "$f" >/dev/null 2>&1; '
                  'echo "GEOMCAP|$WM_PROJECT_VERSION"; break; }; done; true')
        r = _run(["wsl", "-d", WSL_DISTRO, "-u", "root", "--", "bash", "-lc", script],
                 timeout=60)
        mb = re.search(r"BASHRC\|(\S+)", r.stdout)
        mv = re.search(r"GEOMCAP\|(\S+)", r.stdout)
        if mb is None or mv is None:
            _PROBE_LOG.append("wsl: no OpenFOAM installation found in the distribution")
            return None
        version = mv.group(1)
        return WslRunner(WSL_DISTRO, mb.group(1), flavour_from_version(version), version)
    except (subprocess.TimeoutExpired, OSError) as exc:
        _PROBE_LOG.append(f"wsl: {type(exc).__name__}: {exc}")
        return None


def docker_runner(image: str, container: str, *, env_script: str = "",
                  user: str = "", probe_timeout: float = 120.0) -> DockerRunner | None:
    """A ``DockerRunner`` for another image (e.g. an openfoam.org image), in its own
    container, probed like the default backend (never pulls; a digest in ``image`` is
    enforced). ``env_script`` is sourced before every command and ``user`` is passed to
    ``docker exec -u`` (the openfoam.org images need ``/opt/openfoam<N>/etc/bashrc`` and
    ``root``, because their default user cannot create ``/cases``). Not cached and
    independent of ``get_runner()``, whose default image is unchanged. Returns None, with
    the reason in ``probe_log()``, if unavailable."""
    if container == DEFAULT_CONTAINER:
        raise ValueError(f"use a container name other than {DEFAULT_CONTAINER!r}, which "
                         "belongs to the default image")
    _PROBE_LOG.clear()
    runner = _probe_docker(image, container, env_script, user, probe_timeout)
    if runner is not None:
        runner.probe_timeout = probe_timeout
    return runner


@functools.lru_cache(maxsize=1)
def get_runner() -> Runner | None:
    """First available backend, docker -> wsl, else None. Cached per process."""
    _PROBE_LOG.clear()
    choice = os.environ.get("GEOMCAP_FOAM_BACKEND", "").strip().lower()
    if choice == "none":
        _PROBE_LOG.append("GEOMCAP_FOAM_BACKEND=none")
        return None
    if choice in ("", "docker"):
        runner = _probe_docker()
        if runner is not None or choice == "docker":
            return runner
    if choice in ("", "wsl"):
        return _probe_wsl()
    _PROBE_LOG.append(f"unknown GEOMCAP_FOAM_BACKEND={choice!r}")
    return None
