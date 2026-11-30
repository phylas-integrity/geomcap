"""Tests for lane L5 (owner: L5; code under geomcap/uq).
Only L5 edits this directory.

Logs go to runs/logs/l5/ (geomcap.core.log_dir("l5")).
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from geomcap.core import log_dir, runs_dir


def gate_root(name: str):
    """Per-gate working directory ``runs/test/l5/<name>/`` (created).

    The two L5 gates never share a directory, and never touch ``runs/uq/``, which belongs
    to ``examples/run_uq.py`` (verifier F4.3; docs/decisions/continue.md C-003)."""
    d = runs_dir() / "test" / "l5" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def l5_gate_root():
    return gate_root


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


@pytest.fixture
def gate_log(request):
    """``gate_log(payload)`` writes ``runs/logs/l5/<test name>.json`` and returns the path."""

    def write(payload: dict):
        name = request.node.name.replace("[", "_").replace("]", "").replace("/", "_")
        path = log_dir("l5") / f"{name}.json"
        body = {"test": request.node.nodeid,
                "written": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **payload}
        path.write_text(json.dumps(body, indent=2, default=_default) + "\n",
                        encoding="utf-8", newline="\n")
        return path

    return write
