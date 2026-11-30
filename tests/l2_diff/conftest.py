"""Tests for lane L2 (owner: L2; code under geomcap/diff).
Only L2 edits this directory.

Logs go to runs/logs/l2/ (geomcap.core.log_dir("l2")).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from geomcap.core import log_dir


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "tolist"):
        return np.asarray(v).tolist()
    return v


@pytest.fixture
def gate_log(request):
    """``gate_log(**record)`` writes ``runs/logs/l2/<test name>.json`` and returns the path.
    Parametrized tests get one file per parameter id."""

    def write(**record):
        name = request.node.name.replace("[", "__").replace("]", "").replace("/", "_")
        path = log_dir("l2") / f"{name}.json"
        record = {"test": request.node.nodeid, **_plain(record)}
        path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
        return path

    return write
