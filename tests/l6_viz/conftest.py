"""Tests for lane L6 (owner: L6; code under geomcap/viz, geomcap/bridges).
Only L6 edits this directory.

Logs go to runs/logs/l6/ (geomcap.core.log_dir("l6")).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from geomcap.core import log_dir


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if hasattr(o, "__array__"):
        return _jsonable(np.asarray(o))
    return o


@pytest.fixture
def l6_log():
    """``l6_log(test_name, payload) -> Path``: write runs/logs/l6/<test_name>.json."""

    def write(name: str, payload: dict):
        path = log_dir("l6") / f"{name}.json"
        path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8",
                        newline="\n")
        return path

    return write
