"""Import isolation (spec Part A §2 rules 9-10, §4 Phase 0 gate).

(a) Runtime: a fresh interpreter importing geomcap, geomcap.diff.*, geomcap.uq.*,
    geomcap.shapes.*, geomcap.core.* and geomcap.bridges.* must not pull in any heavy or
    copyleft back-end.
(b) Static: AST scan of every import statement (any scope, including lazy imports inside
    functions) in geomcap/diff/** and geomcap/uq/**.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "geomcap"
FORBIDDEN = ("OCP", "gmsh", "foamlib", "build123d", "cadquery", "cadquery_ocp",
             "classy_blocks", "pytetwild")
STDLIB = set(sys.stdlib_module_names)

LIGHT_MODULES = [
    "geomcap",
    "geomcap.core", "geomcap.core.types", "geomcap.core.params", "geomcap.core.mesh",
    "geomcap.core.geometry",
    "geomcap.diff", "geomcap.diff.sdf", "geomcap.diff.indicator", "geomcap.diff.velocity",
    "geomcap.uq", "geomcap.uq.priors", "geomcap.uq.sampling", "geomcap.uq.moments",
    "geomcap.shapes", "geomcap.shapes.cylinder_channel", "geomcap.shapes.naca4",
    "geomcap.bridges", "geomcap.bridges.cfdlab",
    "geomcap.parallel",
    # used by the theory book's notebooks for their pure NumPy helpers (book/CONTRIBUTING-book.md)
    "geomcap.discretize.mesh_util", "geomcap.discretize.volume", "geomcap.discretize.foam_case",
]

_PROBE = r"""
import importlib, json, sys
mods = json.loads(sys.argv[1])
for m in mods:
    importlib.import_module(m)
# exercise the JAX parts too, so lazy paths inside them are covered
import jax.numpy as jnp
from geomcap.shapes import CylinderChannel, Naca4
for g in (CylinderChannel(), Naca4()):
    g.sdf()(g.boundary_points(8)(g.theta), g.theta).block_until_ready()
    g.with_theta(g.theta)
forbidden = json.loads(sys.argv[2])
loaded = sorted(k for k in sys.modules if k.split(".")[0] in forbidden)
print(json.dumps(loaded))
"""


def test_runtime_import_isolation():
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(LIGHT_MODULES), json.dumps(FORBIDDEN)],
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == [], f"forbidden modules imported: {loaded}"


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import: stays inside the same package
                rel = ".".join(path.relative_to(PKG.parent).with_suffix("").parts[:-1])
                out.append((node.lineno, f"{rel}.{node.module or ''}".rstrip(".")))
            else:
                out.append((node.lineno, node.module or ""))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "import_module"):
            out.append((node.lineno, "<dynamic import_module>"))
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            out.append((node.lineno, "<dynamic __import__>"))
    return out


def _files(sub: str) -> list[Path]:
    files = sorted((PKG / sub).rglob("*.py"))
    assert files, f"no files under geomcap/{sub}"
    return files


@pytest.mark.parametrize("path", _files("diff"), ids=lambda p: p.name)
def test_diff_imports_only_jax_numpy_stdlib(path):
    bad = []
    for line, mod in _imports(path):
        top = mod.split(".")[0]
        ok = (
            top in ("jax", "numpy", "__future__") or top in STDLIB
            or mod == "geomcap" or mod == "geomcap.diff" or mod.startswith("geomcap.diff.")
        )
        if not ok:
            bad.append(f"{path.name}:{line}: {mod}")
    assert not bad, "geomcap/diff may import only jax/numpy/stdlib/geomcap.diff:\n" + "\n".join(
        bad)


@pytest.mark.parametrize("path", _files("uq"), ids=lambda p: p.name)
def test_uq_imports_no_heavy_backends(path):
    bad = [f"{path.name}:{line}: {mod}" for line, mod in _imports(path)
           if mod.split(".")[0] in FORBIDDEN or mod.startswith("<dynamic")]
    assert not bad, "geomcap/uq must not import heavy/copyleft back-ends:\n" + "\n".join(bad)


def test_only_gmsh_worker_imports_gmsh():
    bad = []
    for path in sorted(PKG.rglob("*.py")):
        if path.name == "gmsh_worker.py":
            continue
        bad += [f"{path.relative_to(PKG)}:{ln}" for ln, m in _imports(path)
                if m.split(".")[0] == "gmsh"]
    assert not bad, "gmsh may be imported only by discretize/gmsh_worker.py:\n" + "\n".join(bad)


def test_only_openfoam_module_imports_foamlib():
    bad = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG)
        if rel.parts[0] == "discretize" and (
            path.name == "openfoam.py" or path.name.startswith("foam_")
        ):
            continue
        bad += [f"{rel}:{ln}" for ln, m in _imports(path)
                if m.split(".")[0] in ("foamlib", "classy_blocks")]
    assert not bad, "foamlib/classy_blocks only in discretize/openfoam.py, foam_*.py:\n" + (
        "\n".join(bad))
