"""The documentation is part of the tested surface.

* the generated API reference is current and every public name has a docstring;
* every Python block of every tutorial runs and meets its own asserts;
* the committed figures and their data file exist and are mutually consistent;
* the public tree holds no build-process files, and the prose has no em-dashes.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen_api = _load("gen_api", ROOT / "scripts" / "docs" / "gen_api.py")
run_tutorials = _load("run_tutorials", ROOT / "scripts" / "docs" / "run_tutorials.py")


# --- API reference ---------------------------------------------------------------------------
def test_api_reference_is_current():
    pages = gen_api.render_all()
    stale = [p.name for p, text in pages.items()
             if not p.exists() or p.read_bytes().replace(b"\r\n", b"\n") != text.encode("utf8")]
    assert not stale, f"run `uv run python scripts/docs/gen_api.py`; stale: {stale}"


def _public_nodes():
    for path in sorted((ROOT / "geomcap").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf8"))
        rel = path.relative_to(ROOT).as_posix()
        if path.name != "__init__.py" or path.stat().st_size:
            yield rel, "<module>", tree
        stack = [("", tree)]
        while stack:
            prefix, node = stack.pop()
            for x in node.body:
                if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if x.name.startswith("_"):
                        continue
                    yield rel, prefix + x.name, x
                    if isinstance(x, ast.ClassDef):
                        stack.append((prefix + x.name + ".", x))


def test_every_public_name_has_a_docstring():
    missing = [f"{rel}::{q}" for rel, q, node in _public_nodes() if not ast.get_docstring(node)]
    assert not missing, f"{len(missing)} public names without a docstring: {missing[:10]}"


def test_api_pages_list_every_public_module():
    text = "\n".join(p.read_text(encoding="utf8") for p in (ROOT / "docs" / "api").glob("*.md"))
    for path in (ROOT / "geomcap").rglob("*.py"):
        if path.stem.startswith("_") and path.stem != "__init__":
            continue
        rel = path.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        assert f"## `{'.'.join(parts)}`" in text, f"{'.'.join(parts)} missing from docs/api"


# --- tutorials -------------------------------------------------------------------------------
@pytest.mark.parametrize("page", sorted((ROOT / "docs" / "tutorial").glob("0*.md")),
                         ids=lambda p: p.stem)
def test_tutorial_blocks_run(page):
    parts = run_tutorials.run_page(page)
    assert any(kind == "py" for kind, _, _ in parts)


def test_tutorial_outputs_are_committed():
    """Every block that prints is followed by its recorded output."""
    fence = "`" * 3
    block = re.compile(fence + "python" + chr(10) + "(.*?)" + chr(10) + fence, re.S)
    for page in (ROOT / "docs" / "tutorial").glob("0*.md"):
        text = page.read_text(encoding="utf8")
        printing = sum("print(" in blk for blk in block.findall(text))
        assert printing == text.count(chr(10) + "Output:" + chr(10)), page.name


# --- figures ---------------------------------------------------------------------------------
def test_tutorial_figures_and_data_agree():
    data = json.loads((ROOT / "docs" / "assets" / "data" / "tutorial_figures.json")
                      .read_text(encoding="utf8"))
    for rec in data.values():
        for out in rec["outputs"]:
            assert (ROOT / out).is_file(), out
    orders = data["mask_convergence"]["data"]["observed_orders"]
    assert all(1.7 < o < 2.3 for o in orders[1:]), orders
    ge = data["gradient_check"]["data"]["abs_error_m"]
    assert ge[-1] < ge[0] / 100
    q = data["qmc_vs_mc"]["data"]
    assert q["rms_error_sobol"][-1] < q["rms_error_mc"][-1]


# --- hygiene of the public tree --------------------------------------------------------------
FORBIDDEN = ["CLAUDE.md", "AGENTS.md", "GEMINI.md", "PROGRESS.md", "BLOCKERS.md", "init.sh",
             "DECISIONS.md", "REPORT.md"]


def _tracked() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return out.splitlines()


def test_no_process_files_in_tree():
    files = _tracked()
    bad = [f for f in files
           if Path(f).name in FORBIDDEN or Path(f).name.startswith("KICKOFF")
           or f.startswith((".claude/", "docs/decisions/"))]
    assert not bad, bad


def test_no_em_dashes_in_docs_prose():
    pages = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    pages += [p for p in (ROOT / "docs").rglob("*.md") if "api" not in p.parts]
    bad = [p.relative_to(ROOT).as_posix() for p in pages
           if "\u2014" in p.read_text(encoding="utf8")]
    assert not bad, bad
