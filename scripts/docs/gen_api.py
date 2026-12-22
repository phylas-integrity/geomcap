"""Generate the API reference pages in docs/api/ from the source, without importing geomcap.

The reference is built from the abstract syntax tree, so it needs none of the heavy
dependencies (JAX, OCP, Gmsh) and cannot drift from the code: tests/docs/test_api_reference.py
fails if the committed pages differ from what this script writes.

    uv run python scripts/docs/gen_api.py            # rewrite docs/api/
    uv run python scripts/docs/gen_api.py --check    # exit 1 if docs/api/ is stale
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "geomcap"
OUT = ROOT / "docs" / "api"
BLOB = "https://github.com/phylas-integrity/geomcap/blob/main"

#: page name -> (title, one-paragraph description, subpackage directory or module file)
SECTIONS = {
    "core": ("core", "Parameters, geometry protocol, mesh container and shared types.", "core"),
    "shapes": ("shapes", "The shipped geometries: the DFG cylinder channel and NACA 4-digit "
               "sections.", "shapes"),
    "cad": ("cad", "Exact B-rep construction, STEP/IGES/BREP/STL I/O and healing (OCCT).",
            "cad"),
    "diff": ("diff", "Differentiable SDFs, smoothed indicator and boundary velocity in pure JAX.",
             "diff"),
    "discretize": ("discretize", "Gmsh meshing, patch tagging, and the OpenFOAM case writers "
                   "and runners.", "discretize"),
    "uq": ("uq", "Priors, Sobol sampling, the per-realisation driver and moment estimates.",
           "uq"),
    "viz": ("viz", "GLB export with per-vertex fields and field helpers.", "viz"),
    "bridges": ("bridges", "Plain-array functions for external JAX solvers.", "bridges"),
    "misc": ("parallel and top level", "Top-level package and process-pool helpers.", None),
}


def _public(name: str) -> bool:
    return not name.startswith("_")


def _escape(text: str) -> str:
    """Make a docstring safe for Markdown.

    Double backticks become single ones. Outside code spans and indented code blocks, a ``<``
    that starts something like an HTML tag is escaped so it is shown, not swallowed.
    """
    out_lines = []
    for line in text.replace("``", "`").split(chr(10)):
        if line.startswith("    "):
            out_lines.append(line)
            continue
        parts = re.split(r"(`[^`]*`)", line)
        out_lines.append("".join(
            part if i % 2 else re.sub(r"<(?=[A-Za-z/!])", "&lt;", part)
            for i, part in enumerate(parts)))
    return chr(10).join(out_lines)


def _doc(node) -> str:
    d = ast.get_docstring(node)
    return _escape(d) if d else ""


def _sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    sig = f"{node.name}({args}){ret}"
    return sig


def _decorators(node) -> list[str]:
    return [ast.unparse(d) for d in node.decorator_list]


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _render_function(node, level: str, rel: str, owner: str | None = None) -> list[str]:
    prop = "property" in _decorators(node)
    name = f"{owner}.{node.name}" if owner else node.name
    lines = [f"{level} `{name}`", ""]
    if prop:
        lines += [f"```python\n@property\n{_sig(node)}\n```", ""]
    else:
        extra = [d for d in _decorators(node) if d in ("staticmethod", "classmethod")]
        deco = "".join(f"@{d}\n" for d in extra)
        lines += [f"```python\n{deco}{_sig(node)}\n```", ""]
    doc = _doc(node)
    lines += [doc if doc else "*No docstring.*", ""]
    lines += [f"[source]({BLOB}/{rel}#L{node.lineno})", ""]
    return lines


def _render_class(node: ast.ClassDef, rel: str) -> list[str]:
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    head = f"class {node.name}({bases})" if bases else f"class {node.name}"
    lines = [f"### `{node.name}`", "", f"```python\n{head}\n```", ""]
    doc = _doc(node)
    lines += [doc if doc else "*No docstring.*", ""]
    lines += [f"[source]({BLOB}/{rel}#L{node.lineno})", ""]
    for x in node.body:
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            _public(x.name) or x.name == "__call__"
        ):
            lines += _render_function(x, "####", rel, owner=node.name)
    return lines


def _render_module(path: Path) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf8"))
    lines = [f"## `{_module_name(path)}`", ""]
    doc = _doc(tree)
    lines += [doc if doc else "*No module docstring.*", ""]
    lines += [f"Source: [`{rel}`]({BLOB}/{rel})", ""]
    for x in tree.body:
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and _public(x.name):
            lines += _render_function(x, "###", rel)
        elif isinstance(x, ast.ClassDef) and _public(x.name):
            lines += _render_class(x, rel)
    return lines


def _files(sub: str | None) -> list[Path]:
    if sub is None:
        return [PKG / "__init__.py", PKG / "parallel.py"]
    d = PKG / sub
    init = [d / "__init__.py"] if (d / "__init__.py").exists() else []
    rest = sorted(p for p in d.glob("*.py") if p.name != "__init__.py" and _public(p.stem))
    return init + rest


def render_all() -> dict[Path, str]:
    pages: dict[Path, str] = {}
    index = [
        "# API reference",
        "",
        "Every public module, function, class and method of `geomcap`, with its signature and",
        "docstring. The pages are generated from the source by `scripts/docs/gen_api.py` and a",
        "test fails if they are stale. Names that start with an underscore are private and are",
        "not listed.",
        "",
        "| Page | Contents | Public functions | Public classes |",
        "|---|---|---|---|",
    ]
    for key, (title, desc, sub) in SECTIONS.items():
        files = _files(sub)
        n_fn = n_cls = 0
        body = [f"# `geomcap.{title}`" if sub else "# Top level", "", desc, ""]
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf8"))
            n_fn += sum(isinstance(x, ast.FunctionDef) and _public(x.name) for x in tree.body)
            n_cls += sum(isinstance(x, ast.ClassDef) and _public(x.name) for x in tree.body)
            body += _render_module(f)
        pages[OUT / f"{key}.md"] = "\n".join(body).rstrip() + "\n"
        index.append(f"| [{title}]({key}.md) | {desc} | {n_fn} | {n_cls} |")
    index += ["", "The theory behind these functions is in the",
              "[theory book](https://phylas-integrity.github.io/geomcap/theory/); how they fit",
              "together is in the [architecture](../architecture.md).", ""]
    pages[OUT / "index.md"] = "\n".join(index)
    return pages


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    pages = render_all()
    stale = [p for p, text in pages.items()
             if not p.exists() or p.read_bytes().replace(b"\r\n", b"\n") != text.encode("utf8")]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for p, text in pages.items():
        with open(p, "w", encoding="utf8", newline="\n") as fh:
            fh.write(text)
    print(f"wrote {len(pages)} pages to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
