"""Execute the Python blocks of docs/tutorial/*.md and write each block's output under it.

Blocks of one page share a namespace and run in order, from the repository root. The output
of a block that prints is stored in a ``text`` block that follows the line ``Output:``.

    uv run python scripts/docs/run_tutorials.py            # run and rewrite the pages
    uv run python scripts/docs/run_tutorials.py --check    # run only; fail on any error

``run_page`` is also what tests/docs/test_tutorials.py calls.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TUT = ROOT / "docs" / "tutorial"
FENCE = re.compile(r"^```(\w+)?\s*$")


def _split(text: str) -> list[tuple[str, str]]:
    """Split a page into ('md', text) and ('py', code) parts. Output blocks are dropped."""
    parts: list[tuple[str, str]] = []
    lines = text.split("\n")
    i = 0
    buf: list[str] = []
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m and m.group(1) == "python":
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            parts.append(("md", "\n".join(buf) + ("\n" if buf else "")))
            buf = []
            parts.append(("py", "\n".join(lines[i + 1:j])))
            i = j + 1
            # drop an existing "Output:" + text block
            k = i
            while k < len(lines) and lines[k].strip() == "":
                k += 1
            if k + 1 < len(lines) and lines[k] == "Output:":
                k += 1
                while k < len(lines) and lines[k].strip() == "":
                    k += 1
                if k < len(lines) and lines[k] == "```text":
                    k += 1
                    while not lines[k].startswith("```"):
                        k += 1
                    i = k + 1
            continue
        buf.append(lines[i])
        i += 1
    parts.append(("md", "\n".join(buf)))
    return parts


def run_page(path: Path) -> list[tuple[str, str, str]]:
    """Run every Python block of ``path``; return ``[(kind, text, output)]`` per part."""
    ns: dict = {"__name__": "__tutorial__"}
    out_parts = []
    for kind, text in _split(path.read_text(encoding="utf8")):
        if kind == "md":
            out_parts.append((kind, text, ""))
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(text, f"{path.name}", "exec"), ns)  # noqa: S102
        out_parts.append((kind, text, buf.getvalue().strip("\n")))
    return out_parts


def render(parts: list[tuple[str, str, str]]) -> str:
    chunks = []
    for kind, text, output in parts:
        if kind == "md":
            chunks.append(text)
        else:
            s = f"```python\n{text}\n```\n"
            if output:
                s += f"\nOutput:\n\n```text\n{output}\n```\n"
            chunks.append(s)
    return "".join(chunks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run only, do not rewrite")
    ap.add_argument("pages", nargs="*", help="page file names (default: all)")
    args = ap.parse_args(argv)
    pages = [TUT / p for p in args.pages] if args.pages else sorted(TUT.glob("0*.md"))
    for p in pages:
        t0 = time.time()
        parts = run_page(p)
        if not args.check:
            with open(p, "w", encoding="utf8", newline="\n") as fh:
                fh.write(render(parts))
        print(f"{p.name}: ok ({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
