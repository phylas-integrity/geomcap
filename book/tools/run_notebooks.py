"""Execute the theory book's notebooks in place and check the per-cell time limit.

Run from the repository root (needs geomcap and the book group):

    uv run --group book python book/tools/run_notebooks.py               # all notebooks
    uv run --group book python book/tools/run_notebooks.py book/p2_sdf   # one folder or file

Each notebook runs with its own folder as the working directory, so it reads data with a
path such as ``../data/l2/test_eikonal_circle.json``. A cell that takes longer than
``CELL_TIMEOUT`` seconds fails the run. Outputs are written back into the notebook, which is
then committed; the published book never executes code.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

CELL_TIMEOUT = 30  # seconds per cell (book/CONTRIBUTING-book.md, "Execution")
BOOK = Path(__file__).resolve().parents[1]


def notebooks(args: list[str]) -> list[Path]:
    roots = [Path(a).resolve() for a in args] or [BOOK]
    out: list[Path] = []
    for r in roots:
        cand = [r] if r.is_file() else sorted(r.rglob("*.ipynb"))
        out += [p for p in cand if "_build" not in p.parts and ".ipynb_checkpoints" not in p.parts]
    return out


def run(path: Path) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=CELL_TIMEOUT, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    t0 = time.perf_counter()
    client.execute()
    # Keep diffs small: drop per-run execution timestamps.
    for cell in nb.cells:
        cell.get("metadata", {}).pop("execution", None)
    nbformat.write(nb, path)
    print(f"ok  {time.perf_counter() - t0:6.1f} s  {path.relative_to(BOOK)}")


def main() -> int:
    paths = notebooks(sys.argv[1:])
    if not paths:
        print("no notebooks found")
        return 1
    for p in paths:
        run(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
