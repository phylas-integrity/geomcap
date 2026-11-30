"""Regenerate every 2D README visual, then check sizes and limits.

    uv run python scripts/visuals2d/make_all.py [--check-only]

Writes docs/assets/img/pipeline.svg, anim_shape_sweep.gif, anim_uq_samples.gif and
fig_*.png, and runs/visuals/README_2d_snippet.md. Deterministic: no random numbers, fixed
figure sizes and dpi, PNG/GIF written without timestamps. A missing input under ``runs/``
stops the run (nothing is drawn from invented data). Exit code 1 if a limit is broken.
"""

from __future__ import annotations

import sys
import time

from _vis import IMG, ROOT
from PIL import Image

LIMITS = {".svg": 100_000, ".gif": 4_000_000, ".png": 600_000}
STEPS = [
    ("pipeline.svg", "make_pipeline_svg"),
    ("static figures", "static_figs"),
    ("anim_shape_sweep.gif", "anim_shape_sweep"),
    ("anim_uq_samples.gif", "anim_uq_samples"),
    ("README snippet", "make_snippet"),
]
OWNED = ["pipeline.svg", "anim_shape_sweep.gif", "anim_uq_samples.gif"]


def check() -> int:
    bad = 0
    files = [IMG / f for f in OWNED] + sorted(IMG.glob("fig_*.png"))
    for p in files:
        size = p.stat().st_size
        line = f"{p.relative_to(ROOT).as_posix():42s} {size / 1024:8.1f} KB"
        ok = size < LIMITS[p.suffix]
        if p.suffix in (".png", ".gif"):
            with Image.open(p) as im:
                frames = getattr(im, "n_frames", 1)
                line += f"  {im.width}x{im.height}  frames={frames}"
                if p.suffix == ".png":
                    ok &= im.width <= 1600
                else:
                    ok &= im.width == 800 and frames > 1 and im.info.get("loop") == 0
        print(("OK   " if ok else "FAIL ") + line)
        bad += not ok
    return bad


def main(argv: list[str]) -> int:
    import importlib

    if "--check-only" not in argv:
        for label, mod in STEPS:
            t0 = time.perf_counter()
            importlib.import_module(mod).main()
            print(f"{label}: done ({time.perf_counter() - t0:.0f} s)", flush=True)
    return 1 if check() else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
