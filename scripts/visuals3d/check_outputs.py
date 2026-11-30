"""Open every 3D output with Pillow: size, dimensions, frame count, non-blank check."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageSequence

import common as c

PNG_LIMIT, GIF_LIMIT = 800_000, 5_000_000


def main() -> int:
    files = sorted(c.OUT.glob("3d_*.png")) + sorted(c.OUT.glob("anim_*orbit*.gif"))
    bad = 0
    for f in files:
        im = Image.open(f)
        n = getattr(im, "n_frames", 1)
        # variance of a downscaled copy of the first and the middle frame
        vs = []
        for k in sorted({0, n // 2}):
            im.seek(k)
            small = im.convert("RGB").resize((160, 90))
            vs.append(float(np.asarray(small, float).var()))
        size = f.stat().st_size
        limit = GIF_LIMIT if f.suffix == ".gif" else PNG_LIMIT
        ok = size < limit and min(vs) > 0 and (f.suffix != ".gif" or n > 1)
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {c.rel(f):42s} {size / 1024:7.0f} KB  "
              f"{im.width}x{im.height}  frames={n:3d}  var={min(vs):.0f}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
