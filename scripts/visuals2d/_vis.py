"""Shared helpers for the README visuals (``scripts/visuals2d/``).

Re-uses the palette, style and data helpers of ``scripts/figures/_common.py`` so the README
images match the gallery. Outputs go to ``docs/assets/img/``. Every number drawn comes from a
file under ``runs/`` or is recomputed from the geomcap API; a missing input raises
``MissingData`` (never drawn from invented data).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figures"
if str(FIGS) not in sys.path:
    sys.path.insert(0, str(FIGS))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from _common import (  # noqa: E402,F401
    AQUA,
    BLUE,
    DIV,
    GREY,
    GRID,
    INK,
    INK2,
    ORANGE,
    ROOT,
    RUNS,
    SEQ,
    SEQ_ORANGE,
    VIOLET,
    MissingData,
    load_json,
    need,
    rel,
    style,
)
from PIL import Image  # noqa: E402

IMG = ROOT / "docs" / "assets" / "img"
MAX_W = 1600          # README static figures: max width in px
MAX_PNG = 600_000     # bytes


def fig_to_rgb(fig, dpi: float) -> Image.Image:
    """Render a matplotlib figure (Agg) to an RGB Pillow image, no bbox cropping."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", metadata={"Software": None})
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_png(fig, name: str) -> str:
    """Write ``docs/assets/img/<name>.png``: <= 1600 px wide, < 600 KB, no metadata."""
    import matplotlib.pyplot as plt

    IMG.mkdir(parents=True, exist_ok=True)
    w_in = fig.get_size_inches()[0]
    dpi = min(160.0, MAX_W / (w_in + 0.3))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12,
                facecolor="white", metadata={"Software": None})
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.Resampling.LANCZOS)
    out = IMG / f"{name}.png"
    im.save(out, optimize=True)
    if out.stat().st_size > MAX_PNG:  # palette PNG: deterministic median-cut, no dither
        q = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        q.save(out, optimize=True)
    return rel(out)


def global_palette(frames: list[Image.Image], n_sample: int = 6) -> Image.Image:
    """One 256-colour palette shared by all GIF frames (no per-frame flicker)."""
    idx = np.linspace(0, len(frames) - 1, min(n_sample, len(frames))).round().astype(int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(idx)), "white")
    for k, i in enumerate(idx):
        strip.paste(frames[i], (0, k * h))
    pal = strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    lut = np.asarray(pal.getpalette()[:765], dtype=int).reshape(-1, 3)
    lut[int(np.argmin(((255 - lut) ** 2).sum(axis=1)))] = 255  # keep the background pure white
    pal.putpalette(lut.astype(np.uint8).ravel().tolist())
    return pal


def to_palette(frame: Image.Image, pal: Image.Image) -> Image.Image:
    """Exact nearest-colour mapping onto ``pal`` (Pillow's own mapping is approximate)."""
    lut = np.asarray(pal.getpalette()[:765], dtype=np.int32).reshape(-1, 3)
    rgb = np.asarray(frame.convert("RGB"), dtype=np.int32)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    cols = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1)
    idx = np.empty(uniq.size, dtype=np.uint8)
    for s in range(0, uniq.size, 4096):
        d = ((cols[s:s + 4096, None, :] - lut[None, :, :]) ** 2).sum(axis=2)
        idx[s:s + 4096] = d.argmin(axis=1)
    h, w = key.shape
    out = Image.frombytes("P", (w, h), idx[inv].tobytes())
    out.putpalette(lut.astype(np.uint8).ravel().tolist())
    return out


def save_gif(frames: list[Image.Image], name: str, durations) -> str:
    """Write a looping GIF with one shared palette to ``docs/assets/img/<name>.gif``."""
    IMG.mkdir(parents=True, exist_ok=True)
    pal = global_palette(frames)
    q = [to_palette(f, pal) for f in frames]
    out = IMG / f"{name}.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=list(durations), loop=0,
              optimize=False, disposal=1)
    return rel(out)
