"""Compose the 1280x640 social-preview image from a committed render and the project title.

Usage: python scripts/make_social_preview.py
Writes docs/assets/img/social-preview.png.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/assets/img/3d_pressure_body.png"
OUT = ROOT / "docs/assets/img/social-preview.png"
W, H = 1280, 640


def font(size, bold=False):
    names = ["DejaVuSans.ttf", "arial.ttf"]
    if bold:
        names = ["DejaVuSans-Bold.ttf", "arialbd.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


img = Image.new("RGB", (W, H), (16, 24, 38))
art = Image.open(SRC).convert("RGB")
scale = H / art.height
art = art.resize((int(art.width * scale), H))
img.paste(art, (W - art.width, 0))
d = ImageDraw.Draw(img)
bg = art.getpixel((art.width - 5, 5))
d.rectangle([W - art.width, 0, W, 130], fill=bg)  # blank the render caption strip
d.rectangle([W - art.width, 590, W, H], fill=bg)
d.rectangle([0, 0, 640, H], fill=(16, 24, 38))
d.text((60, 190), "geomcap", font=font(84, True), fill=(255, 255, 255))
d.text((60, 310), "Parametric CAD to analysis-ready", font=font(32), fill=(200, 215, 235))
d.text((60, 354), "geometry, with shape uncertainty", font=font(32), fill=(200, 215, 235))
d.text((60, 450), "github.com/phylas-integrity/geomcap", font=font(24), fill=(120, 160, 210))
img.save(OUT, optimize=True)
print("wrote", OUT)
