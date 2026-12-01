"""Shared helpers for the README 3D renders (PyVista off-screen + Pillow compositing).

All paths are repo-relative; outputs go to ``docs/assets/img``; derived intermediates (mesh
caches, OpenFOAM reader stubs) go to ``runs/visuals/``. Every script is deterministic: fixed
cameras, fixed frame counts, no random state.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "img"
WORK = ROOT / "runs" / "visuals"
CACHE = WORK / "cache3d"

PIPE = ROOT / "runs" / "pipeline"
CASE_A = PIPE / "case"
CASE_B = ROOT / "runs" / "test" / "l4" / "gate" / "mesh_B_L1"

# --- palette (shared by every render) ----------------------------------------------------
BG = (238, 240, 244)
BG_HEX = "#eef0f4"
INK = (33, 37, 41)
MUTED = (96, 104, 112)
RULE = (206, 210, 216)
EDGE = "#3a4150"
SOLID = "#b9bec7"          # neutral steel for solids
PATCH_COLORS = {
    "inlet": "#3b7dd8",
    "outlet": "#e0803a",
    "walls": "#8a94a6",
    "body": "#d14b4b",
    "front": "#7fb685",
    "back": "#b9a7d6",
}
PATCH_ORDER = ["inlet", "outlet", "walls", "body", "front", "back"]
CMAP_P = "coolwarm"
CMAP_U = "viridis"

W_IMG, H_IMG = 1600, 900
#: surface material shared by every add_mesh call (with the VTK light kit)
MAT = dict(ambient=0.3, diffuse=0.75, specular=0.15, specular_power=20)

pv.global_theme.background = BG_HEX
pv.global_theme.font.color = "#212529"
pv.global_theme.font.family = "arial"
pv.global_theme.smooth_shading = True
pv.global_theme.anti_aliasing = "ssaa"


def rel(p: Path | str) -> str:
    """Repo-relative POSIX path (never an absolute home path)."""
    return Path(p).resolve().relative_to(ROOT).as_posix()


# --- fonts -------------------------------------------------------------------------------
def _font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    import matplotlib

    d = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    return ImageFont.truetype(str(d / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


# --- plotting ----------------------------------------------------------------------------
def plotter(size=(W_IMG, 720)) -> pv.Plotter:
    # VTK light kit (key/fill/back/head), identical for every render
    p = pv.Plotter(off_screen=True, window_size=list(size), lighting="light kit")
    p.set_background(BG_HEX)
    return p


def set_view(p: pv.Plotter, direction, up=(0, 1, 0), zoom=1.0, focal=None, view_angle=30):
    """Look along -direction at the scene (or ``focal``), fit everything, then zoom."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    p.camera.view_angle = view_angle
    f = np.asarray(focal if focal is not None else p.center, float)
    p.camera_position = [tuple(f + d), tuple(f), up]
    p.reset_camera()
    if focal is not None:
        p.camera.focal_point = tuple(f)
    p.camera.zoom(zoom)


def on_top(actor, units=-4.0):
    """Pull a coincident patch actor towards the camera (no z-fighting with the cell faces)."""
    m = actor.mapper
    m.SetResolveCoincidentTopologyToPolygonOffset()
    m.SetRelativeCoincidentTopologyPolygonOffsetParameters(units, units)


def snap(p: pv.Plotter) -> Image.Image:
    p.render()
    arr = p.screenshot(return_img=True)
    return Image.fromarray(np.asarray(arr)[:, :, :3])


def wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_colorbar(d, cb, top, height, width, pad, n_labels=5):
    """One vertical colour bar drawn with Pillow (single label set, fixed format).

    ``cb`` = dict(title, cmap, clim=(lo, hi), fmt="%.3f", side="left"|"right")."""
    import matplotlib

    cmap = matplotlib.colormaps[cb["cmap"]]
    lo, hi = cb["clim"]
    fmt = cb.get("fmt", "%.3f")
    ft, fl = _font(True, 17), _font(False, 15)
    bw, bh = 22, int(height * 0.62)
    y0 = top + int(height * 0.2)
    x0 = pad if cb.get("side", "right") == "left" else width - pad - 110
    # white panel so ticks never sit on top of the rendered scene
    tw = max(d.textlength(cb["title"], font=ft), bw + 9 + d.textlength(fmt % hi, font=fl),
             bw + 9 + d.textlength(fmt % lo, font=fl))
    d.rounded_rectangle([x0 - 12, y0 - 42, x0 + tw + 12, y0 + bh + 20], 8,
                        fill=(255, 255, 255), outline=RULE)
    for k in range(bh):
        rgb = tuple(int(255 * v) for v in cmap(1.0 - k / (bh - 1))[:3])
        d.line([x0, y0 + k, x0 + bw, y0 + k], fill=rgb)
    d.rectangle([x0, y0, x0 + bw, y0 + bh], outline=(90, 90, 90))
    d.text((x0, y0 - 30), cb["title"], font=ft, fill=INK)
    for i in range(n_labels):
        f = i / (n_labels - 1)
        yy = y0 + bh - round(f * bh)
        d.line([x0 + bw, yy, x0 + bw + 5, yy], fill=(90, 90, 90))
        d.text((x0 + bw + 9, yy - 9), fmt % (lo + f * (hi - lo)), font=fl, fill=INK)


def compose(render: Image.Image, title: str, subtitle: str, source: str,
            legend: list[tuple[str, str]] | None = None, width: int = W_IMG,
            colorbars: list[dict] | None = None) -> Image.Image:
    """Title + subtitle above the render, optional legend box, source footer below."""
    pad = 40
    ft, fs, fl, ff = _font(True, 34), _font(False, 19), _font(False, 19), _font(False, 15)
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    sub_lines = wrap(tmp, subtitle, fs, width - 2 * pad)
    src_lines = wrap(tmp, source, ff, width - 2 * pad)
    head = pad + 44 + 26 * len(sub_lines) + 12
    foot = 18 + 20 * len(src_lines) + pad - 10
    r = render if render.width == width else render.resize(
        (width, round(render.height * width / render.width)), Image.LANCZOS)
    img = Image.new("RGB", (width, head + r.height + foot), BG)
    img.paste(r, (0, head))
    d = ImageDraw.Draw(img)
    d.text((pad, pad - 6), title, font=ft, fill=INK)
    y = pad + 44
    for ln in sub_lines:
        d.text((pad, y), ln, font=fs, fill=MUTED)
        y += 26
    if legend:
        lw = max(d.textlength(n, font=fl) for n, _ in legend) + 70
        lh = 32 * len(legend) + 20
        x0, y0 = width - pad - lw, head + 20
        d.rounded_rectangle([x0, y0, x0 + lw, y0 + lh], 8, fill=(255, 255, 255), outline=RULE)
        for i, (name, col) in enumerate(legend):
            yy = y0 + 14 + 32 * i
            d.rounded_rectangle([x0 + 16, yy + 2, x0 + 40, yy + 22], 4, fill=col,
                                outline=(80, 80, 80))
            d.text((x0 + 52, yy), name, font=fl, fill=INK)
    for cb in colorbars or []:
        draw_colorbar(d, cb, head, r.height, width, pad)
    yf = head + r.height + 8
    d.line([pad, yf, width - pad, yf], fill=RULE, width=1)
    yf += 10
    for ln in src_lines:
        d.text((pad, yf), ln, font=ff, fill=MUTED)
        yf += 20
    return img


def save_png(img: Image.Image, name: str, limit: int = 800_000) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    img.save(path, optimize=True)
    if path.stat().st_size > limit:  # palette-quantise if the truecolour PNG is too big
        img.quantize(colors=256, method=Image.Quantize.FASTOCTREE,
                     dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)
    print(f"wrote {rel(path)} ({path.stat().st_size / 1024:.0f} KB)")
    return path


def save_gif(frames: list[Image.Image], name: str, duration_ms: int = 70,
             limit: int = 5_000_000) -> Path:
    """Looping GIF with one shared adaptive palette (keeps colours stable across frames)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    # shared palette from a mosaic of a few frames
    sample = [frames[i] for i in range(0, len(frames), max(1, len(frames) // 6))]
    w, h = sample[0].size
    mosaic = Image.new("RGB", (w, h * len(sample)))
    for i, f in enumerate(sample):
        mosaic.paste(f, (0, h * i))
    pal = mosaic.quantize(colors=200, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=duration_ms, loop=0,
              optimize=True, disposal=1)
    print(f"wrote {rel(path)} ({path.stat().st_size / 1024:.0f} KB, {len(frames)} frames)")
    if path.stat().st_size > limit:
        raise RuntimeError(f"{name} exceeds {limit} bytes")
    return path


# --- data loaders ------------------------------------------------------------------------
GMSH_TAGS = {1: "inlet", 2: "outlet", 3: "walls", 4: "body", 5: "front", 6: "back"}


def _msh_to_vtu(src: Path, dst: Path, cell_type: str) -> None:
    import meshio

    m = meshio.read(src)
    cells, tags = [], []
    for cb, cd in zip(m.cells, m.cell_data["gmsh:physical"], strict=True):
        if cb.type == cell_type:
            cells.append(cb.data)
            tags.append(cd)
    out = meshio.Mesh(m.points, [(cell_type, np.concatenate(cells))],
                      cell_data={"tag": [np.concatenate(tags).astype(np.int32)]})
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write(dst)


def gmsh_volume() -> pv.UnstructuredGrid:
    """runs/pipeline/fluid_volume.msh tets (cached as VTU; meshio's MSH2 binary read is slow)."""
    src, dst = PIPE / "fluid_volume.msh", CACHE / "fluid_volume_tets.vtu"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        _msh_to_vtu(src, dst, "tetra")
    return pv.read(dst)


def gmsh_boundary() -> pv.UnstructuredGrid:
    """Boundary triangles of runs/pipeline/fluid_volume.msh with physical tag 1..6."""
    src, dst = PIPE / "fluid_volume.msh", CACHE / "fluid_volume_tris.vtu"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        _msh_to_vtu(src, dst, "triangle")
    return pv.read(dst)


def foam_case(src: Path, name: str, times: tuple[str, ...]) -> Path:
    """Copy an OpenFOAM case's constant/system/<times> into runs/visuals/<name>/ + case.foam."""
    dst = WORK / name
    for sub in ("constant", "system", *times):
        if (src / sub).exists():
            if (dst / sub).exists():
                shutil.rmtree(dst / sub)
            shutil.copytree(src / sub, dst / sub)
    (dst / "case.foam").write_text("")
    return dst / "case.foam"


def read_foam(foam: Path, time: float | None = None, patches: bool = True):
    r = pv.OpenFOAMReader(str(foam))
    r.enable_all_patch_arrays() if patches else None
    if time is not None:
        r.set_active_time_value(time)
    r.cell_to_point_creation = True
    return r.read()


def manifest() -> dict:
    return json.loads((PIPE / "manifest.json").read_text())


def orbit_cameras(focal, radius, elev_deg, n, z_up=True, start_deg=-60.0):
    """n camera positions on a horizontal circle (looping: last frame != first)."""
    fx, fy, fz = focal
    el = np.radians(elev_deg)
    out = []
    for k in range(n):
        a = np.radians(start_deg + 360.0 * k / n)
        # orbit about the channel's y axis is unhelpful for a thin slab; orbit about z-normal
        # tilted so the slab face and its thickness are both visible
        x = fx + radius * np.cos(el) * np.cos(a)
        y = fy + radius * np.cos(el) * np.sin(a)
        z = fz + radius * np.sin(el)
        out.append([(x, y, z), focal, (0, 0, 1)])
    return out


def silence_vtk():
    import vtk

    vtk.vtkObject.GlobalWarningDisplayOff()


def env_ok():
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    silence_vtk()


env_ok()
