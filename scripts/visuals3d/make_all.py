"""Regenerate every README 3D render and orbit GIF, then check them.

    uv run python scripts/visuals3d/make_all.py

Outputs: docs/assets/img/3d_*.png, docs/assets/img/anim_*orbit*.gif.
Intermediates (VTU cache of the Gmsh mesh, NACA STL, OpenFOAM reader stubs): runs/visuals/.
Rendering: PyVista/VTK off-screen (native Windows OpenGL); no xvfb/OSMesa needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anim_orbits  # noqa: E402
import check_outputs  # noqa: E402
import render_channel_patches  # noqa: E402
import render_naca  # noqa: E402
import render_pressure_body  # noqa: E402
import render_route_a_mesh  # noqa: E402
import render_tet_cutaway  # noqa: E402
import render_uq_overlay  # noqa: E402

STEPS = [
    render_channel_patches.main,
    render_tet_cutaway.main,
    render_route_a_mesh.main,
    render_pressure_body.main,
    render_naca.main,
    render_uq_overlay.main,
    anim_orbits.main,
]

if __name__ == "__main__":
    for step in STEPS:
        step()
    sys.exit(check_outputs.main())
