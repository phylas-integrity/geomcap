"""Route A: parametric structured O-grid for ``CylinderChannel`` (owner: L4).

Topology (identical for every theta inside the ``CylinderChannel`` bounds; only vertex
positions move, smoothly in theta):

    NW ------------------- NE ------------------------------- NE_out
    |  \\       N       /  |                                     |
    |   P_NW ------ P_NE   |                                     |
    | W  |  cylinder  | E  |               D (downstream)        |
    |   P_SW ------ P_SE   |                                     |
    |  /       S       \\  |                                     |
    SW ------------------- SE ------------------------------- SE_out

* The O-grid square is ``[0, xb] x [0, H]`` with ``xb = cx + XB_OFFSET``; its left side is
  the inlet. The four O-grid blocks (S, E, N, W) run from the square to the circle; the
  inner corners ``P_*`` are the points of the circle in the direction of the square's
  corners, so the diagonals are radial.
* Block D spans ``[xb, L] x [0, H]``, graded towards the outlet.
* Cell counts and total expansion ratios depend only on the refinement level, never on
  theta. Level ``k`` doubles every count of level ``k - 1`` (refinement ratio 2) at the
  same total expansion ratios, so the levels are geometrically similar.

The pure-numpy description (``route_a_blocks``) is separated from the classy_blocks writer
(``write_block_mesh_dict``) so the topology can be tested without classy_blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from geomcap.shapes.cylinder_channel import CHANNEL_H, CHANNEL_L

XB_OFFSET = 0.2       # O-grid square right side at x = cx + 0.2
LEVELS = (0, 1, 2)    # levels used by the v0.1.0 gates
#: Levels accepted by ``level_spec`` (3: 143360 cells, 4: 573440 cells). Levels 3 and 4
#: exist for refinement studies (``docs/studies/cfd-accuracy.md``); nothing uses them by
#: default.
EXTENDED_LEVELS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class LevelSpec:
    """Cell counts and expansion ratios of one Route A refinement level.

    ``n_c`` cells along each O-grid side, ``n_r`` radial cells, ``n_d`` downstream cells,
    ``g_r`` and ``g_d`` the total radial and downstream expansion ratios.
    """
    n_c: int          # cells along each O-grid side (per quarter of the circle)
    n_r: int          # radial cells from square to circle
    n_d: int          # downstream cells along x
    g_r: float        # radial total expansion (outer cell / cylinder cell)
    g_d: float        # downstream total expansion (outlet cell / first cell)


BASE = LevelSpec(n_c=20, n_r=18, n_d=40, g_r=6.0, g_d=5.0)   # level 0


def level_spec(level: int, base: LevelSpec | None = None, **overrides) -> LevelSpec:
    """Counts and expansions of ``level``: every count of ``base`` (default ``BASE``)
    times ``2**level``, at the same total expansion ratios. Keyword ``overrides``
    (``n_c``, ``n_r``, ``n_d``, ``g_r``, ``g_d``) replace fields of the result; they are
    for studies only (the defaults are those of the v0.1.0 gates)."""
    if level not in EXTENDED_LEVELS:
        raise ValueError(f"level must be one of {EXTENDED_LEVELS}, got {level!r}")
    b = BASE if base is None else base
    f = 2**level
    spec = LevelSpec(b.n_c * f, b.n_r * f, b.n_d * f, b.g_r, b.g_d)
    if overrides:
        unknown = set(overrides) - set(LevelSpec.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown LevelSpec fields: {sorted(unknown)}")
        spec = replace(spec, **overrides)
    return spec


def _spec(level: int, spec: LevelSpec | None) -> LevelSpec:
    return level_spec(level) if spec is None else spec


@dataclass(frozen=True)
class Block:
    """Quadrilateral (CCW from +z) extruded in +z. ``arc_mid[i]``: midpoint of edge i
    (corner i -> i+1) if that edge is a circular arc, else None. ``chops[axis]`` =
    (count, total_expansion). ``patches``: block side -> patch name."""

    name: str
    corners: np.ndarray                     # (4, 2)
    arc_mid: tuple                          # 4 x (None | (2,) array)
    chops: tuple                            # ((n0, g0), (n1, g1))
    patches: dict


def _arc_mid(c, r, p0, p1):
    a0 = np.arctan2(p0[1] - c[1], p0[0] - c[0])
    a1 = np.arctan2(p1[1] - c[1], p1[0] - c[0])
    # shortest signed sweep from a0 to a1
    d = (a1 - a0 + np.pi) % (2.0 * np.pi) - np.pi
    am = a0 + 0.5 * d
    return np.array([c[0] + r * np.cos(am), c[1] + r * np.sin(am)])


def route_a_blocks(theta, level: int = 1, spec: LevelSpec | None = None) -> list[Block]:
    """Block list for ``theta = (cx, cy, r)`` at ``level`` (see module docstring).
    ``spec`` replaces ``level_spec(level)`` (studies only)."""
    cx, cy, r = (float(v) for v in np.asarray(theta, dtype=np.float64))
    spec = _spec(level, spec)
    H, L = CHANNEL_H, CHANNEL_L
    xb = cx + XB_OFFSET
    c = np.array([cx, cy])
    SW, SE, NE, NW = (np.array(p) for p in ((0.0, 0.0), (xb, 0.0), (xb, H), (0.0, H)))

    def on_circle(q):
        d = q - c
        return c + r * d / np.linalg.norm(d)

    P = {k: on_circle(q) for k, q in (("SW", SW), ("SE", SE), ("NE", NE), ("NW", NW))}
    radial = (spec.n_r, 1.0 / spec.g_r)       # outer -> inner, finer at the cylinder
    circ = (spec.n_c, 1.0)
    blocks = []
    # O-grid blocks: edge0 along the square, edge1 square -> circle, edge2 along the
    # circle, edge3 circle -> square. Block sides (classy_blocks): front = edge0 side.
    ogrid = (
        ("S", SW, SE, P["SE"], P["SW"], {"front": "walls"}),
        ("E", SE, NE, P["NE"], P["SE"], {}),
        ("N", NE, NW, P["NW"], P["NE"], {"front": "walls"}),
        ("W", NW, SW, P["SW"], P["NW"], {"front": "inlet"}),
    )
    for name, a, b, pb, pa, patches in ogrid:
        mid = _arc_mid(c, r, pb, pa)
        blocks.append(Block(name, np.array([a, b, pb, pa]), (None, None, mid, None),
                            (circ, radial), {**patches, "back": "body"}))
    SEo, NEo = np.array([L, 0.0]), np.array([L, H])
    blocks.append(Block("D", np.array([SE, SEo, NEo, NE]), (None, None, None, None),
                        ((spec.n_d, spec.g_d), circ),
                        {"front": "walls", "right": "outlet", "back": "walls"}))
    return blocks


def n_cells(level: int, spec: LevelSpec | None = None) -> int:
    """Total 2D cell count of the Route A mesh at ``level``: ``4 n_c n_r + n_d n_c``."""
    s = _spec(level, spec)
    return 4 * s.n_c * s.n_r + s.n_d * s.n_c


def topology_signature(blocks: list[Block]) -> tuple:
    """Everything except vertex coordinates: names, arc layout, chops, patches."""
    return tuple(
        (b.name, tuple(m is not None for m in b.arc_mid), b.chops,
         tuple(sorted(b.patches.items())))
        for b in blocks
    )


def inlet_face_centres_y(level: int, spec: LevelSpec | None = None) -> np.ndarray:
    """y of the inlet face centres in the analytic (top -> bottom) order of block W.

    The inlet edge (NW -> SW) is straight and uniformly divided, so this is exact up to
    face ordering; ``mesh_case`` rewrites the list from the real polyMesh face centres.
    """
    n = _spec(level, spec).n_c
    return CHANNEL_H - (np.arange(n) + 0.5) * CHANNEL_H / n


def write_block_mesh_dict(theta, level: int, w: float, path: Path,
                          spec: LevelSpec | None = None) -> Path:
    """Write ``system/blockMeshDict`` with classy_blocks (LF line endings)."""
    import classy_blocks as cb

    mesh = cb.Mesh()
    for b in route_a_blocks(theta, level, spec):
        pts = np.column_stack([b.corners, np.zeros(4)])
        edges = [None if m is None else cb.Arc([m[0], m[1], 0.0]) for m in b.arc_mid]
        op = cb.Extrude(cb.Face(pts, edges), [0.0, 0.0, w])
        for axis, (n, g) in enumerate(b.chops):
            if g == 1.0:
                op.chop(axis, count=n)
            else:
                op.chop(axis, count=n, total_expansion=g)
        op.chop(2, count=1)
        for side, patch in b.patches.items():
            op.set_patch(side, patch)
        op.set_patch("bottom", "back")
        op.set_patch("top", "front")
        mesh.add(op)
    mesh.modify_patch("walls", "wall")
    mesh.modify_patch("body", "wall")
    mesh.modify_patch("front", "empty")
    mesh.modify_patch("back", "empty")
    mesh.modify_patch("inlet", "patch")
    mesh.modify_patch("outlet", "patch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    mesh.write(str(tmp))
    data = tmp.read_bytes().replace(b"\r\n", b"\n")
    tmp.unlink()
    path.write_bytes(data)
    return path
