"""Shared geometry of the feather-blade clips (arm and hand versions)."""

from .. import geom as G
from .. import params as P
from ..util import bd, box, cyl, cyl_x, cyl_z
from ..util import mirror_y

CLIP_W = 6.0          # along the spar
SPRING_ARM = 6.0      # tab holding the twist spring's leg, behind the spar axis (DESIGN.md 6.4)


def clip(r: float, spar_od: float):
    """Blade clip at r mm from the hinge (left wing): a ring that turns on
    the spar (the blade's twist hinge), a tail with the 1 mm quill socket and
    the film clamp slot, and a tab that holds one leg of the music-wire
    torsion spring wound round the spar beside it (the other leg is glued
    into the leading-edge panel)."""
    x, y, z = G.spar_point(r)
    ring = G.spar_cyl(r - CLIP_W / 2, r + CLIP_W / 2, spar_od / 2 + 1.6)
    tail = box(x - 22.0, x - spar_od / 2 + 0.5, y - 2.0, y + 2.0, z - 1.6, z + 1.6)
    tab = box(x - SPRING_ARM - 1.5, x - SPRING_ARM + 1.5, y - CLIP_W / 2, y + CLIP_W / 2, z, z + 4.0)
    c = ring + tail + tab
    c = c - G.spar_cyl(r - CLIP_W, r + CLIP_W, spar_od / 2 + 0.15)
    c = c - cyl_x(x - 23.0, x - spar_od / 2 - 1.0, y, z + 0.4, 0.55)          # quill socket
    c = c - box(x - 23.0, x - 12.0, y - 3.0, y + 3.0, z - 0.95, z - 0.6)      # film slot 0.35 mm
    c = c - cyl_z(z + 1.0, z + 5.0, x - SPRING_ARM, y, 0.55)                  # spring leg (0.7-1.0 mm wire)
    return c


def placements_for(radii):
    """Translate the first clip to every station (left), then mirror."""
    p0 = G.spar_point(radii[0])
    moves = []
    for r in radii:
        p = G.spar_point(r)
        d = (p[0] - p0[0], p[1] - p0[1], p[2] - p0[2])
        moves.append(lambda s, d=d: bd.Pos(*d) * s)
    for r in radii:
        p = G.spar_point(r)
        d = (p[0] - p0[0], p[1] - p0[1], p[2] - p0[2])
        moves.append(lambda s, d=d: mirror_y(bd.Pos(*d) * s))
    return moves
