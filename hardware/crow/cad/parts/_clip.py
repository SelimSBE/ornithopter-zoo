"""Shared geometry of the feather-blade clips (arm and hand sets). Each clip
holds its blade at that blade's own mounting angle (params.WING_FEATHERS):
the tail with the quill socket and the film slot points along the quill,
from the spar towards the simulated feather tip."""

import math

from .. import geom as G
from ..util import box, cyl, cyl_z, mirror_y, prism

CLIP_W = 6.0          # along the spar
SPRING_ARM = 6.0      # tab holding the twist spring's leg, behind the spar axis (DESIGN.md 6.4)
TAIL_W = 4.0
TAIL_T = 4.0          # tail thickness (was 3.2)


def _strip(x, y, ux, uy, a, b, w):
    """XY rectangle along (ux, uy) from a to b (mm from (x, y)), width w."""
    sx, sy = uy, -ux
    return [(x + ux * a + sx * w / 2, y + uy * a + sy * w / 2), (x + ux * b + sx * w / 2, y + uy * b + sy * w / 2),
            (x + ux * b - sx * w / 2, y + uy * b - sy * w / 2), (x + ux * a - sx * w / 2, y + uy * a - sy * w / 2)]


def clip(b: dict, spar_od: float):
    """Blade clip of blade b (left wing): a ring that turns on the spar (the
    blade's twist hinge), a tail along the quill with the quill socket and
    the film clamp slot, and a tab for one leg of the music-wire torsion
    spring wound round the spar beside it (the other leg is glued into the
    leading-edge panel). Hand clips step the tail down by b["z_drop"] so the
    hand blades lie under the arm blades."""
    r = b["clip_r"]
    x, y, z = G.spar_point(r)
    ux, uy = b["dir"]
    zt = z - b["z_drop"]
    ring = G.spar_cyl(r - CLIP_W / 2, r + CLIP_W / 2, spar_od / 2 + 1.6)
    tail = prism(_strip(x, y, ux, uy, 0.0, G.CLIP_TAIL, TAIL_W), zt - TAIL_T / 2, zt + TAIL_T / 2)
    if b["z_drop"]:
        tail = tail + prism(_strip(x, y, ux, uy, 0.0, spar_od / 2 + 3.0, TAIL_W), zt - TAIL_T / 2, z + TAIL_T / 2)
    tab = box(x - SPRING_ARM - 1.5, x - SPRING_ARM + 1.5, y - CLIP_W / 2, y + CLIP_W / 2, z, z + 4.0)
    c = ring + tail + tab
    c = c - G.spar_cyl(r - CLIP_W, r + CLIP_W, spar_od / 2 + 0.15)
    q0, q1 = spar_od / 2 + 1.0, G.CLIP_TAIL + 1.0
    c = c - cyl((x + ux * q0, y + uy * q0, zt + 0.4), (x + ux * q1, y + uy * q1, zt + 0.4),
                0.5 * b["quill_d"] + 0.05)                                      # quill socket
    c = c - prism(_strip(x, y, ux, uy, G.CLIP_FILM_START, G.CLIP_TAIL + 1.0, 6.0), zt - 0.95, zt - 0.6)  # film slot
    c = c - cyl_z(z + 1.0, z + 5.0, x - SPRING_ARM, y, 0.55)                  # spring leg (0.7-1.0 mm wire)
    return c


def clip_set(hand: bool, spar_od: float):
    """All the clips of one group of one wing, in place (one print plate)."""
    s = None
    for b in G.blades():
        if b["hand"] == hand and not b["socket"]:
            c = clip(b, spar_od)
            s = c if s is None else s + c
    return s


def placements_set():
    return [lambda s: s, lambda s: mirror_y(s)]


def notch_outline(b: dict, spar_od: float, margin: float = 2.5):
    """XY footprint of the clip and its tail (for the panel notches)."""
    x, y, _ = G.spar_point(b["clip_r"])
    ux, uy = b["dir"]
    return _strip(x, y, ux, uy, -(spar_od / 2 + margin), 40.0, 8.0 + 2 * margin * 0)
