"""Feather-blade clip for the 4 hand blades (5 mm hand spar). Each blade is
a 50 um PET film vane on a 1 mm carbon quill; the clip turns freely on the
spar and a music-wire spring sets its twist stiffness (DESIGN.md 6.4)."""

from .. import geom as G
from .. import params as P
from ._clip import clip, placements_for

META = dict(name="blade_clip_hand", material="PETG", layer=0.12, walls=3, infill=100,
            supports="none", qty=8, mirrored=False, time_class="S",
            notes="8 per crow (4 per wing, same part both sides). Print 10 at once (1 spare).")
PRINT_ROT = (0, 0, 0)


def radii():
    return [b["clip_r"] for b in G.blades() if b["hand"]]


def make():
    return clip(radii()[0], P.HAND_SPAR[0])


def placements():
    return placements_for(radii())
