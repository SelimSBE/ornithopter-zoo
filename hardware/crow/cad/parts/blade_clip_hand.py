"""Feather-blade clip of the first hand blade (blade 5, on the 6 mm swept hand spar
just outboard of the splice), one per wing: it holds the blade at the mounting
angle of params.WING_FEATHERS (tail stepped down 2 mm so the hand blades lie
under the arm blades). The blade is a PET film vane on a carbon quill; the clip
turns freely on the spar and a music-wire spring sets its twist stiffness
(DESIGN.md 6.4). Blades 6-8 have no clip: their quills sit in the spar-end fitting."""

from .. import params as P
from ._clip import clip_set, placements_set

META = dict(name="blade_clip_hand", material="PA-CF", layer=0.12, walls=3, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S", per_set=1,
            notes="One clip per wing (left + mirrored right), printed flat on the bed; "
                  "mark the blade number (5).")
PRINT_ROT = (0, 0, 0)


def make():
    return clip_set(True, P.HAND_SPAR[0])


def placements():
    return placements_set()
