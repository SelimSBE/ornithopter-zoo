"""Feather-blade clips for the 4 arm blades (8 mm arm spar), one print set per
wing: each clip holds its blade at the mounting angle of params.WING_FEATHERS
(the simulated crow's secondaries, nearly straight aft). Each blade is a PET
film vane on a carbon quill; the clip turns freely on the spar and a
music-wire spring sets its twist stiffness (DESIGN.md 6.4)."""

from .. import params as P
from ._clip import clip_set, placements_set

META = dict(name="blade_clip_arm", material="PA-CF", layer=0.12, walls=3, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S", per_set=4,
            notes="One set of 4 clips per wing (left set + mirrored right set), printed in place "
                  "flat on the bed; engrave or mark the blade number on each before separating.")
PRINT_ROT = (0, 0, 0)


def make():
    return clip_set(False, P.ARM_SPAR[0])


def placements():
    return placements_set()
