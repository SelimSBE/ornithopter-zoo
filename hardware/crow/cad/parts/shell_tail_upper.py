"""Tail shell, upper half: x -112 (the open aft end the tail node and
carriage pass through) to -40, above the split line. Slides over the
canopy's ring lip, one snap clip on the keel tube; the battery hatch screws
to it."""

from .. import geom as G
from ._shell import keel_clip, piece, screw_holes

META = dict(name="shell_tail_upper", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="tree, under the keel clip", qty=1, mirrored=False, time_class="M",
            notes="Print on its rim (the split line).")
PRINT_ROT = (0, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["tail"]
    s = piece(x0, x1, "upper")
    for x in G.KEEL_CLIPS_X["shell_tail_upper"]:
        s = s + keel_clip(x)
    return s - screw_holes("tail") - screw_holes("hatch")
