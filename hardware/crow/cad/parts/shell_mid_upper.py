"""Canopy (mid shell, upper half), x -40 to 110 above the split line: ring
lips into the nose and the tail upper, the shoulder openings (notches open
downwards, so it lifts off round the yokes), two snap clips on the keel tube.
Held by the keel clips, four M2 screws into the belly's split lip and the
nose / tail screws."""

from .. import geom as G
from ._shell import keel_clip, piece, screw_holes, shoulder_cut

META = dict(name="shell_mid_upper", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="tree, inside the dome", qty=1, mirrored=False, time_class="L",
            notes="Print dome-up on its rim (the split line).")
PRINT_ROT = (0, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["mid"]
    s = piece(x0, x1, "upper", ring_fwd=True, ring_aft=True)
    for x in G.KEEL_CLIPS_X["shell_mid_upper"]:
        s = s + keel_clip(x)
    s = s - shoulder_cut() - screw_holes("split") - screw_holes("nose") - screw_holes("tail")
    return s
