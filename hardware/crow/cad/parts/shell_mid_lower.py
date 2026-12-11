"""Belly (mid shell, lower half), x -40 to 110 below the split line: ring
lips into the nose and the battery hatch, the split lip up inside the canopy,
the shoulder openings (notches open upwards), the arming-switch / charge-lead
port on the left side. Hangs from the canopy on four M2 screws."""

from .. import geom as G
from ._shell import piece, screw_holes, shoulder_cut, switch_port

META = dict(name="shell_mid_lower", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="tree, under the floor", qty=1, mirrored=False, time_class="L",
            notes="Print floor-up, standing on the split lip (the STL is flipped); like the canopy, "
                  "the floor is a shallow dome over the bed.")
PRINT_ROT = (180, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["mid"]
    s = piece(x0, x1, "lower", ring_fwd=True, ring_aft=True, split_lip=True)
    s = s - shoulder_cut() - switch_port()
    s = s - screw_holes("split") - screw_holes("nose") - screw_holes("tail")
    return s
