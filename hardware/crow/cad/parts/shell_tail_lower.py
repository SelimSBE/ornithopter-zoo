"""Battery hatch (tail shell, lower half): x -112 to -40 below the split
line, the split lip up inside the tail upper, three cooling slots in the
floor under the ESC. Two M2 screws each side; drop it to change the
battery."""

from .. import geom as G
from ._shell import cooling_slots, piece, screw_holes

META = dict(name="shell_tail_lower", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="tree, under the floor", qty=1, mirrored=False, time_class="M",
            notes="Print floor-up, standing on the split lip (the STL is flipped); like the canopy, "
                  "the floor is a shallow dome over the bed.")
PRINT_ROT = (180, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["tail"]
    s = piece(x0, x1, "lower", split_lip=True, takes_fwd=True)
    return s - cooling_slots() - screw_holes("tail") - screw_holes("hatch")
