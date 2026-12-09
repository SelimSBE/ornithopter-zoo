"""Mid shell, upper half (removable canopy over the gearbox and
avionics; magnets or two M2 screws). Shoulder openings for the yokes."""

from .. import geom as G
from ..util import box
from ._shell import shell, shoulder_cut

META = dict(name="shell_mid_upper", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="tree, inside the dome", qty=1, mirrored=False, time_class="L",
            notes="Print dome-up on its rim.")
PRINT_ROT = (0, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["mid"]
    s = shell(x0, x1)
    s = s - box(x0 - 1, x1 + 1, -80, 80, -90, G.SHELL_SPLIT_Z)
    return s - shoulder_cut()
