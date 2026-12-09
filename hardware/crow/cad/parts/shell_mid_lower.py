"""Mid shell, lower half (belly / chest keel under the gearbox and the
battery). Battery hatch on the underside."""

from .. import geom as G
from ..util import box
from ._shell import shell, shoulder_cut

META = dict(name="shell_mid_lower", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="none", qty=1, mirrored=False, time_class="L",
            notes="Print rim-down.")
PRINT_ROT = (180, 0, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["mid"]
    s = shell(x0, x1)
    s = s - box(x0 - 1, x1 + 1, -80, 80, G.SHELL_SPLIT_Z, 90)
    s = s - shoulder_cut()
    s = s - box(-70.0, -10.0, -22.0, 22.0, -90, -30)           # battery hatch
    return s
