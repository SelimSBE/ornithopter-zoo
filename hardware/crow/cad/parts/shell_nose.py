"""Nose shell (the crow's head): x 110 to the tip, closed but for the pitot
port at the tip. Slides over the canopy's and the belly's ring lips at
x 110 and is held by four M2 nylon screws through the overlap."""

from .. import geom as G
from ._shell import pitot_port, screw_holes, skin

META = dict(name="shell_nose", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Print standing on its open end (vase-like, 2 perimeters); the pitot port is the tip.")
PRINT_ROT = (0, -90, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["nose"]
    return skin(x0, x1) - pitot_port() - screw_holes("nose")
