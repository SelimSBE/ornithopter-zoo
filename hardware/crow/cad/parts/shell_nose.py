"""Nose shell (the crow's minimal pointed head), bolts to the shoulder
front frame. Houses the receiver and GPS."""

from .. import geom as G
from ._shell import shell

META = dict(name="shell_nose", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Print standing on its open end (vase-like, 2 perimeters).")
PRINT_ROT = (0, -90, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["nose"]
    return shell(x0, x1)
