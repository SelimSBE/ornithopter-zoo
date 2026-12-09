"""Tail cone shell, from the mid shell back to the tail pitch hinge."""

from .. import geom as G
from ._shell import shell

META = dict(name="shell_tail_cone", material="LW-PLA", layer=0.2, walls=2, infill=0,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Print standing on its wide end.")
PRINT_ROT = (0, 90, 0)


def make():
    x0, x1 = G.SHELL_SPLITS["tail_cone"]
    return shell(x0, x1)
