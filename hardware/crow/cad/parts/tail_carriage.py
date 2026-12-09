"""Tail carriage: everything aft of the tail pitch hinge pitches with it
(elevator = whole fanning tail, as in the simulator, plus the all-moving
fin, whose pitching does not change its sideways area). Carries the fan
pivot pin (vertical, the 6 blade roots stack on it), the fan slider rails,
the fan servo (2.5 g class) and the rudder servo (5 g class), the fin
pivot bushing, and the elevator horn."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_y, cyl_z

META = dict(name="tail_carriage", material="PETG", layer=0.16, walls=3, infill=25,
            supports="tree, under the servo pockets", qty=1, mirrored=False, time_class="M",
            notes="Print upright (as drawn).")
PRINT_ROT = (0, 0, 0)


def make():
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    fx = G.FAN_PIVOT_X
    c = box(fx - 34.0, tx + 6.0, -12.0, 12.0, tz - 1.5, tz + 1.0)          # floor
    c = c - box(fx - 30.0, fx - 6.0, -8.0, 8.0, tz - 2.0, tz + 2.0)         # window under the slider
    c = c + cyl_y(-12.5, 12.5, tx, tz, 4.0)                                  # hinge barrel
    c = c - cyl_y(-14.0, 14.0, tx, tz, 1.6)
    # elevator horn (up)
    c = c + box(tx - 3.0, tx + 1.0, -1.5, 1.5, tz + 2.0, tz + 20.0)
    c = c - cyl_y(-3.0, 3.0, tx - 1.0, tz + 17.0, 0.8)
    # fan pivot boss and pin hole (3 mm, vertical); blade roots stack above the floor
    c = c + cyl_z(tz - 3.0, tz + 12.0, fx, 0.0, 4.0)
    c = c - cyl_z(tz - 4.0, tz + 13.0, fx, 0.0, 1.5)
    # slider rails (slider rides on the floor behind the pivot)
    for s in (1, -1):
        c = c + box(fx - 34.0, fx - 12.0, s * 11.0 - 1.0, s * 11.0 + 1.0, tz + 1.0, tz + 13.0)
    # fan servo pocket (16 x 8 x 17, lying across) on top, rudder servo pocket (22 x 11 x 20) under
    c = c + box(fx + 5.0, fx + 15.0, -9.5, 9.5, tz + 1.0, tz + 12.0) - box(fx + 6.0, fx + 14.0, -8.0, 8.0, tz + 2.0, tz + 13.0)
    c = c + box(fx - 2.0, tx - 7.0, -7.0, 7.0, tz - 24.0, tz - 1.0) - box(fx, tx - 9.0, -5.5, 5.5, tz - 25.0, tz - 2.5)
    # fin pivot bushing (2 mm carbon rod, vertical) under the floor
    x = G.FIN_PIVOT_X
    c = c + cyl_z(tz - 10.0, tz - 1.0, x, 0.0, 3.5)
    c = c - cyl_z(tz - 11.0, tz + 2.0, x, 0.0, 1.05)
    return c
