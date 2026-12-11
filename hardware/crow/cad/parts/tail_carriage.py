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
ELEV_HORN_Y = (2.5, 5.5)          # elevator horn plate, y extent: 1 mm clear of the node's 3 mm web


def make():
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    fx = G.FAN_PIVOT_X
    c = box(fx - 34.0, tx + 6.0, -12.0, 12.0, tz - 1.5, tz + 1.0)          # floor
    c = c - box(fx - 30.0, fx - 6.0, -8.0, 8.0, tz - 2.0, tz + 2.0)         # window under the slider
    c = c + cyl_y(-12.5, 12.5, tx, tz, 4.0)                                  # hinge barrel
    c = c - cyl_y(-14.0, 14.0, tx, tz, 1.6)
    # elevator horn (up), beside the tail node's web (|y| <= 1.5) on the elevator servo's
    # side: on the centre line it swung forward into the web at elevator -30 (cad/fit.py)
    hy0, hy1 = ELEV_HORN_Y
    c = c + box(tx - 3.0, tx + 1.0, hy0, hy1, tz + 2.0, tz + 20.0)
    c = c - cyl_y(hy0 - 1.5, hy1 + 1.5, tx - 1.0, tz + 17.0, 0.8)
    # fan pivot boss and pin hole (3 mm, vertical); blade roots stack above the floor on the
    # pin. The boss ends at the floor's top face: drawn up to tz + 12 it filled the space of
    # the six roots' rings (1.25 mm overlap in cad/fit.py; the rings turn on the pin)
    c = c + cyl_z(tz - 3.0, tz + 1.0, fx, 0.0, 4.0)
    c = c - cyl_z(tz - 4.0, tz + 13.0, fx, 0.0, 1.5)
    # slider rails (the slider plate rides on them above the root stack): only behind the
    # blade roots' sweep (arms 24 mm from the pivot, corners 24.1 mm): from fx - 12 they stood
    # in the roots' swing (1.0 mm overlap at full fan, cad/fit.py)
    for s in (1, -1):
        c = c + box(fx - 34.0, fx - 25.5, s * 11.0 - 1.0, s * 11.0 + 1.0, tz + 1.0, tz + 13.0)
    # fan servo pocket (16 x 8 x 17, lying across) on top, rudder servo pocket (22 x 11 x 20) under
    c = c + box(fx + 5.0, fx + 15.0, -9.5, 9.5, tz + 1.0, tz + 12.0) - box(fx + 6.0, fx + 14.0, -8.0, 8.0, tz + 2.0, tz + 13.0)
    c = c + box(fx - 2.0, tx - 7.0, -7.0, 7.0, tz - 24.0, tz - 1.0) - box(fx, tx - 9.0, -5.5, 5.5, tz - 25.0, tz - 2.5)
    # fin pivot bushing (2 mm carbon rod, vertical) under the floor
    x = G.FIN_PIVOT_X
    c = c + cyl_z(tz - 10.0, tz - 1.0, x, 0.0, 3.5)
    c = c - cyl_z(tz - 11.0, tz + 2.0, x, 0.0, 1.05)
    # swing relief for the fin root (corners 6.0 mm from the pivot, z tz-18.5 .. tz-10.5)
    # in the rudder-servo pocket's rear wall (x fx-2 .. fx, 6 mm ahead of the pivot):
    # 1 mm clear, the wall keeps 1 mm on the centre line
    c = c - cyl_z(tz - 19.0, tz - 10.0, x, 0.0, 7.0)
    # and for its rudder horn (12.2 mm from the pivot, z tz-13.5 .. tz-10.5): a 4 mm slot
    # through the pocket's rear wall and the rear of its side walls (the horn swung 0.3 mm
    # into the wall corner at rudder 30 deg)
    c = c - (cyl_z(tz - 14.0, tz - 10.0, x, 0.0, 13.2) & box(x, x + 14.0, -14.0, 14.0, tz - 14.0, tz - 10.0))
    return c
