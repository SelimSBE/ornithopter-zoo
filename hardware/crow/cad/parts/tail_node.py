"""Tail node: plugs into the aft end of the keel tube and steps down to
the tail pitch hinge (3 mm steel pin along y at TAIL_PIVOT); holds the
elevator servo (5 g class) whose pushrod drives the tail carriage horn."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_x, cyl_y, prism

META = dict(name="tail_node", material="PETG", layer=0.2, walls=3, infill=25,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="Print on its side (web flat on the bed).")
PRINT_ROT = (90, 0, 0)


def make():
    kx0 = G.KEEL_X[0]
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    kz = G.KEEL_Z
    # sloped web from the keel socket down to the hinge lugs' cross bar (x >= tx + 8): it
    # used to reach tx + 2, through the tail carriage's hinge barrel and floor, which sweep
    # within 6.3 mm of the pivot (1.5 mm overlap at every elevator angle, cad/fit.py)
    web = prism([(kx0 + 16, kz + 6), (kx0 - 2, kz + 6), (tx + 8, tz + 8), (tx + 8, tz - 4),
                 (tx + 14, tz - 4), (kx0 + 16, kz - 10)], -1.5, 1.5, plane="XZ")
    n = web + cyl_x(kx0 - 2, kx0 + 16, 0.0, kz, 5.6)
    n = n - cyl_x(kx0 - 1, kx0 + 17, 0.0, kz, G.KEEL_D[0] / 2 + 0.05)  # socket over the keel tube
    # hinge lugs outside the carriage (carriage is 2 x 14 wide)
    for s in (1, -1):
        n = n + box(tx - 5, tx + 14, s * 15.0 - 1.5, s * 15.0 + 1.5, tz - 5, tz + 5)
    n = n + box(tx + 8, tx + 14, -15.0, 15.0, tz - 5, tz - 2)
    n = n - cyl_y(-20.0, 20.0, tx, tz, 1.55)
    # elevator servo pocket (22 x 11 x 20 body, standing, left of the web)
    n = n + box(tx + 16, tx + 42, 1.5, 18.0, tz - 2, tz + 22)
    n = n - box(tx + 18, tx + 40, 4.0, 16.5, tz - 3, tz + 23)
    n = n - box(tx + 22, tx + 36, 1.0, 19.0, tz + 2, tz + 18)       # open sides of the servo frame
    return n
