"""All-moving fin (rudder) root: clamps the 2 mm carbon pivot rod (which
turns in the carriage bushing) and the fin's 1.5 mm carbon frame rods
(leading edge and root chord); the film is glued over the frame. Rudder
horn on top. Positive rudder = trailing edge left (+y)."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_x, cyl_z

META = dict(name="fin_root", material="PETG", layer=0.12, walls=3, infill=60,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="Print on its side.")
PRINT_ROT = (90, 0, 0)


def make():
    x = G.FIN_PIVOT_X
    tz = P.TAIL_PIVOT_Z
    z1 = tz - 10.5
    # front edge 5.5 mm ahead of the pivot (was 6: at rudder +/-15..30 deg its corners swung
    # 0.45 mm into the rear wall of the carriage's rudder-servo pocket, cad/fit.py; the
    # carriage also has a relief round the pivot, tail_carriage.py)
    f = box(x - 12.0, x + 5.5, -2.5, 2.5, z1 - 8.0, z1)
    f = f + box(x - 2.0, x + 2.0, -2.5, 12.0, z1 - 3.0, z1)            # horn to the rudder servo
    f = f - cyl_z(z1 - 9.0, z1 + 1.0, x, 0.0, 1.05)                    # pivot rod
    f = f - cyl_x(x - 13.0, x + 7.0, 0.0, z1 - 6.0, 0.8)               # root chord rod
    f = f - cyl_z(z1 - 9.0, z1 + 1.0, x + 4.0, 0.0, 0.8)               # LE rod (horn balance)
    f = f - cyl_z(z1 - 4.0, z1 + 1.0, x, 10.0, 0.7)
    return f
