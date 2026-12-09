"""Wrist, arm side: socket on the end of the arm spar, carrying the wrist
pivot (3 mm steel pin normal to the wing plane, ON the spar line, so the
leading edge stays closed when the hand folds) between two cheeks, and the
anchor of the fold-cable housing (the cable runs along the arm spar on its
trailing-edge side)."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_y, cyl_z

META = dict(name="wrist_arm", material="PETG", layer=0.12, walls=4, infill=80,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Mirrored pair. Print with the pivot axis vertical (as drawn).")
PRINT_ROT = (0, 0, 0)
SOCKET = 18.0


def make():
    xw, yw, z = G.WRIST_X, G.WRIST_Y, P.HINGE_Z
    od = P.ARM_SPAR[0]
    rw = P.WRIST_R
    p = G.spar_cyl(rw - SOCKET - 4, rw - 4, od / 2 + 2.0)          # spar socket
    p = p + box(xw - 7, xw + 7, yw - 8, yw + 7, z - 6.5, z - 3.5)  # lower cheek
    p = p + box(xw - 7, xw + 7, yw - 8, yw + 7, z + 3.5, z + 6.5)  # upper cheek
    p = p + box(xw - 7, xw + 7, yw - 8, yw - 4, z - 6.5, z + 6.5)  # web
    # cable housing anchor, trailing-edge side
    p = p + box(xw - 14, xw - 4, yw - 14, yw - 8, z - 3, z + 3)
    p = p - cyl_y(yw - 30, yw - 7, xw - 10.0, z, 1.6)
    p = p - G.spar_cyl(rw - SOCKET - 5, rw - 4.5, od / 2 + 0.1)
    p = p - cyl_z(z - 8, z + 8, xw, yw, 1.5)                       # 3 mm pivot pin
    return p
