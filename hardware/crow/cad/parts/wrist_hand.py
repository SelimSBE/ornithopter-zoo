"""Wrist, hand side: tongue on the wrist pivot (between the cheeks of
wrist_arm), socket for the hand spar, and the fold horn: the push-pull
cable attaches WRIST_HORN_R behind the pivot (towards the trailing edge),
so pulling the cable inboard sweeps the hand back (fold > 0). A stop face
limits the fold to FOLD_MAX_DEG."""

import math

from .. import geom as G
from .. import params as P
from ..util import box, cyl_y, cyl_z, prism

META = dict(name="wrist_hand", material="PETG", layer=0.12, walls=4, infill=80,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Mirrored pair. Print flat (tongue on the bed).")
PRINT_ROT = (0, 0, 0)
SOCKET = 20.0


def make():
    xw, yw, z = G.WRIST_X, G.WRIST_Y, P.HINGE_Z
    od = P.HAND_SPAR[0]
    r = P.WRIST_HORN_R
    # tongue: disc around the pivot + arm reaching back to the horn
    p = cyl_z(z - 3.2, z + 3.2, xw, yw, 6.5)
    p = p + prism([(xw + 4, yw - 2), (xw - r, yw - 6), (xw - r - 3, yw - 2), (xw - r - 3, yw + 3),
                   (xw - 3, yw + 6)], z - 3.2, z + 3.2, plane="XY")
    p = p + cyl_z(z - 3.2, z + 3.2, xw - r, yw - 3.0, 3.5)
    # spar socket (outboard)
    rw = P.WRIST_R
    p = p + G.spar_cyl(rw + 4, rw + 4 + SOCKET, od / 2 + 2.0)
    p = p + box(xw - 5, xw + 5, yw + 2, yw + 8, z - 3.2, z + 3.2)
    p = p - G.spar_cyl(rw + 4.5, rw + 5 + SOCKET, od / 2 + 0.1)
    p = p - cyl_z(z - 5, z + 5, xw, yw, 1.55)                       # pivot
    p = p - cyl_z(z - 5, z + 5, xw - r, yw - 3.0, 0.9)              # cable clevis pin
    return p
