"""Spar pitch horn: clamps on the arm spar between the two MR128 bearings
and points down SPAR_HORN mm; a 1.5 mm steel link (Z-bends or ball links)
joins its tip to the incidence-servo horn. Glued (epoxy) and pinned with a
1.5 mm steel pin through the spar."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_x, cyl_y, prism

META = dict(name="spar_horn", material="PETG", layer=0.12, walls=4, infill=100,
            supports="none", qty=2, mirrored=False, time_class="S",
            notes="Same part both sides. Print standing (horn up).")
PRINT_ROT = (90, 0, 0)


def make():
    hy, hz = P.HINGE_Y, P.HINGE_Z
    xs = G.spar_x(0.5 * (G.SPAR_BEARING_Y[0] + G.SPAR_BEARING_Y[1]) - P.HINGE_Y + 2.0)
    b0, b1 = G.SPAR_BEARING_Y
    y0, y1 = b0 + G.SPAR_BEARING[1] + 1.5, b1 - 1.5
    ring = G.spar_cyl(y0 - hy, y1 - hy, P.ARM_SPAR[0] / 2 + 2.5)
    arm = prism([(xs - 3.5, hz), (xs + 3.5, hz), (xs + 2.5, hz - G.SPAR_HORN - 3),
                 (xs - 2.5, hz - G.SPAR_HORN - 3)], y0 + 1.0, y1 - 1.0, plane="XZ")
    h = ring + arm
    h = h - G.spar_cyl(y0 - hy - 1, y1 - hy + 1, P.ARM_SPAR[0] / 2 + 0.1)
    h = h - cyl_y(y0 - 1, y1 + 1, xs, hz - G.SPAR_HORN, 0.8)          # link hole
    h = h - cyl_x(xs - 8, xs + 8, (y0 + y1) / 2, hz, 0.8)            # cross pin
    return h
