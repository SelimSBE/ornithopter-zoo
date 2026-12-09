"""Shoulder yoke (one per wing): the part that flaps.

* turns about the flap axis (// x through y = HINGE_Y, z = HINGE_Z) on two
  MR85 bearings: rear on the stub of the gearbox front plate, front on the
  stub of the shoulder front frame;
* its rear end is the rocker lever (ROCKER_R to the conrod pin, x 34..40);
* holds the leading-edge spar root in two MR128 bearings along y at
  x = SPAR_ROOT_X, so the spar (and the whole wing) can turn in pitch
  (feather_bias_diff, the aileron) about its own axis, which meets the flap
  axis: flapping and pitching are decoupled;
* carries the incidence servo (9 g class, output shaft along +y) in a
  cradle below; a 6 mm servo horn drives the 18 mm spar horn through a
  short link (3:1: +/-60 deg at the servo = +/-20 deg at the spar).
"""

import math

from .. import geom as G
from .. import params as P
from ..util import box, bd, cyl_x, cyl_y, prism, slot2d

META = dict(name="yoke", material="PETG", layer=0.16, walls=3, infill=30,
            supports="tree supports under the servo cradle", qty=2, mirrored=True,
            time_class="M", notes="Mirrored pair. Strongest orientation: lever plate flat "
                                   "on the bed (layers parallel to the lever).")
PRINT_ROT = (0, -90, 0)
SERVO = (23.0, 12.5, 22.5)          # body x, z, y extents of the 9 g incidence servo
SERVO_SHAFT = (48.0, 8.0)           # (x, z) of the servo output shaft


def lever_pin(phi_deg: float = 0.0):
    psi = math.radians(phi_deg) + math.pi + math.radians(P.ROCKER_DELTA_DEG)
    return (P.HINGE_Y + P.ROCKER_R * math.cos(psi), P.HINGE_Z + P.ROCKER_R * math.sin(psi))


def make():
    hy, hz = P.HINGE_Y, P.HINGE_Z
    xs = G.SPAR_ROOT_X
    # main beam: a tube around the flap axis
    y = cyl_x(40.0, 96.0, hy, hz, 6.5)
    # spar housing: a tube along the spar, joined to the beam by a web
    y = y + G.spar_cyl(-8.0, 26.0 - 0.0, 8.5)
    y = y + box(xs - 9, xs + 9, hy - 3, hy + 3, hz - 6.5, hz + 6.5)
    # lever plate (rear end) with the conrod pin boss
    pin = lever_pin(0.0)
    lx0, lx1 = G.LEVER_X
    y = y + prism(slot2d((hy, hz), pin, 8.0), lx0, lx1, plane="YZ")
    y = y + cyl_x(lx0, lx1 + 4.0, hy, hz, 7.0)
    # servo cradle below the beam
    sx, sz = SERVO_SHAFT
    cx0, cx1 = sx - 6.0 - 1.5, sx - 6.0 + SERVO[0] + 1.5
    cy0, cy1 = hy + 9.5 - SERVO[2] - 1.5, hy + 9.5
    cz0, cz1 = sz - SERVO[1] / 2 - 1.5, hz - 4
    y = y + box(cx0, cx1, cy0, cy1, cz0, cz1)
    y = y - box(cx0 + 1.5, cx1 - 1.5, cy0 + 1.5, cy1 + 1, cz0 - 1, sz + SERVO[1] / 2)
    y = y - box(cx0 + 4.0, cx1 - 4.0, cy0 - 1, cy1 + 1, cz0 + 2.5, sz + SERVO[1] / 2 - 2.5)   # open sides
    # flap-axis bores: stubs and MR85 pockets at both ends
    y = y - cyl_x(lx0 - 1.0, 44.0, hy, hz, G.STUB_D / 2 + 0.3)
    y = y - cyl_x(lx0 - 1.0, lx0 + 2.6, hy, hz, G.YOKE_BEARING[0] / 2)
    y = y - cyl_x(lx1 + 1.4, lx1 + 4.0, hy, hz, G.YOKE_BEARING[0] / 2)
    y = y - cyl_x(43.0, 97.0, hy, hz, G.STUB_D / 2 + 0.3)      # bored through (light)
    y = y - cyl_x(93.4, 97.0, hy, hz, G.YOKE_BEARING[0] / 2)
    # spar bore and MR128 pockets
    b0, b1 = G.SPAR_BEARING_Y
    w = G.SPAR_BEARING[1]
    y = y - G.spar_cyl(-9.0, 27.0, P.ARM_SPAR[0] / 2 + 0.6)
    y = y - G.spar_cyl(b0 - hy, b0 - hy + w, G.SPAR_BEARING[0] / 2)
    y = y - G.spar_cyl(b1 - hy, b1 - hy + w, G.SPAR_BEARING[0] / 2)
    # window for the spar horn (swings +/-20 deg below the spar)
    y = y - box(xs - 8, xs + 8, b0 + w + 1.0, b1 - 1.0, hz - 10, hz - 4.5)
    # conrod pin (3 mm, press fit)
    y = y - cyl_x(lx0 - 1.0, lx1 + 1.0, pin[0], pin[1], 1.45)
    return y
