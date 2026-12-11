"""Tail blade root (6 per crow): a ring on the fan pivot pin, an arm with
the 1 mm carbon quill socket and the film slot, and the follower pin that
rides in its slot of the fan slider. All six are the same part, stacked on
the pin with 0.2 mm PTFE washers; the follower pin (1 mm steel) is pressed
in so it reaches the slider plate."""

import math

from .. import geom as G
from .. import params as P
from ..util import bd, box, cyl_x, cyl_z

META = dict(name="tail_blade_root", material="PA-CF", layer=0.12, walls=3, infill=100,
            supports="none", qty=6, mirrored=False, time_class="S",
            notes="Print 7 (1 spare) flat.")
PRINT_ROT = (0, 0, 0)
T = 1.6                                     # thickness of each root in the stack
ARM_W = 5.0                                 # root arm width in the blade plane (was 4.0: SF 1.66 < 2, STRUCTURAL.md)


Z0 = P.TAIL_PIVOT_Z + 1.2                    # bottom of the lowest root (on the carriage floor)


def make():
    fx = G.FAN_PIVOT_X
    z0, z1 = Z0, Z0 + T
    r = cyl_z(z0, z1, fx, 0.0, 4.0)
    r = r + box(fx - 24.0, fx, -ARM_W / 2, ARM_W / 2, z0, z1)
    r = r - cyl_z(z0 - 1, z1 + 1, fx, 0.0, 1.55)
    r = r - cyl_x(fx - 25.0, fx - 6.0, 0.0, (z0 + z1) / 2, 0.55)     # quill socket
    r = r - cyl_z(z0 - 1, z1 + 1, fx - G.FAN_PIN_R, 0.0, 0.5)        # follower pin 1 mm
    return r


def placements(fan: float = 1.0):
    """Six roots: turned to their blade angle at ``fan``, stacked upward."""
    fx = G.FAN_PIVOT_X
    out = []
    for k, a in enumerate(G.tail_blade_angles(fan)):
        out.append(lambda s, a=a, k=k: bd.Pos(0, 0, k * (T + 0.2)) * s.rotate(
            bd.Axis((fx, 0, 0), (0, 0, 1)), -a))
    return out
