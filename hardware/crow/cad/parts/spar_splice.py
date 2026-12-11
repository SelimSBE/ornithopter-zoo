"""Spar splice at the bend (r = WRIST_R, the drawn wing's kink): one machined
7075-T6 sleeve with two bonded sockets, the arm spar (10 x 8) inboard and the
swept hand spar (6 x 4) outboard, their axes meeting at the vertex at the hand
sweep angle. It replaces the old wrist joint: the wing is rigid, the bend is
fixed (DESIGN.md 6.1). A single straight or stepped tube cannot follow the drawn
leading edge, and a bent custom layup needs a mandrel, so the two stock tubes
are joined here (STRUCTURAL.md: socket bending, hoop crushing, bond shear)."""

import math

from .. import geom as G
from .. import params as P
from ..util import cyl

META = dict(name="spar_splice", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Mirrored pair. Machined from 7075-T6 (CNC service; the STL is the machining model). "
                  "Both sockets bonded (abrade, structural epoxy, 0.1 mm bond line); check the "
                  "sweep angle on the jig before the epoxy cures.")
PRINT_ROT = (0, 0, 0)
S = P.SPLICE


def hand_point(r: float):
    """Point on the hand-spar axis at span station r (also for r < WRIST_R)."""
    sw = math.radians(G.HAND_SWEEP_DEG)
    return (G.WRIST_X - (r - P.WRIST_R) * math.tan(sw), G.y_of(r), P.HINGE_Z)


def arm_point(r: float):
    return G.spar_point(min(r, P.WRIST_R)) if r <= P.WRIST_R else (
        G.WRIST_X + (G.spar_x(P.WRIST_R) - G.spar_x(P.WRIST_R - 1.0)) * (r - P.WRIST_R), G.y_of(r), P.HINGE_Z)


def make():
    rw = P.WRIST_R
    ra = P.ARM_SPAR[0] / 2 + S["bond"] + S["arm_wall"]
    rh = P.HAND_SPAR[0] / 2 + S["bond"] + S["hand_wall"]
    p = cyl(arm_point(rw - S["arm_socket"]), arm_point(rw + 1.5), ra)
    p = p + cyl(hand_point(rw - 1.0), hand_point(rw + S["hand_socket"]), rh)
    # blend the hand socket into the arm socket (a cone from the arm OD to the hand OD)
    p = p + cyl(hand_point(rw - 1.0), hand_point(rw + 5.0), ra - 0.8)
    p = p - cyl(arm_point(rw - S["arm_socket"] - 1.0), arm_point(rw - 2.0), P.ARM_SPAR[0] / 2 + S["bond"])
    p = p - cyl(hand_point(rw + 3.0), hand_point(rw + S["hand_socket"] + 1.0), P.HAND_SPAR[0] / 2 + S["bond"])
    p = p - cyl(arm_point(rw - 3.0), hand_point(rw + 4.0), 1.5)          # vent for the bond (air escape)
    return p
