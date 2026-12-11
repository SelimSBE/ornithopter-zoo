"""Output (crank) gear: 42 T, module 1, face 14, machined 7075-T6. Runs on 6800ZZ
bearings (10 x 19 x 5) in its hub on a FIXED 10 mm axle supported in both gearbox plates
and ENDING at the gear's (or its boss's) front face (no crank cheek: the axle does not
cross the conrod plane). The 5 mm steel crank pin (CRANK_A from the centre) is pressed +
bonded through the FULL 14 mm boss and overhangs forward to its conrod (single-sided):
3.5 mm to the left conrod's mid-plane (x 40 .. 45), 10 mm to the right one's (x 46.5 ..
51.5, staggered: params.CONROD_STAGGER). A 2.1 mm hole LOCK_R from the centre takes the
glide-lock pin. The gear IS the crank: no shaft carries crank torque. The LEFT gear
(y > 0) drives the left wing and turns counter-clockwise seen from the front.

Round 2 of the fit check (STRUCTURAL.md): the hub bearings are 6800ZZ on a 10 mm axle
(were F695ZZ on 5 mm: front hub SF 0.61 / 0.44, right axle life 6.3 h). The RIGHT gear
(make_right) is its own part: a forward hub boss (params.GEAR_OUT_BOSS_R_X, x 39 .. 45.5,
behind its conrod) carries a PAIR of 6800ZZ at the front (params.OUT_BRG_X).

Pin angles (crank angle convention of calc/linkage.py): at assembly the
crank pin sits at theta_0 (wing level, rising)"""

import math

from .. import params as P
from ..util import bd, cyl_x, gear

META = dict(name="gear_output", material="AL-7075", made="machined", layer=0, walls=0,
            infill=100, supports="none", qty=2, mirrored=True, time_class="M",
            notes="One left, one right (mirror image plus a forward hub boss for its front pair of "
                  "6800ZZ). 7075-T6, teeth hobbed or wire-cut (gear service), "
                  "hard anodised after machining, run greased. Pin holes and lock hole drilled to the "
                  "drawing angles. Press the brass sleeve through the boss, then the bearings. A "
                  "printed PA-CF gear is a bench mock-up only (life ~1 h, STRUCTURAL.md).")
PRINT_ROT = (0, 90, 0)
WEB = 1.8           # mm, web between hub and rim (7075; was 3.5 in PA-CF)
BOSS_WALL = 2.2     # mm around the crank-pin sleeve (was 3.3 in PA-CF)


def crank_angle_at_rest() -> float:
    """Crank angle (deg) at which the parts are drawn: phi = 0
    (mid-downstroke, the glide-lock position)."""
    from ...calc import linkage
    return linkage.crank_angle_level(descending=True)


def _make(theta_deg, side):
    th = crank_angle_at_rest() if theta_deg is None else theta_deg
    x0, x1 = P.GEARBOX_X["stage2"]
    bd_, bD, bW = P.BRG_DIMS[P.OUT_BRG][:3]
    hub_r = 0.5 * bD + 1.5
    g = gear(P.Z_OUT, P.MOD2, x1 - x0, 8.0, hub_r=hub_r, lighten=False, web=WEB)
    g = bd.Pos(x0, 0, 0) * (bd.Rot(0, 90, 0) * g)       # axis along x, centred at y=z=0
    xe = x1
    if side == "R":                                     # forward hub boss for the front pair
        xe = P.GEAR_OUT_BOSS_R_X[1]
        g = g + cyl_x(x1 - 0.5, xe, 0, 0, hub_r)
    sl_o = P.CRANK_PIN_SLEEVE[0] if P.CRANK_PIN_SLEEVE else P.LINK_PIN_D
    a = math.radians(th)
    cy, cz = P.CRANK_A * math.cos(a), P.CRANK_A * math.sin(a)
    g = g + cyl_x(x0, x1, cy, cz, 0.5 * sl_o + BOSS_WALL)               # crank-pin boss, full face
    g = g - cyl_x(x0 - 1, x1 + 1, cy, cz, 0.5 * sl_o - 0.05)            # crank pin, press + bond
    for b0, b1 in P.OUT_BRG_X[side]:                                    # 6800ZZ pockets
        g = g - cyl_x(b0 - (1 if b0 <= x0 else 0), b1 + (1 if b1 >= xe else 0), 0, 0, 0.5 * bD)
    g = g - cyl_x(x0 - 1, xe + 1, 0, 0, 0.5 * bd_ + 0.6)                # axle clearance
    a = math.radians(th + 180.0)
    g = g - cyl_x(x0 - 1, x0 + P.LOCK_ENGAGE + 1.0, P.LOCK_R * math.cos(a), P.LOCK_R * math.sin(a),
                  0.5 * P.LOCK_PIN_D + 0.05)                            # glide-lock hole
    y, z = P.gear_centres()["out_l"]
    return bd.Pos(0, y, z) * g


def make(theta_deg: float | None = None):
    """The LEFT output gear (y > 0)."""
    return _make(theta_deg, "L")


def make_right(theta_deg: float | None = None):
    """The RIGHT output gear in assembly position: the mirror image of the left with the
    forward hub boss and the front bearing pair."""
    from ..util import mirror_y
    return mirror_y(_make(theta_deg, "R"))
