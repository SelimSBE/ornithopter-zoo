"""Output (crank) gear: 42 T, module 1, face 12. Runs on two MR85 bearings
on a stationary 5 mm axle in front of the front plate. The crank pin (3 mm
steel, CRANK_A from the centre) and the fold eccentric pin (FOLD_ECC) are
pressed into its front face, so the gear IS the crank: no shaft carries
crank torque. The LEFT gear (y > 0) drives the left wing and turns
counter-clockwise seen from the front; the RIGHT gear is the mirror image.

Pin angles (crank angle convention of calc/linkage.py): at assembly the
crank pin sits at theta_0 (wing level, rising); the eccentric pin leads it
by FOLD_LEAD_DEG so that the fold cable is pulled hardest at mid-upstroke."""

import math

from .. import params as P
from ..util import bd, cyl_x, gear

META = dict(name="gear_output", material="POM (bought) or PA/PETG (printed)", layer=0.12, walls=4,
            infill=100, supports="none", qty=2, mirrored=True, time_class="M",
            notes="One left, one right (mirror). Printed gears are for bench testing; "
                  "fly with POM or PA-CF (DESIGN.md 13.3).")
PRINT_ROT = (0, 90, 0)
from ...calc.linkage import fold_lead_deg  # noqa: E402
FOLD_LEAD_DEG = fold_lead_deg()   # eccentric pin angle ahead of the crank pin (~63.6 deg)


def crank_angle_at_rest() -> float:
    """Crank angle (deg) at which the parts are drawn: phi = 0, fold 0
    (mid-downstroke, the glide-lock position)."""
    from ...calc import linkage
    return linkage.crank_angle_level(descending=True)


def make(theta_deg: float | None = None):
    th = crank_angle_at_rest() if theta_deg is None else theta_deg
    x0, x1 = P.GEARBOX_X["stage2"]
    g = gear(P.Z_OUT, P.MOD2, x1 - x0, 8.0, hub_r=7.0, lighten=False, web=5.0)
    g = bd.Pos(x0, 0, 0) * (bd.Rot(0, 90, 0) * g)       # axis along x, centred at y=z=0
    # gear-local (y, z) positions of the pins
    for r, ang in ((P.CRANK_A, th), (P.FOLD_ECC, th + FOLD_LEAD_DEG)):
        a = math.radians(ang)
        g = g + cyl_x(x0 + 3.0, x1 + 0.5, r * math.cos(a), r * math.sin(a), 3.2)   # boss through the web
        g = g - cyl_x(x0 + 2.0, x1 + 2.0, r * math.cos(a), r * math.sin(a), 1.45)   # 3 mm pin, press
    y, z = P.gear_centres()["out_l"]
    return bd.Pos(0, y, z) * g
