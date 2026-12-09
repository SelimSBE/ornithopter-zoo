"""Stage-1 gear: 96 T, module 0.5, on the intermediate shaft between the
plates (driven by the 12 T steel motor pinion). Printing it is the
prototype option; a bought POM/nylon m0.5 gear of the same tooth count
(helicopter-main-gear class) is preferred for flight (see DESIGN.md 5.2, 13.3)."""

from .. import params as P
from ..util import cyl_x, gear
from ..util import bd

META = dict(name="gear_stage1", material="PA (nylon) or PETG", layer=0.12, walls=4, infill=100,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Print teeth-up at 0.12 mm layers, 100 % infill; the D-bore takes the "
                  "intermediate shaft's flat, M3 grub screw through the hub.")
PRINT_ROT = (0, 90, 0)


def make():
    x0, x1 = P.GEARBOX_X["stage1"]
    g = gear(P.Z_STAGE1, P.MOD1, x1 - x0, P.SHAFT_D, hub_r=6.0, hub_len=0.0, web=2.5)
    # local gear axis is z; turn it to x and move to the intermediate shaft
    y, z = P.gear_centres()["inter"]
    g = bd.Pos(x0, y, z) * (bd.Rot(0, 90, 0) * g)
    return g
