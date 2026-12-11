"""Gearbox rear plate: carries the motor (behind it), the stage-1 bearing of
the intermediate shaft, the rear ends of the two output axles, and clamps
the keel tube. Printed flat (y-z outline on the bed)."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, prism
from ._plate import hull_outline, windows

META = dict(name="gearbox_rear_plate", material="G10", made="cut", layer=0, walls=0, infill=100,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="2 mm G10/FR4 glass-epoxy sheet, cut and drilled from this outline. Carries the "
                  "rear ends of the fixed output axles (redesign: the axles are supported in both "
                  "plates), the MR105 of the intermediate shaft and the motor. Keel bonded through.")
PRINT_ROT = (0, 90, 0)


def make():
    c = P.gear_centres()
    x0, x1 = P.GEARBOX_X["rear_plate"]
    keep = [(c["out_l"], 8.0), (c["out_r"], 8.0), (c["inter"], 7.0), (c["motor"], 13.0),
            ((0.0, G.KEEL_Z), 7.0)] + [(s, 3.5) for s in G.STANDOFFS]
    outline = hull_outline([(c["out_l"], 8.5), (c["out_r"], 8.5), (c["inter"], 8.0),
                            (c["motor"], 15.0), ((0.0, G.KEEL_Z), 6.5)]
                           + [(s, 4.0) for s in G.STANDOFFS])
    plate = prism(outline, x0, x1, plane="YZ")
    for y, z, r in windows(outline, keep):
        plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, r)
    plate = plate - cyl_x(x0 - 1, x1 + 1, 0.0, G.KEEL_Z, G.KEEL_D[0] / 2 + 0.1)
    for k in ("out_l", "out_r"):
        y, z = c[k]
        plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, P.OUTPUT_AXLE_D / 2 - 0.02)   # 10 mm output axle, bonded
    y, z = c["inter"]
    plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, 0.5 * P.BRG_DIMS[P.INTER_BRG][1])        # MR105 seat
    y, z = c["motor"]
    plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, 5.5)
    for dy, dz in ((8.0, 0.0), (-8.0, 0.0), (0.0, 9.5), (0.0, -9.5)):
        plate = plate - cyl_x(x0 - 1, x1 + 1, y + dy, z + dz, 1.6)
    for yy, zz in G.STANDOFFS:
        plate = plate - cyl_x(x0 - 1, x1 + 1, yy, zz, 1.1)
    return plate
