"""Gearbox front plate: front bearing of the intermediate shaft, the two
output axles (pressed in; the output gears run on them in front of the
plate), the keel clamp and the two REAR flap-hinge stubs (5 mm steel pins
along x through y = +/-HINGE_Y, z = HINGE_Z) on which the yokes' rear
bearings run."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, prism
from ._plate import hull_outline, windows

META = dict(name="gearbox_front_plate", material="CF-plate", made="cut", layer=0, walls=0, infill=100,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="3 mm carbon-fibre plate (woven, quasi-isotropic), cut from this outline (DXF from "
                  "the STL section) with a diamond burr / fine saw and drilled; wear a mask, cut wet. "
                  "Was printed PETG (failed: interlayer). The rear hinge stubs are held by the PA-CF "
                  "stub_boss_rear parts bolted to its front face; the keel tube is bonded through it.")
PRINT_ROT = (0, 90, 0)


def lock_point():
    """(y, z) of the glide-lock pin: LOCK_R from the left output gear centre, opposite the
    crank pin at the glide (rest) crank angle."""
    import math
    from .gear_output import crank_angle_at_rest
    y, z = P.gear_centres()["out_l"]
    a = math.radians(crank_angle_at_rest() + 180.0)
    return y + P.LOCK_R * math.cos(a), z + P.LOCK_R * math.sin(a)


def make():
    c = P.gear_centres()
    x0, x1 = P.GEARBOX_X["front_plate"]
    hy, hz = P.HINGE_Y, P.HINGE_Z
    bosses = [(c["out_l"], 8.5), (c["out_r"], 8.5), (c["inter"], 8.0), ((0.0, G.KEEL_Z), 6.5),
              ((hy, hz), 9.0), ((-hy, hz), 9.0)] + [(s, 4.0) for s in G.STANDOFFS]
    outline = hull_outline(bosses)
    plate = prism(outline, x0, x1, plane="YZ")
    keep = [(p, r + 0.5) for p, r in bosses] + [(lock_point(), 4.0)]
    for y, z, r in windows(outline, keep):
        plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, r)
    plate = plate - cyl_x(x0 - 1, x1 + 1, 0.0, G.KEEL_Z, G.KEEL_D[0] / 2 + 0.1)
    for s in (1, -1):
        plate = plate - cyl_x(x0 - 1, x1 + 1, s * hy, hz, G.STUB_D / 2 - 0.02)
        for dz in (-6.0, 6.0):                                   # stub-boss bolts (M2)
            plate = plate - cyl_x(x0 - 1, x1 + 1, s * hy, hz + dz, 1.1)
    for k in ("out_l", "out_r"):
        y, z = c[k]
        plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, P.OUTPUT_AXLE_D / 2 - 0.02)   # fixed 10 mm axle, bonded
    y, z = c["inter"]
    plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, 0.5 * P.BRG_DIMS[P.INTER_BRG][1])  # MR105 seat
    ly, lz = lock_point()
    plate = plate - cyl_x(x0 - 1, x1 + 1, ly, lz, 0.5 * P.LOCK_PIN_D + 0.05)       # glide-lock pin guide
    for yy, zz in G.STANDOFFS:
        plate = plate - cyl_x(x0 - 1, x1 + 1, yy, zz, 1.1)
    return plate
