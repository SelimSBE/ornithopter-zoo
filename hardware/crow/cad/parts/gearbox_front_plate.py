"""Gearbox front plate: front bearing of the intermediate shaft, the two
output axles (pressed in; the output gears run on them in front of the
plate), the keel clamp and the two REAR flap-hinge stubs (5 mm steel pins
along x through y = +/-HINGE_Y, z = HINGE_Z) on which the yokes' rear
bearings run. The fold-cable housings are anchored on the two small tabs."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, prism
from ._plate import hull_outline, windows

META = dict(name="gearbox_front_plate", material="PETG", layer=0.2, walls=3, infill=35,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Highest-loaded printed frame part (conrod and hinge loads). Print flat, "
                  "3 walls, 35 % gyroid; PA-CF if available.")
PRINT_ROT = (0, 90, 0)


def make():
    c = P.gear_centres()
    x0, x1 = P.GEARBOX_X["front_plate"]
    hy, hz = P.HINGE_Y, P.HINGE_Z
    bosses = [(c["out_l"], 7.0), (c["out_r"], 7.0), (c["inter"], 8.0), ((0.0, G.KEEL_Z), 6.5),
              ((hy, hz), 7.0), ((-hy, hz), 7.0)] + [(s, 4.0) for s in G.STANDOFFS]
    outline = hull_outline(bosses)
    plate = prism(outline, x0, x1, plane="YZ")
    keep = [(p, r + 0.5) for p, r in bosses] + [((s * 31.0, -3.0), 5.0) for s in (1, -1)]
    for y, z, r in windows(outline, keep):
        plate = plate - cyl_x(x0 - 1, x1 + 1, y, z, r)
    plate = plate + cyl_x(x0 - 6, x1, 0.0, G.KEEL_Z, 6.0)
    plate = plate - cyl_x(x0 - 7, x1 + 1, 0.0, G.KEEL_Z, G.KEEL_D[0] / 2)
    for s in (1, -1):
        plate = plate + cyl_x(x1, x1 + 5.0, s * hy, hz, 6.0)
        plate = plate - cyl_x(x0 - 1, x1 + 6.0, s * hy, hz, G.STUB_D / 2 - 0.05)
        plate = plate + prism([(s * 27.0, -6.0), (s * 35.0, -6.0), (s * 35.0, 0.0), (s * 27.0, 0.0)],
                              x1, x1 + 5.0, plane="YZ")
        plate = plate - cyl_x(x1 - 1, x1 + 7, s * 31.0, -3.0, 1.6)
    for k in ("out_l", "out_r"):
        y, z = c[k]
        plate = plate + cyl_x(x1, x1 + 1.0, y, z, 5.0)        # thrust shoulder for the gear
        plate = plate - cyl_x(x0 - 1, x1 + 2, y, z, P.SHAFT_D / 2 - 0.05)
    y, z = c["inter"]
    plate = plate - cyl_x(x0 - 1, x1 - 0.8, y, z, 5.0) - cyl_x(x0 - 1, x1 + 1, y, z, 3.5)
    for yy, zz in G.STANDOFFS:
        plate = plate - cyl_x(x0 - 1, x1 + 1, yy, zz, 1.1)
    return plate
