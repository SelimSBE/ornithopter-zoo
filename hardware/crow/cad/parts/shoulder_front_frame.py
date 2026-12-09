"""Shoulder front frame: the front support of both flap axes (5 mm stubs
pressed in at y = +/-HINGE_Y, z = HINGE_Z, pointing aft into the yokes'
front bearings), clamped to the keel tube; the nose shell and the
receiver/GPS bolt to its front face."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, prism
from ._plate import hull_outline, windows

META = dict(name="shoulder_front_frame", material="PETG", layer=0.2, walls=3, infill=30,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="Print flat (outline on the bed).")
PRINT_ROT = (0, 90, 0)


def make():
    x0, x1 = G.FRONT_FRAME_X
    x1 = x0 + 3.5
    hy, hz = P.HINGE_Y, P.HINGE_Z
    bosses = [((hy, hz), 7.0), ((-hy, hz), 7.0), ((0.0, G.KEEL_Z), 6.5), ((0.0, -6.0), 4.0),
              ((18.0, -2.0), 4.0), ((-18.0, -2.0), 4.0)]
    outline = hull_outline(bosses)
    f = prism(outline, x0, x1, plane="YZ")
    for y, z, r in windows(outline, [(p, r + 0.5) for p, r in bosses], r_max=12.0):
        f = f - cyl_x(x0 - 1, x1 + 1, y, z, r)
    for s in (1, -1):
        f = f + cyl_x(x0 - 2.0, x1 + 2.0, s * hy, hz, 5.5)
        f = f - cyl_x(x0 - 3.0, x1 + 3.0, s * hy, hz, G.STUB_D / 2 - 0.05)
    f = f + cyl_x(x0 - 3.0, x1 + 2.0, 0.0, G.KEEL_Z, 6.0)
    f = f - cyl_x(x0 - 4.0, x1 + 3.0, 0.0, G.KEEL_Z, G.KEEL_D[0] / 2)
    for yy, zz in ((18.0, -2.0), (-18.0, -2.0), (0.0, -6.0)):
        f = f - cyl_x(x0 - 1, x1 + 1, yy, zz, 1.0)
    return f
