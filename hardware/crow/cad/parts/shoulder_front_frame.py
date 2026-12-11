"""Shoulder front frame: the front support of both flap axes, a 2 mm cut
carbon plate (redesign: was 3.5 mm printed PETG overlapping the yoke) at
FRONT_FRAME_X, 1 mm clear of the yokes. The front hinge stubs are held by the
PA-CF stub_boss_front parts bolted to its front face; the keel tube is bonded
through it; the nose shell and the receiver/GPS bolt to it."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, prism
from ._plate import hull_outline, windows

META = dict(name="shoulder_front_frame", material="CF-plate", made="cut", layer=0, walls=0, infill=100,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="2 mm carbon plate, cut and drilled from this outline.")
PRINT_ROT = (0, 90, 0)


def make():
    x0, x1 = G.FRONT_FRAME_X
    hy, hz = P.HINGE_Y, P.HINGE_Z
    bosses = [((hy, hz), 9.0), ((-hy, hz), 9.0), ((0.0, G.KEEL_Z), 6.5), ((0.0, -6.0), 4.0),
              ((18.0, -2.0), 4.0), ((-18.0, -2.0), 4.0)]
    outline = hull_outline(bosses)
    f = prism(outline, x0, x1, plane="YZ")
    for y, z, r in windows(outline, [(p, r + 0.5) for p, r in bosses], r_max=12.0):
        f = f - cyl_x(x0 - 1, x1 + 1, y, z, r)
    for s in (1, -1):
        f = f - cyl_x(x0 - 1, x1 + 1, s * hy, hz, G.STUB_D / 2 - 0.02)
        for dz in (-6.0, 6.0):
            f = f - cyl_x(x0 - 1, x1 + 1, s * hy, hz + dz, 1.1)
    f = f - cyl_x(x0 - 1, x1 + 1, 0.0, G.KEEL_Z, G.KEEL_D[0] / 2 + 0.1)
    for yy, zz in ((18.0, -2.0), (-18.0, -2.0), (0.0, -6.0)):
        f = f - cyl_x(x0 - 1, x1 + 1, yy, zz, 1.0)
    return f
