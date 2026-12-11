"""Spar pitch horn: a split clamp on the arm spar between the two spar-root bearings (6800ZZ),
pointing down SPAR_HORN mm; a 1.5 mm steel link (Z-bends or ball links) joins its tip to
the incidence-servo horn. Redesign (F10): clamped and bonded (epoxy); NO cross hole in the
spar (the old 1.5 mm cross pin cut the spar at its most loaded section).

Round 2 of the fit check (cad/fit.py, DESIGN.md 8.2): the clamp ears sat ABOVE the spar,
inside the yoke's solid spar housing, and the ring filled the housing bore (horn / yoke
2.55 mm). The horn is now a plain ring with the split running DOWN into the arm and the
M2 clamp screw across the arm below the ring (nothing above the spar), and the yoke's
housing between the two bearings is a cage (G.SPAR_CAGE_*): bored 1.1 mm clear of the
ring and open at the bottom, so ring, arm and screw swing through the whole incidence
range (+/- 20 deg, cad/fit.py) with more than 1 mm to spare. The ring is 1 mm short of
the bearing shoulders at either end."""

from .. import geom as G
from .. import params as P
from ..util import cyl_x, cyl_y, box, prism

META = dict(name="spar_horn", material="PA-CF", layer=0.12, walls=5, infill=100,
            supports="none", qty=2, mirrored=False, both_sides=True, time_class="S",
            notes="Same part both sides. PA-CF. Print standing (horn up): the horn bending lies "
                  "in the layers. M2 x 8 screw + nut across the split arm below the ring; bond "
                  "to the spar.")
PRINT_ROT = (90, 0, 0)


def ring_span():
    """(y0, y1) of the horn ring: 1 mm clear of the bearing shoulders of the cage."""
    b0, b1 = G.SPAR_BEARING_Y
    c0, c1 = G.spar_cage_y()
    return c0 + 1.0, c1 - 1.0


def make():
    hy, hz = P.HINGE_Y, P.HINGE_Z
    y0, y1 = ring_span()
    xs = G.spar_x(0.5 * (y0 + y1) - hy)
    rs = P.ARM_SPAR[0] / 2
    ring = G.spar_cyl(y0 - hy, y1 - hy, G.SPAR_HORN_RING_R)
    arm = prism([(xs - 3.5, hz), (xs + 3.5, hz), (xs + 2.5, hz - G.SPAR_HORN - 3),
                 (xs - 2.5, hz - G.SPAR_HORN - 3)], y0 + 1.0, y1 - 1.0, plane="XZ")
    h = ring + arm
    h = h - G.spar_cyl(y0 - hy - 1, y1 - hy + 1, rs + 0.1)
    h = h - cyl_y(y0 - 1, y1 + 1, xs, hz - G.SPAR_HORN, 0.8)          # link hole
    # split clamp: a 1 mm slot from the bore down into the arm, closed by an M2 screw
    # across the arm below the ring (no ears above the spar: they ran into the housing)
    ym = 0.5 * (y0 + y1)
    h = h - box(xs - 0.5, xs + 0.5, y0 - 1, y1 + 1, hz - G.SPAR_HORN_SCREW_Z - 2.5, hz)
    h = h - cyl_x(xs - 8, xs + 8, ym, hz - G.SPAR_HORN_SCREW_Z, 1.1)      # M2 clearance
    return h


def placements():
    """The same part on both wings: left as drawn, right its mirror image (the horn is
    symmetric about its own mid-plane across the spar, so the mirror image is the
    same print)."""
    from ..util import mirror_y
    return [lambda s: s, mirror_y]
