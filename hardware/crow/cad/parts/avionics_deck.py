"""Avionics deck: hangs under the keel behind the gearbox. Flight
controller (20 x 20 or 30.5 x 30.5 mm pattern) and receiver on top, ESC
beside, the battery strapped underneath in a slide-in cradle (+/-15 mm of
fore-aft travel to set the CG)."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_x, cyl_z

META = dict(name="avionics_deck", material="PETG", layer=0.2, walls=2, infill=15,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="Print upside down (deck face on the bed).")
PRINT_ROT = (180, 0, 0)
DECK_X, DECK_Z, FC_X, HANGERS_X = G.DECK_X, G.DECK_Z, G.FC_X, G.HANGERS_X


def make():
    x0, x1 = DECK_X
    z = DECK_Z
    d = box(x0, x1, -26.0, 26.0, z - 1.6, z)
    for wx0, wx1 in ((x0 + 6.0, FC_X - 19.0), (FC_X + 19.0, x1 - 6.0)):          # windows (ESC, Rx zip-tied across)
        d = d - box(wx0, wx1, -15.0, 15.0, z - 3.0, z + 1.0)
    # battery cradle rails (underneath) and strap slots
    for s in (1, -1):
        d = d + box(x0, x1, s * 18.0 - 1.0, s * 18.0 + 1.0, z - 8.0, z - 1.6)
    for xs in (x0 + 12.0, x1 - 12.0):
        d = d - box(xs - 1.5, xs + 1.5, -22.0, 22.0, z - 3.0, z + 1.0)
    # two hangers up to the keel tube (saddle clamps, M2 screw)
    kz = G.KEEL_Z
    for xh in HANGERS_X:
        d = d + box(xh - 1.5, xh + 1.5, -5.0, 5.0, z, kz)
        d = d - box(xh - 2.0, xh + 2.0, -2.5, 2.5, z + 4.0, kz - 9.0)
        d = d + cyl_x(xh - 3.0, xh + 3.0, 0.0, kz, 6.0)
        d = d - cyl_x(xh - 4.0, xh + 4.0, 0.0, kz, G.KEEL_D[0] / 2 + 0.1)
    # FC mounting holes, 30.5 and 20 mm patterns, centre at FC_X
    for p in (15.25, 10.0):
        for sx in (1, -1):
            for sy in (1, -1):
                d = d - cyl_z(z - 3.0, z + 1.0, FC_X + sx * p, sy * p, 1.0)
    return d
