"""Avionics deck: hangs under the keel behind the gearbox. Flight
controller (20 x 20 or 30.5 x 30.5 mm pattern) and receiver on top, ESC
beside, the battery strapped underneath in a slide-in cradle (rails 1.5 mm clear
of the 24 mm wide pack; fore-aft travel to set the CG, aft stop at the drawn
position)."""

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
        yr = 0.5 * P.BATTERY_DIMS[1] + 2.5                                   # rails 1.5 mm clear of the pack
        d = d + box(x0, x1, s * yr - 1.0, s * yr + 1.0, z - 8.0, z - 1.6)
    for xs in (x0 + 12.0, x1 - 12.0):
        d = d - box(xs - 1.5, xs + 1.5, -22.0, 22.0, z - 3.0, z + 1.0)
    # two hangers up to the keel tube (saddle clamps, M2 screw)
    kz = G.KEEL_Z
    for xh in HANGERS_X:
        if abs(xh - FC_X) < 13.0 + 1.5:
            # over the flight controller: an arch (two legs outside the 26 mm board, a bridge
            # 3 mm above it), so the hanger does not pass through the board (fit check)
            zb = z + 8.0 + 3.0
            for s in (1, -1):
                d = d + box(xh - 1.5, xh + 1.5, s * 14.5 - 1.0, s * 14.5 + 1.0, z, zb + 3.0)
            d = d + box(xh - 1.5, xh + 1.5, -15.5, 15.5, zb, zb + 3.0)
            d = d + box(xh - 1.5, xh + 1.5, -5.0, 5.0, zb, kz)
            d = d - box(xh - 2.0, xh + 2.0, -2.5, 2.5, zb + 5.0, kz - 9.0)
            arch = True
        else:
            arch = False
            d = d + box(xh - 1.5, xh + 1.5, -5.0, 5.0, z, kz)
            d = d - box(xh - 2.0, xh + 2.0, -2.5, 2.5, z + 4.0, kz - 9.0)
        # saddle clamp round the keel tube, for both hangers (the arched hanger used to stop
        # with a solid post up to the tube's centre line: 4 mm into the tube, cad/fit.py)
        # the aft (arch) saddle is 5 mm long, not 6: the tail shell's keel clip sits 1.5 mm in
        # front of a 6 mm saddle, which the fit check (a lower bound) read as 1.15 mm
        hw = 2.5 if arch else 3.0
        d = d + cyl_x(xh - hw, xh + hw, 0.0, kz, 6.0)
        d = d - cyl_x(xh - 4.0, xh + 4.0, 0.0, kz, G.KEEL_D[0] / 2 + 0.1)
    # FC mounting holes, 30.5 and 20 mm patterns, centre at FC_X
    for p in (15.25, 10.0):
        for sx in (1, -1):
            for sy in (1, -1):
                d = d - cyl_z(z - 3.0, z + 1.0, FC_X + sx * p, sy * p, 1.0)
    return d
