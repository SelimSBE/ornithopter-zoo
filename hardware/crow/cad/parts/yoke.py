"""Shoulder yoke (one per wing): the part that flaps. Redesign (STRUCTURAL.md):

* machined 7075-T6 (was PA-CF: below the life target), beam OD 16 around the flap axis, turning on two F695ZZ flanged
  bearings (5 x 13 x 4): rear in the rear clevis cheek on the 19 mm stub of
  the gearbox front plate, front on the stub of the carbon front frame;
* clevis lever: rear cheek (LEVER_X) and front cheek (LEVER_FRONT_X) either
  side of the conrod, 4 mm steel pin in double shear (was a 3 mm pin in a
  single printed plate);
* holds the leading-edge spar root in two 6800ZZ bearings (10 x 19 x 5; were MR148ZZ)
  20 mm apart, so the spar (and the whole wing) turns in pitch (the aileron)
  about its own axis, which meets the flap axis;
* flap-spring horn (F1): two 3 mm lugs below the axis carrying the eye pin
  of the centring spring cartridge (calc/flapspring.py), with a slot for the
  cartridge rod to swing;
* carries the incidence servo (9 g class) in a cradle below, moved 10 mm
  forward to clear the front clevis cheek.

Staggered drive: the RIGHT yoke's clevis (both cheeks, the conrod gap, the lever-pin
bore) sits params.CONROD_STAGGER (6.5 mm) further forward than the left one's, to
straddle the right conrod (make_right). The beam, bearings, spar housing, spring horn and
servo cradle are the same on both: the cradle cannot follow the clevis forward (the
incidence servo then hits the flap-spring cartridge cap, cad/fit.py), so the right front
cheek (x 52 .. 56) runs into the cradle block and the servo pocket notches its lower edge
by up to ~3 mm between y 27 and 40 (the cheek's root, merged with the cradle block), and
the cradle's 1 mm rear wall (x 51 .. 52, inside the conrod gap) is cut away: the conrod
swept 0.5 mm into it near crank 10 deg. Left and right yokes are therefore different parts
(the right is not the left's mirror image).
"""

import math

from .. import geom as G
from .. import params as P
from ..util import box, bd, cyl_x, cyl_y, prism, slot2d

META = dict(name="yoke", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=2, mirrored=True, time_class="M",
            notes="Mirrored pair. Machined from 7075-T6 (3-axis CNC service, two set-ups; the STL is "
                  "the machining model). Bearing pockets H7, lever-pin bore reamed. The printed PA-CF "
                  "version could not reach the 30 h life (STRUCTURAL.md): print it only as a fit "
                  "mock-up.")
PRINT_ROT = (0, -90, 0)
SERVO = (23.0, 12.5, 22.5)          # body x, z, y extents of the 9 g incidence servo
SERVO_SHAFT = (58.0, 8.0)           # (x, z) of the servo output shaft


def lever_pin(phi_deg: float = 0.0):
    psi = math.radians(phi_deg) + math.pi + math.radians(P.ROCKER_DELTA_DEG)
    return (P.HINGE_Y + P.ROCKER_R * math.cos(psi), P.HINGE_Z + P.ROCKER_R * math.sin(psi))


FLAP_RANGE_DEG = (-40.0, 35.5)      # linkage flap range (-38 .. 33.5) + 2 deg


def horn_slots():
    """(x0, x1, u0, u1, h, r_disc) of the spring horn's swing slots, u measured from the eye
    pin towards the body: the narrow eye gap between the lugs (eye end 3.9 mm thick in 4 mm,
    boss r 4 + 1, web half-height 2.75 + 1) and the wide slot for the eye end's neck
    (d 5.5) and the push-pull rod, 1 mm clear all round."""
    hx0, hx1 = P.FLAP_HORN_X
    e = P.FLAP_EYE
    return [(hx0 + 3.0, hx1 - 3.0, 0.0, e["neck"][0] + 1.0, 0.5 * e["neck_d"] + 1.0, e["r"] + 1.25),   # r 5.25: not tangent to the horn floor (z 6)
            (hx0 + 1.25, hx1 - 1.25, e["neck"][0] - 1.0, 16.0, 0.5 * e["neck_d"] + 1.0, 0.0)]


def swept_slot(u0, u1, h, r_disc=0.0, n=16):
    """(y, z) polygons covering a bar [u0, u1] x [-h, h] (u from the spring-horn pin towards
    the body) as it turns about the pin through the flap range: relative to the yoke the
    cartridge, which stays parallel to y, turns by the flap angle about the pin. The sweep is
    the bar at both ends of the range plus the annular sector between them."""
    hy, zp = P.HINGE_Y, P.HINGE_Z - P.FLAP_HORN_R
    b0, b1 = (math.radians(v) for v in FLAP_RANGE_DEG)

    def w(u, v):
        return (hy - u, zp + v)

    def bar(b):
        c, s = math.cos(b), math.sin(b)
        return [w(u * c - v * s, u * s + v * c) for u, v in ((u0, -h), (u1, -h), (u1, h), (u0, h))]

    R = math.hypot(u1, h)
    bs = [b0 + (b1 - b0) * i / n for i in range(n + 1)]
    outer = [w(R * math.cos(b), R * math.sin(b)) for b in bs]
    ri = u0 if u0 > 0 else 1.0                       # (inside r_disc when u0 = 0)
    inner = [w(ri * math.cos(b), ri * math.sin(b)) for b in reversed(bs)]
    polys = [bar(b0), bar(b1), outer + inner]
    if r_disc:
        polys.append([w(r_disc * math.cos(2 * math.pi * i / 24), r_disc * math.sin(2 * math.pi * i / 24))
                      for i in range(24)])
    return polys


def make(dx: float = 0.0):
    """The LEFT yoke; ``dx`` moves the clevis forward (make_right)."""
    hy, hz = P.HINGE_Y, P.HINGE_Z
    xs = G.SPAR_ROOT_X
    x0, x1 = G.YOKE_X
    R = G.YOKE_BEAM_OD / 2
    y = cyl_x(x0, x1, hy, hz, R)                                     # main beam
    rh0, rh1 = G.SPAR_HOUSING_R
    y = y + G.spar_cyl(rh0, rh1, G.SPAR_BEARING[0] / 2 + G.SPAR_HOUSING_WALL)       # spar housing (root-bearing pair)
    y = y + box(xs - 10, xs + 10, hy - 3, hy + 3, hz - R, hz + R)
    pin = lever_pin(0.0)
    LX = (G.LEVER_X[0] + dx, G.LEVER_X[1] + dx)
    LFX = (G.LEVER_FRONT_X[0] + dx, G.LEVER_FRONT_X[1] + dx)
    for c0, c1 in (LX, LFX):                                         # clevis cheeks
        y = y + prism(slot2d((hy, hz), pin, G.YOKE_CHEEK_R), c0, c1, plane="YZ")
    hx0, hx1 = P.FLAP_HORN_X
    a = P.FLAP_HORN_R
    y = y + box(hx0, hx1, hy - 6.0, hy + 6.0, hz - a - 5.0, hz)     # spring horn lugs
    sx, sz = SERVO_SHAFT
    w_ = G.YOKE_SHELL
    cx0, cx1 = sx - 6.0 - w_, sx - 6.0 + SERVO[0] + w_
    cy0, cy1 = hy + 9.5 - SERVO[2] - w_, hy + 9.5
    cz0, cz1 = sz - SERVO[1] / 2 - w_, hz - 4
    y = y + box(cx0, cx1, cy0, cy1, cz0, cz1)
    y = y - box(cx0 + w_, cx1 - w_, cy0 + w_, cy1 + 1, cz0 - 1, sz + SERVO[1] / 2)
    y = y - box(cx0 + 4.0, cx1 - 4.0, cy0 - 1, cy1 + 1, cz0 + 2.5, sz + SERVO[1] / 2 - 2.5)   # open sides
    # conrod gap between the cheeks
    gap = slot2d((hy - 9.0, hz - 1.0), (pin[0] - 6.0, pin[1] - 1.0), 16.0)
    y = y - prism(gap, LX[1], LFX[0], plane="YZ")
    if dx:
        # the right yoke's gap (x 46 .. 52) runs through the servo cradle's rear wall
        # (x 51 .. 52), whose floor corner the conrod's lower edge swept 0.5 mm into near
        # crank 10 deg (cad/fit.py): that wall is cut away; the servo's back end bears on
        # the front cheek (x 52 .. 56) and the cradle's side walls from x 52
        y = y - box(cx0 - 0.5, LFX[0], cy0 - 1.0, cy1 + 1.0, cz0 - 1.0, cz1 + 0.01)
    bD, bW = G.YOKE_BEARING
    y = y - cyl_x(x0 - 1.0, x1 + 1.0, hy, hz, G.STUB_D / 2 + 0.3)
    y = y - cyl_x(x0 - 1.0, x0 + bW, hy, hz, bD / 2)                 # F695ZZ pockets
    y = y - cyl_x(x1 - bW, x1 + 1.0, hy, hz, bD / 2)
    # lightening bore: full size up to the spring horn, 8 mm under it (the horn's swing slot
    # comes within 2 mm of the beam's bore there, cad/fit.py round 2)
    y = y - cyl_x(LFX[1] + 1.0, hx0 - 1.0, hy, hz, G.YOKE_BORE_D / 2)
    y = y - cyl_x(hx0 - 1.5, x1 - bW - 1.0, hy, hz, 4.0)
    # spring horn: eye gap and swing slots for the cartridge eye end and rod (towards the body)
    for x_a, x_b, u0, u1, h, r_disc in horn_slots():
        cut = None
        for poly in swept_slot(u0, u1, h, r_disc):
            pr = prism(poly, x_a, x_b, plane="YZ")
            cut = pr if cut is None else cut + pr
        y = y - cut
    y = y - cyl_x(hx0 - 1.0, hx1 + 1.0, hy, hz - a, P.FLAP_PIN_D / 2 - 0.05)
    b0, b1 = G.SPAR_BEARING_Y
    w = G.SPAR_BEARING[1]
    y = y - G.spar_cyl(rh0 - 1.0, rh1 + 1.0, P.ARM_SPAR[0] / 2 + 0.6)
    y = y - G.spar_cyl(b0 - hy, b0 - hy + w, G.SPAR_BEARING[0] / 2)
    y = y - G.spar_cyl(b1 - hy, b1 - hy + w, G.SPAR_BEARING[0] / 2)
    # spar-horn cage between the bearings (cad/fit.py round 2): bore 1.1 mm clear of the horn
    # ring and a bottom window for the arm and the clamp screw over +/- 20 deg of incidence
    # (the old 18 x 8.5 mm window left the ring and the clamp ears inside solid metal)
    c0, c1 = G.spar_cage_y()
    y = y - G.spar_cyl(c0 - hy, c1 - hy, G.SPAR_CAGE_BORE_R)
    xc = G.spar_x(0.5 * (c0 + c1) - hy)
    wa = math.radians(G.SPAR_CAGE_WINDOW_DEG)
    Rw = 16.0
    y = y - prism([(xc, hz), (xc + Rw * math.sin(wa), hz - Rw * math.cos(wa)), (xc + Rw * math.sin(wa), hz - Rw - 4),
                   (xc - Rw * math.sin(wa), hz - Rw - 4), (xc - Rw * math.sin(wa), hz - Rw * math.cos(wa))],
                  c0, c1, plane="XZ")
    y = y - cyl_x(LX[0] - 1.0, LFX[1] + 1.0, pin[0], pin[1], P.LINK_PIN_D / 2 - 0.05)
    return y


def make_right():
    """The RIGHT yoke in assembly position: its clevis CONROD_STAGGER forward."""
    from ..util import mirror_y
    return mirror_y(make(P.CONROD_STAGGER))


def placements():
    """Left as drawn; the right is its own part (make_right), not the left's mirror."""
    return [lambda s: s, lambda s: make_right()]
