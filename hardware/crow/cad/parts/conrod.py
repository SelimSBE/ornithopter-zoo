"""Connecting rod: crank pin -> yoke lever pin, CONROD_B between centres, an F695ZZ
(5 x 13 x 4, flanged) bonded in each eye, 8 x 5 mm shank (Euler buckling: see
calc/structural.py).

Staggered drive (DESIGN.md 5, 8.2): the LEFT conrod runs in GEARBOX_X["conrod"]
(x 40 .. 45), the RIGHT one CONROD_STAGGER further forward in GEARBOX_X["conrod_r"]
(x 46.5 .. 51.5); in one shared slab their big ends overlapped at the centreline
(crank ~155 deg). The two rods are the same part (a flat plate: the right one is the
left one turned over). Each crank pin is overhung from its gear boss and ends flush with
its rod's front face. The right crank pin passes through the left rod's slab, 13 mm
from the left crank pin at crank 180 deg: the big-end eye radius BIG_EYE_R = 9 keeps
1.5 mm between that pin (r 2.5) and the left rod's eye (it was 10: 0.5 mm)."""

import math

import numpy as np

from .. import params as P
from ..util import bd, cyl_x, prism

META = dict(name="conrod", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Two identical rods (the right is the left turned over; it runs 6.5 mm further "
                  "forward). Machined from 5 mm 7075-T6 plate (2D profile: waterjet / CNC, then ream "
                  "the eyes). Bond the F695ZZ bearings into the eyes (flanges on opposite faces) and "
                  "the big-end inner race onto its overhung crank pin (retaining compound). The PA-CF "
                  "rod missed the eye-lug life target (STRUCTURAL.md).")
PRINT_ROT = (0, 90, 0)


def pins(theta_deg=None):
    """(Q crank pin, P lever pin) as (y, z) for the left wing at crank angle theta."""
    from ...calc import linkage
    from .gear_output import crank_angle_at_rest
    th = math.radians(crank_angle_at_rest() if theta_deg is None else theta_deg)
    phi, mu, Pp, Q = linkage.solve(np.array([th]))
    return (float(Q[0, 0]), float(Q[1, 0])), (float(Pp[0, 0]), float(Pp[1, 0]))


EYE_R = 10.0          # small-end (lever-pin) eye radius (F695 OD 13 + 3.5 mm wall)
BIG_EYE_R = 9.0       # big-end (crank-pin) eye radius (F695 OD 13 + 2.5 mm wall): see the docstring


def _two_circle_outline(c0, r0, c1, r1, n=48):
    """Convex outline (y, z) round two circles (centre, radius): the rod blank."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    d = c1 - c0
    L = float(np.hypot(*d))
    a = math.atan2(d[1], d[0])
    b = math.acos((r0 - r1) / L)                  # tangent-point angle from the axis
    pts = []
    for k in range(n + 1):                        # outer arc round c1: a - b .. a + b
        t = a - b + (2 * b) * k / n
        pts.append(tuple(c1 + r1 * np.array([math.cos(t), math.sin(t)])))
    for k in range(n + 1):                        # outer arc round c0: a + b .. a + 2 pi - b
        t = a + b + (2 * math.pi - 2 * b) * k / n
        pts.append(tuple(c0 + r0 * np.array([math.cos(t), math.sin(t)])))
    return pts


def make(theta_deg=None, slab=None):
    """The rod at crank angle theta, LEFT-wing geometry, in the x slab ``slab`` (default the
    left rod's GEARBOX_X["conrod"])."""
    x0, x1 = slab or P.GEARBOX_X["conrod"]
    q, p = pins(theta_deg)
    body = prism(_two_circle_outline(q, BIG_EYE_R, p, EYE_R), x0, x1, plane="YZ")
    # slim the shank to 8 mm wide between the eyes
    d = np.subtract(p, q)
    L = float(np.hypot(*d))
    u = d / L
    nrm = np.array([-u[1], u[0]])
    for s in (1, -1):
        a = np.add(q, u * (BIG_EYE_R + 2.5)) + s * nrm * 4.0
        b = np.add(p, -u * (EYE_R + 2.5)) + s * nrm * 4.0
        c = np.add(p, -u * (EYE_R + 2.5)) + s * nrm * 10.0
        e = np.add(q, u * (BIG_EYE_R + 2.5)) + s * nrm * 10.0
        body = body - prism([tuple(a), tuple(b), tuple(c), tuple(e)], x0 - 1, x1 + 1, plane="YZ")
    for y, z in (q, p):
        body = body - cyl_x(x0 - 1, x1 + 1, y, z, 0.5 * P.BRG_DIMS[P.ROD_BRG][1])     # bearing seat
    return body


def make_right(theta_deg=None):
    """The RIGHT rod in assembly position: the left geometry in the right slab, mirrored."""
    from ..util import mirror_y
    return mirror_y(make(theta_deg, P.GEARBOX_X["conrod_r"]))
