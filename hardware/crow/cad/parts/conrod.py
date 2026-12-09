"""Connecting rod: crank pin -> yoke lever pin, CONROD_B between centres,
683ZZ (3 x 7 x 3) bearing pockets at both ends, 8 x 5 mm shank (Euler
buckling: see calc/structures.py and DESIGN.md 13.1)."""

import math

import numpy as np

from .. import params as P
from ..util import bd, cyl_x, prism, slot2d

META = dict(name="conrod", material="PETG", layer=0.16, walls=4, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Print flat. Press the 683ZZ bearings in from both sides of the eyes.")
PRINT_ROT = (0, 90, 0)


def pins(theta_deg=None):
    """(Q crank pin, P lever pin) as (y, z) for the left wing at crank angle theta."""
    from ...calc import linkage
    from .gear_output import crank_angle_at_rest
    th = math.radians(crank_angle_at_rest() if theta_deg is None else theta_deg)
    phi, mu, Pp, Q = linkage.solve(np.array([th]))
    return (float(Q[0, 0]), float(Q[1, 0])), (float(Pp[0, 0]), float(Pp[1, 0]))


def make(theta_deg=None):
    x0, x1 = P.GEARBOX_X["conrod"]
    q, p = pins(theta_deg)
    body = prism(slot2d(q, p, 6.0), x0, x1, plane="YZ")
    # slim the shank to 8 mm wide between the eyes
    d = np.subtract(p, q)
    L = float(np.hypot(*d))
    u = d / L
    nrm = np.array([-u[1], u[0]])
    shank_cut = []
    for s in (1, -1):
        a = np.add(q, u * 9.0) + s * nrm * 4.0
        b = np.add(p, -u * 9.0) + s * nrm * 4.0
        c = np.add(p, -u * 9.0) + s * nrm * 8.0
        e = np.add(q, u * 9.0) + s * nrm * 8.0
        shank_cut.append(prism([tuple(a), tuple(b), tuple(c), tuple(e)], x0 - 1, x1 + 1, plane="YZ"))
    for c_ in shank_cut:
        body = body - c_
    for y, z in (q, p):
        body = body - cyl_x(x0 - 1, x1 + 1, y, z, 3.5)     # 683ZZ OD 7
    return body
