"""Leading-edge panel loft (shared by the arm and hand panels)."""

import math

import numpy as np

from .. import geom as G
from .. import params as P
from ..util import bd, box


def section(r: float, n: int = 28):
    """Closed (x, z) outline of the panel at r: a round nose ahead of the
    spar, tapering to a 1.2 mm lip at panel_depth behind the leading edge."""
    D = G.panel_depth(r)
    T = G.panel_thickness(r)
    xle = G.le_x(r)
    u_s = xle - G.spar_x(r)                       # spar distance behind the LE
    nose = max(u_s + 0.5 * T, 0.35 * D)
    pts = []
    for k in range(n + 1):                         # upper surface LE -> rear
        u = D * (k / n) ** 1.6
        if u <= nose:
            w = 0.5 * T * math.sqrt(max(0.0, 1.0 - ((nose - u) / nose) ** 2)) if nose > 0 else 0
        else:
            w = 0.5 * T + (0.6 - 0.5 * T) * (u - nose) / (D - nose)
        pts.append((xle - u, max(w, 0.3)))
    lower = [(x, -w) for x, w in reversed(pts)]
    out = pts + lower[1:-1]
    return [(x, P.HINGE_Z + z) for x, z in out]


def loft_panel(r0: float, r1: float, n_st: int = 7):
    rs = np.linspace(r0, r1, n_st)
    wires = []
    for r in rs:
        y = G.y_of(r)
        pts3 = [bd.Vector(x, y, z) for x, z in section(r)]
        wires.append(bd.Wire.make_polygon(pts3, close=True))
    return bd.Solid.make_loft(wires, ruled=False)


def panel(r0: float, r1: float, spar_od: float, clip_radii):
    p = loft_panel(r0, r1)
    p = p - G.spar_cyl(r0 - 2, r1 + 2, spar_od / 2 + 0.2)
    # notches where the blade clips ride on the spar (clip + spring tab)
    for rc in clip_radii:
        x, y, z = G.spar_point(rc)
        p = p - box(x - 30.0, x + spar_od / 2 + 2.5, y - 4.0, y + 4.0, z - 15, z + 15)
    return p
