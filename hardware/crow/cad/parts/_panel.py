"""Leading-edge panel loft (shared by the arm and hand panels)."""

import math

import numpy as np

from .. import geom as G
from .. import params as P
from ..util import bd, box


def section(r: float, n: int = 28):
    """Closed (x, z) outline of the panel at r: a round nose ahead of the
    spar, tapering to a 1.2 mm lip at panel_depth behind the leading edge, bent
    onto the 6 deg cambered mean line (camber_z; zero offset at the spar axis)."""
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
    zc = lambda x: camber_z(r, xle - x) - camber_z(r, u_s)      # 0 on the spar axis (bore stays concentric)
    return [(x, P.HINGE_Z + z + zc(x)) for x, z in out]


def camber_z(r: float, u: float) -> float:
    """Height (mm) of the wing's mean line u mm behind the leading edge at r: a circular
    arc over the local chord whose slope at the leading edge is CAMBER_DEG (6 deg:
    maximum camber 2.6 % of the chord at mid-chord; DESIGN.md 6.8). The panel section is
    bent onto this line, so the printed nose droops ahead of the spar."""
    th = math.radians(P.CAMBER_DEG)
    if th <= 0:
        return 0.0
    c = P.chord_at(r)
    R = c / (2.0 * math.sin(th))
    return math.sqrt(max(0.0, R * R - (u - 0.5 * c) ** 2)) - R * math.cos(th)


def loft_panel(r0: float, r1: float, n_st: int = 7):
    rs = np.linspace(r0, r1, n_st)
    wires = []
    for r in rs:
        y = G.y_of(r)
        pts3 = [bd.Vector(x, y, z) for x, z in section(r)]
        wires.append(bd.Wire.make_polygon(pts3, close=True))
    return bd.Solid.make_loft(wires, ruled=False)


def panel(r0: float, r1: float, spar_od: float, clip_blades, splice=False, fitting=False):
    """Panel between r0 and r1 with notches where the blade clips ride on the
    spar (the ring + spring tab, and the clip tail along the blade's quill),
    and pockets for the spar splice sleeve and the spar-end fitting."""
    from ..util import prism
    from ._clip import notch_outline
    p = loft_panel(r0, r1, n_st=max(7, int((r1 - r0) / 18)))
    r_sp = min(r1, P.SPAR_END_R) if fitting else r1
    line = "arm" if r1 <= P.WRIST_R + 1e-6 else "hand"          # the tube this panel holds
    p = p - G.line_cyl(r0 - 2, r_sp + 2 if not fitting else r_sp, spar_od / 2 + 0.2, line)
    for b in clip_blades:
        x, y, z = G.spar_point(b["clip_r"])
        p = p - box(x - 9.0, x + spar_od / 2 + 2.5, y - 4.0, y + 4.0, z - 15, z + 15)
        p = p - prism(notch_outline(b, spar_od), z - 15, z + 15)
    if splice:
        from .spar_splice import make as splice_make
        s = splice_make()
        p = p - s
        from .spar_splice import S, arm_point, hand_point
        from ..util import cyl
        ra = P.ARM_SPAR[0] / 2 + S["bond"] + S["arm_wall"] + 0.2
        rh = P.HAND_SPAR[0] / 2 + S["bond"] + S["hand_wall"] + 0.2
        p = p - cyl(arm_point(P.WRIST_R - S["arm_socket"]), arm_point(P.WRIST_R + 1.5), ra)
        p = p - cyl(hand_point(P.WRIST_R - 1.0), hand_point(P.WRIST_R + S["hand_socket"]), rh)
    if fitting:
        from .spar_end_fitting import _hull, footprint
        from ..util import cyl
        z = P.HINGE_Z
        p = p - prism(_hull([q for poly in footprint() for q in poly]), z - 15, z + 15)   # one pocket
        # a channel for each socketed quill where it leaves its socket and runs on through
        # the panel's nose / under-surface (it passed through the solid panel: cad/fit.py);
        # QUILL_CHANNEL_GAP all round lets the quill bend near its root
        for b in G.blades():
            if not b["socket"]:
                continue
            (sx, sy), (ux, uy) = b["spar_pt"], b["dir"]
            zq = z - b["quill_drop"]
            p = p - cyl((sx, sy, zq), (sx + ux * b["quill_len"], sy + uy * b["quill_len"], zq),
                        0.5 * b["quill_d"] + QUILL_CHANNEL_GAP)
    return p


QUILL_CHANNEL_GAP = 0.75          # mm, radial clearance round a socketed quill in the hand panel
