"""Fuselage shell: one closed body lofted through the superelliptic sections of
geom.BODY_STATIONS, SHELL_T thick, cut into five printable pieces that overlap
on lips and are held by M2 nylon screws (DESIGN.md 8.1):

    shell_nose        x 110 -> tip; the pitot port at the tip
    shell_mid_upper   canopy, x -40 -> 110 above the split line; ring lips into
                      the nose and the tail pieces; two snap clips on the keel
    shell_mid_lower   belly, x -40 -> 110 below the split line; ring lips; the
                      split lip up inside the canopy; switch / charge port
    shell_tail_upper  x -112 -> -40 above the split line; one keel clip
    shell_tail_lower  battery hatch, x -112 -> -40 below the split line; the
                      split lip up inside the tail upper; cooling slots

Openings: the two shoulder openings (geom.SHOULDER_OPENING, from the fit sweep),
the open aft end (the tail node and carriage pass through it), the pitot port,
the switch port, the cooling slots, the screw holes. Nothing else.

A lip is a band LIP_T thick inside the wall of the neighbouring piece with
LIP_GAP of sliding clearance; it is fused over FUSE mm to the wall of its own
piece and reaches RING_LIP (ring joints) or SPLIT_LIP (split line) past the
joint.
"""

import math

import numpy as np

from .. import geom as G
from ..util import bd, box, cyl_x, cyl_y, prism

LIP_GAP = 0.1          # sliding gap between a lip and the wall it fits inside
LIP_T = 0.8            # lip thickness
RING_LIP = 6.0         # ring lips: overlap into the neighbouring piece
SPLIT_LIP = 5.0        # split-line lips: overlap up into the upper piece
FUSE = 4.0             # length / height of a lip fused to its own wall
SCREW_R = 1.1          # M2 clearance hole
CLIP_W = 6.0           # keel clip: width along x
CLIP_WALL = 1.6        # keel clip: wall round the tube
WIRE_N = 72            # points round a section


def _wire(x, inset=0.0):
    y, z = G.section_curve(x, inset, WIRE_N)
    pts = [bd.Vector(float(x), float(a), float(b)) for a, b in zip(y, z)]
    return bd.Wire([bd.Edge.make_spline(pts, periodic=True)])


def _xs(x0, x1, step=6.0):
    xs = [x0, x1] + [s[0] for s in G.BODY_STATIONS if x0 < s[0] < x1]
    n = max(2, int(math.ceil((x1 - x0) / step)) + 1)
    return sorted(set(round(float(v), 3) for v in xs + list(np.linspace(x0, x1, n))))


def solid(x0, x1, inset=0.0, step=4.0):
    """The body's section solid between x0 and x1 (sections shrunk by inset),
    clipped to the shell's ends."""
    lo, hi = G.shell_x()
    x0, x1 = max(x0, lo), min(x1, hi)
    return bd.Solid.make_loft([_wire(x, inset) for x in _xs(x0, x1, step)], ruled=True)


def skin(x0, x1):
    """Wall between x0 and x1, open at both ends."""
    return solid(x0, x1) - solid(x0 - 1.0, x1 + 1.0, inset=G.SHELL_T)


def piece(x0, x1, half, ring_fwd=False, ring_aft=False, split_lip=False, takes_fwd=False):
    """One shell piece between x0 and x1, ``half`` 'upper' / 'lower' / None, with
    ring lips reaching RING_LIP forward of x1 / aft of x0 into the next piece and,
    for a lower piece, the split lip reaching SPLIT_LIP up inside the upper one.
    ``takes_fwd``: the piece receives a neighbour's ring lip at x1 (the tail pieces).
    The split lip and the wall thickening that carries it stop where something else
    already lines the upper wall: short of the upper piece's fused ring-lip roots
    (FUSE at a ringed end) and of a received ring lip (RING_LIP at x1). Run through
    those zones they overlapped them by the lip thickness (cad/fit.py: belly / canopy
    0.72 mm, hatch / belly 0.73, hatch / canopy 0.4).
    Built as (outer envelope) - (cavity), both unions of lofts that meet on plane
    faces, so no boolean has to fuse nearly coincident lofted surfaces."""
    T = G.SHELL_T
    i_lip_out, i_lip_in = T + LIP_GAP, T + LIP_GAP + LIP_T
    z = G.SHELL_SPLIT_Z
    env = solid(x0, x1)
    cav_lo, cav_hi = x0 - 1.0, x1 + 1.0
    if ring_fwd:
        env = env + solid(x1, x1 + RING_LIP, i_lip_out)
        cav_hi = x1 - FUSE
    if ring_aft:
        env = env + solid(x0 - RING_LIP, x0, i_lip_out)
        cav_lo = x0 + FUSE
    cav = solid(cav_lo, cav_hi, T)
    rings = []                                    # ring-lip cavities, inset i_lip_in
    if ring_fwd:
        rings.append(solid(cav_hi, x1 + RING_LIP + 1.0, i_lip_in))
    if ring_aft:
        rings.append(solid(x0 - RING_LIP - 1.0, cav_lo, i_lip_in))
    for r in rings:
        cav = cav + r
    if half == "upper":
        env = env & box(-300, 300, -90, 90, z, 120)
    elif half == "lower":
        env = env & box(-300, 300, -90, 90, -120, z)
        if split_lip:
            l0 = x0 + FUSE if ring_aft else x0                  # split-lip extent along x
            l1 = x1 - FUSE if ring_fwd else (x1 - RING_LIP if takes_fwd else x1)
            env = env + (solid(l0, l1, i_lip_out) & box(-300, 300, -90, 90, z, z + SPLIT_LIP))
            # above the step at z - FUSE the wall thickens to carry the split lip; in the
            # ring-lip zones the very same ring cavities are reused, so the cut at the step
            # leaves no sliver faces between two nearly identical lofts
            lip_cav = solid(cav_lo, cav_hi, i_lip_in)
            for r in rings:
                lip_cav = lip_cav + r
            if takes_fwd:
                # where the neighbour's ring lip comes in (x > x1 - RING_LIP) the wall keeps its
                # plain thickness up to the split line: that lip lines it there
                lip_cav = ((lip_cav & box(-300, l1, -90, 90, -120, 120))
                           + (cav & box(l1, 300, -90, 90, -120, 120)))
            cav = ((cav & box(-300, 300, -90, 90, -120, z - FUSE))
                   + (lip_cav & box(-300, 300, -90, 90, z - FUSE, 120)))
    return env - cav


def shoulder_cut():
    """The two shoulder openings: the outline geom.SHOULDER_OPENING (x, z) through
    the side walls at |y| > SHOULDER_CUT_Y. The outline spans the split line and
    is convex, so the canopy lifts off and the belly drops off round the yokes."""
    poly = G.SHOULDER_OPENING
    yc = G.SHOULDER_CUT_Y
    return prism(poly, yc, 90.0, plane="XZ") + prism(poly, -90.0, -yc, plane="XZ")


def screw_holes(key):
    """Radial (along y) M2 holes, both sides, at the geom.SHELL_SCREWS points."""
    c = None
    for x, z in G.SHELL_SCREWS[key]:
        h = cyl_y(-90.0, 90.0, x, z, SCREW_R)
        c = h if c is None else c + h
    return c


def keel_clip(x):
    """Snap C-clip hanging from the top of the wall onto the keel tube at x: a
    rib down from the canopy, the tube bore, open below over 6 mm (narrower than
    the tube, so it snaps on)."""
    r = 0.5 * G.KEEL_D[0]
    kz = G.KEEL_Z
    half = r + CLIP_WALL
    rib = box(x - 0.5 * CLIP_W, x + 0.5 * CLIP_W, -half, half, kz - 0.6 * r, 120.0)
    rib = rib & solid(x - CLIP_W, x + CLIP_W, inset=0.3)
    rib = rib - cyl_x(x - CLIP_W, x + CLIP_W, 0.0, kz, r + 0.05)
    rib = rib - box(x - CLIP_W, x + CLIP_W, -3.0, 3.0, kz - 2.0 * r, kz - 0.5 * r)
    return rib


def pitot_port():
    return cyl_x(G.PITOT["x"][0] + 60.0, G.shell_x()[1] + 5.0, 0.0, G.PITOT["z"], G.PITOT_PORT_R)


def switch_port():
    x0, x1, z0, z1 = G.SWITCH_PORT
    return box(x0, x1, 10.0, 90.0, z0, z1)


def cooling_slots():
    c = None
    for x0, x1, yc, w in G.COOLING_SLOTS:
        s = box(x0, x1, yc - 0.5 * w, yc + 0.5 * w, -120.0, G.SHELL_SPLIT_Z - 10.0)
        c = s if c is None else c + s
    return c
