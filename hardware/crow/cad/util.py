"""Small geometry helpers on top of build123d (all units mm)."""

from __future__ import annotations

import math

import numpy as np

from ._kernel import load

bd = load()


# --- primitives in absolute placement ------------------------------------------
def box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box from its extents."""
    return bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * bd.Box(x1 - x0, y1 - y0, z1 - z0)


def cyl(p0, p1, r):
    """Cylinder of radius r from point p0 to point p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    h = float(np.linalg.norm(d))
    c = bd.Cylinder(r, h)            # along +z, centred
    z = bd.Vector(0, 0, 1)
    v = bd.Vector(*(d / h))
    axis = z.cross(v)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, z.dot(v)))))
    if axis.length < 1e-9:
        rot = bd.Location() if ang < 90 else bd.Rot(180, 0, 0)
    else:
        rot = bd.Location((0, 0, 0), (axis.X, axis.Y, axis.Z), ang)
    mid = (p0 + p1) / 2
    return bd.Pos(*mid) * (rot * c)


def cyl_x(x0, x1, y, z, r):
    return cyl((x0, y, z), (x1, y, z), r)


def cyl_y(y0, y1, x, z, r):
    return cyl((x, y0, z), (x, y1, z), r)


def cyl_z(z0, z1, x, y, r):
    return cyl((x, y, z0), (x, y, z1), r)


def prism(points2d, z0, z1, plane="XY"):
    """Extrude a closed 2D polygon. plane 'XY': points are (x, y), extruded
    along z from z0 to z1; 'YZ': points (y, z), along x; 'XZ': points (x, z),
    along y."""
    pts = [tuple(map(float, p)) for p in points2d]
    if plane == "XY":
        pl = bd.Plane.XY.offset(z0)
        f = pl * bd.make_face(bd.Polyline(*pts, close=True))
        return bd.extrude(f, z1 - z0)
    if plane == "YZ":
        f = bd.Plane.YZ.offset(z0) * bd.make_face(bd.Polyline(*pts, close=True))
        return bd.extrude(f, z1 - z0)
    if plane == "XZ":
        # Plane.XZ normal is -y; build at y = z0 and extrude towards +y.
        f = bd.Plane.XZ.offset(-z0) * bd.make_face(bd.Polyline(*pts, close=True))
        return bd.extrude(f, -(z1 - z0))
    raise ValueError(plane)


def rounded_rect(w, h, r, n=6):
    """Points of a rounded rectangle centred at the origin."""
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                       (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def slot2d(p0, p1, r, n=8):
    """Points of a stadium (slot) between centres p0 and p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    a = math.atan2(d[1], d[0])
    pts = []
    for c, a0 in ((p1, a - math.pi / 2), (p0, a + math.pi / 2)):
        for k in range(n + 1):
            t = a0 + math.pi * k / n
            pts.append((c[0] + r * math.cos(t), c[1] + r * math.sin(t)))
    return pts


# --- gears ----------------------------------------------------------------------
def involute_gear_points(z: int, m: float, pressure_deg: float = 20.0, n_inv: int = 5):
    """Outline of a standard involute spur gear (no profile shift, no
    trochoidal root fillet), closed list of (x, y) points around the origin."""
    alpha = math.radians(pressure_deg)
    rp = z * m / 2
    rb = rp * math.cos(alpha)
    ra = rp + m
    rf = rp - 1.25 * m
    inv = lambda a: math.tan(a) - a
    half_t = math.pi / (2 * z) + inv(alpha)          # half tooth angle at the base circle
    rs = np.linspace(max(rb, rf), ra, n_inv)
    pts = []
    for i in range(z):
        c = 2 * math.pi * i / z
        flank = [(r, half_t - inv(math.acos(min(1.0, rb / r)))) for r in rs]
        if rf < rb:                                   # radial flank below the base circle
            flank = [(rf, flank[0][1])] + flank
        pts.extend((r * math.cos(c - th), r * math.sin(c - th)) for r, th in flank)
        pts.extend((r * math.cos(c + th), r * math.sin(c + th)) for r, th in reversed(flank))
        g = c + math.pi / z                           # root point in the middle of the gap
        pts.append((rf * math.cos(g), rf * math.sin(g)))
    return pts


def gear(z, m, face, bore, x0=0.0, hub_r=None, hub_len=0.0, lighten=True, web=None):
    """Spur gear along +z from z = x0 (local), centred on the origin.
    ``web``: if given, the disc between the hub and the rim is thinned to
    this thickness (centred), leaving a 1.5 m deep rim under the teeth."""
    g = prism(involute_gear_points(z, m), x0, x0 + face)
    rf = z * m / 2 - 1.25 * m
    if web is not None:
        r_in = (hub_r or bore / 2 + 2.5) + 0.5
        r_out = rf - 1.5 * m
        side = (face - web) / 2
        if r_out > r_in + 1 and side > 0.2:
            for z0, z1 in ((x0 - 1, x0 + side), (x0 + face - side, x0 + face + 1)):
                g = g - (cyl_z(z0, z1, 0, 0, r_out) - cyl_z(z0 - 1, z1 + 1, 0, 0, r_in))
    if lighten and rf > 12:
        n = 5
        for k in range(n):
            a = 2 * math.pi * k / n
            rr = 0.55 * rf
            hole = cyl_z(x0 - 1, x0 + face + 1, rr * math.cos(a), rr * math.sin(a), 0.28 * rf)
            g = g - hole
    if hub_r:
        g = g + cyl_z(x0, x0 + face + hub_len, 0, 0, hub_r)
    g = g - cyl_z(x0 - 5, x0 + face + hub_len + 5, 0, 0, bore / 2)
    return g


def place(shape, loc):
    return loc * shape


def mirror_y(shape):
    return bd.mirror(shape, about=bd.Plane.XZ)


def rot_about(shape, origin, axis, deg):
    """Rotate shape about an axis through origin."""
    ax = bd.Axis(tuple(map(float, origin)), tuple(map(float, axis)))
    return shape.rotate(ax, deg)
