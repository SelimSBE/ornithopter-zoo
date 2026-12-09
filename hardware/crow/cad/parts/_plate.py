"""Outline and lightening helpers for the flat gearbox / frame plates."""

import math


def hull_outline(circles, n=24):
    """Convex hull (list of (y, z)) of circles [((y, z), r), ...]."""
    pts = []
    for (cy, cz), r in circles:
        for k in range(n):
            a = 2 * math.pi * k / n
            pts.append((cy + r * math.cos(a), cz + r * math.sin(a)))
    pts = sorted(set((round(p[0], 6), round(p[1], 6)) for p in pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _inside(poly, y, z):
    n = len(poly)
    inside = False
    for i in range(n):
        y1, z1 = poly[i]
        y2, z2 = poly[(i + 1) % n]
        if (z1 > z) != (z2 > z) and y < (y2 - y1) * (z - z1) / (z2 - z1) + y1:
            inside = not inside
    return inside


def _edge_dist(poly, y, z):
    best = 1e9
    n = len(poly)
    for i in range(n):
        (y1, z1), (y2, z2) = poly[i], poly[(i + 1) % n]
        dy, dz = y2 - y1, z2 - z1
        t = max(0.0, min(1.0, ((y - y1) * dy + (z - z1) * dz) / max(dy * dy + dz * dz, 1e-12)))
        best = min(best, math.hypot(y - (y1 + t * dy), z - (z1 + t * dz)))
    return best


def windows(poly, keep, r_max=9.0, r_min=3.0, rim=3.0, web=3.0, step=3.0):
    """Greedy lightening holes: circles inside the outline that stay ``rim``
    from its edge and ``web`` from every keep-out circle [((y, z), r)] and
    from each other. Returns [(y, z, r)]."""
    ys = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    cands = []
    y = min(ys)
    while y <= max(ys):
        z = min(zs)
        while z <= max(zs):
            if _inside(poly, y, z):
                r = min(r_max, _edge_dist(poly, y, z) - rim)
                for (ky, kz), kr in keep:
                    r = min(r, math.hypot(y - ky, z - kz) - kr - web)
                if r >= r_min:
                    cands.append((r, y, z))
            z += step
        y += step
    cands.sort(reverse=True)
    out = []
    for r, y, z in cands:
        rr = r
        for (oy, oz, orr) in out:
            rr = min(rr, math.hypot(y - oy, z - oz) - orr - web)
        if rr >= r_min:
            out.append((y, z, rr))
    return out
