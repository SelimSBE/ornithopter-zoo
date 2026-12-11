"""Triangle-mesh geometry for the fit checks (numpy only, no CAD kernel):
subdivision, exact point-to-mesh distance, point-in-closed-mesh, rigid
transforms. Triangles are (n, 3, 3) arrays in mm."""

from __future__ import annotations

import math

import numpy as np


def subdivide(t, lmax):
    """Split triangles (longest-edge bisection) until every edge is <= lmax."""
    t = np.asarray(t, float)
    if len(t) == 0:
        return t.reshape(0, 3, 3)
    out = []
    work = t
    for _ in range(24):
        e = np.stack([np.linalg.norm(work[:, 1] - work[:, 0], axis=1),
                      np.linalg.norm(work[:, 2] - work[:, 1], axis=1),
                      np.linalg.norm(work[:, 0] - work[:, 2], axis=1)], axis=1)
        big = e.max(axis=1) > lmax
        out.append(work[~big])
        w = work[big]
        if len(w) == 0:
            break
        k = e[big].argmax(axis=1)
        idx = np.arange(len(w))
        a = w[idx, k]
        b = w[idx, (k + 1) % 3]
        c = w[idx, (k + 2) % 3]
        m = 0.5 * (a + b)
        work = np.concatenate([np.stack([a, m, c], axis=1), np.stack([m, b, c], axis=1)])
    else:
        out.append(work)
    return np.concatenate(out)


def sample_points(t, lmax):
    """Surface sample points of a mesh: the vertices and centroids of the
    triangles after subdivision to edges <= lmax (every surface point is
    within lmax / sqrt(3) of a sample)."""
    s = subdivide(t, lmax)
    if len(s) == 0:
        return np.zeros((0, 3))
    v = np.unique(np.round(s.reshape(-1, 3), 4), axis=0)
    return np.concatenate([v, s.mean(axis=1)])


def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p (all (n, 3)); Ericson,
    Real-Time Collision Detection 5.1.5, vectorised."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        v = vb * denom
        w = vc * denom
        res = a + ab * v[:, None] + ac * w[:, None]                    # interior
        # edge regions
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        res[m] = (a + ab * t[:, None])[m]
        m2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        res[m2] = (a + ac * t[:, None])[m2]
        m3 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        res[m3] = (b + (c - b) * t[:, None])[m3]
    # vertex regions last (they override)
    res[(d1 <= 0) & (d2 <= 0)] = a[(d1 <= 0) & (d2 <= 0)]
    mb = (d3 >= 0) & (d4 <= d3)
    res[mb] = b[mb]
    mc = (d6 >= 0) & (d5 <= d6)
    res[mc] = c[mc]
    bad = ~np.isfinite(res).all(axis=1)                                # degenerate triangles
    if bad.any():
        cand = np.stack([a[bad], b[bad], c[bad]], axis=1)
        k = np.linalg.norm(cand - p[bad][:, None], axis=2).argmin(axis=1)
        res[bad] = cand[np.arange(bad.sum()), k]
    return res


class MeshDistance:
    """Exact unsigned distance from points to a triangle mesh (numpy only).

    The mesh is subdivided to edges <= lmax (only to keep the triangles'
    bounding boxes small). Query points are grouped in cubic blocks of side
    ``block``; for each block, the candidates are the triangles whose bounding
    box overlaps the block grown by ``upper`` (any triangle within ``upper`` of a
    point of the block must), and every point is tested against every
    candidate. Points farther than ``upper`` from every triangle get inf."""

    def __init__(self, tris, lmax=6.0, block=4.0):
        t = subdivide(tris, lmax)
        self.t = t
        self.n = len(t)
        self.B = float(block)
        if self.n:
            self.tlo = t.min(axis=1)
            self.thi = t.max(axis=1)
            # triangles sorted by bbox x-min, for a fast first cut
            self.ox = np.argsort(self.tlo[:, 0])
            self.sx = self.tlo[self.ox, 0]
            self.wx = float((self.thi[:, 0] - self.tlo[:, 0]).max())

    def query(self, pts, upper=30.0, pair_chunk=2_000_000):
        """(distance, closest point) per point; inf / nan where > upper."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        dist = np.full(len(pts), np.inf)
        near = np.full((len(pts), 3), np.nan)
        if self.n == 0 or len(pts) == 0 or not np.isfinite(upper):
            if self.n and len(pts) and not np.isfinite(upper):
                upper = 1e4
            else:
                return dist, near
        key = np.floor(pts / self.B).astype(np.int64)
        ub, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind="stable")
        starts = np.searchsorted(inv[order], np.arange(len(ub) + 1))
        pend_p, pend_t = [], []
        npairs = 0

        def flush():
            if not pend_p:
                return
            pi = np.concatenate(pend_p)
            ti = np.concatenate(pend_t)
            # drop pairs whose triangle box is farther than upper from the point
            g = np.maximum(np.maximum(self.tlo[ti] - pts[pi], pts[pi] - self.thi[ti]), 0.0)
            keep = np.einsum("ij,ij->i", g, g) <= upper * upper
            pi, ti = pi[keep], ti[keep]
            if not len(pi):
                pend_p.clear()
                pend_t.clear()
                return
            q = closest_on_triangles(pts[pi], self.t[ti, 0], self.t[ti, 1], self.t[ti, 2])
            d = np.linalg.norm(q - pts[pi], axis=1)
            o = np.lexsort((d, pi))
            first = np.r_[True, pi[o][1:] != pi[o][:-1]]
            aa, dd, qq = pi[o][first], d[o][first], q[o][first]
            better = dd < dist[aa]
            dist[aa[better]] = dd[better]
            near[aa[better]] = qq[better]
            pend_p.clear()
            pend_t.clear()

        for k in range(len(ub)):
            lo = ub[k] * self.B - upper
            hi = (ub[k] + 1) * self.B + upper
            i0 = np.searchsorted(self.sx, lo[0] - self.wx)
            i1 = np.searchsorted(self.sx, hi[0], side="right")
            cand = self.ox[i0:i1]
            if not len(cand):
                continue
            m = np.all((self.thi[cand] >= lo) & (self.tlo[cand] <= hi), axis=1)
            cand = cand[m]
            if not len(cand):
                continue
            ip_all = order[starts[k]:starts[k + 1]]
            # a dense block (many points against a finely meshed surface) is split so
            # that no single batch holds more than about pair_chunk pairs
            step = max(1, pair_chunk // len(cand))
            for j in range(0, len(ip_all), step):
                ip = ip_all[j:j + step]
                pend_p.append(np.repeat(ip, len(cand)))
                pend_t.append(np.tile(cand, len(ip)))
                npairs += len(ip) * len(cand)
                if npairs > pair_chunk:
                    flush()
                    npairs = 0
        flush()
        far = dist > upper
        dist[far] = np.inf
        near[far] = np.nan
        return dist, near


_RAY = np.array([0.8726, 0.3519, 0.3386])
_RAY = _RAY / np.linalg.norm(_RAY)


def inside_closed(pts, tris, chunk=400_000):
    """Point-in-mesh by ray parity (a closed, consistently meshed solid).
    The ray direction is skewed so it does not run along mesh edges."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    t = np.asarray(tris, float)
    if len(pts) == 0 or len(t) == 0:
        return np.zeros(len(pts), bool)
    v0, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    h = np.cross(_RAY, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-12
    v0, e1, e2, h, a = v0[ok], e1[ok], e2[ok], h[ok], a[ok]
    f = 1.0 / a
    count = np.zeros(len(pts), int)
    step = max(1, chunk // max(len(v0), 1))
    for i in range(0, len(pts), step):
        p = pts[i:i + step]
        s = p[:, None, :] - v0[None]
        u = f[None] * np.einsum("pij,ij->pi", s, h)
        q = np.cross(s, e1[None])
        v = f[None] * np.einsum("j,pij->pi", _RAY, q)
        tt = f[None] * np.einsum("pij,ij->pi", q, e2)
        hit = (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (tt > 1e-9)
        count[i:i + step] = hit.sum(axis=1)
    return (count % 2) == 1


def rotate(tris, origin, axis, ang_rad):
    if not ang_rad:
        return tris
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(ang_rad) * K + (1 - math.cos(ang_rad)) * K @ K
    o = np.asarray(origin, float)
    return (np.asarray(tris) - o) @ R.T + o


def mirror_y(tris):
    t = np.asarray(tris) * np.array([1.0, -1.0, 1.0])
    return t[..., ::-1, :] if t.ndim == 3 else t


def bbox(t):
    v = np.asarray(t).reshape(-1, 3)
    return v.min(axis=0), v.max(axis=0)
