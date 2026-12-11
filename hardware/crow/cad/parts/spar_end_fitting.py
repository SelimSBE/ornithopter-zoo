"""Spar-end fitting (r = SPAR_END_R, 70 % of the semi-span): a machined 7075-T6
block bonded over the last SPAR_END_FIT['spar_socket'] mm of the hand spar, with
three blind sockets for the 2.5 mm carbon quills of blades 6-8 ("feathers past
the bones"). Each socket points along its blade's quill (params.WING_FEATHERS:
root clip_r and socket_dx, tip at the simulated feather tip), SPAR_END_FIT
quill_drop (5 mm) below the spar axis, so that no socket cuts into the spar bore
(at the hand clips' 2 mm step quill 7's socket crossed under the spar end and
quill 6's started 2 mm behind the spar axis, both inside the spar). The blades twist by bending and twisting
their quills (no hinge, no spring); the incidence servo turns the whole fitting
with the spar (DESIGN.md 6.4, STRUCTURAL.md)."""

import math

from .. import geom as G
from .. import params as P
from ..util import cyl, prism

META = dict(name="spar_end_fitting", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Mirrored pair. Machined from 7075-T6 (CNC service; the STL is the machining model): "
                  "a printed PA-CF fitting missed the 30 h life (STRUCTURAL.md). Bond the spar (with its "
                  "4 x 2 plug) and the three quills with structural epoxy, quills fully home; mark 6-8.")
PRINT_ROT = (0, 0, 0)
F = P.SPAR_END_FIT


def _sockets():
    return [b for b in G.blades() if b["socket"]]


def _spar_dir():
    sw = math.radians(G.HAND_SWEEP_DEG)
    return -math.sin(sw), math.cos(sw)


def footprint():
    """Plan-view convex pieces (x, y) of the fitting: spar sleeve and the socket bosses."""
    from ._clip import _strip
    rs = P.SPAR_END_R
    x0, y0, _ = G.spar_point(rs - F["spar_socket"])
    ux, uy = _spar_dir()
    out = [_strip(x0, y0, ux, uy, 0.0, F["spar_socket"] / math.cos(math.radians(G.HAND_SWEEP_DEG)) + 1.5,
                  P.HAND_SPAR[0] + 2 * F["wall"] + 0.2)]
    for b in _sockets():
        (sx, sy), (dx, dy) = b["spar_pt"], b["dir"]
        out.append(_strip(sx, sy, dx, dy, -1.5, F["quill_socket"], b["quill_d"] + 2 * F["quill_wall"]))
    return out


def make():
    rs = P.SPAR_END_R
    z = P.HINGE_Z
    ro = P.HAND_SPAR[0] / 2 + 0.1 + F["wall"]
    x0, y0, _ = G.spar_point(rs - F["spar_socket"])
    x1, y1, _ = G.spar_point(rs)
    ux, uy = _spar_dir()
    p = cyl((x0, y0, z), (x1 + 1.5 * ux, y1 + 1.5 * uy, z), ro)
    zq = z - F["quill_drop"]
    pts = []
    for b in _sockets():
        (sx, sy), (dx, dy) = b["spar_pt"], b["dir"]
        rq = b["quill_d"] / 2 + 0.05 + F["quill_wall"]
        a = (sx - 1.5 * dx, sy - 1.5 * dy, zq)
        e = (sx + F["quill_socket"] * dx, sy + F["quill_socket"] * dy, zq)
        p = p + cyl(a, e, rq)
        pts += [(sx - 0.5 * dx, sy - 0.5 * dy), (sx + (F["quill_socket"] - 1.0) * dx, sy + (F["quill_socket"] - 1.0) * dy)]
    # web joining the bosses to the sleeve (wing plane)
    from ..util import bd  # noqa: F401
    hull = _hull(pts + [(x0 + 1.0 * ux, y0 + 1.0 * uy), (x1 - 0.5 * ux, y1 - 0.5 * uy)])
    p = p + prism(hull, zq - F["web"] / 2, zq + F["web"] / 2)
    p = p - cyl((x0 - 1.0 * ux, y0 - 1.0 * uy, z), (x1, y1, z), P.HAND_SPAR[0] / 2 + 0.1)          # spar bore (blind)
    for b in _sockets():
        (sx, sy), (dx, dy) = b["spar_pt"], b["dir"]
        p = p - cyl((sx, sy, zq), (sx + (F["quill_socket"] + 1.0) * dx, sy + (F["quill_socket"] + 1.0) * dy, zq),
                    b["quill_d"] / 2 + 0.05)                                                        # quill (blind)
    return p


def _hull(pts):
    pts = sorted(set((round(x, 4), round(y, 4)) for x, y in pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return lo[:-1] + hi[:-1]
