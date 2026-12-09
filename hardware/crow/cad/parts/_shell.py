"""Fuselage fairing shell: lofted ellipses (geom.BODY_STATIONS), SHELL_T
thick, cut into printable pieces."""

import math

import numpy as np

from .. import geom as G
from ..util import bd, box


def _ellipse_wire(x, zc, a, b, inset=0.0):
    a, b = max(a - inset, 0.4), max(b - inset, 0.4)
    pl = bd.Plane(origin=(x, 0, zc), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    return pl * bd.Wire.make_ellipse(a, b)


def _interp(x):
    st = np.array(G.BODY_STATIONS)
    return [float(np.interp(x, st[:, 0], st[:, i])) for i in (1, 2, 3)]


def solid(x0, x1, inset=0.0, n=9):
    xs = sorted(set([x0, x1] + [s[0] for s in G.BODY_STATIONS if x0 < s[0] < x1]))
    xs = np.unique(np.concatenate([xs, np.linspace(x0, x1, n)]))
    wires = [_ellipse_wire(x, *_interp(x), inset=inset) for x in xs]
    return bd.Solid.make_loft(wires, ruled=False)


def shell(x0, x1, closed_end=None):
    outer = solid(x0, x1)
    inner = solid(x0 - 1.0, x1 + 1.0, inset=G.SHELL_T)
    return outer - inner


def shoulder_cut():
    c = G.SHOULDER_CUT
    x0, x1 = c["x"]
    z0, z1 = c["z"]
    return (box(x0, x1, c["y_min"], 80.0, z0, z1) + box(x0, x1, -80.0, -c["y_min"], z0, z1))
