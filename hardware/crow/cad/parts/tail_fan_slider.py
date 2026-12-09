"""Tail fan slider (cam plate): slides fore-aft on the carriage rails,
pushed by the fan servo. Six slots, one per blade root follower pin: slot
k is the path of that pin, so the six blades stay evenly spread at every
slider position from tail_fan = FAN_MIN (slider aft) to FAN_MAX (fore)."""

import math

import numpy as np

from .. import geom as G
from .. import params as P
from ..util import bd, box, prism

META = dict(name="tail_fan_slider", material="PETG", layer=0.12, walls=3, infill=60,
            supports="none", qty=1, mirrored=False, time_class="S",
            notes="Print flat. Smooth the slots with a 1.2 mm drill.")
PRINT_ROT = (0, 0, 0)
Z = (P.TAIL_PIVOT_Z + 13.0, P.TAIL_PIVOT_Z + 15.0)   # above the stack of 6 roots


def slot_path(k: int, n: int = 25, fan_at_rest: float = 1.0):
    """Pin path of blade k in the slider frame (slider drawn at fan = 1)."""
    fx = G.FAN_PIVOT_X
    r = G.FAN_PIN_R
    pts = []
    for f in np.linspace(P.FAN_MIN, P.FAN_MAX, n):
        a = math.radians(G.tail_blade_angles(f)[k])
        s = G.SLIDER_TRAVEL * (f - fan_at_rest) / (P.FAN_MAX - P.FAN_MIN)   # slider +x when fanned
        # pin is aft of the pivot: (fx - r cos a, r sin a); in slider frame subtract s
        pts.append((fx - r * math.cos(a) - s, r * math.sin(a)))
    return pts


def make():
    fx = G.FAN_PIVOT_X
    z0, z1 = Z
    plate = box(fx - 32.0, fx - 6.0, -10.0, 10.0, z0, z1)
    for k in range(P.TAIL_FEATHERS):
        path = slot_path(k)
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
            seg = bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * bd.Box(
                math.hypot(x1 - x0, y1 - y0) + 1.2, 1.2, z1 - z0 + 2)
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            seg = seg.rotate(bd.Axis(((x0 + x1) / 2, (y0 + y1) / 2, 0), (0, 0, 1)), ang)
            plate = plate - seg
    # servo pushrod tab
    plate = plate + box(fx - 8.0, fx - 4.0, -2.0, 2.0, z0, z1 + 6.0)
    plate = plate - box(fx - 7.0, fx - 5.0, -3.0, 3.0, z1 + 3.0, z1 + 4.6)
    return plate
