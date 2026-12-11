"""FDM mass model of a printed part (no CAD kernel needed).

m = rho * [A * t_wall + infill * (V - A * t_wall)],  t_wall = walls * LINE_W
(A: surface area, V: solid volume; top/bottom skins are approximated by
the same wall thickness all round). An estimate: real parts differ by
+/-15 % with slicer settings.
"""

import ast
from pathlib import Path

from . import params as P

LINE_W = 0.45               # mm, extrusion width used for the wall thickness


def density(material: str) -> float:
    key = material.split()[0].split("/")[0]
    return P.DENSITY.get(key, P.DENSITY["PETG"])


def mass_estimate(meta, volume, area):
    rho = density(meta["material"])
    if meta.get("made", "print") in ("cut", "machined"):     # sheet or machined part: solid
        return rho * volume / 1000.0, volume
    t = meta["walls"] * LINE_W
    v_shell = min(volume, area * t)
    v_ext = v_shell + meta["infill"] / 100.0 * max(volume - v_shell, 0.0)
    return rho * v_ext / 1000.0, v_ext


FLOW_MM3_S = 2.5            # effective extrusion rate of small, perimeter-heavy parts (estimate)
SETUP_H = 0.15              # heat-up, first layer, travel (estimate)


def print_hours(meta, volume, area):
    """Estimated print time (h) of ONE part and its class S (<1 h), M (1-4 h), L (>4 h)."""
    v_ext = mass_estimate(meta, volume, area)[1]
    h = v_ext / FLOW_MM3_S / 3600.0 + SETUP_H
    return h, ("S (<1 h)" if h < 1 else ("M (1-4 h)" if h < 4 else "L (>4 h)"))


def part_meta(name: str) -> dict:
    """META dict of a part module, read from its source without importing it
    (importing a part loads the CAD kernel)."""
    src = (Path(__file__).parent / "parts" / f"{name}.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "META":
            call = node.value
            return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    raise KeyError(name)
