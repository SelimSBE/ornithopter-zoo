"""Full crow assembly as triangle meshes (printed parts from their modules,
bought parts as simple stand-in bodies, films as flat polygons), posed at a
crank angle, wrist fold and tail setting. Used for the renders
(hardware/crow/calc/figures.py) and the assembly STL.

Every item: dict(name, group, color, alpha, tris (n, 3, 3) mm, explode (dx, dy, dz)).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import geom as G
from . import params as P
from ._kernel import load

bd = load()
from .parts import PART_MODULES  # noqa: E402
from .util import box, cyl, cyl_x, mirror_y  # noqa: E402

COL = {"printed": "#d9d4c7", "printed_dark": "#8c8f99", "shell": "#f2f0ea", "steel": "#7d8590",
       "carbon": "#2b2b2b", "film": "#9fc4e8", "film_edge": "#3b6ea5", "elec": "#3d8c5a",
       "servo": "#3a4d7a", "battery": "#c9a227", "motor": "#b04a3a", "gear": "#e8e2d0"}
WING_PARTS = {"yoke", "spar_horn", "le_panel_arm", "le_panel_hand", "wrist_arm", "wrist_hand",
              "blade_clip_arm", "blade_clip_hand"}
HAND_PARTS = {"le_panel_hand", "wrist_hand", "blade_clip_hand"}
TAIL_MOVING = {"tail_carriage", "tail_fan_slider", "tail_blade_root", "fin_root"}


def tess(shape, tol=0.15):
    v, f = shape.tessellate(tol, 0.4)
    V = np.array([[p.X, p.Y, p.Z] for p in v])
    return V[np.array(f, dtype=int)] if len(f) else np.zeros((0, 3, 3))


@lru_cache(maxsize=None)
def _part_tris(name):
    import importlib
    mod = importlib.import_module(f"hardware.crow.cad.parts.{name}")
    shape = mod.make()
    insts = [f(shape) for f in mod.placements()] if hasattr(mod, "placements") else (
        [shape, mirror_y(shape)] if mod.META.get("mirrored") else [shape] * 1)
    return [tess(s) for s in insts], mod.META


def polygon_tris(pts3):
    p = np.asarray(pts3, float)
    c = p.mean(axis=0)
    return np.array([[c, p[i], p[(i + 1) % len(p)]] for i in range(len(p))])


# --- rigid transforms on triangle arrays ----------------------------------------------
def rot_axis(tris, origin, axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    o = np.asarray(origin, float)
    return (tris - o) @ R.T + o


def _side(tris):
    """+1 if the item is on the left wing (y > 0)."""
    return 1 if tris[..., 1].mean() > 0 else -1


def pose_wing(tris, side, phi, fold, hand):
    """Fold the hand about the wrist pivot (normal to the wing plane), then
    flap about the hinge axis (// x)."""
    if hand and fold:
        piv = (G.WRIST_X, side * G.WRIST_Y, P.HINGE_Z)
        tris = rot_axis(tris, piv, (0, 0, 1), side * math.radians(fold))
    if phi:
        tris = rot_axis(tris, (0, side * P.HINGE_Y, P.HINGE_Z), (1, 0, 0), side * math.radians(phi))
    return tris


def pose_tail(tris, elevator):
    if elevator:
        tris = rot_axis(tris, (P.TAIL_PIVOT_X, 0, P.TAIL_PIVOT_Z), (0, 1, 0), -math.radians(elevator))
    return tris


def bought_bodies():
    """Stand-in solids for bought parts: (name, group, color, tris, kind)."""
    c = P.gear_centres()
    hz = P.HINGE_Z
    out = []

    def add(name, shape, color, kind="body", alpha=1.0):
        out.append(dict(name=name, color=color, tris=tess(shape, 0.3), kind=kind, alpha=alpha))

    my, mz = c["motor"]
    add("motor", cyl_x(-20.0, 6.0, my, mz, 14.0), COL["motor"])
    add("motor pinion", cyl_x(12.0, 20.0, my, mz, P.Z_MOTOR * P.MOD1 / 2 + P.MOD1), COL["steel"])
    iy, iz = c["inter"]
    add("intermediate shaft", cyl_x(9.0, 40.0, iy, iz, 2.5), COL["steel"])
    add("stage-2 pinion", cyl_x(25.0, 25.0 + P.FACE2, iy, iz, P.Z_PINION2 * P.MOD2 / 2 + P.MOD2), COL["steel"])
    for k in ("out_l", "out_r"):
        add("output axle", cyl_x(21.0, 40.0, *c[k], 2.5), COL["steel"])
    for s in (1, -1):
        add("hinge stub", cyl_x(20.0, 36.0, s * P.HINGE_Y, hz, 2.5), COL["steel"])
        add("hinge stub", cyl_x(92.0, 106.0, s * P.HINGE_Y, hz, 2.5), COL["steel"])
    add("keel tube", cyl_x(G.KEEL_X[0], G.KEEL_X[1], 0.0, G.KEEL_Z, G.KEEL_D[0] / 2), COL["carbon"])
    DECK_Z, FC_X = G.DECK_Z, G.FC_X
    add("battery", box(P.BATTERY_X - 27, P.BATTERY_X + 27, -15, 15, P.BATTERY_Z - 6.5, P.BATTERY_Z + 6.5),
        COL["battery"])
    add("flight controller", box(FC_X - 13, FC_X + 13, -13, 13, DECK_Z + 3, DECK_Z + 8), COL["elec"])
    add("ESC", box(-98, -80, 2, 18, DECK_Z + 0.5, DECK_Z + 5), COL["elec"])
    add("BEC", box(-98, -84, -16, -4, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("receiver", box(-42, -30, -18, -6, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("airspeed sensor", box(-42, -30, 6, 18, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("GPS", box(-68, -52, -8, 8, 33, 38), COL["elec"])
    add("pitot probe", cyl_x(120.0, 236.0, 0.0, 18.0, 1.0), COL["steel"])
    add("glide-lock servo", box(24, 36, -6, 6, -56, -42), COL["servo"])
    # tail servos (the rudder and fan servos ride on the carriage: kind "tail")
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    add("elevator servo", box(tx + 18, tx + 40, 4.5, 16.0, tz - 1, tz + 21), COL["servo"])
    add("rudder servo", box(G.FAN_PIVOT_X, tx - 9, -5.5, 5.5, tz - 24, tz - 2.5), COL["servo"], kind="tail")
    add("fan servo", box(G.FAN_PIVOT_X + 6, G.FAN_PIVOT_X + 14, -8, 8, tz + 2, tz + 17), COL["servo"],
        kind="tail")
    # left wing bought parts (kind wing / hand), mirrored below
    wing = []
    wing.append(("arm spar", G.spar_cyl(-9.0, P.WRIST_R - 4.0, P.ARM_SPAR[0] / 2), COL["carbon"], "wing"))
    wing.append(("hand spar", G.spar_cyl(P.WRIST_R + 4.5, P.SEMI_SPAN - 2.0, P.HAND_SPAR[0] / 2),
                 COL["carbon"], "hand"))
    from .parts.yoke import SERVO, SERVO_SHAFT
    sx, sz = SERVO_SHAFT
    hy = P.HINGE_Y
    wing.append(("incidence servo", box(sx - 6.0, sx - 6.0 + SERVO[0], hy + 9.5 - SERVO[2], hy + 9.5,
                                        sz - SERVO[1] / 2, sz + SERVO[1] / 2), COL["servo"], "wing"))
    for name, shape, col, kind in wing:
        t = tess(shape, 0.3)
        out.append(dict(name=name, color=col, tris=t, kind=kind, alpha=1.0))
        out.append(dict(name=name, color=col, tris=t * np.array([1, -1, 1]), kind=kind, alpha=1.0))
    return out


def films(fold=0.0, tail_fan=1.0):
    """Blade films (left + right wing), tail blades and fin, as flat polygons."""
    out = []
    z = P.HINGE_Z - 1.2
    for b in G.blades():
        pts = [(x, y, z - 0.4 * b["index"]) for x, y in G.blade_outline(b)]
        t = polygon_tris(pts)
        kind = "hand" if b["hand"] else "wing"
        for s in (1, -1):
            out.append(dict(name=f"blade {b['index']}", color=COL["film"], tris=t * np.array([1, s, 1]),
                            kind=kind, alpha=0.55, edge=True))
    fx, tz = G.FAN_PIVOT_X, P.TAIL_PIVOT_Z
    L, W = P.TAIL_LEN, P.TAIL_BLADE_W
    for k, a in enumerate(G.tail_blade_angles(tail_fan)):
        a = math.radians(a)
        u = np.array([-math.cos(a), math.sin(a)])          # along the blade (aft)
        v = np.array([u[1], -u[0]])                         # across
        loc = [(0.0, -0.18 * W), (0.25 * L, -0.5 * W), (0.92 * L, -0.45 * W), (L, 0.0),
               (0.92 * L, 0.45 * W), (0.25 * L, 0.5 * W), (0.0, 0.18 * W)]
        pts = [(fx + p * u[0] + q * v[0], p * u[1] + q * v[1], tz + 3.0 + 0.5 * k) for p, q in loc]
        out.append(dict(name=f"tail blade {k}", color=COL["film"], tris=polygon_tris(pts), kind="tail",
                        alpha=0.6, edge=True))
    (xr, cr), (xt, ct) = G.FIN_ROOT, G.FIN_TIP
    z0, z1 = G.FIN_Z
    pts = [(xr, 0.0, z0), (xt, 0.0, z1), (xt - ct, 0.0, z1), (xr - cr, 0.0, z0)]
    out.append(dict(name="fin", color=COL["film"], tris=polygon_tris(pts), kind="tail", alpha=0.6, edge=True))
    return out


def assemble(theta_deg=None, fold=None, elevator=0.0, tail_fan=1.0, with_shell=True):
    """All items posed. theta_deg: crank angle (default: the glide/rest
    angle, phi = 0); fold: wrist fold (default from the crank via the
    eccentric: 15 + 15 cos(ph))."""
    from ..calc import linkage
    th0 = linkage.summary()["phase_theta0_deg"]
    if theta_deg is None:
        theta_deg = linkage.crank_angle_level(descending=True)
    phi = math.degrees(float(linkage.solve(np.array([math.radians(theta_deg)]))[0][0]))
    if fold is None:
        ph = math.radians(theta_deg - th0)
        fold = 0.5 * P.FOLD_STROKE_DEG * (1 + math.cos(ph))
    items = []
    for name in PART_MODULES:
        if not with_shell and name.startswith("shell"):
            continue
        tris_list, meta = _part_tris(name)
        if name in ("gear_output", "conrod"):          # parts posed by the crank: rebuild at theta
            import importlib
            mod = importlib.import_module(f"hardware.crow.cad.parts.{name}")
            s = mod.make(theta_deg)
            tris_list = [tess(s), tess(mirror_y(s))]
        color = COL["shell"] if name.startswith("shell") else (
            COL["gear"] if name.startswith("gear") else COL["printed"])
        alpha = 0.18 if name.startswith("shell") else 1.0
        for t in tris_list:
            kind = "body"
            if name in WING_PARTS:
                kind = "hand" if name in HAND_PARTS else "wing"
            elif name in TAIL_MOVING:
                kind = "tail"
            items.append(dict(name=name, color=color, tris=t, kind=kind, alpha=alpha))
    items += bought_bodies()
    items += films(fold, tail_fan)
    # pose
    for it in items:
        t = it["tris"]
        if len(t) == 0:
            continue
        if it["kind"] in ("wing", "hand"):
            s = _side(t)
            # the yoke-side parts flap; incidence servo too
            it["tris"] = pose_wing(t, s, phi, fold, it["kind"] == "hand")
        elif it["kind"] == "tail":
            it["tris"] = pose_tail(t, elevator)
    return items, {"phi_deg": phi, "fold_deg": fold, "theta_deg": theta_deg}


EXPLODE = {
    "gearbox_rear_plate": (-40, 0, 0), "motor": (-80, 0, 0), "motor pinion": (-30, 0, 0),
    "gear_stage1": (-15, 0, 0), "gearbox_front_plate": (0, 0, 0), "gear_output": (25, 0, -20),
    "conrod": (45, 0, -10), "intermediate shaft": (-10, 0, 0), "stage-2 pinion": (20, 0, 0),
    "shoulder_front_frame": (60, 0, 0), "shell_nose": (140, 0, 0), "shell_mid_upper": (0, 0, 120),
    "shell_mid_lower": (0, 0, -140), "shell_tail_cone": (-60, 0, 60), "avionics_deck": (0, 0, -80),
    "battery": (0, 0, -120), "flight controller": (0, 0, -55), "tail_node": (-40, 0, 0),
}


def explode(items):
    for it in items:
        d = np.array(EXPLODE.get(it["name"], (0, 0, 0)), float)
        if it["kind"] in ("wing", "hand"):
            s = _side(it["tris"])
            d = d + np.array([0, 70 * s, 0])
            if it["kind"] == "hand":
                d = d + np.array([0, 50 * s, 0])
        if it["kind"] == "tail" or it["name"] in ("elevator servo",):
            d = d + np.array([-90, 0, 0])
        it["tris"] = it["tris"] + d
    return items


def export_stl(path, **kw):
    items, _ = assemble(**kw)
    T = np.concatenate([it["tris"] for it in items if len(it["tris"])])
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    with open(path, "wb") as f:
        f.write(b"crow full assembly (printed + stand-ins)".ljust(80, b" "))
        f.write(np.uint32(len(T)).tobytes())
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n
        rec["v"] = T
        f.write(rec.tobytes())
    return len(T)
