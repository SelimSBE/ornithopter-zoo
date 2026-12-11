"""Full crow assembly as triangle meshes (printed parts from their modules,
bought parts as simple stand-in bodies, films as flat polygons), posed at a
crank angle and tail setting (the wing is rigid: no fold). Used for the renders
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
from .util import box, cyl, cyl_x, cyl_y, mirror_y, prism  # noqa: E402


def tube_x(x0, x1, y, z, r_out, r_in):
    """Tube along x (a bored stand-in: a part on a shaft is drawn with its bore, so that
    the shaft does not read as an overlap; cad/fit.py)."""
    return cyl_x(x0, x1, y, z, r_out) - cyl_x(x0 - 1.0, x1 + 1.0, y, z, r_in)

COL = {"printed": "#d9d4c7", "printed_dark": "#8c8f99", "shell": "#f2f0ea", "steel": "#7d8590",
       "carbon": "#2b2b2b", "film": "#9fc4e8", "film_edge": "#3b6ea5", "elec": "#3d8c5a",
       "servo": "#3a4d7a", "battery": "#c9a227", "motor": "#b04a3a", "gear": "#e8e2d0"}
WING_PARTS = {"yoke", "spar_horn", "le_panel_arm", "le_panel_hand", "spar_splice", "spar_end_fitting",
              "blade_clip_arm", "blade_clip_hand"}
HAND_PARTS = {"le_panel_hand", "spar_end_fitting", "blade_clip_hand"}     # outboard of the splice (explode only)
TAIL_MOVING = {"tail_carriage", "tail_fan_slider", "tail_blade_root", "fin_root"}


# (linear, angular) tessellation tolerance (mm, rad). The renders use the default; the fit
# check (cad/fit.py) tightens it so that facet chords stay well under its margins.
TESS = (0.15, 0.4)


def tess(shape, tol=None):
    v, f = shape.tessellate(TESS[0] if tol is None else tol, TESS[1])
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
    """Triangles of a flat simple polygon (ear clipping). A fan from the centroid,
    used before, covered area outside a concave outline (the trimmed blade 1 film
    then reached into the body in the fit check and the figures)."""
    p = np.asarray(pts3, float)
    nrm = np.zeros(3)                                # plane normal (Newell)
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        nrm += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                         (a[0] - b[0]) * (a[1] + b[1])])
    k = int(np.argmax(np.abs(nrm)))
    u, v = [(1, 2), (2, 0), (0, 1)][k]
    q = p[:, [u, v]]
    if nrm[k] < 0:                                   # make the 2D outline counter-clockwise
        q = q * np.array([1.0, -1.0])
    idx = list(range(len(p)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 10 * len(p) ** 2:
        guard += 1
        m = len(idx)
        for j in range(m):
            i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % m]
            a, b, c = q[i0], q[i1], q[i2]
            if cross(a, b, c) <= 1e-12:              # reflex or degenerate corner
                continue
            ok = True
            for r in idx:
                if r in (i0, i1, i2):
                    continue
                s = q[r]
                if cross(a, b, s) >= 0 and cross(b, c, s) >= 0 and cross(c, a, s) >= 0:
                    ok = False
                    break
            if ok:
                tris.append([p[i0], p[i1], p[i2]])
                del idx[j]
                break
        else:                                         # no ear (numerical): drop a degenerate vertex
            del idx[0]
    if len(idx) == 3:
        tris.append([p[idx[0]], p[idx[1]], p[idx[2]]])
    return np.array(tris)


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


def pose_wing(tris, side, phi):
    """Flap the (rigid) wing about the hinge axis (// x)."""
    if phi:
        tris = rot_axis(tris, (0, side * P.HINGE_Y, P.HINGE_Z), (1, 0, 0), side * math.radians(phi))
    return tris


def pose_tail(tris, elevator):
    if elevator:
        tris = rot_axis(tris, (P.TAIL_PIVOT_X, 0, P.TAIL_PIVOT_Z), (0, 1, 0), -math.radians(elevator))
    return tris


def bought_bodies(theta_deg=None):
    """Stand-in solids for bought parts: (name, group, color, tris, kind), the crank
    pins at crank angle theta_deg (default: the glide / rest angle)."""
    c = P.gear_centres()
    hz = P.HINGE_Z
    out = []

    def add(name, shape, color, kind="body", alpha=1.0):
        out.append(dict(name=name, color=color, tris=tess(shape), kind=kind, alpha=alpha))

    my, mz = c["motor"]
    gx = P.GEARBOX_X
    add("motor", cyl_x(gx["motor"][0], gx["motor"][1] - 0.5, my, mz, 14.0), COL["motor"])
    add("motor pinion", cyl_x(12.0, 20.0, my, mz, P.Z_MOTOR * P.MOD1 / 2 + P.MOD1), COL["steel"])
    iy, iz = c["inter"]
    add("intermediate shaft (DD)", cyl_x(*P.INTER_SHAFT_X, iy, iz, 2.5), COL["steel"])
    for x0, x1 in ((gx["rear_plate"][1] + 0.3, gx["stage1"][0]), (gx["stage1"][1], gx["front_plate"][0] - 0.2)):
        add("clutch stack (e-clip, disc springs, DD washer, fibre washer)",
            tube_x(x0, x1, iy, iz, P.CLUTCH["r_out"], 0.5 * P.SHAFT_D), COL["steel"])
    add("stage-2 pinion", tube_x(25.0, 25.0 + P.FACE2, iy, iz, P.Z_PINION2 * P.MOD2 / 2 + P.MOD2, 0.5 * P.SHAFT_D),
        COL["steel"])
    from .parts.gear_output import crank_angle_at_rest
    th = math.radians(crank_angle_at_rest() if theta_deg is None else theta_deg)
    for k, sg in (("out_l", 1), ("out_r", -1)):
        y, z = c[k]
        ax = P.OUTPUT_AXLE_X if sg > 0 else P.OUTPUT_AXLE_X_R
        axle = cyl_x(*ax, y, z, 0.5 * P.OUTPUT_AXLE_D - 0.03)
        if sg > 0:                                   # flat facing the stage-1 gear (params)
            fl = P.OUTPUT_AXLE_FLAT_L
            uy, uz = iy - y, iz - z
            n = math.hypot(uy, uz)
            uy, uz = uy / n, uz / n
            vy, vz = -uz, uy
            pts = [(y + uy * a + vy * b, z + uz * a + vz * b)
                   for a, b in ((fl["c"], -7.0), (fl["c"] + 8.0, -7.0), (fl["c"] + 8.0, 7.0), (fl["c"], 7.0))]
            axle = axle - prism(pts, *fl["x"], plane="YZ")
        add("output axle (fixed)", axle, COL["steel"])
        py, pz = y + sg * P.CRANK_A * math.cos(th), z + P.CRANK_A * math.sin(th)
        x_end = gx["conrod"][1] if sg > 0 else gx["conrod_r"][1]      # overhung pins, staggered conrods
        add("crank pin", cyl_x(gx["stage2"][0], x_end, py, pz, 0.5 * P.LINK_PIN_D), COL["steel"])
    from .parts.gearbox_front_plate import lock_point
    ly, lz = lock_point()
    add("glide-lock pin", cyl_x(gx["front_plate"][0] - 6.0, gx["stage2"][0] + 0.0, ly, lz, 0.5 * P.LOCK_PIN_D),
        COL["steel"])
    xf = gx["front_plate"][0]
    for s in (1, -1):
        add("hinge stub (rear)", cyl_x(xf, xf + P.HINGE_STUB_LEN[0], s * P.HINGE_Y, hz, 2.5), COL["steel"])
        add("hinge stub (front)", cyl_x(G.FRONT_STUB_BOSS_X[1] - P.HINGE_STUB_LEN[1], G.FRONT_STUB_BOSS_X[1],
                                        s * P.HINGE_Y, hz, 2.5), COL["steel"])
    # F1 push-pull flap-spring cartridge between the two yoke horns (at phi = 0; calc/
    # flapspring.py cartridge_layout). The coil and its washers float on the centre line and
    # only move up and down with the pins: drawn at their LONGEST (the neutral, preloaded
    # length), the extent they never exceed. The left eye's steel tube and the right eye's
    # inner rod move with their pins (cad/fit.py). Collars and cross pins are not drawn.
    from ..calc import flapspring as FS
    lay = FS.cartridge_layout()
    xs = 0.5 * sum(P.FLAP_HORN_X)
    zs = hz - P.FLAP_HORN_R
    fs = P.FLAP_SPRING
    sw = lay["washer_face_mm"]
    wd, wt = P.FLAP_WASHER
    coil = (cyl_y(-sw + wt, sw - wt, xs, zs, 0.5 * (fs["coil_D"] + fs["wire_d"]))
            - cyl_y(-sw, sw, xs, zs, 0.5 * (fs["coil_D"] - fs["wire_d"])))
    for s in (1, -1):
        coil = coil + (cyl_y(s * sw - wt if s > 0 else -sw, s * sw if s > 0 else -sw + wt, xs, zs, 0.5 * wd)
                       - cyl_y(-sw - 1, sw + 1, xs, zs, 2.0))
    add("flap-spring coil", coil, COL["steel"])
    u0, u1 = lay["tube_u_mm"]
    to, ti = P.FLAP_ROD_TUBE
    yp = P.HINGE_Y
    add("flap-spring tube rod", cyl_y(yp - u1, yp - u0, xs, zs, 0.5 * to) - cyl_y(yp - u1 - 1, yp - u0 + 1, xs, zs, 0.5 * ti),
        COL["steel"])
    r0, r1 = lay["rod_u_mm"]
    add("flap-spring inner rod", cyl_y(-yp + r0, -yp + r1, xs, zs, 0.5 * P.FLAP_ROD_WIRE_D - 0.03), COL["steel"])
    add("keel tube", cyl_x(G.KEEL_X[0], G.KEEL_X[1], 0.0, G.KEEL_Z, G.KEEL_D[0] / 2), COL["carbon"])
    DECK_Z, FC_X = G.DECK_Z, G.FC_X
    bl, bw, bt = P.BATTERY_DIMS
    add("battery", box(P.BATTERY_X - bl / 2, P.BATTERY_X + bl / 2, -bw / 2, bw / 2, P.BATTERY_Z - bt / 2,
                       P.BATTERY_Z + bt / 2), COL["battery"])
    # lead exit at the front end: XT30 lead and its bend (kept free of every part)
    add("battery lead keep-out", box(P.BATTERY_X + bl / 2, P.BATTERY_X + bl / 2 + P.BATTERY_LEAD_KEEPOUT,
                                     -0.5 * bw + 4.0, 0.5 * bw - 4.0, P.BATTERY_Z - bt / 2 + 1.0, P.BATTERY_Z + bt / 2),
        COL["battery"])
    add("flight controller", box(FC_X - 13, FC_X + 13, -13, 13, DECK_Z + 3, DECK_Z + 8), COL["elec"])
    add("ESC", box(-98, -80, 2, 18, DECK_Z + 0.5, DECK_Z + 5), COL["elec"])
    add("BEC", box(-98, -84, -16, -4, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("receiver", box(-42, -30, -18, -6, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("airspeed sensor", box(-42, -30, 6, 18, DECK_Z + 0.5, DECK_Z + 4), COL["elec"])
    add("GPS", box(*G.GPS_BOX), COL["elec"])
    add("pitot probe", cyl_x(*G.PITOT["x"], 0.0, G.PITOT["z"], G.PITOT["r"]), COL["steel"])
    add("glide-lock servo", box(*G.GLIDE_SERVO_BOX), COL["servo"])
    # tail servos (the rudder and fan servos ride on the carriage: kind "tail")
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    add("elevator servo", box(tx + 18, tx + 40, 4.5, 16.0, tz - 1, tz + 21), COL["servo"])
    add("rudder servo", box(G.FAN_PIVOT_X, tx - 9, -5.5, 5.5, tz - 24, tz - 2.5), COL["servo"], kind="tail")
    add("fan servo", box(G.FAN_PIVOT_X + 6, G.FAN_PIVOT_X + 14, -8, 8, tz + 2, tz + 17), COL["servo"],
        kind="tail")
    # left wing bought parts (kind wing / hand), mirrored below
    wing = []
    wing.append(("arm spar", G.spar_cyl(-9.0, P.WRIST_R - 2.0, P.ARM_SPAR[0] / 2), COL["carbon"], "wing"))
    wing.append(("hand spar", G.spar_cyl(P.WRIST_R + 3.0, P.SPAR_END_R, P.HAND_SPAR[0] / 2),
                 COL["carbon"], "hand"))
    for b in G.blades():                       # the socketed quills of blades 6-8 (carbon rod)
        if b["socket"]:
            (qx, qy), (ux, uy) = b["spar_pt"], b["dir"]
            zq = P.HINGE_Z - b["quill_drop"]
            wing.append((f"quill {b['index'] + 1}", cyl((qx, qy, zq), (qx + ux * b["quill_len"], qy + uy * b["quill_len"],
                                                                      zq), 0.5 * b["quill_d"]), COL["carbon"], "hand"))
    from .parts.yoke import SERVO, SERVO_SHAFT
    sx, sz = SERVO_SHAFT
    hy = P.HINGE_Y
    wing.append(("incidence servo", box(sx - 6.0, sx - 6.0 + SERVO[0], hy + 9.5 - SERVO[2], hy + 9.5,
                                        sz - SERVO[1] / 2, sz + SERVO[1] / 2), COL["servo"], "wing"))
    for name, shape, col, kind in wing:
        t = tess(shape)
        tr = t * np.array([1, -1, 1])
        out.append(dict(name=name, color=col, tris=t, kind=kind, alpha=1.0))
        out.append(dict(name=name, color=col, tris=tr, kind=kind, alpha=1.0))
    return out


def films(tail_fan=1.0):
    """Blade films (left + right wing), tail blades and fin, as flat polygons."""
    out = []
    z = P.HINGE_Z - 1.2
    for b in G.blades():
        pts = [(x, y, G.film_z(b)) for x, y in G.blade_outline(b)]
        t = polygon_tris(pts)
        kind = "hand" if b["hand"] else "wing"
        for s in (1, -1):
            out.append(dict(name=f"blade {b['index']}", color=COL["film"], tris=t * np.array([1, s, 1]),
                            kind=kind, alpha=0.55, edge=True))
    pts = [(x, y, z + 0.6) for x, y in G.covert_outline()]       # covert over the blade roots
    t = polygon_tris(pts)
    for s in (1, -1):
        out.append(dict(name="covert", color=COL["film"], tris=t * np.array([1, s, 1]),
                        kind="wing", alpha=0.55, edge=True))
    tz = P.TAIL_PIVOT_Z
    for tb in G.tail_blades(tail_fan):
        k = tb["k"]
        zk = tz + 3.0 + 0.5 * (2.5 - abs(k - 2.5))        # central pair on top (as the drawn tail)
        pts = [(x, y, zk) for x, y in tb["outline"]]
        out.append(dict(name=f"tail blade {k}", color=COL["film"], tris=polygon_tris(pts), kind="tail",
                        alpha=0.6, edge=True))
    (xr, cr), (xt, ct) = G.FIN_ROOT, G.FIN_TIP
    z0, z1 = G.FIN_Z
    pts = [(xr, 0.0, z0), (xt, 0.0, z1), (xt - ct, 0.0, z1), (xr - cr, 0.0, z0)]
    out.append(dict(name="fin", color=COL["film"], tris=polygon_tris(pts), kind="tail", alpha=0.6, edge=True))
    return out


SHELL_ALPHA = 0.18          # shell opacity in the renders (figures.py sets 1.0 for the opaque views)


def assemble(theta_deg=None, elevator=0.0, tail_fan=1.0, with_shell=True):
    """All items posed. theta_deg: crank angle (default: the glide/rest
    angle, phi = 0). The wing is rigid (no fold)."""
    from ..calc import linkage
    if theta_deg is None:
        theta_deg = linkage.crank_angle_level(descending=True)
    phi = math.degrees(float(linkage.solve(np.array([math.radians(theta_deg)]))[0][0]))
    items = []
    for name in PART_MODULES:
        if not with_shell and name.startswith("shell"):
            continue
        tris_list, meta = _part_tris(name)
        if name in ("gear_output", "conrod"):   # parts posed by the crank: rebuild at theta
            import importlib
            mod = importlib.import_module(f"hardware.crow.cad.parts.{name}")
            s = mod.make(theta_deg)
            right = mod.make_right(theta_deg) if hasattr(mod, "make_right") else mirror_y(s)
            tris_list = [tess(s), tess(right)]
        color = COL["shell"] if name.startswith("shell") else (
            COL["gear"] if name.startswith("gear") else COL["printed"])
        alpha = SHELL_ALPHA if name.startswith("shell") else 1.0
        for t in tris_list:
            kind = "body"
            if name in WING_PARTS:
                kind = "hand" if name in HAND_PARTS else "wing"
            elif name in TAIL_MOVING:
                kind = "tail"
            items.append(dict(name=name, color=color, tris=t, kind=kind, alpha=alpha))
    items += bought_bodies(theta_deg)
    items += films(tail_fan)
    # pose
    for it in items:
        t = it["tris"]
        if len(t) == 0:
            continue
        if it["kind"] in ("wing", "hand"):
            s = _side(t)
            # the yoke-side parts flap; incidence servo too
            it["tris"] = pose_wing(t, s, phi)
        elif it["kind"] == "tail":
            it["tris"] = pose_tail(t, elevator)
    return items, {"phi_deg": phi, "theta_deg": theta_deg}


EXPLODE = {
    "gearbox_rear_plate": (-40, 0, 0), "motor": (-80, 0, 0), "motor pinion": (-30, 0, 0),
    "gear_stage1": (-15, 0, 0), "gearbox_front_plate": (0, 0, 0), "gear_output": (25, 0, -20),
    "conrod": (45, 0, -10), "intermediate shaft": (-10, 0, 0), "stage-2 pinion": (20, 0, 0),
    "shoulder_front_frame": (60, 0, 0), "shell_nose": (140, 0, 0), "shell_mid_upper": (0, 0, 120),
    "shell_mid_lower": (0, 0, -140), "shell_tail_upper": (-60, 0, 80), "shell_tail_lower": (-60, 0, -130),
    "avionics_deck": (0, 0, -80),
    "battery": (0, 0, -120), "battery lead keep-out": (0, 0, -120), "flight controller": (0, 0, -55),
    "tail_node": (-40, 0, 0),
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
