"""Derived geometry shared by the CAD parts, the assembly and the
calculations (pure Python; no CAD kernel). Body frame, mm, left wing."""

from __future__ import annotations

import math

from . import params as P

# --- shoulder -------------------------------------------------------------------
HINGE = (P.HINGE_X, P.HINGE_Y, P.HINGE_Z)          # a point of the left flap axis (axis // x)
SPAR_ROOT_X = P.HINGE_X + (P.SIM_AXIS_FRAC - P.SPAR_FRAC) * P.ROOT_CHORD   # 74 mm
LEVER_X = P.GEARBOX_X["lever"]                      # rear clevis cheek (35.5, 39.5)
LEVER_FRONT_X = P.GEARBOX_X["lever_front"]          # front clevis cheek (45.5, 49.5)
YOKE_X = (LEVER_X[0], 98.0)                         # rear bearing in the rear cheek, front bearing 94..98
FRONT_FRAME_X = (99.0, 101.0)                       # 2 mm carbon plate, 1 mm clear of the yoke
STUB_D = 5.0
_yb = P.BRG_DIMS[P.YOKE_BRG]
YOKE_BEARING = (_yb[1], _yb[2])                     # F695ZZ: OD 13, width 4
YOKE_BRG_X = (LEVER_X[0] + 0.5 * _yb[2] + 0.0, YOKE_X[1] - 0.5 * _yb[2])   # bearing centres (37.5, 96)
REAR_STUB_BOSS_X = (P.GEARBOX_X["front_plate"][1], LEVER_X[0] - 1.0)       # PA-CF boss 24 .. 34.5
FRONT_STUB_BOSS_X = (FRONT_FRAME_X[1], FRONT_FRAME_X[1] + 7.0)            # PA-CF boss 101 .. 108
_sb = P.BRG_DIMS[P.SPAR_BRG]
SPAR_BEARING = (_sb[1], _sb[2])                     # spar-root bearing OD, width (6800ZZ: 19, 5)
SPAR_BEARING_Y = (P.HINGE_Y + 5.0, P.HINGE_Y + 5.0 + P.SPAR_BRG_SPACING)   # inner faces of the pitch bearings
SPAR_BRG_R = (SPAR_BEARING_Y[0] - P.HINGE_Y + 0.5 * _sb[2],
              SPAR_BEARING_Y[1] - P.HINGE_Y + 0.5 * _sb[2])               # centres, r from the hinge (7, 27)
SPAR_HOUSING_R = (-8.0, SPAR_BEARING_Y[1] - P.HINGE_Y + _sb[2] + 2.0)     # housing along the spar (-8, 31)
YOKE_Y = (P.HINGE_Y - 8.0, P.HINGE_Y + SPAR_HOUSING_R[1])
PANEL_Y0 = P.HINGE_Y + SPAR_HOUSING_R[1] + 2.0      # leading panel starts outboard of the yoke
YOKE_BEAM_OD = 16.0                                 # yoke beam around the flap axis (7075)
YOKE_BORE_D = 13.0                                  # lightening bore between the bearings (7075; was 8)
SPAR_HOUSING_WALL = 1.2                             # around the spar-root bearings (7075; was 2.5)
YOKE_SHELL = 1.0                                    # servo-cradle walls (7075; was 1.5)
YOKE_CHEEK_R = 7.0                                  # clevis cheek half-depth (7075; was 9 in PA-CF)
KEEL_Z = 38.0                                       # keel tube centre (y = 0)
KEEL_D = (8.0, 6.0)
KEEL_X = (-80.0, 104.0)
SPAR_HORN = 18.0                                    # spar pitch horn length (down, -z)
SERVO_HORN = 6.0                                    # incidence servo horn: 3:1 reduction
# Spar horn and the yoke's spar-housing cage between the two pitch bearings (cad/fit.py round 2):
# the ring (spar + 2.5 mm) turns in a bore 1.1 mm larger, the arm and the M2 clamp screw
# (across the arm, SPAR_HORN_SCREW_Z below the axis) swing through the cage's bottom window
# (+/- SPAR_CAGE_WINDOW_DEG about straight down) over the +/- 20 deg incidence range.
SPAR_HORN_RING_R = 0.5 * P.ARM_SPAR[0] + 2.5         # 7.5
SPAR_HORN_SCREW_Z = 12.0
SPAR_CAGE_BORE_R = SPAR_HORN_RING_R + 1.1            # 8.6: wall 2.1 mm to the housing's 10.7
SPAR_CAGE_WINDOW_DEG = 62.0                          # chord 15.2 mm at the bore: the ring goes in from below


def spar_cage_y():
    """(y0, y1) of the cage: between the 1 mm bearing shoulders inboard of each pitch bearing."""
    return SPAR_BEARING_Y[0] + SPAR_BEARING[1] + 1.0, SPAR_BEARING_Y[1] - 1.0


def _arm_spar_x(r: float) -> float:
    return P.HINGE_X + (P.SIM_AXIS_FRAC - P.SPAR_FRAC) * P.chord_at(r)


WRIST_X = _arm_spar_x(P.WRIST_R)                     # spar bend (splice vertex), x


def _hand_sweep_deg() -> float:
    """Sweep of the hand spar (deg, + = tip back): from the bend (splice vertex) towards
    the point SPAR_FRAC x chord behind the simulated crow's drawn leading edge at the tip."""
    x_tip = P.HINGE_X + P.vis_le_x(P.SEMI_SPAN) - P.SPAR_FRAC * P.TIP_CHORD
    return math.degrees(math.atan2(WRIST_X - x_tip, P.SEMI_SPAN - P.WRIST_R))


HAND_SWEEP_DEG = _hand_sweep_deg()        # ~12 deg: the hand is swept back (fixed bend at the splice)


def spar_x(r: float) -> float:
    """x of the leading-edge spar (pitch axis) at r mm (spanwise) from the hinge:
    the arm spar (straight, root -> bend), then the hand spar swept back
    HAND_SWEEP_DEG from the bend (the splice vertex at WRIST_R; extrapolated past the
    spar end at SPAR_END_R for the leading-edge outline)."""
    if r <= P.WRIST_R:
        return _arm_spar_x(r)
    return WRIST_X - (r - P.WRIST_R) * math.tan(math.radians(HAND_SWEEP_DEG))


def le_x(r: float) -> float:
    """Leading edge (the panel nose) at r: the simulated crow's drawn leading edge."""
    return P.HINGE_X + P.vis_le_x(r)


def te_x(r: float) -> float:
    return le_x(r) - P.chord_at(r)


def y_of(r: float) -> float:
    return P.HINGE_Y + r


WRIST_Y = y_of(P.WRIST_R)                            # spar bend (splice vertex), y
SPAR_END_Y = y_of(P.SPAR_END_R)
TIP_Y = y_of(P.SEMI_SPAN)


def panel_depth(r: float) -> float:
    """Leading-panel depth (mm, along the chord) at r: the 16 % -> 11 % -> 8 %
    schedule, but always reaching 7 mm behind the spar (the drawn leading edge
    runs well ahead of the spar at the wrist bulge)."""
    u = r / P.SEMI_SPAN
    w = P.WRIST_FRAC
    if u <= w:
        frac = P.PANEL_FRAC_ROOT + (P.PANEL_FRAC_WRIST - P.PANEL_FRAC_ROOT) * u / w
    else:
        frac = P.PANEL_FRAC_WRIST + (P.PANEL_FRAC_TIP - P.PANEL_FRAC_WRIST) * (u - w) / (1 - w)
    c = P.chord_at(r)
    return max(frac * c, le_x(r) - spar_x(r) + 7.0)


def splice_od(r: float) -> float:
    """Outside diameter of the spar splice at r (0 where there is none)."""
    s = P.SPLICE
    if P.WRIST_R - s["arm_socket"] <= r <= P.WRIST_R:
        return P.ARM_SPAR[0] + 2 * (s["arm_wall"] + s["bond"])
    if P.WRIST_R < r <= P.WRIST_R + s["hand_socket"]:
        return P.HAND_SPAR[0] + 2 * (s["hand_wall"] + s["bond"])
    return 0.0


def panel_thickness(r: float) -> float:
    """Leading-panel thickness at the spar: tube + 3 mm, and room for the splice sleeve
    (+ 2.4 mm) where the panel runs over it (blended over 12 mm either side)."""
    od = P.ARM_SPAR[0] if r <= P.WRIST_R else P.HAND_SPAR[0]
    s = P.SPLICE
    a, b = P.WRIST_R - s["arm_socket"], P.WRIST_R + s["hand_socket"]
    t_spl = P.ARM_SPAR[0] + 2 * (s["arm_wall"] + s["bond"]) + 2.4
    if a <= r <= b:
        return max(od + 3.0, t_spl)
    d = (a - r) if r < a else (r - b)
    if d < 12.0:
        return max(od + 3.0, od + 3.0 + (t_spl - od - 3.0) * (1 - d / 12.0))
    return od + 3.0


# --- blades: one per row of params.WING_FEATHERS (the simulated crow's feathers) ------------
CLIP_FILM_START = 12.0          # film starts this far from the spar axis along the quill (clip blades)
CLIP_TAIL = 22.0                # clip tail (quill socket) length along the quill
SOCKET_FILM_START = P.SPAR_END_FIT["quill_socket"] + 3.0   # socketed blades: film starts past the socket


def _sstep(a, b, t):
    import numpy as np
    x = np.clip((np.asarray(t, float) - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def vane_width(t, width, notch=0.0, point=0.35, quill=0.22):
    """Vane width along the feather (t = 0 root .. 1 tip): the profile of
    ornizoo/visuals.py _vane (quill, broadening, emargination, rounded/pointed tip)."""
    import numpy as np
    t = np.asarray(t, float)
    w = width * (quill + (1 - quill) * _sstep(0.0, 0.28, t))
    w = w * (1 - notch * _sstep(0.30, 0.58, t))
    end = np.clip((t - 0.70) / 0.30, 0, 1)
    w = w * (np.sqrt(np.clip(1 - end ** 2, 0, 1)) * (1 - point) + (1 - end) * point)
    return np.maximum(w, 0.02 * width)


def blades() -> list[dict]:
    """Feather blades of the left wing, root to tip. Each: mount ("clip": on the spar at
    clip_r; "socket": quill bonded in the spar-end fitting, its root point at clip_r,
    socket_dx ahead of the spar axis), the quill from that root point to the simulated tip,
    mounting angle (deg in the wing plane, measured from straight aft, + = tip outboard),
    film start (root) and tip points, length (film), the simulator strip it sits in
    (r0, r1, rc, chord, gain) for the loads."""
    edges = P.strip_edges()
    out = []
    for j, f in enumerate(P.WING_FEATHERS):
        r0, r1 = edges[j], edges[j + 1]
        rc = 0.5 * (r0 + r1)
        hand = f["group"] == "hand"
        socket = f.get("mount", "clip") == "socket"
        sx, sy = spar_x(f["clip_r"]) + f.get("socket_dx", 0.0), y_of(f["clip_r"])
        tx, ty = P.HINGE_X + f["tip_x"], y_of(f["tip_r"])
        dx, dy = tx - sx, ty - sy
        L_spar = math.hypot(dx, dy)
        ux, uy = dx / L_spar, dy / L_spar
        angle = math.degrees(math.atan2(uy, -ux))          # 0 = straight aft, + = tip outboard
        start = SOCKET_FILM_START if socket else CLIP_FILM_START
        root = (sx + start * ux, sy + start * uy)
        vroot = (P.HINGE_X + P.vis_le_x(f["r_root"]) - 0.005 * P.chord_at(f["r_root"]), y_of(f["r_root"]))
        Lv = math.hypot(tx - vroot[0], ty - vroot[1])
        t0 = ((root[0] - vroot[0]) * (tx - vroot[0]) + (root[1] - vroot[1]) * (ty - vroot[1])) / Lv ** 2
        length = L_spar - start
        # A film that starts well outboard of the drawn feather's root (blade 5 behind the
        # splice, blade 6 on the spar-end fitting) would start at full vane width and look
        # like a wide panel: such a film gets the drawn feather's proportions instead (width
        # scaled with the film length, quill-narrow root), DESIGN.md 6.3.
        reshape = f["clip_r"] - f["r_root"] > P.FILM_RESHAPE_MM
        film_width = f["width"] * min(1.0, length / Lv) if reshape else f["width"]
        q0 = 0.0 if socket else 4.5                        # quill from the socket root / clip tail
        out.append({
            "index": j, "hand": hand, "mount": "socket" if socket else "clip", "socket": socket,
            "r0": r0, "r1": r1, "rc": rc, "clip_r": f["clip_r"],
            "y": sy, "chord": P.chord_at(rc), "width": f["width"], "notch": f["notch"],
            "point": f["point"], "quill_d": f["quill"], "angle": angle, "sweep": math.radians(angle),
            "dir": (ux, uy), "spar_pt": (sx, sy), "root": root, "tip": (tx, ty),
            "root_x": root[0], "length": length, "quill_len": L_spar - q0 - 0.07 * Lv,
            "quill_mid": (sx + 0.5 * L_spar * ux, sy + 0.5 * L_spar * uy),
            "t0": 0.0 if reshape else min(max(t0, 0.0), 0.6), "gain": P.feather_gain(rc),
            "film_width": film_width, "reshaped": reshape,
            "finger": f["notch"] >= 0.2, "z_drop": P.HAND_LAYER_DROP if hand else 0.0,
            # quill axis below the spar axis: a socketed quill sits lower than the hand clips'
            # quills so its socket clears the spar bore in the spar-end fitting
            "quill_drop": P.SPAR_END_FIT["quill_drop"] if socket else (P.HAND_LAYER_DROP if hand else 0.0),
        })
    return out


def film_z(b: dict) -> float:
    """z of a blade's film in the rest pose (wings level): the films are stacked 0.4 mm
    apart under the spar, the hand blades dropped by HAND_LAYER_DROP."""
    return P.HINGE_Z - 1.2 - 0.4 * b["index"] - b["z_drop"]


# Body keep-out for the films (DESIGN.md 8.2). A film point inboard on the wing swings
# into the body side when the wing is at the bottom of the stroke with the leading edge
# up (incidence + 20 deg drops the film behind the spar). For a film plane at z, the
# smallest y (rest pose, left wing) whose point stays FIT_MARGIN + FILM_KEEPOUT_SLACK
# outside the body's outer outline at every stroke angle (crank turn) and incidence
# (-20 .. +20 deg). Beside the shoulder openings a point may also pass through the
# opening, if it stays FIT_MARGIN + FILM_KEEPOUT_SLACK inside the opening's outline
# (x, z) wherever it is within reach of the wall; blade 1 needs that: at the top of the
# stroke its root swings up past the opening's top edge into the canopy.
FILM_KEEPOUT_SLACK = 1.0          # sampling bound of the fit check + loft vs superellipse
FILM_INCIDENCE_DEG = 20.0
FILM_KEEPOUT_STEP = 2.0           # y scan step before the bisection (mm)


def _opening_inset(xz):
    """Signed distance of (x, z) points inside the (convex) shoulder-opening outline
    (positive inside)."""
    import numpy as np
    poly = np.asarray(SHOULDER_OPENING, float)
    q = np.roll(poly, -1, axis=0)
    e = q - poly
    area2 = float(np.sum(poly[:, 0] * q[:, 1] - q[:, 0] * poly[:, 1]))
    n = np.stack([-e[:, 1], e[:, 0]], 1) * (1.0 if area2 > 0 else -1.0)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return ((xz[:, None, :] - poly[None]) * n[None]).sum(-1).min(axis=1)


@__import__("functools").lru_cache(maxsize=8)
def film_keepout(z: float):
    """(xs, ymin): the keep-out line of a film plane at z (ymin = -inf: no limit). Every
    rest-pose film point at (x, y >= ymin) clears the body: see the comment above."""
    import numpy as np
    from ..calc import linkage
    from .meshgeo import rotate
    th = np.radians(np.arange(0.0, 360.0, 5.0))
    phi = linkage.solve(th)[0]
    phis = np.linspace(float(phi.min()), float(phi.max()), 17)
    incs = np.radians(np.linspace(-FILM_INCIDENCE_DEG, FILM_INCIDENCE_DEG, 5))
    p0 = np.array(spar_point(0.0))
    ax = np.array(spar_point(100.0)) - p0
    x_end = float(max(x for x, _ in SHOULDER_OPENING)) + 1.0
    xs = np.arange(shell_x()[0] - 30.0, x_end, 1.0)
    m = P.FIT_MARGIN + FILM_KEEPOUT_SLACK
    x0 = shell_x()[0]

    def bad(x, y):
        pts = np.stack([x, y, np.full_like(x, z)], 1)
        out = np.zeros(len(x), bool)
        for inc in incs:
            q0 = rotate(pts, p0, ax, -inc)
            for ph in phis:
                q = rotate(q0, (0.0, P.HINGE_Y, P.HINGE_Z), (1, 0, 0), ph)
                d = section_distance(q, 0.0, 180)
                near = body_inside(q) | ((d < m) & (q[:, 0] >= x0 - m))
                through = (np.abs(q[:, 1]) >= SHOULDER_CUT_Y) & (_opening_inset(q[:, [0, 2]]) >= m)
                out |= near & ~through
        return out

    # scan y on a grid, take the highest bad level per x, then bisect above it
    ys = np.arange(float(P.HINGE_Y) - 20.0, float(P.HINGE_Y) + 80.0 + 1e-9, FILM_KEEPOUT_STEP)
    X, Y = np.meshgrid(xs, ys)
    B = bad(X.ravel(), Y.ravel()).reshape(X.shape)
    if B[-1].any():
        raise ValueError("film keep-out search range too small")
    none = ~B.any(axis=0)
    k = np.where(none, 0, len(ys) - 1 - np.argmax(B[::-1], axis=0))
    lo, hi = ys[k], ys[np.minimum(k + 1, len(ys) - 1)]
    for _ in range(8):                     # bisection to < 0.01 mm
        mid = 0.5 * (lo + hi)
        b = bad(xs, mid)
        lo = np.where(b, mid, lo)
        hi = np.where(b, hi, mid)
    return xs, np.where(none, -np.inf, hi)


def blade_outline(b: dict, n: int = 40) -> list[tuple[float, float]]:
    """Blade film outline in the wing plane (x, y), left wing: the simulated feather's
    vane (width profile of visuals._vane, measured from the simulated quill root) between
    the film start behind the clip / socket and the simulated tip."""
    import numpy as np
    t = np.linspace(0, 1, n) ** 0.85
    tv = b["t0"] + (1 - b["t0"]) * t
    w = vane_width(tv, b.get("film_width", b["width"]), b["notch"], b["point"], P.VANE_QUILL_FRAC)
    (rx, ry), (ux, uy) = b["root"], b["dir"]
    L = b["length"]
    px, py = rx + ux * L * t, ry + uy * L * t
    sx, sy = uy, -ux                                     # across the vane (outboard side +y-ish)
    if sy < 0:
        sx, sy = -sx, -sy
    a = [(x + 0.5 * wi * sx, y + 0.5 * wi * sy) for x, y, wi in zip(px, py, w)]
    c = [(x - 0.5 * wi * sx, y - 0.5 * wi * sy) for x, y, wi in zip(px, py, w)]
    out = a + c[::-1]
    if min(y for _, y in out) < P.HINGE_Y + 40.0:      # inboard films: trim to the body keep-out
        kx, ky = film_keepout(round(film_z(b), 3))
        ky = np.where(np.isfinite(ky), ky, -1e9)
        # resample the outline to <= 1 mm edges first: clamping only the 80 vertices
        # let a straight edge between two clamped vertices cut the concave keep-out
        # (blade 1 touched the body side at x 28 that way)
        o = np.array(out + out[:1])
        dense = []
        for p, q in zip(o[:-1], o[1:]):
            k = max(1, int(np.ceil(np.hypot(*(q - p)) / 1.0)))
            dense += [tuple(p + (q - p) * j / k) for j in range(k)]
        out = [(x, max(y, float(np.interp(x, kx, ky, left=-1e9, right=-1e9)))) for x, y in dense]
        # drop the collinear points the resampling left on untouched edges
        keep = [out[0]]
        for i in range(1, len(out) - 1):
            (ax, ay), (bx, by), (cx, cy) = keep[-1], out[i], out[i + 1]
            if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) > 1e-3:
                keep.append(out[i])
        out = keep + [out[-1]]
    return out


def covert_outline(n: int = 48) -> list[tuple[float, float]]:
    """Covert film (left wing, wing plane): from under the leading-edge panel's trailing
    edge (tucked P.COVERT['tuck'] mm under it) back over the blade roots, from r0 across
    the bend to the spar end, then over the socketed blades' roots to r1; past the
    leading-edge panel its front edge runs to the drawn leading edge (outer coverts)."""
    c = P.COVERT
    r0 = c["r0"]
    out_f, out_b = [], []
    for i in range(n + 1):
        r = r0 + (c["r1"] - r0) * i / n
        u = (r - r0) / (c["r1"] - r0)
        xf = le_x(r) - panel_depth(r) + c["tuck"]
        if r > P.HAND_PANEL_END:            # past the panel the covert's front edge runs to the drawn LE
            xf = xf + (le_x(r) - 3.0 - xf) * min(1.0, (r - P.HAND_PANEL_END) / 12.0)
        ub = (r - P.WRIST_R) / (c["r1"] - P.WRIST_R)
        if r < P.WRIST_R - 40.0:
            d = c["depth_arm"]
        elif r < P.WRIST_R:
            d = c["depth_arm"] + (c["depth0"] - c["depth_arm"]) * (r - P.WRIST_R + 40.0) / 40.0
        else:
            d = c["depth0"] + (c["depth1"] - c["depth0"]) * ub
        d *= 1.0 if u < 0.85 else max(0.15, 1 - (u - 0.85) / 0.15 * 0.85)     # rounded outer end
        d *= 1.0 if u > 0.02 else 0.5 + 0.5 * u / 0.02                        # tapered inner end
        out_f.append((xf, y_of(r)))
        out_b.append((xf - d - c["tuck"], y_of(r)))
    return out_f + out_b[::-1]


def polygon_area(pts) -> float:
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1])))


# --- tail: the simulated crow's drawn fan, scaled to the simulator's tail area ----------------
def _tail_shape(L: float, half_deg: float):
    """Outlines (x, y) of the tail blades (about the fan pivot at the origin, axis
    aft = -x) for blade length L (centre blades) and outer half-spread half_deg."""
    import numpy as np
    n = P.TAIL_FEATHERS
    half = (n - 1) / 2
    spacing = 2 * L * math.sin(math.radians(P.TAIL_VIS_SPREAD_DEG)) / max(n - 1, 1)
    W = P.TAIL_VIS_WIDTH_K * spacing
    out = []
    t = np.linspace(0, 1, 24) ** 0.85
    for k in range(n):
        f = (k - half) / max(half, 1)
        a = math.radians(half_deg) * f
        lk = L * (1 - P.TAIL_VIS_SHORTEN * f * f)
        w = vane_width(t, W, 0.0, 0.2, 0.22)
        ux, uy = -math.cos(a), math.sin(a)
        sx, sy = uy, -ux
        px, py = ux * lk * t, uy * lk * t
        pts = [(x + 0.5 * wi * sx, y + 0.5 * wi * sy) for x, y, wi in zip(px, py, w)]
        pts += [(x - 0.5 * wi * sx, y - 0.5 * wi * sy) for x, y, wi in zip(px, py, w)][::-1]
        out.append(dict(k=k, angle=math.degrees(a), length=lk, width=W, outline=pts))
    return out


def _union_area(outlines, step=1.5) -> float:
    import numpy as np
    from matplotlib.path import Path
    allp = np.vstack([np.asarray(o) for o in outlines])
    xs = np.arange(allp[:, 0].min(), allp[:, 0].max() + step, step)
    ys = np.arange(allp[:, 1].min(), allp[:, 1].max() + step, step)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = np.zeros(len(pts), bool)
    for o in outlines:
        inside |= Path(o).contains_points(pts)
    return float(inside.sum() * step * step)


def tail_area(half_deg: float, L: float | None = None) -> float:
    L = TAIL_LEN if L is None else L
    return _union_area([b["outline"] for b in _tail_shape(L, half_deg)])


def _solve_tail_len() -> float:
    a_vis = tail_area(P.TAIL_VIS_SPREAD_DEG, P.TAIL_VIS_LEN)
    return P.TAIL_VIS_LEN * math.sqrt(P.TAIL_H_AREA / a_vis)


TAIL_LEN = None
TAIL_LEN = round(_solve_tail_len(), 0)                # ~245 mm (centre blades)
TAIL_VIS_AREA = tail_area(P.TAIL_VIS_SPREAD_DEG, P.TAIL_VIS_LEN)
TAIL_BLADE_W = _tail_shape(TAIL_LEN, P.TAIL_VIS_SPREAD_DEG)[0]["width"]


def tail_half_spread_deg(fan: float) -> float:
    """Half-angle of the outer tail blades giving the simulator's horizontal-tail
    area TAIL_H_AREA * fan (bisection on the union area of the blade outlines)."""
    return _tail_spread_cached(round(fan, 4))


_TAIL_CACHE: dict = {}


def _tail_spread_cached(fan):
    if fan not in _TAIL_CACHE:
        target = P.TAIL_H_AREA * fan
        lo, hi = 0.0, 60.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if tail_area(mid) < target:
                lo = mid
            else:
                hi = mid
        _TAIL_CACHE[fan] = 0.5 * (lo + hi)
    return _TAIL_CACHE[fan]


def tail_blade_angles(fan: float) -> list[float]:
    """Axis angle (deg, + = towards +y) of each tail blade: evenly spread."""
    a = tail_half_spread_deg(fan)
    n = P.TAIL_FEATHERS
    return [a * (2 * k / (n - 1) - 1) for k in range(n)]


def tail_blades(fan: float = 1.0):
    """Tail blade outlines about the fan pivot (FAN_PIVOT_X, 0) at this fan setting."""
    out = _tail_shape(TAIL_LEN, tail_half_spread_deg(fan))
    for b in out:
        b["outline"] = [(FAN_PIVOT_X + x, y) for x, y in b["outline"]]
    return out


# --- fuselage shell stations ---------------------------------------------------------
# (x, z_centre, half_width, half_height_up, half_height_down, n_up, n_down): every section
# is two superellipse halves, |y/a|^n + |(z - zc)/h|^n = 1, with (h, n) = (hu, nu) above
# zc and (hl, nl) below; n = 2 is an ellipse, n > 2 squarer. Linear in x between rows.
BODY_STATIONS = [
    # sized round the swept drive, avionics and tail node with FIT_MARGIN to spare (cad/fit.py,
    # DESIGN.md 8.2): squarer lower quarters over the output gears and conrods (a faired
    # belly), cheeks over the hinge-stub bosses, a deeper aft belly over the battery
    (-150.0, 8.0, 9.0, 7.0, 7.0, 2.0, 2.0),
    (-112.0, 4.0, 27.0, 26.0, 34.0, 2.2, 2.5),
    (-100.0, 5.0, 31.0, 37.0, 36.0, 2.2, 2.5),
    (-70.0, 4.0, 38.0, 46.0, 37.0, 2.3, 2.4),
    (-30.0, 2.0, 44.0, 50.0, 42.0, 2.4, 2.4),
    (-8.0, -1.0, 48.0, 53.0, 48.0, 2.5, 2.5),
    (22.0, -4.0, 54.0, 54.0, 58.0, 3.0, 2.6),
    # full belly held to x 52.5 (was 48): the right conrod runs staggered at x 46.5 .. 51.5
    (52.5, -4.0, 53.0, 52.0, 58.5, 2.9, 2.6),
    (70.0, 1.0, 51.0, 49.0, 46.0, 2.7, 2.4),
    (98.0, 6.0, 53.5, 45.0, 38.0, 2.9, 2.3),
    (109.0, 10.0, 50.0, 40.0, 34.0, 2.6, 2.2),
    (130.0, 15.0, 35.0, 33.0, 31.0, 2.1, 2.0),
    (172.0, 20.0, 24.0, 22.0, 22.0, 2.0, 2.0),
    (200.0, 18.0, 12.0, 10.0, 10.0, 2.0, 2.0),
    (226.0, 16.0, 2.0, 2.0, 2.0, 2.0, 2.0),
]
SHELL_T = 0.6                                       # single 0.6 mm LW-PLA wall
SHELL_SPLITS = {"tail": (-112.0, -40.0), "mid": (-40.0, 110.0), "nose": (110.0, 226.0)}


def shell_x():
    """(aft end, nose tip) of the shell."""
    return (min(v[0] for v in SHELL_SPLITS.values()), max(v[1] for v in SHELL_SPLITS.values()))


def section_params(x):
    """Section parameters at x (scalar or array): zc, a, hu, hl, nu, nl."""
    import numpy as np
    st = np.array(BODY_STATIONS, float)
    return tuple(np.interp(x, st[:, 0], st[:, i]) for i in range(1, 7))


def body_section(x):
    """(z_centre, half_width, half_height) of the outer section at x (the half
    height is the larger of the upper and lower ones)."""
    zc, a, hu, hl, _, _ = section_params(float(x))
    return float(zc), float(a), float(max(hu, hl))


def section_curve(x, inset=0.0, n=72):
    """(y, z) of the section outline at x, shrunk by ``inset``, n points round
    (starting at +y, counter-clockwise seen from the front)."""
    import numpy as np
    zc, a, hu, hl, nu, nl = (float(v) for v in section_params(float(x)))
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    up = s >= 0
    nn = np.where(up, nu, nl)
    h = np.maximum(np.where(up, hu, hl) - inset, 0.4)
    y = max(a - inset, 0.4) * np.sign(c) * np.abs(c) ** (2.0 / nn)
    z = zc + h * np.sign(s) * np.abs(s) ** (2.0 / nn)
    return y, z


def section_level(pts, inset=0.0):
    """Superellipse level of points (<= 1 inside the section at their x, shrunk by inset)."""
    import numpy as np
    p = np.asarray(pts, float).reshape(-1, 3)
    zc, a, hu, hl, nu, nl = section_params(p[:, 0])
    dz = p[:, 2] - zc
    up = dz >= 0
    nn = np.where(up, nu, nl)
    h = np.maximum(np.where(up, hu, hl) - inset, 0.4)
    a = np.maximum(a - inset, 0.4)
    return np.abs(p[:, 1] / a) ** nn + np.abs(dz / h) ** nn


def body_inside(pts, inset=0.0):
    """True where a point (x, y, z) lies inside the shell's section at its x, the
    section shrunk by ``inset`` (SHELL_T: the cavity), between the shell's ends."""
    import numpy as np
    p = np.asarray(pts, float).reshape(-1, 3)
    x0, x1 = shell_x()
    return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (section_level(p, inset) <= 1.0)


def section_area(x, n=720):
    """Area (mm^2) of the outer section at x."""
    import numpy as np
    y, z = section_curve(x, 0.0, n)
    return float(0.5 * abs(np.dot(y, np.roll(z, 1)) - np.dot(z, np.roll(y, 1))))


def frontal_area():
    """(largest outer section area in mm^2, its x): the body's frontal area."""
    import numpy as np
    x0, x1 = shell_x()
    xs = np.arange(x0, x1 + 0.5, 1.0)
    a = [section_area(x) for x in xs]
    i = int(np.argmax(a))
    return a[i], float(xs[i])


def section_distance(pts, inset=0.0, n=240):
    """Distance from points to the outline of the section at their own x (shrunk by
    inset), measured in that section's plane; outline sampled at n points (error
    < half the sample spacing). Points beyond the shell's ends: distance to the
    end section's outline, plus the axial gap."""
    import numpy as np
    p = np.asarray(pts, float).reshape(-1, 3)
    x0, x1 = shell_x()
    xc = np.clip(p[:, 0], x0, x1)
    zc, a, hu, hl, nu, nl = section_params(xc)
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    out = np.empty(len(p))
    for i in range(0, len(p), 20000):
        sl = slice(i, i + 20000)
        up = s[None] >= 0
        nn = np.where(up, nu[sl, None], nl[sl, None])
        h = np.maximum(np.where(up, hu[sl, None], hl[sl, None]) - inset, 0.4)
        y = np.maximum(a[sl, None] - inset, 0.4) * np.sign(c) * np.abs(c)[None] ** (2.0 / nn)
        z = zc[sl, None] + h * np.sign(s) * np.abs(s)[None] ** (2.0 / nn)
        out[sl] = np.sqrt((p[sl, 1:2] - y) ** 2 + (p[sl, 2:3] - z) ** 2).min(axis=1)
    return np.hypot(out, p[:, 0] - xc)


SHELL_SPLIT_Z = 8.0                                 # canopy / belly and tail-upper / hatch split line
# Shoulder openings (x, z outline, cut through the side walls at |y| > SHOULDER_CUT_Y): the
# convex hull of the yoke, flap-spring caps, spar horn, incidence servo and arm spar swept
# through the whole crank turn and the incidence range, where they come within
# FIT_MARGIN + 0.5 of the wall, grown by 2.0 mm (FIT_MARGIN + 0.5). Generated with the fit
# check's swept clouds (cad/fit.py); fit.shell_check proves the clearance.
SHOULDER_OPENING = [
    (38.5, 23.5), (38.6, 22.7), (39.1, 21.2), (49.1, 0.7), (49.6, 0.1), (58.1, -12.4), (58.7, -12.9),
    (60.7, -13.9), (65.7, -14.9), (66.5, -15.0), (71.5, -15.0), (75.0, -14.5), (75.8, -14.4),
    (79.3, -12.9), (79.9, -12.4), (95.4, 8.1), (95.9, 8.7), (96.0, 9.5), (96.0, 15.0), (95.9, 15.8),
    (95.4, 16.4), (80.4, 36.9), (78.9, 38.4), (78.3, 38.9), (76.8, 39.9), (74.8, 40.4), (74.0, 40.5),
    (65.0, 40.5), (64.2, 40.4), (62.7, 39.9), (59.2, 37.9), (39.7, 25.4), (39.1, 24.9), (38.6, 24.3),
]
SHOULDER_CUT_Y = 20.0
# Pitot probe (bought stand-in) and the nose port it leaves through
PITOT = dict(x=(120.0, 236.0), z=18.0, r=1.0)
# radius: probe + FIT_MARGIN + 0.6 mm (the fit check reports a lower bound, the sampled
# minimum less its 0.35 mm sampling bound: with + 0.3 the real 1.8 mm gap read as 1.45)
PITOT_PORT_R = PITOT["r"] + P.FIT_MARGIN + 0.6
# Arming switch / charge-lead port, left side of the belly: (x0, x1, z0, z1)
SWITCH_PORT = (-34.0, -22.0, -14.0, -6.0)
# Cooling outlets: slots through the hatch floor (x0, x1, y centre, width); the shoulder
# openings are the inlets (DESIGN.md 8.4)
COOLING_SLOTS = [(-100.0, -76.0, -9.0, 3.0), (-100.0, -76.0, 0.0, 3.0), (-100.0, -76.0, 9.0, 3.0)]
# M2 nylon screws (x, z) through the overlap of two shell pieces, one each side (y = +/-)
SHELL_SCREWS = {
    "nose": [(113.5, 22.0), (113.5, 0.0)],          # nose wall into the canopy / belly ring lips
    "split": [(-28.0, 10.5), (20.0, 10.5)],         # canopy wall into the belly's split lip
    "tail": [(-43.5, 18.0), (-43.5, -2.0)],         # tail-upper / hatch walls into the mid ring lips
    "hatch": [(-95.0, 10.5), (-58.0, 10.5)],        # tail-upper wall into the hatch's split lip
}
# snap C-clips on the keel. The tail-upper clip sits aft of the canopy's ring lip (x -46 .. -40):
# at x -46 its rib went through that lip (1.5 mm, cad/fit.py); at -50.5 it is 1.5 mm clear of
# the lip and 2 mm clear of the avionics deck's aft saddle clamp (x -60.5 .. -55.5)
KEEL_CLIPS_X = {"shell_mid_upper": (-4.0, 62.0), "shell_tail_upper": (-50.5,)}


# --- tail mechanism layout -------------------------------------------------------------
TAIL_PIVOT = (P.TAIL_PIVOT_X, 0.0, P.TAIL_PIVOT_Z)
FAN_PIVOT_X = P.TAIL_PIVOT_X - 24.0                  # blades fan about a vertical pin here
FIN_PIVOT_X = P.TAIL_PIVOT_X - 32.0                  # all-moving fin pivot (vertical)
FAN_PIN_R = 12.0                                     # follower pins on the blade roots
SLIDER_TRAVEL = 8.0                                  # fan servo stroke on the slider
FIN_ROOT = (P.TAIL_PIVOT_X - 18.0, 210.0)            # (LE x, chord) at the fin root
FIN_TIP = (P.TAIL_PIVOT_X - 75.0, 120.0)
FIN_Z = (-6.0, -6.0 - P.FIN_HEIGHT)

# --- avionics deck (hangs under the keel behind the gearbox) ---------------------
DECK_X = (-100.0, -26.0)
DECK_Z = -10.0                      # top face of the deck plate
FC_X = -63.0                        # flight-controller centre (deck centre)
HANGERS_X = (-58.0, -32.0)          # saddle clamps on the keel (between the tail node and the gearbox)

# --- stand-in boxes (x0, x1, y0, y1, z0, z1) of bought parts, placed with the fit check
GPS_BOX = (-26.0, -10.0, -8.0, 8.0, 43.5, 48.0)          # above the keel tube, under the canopy top
GLIDE_SERVO_BOX = (9.5, 21.5, -4.0, 12.0, -47.0, -39.0)  # between the gearbox plates, under the stage-1 gear


def box_centre(b):
    return (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5]))


# --- gearbox -----------------------------------------------------------------------
STANDOFFS = [(30.0, -20.0), (-24.0, -24.0), (0.0, 28.0)]   # (y, z), M2 + 9 mm spacers


def spar_point(r: float):
    """Point (x, y, z) of the leading-edge spar axis at r mm from the hinge (arm line,
    then the swept hand line past the bend; extrapolates for r < 0 and r > SPAR_END_R)."""
    return (spar_x(r), y_of(r), P.HINGE_Z)


def spar_cyl(r0: float, r1: float, radius: float):
    """Cylinder along the spar axis between radii r0 and r1 (a straight chord: across the
    bend at WRIST_R it leaves both spar lines; use line_cyl there)."""
    from .util import cyl
    return cyl(spar_point(r0), spar_point(r1), radius)


def line_point(r: float, line: str):
    """Point of the ARM spar line ("arm") or of the HAND spar line ("hand") at r, each
    extended straight past the bend (spar_point switches lines at WRIST_R)."""
    if line == "arm":
        return (_arm_spar_x(r), y_of(r), P.HINGE_Z)
    return (WRIST_X - (r - P.WRIST_R) * math.tan(math.radians(HAND_SWEEP_DEG)), y_of(r), P.HINGE_Z)


def line_cyl(r0: float, r1: float, radius: float, line: str):
    """Cylinder on one spar line (arm or hand) between r0 and r1, straight through the bend.
    The leading-edge panels' spar bores use it: a spar_cyl chord from one side of the bend
    to the other ran up to 0.4 mm off the tube axis, and the 0.2 mm bore clearance became an
    overlap (le_panel_arm / arm spar 0.11 mm, le_panel_hand / hand spar 0.07 mm, cad/fit.py)."""
    from .util import cyl
    return cyl(line_point(r0, line), line_point(r1, line), radius)


SPAR_SWEEP_DEG = __import__("math").degrees(__import__("math").atan2(spar_x(0.0) - spar_x(P.SEMI_SPAN), P.SEMI_SPAN))
