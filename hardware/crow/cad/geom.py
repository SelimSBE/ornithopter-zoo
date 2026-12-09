"""Derived geometry shared by the CAD parts, the assembly and the
calculations (pure Python; no CAD kernel). Body frame, mm, left wing."""

from __future__ import annotations

import math

from . import params as P

# --- shoulder -------------------------------------------------------------------
HINGE = (P.HINGE_X, P.HINGE_Y, P.HINGE_Z)          # a point of the left flap axis (axis // x)
SPAR_ROOT_X = P.HINGE_X + (P.SIM_AXIS_FRAC - P.SPAR_FRAC) * P.ROOT_CHORD   # 74 mm
YOKE_X = (34.0, 96.0)                               # lever plate 34..40 = rear end of the yoke
LEVER_X = P.GEARBOX_X["lever"]                      # (34, 40)
FRONT_FRAME_X = (96.0, 104.0)
STUB_D = 5.0
YOKE_BEARING = (8.0, 2.5)                           # MR85: 5 x 8 x 2.5
SPAR_BEARING = (12.0, 3.5)                          # MR128: 8 x 12 x 3.5
SPAR_BEARING_Y = (P.HINGE_Y + 5.0, P.HINGE_Y + 21.0)   # inner faces of the two pitch bearings
YOKE_Y = (P.HINGE_Y - 8.0, P.HINGE_Y + 26.0)
PANEL_Y0 = P.HINGE_Y + 28.0                         # leading panel starts outboard of the yoke
KEEL_Z = 38.0                                       # keel tube centre (y = 0)
KEEL_D = (8.0, 6.0)
KEEL_X = (-80.0, 104.0)
SPAR_HORN = 18.0                                    # spar pitch horn length (down, -z)
SERVO_HORN = 6.0                                    # incidence servo horn: 3:1 reduction


def spar_x(r: float) -> float:
    """x of the leading-edge spar (pitch axis) at r mm from the hinge."""
    return P.HINGE_X + (P.SIM_AXIS_FRAC - P.SPAR_FRAC) * P.chord_at(r)


def le_x(r: float) -> float:
    return P.HINGE_X + P.SIM_AXIS_FRAC * P.chord_at(r)


def te_x(r: float) -> float:
    return le_x(r) - P.chord_at(r)


def y_of(r: float) -> float:
    return P.HINGE_Y + r


WRIST_Y = y_of(P.WRIST_R)
WRIST_X = spar_x(P.WRIST_R)
TIP_Y = y_of(P.SEMI_SPAN)


def panel_depth(r: float) -> float:
    """Leading-panel depth (mm, along the chord) at r: the visual's 20 % ->
    11 % -> 8 % schedule, but never shallower than the spar plus 7 mm."""
    u = r / P.SEMI_SPAN
    w = P.WRIST_FRAC
    if u <= w:
        frac = P.PANEL_FRAC_ROOT + (P.PANEL_FRAC_WRIST - P.PANEL_FRAC_ROOT) * u / w
    else:
        frac = P.PANEL_FRAC_WRIST + (P.PANEL_FRAC_TIP - P.PANEL_FRAC_WRIST) * (u - w) / (1 - w)
    c = P.chord_at(r)
    return max(frac * c, P.SPAR_FRAC * c + 7.0)


def panel_thickness(r: float) -> float:
    od = P.ARM_SPAR[0] if r <= P.WRIST_R else P.HAND_SPAR[0]
    return od + 3.0


# --- blades: one per simulator strip ---------------------------------------------
def blades() -> list[dict]:
    """Feather blades of the left wing, root to tip: strip edges, centre
    radius, chord, twist gain, quill station (y) and outline (x, y) polygon
    of the film at zero fold. Hand blades sweep back progressively and the
    outer three end in finger tips (as the visual)."""
    edges = P.strip_edges()
    out = []
    for j in range(P.STRIPS):
        r0, r1 = edges[j], edges[j + 1]
        rc = 0.5 * (r0 + r1)
        w = (r1 - r0) * (1.0 + P.BLADE_OVERLAP)
        hand = j >= P.N_ARM_BLADES
        k = j - P.N_ARM_BLADES
        sweep = math.radians(6.0 + 6.0 * k) if hand else math.radians(1.5 * j)
        root_x = spar_x(rc) - 4.0                    # quill starts just behind the spar
        length = root_x - te_x(rc)                   # chordwise, to the trailing edge
        out.append({
            "index": j, "hand": hand, "r0": r0, "r1": r1, "rc": rc,
            "clip_r": max(rc, PANEL_Y0 - P.HINGE_Y + 4.0),   # clip clear of the yoke
            "y": y_of(rc), "chord": P.chord_at(rc), "width": w,
            "length": length / math.cos(sweep), "sweep": sweep,
            "gain": P.feather_gain(rc), "root_x": root_x,
            "finger": hand and k >= P.N_HAND_BLADES - 3,
        })
    return out


def blade_outline(b: dict, n: int = 14) -> list[tuple[float, float]]:
    """Blade film outline in the wing plane (x, y), left wing, zero fold.
    A broad vane whose tip is rounded; finger blades taper to a narrower tip.
    """
    L, w = b["length"], b["width"]
    tip_w = 0.55 * w if b["finger"] else 0.9 * w
    pts = []
    # local frame: u along the quill (aft, swept), v spanwise
    side = [(0.0, -w / 2), (0.85 * L, -tip_w / 2)]
    tip = [(0.85 * L + 0.15 * L * math.sin(math.pi * t / n), -tip_w / 2 * math.cos(math.pi * t / n))
           for t in range(1, n)]
    other = [(0.85 * L, tip_w / 2), (0.0, w / 2)]
    local = side + tip + other
    s, c = math.sin(b["sweep"]), math.cos(b["sweep"])
    for u, v in local:
        # u points aft (-x) rotated toward +y by the sweep... (tips sweep back = toward -x;
        # outer blades lean outboard): direction d = (-cos s, +sin s)
        x = b["root_x"] - u * c
        y = b["y"] + u * s + v
        pts.append((x, y))
    return pts


# --- tail -----------------------------------------------------------------------------
def tail_half_spread_deg(fan: float) -> float:
    """Half-angle a of the tail fan (outer blade axes) giving the simulator's
    horizontal-tail area TAIL_H_AREA * fan. Six blades of width w and length
    L fan about one pivot: area = L^2 tan(a) (between the outer axes) + L w
    (the outer halves of the two outer blades)."""
    L, w = P.TAIL_LEN, P.TAIL_BLADE_W
    target = P.TAIL_H_AREA * fan
    return math.degrees(math.atan(max(target - L * w, 0.0) / (L * L)))


def tail_area(half_deg: float) -> float:
    L, w = P.TAIL_LEN, P.TAIL_BLADE_W
    return L * w + L * L * math.tan(math.radians(half_deg))


def tail_blade_angles(fan: float) -> list[float]:
    """Axis angle (deg, + = towards +y) of each tail blade: evenly spread."""
    a = tail_half_spread_deg(fan)
    n = P.TAIL_FEATHERS
    return [a * (2 * k / (n - 1) - 1) for k in range(n)]


# --- fuselage shell stations: (x, z_centre, half_width, half_height) --------------
BODY_STATIONS = [
    (-150.0, 8.0, 9.0, 7.0), (-120.0, 7.0, 24.0, 20.0), (-70.0, 2.0, 44.0, 42.0),
    (-20.0, -4.0, 52.0, 54.0), (20.0, -6.0, 52.0, 56.0), (70.0, 0.0, 50.0, 52.0),
    (112.0, 12.0, 38.0, 38.0), (145.0, 18.0, 31.0, 30.0), (172.0, 20.0, 24.0, 22.0),
    (200.0, 18.0, 12.0, 10.0), (226.0, 16.0, 2.0, 2.0),
]
SHELL_T = 0.6                                       # single 0.6 mm LW-PLA wall
SHELL_SPLITS = {"tail_cone": (-112.0, -40.0), "mid": (-40.0, 110.0), "nose": (110.0, 226.0)}
SHELL_SPLIT_Z = 8.0                                 # mid shell: upper (canopy) / lower
SHOULDER_CUT = {"x": (33.0, 106.0), "y_min": 28.0, "z": (-32.0, 70.0)}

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

# --- gearbox -----------------------------------------------------------------------
STANDOFFS = [(30.0, -20.0), (-24.0, -24.0), (0.0, 28.0)]   # (y, z), M2 + 9 mm spacers


def spar_point(r: float):
    """Point (x, y, z) of the leading-edge spar axis at r mm from the hinge
    (one straight line root -> tip, swept back ~2.3 deg; extrapolates for r < 0)."""
    return (spar_x(r), y_of(r), P.HINGE_Z)


def spar_cyl(r0: float, r1: float, radius: float):
    """Cylinder along the spar axis between radii r0 and r1."""
    from .util import cyl
    return cyl(spar_point(r0), spar_point(r1), radius)


SPAR_SWEEP_DEG = __import__("math").degrees(__import__("math").atan2(spar_x(0.0) - spar_x(P.SEMI_SPAN), P.SEMI_SPAN))
