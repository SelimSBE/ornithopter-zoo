"""THE parameter file of the crow hardware design.

Everything dimensional in ``hardware/crow`` (CAD parts, calculations,
drawings, tests) reads its numbers from here. The first block is read from
``models/crow/model.yaml`` (so a change of the simulated bird moves the
hardware with it); the second block holds the design decisions, each with a
one-line reason. Pure Python + PyYAML: importing this module never needs the
CAD kernel.

Frame and units (same as the simulator, see ornizoo/controller.py): body
frame, origin at the model's centre of mass, x forward, y left, z up;
millimetres, grams, degrees unless a name says otherwise.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]          # project root
MODEL_YAML = ROOT / "models" / "crow" / "model.yaml"
HW = Path(__file__).resolve().parents[1]           # hardware/crow

with open(MODEL_YAML, encoding="utf-8") as _f:
    MODEL = yaml.safe_load(_f)

_W = MODEL["wings"][0]
_T = MODEL["tail"]

# --- 1. from model.yaml (do not edit here: edit the yaml) ------------------------
# EXCEPT the wing planform (block 1b): the hardware now carries the owner-accepted
# "candidate B" wing of the flight study, ahead of the simulated model; the model's own
# values are kept as MODEL_* so the difference is explicit (DESIGN.md 12).
MASS_TARGET_G = 1000.0 * MODEL["mass"]              # 400 g (the model's mass, not a hardware target)
HW_MASS_TARGET_G = 740.0                            # rigid-wing all-up target (owner's decision)
HW_MASS_CAP_G = 755.0                               # hard cap: tests fail above it
HINGE_X = 1000.0 * _W["root"][0]                    # 30 mm ahead of the model's CoM (frame origin)
HINGE_Y = 1000.0 * _W["root"][1]                    # 40 mm either side
HINGE_Z_MODEL = 1000.0 * _W["root"][2]              # 0 in the yaml (see HINGE_Z)
MODEL_SEMI_SPAN = 1000.0 * _W["span"]               # 435 mm in model.yaml today
MODEL_TAPER = float(_W["taper"])                    # 0.6 in model.yaml today
MODEL_CAMBER_DEG = float(_W.get("camber_deg", 0.0))  # 3 in model.yaml today

# --- 1b. hardware wing: candidate B (flight study, accepted by the owner) ------------
# Semi-span 0.50 m (1.08 m tip to tip), taper 0.8, camber 6 deg, mean chord and wrist
# fraction unchanged. The simulated model is to be updated to this wing afterwards
# (recommended model.yaml at the end of DESIGN.md 12).
# RIGID WING (owner's decision after the upstroke-folding study, docs/physics.md "Upstroke
# wing folding"): no wrist joint, no fold. "wrist" stays only as the station of the drawn
# wing's kink (the simulated crow's drawing sweeps the hand from 45 % of the span); in the
# hardware it is a FIXED bend of the spar (a bonded splice), and fold_max_deg is 0, so the
# simulator lays the 8 strips out equally, as it does for any non-folding wing.
HW_WING = dict(span=0.50, chord=float(_W["chord"]), taper=0.8, camber_deg=6.0, wrist=float(_W["wrist"]),
               fold_max_deg=0.0)
SEMI_SPAN = 1000.0 * HW_WING["span"]                # 500 mm hinge -> tip
MEAN_CHORD = 1000.0 * HW_WING["chord"]              # 220 mm
TAPER = float(HW_WING["taper"])                     # 0.8
ROOT_CHORD = 2.0 * MEAN_CHORD / (1.0 + TAPER)       # 244.4 mm (linear planform)
TIP_CHORD = ROOT_CHORD * TAPER                      # 195.6 mm
WINGSPAN = 2.0 * (HINGE_Y + SEMI_SPAN)              # 1080 mm
WING_AREA_ONE = SEMI_SPAN * MEAN_CHORD              # mm^2, one wing (sim definition)
WRIST_FRAC = float(HW_WING["wrist"])                # 0.45: the drawn kink, a fixed spar bend in the hardware
WRIST_R = WRIST_FRAC * SEMI_SPAN                    # 225 mm from the hinge (spar splice vertex)
HAND_LEN = SEMI_SPAN - WRIST_R
FOLDS = HW_WING["fold_max_deg"] > 0                 # False: rigid wing
MODEL_FOLD_MAX_DEG = float(_W.get("fold_max_deg") or 0.0)            # 60 in model.yaml today (not in the hardware)
MODEL_FOLD_STROKE_DEG = float(MODEL["defaults"].get("fold_stroke_deg", 0.0))   # 30 in model.yaml today
# Spar end ("feathers past the bones"): the spar stops at 70 % of the semi-span; the three
# outer blades (strips 6-8) are carried by their own carbon quills, socketed in a fitting
# on the spar end (cad/parts/spar_end_fitting.py, DESIGN.md 6.1 and 6.3).
SPAR_END_FRAC = 0.70
SPAR_END_R = SPAR_END_FRAC * SEMI_SPAN              # 350 mm from the hinge
STROKE_PLANE_DEG = float(_W["stroke_plane_deg"])    # 90: up/down
FEATHER_NEUTRAL_DEG = float(_W["feather_neutral_deg"])   # -84
INCIDENCE_DEG = FEATHER_NEUTRAL_DEG + 90.0          # +6 deg rigging incidence
FEATHER_ROOT_GAIN = float(_W["feather_root_gain"])  # 0.3
FEATHER_TIP_GAIN = float(_W["feather_tip_gain"])    # 1.5
CAMBER_DEG = float(HW_WING["camber_deg"])           # 6 (made by the panel + blade curvature, DESIGN.md 6.8)
STRIPS = int(MODEL["strips"])                       # 8 = one feather blade per strip

# Design flight points from the candidate-B flight study (scratch study in the simulator's
# quasi-steady wind tunnel at 638 g, fa 20, fb -10, tail_fan 0.6; PROVISIONAL: not a
# repository result). Used to calibrate and cross-check the drivetrain model.
CRUISE_V = 10.0                   # m/s, minimum-power level flight
CRUISE_F = 4.62                   # Hz, level-flight trim at 10 m/s
CRUISE_P_AERO_SIM_W = 21.9        # W, aerodynamic power, level flight 10 m/s (both wings)
CAP_P_AERO_SIM_W = (42.8, 40.0)   # W at 5.6 Hz: 8 m/s (best excess thrust, +22 % W) / 10 m/s
STUDY_MASS_KG = 0.638             # mass the flight study used

STROKE_AMP_DEG = float(MODEL["defaults"]["stroke_amp_deg"])        # 35
FEATHER_AMP_DEG = float(MODEL["defaults"]["feather_amp_deg"])      # 20
FREQ_DEFAULT = float(MODEL["defaults"]["freq"])                    # 4.63 Hz
F_MAX = float(MODEL["limits"]["f_max"])                            # 7 Hz
FEATHER_BIAS_DIFF_MAX_DEG = float(MODEL["limits"]["feather_bias_diff_max_deg"])  # 30
FEATHER_BIAS_MAX_DEG = float(MODEL["limits"]["feather_bias_max_deg"])            # 15
POWER_LIMIT_W = 100.0 * MODEL["mass"]               # 40 W (engine: 100 W/kg)

BODY_LENGTH = 1000.0 * MODEL["body"]["length"]      # 450
BODY_RADIUS = 1000.0 * MODEL["body"]["radius"]      # 40
TAIL_H_AREA = 1e6 * _T["h_area"]                    # 40000 mm^2 at tail_fan = 1
TAIL_H_ARM = 1000.0 * _T["h_arm"]                   # 250
TAIL_V_AREA = 1e6 * _T["v_area"]                    # 20000 mm^2
TAIL_V_ARM = 1000.0 * _T["v_arm"]                   # 250
ELEVATOR_MAX_DEG = float(_T["elevator_max_deg"])    # 30
RUDDER_MAX_DEG = float(_T["rudder_max_deg"])        # 30
FAN_MIN = float(_T["fan_min"])                      # 0.6
FAN_MAX = float(_T["fan_max"])                      # 1.4
TAIL_FEATHERS = int(MODEL.get("visual", {}).get("proportions", {}).get("tail_feathers", 6))
WING_FEATHERS = int(MODEL.get("visual", {}).get("proportions", {}).get("feathers", 8))


def chord_at(r: float) -> float:
    """Local chord (mm) at r mm from the hinge, as ornizoo.spec.WingSpec.chord_at."""
    x = min(max(r / SEMI_SPAN, 0.0), 1.0)
    return ROOT_CHORD * (1.0 + (TAPER - 1.0) * x)


def strip_edges() -> list[float]:
    """Strip edges (mm from the hinge) exactly as ornizoo.kinematics lays them out:
    a wing that does not fold (fold_max_deg 0, the rigid hardware wing) gets STRIPS
    equal strips; a folding one would get n_a equal arm strips and equal hand strips."""
    if not FOLDS:
        return [SEMI_SPAN * i / STRIPS for i in range(STRIPS + 1)]
    n_a = min(max(round(WRIST_FRAC * STRIPS), 1), STRIPS - 1)
    arm = [WRIST_R * i / n_a for i in range(n_a + 1)]
    hand = [WRIST_R + HAND_LEN * i / (STRIPS - n_a) for i in range(1, STRIPS - n_a + 1)]
    return arm + hand


N_ARM_BLADES = sum(1 for a, b in zip(strip_edges()[:-1], strip_edges()[1:]) if 0.5 * (a + b) <= WRIST_R)   # 4
N_HAND_BLADES = STRIPS - N_ARM_BLADES                                  # 4


def feather_gain(r: float) -> float:
    x = r / SEMI_SPAN
    return FEATHER_ROOT_GAIN + (FEATHER_TIP_GAIN - FEATHER_ROOT_GAIN) * x


# --- 2. design decisions ------------------------------------------------------------
# Printer envelope (mm): every printed part must fit (with 5 mm margin).
BED = (220.0, 220.0, 250.0)
BED_MARGIN = 5.0
# Fit (cad/fit.py, DESIGN.md 8.2): every enclosed part keeps this clearance to the shell's inner
# surface, every moving part to the edge of its opening, through the whole range of motion.
FIT_MARGIN = 1.5

# Shoulder: the flap hinge axis is parallel to x through (y = +/-HINGE_Y,
# z = HINGE_Z). The sim puts it at the CoM height (z = 0); the hardware puts
# it HINGE_Z above the CoM because the gearbox and battery must hang below
# it (a real bird's shoulder is also above its CoM). Recommended yaml change:
# root z = +0.020 m (checked in the simulator, see DESIGN.md section 12).
HINGE_Z = 20.0

# Wing structure: the leading-edge spar (pitch axis) lies at this fraction of
# the local chord behind the leading edge, inside the leading panel. The sim
# puts the strip axis at 28 % chord (le_x = 0.28 c in ornizoo/visuals.py).
SIM_AXIS_FRAC = 0.28
SPAR_FRAC = 0.12
PANEL_FRAC_ROOT = 0.16            # leading panel depth / chord (root; the visual uses 0.20)
PANEL_FRAC_WRIST = 0.11
PANEL_FRAC_TIP = 0.08

# Spars: pultruded / roll-wrapped carbon tubes (OD, ID mm).
ARM_SPAR = (10.0, 8.0)            # hinge -> bend (r 225); 10 x 8 from calc/structural.py spar_sizing (8 x 6: SF < 1.5)
ARM_SPAR_PLUG = (8.0, 6.0, 75.0)  # CF tube bonded INSIDE the arm spar from its root to r = 75 mm (OD, ID, end r)
HAND_SPAR = (6.0, 4.0)            # bend -> spar end (r 350), swept; spar_sizing keeps 6 x 4 (STRUCTURAL.md 5)
# Spar splice at the bend (cad/parts/spar_splice.py): ONE machined 7075-T6 sleeve with two
# bonded sockets whose axes meet at r = WRIST_R at the hand sweep angle; replaces the wrist
# joint. A single straight or stepped tube cannot follow the drawn wing (its leading-edge
# panel would have to be ~70 mm deep at the bulge); a custom bent layup needs a mandrel.
SPLICE = dict(arm_socket=31.0,    # arm-spar socket length, inboard of the vertex (clear of clip 4; hoop crushing)
              hand_socket=34.0,   # hand-spar socket length (hoop crushing at the mouth, STRUCTURAL.md)
              arm_wall=0.9,       # 7075 wall round the arm tube (socket bending SF > 5 at 1.2)
              hand_wall=1.1,      # 7075 wall round the hand tube
              bond=0.1)           # radial bond-line gap
# Spar-end fitting (cad/parts/spar_end_fitting.py): machined 7075-T6 block bonded over the
# hand-spar end, three blind sockets for the quills of blades 6-8 (2.5 mm carbon rod). A
# printed PA-CF fitting of the same mass missed the 30 h life (quill bosses 16-22 h, sleeve 7 h).
SPAR_END_FIT = dict(spar_socket=24.0,    # over the last 24 mm of the hand spar (hoop crushing at 14 mm: SF 0.7)
                    wall=1.0,            # 7075 wall round the spar
                    quill_socket=14.0,   # quill engagement in its socket
                    quill_wall=1.0,      # 7075 wall round each quill
                    web=1.5,             # web joining the bosses, in the wing plane
                    quill_drop=5.0)      # quill sockets (and quills) this far below the spar axis: a socket
                                         # 2 mm below (HAND_LAYER_DROP) cut into the spar bore (quill 7 crosses
                                         # under the spar end, quill 6 starts 2 mm behind its axis); at 5 mm the
                                         # 7075 between the spar bore and each socket is >= 0.6 mm
# Bonded inner CF-tube plugs where a spar tube ends in a socket (hoop crushing at the socket
# mouth: the plug doubles the wall the socket edge bears on). Each runs 6 mm past the socket
# mouth: (OD, ID, length mm, plug end r mm).
SPAR_PLUGS = dict(
    arm_end=(8.0, 6.0, SPLICE["arm_socket"] + 4.0, WRIST_R - 2.0 - SPLICE["arm_socket"] - 4.0),
    hand_root=(4.0, 2.0, SPLICE["hand_socket"] + 3.0, WRIST_R + 3.0 + SPLICE["hand_socket"] + 3.0),
    hand_end=(4.0, 2.0, SPAR_END_FIT["spar_socket"] + 6.0, SPAR_END_R - SPAR_END_FIT["spar_socket"] - 6.0),
)
BLADE_QUILL_D = 1.0               # carbon rod per blade (default; per-blade value in WING_FEATHERS)
BLADE_FILM_UM = 25.0              # PET (polyester) film thickness (mass: see DESIGN.md 6.3)
BLADE_OVERLAP = 0.30              # (old design: each blade 30 % wider than its strip; not used now)

# --- wing planform: follows the simulated crow's drawn wing ---------------------------
# Source: ornizoo/visuals.py, style "bionic_bird" (_shingle_wing, _vane, _shingle_tail)
# with models/crow/model.yaml, extracted read-only by calc/sim_planform.py into
# data/sim_planform.json (tests/test_structural_crow.py checks this table against it).
# What is AERODYNAMIC in the simulator: span, the linear chord distribution (chord_at),
# the wrist at 45 % of the span, the fold about the arm normal at the wrist, strips on
# a straight unswept span axis. What is ONLY VISUAL: the leading-edge line (a forward
# wrist bulge and a swept-back hand), the feather layout below, the rounded tip, the
# tail-fan shape. The hardware follows the visual outline; DESIGN.md 6.6 lists the
# differences this makes to the aerodynamics.
VIS_LE = dict(axis_frac=0.28,                 # LE = 0.28 c ahead of the strip axis ...
              bump=0.10, bump_u=0.42, bump_w=0.20,     # ... + 0.10 c_root gaussian at 42 % span
              sweep=0.22, sweep_u=(0.45, 1.0))         # ... - 0.22 c_root smoothstep 45 -> 100 %


def _smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def vis_le_x(r: float) -> float:
    """Leading edge of the simulated crow's drawn wing (mm ahead of the strip axis) at r."""
    u = r / SEMI_SPAN
    v = VIS_LE
    return (v["axis_frac"] * chord_at(r) + ROOT_CHORD * (
        v["bump"] * math.exp(-((u - v["bump_u"]) / v["bump_w"]) ** 2)
        - v["sweep"] * _smoothstep(v["sweep_u"][0], v["sweep_u"][1], u)))


# One row per flight feather of the left wing, root to tip (8 = model.yaml
# visual.proportions.feathers). Simulated values: r_root (quill root, mm from the
# hinge along the span), tip (x mm ahead of the strip axis, r mm), width (vane width,
# mm), notch (emargination of the outer half), point (0 round .. 1 pointed tip).
# Hardware values: mount ("clip": a PA-CF clip turning on the spar against a torsion
# spring; "socket": a quill bonded in the spar-end fitting, the blade twists by bending
# and twisting its quill), clip_r (span station of the clip on the spar, or of the
# socket root on the fitting), socket_dx (socket root ahead of the spar axis, mm),
# quill (carbon rod diameter, mm; the socketed quills from calc/structural.py).
WING_FEATHERS = [
    #  group    r_root   tip_x    tip_r   width  notch point mount clip_r quill
    dict(group="arm", r_root=39.9, tip_x=-171.6, tip_r=41.6, width=93.6, notch=0, point=0.25, mount="clip", clip_r=39.94, quill=1.5),
    dict(group="arm", r_root=90.6, tip_x=-162.9, tip_r=94.4, width=93.6, notch=0, point=0.25, mount="clip", clip_r=90.59, quill=1.5),
    dict(group="arm", r_root=140.3, tip_x=-149.5, tip_r=146.1, width=93.6, notch=0, point=0.25, mount="clip", clip_r=140.29, quill=1.5),
    dict(group="arm", r_root=190.4, tip_x=-137.9, tip_r=198.3, width=93.6, notch=0, point=0.25, mount="clip", clip_r=189.25, quill=1.5),
    dict(group="hand", r_root=225.0, tip_x=-161.5, tip_r=321.5, width=140.7, notch=0.07812, point=0.45, mount="clip", clip_r=268.0, quill=1.5),
    dict(group="hand", r_root=271.8, tip_x=-176.6, tip_r=407.4, width=120.2, notch=0.25, point=0.45, mount="socket", clip_r=338.0, socket_dx=-2.0, quill=2.5),
    dict(group="hand", r_root=332.6, tip_x=-137.1, tip_r=471.2, width=99.7, notch=0.4219, point=0.45, mount="socket", clip_r=345.0, socket_dx=4.0, quill=2.5),
    dict(group="hand", r_root=400.0, tip_x=-74.3, tip_r=498.9, width=79.2, notch=0.5, point=0.45, mount="socket", clip_r=352.0, socket_dx=10.0, quill=2.5),
]
COVERT = dict(r0=30.0, r1=465.0, depth_arm=14.0, depth0=40.0, depth1=22.0, tuck=4.0)
                                  # covert film (the simulator draws coverts over the feather roots):
                                  # 25 um PET bonded under the leading-edge panels' trailing edge
                                  # from r0 (a depth_arm strip along the arm, widening to depth0
                                  # over blade 4's root and across the bend) to the spar end,
                                  # then film-to-film over the socketed blades to r1; depth behind the
                                  # panel tapering depth0 -> depth1. Closes the gaps between the
                                  # blade roots at the bend and round the spar-end fitting (DESIGN.md 6.3)
FILM_RESHAPE_MM = 20.0           # a blade root this far (span) outboard of its drawn feather root gets the drawn proportions
VANE_QUILL_FRAC = 0.45            # vane width at the root / full width (visual: quill=0.45)
HAND_LAYER_DROP = 2.0             # hand blades sit this much below the arm blades (shingled as the
                                  # drawing's primaries under its secondaries)
HAND_PANEL_END = SPAR_END_R + 18.0   # the hand leading-edge panel runs past the spar end over the
                                  # spar-end fitting (its nose closes the leading edge to the outer blade)

# Flap linkage: planar crank-rocker in the y-z plane (front view), left wing;
# the right wing is the mirror image (counter-rotating output gears).
# Synthesised by hardware/crow/calc/linkage.py:synthesise() for a first-
# harmonic amplitude of STROKE_AMP_DEG and zero mean, transmission angle
# >= 45 deg, crank gears side by side (centres +/-OUT_GEAR_Y).
ROCKER_R = 25.0                   # hinge -> conrod pin on the yoke lever
ROCKER_DELTA_DEG = 8.2            # lever angle offset from "straight inboard"
CRANK_A = 14.5                    # crank radius (crank pin in the output gear face)
CONROD_B = 47.5                   # conrod length (pin centres)
CRANK_DZ = -49.5                  # crank centre below the hinge axis
OUT_GEAR_Y = 21.0                 # crank (output gear) centre, |y| = half the gear centre distance

# Gear train (all shafts parallel to x). Ratio motor -> crank.
# Stage 1 (between the gearbox plates): steel pinion on the motor, POM gear.
# Stage 2 (in front of the front plate): steel pinion on the intermediate
# shaft drives the LEFT output gear, which drives its mirror twin (RIGHT):
# the two counter-rotate, so the wings move as mirror images.
MOD1 = 0.5
Z_MOTOR = 12
Z_STAGE1 = 96
FACE1 = 8.0
MOD2 = 1.0
Z_PINION2 = 12
Z_OUT = 42
FACE2 = 14.0
GEAR_RATIO = (Z_STAGE1 / Z_MOTOR) * (Z_OUT / Z_PINION2)    # 28.0
assert abs(Z_OUT * MOD2 / 2 - OUT_GEAR_Y) < 1e-9, "output gears must mesh at y = 0"
GEAR_EFF_STAGE = 0.95             # per spur stage (estimate, plastic/steel, greased)
LINKAGE_EFF = 0.95                # crank-rocker + hinge bearings (estimate)

# Gearbox layout in the y-z plane (mm). Output gear L at (OUT_GEAR_Y, CRANK_Z).
INTER_ANGLE_DEG = 115.0           # intermediate shaft seen from output gear L
MOTOR_ANGLE_DEG = 140.0           # motor seen from the intermediate shaft
# Plates (redesign): rear 2 mm G10 moved back 2.5 mm and front 2 mm carbon (was 3 mm
# printed) so the stage-1 slip-clutch stack fits between them (F11, gear_stage1.py).
# Staggered conrods (fit check, DESIGN.md 8.2): the two conrods cannot share one x slab
# (their big ends overlap at the centreline near crank 155 deg), so the LEFT conrod, its
# clevis and crank pin stay where they were and the RIGHT ones sit CONROD_STAGGER further
# forward. Left and right drive parts are therefore no longer mirror images. There are no
# crank cheeks: each crank pin is overhung from its gear boss (single-sided).
CONROD_STAGGER = 6.5              # right conrod / clevis / crank-pin end, mm ahead of the left ones
GEARBOX_X = {"rear_plate": (6.5, 8.5), "stage1": (12.0, 20.0), "front_plate": (22.0, 24.0),
             "stage2": (25.0, 39.0), "lever": (35.5, 39.5), "conrod": (40.0, 45.0),
             "lever_front": (45.5, 49.5),
             "motor": (-22.0, 6.5)}
for _k in ("lever", "conrod", "lever_front"):            # the right wing's drive slabs
    GEARBOX_X[_k + "_r"] = tuple(v + CONROD_STAGGER for v in GEARBOX_X[_k])   # 42..46, 46.5..51.5, 52..56
SHAFT_D = 5.0                     # all gearbox shafts / axles, hardened steel (silver steel)
# Output axle: ONE fixed steel axle per output gear, through the rear plate and the front
# plate into the gear hub; it ENDS at the gear's (or its boss's) front face, so it does not
# cross the conrod plane. Round 2 of the fit check (STRUCTURAL.md): 10 mm (was 5 mm, life
# 6.3 h on the right with the overhung crank pins), the hub bearings 6800ZZ (10 x 19 x 5,
# C0r 840 N; were F695ZZ, C0r 430 N). The RIGHT gear, whose pin overhangs further (staggered
# conrod), has a forward hub boss (x 39 .. 45.5, in front of the gear, behind its conrod)
# with a PAIR of 6800ZZ at the front: its front support moves 4 mm forward and is shared.
OUTPUT_AXLE_D = 10.0
OUTPUT_AXLE_ID = 6.0               # bored through (hollow): 28 g for the pair instead of 44 g solid
OUTPUT_AXLE_X = (GEARBOX_X["rear_plate"][0], GEARBOX_X["stage2"][1])     # left: 6.5 .. 39 -> 32.5 mm
GEAR_OUT_BOSS_R_X = (GEARBOX_X["stage2"][1], GEARBOX_X["conrod_r"][0] - 1.0)   # right gear's forward boss 39 .. 45.5
OUTPUT_AXLE_X_R = (GEARBOX_X["rear_plate"][0], GEAR_OUT_BOSS_R_X[1])     # right: 6.5 .. 45.5 -> 39 mm
OUT_BRG_X = {"L": ((25.0, 30.0), (34.0, 39.0)),                          # (rear, front) bearing x spans
             "R": ((25.0, 30.0), (35.5, 45.5))}                          # right front: two 6800ZZ side by side
OUT_BRG_FRONT_N = {"L": 1, "R": 2}
# The 96 T stage-1 gear (tip radius 24.5 mm) runs between the plates with its tips 2.5 mm
# from the LEFT output axle's centre line (centre distance 27 mm): the 5 mm axle cleared it,
# the 10 mm one does not (2.44 mm overlap, round 2 of the fit check). The left axle has a
# FLAT facing the intermediate shaft, ground 1.4 mm from its axis over the gear's face
# width + 1 mm each side (1.1 mm running clearance to the tips); it is solid there (the 6 mm
# bore is blind from both ends, 0.5 mm short of the flat). structural.py checks the section.
OUTPUT_AXLE_FLAT_L = dict(x=(GEARBOX_X["stage1"][0] - 1.0, GEARBOX_X["stage1"][1] + 1.0), c=1.4)
OUTPUT_AXLE_SOLID_L = (OUTPUT_AXLE_FLAT_L["x"][0] - 0.5, OUTPUT_AXLE_FLAT_L["x"][1] + 0.5)
# intermediate shaft: ends flush with the stage-2 pinion's front face (pinion bonded on the
# DD flats), 1 mm behind the left conrod, whose shank sweeps over it (it ran to x = 40, the
# conrod's rear face: zero running clearance)
INTER_SHAFT_X = (GEARBOX_X["rear_plate"][0] - 1.0, GEARBOX_X["stage2"][1])   # 5.5 .. 39 -> 33.5 mm

# --- structural redesign (STRUCTURAL.md section 1: targets; section 4: changes) ---------
# Design targets (STRUCTURAL.md 1). Static SF on the worst case, fatigue life on the
# usage spectrum, bearings vs their catalogue static rating C0r.
TARGET_SF = 1.5                   # parts with medium/high-confidence data, loads in-plane
TARGET_SF_LOW_CONF = 2.0          # low-confidence data (from memory) or loaded across print layers
TARGET_SF_BEARING = 1.5           # C0r / peak radial load (flight AND one-off static cases)
TARGET_LIFE_H = 30.0              # flight hours on the usage spectrum (STRUCTURAL.md 1: why 30 h)
CLUTCH_MARGIN = 1.25              # functional: slip torque >= 1.25 x the flight peak crank torque (not a strength target)

# Bearings (catalogue designations; ratings in calc/materials.py BEARINGS, NSK pages opened).
YOKE_BRG = "F695ZZ"               # flap hinge, both ends of each yoke: 5 x 13 x 4, flanged
OUT_BRG = "6800ZZ"                # output gear hubs (no crank cheek): 10 x 19 x 5; 2 on the left gear, 3 on the right (OUT_BRG_X)
ROD_BRG = "F695ZZ"                # conrod eyes: 5 x 13 x 4, flanged (694 C0r 345 N too low for the gust)
SPAR_BRG = "6800ZZ"               # spar root (pitch): 10 x 19 x 5 (candidate B; was MR148ZZ 8 x 14 x 4)
INTER_BRG = "MR105ZZ"             # intermediate shaft: 5 x 10 x 4
BRG_DIMS = {"F695ZZ": (5.0, 13.0, 4.0, 15.0, 1.0), "F685ZZ": (5.0, 11.0, 5.0, 12.5, 1.0),
            "694ZZ": (4.0, 11.0, 4.0, None, None), "MR148ZZ": (8.0, 14.0, 4.0, None, None),
            "MR105ZZ": (5.0, 10.0, 4.0, None, None), "6800ZZ": (10.0, 19.0, 5.0, None, None)}      # d, D, B, flange D, flange width (mm)
SPAR_BRG_SPACING = 24.0           # mm between the two spar-root bearing centres (was 16; F5)

# Pins: hardened steel dowels, 4 mm in the linkage (was 3 mm pressed into plastic).
LINK_PIN_D = 5.0                  # crank pin and lever pin (5 mm: F695 bore; lever-pin bearing in the cheeks)
CRANK_PIN_SLEEVE = None           # 5 mm pin pressed + bonded straight into the full-face PA-CF boss (it does not turn there)
LEVER_PIN_LEN = 16.0              # through both clevis cheeks (35.5 .. 49.5; right 42 .. 56) + 1 mm each side
# Crank pins, overhung (single-sided): pressed + bonded through the full 14 mm gear boss from
# its rear face (25) and ending flush with the conrod's front face (the conrod bearing's
# inner race is bonded on the pin). Left 25 .. 45, right 25 .. 51.5 (it passes the left
# conrod's slab beside the centreline: see conrod.BIG_EYE_R).
CRANK_PIN_LEN = {"L": GEARBOX_X["conrod"][1] - GEARBOX_X["stage2"][0],
                 "R": GEARBOX_X["conrod_r"][1] - GEARBOX_X["stage2"][0]}          # 20, 26.5 mm
HINGE_STUB_LEN = (19.0, 15.0)     # rear (front plate 21 .. 40), front (front frame 94 .. 109)

# F1 flap spring: ONE centring spring between the two yokes, on a horn pointing down
# from each yoke (horn pins move apart / together as the wings flap:
# d = 2 (HINGE_Y + a sin phi)). Push or pull compresses the same music-wire
# compression spring. Small preload so there is no slack at the neutral.
# Round 2 of the fit check (DESIGN.md 5.6, 8.2): the old cartridge (a 19 mm carbon tube
# bonded to the LEFT pin, its plunger on the right) moved +/- 5 mm with the left pin and
# its cap, tube and plunger ran into the yoke beams (the 63 mm tube the spring needed did not
# fit between the beams at all: only 42 mm was drawn). It is now a PUSH-PULL cartridge: the
# coil and its two washers float on the centre line (they never move in y, the wings being
# mirror images) and each pin drives a slender steel rod through its yoke's horn slot: the
# left rod is a 3.5 x 2.6 steel tube, the right a 2.5 mm rod running inside it; each rod
# pushes the washer on its own side and pulls the far one (tube collars, cross pins of the
# inner rod in two slots of the tube), so the coil is compressed whether the pins approach
# or separate. The coil sits clear of the beams; only the rods and the eye ends enter them.
FLAP_HORN_R = 9.0                 # a: hinge axis -> cartridge pin (down)
FLAP_HORN_X = (82.5, 92.5)        # horn lugs on the yoke beam (3 mm lugs either side of the 3.9 mm eye)
FLAP_PIN_D = 3.0                  # cartridge eye pins (hardened steel), double shear in the horn lugs
FLAP_SPRING_PHI0_DEG = -8.6       # neutral flap angle (spring at its preload): offsets mean lift
FLAP_SPRING = dict(wire_d=2.5, coil_D=16.0, n_active=8.0, n_total=10.0,   # mm, mean coil D (coil OD 18.5)
                   preload_mm=1.0, material="music wire (ASTM A228 class), ends closed and ground")
FLAP_ROD_TUBE = (3.5, 2.6)        # left push-pull rod: steel tube OD, ID
FLAP_ROD_WIRE_D = 2.5             # right push-pull rod: steel rod inside the tube, M2.5 thread into its eye
FLAP_WASHER = (18.0, 1.0)         # steel washers either end of the coil: OD, thickness
FLAP_EYE = dict(t=3.9, r=4.0, neck_d=5.5, neck=(5.6, 9.5))   # eye ends (7075): thickness across the pin,
                                  # boss radius; the left one's neck (round, 5.6 .. 9.5 mm off the pin, outside
                                  # the horn lugs' r 5 bosses) holds the tube, bonded + 1 mm cross pin; the right
                                  # eye has no neck (its rod is screwed M2.5 into the boss up to the pin)

# F12 flap-rate cap and ESC current limit (CONTROL.md): throttle never commands more
# than F_FLAP_CAP; the ESC limits the motor current.
F_FLAP_CAP = 5.6                  # Hz (candidate-B cruise 4.62 Hz + 21 %; unchanged)
ESC_I_LIMIT_A = 22.0              # A motor current (was 15 on the old 2S motor; drivetrain_td.py)
# F11 slip clutch: the stage-1 gear is NOT keyed; it runs free on the DD shaft, clamped
# between two fibre washers and two DD-keyed steel washers by a disc-spring stack, the
# whole stack held between two e-clips in shaft grooves (axial force internal to the
# shaft: no axial load on the MR105s). Rear of the gear (8.5 .. 12): e-clip, disc
# springs, DD washer, fibre washer; front (20 .. 22): fibre washer, DD washer, e-clip.
CLUTCH = dict(mu=0.25, r_in=8.0, r_out=14.0, faces=2,       # friction ring radii (mm) on the gear web
              slip_torque_crank_Nm=5.6)                     # set on the bench (BUILD.md, B13); was 3.6 (slipped in the candidate-B gust)
INTER_SHAFT_FLATS = 2             # DD shaft: two 0.5 mm flats (F10)

# Glide lock (drawn in the CAD now): 2 mm steel pin through a guide in the front
# plate into a hole in the LEFT output gear's rear face at r = LOCK_R.
LOCK_R = 17.0
LOCK_PIN_D = 2.0
LOCK_ENGAGE = 4.0                 # mm into the gear

# Blade twist: spring wire one step up from the strength minimum (F8); hard stops
# on each clip at TWIST_STOP_FACTOR x the design twist (the springs never see more).
TWIST_WIRE_STEP_MM = 0.1
TWIST_STOP_FACTOR = 1.5

# Motor (sized with calc/drivetrain_td.py, DESIGN.md 5.5): 2308-class outrunner, 1450 Kv,
# on 3S. Constants from the maker's datasheet page (opened 2026-12-09, materials.SOURCES
# "tmotor_at2308"): Kv 1450, internal resistance 90 mOhm, idle current 0.8 A at 10 V,
# 47 g with cable, 4 mm shaft, 250 W / 23 A for 180 s, 12N14P.
MOTOR_KV = 1450.0
MOTOR_KT = 60.0 / (2.0 * math.pi * MOTOR_KV)         # N m / A (= V s / rad): 6.59e-3
MOTOR_R_OHM = 0.090               # datasheet internal resistance
MOTOR_I0_A = 0.8                  # datasheet idle current at 10 V
MOTOR_G = 47.0                    # datasheet, with cable
MOTOR_SHAFT_D = 4.0               # datasheet
MOTOR_ROTOR_J = 6.0e-6            # kg m^2 rotor + pinion (ESTIMATE: ~20 g bell at r ~13 mm + magnets)
MOTOR_RATING = dict(peak_180s_A=23.0, peak_180s_W=250.0, surface_temp_full_throttle_3min_C=53.0,
                    test_50pct_A=5.78, test_100pct_A=19.07,
                    source="tmotor_at2308 (datasheet page; temperature with an 8x6 propeller)")
# Required envelope (if another motor is bought): Kv 1300-1600 on 3S with N = 28, R <= 0.12 ohm,
# I0 <= 1 A, >= 20 A for 3 min, <= 50 g (DESIGN.md 5.5).
ESC_EFF = 0.93
ESC_R_OHM = 0.015                 # ESC on-resistance + motor leads (estimate)
BATTERY_CELLS = 3
BATTERY_V_NOM = 11.1              # 3S
BATTERY_V_LOADED = 11.4           # open-circuit voltage at mid-discharge, 3.8 V/cell (estimate)
BATTERY_R_OHM = 0.06              # pack + XT30 + leads (estimate, kept from the 650 mAh 45C estimate: the
                                  # 120C rating of the chosen pack is not used to lower it)
BATTERY_MAH = 600.0               # chosen pack: flat 3S 600 mAh 120C LiPo with an XT30 lead (maker's data)
BATTERY_G = 53.0                  # maker's mass, +/- 5 g
BATTERY_DIMS = (74.0, 24.0, 12.0)  # mm, length (along x) x width x thickness, maker's tolerance 1-5 mm
BATTERY_LEAD_KEEPOUT = 12.0       # mm past one end of the pack for the lead exit and its bend
BATTERY_USABLE = 0.80             # usable fraction of the rated capacity
AVIONICS_SERVO_A = 1.0            # at 5 V: FC, receiver, GPS, airspeed + 6 servos in cruise (estimate)
BEC_V = 5.0
DRIVE_MARGIN_TARGET = 1.5         # aero power available at the 5.6 Hz cap / cruise aero power (DESIGN.md 5.5)

# (No fold drive: the rigid wing has no wrist, so the output gears carry no eccentric and
#  the front plate no cable anchors.)

# Tail
TAIL_PIVOT_X = -112.0             # tail pitch hinge (y axis) station
TAIL_PIVOT_Z = 4.0
# Tail fan: the simulated crow's drawn tail (ornizoo/visuals.py _shingle_tail): 6 blades
# evenly spread +/-22 deg, outer blades 12 % shorter (length L (1 - 0.12 f^2)), width
# 1.7 x the tip spacing 2 L sin(22 deg)/5. The hardware keeps that shape and scales L so
# the fan has the simulator's (aerodynamic) area h_area at tail_fan = 1; the drawn tail
# (L = 0.19 x body length) has 0.59 x that area (DESIGN.md 6.6: recommended
# visual.proportions.tail = 1.3 so the two agree). tail_fan then changes the spread.
TAIL_VIS_SPREAD_DEG = 22.0
TAIL_VIS_SHORTEN = 0.12
TAIL_VIS_WIDTH_K = 1.7
TAIL_VIS_LEN = 190.0              # drawn tail blade length (0.19 x 1.0 x body 0.45 m / 0.45), mm
FIN_HEIGHT = 120.0                # ventral all-moving fin (rudder)

# Electronics placement (x, y, z of each part's centre, mm) -- tuned so the
# computed CG lands on the model's CoM (0, 0, 0); see calc/massbudget.py.
BATTERY_X = -68.0                 # pack centre: the 74 mm pack spans x -105 .. -31 at its aft stop (its aft end
                                  # where the old 54 mm pack's was: further aft the rudder servo swings at
                                  # elevator -30, cad/fit.py); the XT30 lead leaves the FRONT end (keep-out
                                  # -31 .. -19, under the deck's front edge, towards the ESC lead run)
BATTERY_Z = -17.6                 # under the avionics deck: the 12 mm pack's top face against the deck plate's
                                  # underside (DECK_Z - 1.6 = -11.6)

# Materials (g/cm^3) and print settings used for printed-part masses.
DENSITY = {"PLA": 1.24, "PETG": 1.27, "LW-PLA": 0.54, "TPU": 1.21, "PA-CF": 1.10,
           "CF-plate": 1.55, "G10": 1.85, "AL-6061": 2.70, "AL-7075": 2.81, "steel": 7.85}
# Structural redesign (STRUCTURAL.md, candidate-B wing): the parts that could not reach
# the 30 h life target in printed plastic are machined / bought in metal.
PART_MATERIAL = dict(yoke="AL-7075",         # machined 7075-T6 (was PA-CF)
                     splice="AL-7075",       # spar splice at the bend, machined 7075-T6
                     fitting="AL-7075",      # spar-end fitting (quill sockets), machined 7075-T6
                     gear_out="AL-7075",
                     conrod="AL-7075",       # machined 7075-T6 (was PA-CF: eye lug life ~7 h)     # 42T m1 output gears, 7075-T6 hobbed, hard anodised (was PA-CF)
                     gear_stage1="AL-7075")  # 96T m0.5, 7075-T6 hard anodised, 1.2 mm web (was POM; steel
                                             # passes too but weighs 39 g instead of ~14 g)
# Servos (incidence x2, elevator): 3-4 kg cm class digital metal-gear (was 2 kg cm, 9 g)
SERVO_RATED_KGCM = 3.5
SERVO_G = 13.0                    # typical 12-14 g class (estimate)
# CF-plate / G10: sheet parts cut (CNC routing service or by hand from a 1:1
# template) from 3 mm / 2 mm quasi-isotropic carbon or glass-epoxy sheet; their
# mass is the full CAD volume (no infill). Densities: memory_cfrp / typical G10.
# LW-PLA density is the foamed value at ~230 C flow-reduced printing (vendor
# range 0.4-0.7, estimate). Effective solid fraction of an FDM part with the
# stated walls/infill is estimated per part in cad/parts/*.py (FILL).

CRANK_Z = HINGE_Z + CRANK_DZ      # -29.5


def gear_centres() -> dict:
    """(y, z) of every gearbox shaft, left output gear at +y."""
    out_l = (OUT_GEAR_Y, CRANK_Z)
    c2 = (Z_PINION2 + Z_OUT) * MOD2 / 2
    a = math.radians(INTER_ANGLE_DEG)
    inter = (out_l[0] + c2 * math.cos(a), out_l[1] + c2 * math.sin(a))
    c1 = (Z_MOTOR + Z_STAGE1) * MOD1 / 2
    b = math.radians(MOTOR_ANGLE_DEG)
    motor = (inter[0] + c1 * math.cos(b), inter[1] + c1 * math.sin(b))
    return {"out_l": out_l, "out_r": (-OUT_GEAR_Y, CRANK_Z), "inter": inter, "motor": motor}
