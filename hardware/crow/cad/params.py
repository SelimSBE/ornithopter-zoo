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
MASS_TARGET_G = 1000.0 * MODEL["mass"]              # 400 g
HINGE_X = 1000.0 * _W["root"][0]                    # 30 mm ahead of the CoM
HINGE_Y = 1000.0 * _W["root"][1]                    # 40 mm either side
HINGE_Z_MODEL = 1000.0 * _W["root"][2]              # 0 in the yaml (see HINGE_Z)
SEMI_SPAN = 1000.0 * _W["span"]                     # 435 mm hinge -> tip
MEAN_CHORD = 1000.0 * _W["chord"]                   # 220 mm
TAPER = float(_W["taper"])                          # 0.6
ROOT_CHORD = 2.0 * MEAN_CHORD / (1.0 + TAPER)       # 275 mm (linear planform)
TIP_CHORD = ROOT_CHORD * TAPER                      # 165 mm
WINGSPAN = 2.0 * (HINGE_Y + SEMI_SPAN)              # 950 mm
WING_AREA_ONE = SEMI_SPAN * MEAN_CHORD              # mm^2, one wing (sim definition)
WRIST_FRAC = float(_W["wrist"])                     # 0.45
WRIST_R = WRIST_FRAC * SEMI_SPAN                    # 195.75 mm from the hinge
HAND_LEN = SEMI_SPAN - WRIST_R
FOLD_MAX_DEG = float(_W["fold_max_deg"])            # 60
FOLD_RATE_MAX_DEG_S = float(_W.get("fold_rate_max_deg_s", 600.0))
STROKE_PLANE_DEG = float(_W["stroke_plane_deg"])    # 90: up/down
FEATHER_NEUTRAL_DEG = float(_W["feather_neutral_deg"])   # -84
INCIDENCE_DEG = FEATHER_NEUTRAL_DEG + 90.0          # +6 deg rigging incidence
FEATHER_ROOT_GAIN = float(_W["feather_root_gain"])  # 0.3
FEATHER_TIP_GAIN = float(_W["feather_tip_gain"])    # 1.5
CAMBER_DEG = float(_W.get("camber_deg", 0.0))       # 3
STRIPS = int(MODEL["strips"])                       # 8 = one feather blade per strip

STROKE_AMP_DEG = float(MODEL["defaults"]["stroke_amp_deg"])        # 35
FEATHER_AMP_DEG = float(MODEL["defaults"]["feather_amp_deg"])      # 20
FOLD_STROKE_DEG = float(MODEL["defaults"]["fold_stroke_deg"])      # 30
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
    """Strip edges (mm from the hinge) exactly as ornizoo.kinematics lays them
    out with a wrist: n_a equal arm strips, the rest equal hand strips."""
    n_a = min(max(round(WRIST_FRAC * STRIPS), 1), STRIPS - 1)
    arm = [WRIST_R * i / n_a for i in range(n_a + 1)]
    hand = [WRIST_R + HAND_LEN * i / (STRIPS - n_a) for i in range(1, STRIPS - n_a + 1)]
    return arm + hand


N_ARM_BLADES = min(max(round(WRIST_FRAC * STRIPS), 1), STRIPS - 1)   # 4
N_HAND_BLADES = STRIPS - N_ARM_BLADES                                  # 4


def feather_gain(r: float) -> float:
    x = r / SEMI_SPAN
    return FEATHER_ROOT_GAIN + (FEATHER_TIP_GAIN - FEATHER_ROOT_GAIN) * x


# --- 2. design decisions ------------------------------------------------------------
# Printer envelope (mm): every printed part must fit (with 5 mm margin).
BED = (220.0, 220.0, 250.0)
BED_MARGIN = 5.0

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
ARM_SPAR = (8.0, 6.0)             # hinge -> wrist
HAND_SPAR = (5.0, 3.0)            # wrist -> tip
BLADE_QUILL_D = 1.0               # carbon rod per blade
BLADE_FILM_UM = 25.0              # PET (polyester) film thickness (mass: see DESIGN.md 6.3)
BLADE_OVERLAP = 0.30              # each blade is 30 % wider than its strip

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
GEARBOX_X = {"rear_plate": (8.0, 11.0), "stage1": (12.0, 20.0), "front_plate": (21.0, 24.0),
             "stage2": (25.0, 39.0), "lever": (34.0, 40.0), "conrod": (40.0, 45.0),
             "motor": (-20.0, 8.0)}
SHAFT_D = 5.0                     # all gearbox shafts / axles, hardened steel (silver steel)

# Motor: 22xx-class outrunner on 2S LiPo. Kv chosen so that f_max = 7 Hz
# needs ~80 % of the no-load speed on a nominal (7.4 V) pack.
MOTOR_KV = 2000.0
MOTOR_KT = 60.0 / (2.0 * math.pi * MOTOR_KV)         # N m / A (= V s / rad)
MOTOR_R_OHM = 0.09                # phase-to-phase winding resistance (typical 2204-2206, ~2000 Kv)
MOTOR_I0_A = 0.5                  # no-load current at ~7 V (typical)
MOTOR_ROTOR_J = 5.0e-6            # kg m^2 rotor inertia (estimate: bell ~9 g at r ~13 mm)
ESC_EFF = 0.93
BATTERY_V_NOM = 7.4               # 2S
BATTERY_MAH = 650.0
BATTERY_G = 38.0                  # typical 2S 650 mAh 25-45C pack with XT30 (estimate)
BATTERY_USABLE = 0.80             # usable fraction of the rated capacity

# Fold drive: an eccentric on each crank gear, phase-shifted so the hand
# fold peaks at mid-upstroke; push-pull cable to a horn on the hand.
FOLD_ECC = 8.0                    # eccentric pin radius on each output gear (clear of the 8 mm bearing bore)
WRIST_HORN_R = 2.0 * FOLD_ECC / math.radians(FOLD_STROKE_DEG)   # 30.6 mm: 16 mm cable stroke = 30 deg

# Tail
TAIL_PIVOT_X = -112.0             # tail pitch hinge (y axis) station
TAIL_PIVOT_Z = 4.0
TAIL_LEN = 210.0                  # blade length (root pin -> tip)
TAIL_BLADE_W = 58.0               # blade width (overlapping)
FIN_HEIGHT = 120.0                # ventral all-moving fin (rudder)

# Electronics placement (x, y, z of each part's centre, mm) -- tuned so the
# computed CG lands on the model's CoM (0, 0, 0); see calc/massbudget.py.
BATTERY_X = -75.0                 # battery slides on its tray: +/-15 mm CG trim
BATTERY_Z = -18.0                 # under the avionics deck

# Materials (g/cm^3) and print settings used for printed-part masses.
DENSITY = {"PLA": 1.24, "PETG": 1.27, "LW-PLA": 0.54, "TPU": 1.21, "PA-CF": 1.10}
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
