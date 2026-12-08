"""Tests of the simulation core: spec validation, kinematics, aerodynamics
(signs, symmetry, a brute-force reference), physics sanity checks (glide
lift, tail stability, hover lift), the command sign table, determinism,
energy accounting, battery cut-off, power governor and timing.

Run with ``pytest -s`` to see the measured numbers.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pytest

from ornizoo import (Command, ModelSpec, Simulation, SpecError, load_model, run_episode,
                     wind_tunnel)
from ornizoo.aero import RHO, plate_force
from ornizoo.cli import main as cli_main
from ornizoo.controller import COMMAND_FIELDS, PID, CommandIndex as C
from ornizoo.kinematics import euler_from_matrix, quat_from_euler
from ornizoo.sim import render_gif

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "models" / "_template"

# --- test models ------------------------------------------------------------------

# Hover type: ~19 g, two 7.5 cm wings, 30 Hz, horizontal stroke plane,
# alpha_mid = 40 deg (feather_amp = -(90 - 40)).
HOVER = {
    "name": "hover_test", "mass": 0.019,
    "body": {"length": 0.08, "radius": 0.012, "CdA": 0.0003},
    "aero": {"CL_max": 1.8, "CD_max": 3.0, "CD0": 0.08},
    "wings": [{"root": [0.0, 0.006, 0.02], "span": 0.075, "chord": 0.035, "taper": 0.8,
               "stroke_plane_deg": 0, "feather_neutral_deg": 90, "flip_sharpness": 3}],
    "limits": {"f_max": 40, "stroke_amp_max_deg": 70},
    "defaults": {"freq": 30, "stroke_amp_deg": 60, "feather_amp_deg": -50},
}

# Bird type: 400 g pigeon-like, wings beating up/down, 5 deg incidence, tail.
BIRD = {
    "name": "bird_test", "mass": 0.4,
    "body": {"length": 0.3, "radius": 0.03, "CdA": 0.002},
    "aero": {"CL_max": 1.8, "CD_max": 3.0, "CD0": 0.03},
    "wings": [{"root": [0.02, 0.03, 0.0], "span": 0.30, "chord": 0.11, "taper": 0.6,
               "stroke_plane_deg": 90, "feather_neutral_deg": -85, "flip_sharpness": 0.5}],
    "limits": {"f_max": 8, "stroke_amp_max_deg": 50},
    "defaults": {"freq": 5, "stroke_amp_deg": 35, "feather_amp_deg": 10},
    "tail": {"h_area": 0.012, "h_arm": 0.15, "v_area": 0.004, "v_arm": 0.15},
    "launch": {"speed": 12, "pitch_deg": 0},
}
BIRD_SPEED = 12.0


def make_spec(base: dict, **changes) -> ModelSpec:
    data = copy.deepcopy(base)
    for key, value in changes.items():
        data[key] = value
    return ModelSpec.from_dict(data)


def two_pairs(base: dict) -> dict:
    """Same model with a second, identical wing pair behind the first."""
    data = copy.deepcopy(base)
    front = data["wings"][0]
    rear = copy.deepcopy(front)
    front["root"][0] += 0.03
    rear["root"][0] -= 0.03
    data["wings"] = [front, rear]
    data["mass"] *= 2
    return data


def deg(x: float) -> float:
    return math.radians(x)


# --- reference implementation (slow, literal, per strip) ------------------------------

def reference_wrench(spec: ModelSpec, span, chord, normal, span_prev, dt, x, deflections):
    """Aerodynamic wrench and power computed strip by strip with explicit
    vectors, exactly as the physics brief states it. Each strip moves at the
    finite-difference velocity of its centre; the induced velocity x[7:10]
    is added to the air seen by the wing strips only."""
    a = spec.aero
    air, omega, v_ind = x[:3], x[3:6], x[7:10]
    force, torque, power = np.zeros(3), np.zeros(3), 0.0

    def plate(p, c_hat, n_hat, s_hat, v_rel, area, cd0, v_i=np.zeros(3)):
        u = air + v_i - np.cross(omega, p) - v_rel
        u = u - (u @ s_hat) * s_hat                       # drop spanwise flow
        speed = np.linalg.norm(u)
        if speed == 0:
            return np.zeros(3)
        u_c, u_n = u @ c_hat, u @ n_hat
        alpha = math.atan2(u_n, -u_c)
        cl = a.CL_max * math.sin(2 * alpha)
        cd = cd0 + (a.CD_max - cd0) * math.sin(alpha) ** 2
        lift_dir = (u_n * c_hat - u_c * n_hat) / speed
        return 0.5 * RHO * speed ** 2 * area * (cl * lift_dir + cd * u / speed)

    w = 0
    for pair in spec.wings:
        cd0 = a.CD0 if pair.CD0 is None else pair.CD0
        for side in (1, -1):
            root = np.array([pair.root[0], side * pair.root[1], pair.root[2]])
            n = spec.strips
            dr = pair.span / n
            for i in range(n):
                r = (i + 0.5) * dr
                p = root + r * span[w]
                v_rel = r * (span[w] - span_prev[w]) / dt
                df = plate(p, chord[w], normal[w], span[w], v_rel,
                           float(pair.chord_at(r)) * dr, cd0, v_ind)
                force += df
                torque += np.cross(p, df)
                power += max(0.0, -df @ v_rel)
            w += 1
    t = spec.tail
    surfaces = []
    if t.h_area > 0:  # elevator > 0: trailing edge up = leading edge down
        d = deflections[0]
        surfaces.append((t.h_arm, t.h_area, np.array([math.cos(d), 0, -math.sin(d)]),
                         np.array([math.sin(d), 0, math.cos(d)]), np.array([0, 1.0, 0])))
    if t.v_area > 0:  # rudder > 0: trailing edge left = leading edge right
        d = deflections[1]
        surfaces.append((t.v_arm, t.v_area, np.array([math.cos(d), -math.sin(d), 0]),
                         np.array([math.sin(d), math.cos(d), 0]), np.array([0, 0, 1.0])))
    for arm, area, c_hat, n_hat, s_hat in surfaces:
        p = np.array([-arm, 0.0, 0.0])
        df = plate(p, c_hat, n_hat, s_hat, np.zeros(3), area, a.CD0)
        force += df
        torque += np.cross(p, df)
    force += 0.5 * RHO * spec.body.CdA * np.linalg.norm(air) * air
    return np.concatenate((force, torque)), power


# --- spec ----------------------------------------------------------------------------

def test_template_loads():
    entry = load_model(TEMPLATE)
    spec = entry.spec
    assert spec.name == "template"
    assert spec.wing_loading > 0.3
    assert spec.substeps * spec.physics_dt == pytest.approx(1 / spec.control_rate)
    assert spec.physics_dt <= min(1e-3, 1 / (40 * spec.limits.f_max)) + 1e-12
    assert spec.defaults.feather_amp == pytest.approx(deg(-60))


@pytest.mark.parametrize("change, message", [
    ({"mass": 3.0}, "mass"),
    ({"mass": 0.0001}, "mass"),
    ({"mass": 0.001}, "wing loading"),
    ({"limits": {"f_max": 100, "stroke_amp_max_deg": 70}}, "tip speed"),
    ({"limits": {"f_max": 30, "stroke_amp_max_deg": 85}}, "stroke_amp_max_deg"),
    ({"defaults": {"freq": 50, "stroke_amp_deg": 60}}, "default freq"),
    ({"wingz": 1}, "unknown key"),
    ({"wings": []}, "1 or 2"),
])
def test_spec_validation_errors(change, message):
    with pytest.raises(SpecError, match=message):
        make_spec(HOVER, **change)


def _with(base: dict, path: str, value) -> dict:
    """Copy of ``base`` with the nested key ``path`` ("a.b.0.c") set to value."""
    data = copy.deepcopy(base)
    keys = path.split(".")
    node = data
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node.setdefault(key, {})
    node[keys[-1]] = value
    return data


# Fairness bounds that close free-performance loopholes (ornizoo/spec.py).
@pytest.mark.parametrize("base, path, value, message", [
    (HOVER, "aero.CL_max", 2.5, "aero.CL_max"),
    (HOVER, "aero.CD_max", 1.9, "aero.CD_max"),
    (HOVER, "aero.CD0", 0.01, "aero.CD0"),
    (HOVER, "wings.0.CD0", 0.0, r"wings\[0\].CD0"),
    (HOVER, "wings.0.CD0", 3.5, r"wings\[0\].CD0"),
    (HOVER, "body.CdA", 1e-6, "body.CdA"),
    (HOVER, "body.radius", 0.002, "density"),
    (HOVER, "body.inertia", [1e-7, 1e-7, 2e-7], "inertia"),
    (HOVER, "wings.0.root", [0.0, 0.006, 0.3], "half the body length"),
    (HOVER, "limits.stroke_offset_max_deg", 120, "stroke_offset_max_deg"),
    (HOVER, "control_rate", 2000, "control_rate"),
    (HOVER, "actuator_tau", 0.001, "actuator_tau"),
    (HOVER, "launch", {"pitch_deg": 45}, "launch.pitch_deg"),
    (BIRD, "tail.h_area", 0.2, "tail area"),
    (BIRD, "tail.h_arm", 2.0, "tail.h_arm"),
    (BIRD, "tail.elevator_max_deg", 120, "elevator_max_deg"),
])
def test_spec_fairness_bounds(base, path, value, message):
    with pytest.raises(SpecError, match=message):
        ModelSpec.from_dict(_with(base, path, value))


def test_spec_launch_speed_tied_to_cruise_speed():
    # BIRD launches at 12 m/s; cruise_speed defaults to the launch speed.
    assert make_spec(BIRD).cruise_speed == 12.0
    ModelSpec.from_dict(_with(BIRD, "cruise_speed", 10.0))          # 12 <= 1.2 * 10
    with pytest.raises(SpecError, match="1.2 x"):
        ModelSpec.from_dict(_with(BIRD, "cruise_speed", 9.0))       # 12 > 10.8
    with pytest.raises(SpecError, match="launch.speed"):            # a hoverer cannot launch
        ModelSpec.from_dict(_with(_with(HOVER, "cruise_speed", 0.0), "launch", {"speed": 3.0}))
    # Starter-model coefficients and the documented examples are inside the bounds.
    ModelSpec.from_dict(_with(HOVER, "body.inertia", [2e-5, 2e-5, 4e-5]))
    for name in ("hummingbird", "dragonfly", "crow"):
        assert load_model(ROOT / "models" / name).spec.name == name


def test_folder_name_must_match_spec_name(tmp_path):
    import shutil
    folder = tmp_path / "moth"
    shutil.copytree(TEMPLATE, folder)               # name: template
    with pytest.raises(SpecError, match="must be the folder name 'moth'"):
        load_model(folder)
    yaml_path = folder / "model.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8").replace(
        "name: template", "name: moth"), encoding="utf-8")
    assert load_model(folder).spec.name == "moth"
    shutil.copytree(TEMPLATE, tmp_path / "_scratch")  # '_' folders are not ranked: exempt
    assert load_model(tmp_path / "_scratch").spec.name == "template"


def test_spec_rejects_three_pairs_and_bad_geometry():
    data = copy.deepcopy(HOVER)
    data["wings"] = data["wings"] * 3
    with pytest.raises(SpecError, match="1 or 2"):
        ModelSpec.from_dict(data)
    data = copy.deepcopy(HOVER)
    data["wings"][0]["span"] = -0.1
    with pytest.raises(SpecError, match="span"):
        ModelSpec.from_dict(data)


def test_inertia_estimate():
    spec = make_spec(HOVER)
    ixx, iyy, izz = spec.inertia
    assert ixx == pytest.approx(spec.mass * (0.12 * spec.wingspan) ** 2)
    assert iyy == pytest.approx(spec.mass * (0.25 * spec.body.length) ** 2)
    assert izz == pytest.approx(ixx + iyy)


# --- kinematics ----------------------------------------------------------------------

def test_wing_frames_orthonormal_and_mirrored():
    sim = Simulation(make_spec(HOVER))
    kin = sim.kin
    rng = np.random.default_rng(1)
    cmd = sim._defaults + rng.normal(0, 0.1, len(COMMAND_FIELDS))
    span, chord, normal = kin.frames(*kin.angles(rng.uniform(0, 6, 7), np.tile(cmd, (7, 1))))
    for a in (span, chord, normal):
        assert np.allclose(np.linalg.norm(a, axis=-1), 1)
    assert np.allclose((span * chord).sum(-1), 0)
    assert np.allclose((span * normal).sum(-1), 0)
    assert np.allclose((chord * normal).sum(-1), 0)
    # n_hat = side * (c_hat x s_hat)
    assert np.allclose(normal, kin.side[:, None] * np.cross(chord, span))
    # A symmetric command gives mirror-image wings (y flips sign).
    sym = sim._defaults.copy()
    span, chord, normal = kin.frames(*kin.angles(0.7, sym))
    mirror = np.array([1, -1, 1])
    for a in (span, chord, normal):
        assert np.allclose(a[1], a[0] * mirror)


def test_stroke_angle_moves_tips_forward_or_up():
    for base, axis in ((HOVER, 0), (BIRD, 2)):
        sim = Simulation(make_spec(base))
        span_0 = sim.kin.frames(*sim.kin.angles(0.0, sim._defaults))[0]
        span_1 = sim.kin.frames(*sim.kin.angles(0.3, sim._defaults))[0]  # phi increased
        assert np.all(span_1[:, axis] > span_0[:, axis])  # both tips move to +t


# --- aerodynamics -------------------------------------------------------------------

def test_plate_force_sign_conventions():
    k = 0.5 * RHO  # unit area
    cl_max, cd0, cd_max = 1.8, 0.05, 3.0
    coeffs = (-2 * cl_max * k, cd0 * k, (cd_max - cd0) * k)
    speed = 10.0
    # Air from the leading edge at small positive alpha: force mostly +n.
    alpha = deg(8)
    u_c, u_n = -speed * math.cos(alpha), speed * math.sin(alpha)
    f_c, f_n = plate_force(u_c, u_n, *coeffs)
    assert f_n > 0 and abs(f_n) > 5 * abs(f_c)
    # Lift (perpendicular to u) and drag (along u) magnitudes.
    u_hat = np.array([u_c, u_n]) / speed
    lift_hat = np.array([u_n, -u_c]) / speed
    f = np.array([f_c, f_n])
    q = k * speed ** 2
    assert f @ lift_hat == pytest.approx(q * cl_max * math.sin(2 * alpha))
    assert f @ u_hat == pytest.approx(q * (cd0 + (cd_max - cd0) * math.sin(alpha) ** 2))
    # alpha = 0: pure drag along the air velocity (towards the trailing edge).
    f_c, f_n = plate_force(-speed, 0.0, *coeffs)
    assert f_c == pytest.approx(-q * cd0) and f_n == pytest.approx(0)
    # alpha = 90 deg: no lift, CD_max along the flow.
    f_c, f_n = plate_force(0.0, speed, *coeffs)
    assert f_c == pytest.approx(0) and f_n == pytest.approx(q * cd_max)
    # Negative alpha mirrors the force.
    f_c2, f_n2 = plate_force(-speed * math.cos(alpha), -speed * math.sin(alpha), *coeffs)
    assert f_n2 < 0 and f_c2 == pytest.approx(plate_force(u_c, u_n, *coeffs)[0])


@pytest.mark.parametrize("base", [HOVER, BIRD, two_pairs(HOVER)])
def test_engine_matches_brute_force_reference(base):
    """The vectorised engine equals the literal per-strip formulas."""
    spec = make_spec(base)
    sim = Simulation(spec)
    rng = np.random.default_rng(3)
    target = np.clip(sim._defaults + rng.normal(0, 0.1, len(COMMAND_FIELDS)), sim._lo, sim._hi)
    cmd0, span_prev = sim._cmd.copy(), sim._span_prev.copy()
    plan = sim._plan(target, sim.substeps)
    decay = math.exp(-sim.dt / spec.actuator_tau)
    for k in range(sim.substeps):
        x = np.concatenate((rng.normal(0, 3, 3), rng.normal(0, 4, 3), [1.0],
                            rng.normal(0, 1, 3)))
        wrench, power, _ = sim.aero.wrench(plan, k, x, sim.dt)

        span, chord = sim._plan_span[k], sim._plan_chord[k]
        normal = sim.kin.side[:, None] * np.cross(chord, span)
        filtered = target + (cmd0 - target) * decay ** (k + 1)   # actuator filter
        ref, ref_power = reference_wrench(spec, span, chord, normal, span_prev, sim.dt, x,
                                          filtered[[C.ELEVATOR, C.RUDDER]])
        span_prev = span
        assert np.allclose(wrench, ref, rtol=1e-9, atol=1e-12), (wrench, ref)
        assert power == pytest.approx(ref_power, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("base", [HOVER, BIRD])
def test_symmetric_command_gives_no_lateral_force_roll_or_yaw(base):
    spec = make_spec(base)
    airspeed = (BIRD_SPEED, 0, -1.0) if base is BIRD else (0.3, 0, -0.2)
    r = wind_tunnel(spec, airspeed=airspeed, omega=(0, 0.7, 0))
    scale = spec.mass * 9.81
    assert abs(r.force[1]) < 1e-12 * scale
    assert abs(r.torque[0]) < 1e-12 * scale and abs(r.torque[2]) < 1e-12 * scale
    # And a left/right differential is exactly mirrored by its opposite.
    plus = wind_tunnel(spec, Command(feather_bias_diff=deg(5), stroke_amp_diff=deg(4)),
                       airspeed=airspeed)
    minus = wind_tunnel(spec, Command(feather_bias_diff=deg(-5), stroke_amp_diff=deg(-4)),
                        airspeed=airspeed)
    mirror = np.array([1, -1, 1])
    assert np.allclose(plus.force, minus.force * mirror, atol=1e-12)
    assert np.allclose(plus.torque, minus.torque * -mirror, atol=1e-12)


# --- validation 2: fixed-wing glide ----------------------------------------------------

def bird_glide(spec, alpha_deg, **kw):
    """Wind-tunnel test with the wings held still at mid-stroke."""
    a = deg(alpha_deg)
    airspeed = (BIRD_SPEED * math.cos(a), 0.0, -BIRD_SPEED * math.sin(a))
    return wind_tunnel(spec, Command(freq=0.0, stroke_amp=0.0, feather_amp=0.0),
                       airspeed=airspeed, **kw), a


def test_glide_lift_matches_flat_plate_theory():
    """Blade-element check of the 2D flat plate (induced flow off; the finite
    wing is validated in test_mechanisms.py)."""
    spec = make_spec(BIRD)
    incidence = 90 + spec.wings[0].feather_neutral_deg  # 5 deg
    q = 0.5 * RHO * BIRD_SPEED ** 2
    cl_max = spec.aero.CL_max
    for alpha_deg in (0.0, 3.0, 6.0):
        r, a = bird_glide(spec, alpha_deg, induced=False)
        lift_dir = np.array([math.sin(a), 0, math.cos(a)])  # perpendicular to the flow
        lift = r.force @ lift_dir
        expected = q * (spec.wing_area * cl_max * math.sin(2 * (a + deg(incidence)))
                        + spec.tail.h_area * cl_max * math.sin(2 * a))
        print(f"\nglide alpha={alpha_deg:.0f} deg: lift {lift:.4f} N, flat-plate theory "
              f"{expected:.4f} N, weight {r.weight:.3f} N, power {r.power:.2e} W")
        assert lift == pytest.approx(expected, rel=0.01)
        assert r.power == 0.0


def test_tail_gives_restoring_pitch_moment_and_damping():
    spec = make_spec(BIRD)
    no_tail = make_spec(BIRD, tail={"v_area": 0.004, "v_arm": 0.15})
    up, _ = bird_glide(spec, 4.0)
    up_bare, _ = bird_glide(no_tail, 4.0)
    level, _ = bird_glide(spec, 0.0)
    level_bare, _ = bird_glide(no_tail, 0.0)
    # Tail contribution to dM/dalpha: positive torque_y = nose DOWN = restoring.
    tail_moment = (up.torque[1] - up_bare.torque[1]) - (level.torque[1] - level_bare.torque[1])
    print(f"\ntail pitch moment for +4 deg alpha: {tail_moment:+.4f} N m (nose down)")
    assert tail_moment > 0
    # Pitch damping: pitching nose up (omega_y < 0) gives a nose-down moment.
    pitching, _ = bird_glide(spec, 0.0, omega=(0, -1.0, 0))
    assert pitching.torque[1] - level.torque[1] > 0
    # Elevator up (> 0) gives a nose-up moment (torque_y < 0).
    r = wind_tunnel(spec, Command(freq=0.0, stroke_amp=0.0, elevator=deg(5)),
                    airspeed=(BIRD_SPEED, 0, 0))
    r0 = wind_tunnel(spec, Command(freq=0.0, stroke_amp=0.0), airspeed=(BIRD_SPEED, 0, 0))
    assert r.torque[1] < r0.torque[1]


# --- validation 3: hover lift -------------------------------------------------------------

def test_hover_produces_weight_scale_lift_with_no_side_effects():
    spec = make_spec(HOVER)
    r = wind_tunnel(spec, cycles=20)
    w = r.weight
    # The wake: the induced velocity is the momentum-theory hover value for
    # the thrust produced, and it costs lift against the blade-element value.
    v_h = math.sqrt(r.force[2] / (2 * RHO * Simulation(spec).induced.area))
    no_wake = wind_tunnel(spec, cycles=20, induced=False)
    print(f"\nhover induced velocity {-r.induced[2]:.3f} m/s, momentum theory {v_h:.3f} m/s; "
          f"lift without induced flow {no_wake.force[2] / w:.2f} x weight")
    assert -r.induced[2] == pytest.approx(v_h, rel=0.1)
    assert 0.6 < r.force[2] / no_wake.force[2] < 0.9
    print(f"\nhover 30 Hz, 60 deg amplitude, alpha_mid 40 deg: Fz = {r.force[2]:.4f} N "
          f"({r.force[2] / w:.2f} x weight), Fx = {r.force[0]:+.2e} N, Fy = {r.force[1]:+.1e} N, "
          f"torque = {r.torque} N m, power = {r.power:.3f} W ({r.power / spec.mass:.0f} W/kg)")
    assert 0.6 < r.force[2] / w < 1.2
    assert abs(r.force[0]) < 0.02 * w and abs(r.force[1]) < 1e-9 * w
    arm = spec.wingspan
    assert np.all(np.abs(r.torque) < 0.01 * w * arm)
    # Lift grows with frequency, roughly as f^2 (below the power limit).
    slower = wind_tunnel(spec, Command(freq=25.0), cycles=20)
    assert slower.force[2] / r.force[2] == pytest.approx((25 / 30) ** 2, rel=0.05)


# --- validation 3b: sign table ---------------------------------------------------------------

# (field, increment, {component: expected sign}) for each model type, for the
# dominant effects (weak or operating-point-dependent ones are not asserted).
# Components: Fx Fy Fz (body force), Tx Ty Tz (body torque). These are the
# signs documented in the Command docstring.
SIGN_TABLE_HOVER = [
    ("freq", 2.0, {"Fz": +1}),
    ("stroke_amp", deg(5), {"Fz": +1}),
    ("stroke_amp_diff", deg(5), {"Tx": +1}),
    ("stroke_offset", deg(5), {"Ty": -1}),
    ("feather_amp", deg(5), {"Fz": +1}),
    ("feather_amp_diff", deg(5), {"Tx": +1}),
    ("feather_bias", deg(5), {"Fx": -1, "Ty": -1}),
    ("feather_bias_diff", deg(5), {"Tz": +1}),
    ("stroke_plane", deg(5), {"Fx": -1, "Ty": -1}),
    ("fore_aft_amp_diff", deg(5), {"Ty": -1}),
]
SIGN_TABLE_BIRD = [
    ("freq", 1.0, {"Fx": +1}),
    ("stroke_amp", deg(5), {"Fx": +1, "Fz": -1}),
    ("stroke_amp_diff", deg(5), {"Tz": -1}),
    ("stroke_offset", deg(5), {"Fz": -1}),
    ("stroke_offset_diff", deg(5), {"Fy": -1}),
    ("feather_amp", deg(5), {"Fx": -1}),
    ("feather_amp_diff", deg(5), {"Tz": +1}),
    ("feather_bias", deg(5), {"Fz": +1, "Ty": -1}),
    ("feather_bias_diff", deg(5), {"Tx": +1, "Tz": +1}),
    ("stroke_plane", deg(5), {"Fz": +1, "Ty": -1}),
    ("elevator", deg(5), {"Ty": -1, "Fz": -1}),
    ("rudder", deg(5), {"Tz": +1, "Fy": -1}),
]
COMPONENTS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


def measure_sign_row(base, field, delta, airspeed):
    data = two_pairs(base) if field == "fore_aft_amp_diff" else base
    spec = make_spec(data)
    r0 = wind_tunnel(spec, airspeed=airspeed, cycles=10)
    r1 = wind_tunnel(spec, Command(**{field: getattr(spec.defaults, field) + delta}),
                     airspeed=airspeed, cycles=10)
    diff = np.concatenate((r1.force - r0.force, r1.torque - r0.torque))
    return diff, spec.mass * 9.81, spec.wingspan


@pytest.mark.parametrize("base, table, airspeed", [
    (HOVER, SIGN_TABLE_HOVER, (0.0, 0.0, 0.0)),
    (BIRD, SIGN_TABLE_BIRD, (BIRD_SPEED, 0.0, 0.0)),
])
def test_sign_table(base, table, airspeed):
    for field, delta, expected in table:
        diff, weight, span = measure_sign_row(base, field, delta, airspeed)
        scale = np.array([weight] * 3 + [weight * span] * 3)
        print(f"\n{base['name']:10s} {field:20s} " + " ".join(
            f"{c}={d / s:+.4f}" for c, d, s in zip(COMPONENTS, diff, scale)))
        for comp, sign in expected.items():
            value = diff[COMPONENTS.index(comp)] / scale[COMPONENTS.index(comp)]
            assert sign * value > 1e-3, (field, comp, value)


# --- validation 4: determinism, energy, battery, governor ------------------------------------

def gusty_wind(seed):
    rng = np.random.default_rng(seed)
    amp, freq, phase = rng.normal(0, 1, 3), rng.uniform(0.5, 2, 3), rng.uniform(0, 6, 3)
    return lambda pos, t: amp * np.sin(freq * t + phase) + 0.1 * pos


def test_same_seed_gives_bit_identical_trajectory():
    entry = load_model(TEMPLATE)
    runs = [run_episode(entry, wind=gusty_wind(7), duration=0.5, seed=7) for _ in range(2)]
    a, b = runs[0].log, runs[1].log
    for name in ("t", "pos", "vel", "euler", "power"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert runs[0].energy_used == runs[1].energy_used


def test_energy_accounting():
    entry = load_model(TEMPLATE)
    result = run_episode(entry, duration=0.5)
    log, sim = result.log, result.sim
    assert np.all(log.power >= 0)
    assert result.energy_used == pytest.approx(log.power.sum() * sim.control_dt, rel=1e-12)
    assert result.mean_power == pytest.approx(result.energy_used / result.t)
    # Matches the mean wind-tunnel power at the start of the flight (slow body;
    # no settling, so the wake builds up in the tunnel as it does in flight).
    tunnel = wind_tunnel(entry.spec, cycles=3, settle=0.0)
    early = log.power[:round(3 / 30 * entry.spec.control_rate)].mean()
    assert early == pytest.approx(tunnel.power, rel=0.1)
    # Gliding (no flapping) uses no energy.
    sim = Simulation(make_spec(BIRD))
    for _ in range(100):  # let the actuator filter settle (tau = 62 ms)
        sim.step(Command(freq=0.0, stroke_amp=0.0))
    before = sim.energy_used
    for _ in range(20):
        sim.step(Command(freq=0.0, stroke_amp=0.0))
    assert sim.energy_used - before < 1e-6


def test_battery_cutoff_stops_flapping_but_keeps_control():
    spec = make_spec(BIRD)
    battery = 1.0
    sims = [Simulation(spec, battery_J=battery, record=True) for _ in range(2)]
    for sim in sims:
        sim.reset(pos=(0, 0, 100))
        for _ in range(100):  # 1 s, identical in both
            sim.step()
    sim = sims[0]
    overshoot_bound = sim.log.power.max() * sim.control_dt  # at most one control period
    print(f"\nbattery {battery} J: used {sim.energy_used:.3f} J (bound "
          f"{battery + overshoot_bound:.3f}), final freq {sim.freq:.2e} Hz")
    assert not sim.crashed
    assert sim.battery_frac == 0.0
    assert sim.freq == 0.0
    assert battery <= sim.energy_used <= battery + overshoot_bound
    used = sim.energy_used
    # Flapping cannot restart, but the elevator still works: nose up vs down.
    for _ in range(20):
        sims[0].step(Command(freq=8.0, elevator=deg(10)))
        sims[1].step(Command(freq=8.0, elevator=deg(-10)))
    assert sim.freq == 0.0 and sim.energy_used == used
    assert sims[0].euler[1] > sims[1].euler[1] + deg(1)


def mechanical_energy(sim) -> float:
    """Potential + translational + rotational kinetic energy of the body (J)."""
    w = sim.data.qvel[3:6]
    return (sim.spec.mass * 9.81 * sim.pos[2] + 0.5 * sim.spec.mass * sim.vel @ sim.vel
            + 0.5 * w @ (sim.spec.inertia * w))


def random_commands(spec, rng, n, hold=5):
    """n commands with every field drawn uniformly within its limits, each held
    for ``hold`` control steps (so the filtered motion is large)."""
    lo, hi = spec.command_bounds()
    out = []
    for i in range(n):
        if i % hold == 0:
            cmd = Command(**dict(zip(COMMAND_FIELDS, rng.uniform(lo, hi))))
        out.append(cmd)
    return out


@pytest.mark.parametrize("base", [HOVER, BIRD, two_pairs(HOVER)])
def test_empty_battery_freezes_the_wing_strips(base):
    """Loophole check: once the battery is empty, no command (stroke offset,
    its differential, stroke plane, amplitudes, frequency...) can move a wing
    strip, so no wing motion can put energy into the air for free. Feathering
    and the tail, which do no work, still respond."""
    spec = ModelSpec.from_dict(base)
    sim = Simulation(spec, battery_J=0.02 * spec.mass)
    sim.reset(pos=(0, 0, 200))
    while not sim.battery_empty:
        sim.step()
    sim.step(Command())             # first period with the battery empty
    span = sim._frames[0].copy()
    used = sim.energy_used
    rng = np.random.default_rng(3)
    chord_moved = False
    energy = mechanical_energy(sim)
    for cmd in random_commands(spec, rng, round(1.0 * spec.control_rate)):
        chord = sim._frames[1].copy()
        sim.step(cmd)
        assert np.array_equal(sim._frames[0], span)      # strips frozen, bit for bit
        assert sim.power == 0.0 and sim.energy_used == used
        chord_moved |= not np.allclose(sim._frames[1], chord)
        # Still air and no paid wing motion: the body's mechanical energy can
        # only go down (drag), never up.
        new = mechanical_energy(sim)
        assert new <= energy + 1e-9 * max(1.0, abs(energy))
        energy = new
    assert chord_moved              # feathering still works
    assert sim.freq == 0.0


@pytest.mark.parametrize("base", [HOVER, BIRD, two_pairs(HOVER)])
def test_every_strip_motion_is_paid_for(base):
    """With any mix of commands (flapping or not), the mechanical energy the
    body gains in still air never exceeds the energy counted in
    ``energy_used``: every movement of the strips is accounted for."""
    spec = ModelSpec.from_dict(base)
    rng = np.random.default_rng(5)
    for trial in range(3):
        sim = Simulation(spec)
        sim.reset(pos=(0, 0, 200))
        before = mechanical_energy(sim)
        for cmd in random_commands(spec, rng, round(1.0 * spec.control_rate)):
            sim.step(cmd)
        gained = mechanical_energy(sim) - before
        assert gained <= sim.energy_used + 1e-9


def test_governor_limits_non_flapping_strip_motion():
    """Square-waving stroke_offset with freq = 0 moves the strips without
    flapping. The governor must cap that power too (it slows every strip
    motion, not only the wingbeat). Body held still, as in the wind tunnel."""
    data = copy.deepcopy(HOVER)
    data["mass"] = 0.0016                        # light: power limit 0.16 W
    data["limits"] = {"f_max": 40, "stroke_amp_max_deg": 70, "stroke_offset_max_deg": 90}
    spec = ModelSpec.from_dict(data)

    def offset_power(governed: bool) -> float:
        sim = Simulation(spec)
        if not governed:
            sim._power_limit = math.inf
        half = round(spec.control_rate / 32)     # 16 Hz square wave
        n = round(2.0 * spec.control_rate)
        for i in range(n):
            if i == n // 2:
                start = sim.energy_used
            sign = 1.0 if (i // half) % 2 == 0 else -1.0
            cmd = Command(freq=0.0, stroke_amp=0.0, stroke_offset=sign * deg(90))
            sim._advance(np.clip(cmd.to_array(spec.defaults), sim._lo, sim._hi),
                         sim.substeps, integrate=False)
        return (sim.energy_used - start) / (n - n // 2) * spec.control_rate

    free, governed = offset_power(False), offset_power(True)
    print(f"\noffset-only power: ungoverned {free:.3f} W, governed {governed:.3f} W, "
          f"limit {spec.power_limit:.3f} W")
    assert free > 2.0 * spec.power_limit
    assert governed < 1.1 * spec.power_limit


def test_power_governor_caps_power():
    # Template wings on a 10 g body: needs ~1.15 W at 30 Hz but may use 1.0 W.
    data = copy.deepcopy(HOVER)
    data["mass"] = 0.010
    spec = ModelSpec.from_dict(data)
    ungoverned = wind_tunnel(make_spec(HOVER), cycles=5).power
    assert ungoverned > 1.1 * spec.power_limit
    sim = Simulation(spec, record=True)
    sim.reset()
    for _ in range(round(1.5 * spec.control_rate)):
        sim.step()
    late = sim.log.power[-round(0.5 * spec.control_rate):].mean()
    print(f"\ngovernor: limit {spec.power_limit:.2f} W, ungoverned {ungoverned:.2f} W, "
          f"governed {late:.3f} W at {sim.freq:.1f} Hz (commanded 30 Hz)")
    assert late < 1.05 * spec.power_limit
    assert late > 0.8 * spec.power_limit
    assert sim.freq < 29.0


def test_commands_are_clipped_and_filtered():
    spec = make_spec(HOVER)
    sim = Simulation(spec)
    fast = Command(freq=1000.0, stroke_amp=deg(20))  # small amplitude: below the power limit
    sim.step(fast)
    # Filtered: one control period after the step the frequency is still rising.
    assert spec.defaults.freq < sim.freq < spec.limits.f_max
    for _ in range(20):
        sim.step(fast)
    assert sim.freq == pytest.approx(spec.limits.f_max, rel=1e-3)


# --- simulation plumbing ---------------------------------------------------------------------

def test_crash_on_ground_contact_and_frozen_after():
    spec = make_spec(HOVER)
    sim = Simulation(spec)
    sim.reset(pos=(0, 0, 0.3))
    for _ in range(200):
        sim.step(Command(freq=0.0, stroke_amp=0.0))
    assert sim.crashed
    t = sim.t
    sim.step()
    assert sim.t == t


def test_observation_conventions():
    sim = Simulation(make_spec(BIRD))
    sim.reset(pos=(1, 2, 3), vel=(5, 0, 0), euler=(0.1, 0.2, 0.3))
    obs = sim.observe(target=(0, 0, 5), extra={"k": 1})
    assert np.allclose(obs.euler, (0.1, 0.2, 0.3))
    R = obs.R
    assert R[2, 0] > 0           # pitch > 0: nose up
    assert R[1, 0] > 0           # yaw > 0: nose towards +y (left)
    assert R[2, 1] > 0           # roll > 0: left wing up, right wing down
    assert np.allclose(R @ obs.airspeed, obs.vel)  # no wind: airspeed = R^T v
    assert obs.airspeed[0] > 0   # flying forward
    assert np.allclose(euler_from_matrix(R), obs.euler)
    q = quat_from_euler(0.1, 0.2, 0.3)
    assert np.allclose(obs.quat, q)
    assert obs.target.tolist() == [0, 0, 5] and obs.extra == {"k": 1}
    assert obs.battery_frac == 1.0


def test_run_episode_with_target_and_stop():
    entry = load_model(TEMPLATE)
    result = run_episode(entry, task={"name": "unit", "extra": {"a": 1}}, duration=1.0,
                         target_fn=lambda t: (0, 0, 10 + t), stop_fn=lambda o: o.t >= 0.25)
    assert result.stopped and not result.crashed
    assert result.t == pytest.approx(0.25, abs=entry.spec.physics_dt * entry.spec.substeps)
    assert result.final_obs.extra == {"a": 1}
    assert result.final_obs.target[2] == pytest.approx(10 + result.t)


def test_pid():
    pid = PID(kp=2.0, ki=1.0, kd=0.5, out_limit=3.0)
    assert pid(1.0, 0.1) == pytest.approx(2.0 + 0.1 + 0.0)
    assert pid(0.5, 0.1, d_error=-1.0) == pytest.approx(1.0 + 0.15 - 0.5)
    assert pid(100.0, 0.1) == 3.0


def test_cli_fly(capsys):
    cli_main(["fly", str(TEMPLATE), "--seconds", "0.3", "--every", "0.1"])
    out = capsys.readouterr().out
    assert "model template" in out and "mean power" in out
    assert "free flight from (0.0, 0.0, 20.0)" in out       # same start as the challenges


def test_cli_fly_challenge_episode(capsys):
    cli_main(["fly", str(TEMPLATE), "--challenge", "agility", "--seconds", "0.2"])
    out = capsys.readouterr().out
    assert "agility episode" in out and "mean power" in out
    with pytest.raises(SystemExit, match="free flight"):
        cli_main(["fly", str(TEMPLATE), "--challenge", "gust", "--altitude", "5"])


def test_challenge_episode_matches_the_challenge():
    """`fly --challenge` replays exactly what the challenge flies."""
    from ornizoo.challenges import agility, make_episode
    from ornizoo.challenges.common import fly_episode
    entry = load_model(TEMPLATE)
    ep = make_episode(entry.spec, "agility")
    assert ep.task["name"] == "agility" and ep.course.active == 1
    flight = fly_episode(entry, make_episode(entry.spec, "agility"))
    res = agility.run(entry)
    assert flight.t == pytest.approx(res.details["t_end"], abs=1e-3)
    free = make_episode(entry.spec, None)
    assert free.task == {} and free.course is None and free.wind is None


def test_render_gif(tmp_path):
    entry = load_model(TEMPLATE)
    path = tmp_path / "flight.gif"
    try:
        render_gif(entry, path, seconds=0.05, width=160, height=120)
    except RuntimeError as err:
        pytest.skip(str(err))
    assert path.stat().st_size > 1000
    png = tmp_path / "frame.png"
    n = render_gif(entry, tmp_path / "agility.gif", seconds=0.05, width=160, height=120,
                   challenge="agility", start=0.05, frame_png=png)
    assert n > 0 and png.stat().st_size > 100


# --- validation 5: timing -----------------------------------------------------------------------

def test_timing_per_physics_step():
    data = two_pairs(HOVER)
    data["tail"] = {"h_area": 0.002, "h_arm": 0.06, "v_area": 0.001, "v_arm": 0.06}
    for name, spec in (("2 wings", make_spec(HOVER)), ("4 wings + tail", ModelSpec.from_dict(data))):
        sim = Simulation(spec)
        sim.reset(pos=(0, 0, 100))
        for _ in range(10):
            sim.step()
        n = 300
        start = time.perf_counter()
        for _ in range(n):
            sim.step()
        us = (time.perf_counter() - start) / (n * sim.substeps) * 1e6
        print(f"\n{name}: {us:.1f} us per physics step")
        assert us < 1000  # generous: only catches gross regressions
