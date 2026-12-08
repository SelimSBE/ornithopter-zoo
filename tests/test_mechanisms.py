"""Tests of the wing design space: the induced-velocity (momentum theory)
model and the optional wing mechanisms (folding wrist, rigid camber,
membrane, feather valves, twist, tail fan), their mass floor and bounds, and
the rules that no mechanism can produce free work.

Run with ``pytest -s`` to see the measured numbers.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from ornizoo import Command, ModelSpec, Simulation, SpecError, wind_tunnel
from ornizoo.aero import RHO, momentum_ratio
from ornizoo.sim import WingVisualState

from test_core import BIRD, BIRD_SPEED, HOVER, deg, make_spec

STILL = dict(freq=0.0, stroke_amp=0.0, feather_amp=0.0)


def bird(tail: bool = False, **wing) -> dict:
    """The test bird with extra wing keys; incidence 0 (feather_neutral -90).
    Without ``tail`` the horizontal tail is removed, so glide forces are the
    wings' alone."""
    data = copy.deepcopy(BIRD)
    data["wings"][0].update({"feather_neutral_deg": -90, **wing})
    if not tail:
        data["tail"] = {"v_area": 0.004, "v_arm": 0.15}
    return data


def glide(spec, alpha_deg, command=None, induced=True, speed=BIRD_SPEED, **kw):
    """Wings held still at mid-stroke in a flow at ``alpha_deg``; returns
    (lift, drag) perpendicular / parallel to the flow, and the result."""
    a = deg(alpha_deg)
    airspeed = (speed * math.cos(a), 0.0, -speed * math.sin(a))
    cmd = Command(**{**STILL, **(command or {})})
    r = wind_tunnel(spec, cmd, airspeed=airspeed, induced=induced, **kw)
    lift = r.force @ np.array([math.sin(a), 0, math.cos(a)])
    drag = -r.force @ np.array([math.cos(a), 0, -math.sin(a)])
    return lift, drag, r


# --- induced velocity ---------------------------------------------------------------

def test_momentum_ratio_solves_the_momentum_equation():
    """v / v_h from v sqrt(p^2 + (x + v)^2) = 1 (normal working state), with
    the limits: hover 1, fast forward flight 1/p, fast climb 1/x."""
    assert momentum_ratio(0.0, 0.0) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    for x, p in zip(rng.uniform(0, 5, 50), rng.uniform(0, 8, 50)):
        v = momentum_ratio(x, p)
        assert v * math.hypot(p, x + v) == pytest.approx(1.0, rel=1e-6), (x, p)
    assert momentum_ratio(0.0, 20.0) == pytest.approx(1 / 20, rel=0.01)
    assert momentum_ratio(20.0, 0.0) == pytest.approx(1 / 20, rel=0.01)
    # Descent: vortex-ring range held at the hover value (documented), windmill
    # brake state beyond: v (|x| - v) = 1 with v < |x| / 2, bounded.
    assert momentum_ratio(-1.0, 0.0) == pytest.approx(1.0)
    for x in (-2.5, -4.0, -10.0):
        v = momentum_ratio(x, 0.0)
        assert 0 < v <= 1.0 and v * (-x - v) == pytest.approx(1.0, rel=1e-6)
    for x, p in ((-3.0, 0.5), (-1.5, 2.0), (-0.5, 0.1)):
        assert np.isfinite(momentum_ratio(x, p)) and 0 < momentum_ratio(x, p) <= 1.0 + 1e-9


def test_forward_flight_induced_drag_matches_lifting_line():
    """At equal lift, the drag added by the induced flow is the elliptic-wing
    induced drag L^2 / (q pi b^2 e) with e close to 1 (wing lift only: the
    tail sees the free stream)."""
    spec = make_spec(bird())
    q = 0.5 * RHO * BIRD_SPEED ** 2
    b = spec.wingspan
    for alpha in (3.0, 5.0):
        lift_off, drag_off, _ = glide(spec, alpha, induced=False)
        # Secant search for the angle at which the wing with its wake gives
        # the same lift.
        a0, a1 = alpha, alpha + 1.0
        l0, l1 = glide(spec, a0)[0], glide(spec, a1)[0]
        for _ in range(4):
            a0, a1 = a1, a1 + (lift_off - l1) * (a1 - a0) / (l1 - l0)
            l0, (l1, drag_on, _) = l1, glide(spec, a1)
        assert l1 == pytest.approx(lift_off, rel=1e-4)
        d_i = drag_on - drag_off
        theory = lift_off ** 2 / (q * math.pi * b ** 2)
        print(f"\nalpha {alpha:.0f}: L = {lift_off:.3f} N, induced drag {d_i:.4f} N, "
              f"L^2/(q pi b^2) = {theory:.4f} N, e = {theory / d_i:.2f}")
        assert 0.85 < theory / d_i < 1.15


def test_hover_induced_power_matches_actuator_disk():
    """The wake costs at least the ideal actuator-disk power T^1.5/sqrt(2 rho A),
    and the induced share of the power is that ideal power. The figure of
    merit is low (flat plates with CD_max = 3 have a large profile power)."""
    spec = make_spec(HOVER)
    r = wind_tunnel(spec, cycles=20)
    off = wind_tunnel(spec, cycles=20, induced=False)
    area = Simulation(spec).induced.area
    thrust = r.force[2]
    ideal = thrust ** 1.5 / math.sqrt(2 * RHO * area)
    induced_power = thrust * -r.induced[2]
    print(f"\nhover: T = {thrust:.4f} N, swept area {area * 1e4:.1f} cm^2, ideal power "
          f"{ideal:.3f} W, T v_i = {induced_power:.3f} W, total {r.power:.3f} W "
          f"(figure of merit {ideal / r.power:.2f}); without induced flow {off.power:.3f} W "
          f"for {off.force[2]:.4f} N")
    assert induced_power == pytest.approx(ideal, rel=0.1)
    assert 0.2 < ideal / r.power < 0.9
    # Per unit thrust, the wake makes hovering more expensive.
    assert r.power / thrust ** 1.5 > off.power / off.force[2] ** 1.5


def test_induced_flow_limits_are_finite():
    """No flapping and no airspeed: no wake; steep descent through the own
    wake: bounded; zero thrust: no induced velocity."""
    spec = make_spec(HOVER)
    r = wind_tunnel(spec, Command(**STILL), seconds=0.05)
    assert np.all(r.induced == 0) and np.all(np.isfinite(r.force))
    for vz in (-0.5, -2.0, -6.0, 3.0):  # descending (negative) and climbing
        r = wind_tunnel(spec, airspeed=(0.0, 0.0, vz), cycles=10)
        assert np.all(np.isfinite(r.force)) and np.linalg.norm(r.induced) < 5.0, vz
    sim = Simulation(spec)
    sim.reset(vel=(0, 0, -30.0))
    for _ in range(20):
        sim.step(Command(freq=40.0))
    assert np.linalg.norm(sim.induced_velocity) <= 50.0


# --- folding wrist ------------------------------------------------------------------

FOLD = dict(wrist=0.45, fold_max_deg=60, fold_rate_max_deg_s=600)


def test_fold_geometry():
    spec = make_spec(bird(**FOLD))
    sim = Simulation(spec)
    kin = sim.kin
    span = spec.wings[0].span
    for psi in (0.0, 0.3, 0.8, deg(60)):
        fold = np.full(kin.n_wings, psi)
        arm = 0.45 * span
        hand = span - kin.strip_r[0][kin.hand[0]].min() + (kin.strip_r[0][kin.hand[0]].min() - arm)
        assert kin.lateral_reach(fold) == pytest.approx(arm + (span - arm) * math.cos(psi))
        assert np.all(kin.tip_distance(fold) <= span + 1e-12)
        assert hand == pytest.approx(span - arm)
        geo = kin.strip_geometry(np.zeros(1), sim._cmd[None], fold[None])
        f = geo["area_factor"][0]
        assert np.allclose(f[:, ~kin.hand[0]], 1.0) and np.allclose(f[:, kin.hand[0]], math.cos(psi))
        assert np.allclose(np.linalg.norm(geo["chord"][0], axis=-1), 1.0)
        # Chord and normal stay orthogonal unit vectors on the swept hand.
        assert np.allclose(np.einsum("wsi,wsi->ws", geo["chord"][0], geo["normal"][0]), 0)
    # Fully folded, the wing loses lift and drag in a glide.
    lift0, drag0, _ = glide(spec, 4.0)
    lift1, drag1, _ = glide(spec, 4.0, {"fold": deg(60)})
    print(f"\nfold 60 deg: glide lift {lift0:.3f} -> {lift1:.3f} N, drag {drag0:.4f} -> "
          f"{drag1:.4f} N")
    assert lift1 < 0.85 * lift0 and drag1 < drag0


def test_fold_is_rate_limited_and_costs_energy():
    spec = make_spec(bird(**FOLD))
    sim = Simulation(spec)
    sim.reset(vel=(BIRD_SPEED, 0, 0))
    sim.step(Command(**STILL, fold=deg(60)))
    rate = math.radians(600)
    assert np.all(sim.fold <= rate * sim.control_dt + 1e-9)
    # Flapping the fold without flapping the wing costs energy.
    sim = Simulation(spec)
    sim.reset(vel=(BIRD_SPEED, 0, 0))
    for i in range(100):
        sim.step(Command(**STILL, fold=deg(60) * (i // 5 % 2)))
    assert sim.energy_used > 0.0


def test_fold_stroke_peaks_mid_upstroke():
    spec = make_spec(bird(**FOLD))
    kin = Simulation(spec).kin
    cmd = Simulation(spec)._cmd.copy()
    from ornizoo.controller import CommandIndex as C
    cmd[C.FOLD_STROKE] = deg(40)
    phases = np.linspace(0, 2 * math.pi, 73)
    fold = kin.fold_target(phases, np.repeat(cmd[None], len(phases), axis=0))[:, 0]
    cmds = np.repeat(cmd[None], len(phases), axis=0)
    geo = kin.strip_geometry(phases, cmds, np.zeros((len(phases), kin.n_wings)))
    tip_z = geo["pos"][:, 0, -1, 2]                     # left wing tip height
    rate = np.gradient(tip_z, phases)
    i = int(np.argmax(fold))
    assert fold[i] == pytest.approx(deg(40), rel=1e-6)
    # Mid-upstroke: the tip rises at (nearly) its fastest, half-way up.
    assert rate[i] > 0.9 * rate.max()
    assert abs(tip_z[i] - 0.5 * (tip_z.max() + tip_z.min())) < 0.1 * np.ptp(tip_z)


def test_fold_diff_is_mirror_symmetric():
    spec = make_spec(bird(**FOLD))
    lp, _, rp = glide(spec, 4.0, {"fold": deg(20), "fold_diff": deg(10)})
    lm, _, rm = glide(spec, 4.0, {"fold": deg(20), "fold_diff": deg(-10)})
    mirror = np.array([1, -1, 1])
    assert np.allclose(rp.force, rm.force * mirror, atol=1e-12)
    assert np.allclose(rp.torque, rm.torque * -mirror, atol=1e-12)
    print(f"\nfold_diff +10 deg: roll torque {rp.torque[0]:+.4f} N m")
    assert rp.torque[0] != 0


# --- surfaces -----------------------------------------------------------------------

def test_rigid_camber_shifts_zero_lift_angle():
    flat = make_spec(bird())
    cambered = make_spec(bird(camber_deg=4))
    l_flat, _, _ = glide(flat, 0.0, induced=False)
    l_cam, _, _ = glide(cambered, 0.0, induced=False)
    l_neg, _, _ = glide(cambered, -4.0, induced=False)
    print(f"\ncamber 4 deg at alpha 0: lift {l_flat:.3f} -> {l_cam:.3f} N; at -4 deg {l_neg:.4f} N")
    assert abs(l_flat) < 0.05 * flat.mass * 9.81 and l_cam > 0.3 * cambered.mass * 9.81
    assert abs(l_neg) < 0.1 * l_cam


def test_membrane_billows_towards_the_loaded_side():
    rigid = make_spec(bird())
    membrane = make_spec(bird(surface="membrane", camber_deg=6))
    for alpha in (5.0, -5.0):
        lr, dr, _ = glide(rigid, alpha, induced=False)
        lm, dm, _ = glide(membrane, alpha, induced=False)
        print(f"\nalpha {alpha:+.0f}: rigid lift {lr:+.3f} N drag {dr:.4f}; membrane "
              f"lift {lm:+.3f} N drag {dm:.4f}")
        assert abs(lm) > 1.15 * abs(lr) and np.sign(lm) == np.sign(lr)
    # Symmetric: the membrane has no preferred side.
    lp, _, _ = glide(membrane, 5.0, induced=False)
    ln, _, _ = glide(membrane, -5.0, induced=False)
    assert lp == pytest.approx(-ln, rel=1e-6)
    # It costs drag at zero lift.
    _, d0r, _ = glide(rigid, 0.0, induced=False)
    _, d0m, _ = glide(membrane, 0.0, induced=False)
    assert d0m > d0r


def test_feather_valves_open_when_loaded_from_above():
    rigid = make_spec(bird())
    feathered = make_spec(bird(surface="feathered", permeability=0.8))
    lp, _, _ = glide(feathered, 6.0, induced=False)
    ln, _, _ = glide(feathered, -6.0, induced=False)
    rp, _, _ = glide(rigid, 6.0, induced=False)
    print(f"\nfeathered (permeability 0.8): lift at +6 deg {lp:+.3f} N, at -6 deg {ln:+.3f} N "
          f"(rigid {rp:+.3f} N)")
    assert ln < 0 < lp
    assert abs(ln) < 0.4 * lp            # valves open: the upstroke-side load leaks
    assert lp < rp                        # closed, they still cost CL_max (0.2 x perm)
    _, d0r, _ = glide(rigid, 0.0, induced=False)
    _, d0f, _ = glide(feathered, 0.0, induced=False)
    assert d0f > d0r                      # and profile drag


def test_twist_distribution():
    spec = make_spec(bird(twist_root_deg=2, twist_tip_deg=-6,
                          feather_root_gain=0.5, feather_tip_gain=1.5))
    kin = Simulation(spec).kin
    rho = kin.strip_rho[0]
    assert np.allclose(kin.twist[0], np.radians(2 + (-6 - 2) * rho))
    assert np.allclose(kin.gain[0], 0.5 + (1.5 - 0.5) * rho)
    assert np.allclose(kin.twist[0], kin.twist[1])   # both sides alike
    # Washout lowers glide lift at a given body angle.
    plain = make_spec(bird())
    washout = make_spec(bird(twist_tip_deg=-6))
    assert glide(washout, 4.0)[0] < glide(plain, 4.0)[0]


def test_tail_fan_scales_tail_force():
    data = bird(tail=True)
    data["tail"] = {**data["tail"], "fan_min": 0.6, "fan_max": 1.8}
    spec = make_spec(data)
    bare = glide(make_spec(bird()), 4.0, induced=False)[0]
    tail = [glide(spec, 4.0, {"tail_fan": f}, induced=False)[0] - bare for f in (0.6, 1.0, 1.8)]
    print(f"\ntail lift at fan 0.6 / 1 / 1.8: {tail}")
    assert tail[0] == pytest.approx(0.6 * tail[1], rel=1e-6)
    assert tail[2] == pytest.approx(1.8 * tail[1], rel=1e-6)


# --- symmetry, determinism, visual state --------------------------------------------

MECH = dict(surface="feathered", permeability=0.5, twist_tip_deg=-4, feather_tip_gain=1.3,
            camber_deg=2, **FOLD)


def mech_bird() -> dict:
    data = bird(tail=True, **MECH)
    data["tail"] = {**data["tail"], "fan_min": 0.7, "fan_max": 1.5}
    return data


def test_mechanisms_keep_left_right_symmetry():
    spec = make_spec(mech_bird())
    cmd = Command(fold_stroke=deg(20), fold=deg(10), tail_fan=1.3)
    r = wind_tunnel(spec, cmd, airspeed=(BIRD_SPEED, 0, -1.0), omega=(0, 0.5, 0))
    w = spec.mass * 9.81
    assert abs(r.force[1]) < 1e-12 * w
    assert abs(r.torque[0]) < 1e-12 * w and abs(r.torque[2]) < 1e-12 * w


def test_mechanisms_are_deterministic():
    spec = make_spec(mech_bird())
    out = []
    for _ in range(2):
        sim = Simulation(spec)
        sim.reset(vel=(BIRD_SPEED, 0, 0))
        for i in range(50):
            sim.step(Command(fold_stroke=deg(20), fold_diff=deg(5) * math.sin(i),
                             tail_fan=1.2))
        out.append((sim.pos.copy(), sim.energy_used, sim.fold.copy()))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1]
    assert np.array_equal(out[0][2], out[1][2])


def test_wing_visual_state():
    spec = make_spec(mech_bird())
    sim = Simulation(spec)
    sim.reset(vel=(BIRD_SPEED, 0, 0))
    for _ in range(10):
        sim.step(Command(fold=deg(30)))
    state = sim.wing_visual_state
    assert isinstance(state, WingVisualState) and len(state.wings) == 2
    left, right = state.wings
    for w in state.wings:
        assert w.fold == pytest.approx(sim.fold[0]) and 0 < w.fold_frac <= 1
        assert w.strip_pos.shape == (spec.strips, 3)
        assert 0.0 <= w.valve_open <= 1.0
    assert left.root[1] == pytest.approx(-right.root[1])
    assert state.tail_fan == pytest.approx(1.0)


# --- no free work -------------------------------------------------------------------

def test_no_free_work_after_the_battery_is_empty():
    """With the battery empty, waggling every command that still responds
    (fold, feathering, tail) must not make thrust: the mean force along the
    flight path differs from holding still by < 0.5 % of the weight."""
    spec = make_spec(mech_bird())

    def run(waggle: bool) -> float:
        sim = Simulation(spec, battery_J=1e-9)
        sim.reset(vel=(BIRD_SPEED, 0, 0))
        sim.step(Command())  # empties the battery
        assert sim.battery_empty
        fx = 0.0
        n = round(2 * spec.control_rate)
        for i in range(n):
            s = 1.0 if (i // 2) % 2 else -1.0
            cmd = Command(**STILL)
            if waggle:
                cmd = Command(freq=0.0, fold=deg(30) + s * deg(30), fold_diff=s * deg(20),
                              fold_stroke=deg(30) * (s > 0), feather_bias=s * deg(15),
                              feather_amp=s * deg(20), tail_fan=1.1 + 0.4 * s,
                              stroke_amp=deg(40) * (s > 0), stroke_offset=s * deg(20))
            wrench = sim._advance(np.clip(cmd.to_array(spec.defaults), sim._lo, sim._hi),
                                  sim.substeps, integrate=False)
            fx += wrench[0] / sim.substeps
        return fx / n

    still, waggle = run(False), run(True)
    w = spec.mass * 9.81
    print(f"\nempty battery: mean Fx holding still {still:+.4f} N, waggling {waggle:+.4f} N "
          f"({(waggle - still) / w * 100:+.2f} % of weight)")
    assert waggle - still < 0.005 * w


# --- spec: bounds and mass floor ----------------------------------------------------

@pytest.mark.parametrize("wing, message", [
    ({"surface": "paper"}, "surface"),
    ({"permeability": 0.3}, "only applies"),
    ({"surface": "feathered", "permeability": 0.9}, "permeability"),
    ({"camber_deg": 12}, "camber_deg"),
    ({"surface": "membrane", "camber_deg": -3}, "magnitude"),
    ({"twist_tip_deg": -40}, "twist_tip_deg"),
    ({"feather_tip_gain": 2.0}, "feather_tip_gain"),
    ({"wrist": 0.5}, "both"),
    ({"wrist": 0.9, "fold_max_deg": 30}, "wrist"),
    ({"wrist": 0.5, "fold_max_deg": 80}, "fold_max_deg"),
    ({"wrist": 0.5, "fold_max_deg": 30, "fold_rate_max_deg_s": 5000}, "fold_rate"),
])
def test_mechanism_bounds_give_clear_errors(wing, message):
    with pytest.raises(SpecError, match=message):
        make_spec(bird(**wing))


def test_tail_fan_bounds():
    data = bird(tail=True)
    data["tail"] = {**data["tail"], "fan_min": 0.3, "fan_max": 1.5}
    with pytest.raises(SpecError, match="fan_min"):
        make_spec(data)


def test_min_mass_floor():
    plain = make_spec(bird())
    rich = make_spec(mech_bird())
    area = plain.wing_area
    assert plain.min_mass == pytest.approx(0.30 * area)
    assert rich.min_mass > 0.38 * area
    data = mech_bird()
    data["mass"] = 0.5 * rich.min_mass
    with pytest.raises(SpecError, match="min"):
        ModelSpec.from_dict(data)


@pytest.mark.parametrize("kind", ["hover", "bird"])
def test_fold_and_fan_sign_table(kind):
    """The fold / fan rows of the Command sign table (around a 20 deg fold)."""
    data = copy.deepcopy(HOVER if kind == "hover" else BIRD)
    data["wings"][0].update(FOLD)
    air = (0.0, 0.0, 0.0)
    rows = [("fold", deg(5), {"Fz": -1}), ("fold_diff", deg(5), {"Tx": -1})]
    if kind == "bird":
        data["tail"] = {**data["tail"], "fan_min": 0.6, "fan_max": 1.8}
        air = (BIRD_SPEED, 0.0, -1.0)
        rows.append(("tail_fan", 0.2, {"Fz": +1}))
    spec = make_spec(data)
    base = {"fold": deg(20)}
    r0 = wind_tunnel(spec, Command(**base), airspeed=air, cycles=10)
    scale = np.array([spec.mass * 9.81] * 3 + [spec.mass * 9.81 * spec.wingspan] * 3)
    names = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
    for field, delta, expected in rows:
        kw = dict(base)
        kw[field] = kw.get(field, getattr(spec.defaults, field)) + delta
        r1 = wind_tunnel(spec, Command(**kw), airspeed=air, cycles=10)
        diff = np.concatenate((r1.force - r0.force, r1.torque - r0.torque)) / scale
        for comp, sign in expected.items():
            assert sign * diff[names.index(comp)] > 1e-3, (field, comp, diff)
