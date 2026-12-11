"""Slow-flight study tools: ornizoo.slowflight (world-frame flight points,
trim, bounded optimiser) and the options they rely on (wind tunnel without
the power governor, tail downwash, partial-span feather valves, feather-flip
phase). Every new option must leave existing models bit-identical at its
default."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from ornizoo import Command, ModelSpec, SpecError
from ornizoo.kinematics import WingKinematics
from ornizoo.sim import Simulation, wind_tunnel
from ornizoo.slowflight import FlightPoint, body_rotation, flight_point, minimize_box, trim

from test_core import BIRD, HOVER, deg, make_spec


def bird(**wing) -> ModelSpec:
    data = copy.deepcopy(BIRD)
    data["wings"][0].update(wing)
    return ModelSpec.from_dict(data)


# --- flight points ---------------------------------------------------------------------
def test_flight_point_level_is_the_wind_tunnel():
    spec = bird()
    fp = flight_point(spec, Command(), 10.0, cycles=3)
    r = wind_tunnel(spec, Command(), airspeed=(10.0, 0.0, 0.0), cycles=3)
    assert fp.fx == r.force[0] and fp.fz == r.force[2] and fp.ty == r.torque[1]
    assert fp.power == r.power and fp.weight == pytest.approx(spec.mass * 9.81)


def test_hover_force_turns_with_the_body():
    # At zero airspeed the tunnel has no preferred direction: pitching the
    # body only rotates the mean force (and the induced flow with it).
    spec = make_spec(HOVER)
    a = flight_point(spec, Command(), 0.0, pitch_deg=0.0, cycles=4)
    b = flight_point(spec, Command(), 0.0, pitch_deg=30.0, cycles=4)
    fa, fb = np.array([a.fx, a.fz]), np.array([b.fx, b.fz])
    assert np.linalg.norm(fb) == pytest.approx(np.linalg.norm(fa), rel=1e-6)
    ang = math.degrees(math.atan2(fb[0], fb[1]) - math.atan2(fa[0], fa[1]))
    assert ang == pytest.approx(-30.0, abs=1e-4)         # nose up tilts the force back
    assert b.ty == pytest.approx(a.ty, abs=1e-9)


def test_descent_path_components():
    p = FlightPoint(V=5.0, gamma_deg=-30.0, pitch_deg=10.0, fx=1.0, fz=2.0, ty=0.0, power=0.0,
                    weight=2.0)
    g = math.radians(-30.0)
    assert p.along_path == pytest.approx(math.cos(g) + 2.0 * math.sin(g))
    assert p.normal_to_path == pytest.approx(-math.sin(g) + 2.0 * math.cos(g))
    assert p.vertical_ratio == 1.0
    R = body_rotation(90.0)
    np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)   # nose up


# --- trim -----------------------------------------------------------------------------
def test_trim_force_balance_converges():
    # A balance known to exist: the forces of one flight point, found again
    # from another starting point.
    spec = bird()
    ref = flight_point(spec, Command(freq=5.5), 12.0, pitch_deg=4.0, cycles=3)
    t = trim(spec, Command(), 12.0, unknowns=("pitch", "freq"), guess=(1.0, 5.0),
             fx_target=ref.fx, fz_target=ref.fz, pitch_free=True, cycles=3)
    assert t.ok and t.pitch_free and not t.on_bound
    assert abs(t.point.fx - ref.fx) <= 0.02 and abs(t.point.fz - ref.fz) <= 0.02
    # (fz depends weakly on the rate here, so the unknowns are found less sharply)
    assert t.x["pitch"] == pytest.approx(4.0, abs=0.3) and t.x["freq"] == pytest.approx(5.5, abs=0.2)


def test_trim_reports_an_unreachable_balance():
    spec = bird()
    t = trim(spec, Command(), 3.0, unknowns=("pitch", "freq"), guess=(20.0, 5.0), pitch_free=True,
             fz_target=6.0 * spec.mass * 9.81, bounds={"freq": (0.0, 5.5)}, cycles=2, max_iter=6)
    assert not t.ok
    assert "freq" in t.on_bound


def test_trim_unknown_count_is_checked():
    with pytest.raises(ValueError):
        trim(bird(), Command(), 10.0, unknowns=("pitch", "freq"))        # 3 equations


# --- optimiser ------------------------------------------------------------------------
def test_minimize_box_quadratic_and_bounds():
    f = lambda x: float((x[0] - 0.3) ** 2 + 2.0 * (x[1] + 0.2) ** 2)
    a = minimize_box(f, [1.0, 1.0], [-2, -2], [2, 2], budget=200)
    b = minimize_box(f, [1.0, 1.0], [-2, -2], [2, 2], budget=200)
    np.testing.assert_allclose(a.x, [0.3, -0.2], atol=1e-2)
    assert [h[1] for h in a.history] == [h[1] for h in b.history]          # deterministic
    assert a.evaluations <= 200
    c = minimize_box(lambda x: (float((x[0] - 5.0) ** 2), "extra"), [0.0], [-1.0], [1.0], budget=60)
    assert c.x[0] == pytest.approx(1.0) and c.history[0][2] == "extra"     # optimum on the bound


# --- tunnel options ---------------------------------------------------------------------
def test_governor_off_keeps_the_commanded_rate():
    data = copy.deepcopy(HOVER)
    data["mass"] = 0.010                       # same wings, half the power allowance
    spec = ModelSpec.from_dict(data)
    gov = wind_tunnel(spec, cycles=5)
    free = wind_tunnel(spec, cycles=5, governor=False)
    assert free.power > gov.power and free.force[2] > gov.force[2]
    np.testing.assert_array_equal(wind_tunnel(spec, Command(freq=10.0), cycles=3).force,
                                  wind_tunnel(spec, Command(freq=10.0), cycles=3, governor=False).force)


def test_tail_downwash_moves_the_tail_only():
    spec = bird()
    cmd = Command()
    air = (6.0, 0.0, -2.0)
    r0 = wind_tunnel(spec, cmd, airspeed=air, cycles=3)
    r00 = wind_tunnel(spec, cmd, airspeed=air, cycles=3, tail_downwash=0.0)
    np.testing.assert_array_equal(r0.force, r00.force)
    r1 = wind_tunnel(spec, cmd, airspeed=air, cycles=3, tail_downwash=2.0)
    assert abs(r1.torque[1] - r0.torque[1]) > 1e-4
    np.testing.assert_allclose(r1.induced, r0.induced, rtol=1e-9, atol=1e-12)   # same disc
    no_tail = copy.deepcopy(BIRD)
    del no_tail["tail"]
    s = ModelSpec.from_dict(no_tail)
    np.testing.assert_array_equal(wind_tunnel(s, cmd, airspeed=air, cycles=2).force,
                                  wind_tunnel(s, cmd, airspeed=air, cycles=2, tail_downwash=2.0).force)


# --- partial-span valves --------------------------------------------------------------
def test_valve_from_zero_is_the_whole_wing():
    a = Simulation(bird(surface="feathered", permeability=0.6)).aero
    b = Simulation(bird(surface="feathered", permeability=0.6, valve_from=0.0)).aero
    np.testing.assert_array_equal(a.perm, b.perm)
    np.testing.assert_array_equal(a.cl_max, b.cl_max)


def test_valve_from_valves_only_the_outer_strips():
    spec = bird(surface="feathered", permeability=0.6, valve_from=0.6)
    aero = Simulation(spec).aero
    kin = WingKinematics(spec)
    S = kin.n_strips
    for w in range(kin.n_wings):
        p = aero.perm[w * S:(w + 1) * S]
        outer = kin.strip_rho[w] >= 0.6
        assert outer.any() and (~outer).any()
        np.testing.assert_array_equal(p[outer], 0.6)
        np.testing.assert_array_equal(p[~outer], 0.0)
    full = wind_tunnel(bird(surface="feathered", permeability=0.6), airspeed=(8, 0, 0), cycles=2)
    part = wind_tunnel(spec, airspeed=(8, 0, 0), cycles=2)
    rigid = wind_tunnel(bird(), airspeed=(8, 0, 0), cycles=2)
    assert not np.allclose(part.force, full.force) and not np.allclose(part.force, rigid.force)


def test_valve_from_validation():
    with pytest.raises(SpecError):
        bird(valve_from=0.5)                                   # not a feathered surface
    with pytest.raises(SpecError):
        bird(surface="feathered", permeability=0.5, valve_from=0.99)


# --- feather-flip phase ---------------------------------------------------------------
def test_feather_phase_zero_is_bit_identical():
    a = wind_tunnel(bird(), airspeed=(8, 0, 0), cycles=2)
    b = wind_tunnel(bird(feather_phase_deg=0.0), airspeed=(8, 0, 0), cycles=2)
    np.testing.assert_array_equal(a.force, b.force)
    np.testing.assert_array_equal(a.torque, b.torque)


def test_feather_phase_shifts_the_flip():
    k0 = WingKinematics(bird())
    k1 = WingKinematics(bird(feather_phase_deg=20.0))
    cmd = Command(feather_amp=deg(15)).to_array(bird().defaults)
    ph = np.linspace(0, 2 * np.pi, 13)
    cmds = np.repeat(cmd[None], len(ph), 0)
    phi0, th0, _ = k0.angles(ph, cmds)
    phi1, th1, _ = k1.angles(ph, cmds)
    _, th0s, _ = k0.angles(ph + deg(20.0), cmds)
    np.testing.assert_array_equal(phi1, phi0)                 # the stroke is unchanged
    np.testing.assert_allclose(th1, th0s, atol=1e-12)          # the flip leads by 20 deg
    assert not np.allclose(th1, th0)
    g0 = k0.strip_geometry(ph, cmds, np.zeros((len(ph), k0.n_wings)))
    g1 = k1.strip_geometry(ph, cmds, np.zeros((len(ph), k1.n_wings)))
    np.testing.assert_allclose(g1["pos"], g0["pos"], atol=1e-12)   # no twist: strips stay put
    assert not np.allclose(g1["chord"], g0["chord"])
    with pytest.raises(SpecError):
        bird(feather_phase_deg=120.0)
