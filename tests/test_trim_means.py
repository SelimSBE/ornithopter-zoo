"""Pitch-trim means of the slow-flight study: shoulder sweep (wing key
``shoulder_sweep_deg``) and the momentum-theory tail downwash
(``wind_tunnel(tail_downwash="momentum")``). Both are off by default and
must leave every model bit-identical."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from ornizoo import Command, ModelSpec, SpecError
from ornizoo.aero import wake_tail_factor
from ornizoo.kinematics import WingKinematics
from ornizoo.sim import wind_tunnel
from ornizoo.slowflight import flight_point

from test_core import BIRD


def bird(**wing) -> ModelSpec:
    data = copy.deepcopy(BIRD)
    data["wings"][0].update(wing)
    return ModelSpec.from_dict(data)


def _geometry(kin, cmd, n=9):
    ph = np.linspace(0.0, 2.0 * math.pi, n)
    cmds = np.repeat(cmd[None], n, 0)
    return kin.strip_geometry(ph, cmds, np.zeros((n, kin.n_wings))), ph, cmds


# --- shoulder sweep -------------------------------------------------------------------
def test_shoulder_sweep_default_is_bit_identical():
    a, b = bird(), bird(shoulder_sweep_deg=0.0)
    assert a == b and a.wings[0].shoulder_sweep_deg == 0.0
    ka = WingKinematics(a)
    assert not ka.swept
    # The rotated code path with a zero angle reproduces the plain one exactly.
    kf = WingKinematics(a)
    kf.swept = True
    cmd = Command(feather_amp=math.radians(15)).to_array(a.defaults)
    ga, ph, cmds = _geometry(ka, cmd)
    gf, _, _ = _geometry(kf, cmd)
    for key in ("pos", "chord", "normal", "span"):
        np.testing.assert_array_equal(ga[key], gf[key])
    phi, th, beta = ka.angles(ph, cmds)
    for u, v in zip(ka.frames(phi, th, beta), kf.frames(phi, th, beta)):
        np.testing.assert_array_equal(u, v)
    r0 = wind_tunnel(a, airspeed=(8.0, 0.0, 0.0), cycles=2)
    r1 = wind_tunnel(b, airspeed=(8.0, 0.0, 0.0), cycles=2)
    np.testing.assert_array_equal(r0.force, r1.force)
    np.testing.assert_array_equal(r0.torque, r1.torque)
    assert r0.power == r1.power


def test_shoulder_sweep_brings_both_tips_forward_symmetrically():
    spec = bird(shoulder_sweep_deg=12.0)
    k0, k1 = WingKinematics(bird()), WingKinematics(spec)
    cmd = Command().to_array(spec.defaults)
    g0, _, _ = _geometry(k0, cmd)
    g1, _, _ = _geometry(k1, cmd)
    root = k1.root[:, None, :]
    d0, d1 = g0["pos"] - root, g1["pos"] - root
    # Same distance from the hinge, turned about z: x gains, |y| loses.
    np.testing.assert_allclose(np.linalg.norm(d1, axis=-1), np.linalg.norm(d0, axis=-1), atol=1e-12)
    np.testing.assert_allclose(d1[..., 2], d0[..., 2], atol=1e-12)
    s = math.sin(math.radians(12.0))
    c = math.cos(math.radians(12.0))
    np.testing.assert_allclose(d1[..., 0], c * d0[..., 0] + s * np.abs(d0[..., 1]), atol=1e-12)
    # Left and right wings stay mirror images (no side force, roll or yaw).
    left, right = g1["pos"][:, 0], g1["pos"][:, 1]
    np.testing.assert_allclose(left[..., [0, 2]], right[..., [0, 2]], atol=1e-12)
    np.testing.assert_allclose(left[..., 1], -right[..., 1], atol=1e-12)
    for key in ("chord", "normal"):
        v = g1[key]
        np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1.0, atol=1e-12)
    r = wind_tunnel(spec, airspeed=(10.0, 0.0, 0.0), cycles=2)
    assert abs(r.force[1]) < 1e-6 and abs(r.torque[0]) < 1e-6 and abs(r.torque[2]) < 1e-6


def test_shoulder_sweep_forward_pitches_the_nose_up():
    # Lift moved ahead of the CoM: the pitching moment (> 0 nose down) falls.
    a = flight_point(bird(), Command(), 10.0, pitch_deg=5.0, cycles=3)
    b = flight_point(bird(shoulder_sweep_deg=15.0), Command(), 10.0, pitch_deg=5.0, cycles=3)
    assert a.fz > 0
    # about lift x (a mid-span centre of pressure x sin 15 deg); at least a quarter of it
    assert b.ty < a.ty - 0.25 * a.fz * 0.15 * math.sin(math.radians(15.0))


def test_shoulder_sweep_in_the_ptera_export():
    """The Ptera bridge's stations follow the engine's swept strips."""
    from ornizoo.reference import ptera_bridge as pb
    spec = bird(shoulder_sweep_deg=10.0)
    kin = WingKinematics(spec)
    cmd = pb.command_array(spec, Command(feather_amp=math.radians(10)))
    ph = np.array([0.3, 1.7, 4.0])
    geo = kin.strip_geometry(ph, np.repeat(cmd[None], 3, 0), np.zeros((3, kin.n_wings)))
    r = kin.strip_r[1]
    c = np.asarray(spec.wings[0].chord_at(r))
    le, cd, nr = pb.station_geometry(spec, cmd, ph, np.zeros(3), r, c)
    np.testing.assert_allclose(le - 0.25 * c[None, :, None] * cd, geo["pos"][:, 1], atol=1e-9)
    np.testing.assert_allclose(nr, geo["normal"][:, 1], atol=1e-9)


def test_shoulder_sweep_validation():
    with pytest.raises(SpecError):
        bird(shoulder_sweep_deg=35.0)
    assert bird(shoulder_sweep_deg=-30.0).wings[0].shoulder_sweep_deg == -30.0


# --- momentum tail downwash -----------------------------------------------------------
def test_wake_tail_factor_limits():
    air, v = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -2.0])     # hover, wake down
    A = math.pi * 0.2 ** 2
    centre = np.zeros(3)
    assert wake_tail_factor(centre, centre, air, v, A) == pytest.approx(1.0, abs=1e-6)
    far = wake_tail_factor((0.0, 0.0, -50.0), centre, air, v, A)
    assert far == pytest.approx(2.0, abs=1e-3)
    up = wake_tail_factor((0.0, 0.0, 50.0), centre, air, v, A)
    assert up == pytest.approx(0.0, abs=1e-3)
    out = wake_tail_factor((0.6, 0.0, -0.3), centre, air, v, A)       # outside the slipstream
    assert out < 1e-3
    assert wake_tail_factor((0.0, 0.0, -0.3), centre, air, np.zeros(3), A) == 0.0
    # Forward flight, a tail one disc radius behind on the axis: 1 + 1/sqrt(2) (nearly).
    air_f, v_f = np.array([-10.0, 0.0, 0.0]), np.array([0.0, 0.0, -0.5])
    e = (air_f + v_f) / np.linalg.norm(air_f + v_f)
    k = wake_tail_factor(0.2 * e, centre, air_f, v_f, A)
    assert k == pytest.approx(1.0 + 1.0 / math.sqrt(2.0), abs=1e-6)


def test_momentum_downwash_default_and_range():
    spec = bird()
    cmd = Command()
    air = (10.0, 0.0, 0.0)
    r0 = wind_tunnel(spec, cmd, airspeed=air, cycles=3)
    assert r0.tail_downwash == 0.0
    r1 = wind_tunnel(spec, cmd, airspeed=air, cycles=3, tail_downwash="momentum")
    assert 1.0 < r1.tail_downwash < 2.0
    np.testing.assert_allclose(r1.induced, r0.induced, rtol=1e-9, atol=1e-12)   # same disc
    assert abs(r1.torque[1] - r0.torque[1]) > 1e-5
    # A constant k equal to the momentum mean gives nearly the same moment.
    rk = wind_tunnel(spec, cmd, airspeed=air, cycles=3, tail_downwash=r1.tail_downwash)
    assert rk.torque[1] == pytest.approx(r1.torque[1], abs=0.02 * abs(r1.torque[1] - r0.torque[1]) + 1e-6)
    with pytest.raises(ValueError):
        wind_tunnel(spec, cmd, airspeed=air, cycles=1, tail_downwash="vortex")
    fp = flight_point(spec, cmd, 10.0, cycles=2, tail_downwash="momentum")
    assert 1.0 < fp.tail_downwash < 2.0
