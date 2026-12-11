"""General wrist geometry (fold axis tilt, hand sweep, fold overlap, fold
profiles), the per-strip wing masses of the unsteady model, the passive
wrist study tool (ornizoo.wrist) and the Ptera bridge's split-wrist export.
The defaults must reproduce the original fold exactly."""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest

from ornizoo import Command, ModelSpec, SpecError, load_model
from ornizoo.kinematics import WingKinematics
from ornizoo.reference import ptera_bridge as pb
from ornizoo.unsteady import AeroOptions
from ornizoo.wrist import Hinge, PassiveWrist

from test_core import BIRD, ROOT, deg

FOLD = dict(wrist=0.45, fold_max_deg=75, fold_rate_max_deg_s=600)


def spec_with(**wing) -> ModelSpec:
    data = copy.deepcopy(BIRD)
    data["wings"][0].update({"feather_neutral_deg": -90, **FOLD, **wing})
    return ModelSpec.from_dict(data)


def geometry(spec, fold_deg, phases=(0.0, 1.0, 2.5, 4.0)):
    kin = WingKinematics(spec)
    ph = np.asarray(phases, float)
    cmd = Command(freq=4.0, stroke_amp=deg(35), feather_amp=deg(15)).to_array(spec.defaults)
    cmds = np.repeat(cmd[None], len(ph), 0)
    fold = np.full((len(ph), kin.n_wings), deg(fold_deg))
    return kin, kin.strip_geometry(ph, cmds, fold), cmds


def test_general_path_reproduces_default_fold():
    spec = spec_with()
    for psi in (0.0, 20.0, 60.0):
        kin, ref, cmds = geometry(spec, psi)
        assert not kin.general_fold
        kin.general_fold = True                       # force the general code path
        fold = np.full((4, kin.n_wings), deg(psi))
        gen = kin.strip_geometry(np.array([0.0, 1.0, 2.5, 4.0]), cmds, fold)
        for key in ("pos", "chord", "normal", "area_factor"):
            np.testing.assert_allclose(gen[key], ref[key], atol=1e-12)


def test_tilted_axis_drops_the_hand_below_the_wing():
    spec = spec_with(fold_axis_tilt_deg=90.0, fold_overlap=0.0)
    kin, geo, _ = geometry(spec, 90.0, phases=(math.pi / 2,))   # top of the stroke
    assert kin.general_fold
    w = 1                                                     # right wing
    hand = kin.hand[w]
    wrist = geo["wrist"][0, w]
    # At the stroke's top the arm's normal points mostly up/inboard; the
    # hand, folded 90 deg about the chord line, hangs along -normal.
    arm_n = geo["normal"][0, w, ~hand][-1]
    d = geo["pos"][0, w, hand] - wrist
    d /= np.linalg.norm(d, axis=-1)[:, None]
    assert np.all(d @ arm_n < -0.95)
    # Not folded over the arm: the exposed area is kept (overlap 0).
    np.testing.assert_allclose(geo["area_factor"][0, w, hand], 1.0)
    # Hand reach along the arm: none at 90 deg.
    assert kin.lateral_reach(np.full(kin.n_wings, deg(90)))[w] == pytest.approx(kin.wrist_r[w])


def test_hand_sweep_and_reach_formulas():
    spec = spec_with(hand_sweep_deg=20.0, fold_axis_tilt_deg=40.0, fold_overlap=0.5)
    kin = WingKinematics(spec)
    for psi in (0.0, 30.0, 80.0):
        f = np.full(kin.n_wings, deg(psi))
        loc = kin.hand_direction_local(f)
        np.testing.assert_allclose(np.linalg.norm(loc, axis=-1), 1.0, atol=1e-12)
        rw, h = kin.wrist_r, kin.hand_len
        np.testing.assert_allclose(kin.lateral_reach(f), rw + h * loc[..., 0], atol=1e-12)
        np.testing.assert_allclose(kin.tip_distance(f),
                                   np.sqrt(rw ** 2 + h ** 2 + 2 * rw * h * loc[..., 0]), atol=1e-12)
        np.testing.assert_allclose(kin.hand_area_factor(f), 1 - 0.5 * (1 - math.cos(deg(psi))))
    # spread, the swept hand points back by the sweep angle
    loc = kin.hand_direction_local(np.zeros(kin.n_wings))[0]
    assert loc[0] == pytest.approx(math.cos(deg(20))) and loc[1] == pytest.approx(-math.sin(deg(20)))


def test_fold_profiles():
    ph = np.linspace(0, 2 * math.pi, 361)
    kin = WingKinematics(spec_with())
    P = np.repeat(ph[:, None], kin.n_wings, 1)
    np.testing.assert_allclose(kin.fold_shape(P)[:, 0], 0.5 * (1 + np.cos(ph)), atol=1e-12)
    kin = WingKinematics(spec_with(fold_profile="plateau", fold_duty=0.4, fold_sharpness=6.0,
                                   fold_phase_deg=30.0))
    s = kin.fold_shape(P)[:, 0]
    assert s.min() == pytest.approx(0.0, abs=1e-12) and s.max() == pytest.approx(1.0, abs=1e-12)
    assert ph[np.argmax(s)] == pytest.approx(deg(30), abs=deg(1.01))
    assert 0.3 < np.mean(s > 0.5) < 0.5                       # folded over ~40 % of the beat
    table = tuple(np.linspace(0, 1, 9)[:-1])
    spec = spec_with(fold_profile="table", fold_table=list(table))
    kin = WingKinematics(spec)
    s = kin.fold_shape(P)[:, 0]
    k = np.arange(8) * 45
    np.testing.assert_allclose(s[k], table, atol=1e-12)
    # fold_target uses the profile and clips to fold_max
    cmd = Command(fold_stroke=deg(90)).to_array(spec.defaults)
    t = kin.fold_target(ph, np.repeat(cmd[None], len(ph), 0))
    assert t.max() == pytest.approx(deg(75))


@pytest.mark.parametrize("wing, message", [
    (dict(fold_axis_tilt_deg=95.0), "fold_axis_tilt_deg"),
    (dict(hand_sweep_deg=50.0), "hand_sweep_deg"),
    (dict(fold_overlap=1.5), "fold_overlap"),
    (dict(fold_profile="square"), "fold_profile"),
    (dict(fold_profile="table"), "fold_table"),
    (dict(fold_table=[0, 1, 0, 1]), "fold_table"),
    (dict(fold_profile="table", fold_table=[0, 1, 2, 0]), "fold_table"),
    (dict(fold_duty=0.99), "fold_duty"),
    (dict(fold_phase_deg=200.0), "fold_phase_deg"),
])
def test_wrist_keys_are_validated(wing, message):
    with pytest.raises(SpecError, match=message):
        spec_with(**wing)
    data = copy.deepcopy(BIRD)
    data["wings"][0].update(fold_axis_tilt_deg=30.0)        # no wrist
    with pytest.raises(SpecError, match="wrist"):
        ModelSpec.from_dict(data)


def test_published_models_keep_the_default_fold():
    for name in ("crow", "pigeon"):
        path = ROOT / "models" / name
        if not path.exists():
            continue
        kin = WingKinematics(load_model(path).spec)
        assert not kin.general_fold and kin.default_profile


def test_custom_strip_masses():
    spec = spec_with()
    kin = WingKinematics(spec)
    S = kin.n_strips
    with pytest.raises(ValueError):
        AeroOptions(wing_mass="custom")
    with pytest.raises(ValueError):
        AeroOptions(strip_mass_kg=(0.01,) * S)
    from ornizoo.unsteady import UnsteadyAeroModel
    m = tuple(np.linspace(0.02, 0.005, S))
    model = UnsteadyAeroModel(spec, kin, AeroOptions(wing_mass="custom", strip_mass_kg=m,
                                                     mass_chord_frac=(0.25,) * S))
    np.testing.assert_allclose(model.strip_mass.reshape(kin.n_wings, S), np.array([m, m]))
    np.testing.assert_allclose(model.cg_offset, 0.0, atol=1e-15)   # mass on the feather axis


# --- passive wrist ---------------------------------------------------------------------

def passive(**kw):
    spec = spec_with(fold_axis_tilt_deg=60.0, fold_overlap=0.0, fold_max_deg=75)
    cmd = Command(freq=4.0, stroke_amp=0.0, feather_amp=0.0, fold_stroke=0.0)
    return PassiveWrist(spec, cmd, 8.0, n_phase=90, psi_step_deg=1.0, **kw)


def test_passive_wrist_free_oscillation_period():
    """No air, no gravity, wing still: the hand on its spring is a pendulum
    of period 2 pi sqrt(I / k) about the fold axis."""
    pw = passive(aero_scale=0.0, gravity=False)
    pw.m22[:] = 0.0                                       # no air added mass either
    I = pw.hand_inertia_about_axis()
    k = 0.5
    h = Hinge(k=k, preload=-k * deg(80), stop_deg=-60.0, max_deg=89.0)   # neutral at 20 deg
    r = pw.run(h, cycles=1, steps_per_cycle=4000, psi0_deg=30.0)
    psi = np.degrees(r.psi)
    up = np.flatnonzero((psi[:-1] < 20.0) & (psi[1:] >= 20.0))
    assert len(up) >= 2
    period = (up[1] - up[0]) * (r.t[1] - r.t[0])
    T = 2 * math.pi * math.sqrt(I / k)
    assert period == pytest.approx(T, rel=0.02)
    assert psi.max() == pytest.approx(30.0, abs=0.3) and psi.min() == pytest.approx(10.0, abs=0.3)


def test_passive_wrist_gravity_seats_or_folds_by_sign():
    """Wing still and level, no air: gravity folds a tilted-down hand off its
    stop against a soft spring; a stiff preloaded spring holds it."""
    pw = passive(aero_scale=0.0)
    soft = pw.run(Hinge(k=0.001), cycles=2, steps_per_cycle=800)
    stiff = pw.run(Hinge(k=0.05, preload=0.2), cycles=2, steps_per_cycle=800)
    assert np.degrees(soft.psi).max() > 10.0
    assert np.degrees(stiff.psi).max() < 0.5


def test_prescribed_fold_moment_balances():
    """The drive moment from ``prescribed`` reproduces the imposed fold when
    applied as a hinge moment (constant moment check at a static fold)."""
    pw = passive(aero_scale=0.0)
    res = pw.prescribed(lambda ph: deg(30.0), n=90)
    # static hand, wing still: the drive holds gravity alone
    assert np.ptp(res["moment"]) < 1e-9
    assert abs(res["moment"][0]) > 0.0 and np.all(res["power"] == 0.0)


# --- Ptera bridge: split wrist -------------------------------------------------------

def test_split_wrist_export_and_overlap_check():
    crow = load_model(ROOT / "models" / "crow").spec
    one = pb.export_flapping(crow, Command(), 9.0, -2.0, "a", steps_per_cycle=40)
    ov = pb.wrist_panel_overlap(one)
    # the default in-plane 30 deg fold folds the first hand panel over itself
    assert ov["le_min"] > 0 and ov["te_min"] < 0 and ov["te_inverted_steps"] > 0
    flat = pb.export_flapping(crow, Command(fold_stroke=0.0), 9.0, -2.0, "b", steps_per_cycle=40)
    assert pb.wrist_panel_overlap(flat)["te_inverted_steps"] == 0
    two = pb.export_flapping(crow, Command(), 9.0, -2.0, "c", steps_per_cycle=40,
                             split_wrist=True, hand_offset=0.005)
    g = two["geometry"]
    a, b = g["surfaces"]
    assert a[1] == b[0] and b[1] == len(g["r"])
    assert len(two["mesh"]["spanwise_per_segment"]) == len(g["r"]) - 1
    le = np.array(g["le"])
    nr = np.array(g["normal"])
    # the hand's root sits on the arm's tip, lifted 5 mm along the hand normal
    gap = le[:, b[0]] - le[:, a[1] - 1]
    np.testing.assert_allclose(np.einsum("ki,ki->k", gap, nr[:, b[0]]), 0.005, atol=2e-4)


def test_fold_table_in_export():
    crow = load_model(ROOT / "models" / "crow").spec
    tab = deg(10.0) * np.ones(8)
    case = pb.export_flapping(crow, Command(), 9.0, -2.0, "t", steps_per_cycle=40, fold_table=tab)
    np.testing.assert_allclose(case["geometry"]["fold_deg"], 10.0, atol=1e-9)
