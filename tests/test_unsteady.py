"""Tests of the unsteady aerodynamic model (``aero_model="unsteady"``,
ornizoo/unsteady.py): the quasi-steady limit, analytic checks (plate added
mass, Wagner step, Theodorsen), energy bookkeeping and fairness, model
selection (API and CLI). The comparisons with measurements are in
test_aero_validation.py.

Run with ``pytest -s`` to see the measured numbers.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from ornizoo import (Command, ModelSpec, Simulation, load_model, use_aero_model,
                     wind_tunnel)
from ornizoo.aero import RHO, AeroModel
from ornizoo.aero_validation import Tank, jones_c, theodorsen
from ornizoo.cli import main as cli_main
from ornizoo.unsteady import (JONES_A, JONES_B, QUASI_STEADY_LIMIT, UNSTEADY, AeroOptions,
                              UnsteadyAeroModel, get_default_aero_model, resolve_aero_model)

from test_core import BIRD, HOVER, ROOT, make_spec, mechanical_energy, random_commands, two_pairs

ZOO = ["hummingbird", "swift", "dragonfly", "crow"]
NONE = replace(QUASI_STEADY_LIMIT, polar="plate")   # every unsteady term off


# --- selection ---------------------------------------------------------------------

def test_default_is_quasi_steady_and_selection_works():
    assert get_default_aero_model() == "quasi_steady"
    spec = make_spec(HOVER)
    assert type(Simulation(spec).aero) is AeroModel
    assert isinstance(Simulation(spec, aero_model="unsteady").aero, UnsteadyAeroModel)
    with use_aero_model("unsteady"):
        assert isinstance(Simulation(spec).aero, UnsteadyAeroModel)
    assert type(Simulation(spec).aero) is AeroModel
    assert resolve_aero_model("unsteady") == UNSTEADY
    with pytest.raises(ValueError):
        Simulation(spec, aero_model="cfd")
    with pytest.raises(ValueError):
        AeroOptions(elastic_recovery=1.5)


def test_cli_aero_flag(tmp_path):
    from ornizoo.unsteady import set_default_aero_model
    try:
        cli_main(["fly", str(ROOT / "models" / "hummingbird"), "--seconds", "0.2",
                  "--every", "0.1", "--aero", "unsteady"])
        assert get_default_aero_model() == "unsteady"
    finally:
        set_default_aero_model("quasi_steady")
    # Official results files are only written with the default model.
    out = tmp_path / "x.json"
    with pytest.raises(SystemExit):
        cli_main(["run", str(ROOT / "models" / "hummingbird"), "--json", str(out),
                  "--aero", "unsteady"])
    assert not out.exists()
    assert get_default_aero_model() == "quasi_steady"


# --- the quasi-steady model is a limit of the unsteady one --------------------------

@pytest.mark.parametrize("name", ZOO)
def test_quasi_steady_limit_reproduces_the_default_model(name):
    """AeroOptions with every unsteady term off and the plate polar flies
    the same trajectory as aero.AeroModel, to round-off."""
    entry = load_model(ROOT / "models" / name)
    runs = []
    for model in (None, QUASI_STEADY_LIMIT):
        sim = Simulation(entry.spec, aero_model=model)
        sim.reset(pos=(0, 0, 50), vel=(entry.spec.cruise_speed or 0.0, 0, 0))
        ctrl = entry.make_controller({})
        for _ in range(round(0.3 * entry.spec.control_rate)):
            sim.step(ctrl.act(sim.observe()))
        runs.append((sim.pos.copy(), sim.vel.copy(), sim.energy_used))
    (p0, v0, e0), (p1, v1, e1) = runs
    print(f"\n{name}: |dpos| {np.abs(p1 - p0).max():.2e} m, energy {e0:.6f} / {e1:.6f} J")
    assert np.allclose(p0, p1, atol=1e-9) and np.allclose(v0, v1, atol=1e-8)
    assert e1 == pytest.approx(e0, rel=1e-9)


def test_quasi_steady_limit_at_low_reduced_frequency():
    """With the author's plate polar, the unsteady terms (Wagner, dynamic
    stall, rotational circulation, added mass, centre of pressure) vanish as
    the reduced frequency k = pi f c / U goes to 0: the mean lift of a slowly
    flapping bird wing tends to the quasi-steady one, and differs at high k."""
    spec = make_spec(BIRD)
    terms = replace(UNSTEADY, polar="plate", inertia=False, power_clip="strip")
    air = (12.0, 0.0, 0.0)
    out = {}
    for f in (0.25, 8.0):
        cmd = Command(freq=f, stroke_amp=math.radians(35), feather_amp=math.radians(10))
        qs = wind_tunnel(spec, cmd, airspeed=air, aero_model=QUASI_STEADY_LIMIT, cycles=2)
        us = wind_tunnel(spec, cmd, airspeed=air, aero_model=terms, cycles=2)
        k = math.pi * f * 0.11 / 12.0
        out[f] = (us.force[2] - qs.force[2]) / qs.weight
        print(f"\nk = {k:.4f}: lift / weight quasi-steady {qs.force[2] / qs.weight:.4f}, "
              f"unsteady terms {us.force[2] / us.weight:.4f}")
    assert abs(out[0.25]) < 0.01
    assert abs(out[8.0]) > 2 * abs(out[0.25])


# --- analytic checks ---------------------------------------------------------------

def _tank_forces(options, phi, theta, dt, rest=None):
    tank = Tank(0.05, 0.01, options, dt, induced=False, strips=8, planform="linear")
    f, p = tank.run(phi, theta, math.pi / 2, 1.0, rest=rest)
    return tank, f, p


def test_plate_added_mass():
    """A plate accelerated normal to itself from rest: the extra normal force
    of the added-mass term is m22 a per strip, m22 = rho pi c^2 / 4 dr (the
    classical 2D result), summed over the strips (a = r phi'')."""
    dt, n = 1e-4, 200
    acc = 50.0                                    # rad/s^2
    t = np.arange(1, n + 1) * dt
    phi = 0.5 * acc * t * t
    theta = np.full(n, math.pi / 2)               # chord vertical: pure normal motion
    am = replace(NONE, added_mass=True)
    tank, f_on, _ = _tank_forces(am, phi, theta, dt, rest=(0.0, math.pi / 2))
    _, f_off, _ = _tank_forces(NONE, phi, theta, dt, rest=(0.0, math.pi / 2))
    kin = tank.kin
    c, area, r = kin.strip_chord_len, kin.strip_area, kin.strip_r
    expected = (RHO * math.pi * c * c / 4 * (area / c) * r * acc).sum()   # both wings
    extra = -(f_on - f_off)[n // 2:, 0]           # opposes the acceleration (+x at phi = 0)
    print(f"\nadded mass force {extra.mean():.3e} N, theory {expected:.3e} N")
    assert extra.mean() == pytest.approx(expected, rel=0.02)


def test_added_mass_has_zero_mean_over_a_cycle():
    """Harmonic flapping in still air: the added-mass force is the time
    derivative of a periodic impulse, so its cycle mean is ~0."""
    f, dt = 20.0, 1.0 / 20.0 / 400
    t = np.arange(1, 1601) * dt
    ph = 2 * math.pi * f * t
    phi = 1.0 * np.sin(ph)
    theta = math.pi / 2 - 1.0 * np.tanh(2 * np.cos(ph)) / math.tanh(2)
    am = replace(NONE, added_mass=True)
    _, f_on, _ = _tank_forces(am, phi, theta, dt)
    _, f_off, _ = _tank_forces(NONE, phi, theta, dt)
    d = (f_on - f_off)[-400:]
    peak = np.abs(d).max()
    print(f"\nadded mass: cycle-mean force {d.mean(axis=0)} N, peak {peak:.3e} N")
    assert np.all(np.abs(d.mean(axis=0)) < 0.01 * peak)


def test_wagner_step_response():
    """Impulsive start at a small angle of attack (attached flow, Re 1e5):
    the circulatory lift follows R. T. Jones' Wagner approximation
    phi(s) = 1 - 0.165 exp(-0.0455 s) - 0.335 exp(-0.3 s), s in semichords."""
    opts = replace(UNSTEADY, polar="literature", rotational=False, added_mass=False,
                   dynamic_stall=False, centre_of_pressure=False, inertia=False)
    chord = 0.05
    tank = Tank(0.05, chord, opts, 1e-4, induced=False, strips=4)
    tank.kin.strip_r += 2.0                      # strips 2 m from the hinge: uniform speed
    U = 30.0                                     # Re = 1e5
    omega = U / 2.025
    dt = 1e-4
    n = 3000
    t = np.arange(1, n + 1) * dt
    phi = omega * t
    theta = np.full(n, math.radians(3.0))
    f, _ = tank.run(phi, theta, math.pi / 2, omega / (2 * math.pi), rest=(0.0, theta[0]))
    lift = f[:, 2]
    s = 2 * U * t / chord
    expected = 1 - JONES_A[0] * np.exp(-JONES_B[0] * s) - JONES_A[1] * np.exp(-JONES_B[1] * s)
    ratio = lift / lift[-1] * expected[-1]
    sel = s > 1.0
    err = np.abs(ratio[sel] - expected[sel]).max()
    print(f"\nWagner step: phi(s=2) {np.interp(2, s, ratio):.3f} (Jones "
          f"{np.interp(2, s, expected):.3f}), max error {err:.4f}")
    assert err < 0.01
    assert 0.5 < ratio[sel][0] < 0.7


def test_jones_approximation_matches_theodorsen():
    """The two-state Wagner model implies C(k) within 0.02 of Theodorsen's
    function (Bessel functions by quadrature) for 0.02 <= k <= 2."""
    errs = []
    for k in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        c_t, c_j = theodorsen(k), jones_c(k)
        errs.append(abs(c_t - c_j))
        print(f"\nk {k:5.2f}: Theodorsen {c_t.real:.4f}{c_t.imag:+.4f}i, "
              f"Jones {c_j.real:.4f}{c_j.imag:+.4f}i")
    assert theodorsen(0.5) == pytest.approx(complex(0.5979, -0.1507), abs=2e-3)
    assert max(errs) < 0.02


# --- energy bookkeeping and fairness ---------------------------------------------------

def test_inertial_work_telescopes_over_a_cycle():
    """Wing kinetic energy is periodic: over whole wingbeats the inertial
    power integrates to zero, so with elastic_recovery = 1 (and the wing-level
    clip) a model pays only its aerodynamic power, and with 0 it pays the
    positive part of the inertial power too."""
    spec = make_spec(HOVER)
    p = {}
    for eta in (0.0, 1.0):
        opts = replace(UNSTEADY, elastic_recovery=eta)
        p[eta] = wind_tunnel(spec, aero_model=opts, cycles=5).power
    no_mass = wind_tunnel(spec, aero_model=replace(UNSTEADY, inertia=False), cycles=5).power
    print(f"\npower: no wing mass {no_mass:.4f} W, eta 1 {p[1.0]:.4f} W, eta 0 {p[0.0]:.4f} W")
    assert p[1.0] == pytest.approx(no_mass, rel=0.05)
    assert p[0.0] > p[1.0]


@pytest.mark.parametrize("base", [HOVER, BIRD, two_pairs(HOVER)])
def test_every_strip_motion_is_paid_for_unsteady(base):
    """As test_core.test_every_strip_motion_is_paid_for, with the unsteady
    model: random commands in still air, the body never gains more
    mechanical energy than the energy counted."""
    spec = ModelSpec.from_dict(base)
    rng = np.random.default_rng(5)
    for _ in range(2):
        sim = Simulation(spec, aero_model="unsteady")
        sim.reset(pos=(0, 0, 200))
        before = mechanical_energy(sim)
        for cmd in random_commands(spec, rng, round(1.0 * spec.control_rate)):
            sim.step(cmd)
        gained = mechanical_energy(sim) - before
        print(f"\n{spec.name}: gained {gained:.4f} J, counted {sim.energy_used:.4f} J")
        assert gained <= sim.energy_used + 1e-9


def test_feathering_is_paid_for_and_creeps_on_an_empty_battery():
    """With the unsteady model feathering moves mass and force (rotational
    circulation, added mass, pitching moments), so it costs energy; after
    the battery is empty the feather fields only creep and waggling them
    makes no thrust (as test_mechanisms.test_no_free_work_after_the_battery_is_empty)."""
    spec = make_spec(BIRD)
    sim = Simulation(spec, aero_model="unsteady")
    sim.reset(vel=(12.0, 0, 0))
    for i in range(40):
        s = 1.0 if (i // 2) % 2 else -1.0
        sim.step(Command(freq=0.0, stroke_amp=0.0, feather_bias=s * math.radians(15),
                         feather_amp=s * math.radians(20)))
    assert sim.energy_used > 0.0

    def run(waggle: bool) -> float:
        sim = Simulation(spec, battery_J=1e-9, aero_model="unsteady")
        sim.reset(vel=(12.0, 0, 0))
        sim.step(Command())
        assert sim.battery_empty
        fx = 0.0
        n = round(1.0 * spec.control_rate)
        for i in range(n):
            s = 1.0 if (i // 2) % 2 else -1.0
            cmd = Command(freq=0.0, stroke_amp=0.0, feather_amp=0.0)
            if waggle:
                cmd = Command(freq=0.0, stroke_amp=0.0, feather_bias=s * math.radians(15),
                              feather_amp=s * math.radians(20))
            wrench = sim._advance(np.clip(cmd.to_array(spec.defaults), sim._lo, sim._hi),
                                  sim.substeps, integrate=False)
            fx += wrench[0] / sim.substeps
        return fx / n

    still, waggle = run(False), run(True)
    w = spec.mass * 9.81
    print(f"\nempty battery: mean Fx still {still:+.4f} N, waggling {waggle:+.4f} N")
    assert waggle - still < 0.005 * w


def test_gliding_costs_nothing():
    """Wings held still (no flapping, no feathering): zero power."""
    sim = Simulation(make_spec(BIRD), aero_model="unsteady")
    sim.reset(vel=(12.0, 0, 0))
    for _ in range(100):
        sim.step(Command(freq=0.0, stroke_amp=0.0))
    before = sim.energy_used
    for _ in range(20):
        sim.step(Command(freq=0.0, stroke_amp=0.0))
    assert sim.energy_used - before < 1e-6


@pytest.mark.parametrize("name", ZOO)
def test_zoo_flies_with_the_unsteady_model(name):
    """Smoke test: every zoo model runs 1 s under its own controller with the
    unsteady model without a numerical blow-up (crashing into the ground
    is allowed: the controllers are tuned for the quasi-steady model)."""
    entry = load_model(ROOT / "models" / name)
    sim = Simulation(entry.spec, aero_model="unsteady")
    sim.reset(pos=(0, 0, 50), vel=(entry.spec.cruise_speed or 0.0, 0, 0))
    ctrl = entry.make_controller({})
    for _ in range(round(1.0 * entry.spec.control_rate)):
        sim.step(ctrl.act(sim.observe()))
    assert np.all(np.isfinite(sim.pos)) and np.all(np.isfinite(sim.vel))
    assert sim.energy_used > 0


# --- hinge springs (wings[i].spring) ---------------------------------------------------

def _with_spring(base: dict, **spring) -> dict:
    data = copy.deepcopy(base)
    for w in data["wings"]:
        w["spring"] = dict(spring)
    return data


def test_spring_spec_parsing_mass_and_limits():
    """The spring block parses, its mass (largest storable energy / 1000 J/kg)
    counts in min_mass, and the loss floor and signs are enforced. Models
    without a spring have no spring mass and no simulated spring."""
    from ornizoo.spec import SPRING_ENERGY_DENSITY, SPRING_LOSS_MIN, SpecError
    plain = make_spec(HOVER)
    assert plain.wings[0].spring is None and plain.spring_mass == 0.0
    spec = ModelSpec.from_dict(_with_spring(HOVER, flap_stiffness=0.05))
    sp = spec.wings[0].spring
    assert sp.loss == SPRING_LOSS_MIN and sp.feather_rest_deg is None
    flap, feather = spec.spring_deflection_max(spec.wings[0])
    assert flap > math.radians(spec.limits.stroke_amp_max_deg)
    assert spec.spring_mass == pytest.approx(2 * 0.5 * 0.05 * flap ** 2 / SPRING_ENERGY_DENSITY)
    assert spec.min_mass == pytest.approx(plain.min_mass + spec.spring_mass)
    for bad, match in (({"flap_stiffness": 0.05, "loss": 0.01}, "loss"),
                       ({"flap_stiffness": -1.0}, "flap_stiffness"),
                       ({"feather_stiffness": 0.01, "flap_rest_deg": 120}, "flap_rest_deg")):
        with pytest.raises(SpecError, match=match):
            ModelSpec.from_dict(_with_spring(HOVER, **bad))
    heavy = _with_spring(HOVER, flap_stiffness=200.0)      # spring heavier than the model
    with pytest.raises(SpecError, match="min_mass|mass"):
        ModelSpec.from_dict(heavy)
    assert not Simulation(plain, aero_model="unsteady").aero.has_springs
    assert Simulation(spec, aero_model="unsteady").aero.has_springs


def test_spring_is_ignored_by_the_quasi_steady_model():
    """Under the default model a declared spring changes nothing but the mass
    floor: same trajectory, same energy as without it."""
    a = Simulation(make_spec(HOVER))
    b = Simulation(ModelSpec.from_dict(_with_spring(HOVER, flap_stiffness=0.05)))
    for sim in (a, b):
        sim.reset(pos=(0, 0, 20))
        for _ in range(40):
            sim.step(Command())
    assert np.array_equal(a.pos, b.pos) and a.energy_used == b.energy_used


def test_resonant_spring_must_be_earned():
    """Hummingbird-scale wing in the hover rig (HOVER_CASES['hummingbird']):
    a flap spring tuned to the flapping frequency (k = I omega^2) removes most
    of the inertial power; the same spring at a quarter or four times the
    stiffness saves much less, a lossier spring saves less, and the forces
    are unchanged (the spring torque is internal)."""
    from ornizoo.aero_validation import flapping_spring, hover
    k = flapping_spring("hummingbird")
    lift0, none = hover("hummingbird", 45.0)
    _, aero = hover("hummingbird", 45.0, aero_only=True)
    res = {f: hover("hummingbird", 45.0, spring=dict(k, flap_stiffness=k["flap_stiffness"] * f))
           for f in (0.25, 1.0, 4.0)}
    _, lossy = hover("hummingbird", 45.0, spring=dict(k, loss=0.3))
    print(f"\nW/kg: aero only {aero:.1f}, no spring {none:.1f}, spring x0.25 {res[0.25][1]:.1f}, "
          f"x1 {res[1.0][1]:.1f}, x4 {res[4.0][1]:.1f}, loss 0.3 {lossy:.1f}")
    for lift, _ in res.values():
        assert lift == pytest.approx(lift0, rel=1e-9)
    tuned = res[1.0][1]
    assert aero < tuned < none
    assert none - tuned > 0.6 * (none - aero)          # most of the inertial power recovered
    assert res[0.25][1] > tuned + 0.25 * (none - tuned)
    assert res[4.0][1] > tuned + 0.25 * (none - tuned)
    assert lossy > tuned


def test_spring_energy_is_paid_for():
    """A model with springs still never gains more mechanical energy than
    the energy counted (random commands, as test_every_strip_motion_is_paid_for)."""
    spec = ModelSpec.from_dict(_with_spring(HOVER, flap_stiffness=0.05, feather_stiffness=0.002))
    rng = np.random.default_rng(7)
    sim = Simulation(spec, aero_model="unsteady")
    sim.reset(pos=(0, 0, 200))
    before = mechanical_energy(sim)
    for cmd in random_commands(spec, rng, round(1.0 * spec.control_rate)):
        sim.step(cmd)
    gained = mechanical_energy(sim) - before
    print(f"\nspring model: gained {gained:.4f} J, counted {sim.energy_used:.4f} J")
    assert gained <= sim.energy_used + 1e-9
    assert sim.energy_used > 0


def test_initial_spring_energy_is_charged_at_reset():
    """A model whose wings start away from the spring rest angles pays for
    the energy already stored in the springs, (1 + loss) E, at reset."""
    spec = ModelSpec.from_dict(_with_spring(HOVER, flap_stiffness=0.05, feather_stiffness=0.002,
                                            loss=0.1))
    sim = Simulation(spec, aero_model="unsteady")
    sim.reset(pos=(0, 0, 20))
    stored = float(sim.aero._es_prev.sum())
    print(f"\nstored {stored:.3e} J, charged {sim.energy_used:.3e} J")
    assert stored > 0
    assert sim.energy_used == pytest.approx(1.1 * stored, rel=1e-9)
    plain = Simulation(make_spec(HOVER), aero_model="unsteady")
    plain.reset(pos=(0, 0, 20))
    assert plain.energy_used == 0.0


def test_camber_aware_lev_polar():
    """One formula, signed camber: zero camber is a pure normal force plus
    friction (no leading-edge thrust); positive camber (concave side loaded)
    adds lift and leans the force forward; the sign-flipped camber loses
    lift; the pressure force never leans ahead of the flow normal (no
    negative pressure drag) for any camber within the spec limit."""
    from ornizoo.aero_validation import revolving_wing
    up, flat, inv = (revolving_wing(45, 1.0e4, "unsteady", camber_deg=d) for d in (9.0, 0.0, -9.0))
    print(f"\n45 deg CL/CD: +9 {up}, 0 {flat}, -9 {inv}")
    assert up[0] > flat[0] > inv[0]
    assert up[1] < flat[1]                       # leading-edge thrust lowers the drag
    for d in (-10.0, -5.0, 0.0, 5.0, 10.0):
        for a in (5, 20, 45, 70, 90):
            cl, cd = revolving_wing(a, 1.0e4, "unsteady", camber_deg=d, steps=400)
            assert cd > 0.0


def test_scaled_wing_mass_rule():
    """wing_mass="scaled": areal density 0.648 kg/m^2 per m of wing length
    (Lehmann & Dickinson 1997: thickness 5.4e-4 R, density 1200 kg/m^3),
    capped at the fairness floor; the default stays at the floor."""
    from ornizoo.unsteady import WING_AREAL_PER_LENGTH, make_aero
    from ornizoo.kinematics import WingKinematics
    from ornizoo.spec import AREAL_DENSITY
    spec = make_spec(HOVER)
    kin = WingKinematics(spec)
    floor = make_aero(spec, kin, UNSTEADY, 1e-4)
    scaled = make_aero(spec, kin, replace(UNSTEADY, wing_mass="scaled"), 1e-4)
    R = spec.wings[0].span
    ratio = scaled.wing_mass / floor.wing_mass
    print(f"\nR {R} m: scaled / floor wing mass {ratio}")
    assert np.allclose(ratio, min(1.0, WING_AREAL_PER_LENGTH * R / AREAL_DENSITY["rigid"]))
    assert UNSTEADY.wing_mass == "floor"
    with pytest.raises(ValueError, match="wing_mass"):
        AeroOptions(wing_mass="heavy")


def test_stroke_deviation_kinematics():
    """wings[i].stroke_deviation_deg: the span axis leaves the stroke plane
    by eps = -(E/2) cos(2 ph + psi) ("U": up at both reversals, down at
    mid-stroke for psi = 0). Zero deviation changes nothing; the two wings
    stay mirror images; the limit is enforced."""
    from ornizoo.kinematics import WingKinematics
    from ornizoo.spec import SpecError
    base = make_spec(HOVER)
    data = copy.deepcopy(HOVER)
    for w in data["wings"]:
        w["stroke_deviation_deg"] = 20.0
    dev = ModelSpec.from_dict(data)
    k0, k1 = WingKinematics(base), WingKinematics(dev)
    cmd = Command().to_array(base.defaults)
    ph = np.array([0.0, math.pi / 2])                  # mid-stroke, reversal
    cmds = np.repeat(cmd[None], 2, 0)
    fold = np.zeros((2, k0.n_wings))
    g0 = k0.strip_geometry(ph, cmds, fold)
    g1 = k1.strip_geometry(ph, cmds, fold)
    beta = math.radians(base.wings[0].stroke_plane_deg)    # stroke-plane normal:
    n = np.array([-math.sin(beta), 0.0, math.cos(beta)])
    elev = np.degrees(np.arcsin(g1["span"] @ n))       # (2, W)
    print(f"\nelevation mid-stroke {elev[0]}, reversal {elev[1]}")
    assert np.allclose(elev[0], -10.0, atol=1e-6) and np.allclose(elev[1], 10.0, atol=1e-6)
    assert np.allclose(g0["span"] @ n, 0.0, atol=1e-12)
    # mirror images: y components opposite, x and z equal
    s = g1["pos"]
    assert np.allclose(s[:, 0, :, 0], s[:, 1, :, 0]) and np.allclose(s[:, 0, :, 1], -s[:, 1, :, 1])
    assert np.allclose(s[:, 0, :, 2], s[:, 1, :, 2])
    for w in data["wings"]:
        w["stroke_deviation_deg"] = 50.0
    with pytest.raises(SpecError, match="stroke_deviation_deg"):
        ModelSpec.from_dict(data)


def test_hover_twist_and_deviation_do_not_close_the_gap():
    """Hover rig, aerodynamic power only (Stage A3). Spanwise twist (Maeda
    et al. 2017: about -30 deg at 80 % span) and a 25 deg U-shaped stroke
    deviation (Fry et al. 2005: 'over 25 deg', twice the wingbeat
    frequency) change the best weight support of the hummingbird at 170 deg
    by a few per cent only (measured -3 % and -6 %) and lower the
    aerodynamic power at the best angle (twist). Asserted so that a change
    is noticed."""
    from ornizoo.aero_validation import hover

    def best(**kw):
        rows = [hover("hummingbird", a, 170.0, aero_only=True, **kw) for a in (55, 60, 65, 70)]
        return max(rows, key=lambda r: r[0])

    base, tw, dv = best(), best(twist_deg=-30), best(deviation_deg=25)
    print(f"\nhummingbird 170: base {base}, twist -30 {tw}, deviation 25 {dv}")
    assert -0.08 < tw[0] / base[0] - 1 < 0.0 and tw[1] < base[1]
    assert -0.10 < dv[0] / base[0] - 1 < 0.0
