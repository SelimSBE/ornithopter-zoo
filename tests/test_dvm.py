"""Verification of the offline 2-D discrete-vortex reference solver
(ornizoo/reference/dvm.py) against exact linear theory, and its numerical
invariants. Results and their discussion: docs/physics.md, "Reference
solver: 2-D discrete-vortex method".

Tolerances are the measured errors at the default resolution (dt = 0.02
chords of travel, core 0.02 c) rounded up, NOT tuned to pass: they record
the first-order discretisation error of the near wake, which falls when
dt is halved (``test_theodorsen_converges_in_dt``, slow).

Default run: about 15 s. ``pytest -m slow`` adds the low-frequency
Theodorsen cases, the convergence study and a hover recompute (about 3
minutes).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ornizoo.aero_validation import theodorsen as theodorsen_quadrature
from ornizoo.reference.dvm import DVM, forward_motion, hover_motion
from ornizoo.reference.theory import bessel_jy, theodorsen, theodorsen_lift, wagner
from ornizoo.unsteady import JONES_A, JONES_B

REF = Path(__file__).resolve().parent.parent / "ornizoo" / "reference" / "hover_reference.json"


def _harmonic(t, f, omega, period):
    m = t > t[-1] - period
    return 2.0 * np.mean(f[m] * np.exp(-1j * omega * t[m]))


def test_bessel_and_theodorsen():
    """Series/asymptotic Bessel functions satisfy the Wronskian
    J1 Y0 - J0 Y1 = 2/(pi x) to 1e-10 on both sides of the switch at x = 12,
    and C(k) agrees with the independent quadrature of aero_validation."""
    x = np.array([1e-3, 0.05, 0.5, 3.0, 11.99, 12.01, 30.0, 80.0])
    j0, y0 = bessel_jy(0, x)
    j1, y1 = bessel_jy(1, x)
    assert np.max(np.abs((j1 * y0 - j0 * y1) * math.pi * x / 2 - 1)) < 1e-10
    for k in (0.05, 0.2, 0.5, 1.0, 2.0):
        assert abs(theodorsen(k)[0] - theodorsen_quadrature(k)) < 1e-6


def test_wagner_function_and_jones_coefficients():
    """Exact Wagner function by Fourier inversion of C(k): phi(0) = 1/2,
    increasing, -> 1 with the known 1 - O(1/s) tail. R. T. Jones'
    two-exponential approximation used by the fast model (coefficients
    quoted from memory in docs/physics.md) is within 0.01 of it for
    0 <= s <= 100: this verifies those coefficients independently."""
    s = np.array([0.0, 0.5, 1, 2, 5, 10, 20, 50, 100])
    phi = wagner(s)
    assert abs(phi[0] - 0.5) < 1e-6
    assert np.all(np.diff(phi) > 0)
    assert 0.985 < phi[-1] < 0.995
    jones = 1.0 - (JONES_A[None, :] * np.exp(-JONES_B[None, :] * s[:, None])).sum(1)
    assert np.max(np.abs(jones - phi)) < 0.01


def test_wagner_indicial_lift_and_steady_lift_slope():
    """Impulsively started flat plate at 3 deg, attached flow (no
    leading-edge shedding): CL(s) / (2 pi sin a) follows Wagner's function
    within 0.035 from s = 0.5 semichords and within 0.006 from s = 10; at
    s = 20 the lift slope is 2 pi within 1 % of the Wagner value. The
    impulse and unsteady-Bernoulli forces agree within 1 % after s = 1."""
    a = math.radians(3.0)
    r = DVM(lesp_crit=np.inf).run(forward_motion(1.0, a), 10.0, 0.02)
    s = 2.0 * r.t
    ratio = r.force[:, 1] / 0.5 / (2 * math.pi * math.sin(a))
    rb = r.force_bernoulli[:, 1] / 0.5 / (2 * math.pi * math.sin(a))
    idx = np.array([np.argmin(abs(s - x)) for x in (0.5, 1, 2, 5, 10, 15, 20)])
    err = ratio[idx] - wagner(s[idx])
    print("\nWagner: s", s[idx], "error", np.round(err, 4))
    assert np.all(np.abs(err) < 0.035)
    assert np.all(np.abs(err[s[idx] >= 10]) < 0.006)
    assert abs(ratio[idx[-1]] / wagner(s[idx[-1]])[0] - 1.0) < 0.01
    late = s >= 1.0
    assert np.max(np.abs(rb[late] / ratio[late] - 1.0)) < 0.01
    assert np.max(np.abs(r.force[s >= 10, 0] / 0.5)) < 0.01        # no drag (d'Alembert)


@pytest.mark.parametrize("k", [0.5, 1.0])
@pytest.mark.parametrize("kind", ["plunge", "pitch"])
def test_theodorsen_harmonic_lift(k, kind):
    """Small harmonic plunge (0.05 c) or pitch about the quarter chord
    (2 deg), attached flow, free wake, three cycles: amplitude of the lift
    within 7 % and phase within 3 deg of Theodorsen (1935). (Measured: +3 to
    +6 %, decreasing with dt; 0.3 to 0.6 % at k = 0.1.)"""
    h, a = (0.05, 0.0) if kind == "plunge" else (0.0, math.radians(2.0))
    omega = 2.0 * k
    T = 2 * math.pi / omega
    r = DVM(lesp_crit=np.inf).run(forward_motion(1.0, 0.0, h_amp=h, a_amp=a, k=k), 3 * T,
                                  min(0.02, T / 150))
    lift = _harmonic(r.t, r.force[:, 1], omega, T)
    theory = theodorsen_lift(k, h_amp=h, a_amp=a) * np.exp(-0.5j * math.pi)   # sin motion
    amp = abs(lift) / abs(theory)
    dph = math.degrees(np.angle(lift / theory))
    print(f"\nk {k} {kind}: amplitude ratio {amp:.4f}, phase error {dph:.2f} deg")
    assert abs(amp - 1.0) < 0.07
    assert abs(dph) < 3.0


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["plunge", "pitch"])
def test_theodorsen_low_frequency(kind):
    """k = 0.1 (wake of one cycle 31 chords long): within 1.5 %, 1 deg."""
    k = 0.1
    h, a = (0.05, 0.0) if kind == "plunge" else (0.0, math.radians(2.0))
    T = 2 * math.pi / (2 * k)
    r = DVM(lesp_crit=np.inf).run(forward_motion(1.0, 0.0, h_amp=h, a_amp=a, k=k), 2 * T, 0.02)
    lift = _harmonic(r.t, r.force[:, 1], 2 * k, T)
    theory = theodorsen_lift(k, h_amp=h, a_amp=a) * np.exp(-0.5j * math.pi)
    assert abs(abs(lift) / abs(theory) - 1.0) < 0.015
    assert abs(math.degrees(np.angle(lift / theory))) < 1.0


@pytest.mark.slow
def test_theodorsen_converges_in_dt():
    """The amplitude error at k = 1 falls as the step is halved: 6.3 %,
    4.9 %, 4.4 % at dt = 0.02, 0.01, 0.005, i.e. towards a dt-independent
    residual of about 4 % (vortex core and placement). The minimum gap of a
    new vortex from the plate must stay below the distance travelled per
    step, so it is set to 0.005 here; with the default (the core, 0.02) the
    error at dt = 0.005 rises again to 7.6 % (docs/physics.md)."""
    k, T = 1.0, math.pi
    theory = abs(theodorsen_lift(k, h_amp=0.05))
    errs = []
    for dt in (0.02, 0.01, 0.005):
        r = DVM(lesp_crit=np.inf, min_gap=0.005).run(
            forward_motion(1.0, 0.0, h_amp=0.05, k=k), 3 * T, dt)
        errs.append(abs(_harmonic(r.t, r.force[:, 1], 2 * k, T)) / theory - 1.0)
    print("\nerrors", np.round(errs, 4))
    assert errs[0] > errs[1] > errs[2] > 0.0
    assert errs[2] < 0.05


def test_amalgamation_conserves_circulation_and_impulse():
    rng = np.random.default_rng(1)
    d = DVM()
    x, z = rng.uniform(-8, 8, 400), rng.uniform(-8, 8, 400)
    g = rng.normal(size=400)
    c2 = np.full(400, d.core ** 2)
    X, Z, G, C2, rg, ri = d._merge(x, z, g, c2, np.zeros(2), 0.0, np.zeros(2))
    assert X.size < 400
    assert abs(G.sum() + rg - g.sum()) < 1e-12
    imp = np.array([(g * z).sum(), -(g * x).sum()])
    assert np.allclose(np.array([(G * Z).sum(), -(G * X).sum()]) + ri, imp, atol=1e-10)


def test_impulsively_started_plate_at_45_deg():
    """Fully separated plate (shedding at both edges), 45 deg: the force is
    a normal force (|CL/CD - 1| < 0.1 averaged over 0.5-4 chords; Sane &
    Dickinson 2001 found the same on their robotic wing), lift is largest
    in the first chord of travel (start-up leading-edge vortex) and stays
    between 1.0 and 3.0 (inviscid 2-D plates are known to over-predict the
    measured 2-D separated force; no published number was opened for this
    case, see docs/physics.md)."""
    r = DVM(lesp_crit=0.0).run(forward_motion(1.0, math.radians(45.0)), 4.0, 0.02)
    cl = r.force[:, 1] / 0.5
    cd = r.force[:, 0] / 0.5                   # plate moves in -x: drag is +x
    m = r.t > 0.5
    assert r.lev_shed.all()
    assert abs(cl[m].mean() / cd[m].mean() - 1.0) < 0.1
    assert cl[(r.t > 0.2) & (r.t < 1.0)].max() >= cl[r.t > 1.0].max() - 0.1
    assert 1.0 < cl[m].mean() < 3.0


def test_stored_hover_reference_flip_timing():
    """Stored separated-flow hover reference (tools/dvm_reference.py),
    without the wake of earlier strokes: nearly periodic (standard error of
    the mean lift over 8 cycles below 5 %; 0.1 % in most cases, 1-4 % for
    the delayed flips at A/c 4 and 6 and the 45-deg deviation case), and a delayed flip gives clearly less lift
    than a symmetric one at every stroke amplitude, as measured on robotic
    wings (Dickinson et al. 1999; Sane & Dickinson 2001). Documented
    disagreement: an advanced flip gives LESS lift than a symmetric one
    here (ratio 0.8-1.0), where the experiments find it best."""
    data = json.loads(REF.read_text())
    for A in (3, 4, 6, 8):
        runs = [data[f"A{A}_{s}"]["no_wake"] for s in ("adv", "sym", "del")]
        adv, sym, dly = (r["CL"] for r in runs)
        print(f"\nA/c {A}: advanced {adv:.2f} symmetric {sym:.2f} delayed {dly:.2f}")
        assert all(r["CL_sem"] < 0.05 * r["CL"] for r in runs)
        assert dly < 0.9 * sym
        assert 0.8 < adv / sym < 1.0


def test_stored_hover_reference_with_wake_is_not_periodic():
    """WITH the wake of earlier strokes the separated 2-D reference is not
    periodic: the standard error of its mean lift over 8 cycles is at least
    5x that of the no-wake run in most cases, which is why it is not used to
    calibrate a wake-capture term (docs/physics.md)."""
    data = json.loads(REF.read_text())
    noisy = [k for k, v in data.items() if v["wake"]["CL_sem"] > 5 * max(v["no_wake"]["CL_sem"], 1e-3)]
    print("\nnot periodic with the wake:", sorted(noisy))
    assert len(noisy) >= len(data) // 2


@pytest.mark.slow
def test_hover_reference_reproduces():
    """Recomputing one stored case gives the same numbers (deterministic)."""
    from ornizoo.reference.hoverset import TRAINING, run_case
    data = json.loads(REF.read_text())
    res = run_case(TRAINING["A3_sym"], wake=False)
    assert res["CL"] == pytest.approx(data["A3_sym"]["no_wake"]["CL"], rel=1e-9)


def test_hover_motion_flip_and_deviation():
    """The section kinematics match aero_validation.hover: leading edge
    first in both half-strokes, mid-stroke angle alpha, U-shaped deviation."""
    mo = hover_motion(4.0, math.radians(40.0), deviation=0.5)
    T = 8.0
    t = np.array([0.0, T / 2])                      # mid-strokes, moving +x then -x
    x, z, psi, vx, vz, _ = mo.state(t)
    ec = np.stack((np.cos(psi), np.sin(psi)), -1)
    assert np.all(np.sign(ec[:, 0]) == -np.sign(vx))        # LE ahead of the TE
    a = np.degrees(np.arctan2(-ec[:, 1], np.abs(ec[:, 0])))  # TE below LE: nose up
    assert np.allclose(a, 40.0)
    assert np.allclose(z, -0.25)
    assert np.isclose(mo.state(np.array([T / 4]))[1][0], 0.25)


def test_rotational_gain_sharpens_the_delayed_flip_penalty():
    """The DVM-fitted rotational gain (unsteady.ROT_GAIN_DVM) lowers the
    fast model's delayed/symmetric lift ratio on the 2-D hover section,
    towards the reference (0.60-0.69), and leaves rot_gain = 1 identical to
    the default model."""
    from ornizoo.reference.hoverset import TRAINING, motion, period, phase_average
    from ornizoo.reference.section import fast_section
    from ornizoo.unsteady import UNSTEADY, UNSTEADY_DVM, AeroOptions

    assert AeroOptions(rot_gain=1.0) == UNSTEADY

    def cl(case, opt):
        T = period(case)
        t, F = fast_section(motion(case), 4 * T, 0.02, opt, re=150.0)
        return phase_average(t, F / 0.5, T)[1][2:, 0].mean()

    ratio = {}
    for opt in (UNSTEADY, UNSTEADY_DVM):
        ratio[opt.rot_gain] = cl(TRAINING["A6_del"], opt) / cl(TRAINING["A6_sym"], opt)
    print("\ndelayed/symmetric, A/c 6:", ratio)
    assert ratio[UNSTEADY_DVM.rot_gain] < ratio[1.0] - 0.01
