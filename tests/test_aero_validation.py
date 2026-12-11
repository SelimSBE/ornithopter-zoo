"""Both aerodynamic models against published measurements (sources and
numbers in ornizoo/aero_validation.py; table and plots from
tools/validate_aero.py, discussed in docs/physics.md).

The tolerances are stated in each test and were NOT tuned per case: they
record how close the unsteady model is, and they fail if a change makes it
worse. Where the quasi-steady model is far off, the test prints its value
and asserts only the documented direction of the error.
"""

from __future__ import annotations

import numpy as np
import pytest

from ornizoo.aero_validation import (HOVER_CASES, MEASURED, glide_polar, hover, jackdaw_spec,
                                     kruyt_anna, kruyt_anna_inverted, revolving_wing,
                                     robotic_wing_stroke)


def test_jackdaw_glide_polar():
    """Jackdaw geometry (KleinHeerenbrink & Hedenstrom 2017) gliding at
    lift = weight: max L/D measured 12.6 at 8.5 m/s (Rosen & Hedenstrom
    2001). Held out: the attached-flow Re band (1e4..1e5) was set from the
    literature without this check. Documented miss: the unsteady model's
    best L/D is 25-35 % low (part of the jackdaw wing is below Re 1e5, so
    partly separated in the model), at the measured speed within 1.5 m/s.
    Quasi-steady: the author's flat plate has no leading-edge suction, L/D < 6."""
    speeds = np.arange(7.0, 10.51, 0.5)
    ld_meas, v_meas = MEASURED["jackdaw_LD_max"][0], MEASURED["jackdaw_V_LD_max"][0]
    res = {}
    for m in ("quasi_steady", "unsteady"):
        p = glide_polar(jackdaw_spec(), m, speeds)
        i = int(np.nanargmax(p["LD"]))
        res[m] = (p["LD"][i], p["speed"][i])
        print(f"\n{m}: max L/D {p['LD'][i]:.1f} at {p['speed'][i]:.1f} m/s "
              f"(measured {ld_meas} at {v_meas} m/s)")
    ld, v = res["unsteady"]
    assert 0.65 * ld_meas <= ld <= 0.75 * ld_meas
    assert abs(v - v_meas) <= 1.5
    assert res["quasi_steady"][0] < 6.0


def test_revolving_wing_against_hummingbird_wing():
    """Spinner at Re 1e4 vs the Calypte anna wing fits (Kruyt et al. 2014).

    Unsteady model, camber-aware LEV polar. Fitted: CN90 at Re 1e4, the
    leading-edge lean per camber and the camber (9 deg) on the UPRIGHT wing:
    CL and CD within 0.25 of it from 5 to 90 deg, CD at 90 deg within 0.1.
    Held out, the same formula with the camber sign flipped against the
    inverted wing: documented miss, lift under-predicted by more than 0.5 at
    45-60 deg (the real inverted wing still leans its force slightly
    forward; the rigid sign flip leans it back). The flat plate (camber 0)
    is within 0.35 of the inverted wing in CL and CD (0.30 at 45 deg).

    Quasi-steady (unchanged, flat): CL within 0.25 of the upright wing from
    10 to 60 deg, drag above it from 30 deg."""
    for a in (5, 10, 15, 20, 30, 45, 60, 75, 90):
        cl, cd = revolving_wing(a, 1.0e4, "unsteady", camber_deg=9.0)
        cl_m, cd_m = kruyt_anna(a)
        cl_i, cd_i = kruyt_anna_inverted(a)
        cl0, cd0 = revolving_wing(a, 1.0e4, "unsteady")
        print(f"\nunsteady alpha {a}: upright CL {cl:.2f} (meas {cl_m:.2f}) CD {cd:.2f} "
              f"(meas {cd_m:.2f}); flat CL {cl0:.2f} CD {cd0:.2f} (inverted {cl_i:.2f} {cd_i:.2f})")
        assert abs(cl - cl_m) < 0.25 and abs(cd - cd_m) < 0.25
        assert abs(cl0 - cl_i) < 0.35 and abs(cd0 - cd_i) < 0.35
        if a in (45, 60):
            cl_f, _ = revolving_wing(a, 1.0e4, "unsteady", camber_deg=-9.0)
            print(f"  sign-flipped camber: CL {cl_f:.2f} (inverted wing {cl_i:.2f})")
            assert cl_i - cl_f > 0.5
        if a == 90:
            assert abs(cd - cd_m) < 0.1
    for a in (10, 20, 30, 45, 60):
        cl, cd = revolving_wing(a, 1.0e4, "quasi_steady")
        cl_m, cd_m = kruyt_anna(a)
        print(f"\nquasi_steady alpha {a}: CL {cl:.2f} (meas {cl_m:.2f}), CD {cd:.2f} (meas {cd_m:.2f})")
        assert abs(cl - cl_m) < 0.25
        if a >= 30:
            assert cd > cd_m
        else:
            assert abs(cd - cd_m) < 0.15


def test_robotic_wing_optimum_angle_and_rotation_timing():
    """Robotic fly wing, 180 deg stroke, Re 150 (Sane & Dickinson 2001):
    mean lift is highest near alpha = 50 deg; advanced and symmetric flips
    give more lift than a delayed flip. Unsteady model: optimum within
    10 deg, delayed flip at least 10 % below the others."""
    alphas = [30, 40, 50, 60, 70]
    cl = [robotic_wing_stroke(a, aero_model="unsteady")[0] for a in alphas]
    best = alphas[int(np.argmax(cl))]
    adv, sym, dly = (robotic_wing_stroke(50, flip_shift=s, aero_model="unsteady")[0]
                     for s in (0.08, 0.0, -0.08))
    print(f"\nunsteady: best alpha {best}, CL {np.round(cl, 3)}; flips adv {adv:.3f} "
          f"sym {sym:.3f} delayed {dly:.3f}")
    assert abs(best - MEASURED["robofly_best_alpha"][0]) <= 10
    assert dly < 0.9 * adv and dly < 0.9 * sym


def _best(case, amplitude=None, model="unsteady"):
    rows = [(hover(case, a, amplitude, aero_model=model, aero_only=model != "quasi_steady"), a)
            for a in HOVER_CASES[case]["alphas"]]
    (support, power), alpha = max(rows, key=lambda r: r[0][0])
    return support, power, alpha


def test_hover_drosophila():
    """Fruit fly hovering with its measured kinematics (Fry et al. 2005: 218 Hz,
    140 deg stroke, R 2.39 mm, 0.96 mg), mid-stroke angle scanned 30-60 deg.
    Documented miss: the unsteady model carries 0.70-0.80 of the weight at
    best (no wake capture, sinusoidal stroke, no stroke deviation; the
    D99-based term carries 89 % in the paper's own analysis). Its
    aerodynamic power there is within 25 % of the measured 29 W/kg."""
    support, power, alpha = _best("drosophila")
    p_meas = HOVER_CASES["drosophila"]["p_aero"][0]
    print(f"\ndrosophila: weight support {support:.2f} at {alpha} deg, aero power {power:.1f} W/kg "
          f"(measured {p_meas:.1f})")
    assert 0.70 <= support <= 0.80
    assert power == pytest.approx(p_meas, rel=0.25)


def test_hover_hummingbird_and_robot():
    """Rivoli's hummingbird (Haque et al. 2023: 7.6 g, R 7.4 cm, 23.75 Hz),
    cambered membrane wing (9 deg; Maeda et al. 2017 measured 7.7 % camber
    reversing with the load). Held out. At 170 deg stroke (the amplitude
    implied by the paper's mean tip speed) the weight support is within
    20 % (0.8-1.2) and the aerodynamic power within 20 % of the measured
    46.6-64.3 W/kg band; at 140 deg it falls short (0.45-0.65, documented).
    The Lim et al. (2025) robot (11.7 g, 14.16 Hz, flat Mylar wings,
    amplitude not published) stays a documented miss: below 0.6 of its
    weight even at 180 deg, against more than 0.8 with the quasi-steady
    model."""
    lo, hi = HOVER_CASES["hummingbird"]["p_aero"]
    hb, p_hb, a_hb = _best("hummingbird", 170.0)
    hb140, _, _ = _best("hummingbird", 140.0)
    robot, _, _ = _best("robot_lim2025", 180.0)
    robot_qs, _, _ = _best("robot_lim2025", 180.0, "quasi_steady")
    print(f"\nhummingbird 170 deg: {hb:.2f} at {a_hb} deg, {p_hb:.1f} W/kg; 140 deg {hb140:.2f}; "
          f"robot 180 deg: {robot:.2f} (quasi-steady {robot_qs:.2f})")
    assert 0.8 <= hb <= 1.2
    assert 0.8 * lo <= p_hb <= 1.2 * hi
    assert 0.45 < hb140 < 0.65
    assert 0.35 < robot < 0.6 and robot_qs > 0.8
