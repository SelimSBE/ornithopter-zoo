"""Internal consistency of the crow structural analysis (hardware/crow/calc/structural.py).

These tests check that the analysis is self-consistent (mass model, kinematics,
force balances, fits, units in the output). They do NOT check that the design
passes: the predicted margins are whatever they are.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "hardware" / "crow"

pytestmark = pytest.mark.skipif(not (HW / "calc" / "structural.py").exists(),
                                reason="hardware/crow structural analysis not present")


@pytest.fixture(scope="module")
def S():
    from hardware.crow.calc import structural
    return structural


@pytest.fixture(scope="module")
def MAT():
    from hardware.crow.calc import materials
    return materials


@pytest.fixture(scope="module")
def beat(S):
    """One cheap beat: constant-speed-ish short run (few beats), enough for balances."""
    lumps, drv = S.build_model()
    f = 5.0
    i0 = math.radians(6.0)
    r = drv.run(4.7, i0, f, beats=4, steps=120)
    h = S.beat_history(drv, r, i0, r["freq"], n=120)
    return lumps, drv, h


def test_lumps_match_mass_budget_inertia(S):
    from hardware.crow.calc import massbudget as MB
    I = S.lumps_inertia(S.wing_lumps())
    assert I == pytest.approx(MB.wing_inertia_kg_m2(), rel=0.05)


def test_fourier_kinematics_match_linkage(S):
    from hardware.crow.calc import linkage
    kin = S.Kin()
    th = np.linspace(0, 2 * math.pi, 257)
    assert np.max(np.abs(kin.phi(th) - linkage.solve(th)[0])) < 1e-6
    # g = dphi/dtheta against a finite difference of the linkage
    d = 1e-5
    fd = (linkage.solve(th + d)[0] - linkage.solve(th - d)[0]) / (2 * d)
    assert np.max(np.abs(kin.g(th) - fd)) < 1e-4


def test_virtual_work_crank_torque(beat):
    """Crank torque from the rod force equals 2 M_drive dphi/dtheta (power balance)."""
    _, _, h = beat
    assert np.max(np.abs(h["T_both"] - h["T_vw"])) < 1e-6 * max(1.0, np.max(np.abs(h["T_both"])))


def test_hinge_reactions_balance(S, beat):
    """Rear + front stub reactions + wing forces + rod force sum to zero (y, z)."""
    lumps, _, h = beat
    Rr, Rf, Fw = S.hinge_reactions(h, lumps)
    Frod = h["F_rod"] * h["geo"]["e"]
    assert np.max(np.abs(Rr + Rf + Fw + Frod)) < 1e-9


def test_output_gear_bearings_balance(S, beat):
    _, _, h = beat
    gl = S.gear_loads(h)
    Ra, Rb, tot, mom = S.output_gear_bearings(h, gl)
    a, b = S.X_GEAR_BRG
    assert np.max(np.abs(Ra + Rb - tot)) < 1e-9
    assert np.max(np.abs(a * Ra + b * Rb - mom)) < 1e-9


def test_overhung_crank_pins_both_sides(S, beat):
    """No crank cheek: each gear carries its own pin force at its conrod's mid-plane (the
    right rod staggered forward); both hubs balance and both sides are checked."""
    from hardware.crow.cad import params as P
    _, _, h = beat
    gl = S.gear_loads(h)
    assert abs((S.X_ROD_R - S.X_ROD) * 1e3 - P.CONROD_STAGGER) < 1e-9
    for side in ("L", "R"):
        a, b = S.X_GEAR_BRG_SIDE[side]                  # each hub's own bearing supports
        Ra, Rb, tot, mom = S.output_gear_bearings(h, gl, side)
        assert np.max(np.abs(Ra + Rb - tot)) < 1e-9
        assert np.max(np.abs(a * Ra + b * Rb - mom)) < 1e-9
    p = HW / "data" / "structural.json"
    if p.exists():
        rows = [r["part"] + ": " + r["check"] for r in json.loads(p.read_text())["checks"]]
        txt = " | ".join(rows).lower()
        assert "crank cheek" not in txt
        for key in ("crank pin 5 mm steel: left: bending at the gear face",
                    "crank pin 5 mm steel: right: bending at the gear face",
                    "gear hub l, front", "gear hub r, front", "right: bending at the front plate"):
            assert key in txt, key


def test_gear_tooth_forces_consistent(S, beat):
    """Stage-2 tooth force carries both wings, the L-R mesh one wing, stage 1 = stage 2 / ratio."""
    from hardware.crow.cad import params as P
    _, _, h = beat
    gl = S.gear_loads(h)
    r_out = P.Z_OUT * P.MOD2 / 2e3
    assert np.allclose(gl["Ft2"] * r_out, h["T_both"])
    assert np.allclose(gl["Ft_lr"] * r_out, h["T_wing"])
    assert np.allclose(gl["T_inter"] * P.Z_OUT / P.Z_PINION2, h["T_both"])


def test_spar_moment_is_integral_of_shear(S, beat):
    lumps, _, h = beat
    r1, r2 = 0.05, 0.06
    dM = S.spar_moment(h, lumps, r1) - S.spar_moment(h, lumps, r2)
    # nothing attaches between 50 and 60 mm except arm-spar segments / panel lumps: dM ~ V dr
    V = 0.5 * (S.spar_shear(h, lumps, r1) + S.spar_shear(h, lumps, r2))
    assert np.max(np.abs(dM - V * (r2 - r1))) < 0.05 * np.max(np.abs(dM)) + 1e-3


def test_basquin_fit_reproduces_data(MAT):
    """Mean log-life error of the PETG fit at the test points is small (fit sanity)."""
    errs = []
    for s, n in MAT.PETG_SN_DATA:
        sa, sm = s * 0.4, s * 0.6
        errs.append(math.log10(MAT.petg_life(sa, sm)) - math.log10(n))
    assert abs(np.mean(errs)) < 0.05
    assert max(abs(e) for e in errs) < 0.5


def test_material_life_functions_monotonic(MAT):
    lives = [MAT.petg_life(s, 0.0) for s in (1, 2, 5, 10)]
    assert all(a > b for a, b in zip(lives, lives[1:]))
    assert MAT.petg_life(2.0, 0.0, interlayer=True) < MAT.petg_life(2.0, 0.0)
    assert MAT.cfrp_life(50, 0, 250) > MAT.cfrp_life(100, 0, 250)
    assert MAT.pom_gear_life(35.0) == pytest.approx(1e6, rel=1e-6)
    assert MAT.pom_gear_life(22.0) == pytest.approx(1e8, rel=1e-6)


def test_beam_fe_textbook_cantilever(S):
    """Uniform cantilever with a tip mass only: FE first mode = sqrt(3EI/(m L^3))/(2 pi).
    The spar (the FE beam) ends at the spar-end fitting, r = SPAR_END_R (rigid wing)."""
    from hardware.crow.cad import params as P
    E = 70e9
    m = 0.05
    L = P.SPAR_END_R * 1e-3 - S.R_ROOT
    lumps = [dict(name="tip", m=m, r=0.4, x=0, attach_r=P.SPAR_END_R * 1e-3)]
    od, idd = P.ARM_SPAR
    f, _ = S.beam_fe(lumps, arm=(od, idd), hand=(od, idd), E=E, n=40)
    I = math.pi * ((od * 1e-3) ** 4 - (idd * 1e-3) ** 4) / 64
    f_ref = math.sqrt(3 * E * I / (m * L ** 3)) / (2 * math.pi)
    assert f[0] == pytest.approx(f_ref, rel=1e-3)


def test_socket_pressure_formula(S):
    # pure shear: 4 V / (d L); pure moment: 6 M / (d L^2)
    assert S.socket_pressure(100.0, 0.0, 0.003, 0.006) == pytest.approx(4 * 100 / (0.003 * 0.006))
    assert S.socket_pressure(0.0, 1.0, 0.003, 0.006) == pytest.approx(6 / (0.003 * 0.006 ** 2))


def test_structural_json_fields():
    p = HW / "data" / "structural.json"
    if not p.exists():
        pytest.skip("run python -m hardware.crow.calc.structural first")
    d = json.loads(p.read_text())
    for k in ("cases", "checks", "static_cases", "frequencies", "spar_sizing", "before_after", "ranking",
              "below_target", "targets", "sources"):
        assert k in d
    assert set(d["cases"]) == {"cruise", "max_rate", "gust_pullup"}
    for r in d["checks"]:
        assert r["units"] in ("MPa", "N", "N m")
        assert r["source"], r["part"]
        assert r["confidence"] in ("low", "medium", "high")
    # every source key cited by a check row is either a SOURCES key or a labelled judgement/design note
    keys = set(d["sources"])
    for r in d["checks"]:
        for tok in r["source"].replace(";", ",").split(","):
            name = tok.strip().split(" ")[0]
            if name and name[0].islower() and "_" in name:
                assert name in keys, (r["part"], name)
    # cruise mean lift matches the weight it was trimmed for (constant-speed trim, ripple changes it a little)
    assert d["cases"]["cruise"]["mean_lift_both_N"] == pytest.approx(d["meta"]["weight_N"], rel=0.15)


def test_flap_spring_restores_towards_rest(S):
    """F1 cartridge: the restoring moment opposes the stroke away from its rest angle."""
    from hardware.crow.calc import flapspring
    from hardware.crow.cad import params as P
    phi0 = math.radians(P.FLAP_SPRING_PHI0_DEG)
    for d in (0.2, 0.4):
        assert flapspring.moment(phi0 + d) < flapspring.moment(phi0 - d)


def test_aluminium_life_monotonic(MAT):
    assert MAT.al_life(50.0, 0.0) > MAT.al_life(100.0, 0.0) > MAT.al_life(200.0, 0.0)


def test_rigid_wing_checks_present():
    """The rigid wing's new joints are checked (splice, spar-end fitting, socketed quills,
    their bonds), the outer-panel twist is reported, and no wrist / fold-cable row is left."""
    p = HW / "data" / "structural.json"
    if not p.exists():
        pytest.skip("run python -m hardware.crow.calc.structural first")
    d = json.loads(p.read_text())
    parts = " | ".join(r["part"] + ": " + r["check"] for r in d["checks"]).lower()
    for key in ("spar splice (al 7075-t6)", "spar splice bond", "spar-end fitting (al 7075-t6)",
                "spar-end fitting bond", "quill socket 6", "quill socket 7", "quill socket 8",
                "blade quill 8 (2.5 mm", "hand spar 6x4 cf: torsion"):
        assert key in parts, key
    assert "wrist" not in parts and "fold cable" not in parts
    ot = d["outer_twist"]
    assert [b["blade"] for b in ot["blades"]] == [6, 7, 8]
    assert 0.9 < ot["incidence_transfer"] <= 1.0
    for c in ("cruise", "gust_pullup"):
        assert ot["spar_windup"][c]["windup_at_fitting_deg"] > 0
    # the socketed quills' bending and twist modes stay well above the 2nd flap harmonic at the cap
    for b in d["frequencies"]["blades"]:
        if b["mount"] == "socket":
            assert b["f_quill_air_Hz"] > 3 * 5.6 and b["f_twist_air_Hz"] > 3 * 5.6
