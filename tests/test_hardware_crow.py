"""Consistency of the crow hardware design (hardware/crow) with its
simulated model (models/crow/model.yaml).

The parameter / linkage / mass-budget checks need only numpy + PyYAML.
The CAD check needs the optional ``hardware`` extra (build123d) and is
skipped cleanly without it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "hardware" / "crow"

pytestmark = pytest.mark.skipif(not (HW / "cad" / "params.py").exists(),
                                reason="hardware/crow not present")


@pytest.fixture(scope="module")
def yml():
    return yaml.safe_load((ROOT / "models" / "crow" / "model.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def P():
    from hardware.crow.cad import params
    return params


@pytest.fixture(scope="module")
def G():
    from hardware.crow.cad import geom
    return geom


def test_wing_planform_matches_model(yml, P, G):
    w = yml["wings"][0]
    # The hardware is drawn at the candidate-B wing (params.HW_WING: span 0.50, taper 0.8,
    # camber 6) ahead of models/crow/model.yaml; the yaml's own wing is kept on record.
    hw = P.HW_WING
    assert P.MODEL_SEMI_SPAN == pytest.approx(1000 * w["span"])
    assert P.SEMI_SPAN == pytest.approx(1000 * hw["span"])
    assert hw["chord"] == pytest.approx(w["chord"]) and hw["wrist"] == pytest.approx(w["wrist"])
    # mean chord of the linear planform equals the chord
    r = np.linspace(0, P.SEMI_SPAN, 2001)
    assert np.mean([P.chord_at(x) for x in r]) == pytest.approx(1000 * hw["chord"], rel=1e-3)
    assert P.TIP_CHORD / P.ROOT_CHORD == pytest.approx(hw["taper"])
    # flap hinge where the model puts the wing root (x, y); z is a stated departure
    assert P.HINGE_X == pytest.approx(1000 * w["root"][0])
    assert P.HINGE_Y == pytest.approx(1000 * w["root"][1])
    assert abs(P.HINGE_Z - 1000 * w["root"][2]) <= 25.0
    # the rigid wing: no fold; the spar's fixed bend (splice vertex) at the model's wrist
    # fraction, the spar ending at 70 % of the semi-span
    assert hw["fold_max_deg"] == 0 and not P.FOLDS
    assert G.WRIST_Y - P.HINGE_Y == pytest.approx(hw["wrist"] * 1000 * hw["span"])
    assert P.SPAR_END_R == pytest.approx(0.70 * P.SEMI_SPAN)
    # one feather blade per simulator strip, each covering its strip with overlap
    blades = G.blades()
    assert len(blades) == yml["strips"]
    edges = P.strip_edges()
    for b, r0, r1 in zip(blades, edges[:-1], edges[1:]):
        assert b["r0"] == pytest.approx(r0) and b["r1"] == pytest.approx(r1)
        assert b["width"] >= (r1 - r0)
        assert b["hand"] == (b["rc"] > P.WRIST_R)
    # a wing that does not fold gets equal strips (as ornizoo.kinematics lays them out)
    assert np.allclose(np.diff(edges), P.SEMI_SPAN / yml["strips"])
    # blade films follow the simulated crow's DRAWN feathers (ornizoo/visuals.py, extracted
    # read-only into data/sim_planform.json): each film tip within 1 mm of the drawn tip
    sim = json.loads((HW / "data" / "sim_planform.json").read_text())
    assert len(sim["feathers"]) == len(blades)
    for b, f in zip(blades, sim["feathers"]):
        tip = (P.HINGE_X + 1000 * f["tip"][0], P.HINGE_Y + 1000 * f["tip"][1])
        assert math.dist(b["tip"], tip) < 1.0, b["index"]
        assert b["hand"] == (f["group"] == "hand")


def test_feather_table_matches_simulated_drawing(P, G):
    """params.WING_FEATHERS is the single table the blades are built from, and it is the
    simulated crow's drawn feather set (roots, tips, widths, emargination, tip shape)."""
    sim = json.loads((HW / "data" / "sim_planform.json").read_text())
    assert len(P.WING_FEATHERS) == len(sim["feathers"])
    for row, f in zip(P.WING_FEATHERS, sim["feathers"]):
        assert row["group"] == f["group"]
        assert row["r_root"] == pytest.approx(1000 * f["root"][1], abs=0.1)
        assert row["tip_x"] == pytest.approx(1000 * f["tip"][0], abs=0.1)
        assert row["tip_r"] == pytest.approx(1000 * f["tip"][1], abs=0.1)
        assert row["width"] == pytest.approx(1000 * f["width"], abs=0.1)
        assert row["notch"] == pytest.approx(f["notch"], abs=1e-3)
        assert row["point"] == pytest.approx(f["point"], abs=1e-3)
    # the hand is swept like the drawn wing (a fixed bend at the splice)
    assert 10.0 < G.HAND_SWEEP_DEG < 25.0


def test_drive_has_no_crank_cheeks_and_staggered_conrods(P):
    """The crank cheeks are gone (they swept through the other wing's conrod, cad/fit.py):
    overhung crank pins, the output axle ends at the gear's front face, the right conrod
    runs CONROD_STAGGER forward of the left with a longer right crank pin."""
    from hardware.crow.cad.parts import PART_MODULES
    gx = P.GEARBOX_X
    assert "crank_cheek" not in PART_MODULES and "crank_cheek" not in gx
    assert not (HW / "cad" / "parts" / "crank_cheek.py").exists()
    assert not (HW / "print" / "crank_cheek.stl").exists()
    assert P.OUTPUT_AXLE_X[1] == gx["stage2"][1]
    assert gx["conrod_r"][0] - gx["conrod"][1] >= 1.0               # the two rod slabs do not overlap
    assert abs(gx["conrod_r"][0] - gx["conrod"][0] - P.CONROD_STAGGER) < 1e-9
    assert P.CRANK_PIN_LEN["L"] == gx["conrod"][1] - gx["stage2"][0]
    assert P.CRANK_PIN_LEN["R"] == gx["conrod_r"][1] - gx["stage2"][0]


def test_rigid_wing_has_no_fold_parts(P, G):
    """The folding wrist is gone everywhere: no wrist parts, no tip panel, no fold drive
    parameters, no fold cable / wrist pin / eccentric pins in the mass model, and the
    blades past the spar end are carried by quills socketed in the spar-end fitting."""
    from hardware.crow.cad.parts import PART_MODULES
    for gone in ("wrist_arm", "wrist_hand", "le_panel_tip"):
        assert gone not in PART_MODULES
        assert not (HW / "cad" / "parts" / f"{gone}.py").exists()
        assert not (HW / "print" / f"{gone}.stl").exists()
        assert not (HW / "step" / f"{gone}.step").exists()
    assert not (HW / "cad" / "parts" / "_wrist.py").exists()
    for name in ("FOLD_ECC", "WRIST_HORN_R", "FOLD_STROKE_DEG", "FOLD_MAX_DEG", "HAND_PANEL_GAP", "WRIST_CLEAR_R"):
        assert not hasattr(P, name), name
    from hardware.crow.calc import linkage
    assert not hasattr(linkage, "fold_profile")
    assert {"spar_splice", "spar_end_fitting"} <= set(PART_MODULES)
    from hardware.crow.calc import massbudget
    names = " ".join(n for n, _, _ in massbudget._wing_items()).lower()
    assert "fold" not in names and "wrist" not in names
    pins = [it for it in massbudget.bought_items() if it["name"] == "Steel pins 3 mm"]
    assert all("eccentric" not in it["spec"] for it in pins)
    for b in G.blades():
        socket = b["clip_r"] > P.SPAR_END_R - P.SPAR_END_FIT["spar_socket"]
        assert b["socket"] == socket == (b["mount"] == "socket"), b["index"]
        assert b["clip_r"] <= P.SPAR_END_R + 5.0           # every blade root is on the spar or the fitting
    assert [b["index"] for b in G.blades() if b["socket"]] == [5, 6, 7]
    assert all(b["quill_d"] == 2.5 for b in G.blades() if b["socket"])


def test_twist_range_of_motion():
    """Rigid parts (clips, quills, splice, spar-end fitting) do not collide with neighbouring
    blades at opposite twist stops, the socketed quills clear each other and the last clip
    blade, every twist spring has room on the spar, and the last arm clip clears the splice."""
    from hardware.crow.cad._kernel import available
    if not available():        # rom_check reads the clip geometry from the CAD part modules
        pytest.skip("build123d (optional extra 'hardware') not installed")
    from hardware.crow.calc import sim_planform as SP
    r = SP.rom_check(step=1.0)
    assert "fold_interferences" not in r
    assert r["twist_interferences"] == []
    assert r["quill_interferences"] == []
    assert all(s["ok"] for s in r["spring_room"]), r["spring_room"]
    assert r["splice_clearance_mm"] > 1.0


def test_tail_matches_model(yml, P, G):
    t = yml["tail"]
    for fan in (t["fan_min"], 1.0, t["fan_max"]):
        a = G.tail_half_spread_deg(fan)
        assert G.tail_area(a) == pytest.approx(1e6 * t["h_area"] * fan, rel=0.02)
        assert 0.0 < a < 60.0
    fin = 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1]) * P.FIN_HEIGHT
    assert fin == pytest.approx(1e6 * t["v_area"], rel=0.05)
    # tail surfaces sit roughly at the model's tail arm behind the CoM
    assert abs(-G.FAN_PIVOT_X + 0.4 * G.TAIL_LEN - 1000 * t["h_arm"]) < 0.25 * 1000 * t["h_arm"]


def test_linkage_gives_stated_stroke(P):
    from hardware.crow.calc import linkage
    s = linkage.summary()
    assert s["amplitude_deg"] == pytest.approx(P.STROKE_AMP_DEG, abs=0.5)
    assert abs(s["mean_deg"]) < 0.5
    assert s["transmission_min_deg"] >= 40.0
    assert s["rms_vs_sine_deg"] < 3.0
    th = math.radians(linkage.crank_angle_level())
    assert abs(linkage.solve(np.array([th]))[0][0]) < 1e-3


def test_gear_train_geometry(P):
    c = P.gear_centres()
    d = lambda a, b: math.dist(c[a], c[b])
    assert d("out_l", "out_r") == pytest.approx(P.Z_OUT * P.MOD2)
    assert d("out_l", "inter") == pytest.approx((P.Z_OUT + P.Z_PINION2) * P.MOD2 / 2)
    assert d("inter", "motor") == pytest.approx((P.Z_STAGE1 + P.Z_MOTOR) * P.MOD1 / 2)
    assert P.GEAR_RATIO == pytest.approx(P.Z_STAGE1 / P.Z_MOTOR * P.Z_OUT / P.Z_PINION2)
    # the 5.6 Hz flap-rate cap is below 75 % of the no-load speed on a sagging pack
    # (3.5 V per cell): the time-domain model (calc/drivetrain_td.py) needs the rest for
    # the load (was: yaml f_max 7 Hz on 2S 6.8 V)
    assert P.F_FLAP_CAP * 60 * P.GEAR_RATIO <= 0.75 * P.MOTOR_KV * 3.5 * P.BATTERY_CELLS


def test_mass_budget_adds_up(P):
    if not (HW / "data" / "printed_parts.json").exists():
        pytest.skip("printed_parts.json not built")
    from hardware.crow.calc import massbudget
    r = massbudget.budget()
    assert r["total_g"] == pytest.approx(r["lines_sum_g"], abs=0.2)
    assert r["total_g"] == pytest.approx(sum(r["groups_g"].values()), abs=0.5)
    assert r["total_g"] == pytest.approx(sum(i["line_g"] for i in r["items"]), abs=0.5)
    printed = json.loads((HW / "data" / "printed_parts.json").read_text())
    assert set(printed) == set(__import__("hardware.crow.cad.parts", fromlist=["PART_MODULES"]).PART_MODULES)
    # the committed design document quotes this total
    doc = (HW / "DESIGN.md").read_text(encoding="utf-8") if (HW / "DESIGN.md").exists() else ""
    if doc:
        assert f"{r['total_g']:.0f} g" in doc
    # the subsystem budget covers every item and its allocations sum to the target
    assert sum(s["mass_g"] for s in r["subsystems"]) == pytest.approx(r["total_g"], abs=0.5)
    assert sum(s["allocation_g"] for s in r["subsystems"]) == pytest.approx(P.HW_MASS_TARGET_G)


def test_mass_within_design_budget(P):
    """Design mass budget of the rigid-wing crow (a budget set by the design, not a requirement): the all-up mass stays within 755 g."""
    if not (HW / "data" / "printed_parts.json").exists():
        pytest.skip("printed_parts.json not built")
    from hardware.crow.calc import massbudget
    assert P.HW_MASS_CAP_G == 755.0 and P.HW_MASS_TARGET_G == 740.0
    r = massbudget.budget()
    assert r["total_g"] <= P.HW_MASS_CAP_G, f"all-up mass {r['total_g']} g exceeds the {P.HW_MASS_CAP_G} g design budget"


def test_printed_parts_report(P):
    path = HW / "data" / "printed_parts.json"
    if not path.exists():
        pytest.skip("printed_parts.json not built")
    for name, r in json.loads(path.read_text()).items():
        assert r["fits_bed"], name
        assert r["watertight"], name
        assert r["valid_brep"], name
        # a clip set is printed as one plate of separate clips (META per_set)
        from hardware.crow.cad.build_mass import part_meta
        assert r.get("solids", 1) == part_meta(name).get("per_set", 1), name


def test_cad_part_builds():
    from hardware.crow.cad._kernel import available
    if not available():
        pytest.skip("build123d (optional extra 'hardware') not installed")
    from hardware.crow.cad.parts import spar_horn
    s = spar_horn.make()
    assert s.is_valid and s.volume > 100


def test_docs_match_params_and_bom():
    """The documents quote the numbers the code produces (bearings, pins, spars, totals)."""
    from hardware.crow.cad import params as P
    bom = (HW / "BOM.md").read_text(encoding="utf-8")
    design = (HW / "DESIGN.md").read_text(encoding="utf-8")
    for brg in {P.YOKE_BRG, P.OUT_BRG, P.ROD_BRG, P.SPAR_BRG, P.INTER_BRG}:
        assert brg in bom, brg
        assert brg in design, brg
    for tube in (P.ARM_SPAR, P.HAND_SPAR):
        assert f"{tube[0]:g} x {tube[1]:g}" in bom
    La = P.OUTPUT_AXLE_X[1] - P.OUTPUT_AXLE_X[0]
    assert f"{La:g} mm" in bom                       # output-axle length (was inconsistent)
    data = json.loads((HW / "data" / "bom.json").read_text()) if (HW / "data" / "bom.json").exists() else None
    if data and "total_eur" in data:
        lo, hi = data["total_eur"]
        assert f"{lo:.0f}" in bom and f"{hi:.0f}" in bom
    csv = (HW / "BOM.csv").read_text(encoding="utf-8")
    for brg in {P.YOKE_BRG, P.OUT_BRG, P.ROD_BRG}:
        assert brg in csv
    # DESIGN text uses the Barth factor and the buckling modulus of the code
    assert "3.05" in design
    assert f"{P.F_FLAP_CAP:g} Hz" in design and f"{P.ESC_I_LIMIT_A:g} A" in design


def test_structural_targets_reported():
    """Every check row carries its target; STRUCTURAL.md names every row below target."""
    from hardware.crow.cad import params as P
    p = HW / "data" / "structural.json"
    if not p.exists():
        pytest.skip("run python -m hardware.crow.calc.structural first")
    d = json.loads(p.read_text())
    assert d["targets"]["life_h"] == P.TARGET_LIFE_H
    for r in d["checks"]:
        assert r["SF_target"] in (P.TARGET_SF, P.TARGET_SF_LOW_CONF, P.TARGET_SF_BEARING, P.CLUTCH_MARGIN)
        if r["group"] == "bearings":
            assert r["SF_target"] == P.TARGET_SF_BEARING
        assert r["meets_SF"] == (r["SF_static"] >= r["SF_target"])
    doc = (HW / "STRUCTURAL.md").read_text(encoding="utf-8")
    for r in d["below_target"]:
        assert r["part"] in doc, r["part"]


def test_blade_films_read_as_feathers():
    """No blade film is a broad panel: every film keeps at least the drawn feather's
    length-to-width ratio (x 0.9), and the covert closes the blade-root region."""
    import json as _json
    from hardware.crow.cad import geom as G
    d = _json.loads((HW / "data" / "sim_planform.json").read_text())
    for b, f in zip(G.blades(), d["feathers"]):
        o = f["outline"]
        L_sim = max(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 for p in o for q in o) * 1000
        w_film = b.get("film_width", b["width"])
        assert b["length"] / w_film >= 0.9 * L_sim / b["width"] or not b.get("reshaped"), b["index"]
        assert b["length"] / w_film >= 1.3, b["index"]
    cv = G.covert_outline()
    assert G.polygon_area(cv) > 3000.0
    # the covert runs across the bend (no gap at the old wrist station) to beyond the spar end
    ys = [q[1] - 0 for q in cv]
    assert min(ys) < G.WRIST_Y - 40.0 and max(ys) > G.SPAR_END_Y + 40.0


# --- time-domain drivetrain model (calc/drivetrain_td.py) -----------------------------
@pytest.fixture(scope="module")
def TD():
    from hardware.crow.calc import drivetrain_td
    return drivetrain_td


@pytest.fixture(scope="module")
def td_wing(TD, P):
    return TD.wing_model(P.CRUISE_V, P.CRUISE_F)


def test_drivetrain_td_energy_balance(TD, td_wing):
    """Battery energy = losses + work into the air + change of spring and kinetic energy,
    over whole beats, to the integration error (full throttle, current limit active)."""
    m = TD.Model(TD.Drivetrain(), td_wing)
    r = m.run(1.0, 5.0, beats=8, settle=5)
    assert not r["stalled"]
    assert abs(r["energy_balance_rel"]) < 2e-3
    assert r["P_air_W"] > 0 and r["P_batt_W"] > r["P_air_W"]
    assert r["I_motor_peak_A"] <= TD.Drivetrain().I_lim + 1e-9
    for v in r["P_loss_W"].values():
        assert v >= -1e-6


def test_drivetrain_td_known_limits(TD, td_wing, P):
    """No-load limit: with no air load, no spring and no friction losses the crank runs just
    below Kv x E0 / N (the wing inertia still makes the current swing inside the beat, and
    that current's copper loss is the only drain: < 2 %); at stall (zero speed) the current
    is clipped to the ESC limit."""
    from dataclasses import replace
    dt = replace(TD.Drivetrain(), k_aero=0.0, spring=False, I0=0.0, eta_g=1.0, eta_L=1.0)
    r = TD.Model(dt, td_wing).run(1.0, 8.0, beats=14, settle=10)
    f0 = dt.Kv * dt.E0 / 60 / dt.N
    assert r["freq"] <= f0
    assert r["freq"] == pytest.approx(f0, rel=0.02)
    assert r["P_loss_W"]["no_load"] == pytest.approx(0.0, abs=1e-9)
    i, ib, duty = TD.Model(TD.Drivetrain(), td_wing).electrical(0.0, 1.0)
    assert i == pytest.approx(P.ESC_I_LIMIT_A)
    assert duty < 1.0


def test_drivetrain_td_design_meets_margin():
    """The stored result (python -m hardware.crow.calc.drivetrain_td): the drive holds the
    cruise rate and the 5.6 Hz cap, with >= DRIVE_MARGIN_TARGET x cruise aerodynamic power
    at the cap, and the motor current stays within the datasheet's 3-minute rating."""
    from hardware.crow.cad import params as P
    p = HW / "data" / "drivetrain_td.json"
    if not p.exists():
        pytest.skip("run python -m hardware.crow.calc.drivetrain_td first")
    d = json.loads(p.read_text())
    m = d["margin"]
    assert m["cap_reached"]
    assert m["ratio"] >= P.DRIVE_MARGIN_TARGET
    assert m["P_air_at_cap_W"] >= P.DRIVE_MARGIN_TARGET * P.CRUISE_P_AERO_SIM_W
    res = d["cases"]["design"]["results"]
    assert res["cruise"]["held"]["reached"]
    assert d["thermal"]["I_rms_cap_A"] <= P.MOTOR_RATING["peak_180s_A"]
    assert d["endurance"]["minutes"] > 5.0
    for c in d["cases"].values():
        for r in c["results"].values():
            for k in ("held", "full_throttle"):
                if not r[k].get("stalled"):
                    assert abs(r[k]["energy_balance_rel"]) < 5e-3


# --- fit check (hardware/crow/cad/fit.py, DESIGN.md 8.2) ------------------------------------
@pytest.fixture(scope="module")
def fit():
    from hardware.crow.cad import fit as F
    from hardware.crow.cad._kernel import available
    if not F.cache_is_current() and not available():
        pytest.skip("fit meshes not cached for this CAD and build123d (extra 'hardware') not installed")
    return F


@pytest.fixture(scope="module")
def fit_shell_rows(fit):
    return fit.shell_check()


def test_fit_sweep_covers_the_motion(fit, P):
    """The fit sweep visits every crank angle (5 deg steps, so the stroke and the
    phase of every crank-driven part), the incidence range and the full tail travel."""
    assert fit.CRANK_STEP_DEG <= 5.0 and 360.0 % fit.CRANK_STEP_DEG == 0
    assert min(fit.INCIDENCE_SWEEP_DEG) <= -20.0 and max(fit.INCIDENCE_SWEEP_DEG) >= 20.0
    assert min(fit.ELEVATOR_SWEEP_DEG) == -P.ELEVATOR_MAX_DEG and max(fit.ELEVATOR_SWEEP_DEG) == P.ELEVATOR_MAX_DEG
    assert min(fit.RUDDER_SWEEP_DEG) == -P.RUDDER_MAX_DEG and max(fit.RUDDER_SWEEP_DEG) == P.RUDDER_MAX_DEG
    assert fit.FAN_SWEEP[0] == P.FAN_MIN and fit.FAN_SWEEP[-1] == P.FAN_MAX
    th0 = fit.rest_bodies()[1]
    gear = [b for b in fit.rest_bodies()[0] if b["name"] == "gear_output"][0]
    assert len(fit.states_for(gear, th0)) == int(360 / fit.CRANK_STEP_DEG)
    assert P.FIT_MARGIN == 1.5


@pytest.mark.slow     # full sweep: shell check ~16 min on 12 processes, pair check longer
def test_fit_enclosed_parts_clear_the_shell(fit_shell_rows, P):
    """Every part inside the body keeps FIT_MARGIN to the shell's inner surface (real
    shell mesh) at every crank angle, incidence and tail setting that moves it."""
    rows = [r for r in fit_shell_rows if r["category"] == "enclosed"]
    names = {r["name"] for r in rows}
    for n in ("gear_output", "conrod", "gearbox_front_plate", "shoulder_front_frame",
              "battery", "avionics_deck", "motor"):
        assert n in names, n
    assert "crank_cheek" not in names      # removed: overhung crank pins, staggered conrods
    bad = [(r["part"], r["clearance_mm"], r["at_state"]) for r in rows if not r["ok"]]
    assert not bad, f"enclosed parts closer than {P.FIT_MARGIN} mm to the shell: {bad}"


@pytest.mark.slow     # full sweep: shell check ~16 min on 12 processes, pair check longer
def test_fit_pass_through_openings_clear(fit, fit_shell_rows, P):
    """Every part passing through an opening (yokes, spar, horns, caps, incidence servo
    through the shoulder openings; pitot through the nose port; tail node and carriage
    through the open tail end) and every outside part keeps FIT_MARGIN to the shell
    material through its whole travel."""
    rows = [r for r in fit_shell_rows if r["category"] in ("pass", "external")]
    names = {r["name"] for r in rows if r["category"] == "pass"}
    assert set(fit.PASS_THROUGH) <= names
    bad = [(r["part"], r["clearance_mm"], r["at_state"]) for r in rows if not r["ok"]]
    assert not bad, f"parts closer than {P.FIT_MARGIN} mm to an opening edge / the shell: {bad}"
    # the only exception (owner's rule): flexible feather films may touch lightly
    for r in fit_shell_rows:
        if r["clearance_mm"] is not None and r["clearance_mm"] < P.FIT_MARGIN:
            assert r["kind"] == "film" and r["allowed_contact"], r["part"]
            assert r["clearance_mm"] > -fit.FILM_CONTACT_MM, r["part"]


@pytest.mark.slow     # full sweep: shell check ~16 min on 12 processes, pair check longer
def test_fit_no_part_to_part_interference(fit):
    """No two solids overlap by more than PRESS_TOL at any pose of the sweep; the
    intended overlaps (gear meshes drawn as tip circles) are listed with a reason."""
    bad, allowed = fit.interference_check()
    assert not bad, f"interferences: {[(r['a'], r['b'], r['depth_mm'], r['at_state']) for r in bad]}"
    for r in allowed:
        assert r["reason"]


def test_fit_report_is_current(fit):
    """data/fit.json (the table in DESIGN.md 8.2) was made from the current CAD."""
    p = HW / "data" / "fit.json"
    assert p.exists(), "run python -m hardware.crow.cad.fit"
    d = json.loads(p.read_text())
    assert d["source_key"] == fit._source_hash()
    assert d["all_enclosed_ok"] and d["all_pass_through_ok"] and d["all_external_ok"]
    assert not d["interferences"]
