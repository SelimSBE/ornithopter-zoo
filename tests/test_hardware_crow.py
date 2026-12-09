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
    assert P.SEMI_SPAN == pytest.approx(1000 * w["span"])
    # mean chord of the linear planform equals the model's chord
    r = np.linspace(0, P.SEMI_SPAN, 2001)
    assert np.mean([P.chord_at(x) for x in r]) == pytest.approx(1000 * w["chord"], rel=1e-3)
    assert P.TIP_CHORD / P.ROOT_CHORD == pytest.approx(w["taper"])
    # flap hinge where the model puts the wing root (x, y); z is a stated departure
    assert P.HINGE_X == pytest.approx(1000 * w["root"][0])
    assert P.HINGE_Y == pytest.approx(1000 * w["root"][1])
    assert abs(P.HINGE_Z - 1000 * w["root"][2]) <= 25.0
    # wrist pivot at the model's wrist fraction, on the spar
    assert G.WRIST_Y - P.HINGE_Y == pytest.approx(w["wrist"] * 1000 * w["span"])
    # one feather blade per simulator strip, each covering its strip with overlap
    blades = G.blades()
    assert len(blades) == yml["strips"]
    edges = P.strip_edges()
    for b, r0, r1 in zip(blades, edges[:-1], edges[1:]):
        assert b["r0"] == pytest.approx(r0) and b["r1"] == pytest.approx(r1)
        assert b["width"] >= (r1 - r0)
        assert b["hand"] == (b["rc"] > P.WRIST_R)
    # blade films reach the trailing edge of the simulated chord (within 10 %)
    for b in blades:
        aft = min(x for x, _ in G.blade_outline(b))
        assert aft <= G.te_x(b["rc"]) + 0.1 * b["chord"]


def test_tail_matches_model(yml, P, G):
    t = yml["tail"]
    for fan in (t["fan_min"], 1.0, t["fan_max"]):
        a = G.tail_half_spread_deg(fan)
        assert G.tail_area(a) == pytest.approx(1e6 * t["h_area"] * fan, rel=0.02)
        assert 0.0 < a < 60.0
    fin = 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1]) * P.FIN_HEIGHT
    assert fin == pytest.approx(1e6 * t["v_area"], rel=0.05)
    # tail surfaces sit roughly at the model's tail arm behind the CoM
    assert abs(-G.FAN_PIVOT_X + 0.4 * P.TAIL_LEN - 1000 * t["h_arm"]) < 0.25 * 1000 * t["h_arm"]


def test_linkage_gives_stated_stroke(P):
    from hardware.crow.calc import linkage
    s = linkage.summary()
    assert s["amplitude_deg"] == pytest.approx(P.STROKE_AMP_DEG, abs=0.5)
    assert abs(s["mean_deg"]) < 0.5
    assert s["transmission_min_deg"] >= 40.0
    assert s["rms_vs_sine_deg"] < 3.0
    th = math.radians(linkage.crank_angle_level())
    assert abs(linkage.solve(np.array([th]))[0][0]) < 1e-3
    # the fold eccentric reproduces the simulator's fold_stroke (1 + cos ph) / 2 within 3 deg
    ph = np.arange(0.0, 360.0, 5.0)
    fold = linkage.fold_profile(ph)
    sim = 0.5 * P.FOLD_STROKE_DEG * (1 + np.cos(np.radians(ph)))
    assert np.max(np.abs(fold - sim)) < 3.0
    assert fold.max() == pytest.approx(P.FOLD_STROKE_DEG, abs=0.5)


def test_gear_train_geometry(P):
    c = P.gear_centres()
    d = lambda a, b: math.dist(c[a], c[b])
    assert d("out_l", "out_r") == pytest.approx(P.Z_OUT * P.MOD2)
    assert d("out_l", "inter") == pytest.approx((P.Z_OUT + P.Z_PINION2) * P.MOD2 / 2)
    assert d("inter", "motor") == pytest.approx((P.Z_STAGE1 + P.Z_MOTOR) * P.MOD1 / 2)
    assert P.GEAR_RATIO == pytest.approx(P.Z_STAGE1 / P.Z_MOTOR * P.Z_OUT / P.Z_PINION2)
    # f_max reachable on a sagging 2S pack (6.8 V) with >= 10 % speed margin
    assert P.F_MAX * 60 * P.GEAR_RATIO <= 0.9 * P.MOTOR_KV * 6.8
    # fold eccentric + horn give the model's fold stroke
    assert math.degrees(2 * P.FOLD_ECC / P.WRIST_HORN_R) == pytest.approx(P.FOLD_STROKE_DEG)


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


def test_printed_parts_report(P):
    path = HW / "data" / "printed_parts.json"
    if not path.exists():
        pytest.skip("printed_parts.json not built")
    for name, r in json.loads(path.read_text()).items():
        assert r["fits_bed"], name
        assert r["watertight"], name
        assert r["valid_brep"], name
        assert r.get("solids", 1) == 1, name


def test_cad_part_builds():
    from hardware.crow.cad._kernel import available
    if not available():
        pytest.skip("build123d (optional extra 'hardware') not installed")
    from hardware.crow.cad.parts import spar_horn
    s = spar_horn.make()
    assert s.is_valid and s.volume > 100
