"""The crow-hardware candidate model of tools/crow_hw_flight loads and flies.

It is a study model, not a zoo model: it lives under tools/ and is never
scored. These checks only make sure the study scripts keep working.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "crow_hw_flight"
sys.path.insert(0, str(TOOL))

H = pytest.importorskip("hwcrow")


def test_candidate_model_loads():
    spec = H.load_spec()
    assert spec.mass == pytest.approx(0.75)
    w = spec.wings[0]
    assert w.span == pytest.approx(0.50) and w.taper == pytest.approx(0.8)
    assert spec.tail.h_arm == pytest.approx(0.30)
    assert spec.limits.stroke_amp_diff_max_deg == 0
    assert H.load_spec(0.78).mass == pytest.approx(0.78)


def test_asbuilt_tip_changes_only_outer_strips():
    spec = H.load_spec()
    ideal = H.make_sim(spec, tip="ideal", record=False).kin.gain
    built = H.make_sim(spec, tip="asbuilt", record=False).kin.gain
    assert np.allclose(ideal[:, :-3], built[:, :-3])
    assert np.allclose(built[:, -3:], np.array(H.ASBUILT_OUTER_GAIN)[None, :])


def test_battery_map_matches_drivetrain_cruise():
    # drivetrain_td design cruise: 16.7-16.8 W of air power -> 31.1-31.2 W;
    # 8.8 min on the 3S 600 mAh pack (480 mAh usable; 9.6 min on the earlier
    # 650 mAh estimate)
    assert H.battery_power(16.79) == pytest.approx(31.1, abs=2.0)
    assert H.endurance_min(31.12) == pytest.approx(8.84, abs=0.05)


def test_short_cruise_flight():
    import flight as F
    o = F.fly(dict(aero="quasi_steady", tip="ideal", task=dict(mode="cruise", v_cmd=10.0),
                   pos=(0.0, 0.0, 20.0), vel=(10.0, 0.0, 0.0), pitch_deg=3.0, duration=1.0))
    assert not o["crashed"]
    assert len(o["t"]) == 100
    assert abs(o["z"][-1] - 20.0) < 1.0
    assert 8.0 < o["airspeed"][-1] < 12.0
    assert np.all(o["freq"] <= 5.6 + 1e-9)
    assert math.isfinite(float(np.mean(o["p_air"])))
