"""The optional Ptera Software bridge: the export format (always tested) and
the cross-check against the vortex-lattice solver (skipped unless a Python
interpreter with pterasoftware is named by the PTERA_PYTHON environment
variable)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ornizoo import Command, load_model
from ornizoo.kinematics import WingKinematics
from ornizoo.reference import ptera_bridge as pb

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def crow():
    return load_model(ROOT / "models" / "crow").spec


def test_bridge_does_not_import_ptera():
    src = (ROOT / "ornizoo" / "reference" / "ptera_bridge.py").read_text()
    assert "import pterasoftware" not in src and "from pterasoftware" not in src


def test_flapping_export_format(crow):
    case = pb.export_flapping(crow, Command(fold_stroke=0.0), 9.0, -2.0, "t", steps_per_cycle=40,
                              cycles=3)
    json.dumps(case)                                     # serialisable
    assert case["mode"] == "unsteady" and case["run"]["steps_per_cycle"] == 40
    g = case["geometry"]
    le, cd, nr = (np.array(g[k]) for k in ("le", "chord_dir", "normal"))
    M = len(g["r"])
    assert le.shape == cd.shape == nr.shape == (40, M, 3)
    assert len(g["chord"]) == M and len(case["mesh"]["spanwise_per_segment"]) == M - 1
    np.testing.assert_allclose(np.linalg.norm(cd, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(nr, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose((cd * nr).sum(-1), 0.0, atol=1e-12)
    assert np.all(le[..., 1] < 0)                        # the right wing (y < 0)
    # unfolded (no fold stroke): the leading edge is
    # ahead of the quarter-chord line by c / 4, which lies on the span line
    root = np.array(crow.wings[0].root) * np.array([1, -1, 1])
    qc = le - 0.25 * np.array(g["chord"])[None, :, None] * cd
    span = qc[:, -1] - qc[:, 0]
    np.testing.assert_allclose(np.linalg.norm(span, axis=-1), crow.wings[0].span, rtol=1e-9)
    np.testing.assert_allclose(qc[:, 0], np.repeat(root[None], 40, 0), atol=1e-12)
    assert case["kinematics"]["freq_hz"] == pytest.approx(case["freq"])


def test_export_matches_engine_strips(crow):
    """The exported stations reproduce the engine's strip geometry (same
    kinematics, folded hand included) at the strip radii."""
    kin = WingKinematics(crow)
    cmd = pb.command_array(crow, Command())
    ph = np.array([0.3, 1.7, 4.0])
    fold = np.column_stack([pb.periodic_fold(crow, cmd, ph, float(cmd[0]), w)
                            for w in range(kin.n_wings)])
    geo = kin.strip_geometry(ph, np.repeat(cmd[None], 3, 0), fold)
    r = kin.strip_r[1]
    c = np.asarray(crow.wings[0].chord_at(r))
    le, cd, nr = pb.station_geometry(crow, cmd, ph, fold[:, 1], r, c)
    S = kin.n_strips
    np.testing.assert_allclose(le - 0.25 * c[None, :, None] * cd, geo["pos"][:, 1], atol=1e-9)
    np.testing.assert_allclose(nr, geo["normal"][:, 1], atol=1e-9)


def test_glide_and_plate_exports():
    spec = load_model(ROOT / "models" / "crow").spec
    g = pb.export_glide(spec, 10.0, [0.0, 4.0], "g")
    assert g["mode"] == "steady" and np.array(g["geometry"]["le"]).shape[0] == 1
    p = pb.export_plate("p", 3.0, 1.0, 1.0, "steady", 10.0, alphas_deg=[0, 4])
    assert p["s_ref"] == pytest.approx(6.0)
    h = pb.export_plate("h", 3.0, 1.0, 1.0, "unsteady", 10.0, heave_amp=0.1, freq=2.0,
                        steps_per_cycle=20)
    z = np.array(h["geometry"]["le"])[:, 0, 2]
    np.testing.assert_allclose(z, 0.1 * np.sin(2 * math.pi * np.arange(20) / 20), atol=1e-12)


def test_references():
    a, e = pb.lifting_line(6.0, 1.0)
    assert a == pytest.approx(pb.helmbold(6.0), rel=0.01)
    assert 0.9 < e < 1.0
    assert pb.lifting_line(8.0, 0.4)[1] > 0.98


def test_ours_rig_runs(crow):
    res = pb.ours_flapping(crow, Command(fold_stroke=0.0), 9.0, -2.0, "quasi_steady",
                           steps_per_cycle=100, settle_cycles=2, avg_cycles=1)
    assert res.force.shape == (100, 3) and np.isfinite(res.power_net).all()
    assert res.force[:, 2].mean() > 0                    # the wings lift
    f, m, vi = pb.ours_glide(crow, 10.0, 4.0, pb.UNSTEADY_AERO, steps=200)
    assert f[2] > 0 and vi[2] < 0                        # lift up, downwash


PTERA = pb.find_ptera_python()
needs_ptera = pytest.mark.skipif(PTERA is None, reason=f"set {pb.ENV_VAR} to a Python with "
                                 "pterasoftware to run the Ptera cross-checks")


@needs_ptera
def test_ptera_rectangular_wing(tmp_path):
    """Steady AR 6 flat wing: geometry reproduced exactly, lift slope within
    5 % of the lifting line, lift up and drag aft at positive alpha."""
    case = pb.export_plate("rect", 3.0, 1.0, 1.0, "steady", 10.0, alphas_deg=[0.0, 4.0],
                           n_sections=11, panels_per_segment=1, chordwise=4, root_gap=1e-4)
    r = pb.run_ptera(case, PTERA, tmp_path)
    assert r["geometry_check_m"] < 1e-9
    lift, drag = pb.lift_drag(r["force"][1], 4.0)
    q = 0.5 * 1.225 * 100.0
    slope = lift / (q * 6.0) / math.radians(4.0)
    assert slope == pytest.approx(pb.lifting_line(6.0, 1.0)[0], rel=0.05)
    assert drag > 0
    assert abs(r["force"][0][2]) < 1e-6


@needs_ptera
def test_ptera_flapping_crow_signs(tmp_path, crow):
    """Flapping crow, wings alone: Ptera and our unsteady model agree on the
    sign of the mean lift and thrust, and the geometry is reproduced."""
    case = pb.export_flapping(crow, Command(fold_stroke=0.0), 9.0, 0.0, "crow", cycles=2,
                              chordwise=4, n_arm=2, n_hand=3, panels_per_segment=1)
    r = pb.run_ptera(case, PTERA, tmp_path)
    assert r["geometry_check_m"] < 1e-9
    spc = r["steps_per_cycle"]
    f = np.array(r["force"])[-spc:].mean(0)
    ours = pb.ours_flapping(crow, Command(fold_stroke=0.0), 9.0, 0.0, pb.UNSTEADY_AERO,
                            steps_per_cycle=200, settle_cycles=2, avg_cycles=1)
    assert f[2] > 0 and ours.force[:, 2].mean() > 0
    assert f[2] == pytest.approx(ours.force[:, 2].mean(), rel=0.5)
    assert abs(f[1]) < 1e-6                              # the two wings mirror each other


def test_camber_moment_option(crow):
    """The camber_moment option (off by default) adds the thin-airfoil
    nose-down moment -(pi/2) delta q c^2 per unit span about the quarter
    chord and leaves the forces unchanged."""
    import dataclasses
    on = dataclasses.replace(pb.UNSTEADY_AERO, camber_moment=True)
    assert pb.UNSTEADY_AERO.camber_moment is False
    f0, m0, _ = pb.ours_glide(crow, 12.0, -4.0, pb.UNSTEADY_AERO, steps=300)
    f1, m1, _ = pb.ours_glide(crow, 12.0, -4.0, on, steps=300)
    np.testing.assert_allclose(f1, f0, rtol=1e-9, atol=1e-12)
    wing = crow.wings[0]
    r = (np.arange(200) + 0.5) / 200 * wing.span
    c2 = float((np.asarray(wing.chord_at(r)) ** 2).sum() * wing.span / 200)
    q = 0.5 * 1.225 * 12.0 ** 2
    expected = 2 * (math.pi / 2) * math.radians(wing.camber_deg) * q * c2   # T_y > 0: nose down
    assert m1[1] - m0[1] == pytest.approx(expected, rel=0.15)
