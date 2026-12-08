"""Tests of the challenges, wind fields, leaderboards and the controller lint.

All simulations here are shortened (``duration=...``) so the file runs in a
few seconds; the full-length challenges are exercised by ``ornizoo run``.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from ornizoo import Command, load_model
from ornizoo.challenges import CHALLENGES, ChallengeResult, results_json, run_challenges
from ornizoo.challenges import agility, efficiency, featherweight, gust, soaring
from ornizoo.challenges.agility import Slalom
from ornizoo.challenges.common import START_POS, ControllerError, Flight, fly
from ornizoo.cli import main as cli_main
from ornizoo.leaderboard import challenge_table, generate
from ornizoo.lint import check_model, lint_controller, lint_source
from ornizoo.loader import ModelEntry
from ornizoo.wind import GustField, RibbonUpdraft

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "models" / "_template"


@pytest.fixture(scope="module")
def template():
    return load_model(TEMPLATE)


# --- wind fields --------------------------------------------------------------------------

def test_ribbon_updraft_values():
    r = RibbonUpdraft(amplitude=15, wavelength=200, width=8, peak=2.5)
    assert np.allclose(r((0.0, 0.0, 20.0), 0.0), (0, 0, 2.5))
    # Centreline at a quarter wavelength is y = A.
    assert r.centreline(50.0) == pytest.approx(15.0)
    assert r((50.0, 15.0, 5.0), 3.0)[2] == pytest.approx(2.5)
    # One width off the centreline: peak / e; far away: nothing.
    assert r.updraft(50.0, 15.0 + 8.0) == pytest.approx(2.5 / math.e)
    assert r.updraft(150.0, -15.0 - 8.0) == pytest.approx(2.5 / math.e)
    assert r.updraft(0.0, 60.0) < 1e-12
    assert RibbonUpdraft.from_dict(soaring.RIDGE).to_dict() == soaring.RIDGE


def test_gust_field_calm_ramp_and_normalisation():
    g = GustField(seed=1)
    assert np.all(g((0, 0, 20), 0.0) == 0) and np.all(g((0, 0, 20), 5.0) == 0)
    t = np.arange(0.0, 65.0, 0.005)
    unit = np.array([np.linalg.norm(g.unit(ti)) for ti in t])
    assert unit.max() == pytest.approx(1.0, abs=1e-9)     # normalised peak
    assert unit.mean() > 0.2                               # ... and not a lone spike
    for ti in (6.0, 20.0, 40.0, 64.9):
        w = g((1.0, 2.0, 3.0), ti)
        assert np.linalg.norm(w) <= g.intensity(ti) + 1e-9
        assert np.allclose(w, g.intensity(ti) * g.unit(ti))
    assert g.intensity(65.0) == pytest.approx(15.0)
    # Fully 3D: every component is used.
    w = np.array([g.unit(ti) for ti in t[::50]])
    assert np.all(np.abs(w).max(axis=0) > 0.1)


def test_gust_field_seed_determinism():
    a, b, c = GustField(seed=2), GustField(seed=2), GustField(seed=3)
    for ti in (5.5, 17.25, 60.0):
        assert np.array_equal(a(None, ti), b(None, ti))
        assert not np.allclose(a(None, ti), c(None, ti))
    # Position does not matter (spatially uniform).
    assert np.array_equal(a((0, 0, 0), 30.0), a((100, -50, 3), 30.0))


def test_wind_calls_are_cheap():
    g, r = GustField(seed=1), RibbonUpdraft()
    pos = np.array((1.0, 2.0, 20.0))
    for fn in (g, r):
        n = 20000
        start = time.perf_counter()
        for k in range(n):
            fn(pos, 10.0 + k * 1e-3)
        us = (time.perf_counter() - start) / n * 1e6
        print(f"\n{type(fn).__name__}: {us:.2f} us per call")
        assert us < 50  # very generous: physics steps cost ~100 us


# --- agility gates ------------------------------------------------------------------------

def test_slalom_geometry_and_observation():
    s = Slalom(wingspan=0.5)
    assert np.allclose(s.centre(1), (5.0, 2.0, 20.0))
    assert np.allclose(s.centre(2), (10.0, -2.0, 20.0))
    assert np.allclose(s.centre(3), (15.0, 2.0, 20.0))
    assert s.radius == pytest.approx(0.75)
    assert len(s.centres) == agility.N_GATES
    target, extra = s.observe_args(0.0)
    assert np.allclose(target, s.centre(1))
    assert extra["gate_index"] == 1 and extra["gate_radius"] == pytest.approx(0.75)
    assert np.allclose(extra["next_target"], s.centre(2))
    task = s.task()
    assert task == {"name": "agility", "gate_spacing": 5.0, "gate_offset": 2.0,
                    "gate_radius": 0.75, "duration": 20.0}


def test_gate_crossing_uses_interpolation():
    s = Slalom(wingspan=1.0)            # gate 1 at (10, 4, 20), radius 1.5
    g = s.centre(1)
    # Both control-step endpoints are far from the gate but the straight line
    # between them crosses the plane right through the centre: cleared.
    s.update(0.0, np.array((9.0, 4.0 - 5.0, 20.0)), np.array((11.0, 4.0 + 5.0, 20.0)))
    assert (s.cleared, s.missed, s.active) == (1, 0, 2)
    assert s.log[0][2] == pytest.approx(0.0)
    # Gate 2 at (20, -4, 20): crossing a quarter of the way along the step,
    # 2 m off-centre in y -> missed, with the interpolated miss distance.
    s.update(0.0, np.array((19.0, -4.0, 20.0)), np.array((23.0, 4.0, 20.0)))
    assert (s.cleared, s.missed, s.active) == (1, 1, 3)
    assert s.log[1][2] == pytest.approx(2.0)
    assert g[0] == 10.0


def test_gate_not_crossed_moving_backwards_or_short():
    s = Slalom(wingspan=1.0)
    s.update(0.0, np.array((0.0, 4.0, 20.0)), np.array((9.99, 4.0, 20.0)))   # short of plane
    s.update(0.0, np.array((11.0, 4.0, 20.0)), np.array((9.0, 4.0, 20.0)))   # backwards
    assert (s.cleared, s.missed, s.active) == (0, 0, 1)
    # Landing exactly on the plane counts as crossing it.
    s.update(0.0, np.array((9.0, 4.0, 20.0)), np.array((10.0, 4.0, 21.0)))
    assert (s.cleared, s.active) == (1, 2)


def test_several_gates_in_one_step_and_vertical_miss():
    s = Slalom(wingspan=1.0)
    # A huge jump through the planes of gates 1-3 along y = 0, z = 20: each is
    # 4 m off-centre (> 1.5 m radius) -> three misses at once.
    s.update(0.0, np.array((0.0, 0.0, 20.0)), np.array((35.0, 0.0, 20.0)))
    assert (s.cleared, s.missed, s.active) == (0, 3, 4)
    # 3D distance: right y but 2 m too high -> missed.
    s.update(0.0, np.array((39.0, -4.0, 22.0)), np.array((41.0, -4.0, 22.0)))
    assert (s.cleared, s.missed, s.active) == (0, 4, 5)


# --- soaring score ------------------------------------------------------------------------

def test_soaring_mean_altitude_integration():
    t = np.linspace(0.0, 60.0, 601)
    assert soaring.mean_altitude(t, np.full_like(t, 20.0), 60.0) == pytest.approx(20.0)
    # Linear climb 20 -> 40 m: mean 30 m.
    assert soaring.mean_altitude(t, 20.0 + t / 3.0, 60.0) == pytest.approx(30.0)
    # Crash at 30 s at constant 10 m: the remaining 30 s count as 0.
    half = t <= 30.0
    assert soaring.mean_altitude(t[half], np.full(half.sum(), 10.0), 60.0) == pytest.approx(5.0)
    # Below ground counts as 0, and samples after the duration are ignored.
    assert soaring.mean_altitude(t, np.full_like(t, -3.0), 60.0) == 0.0
    t2 = np.linspace(0.0, 120.0, 1201)
    assert soaring.mean_altitude(t2, np.where(t2 <= 60, 7.0, 1e6), 60.0) == pytest.approx(7.0)


def test_soaring_task_and_short_run(template):
    task = soaring.make_task(template.spec)
    assert task["battery_J"] == pytest.approx(100.0 * template.spec.mass)
    assert task["ridge"] == {"amplitude": 15.0, "wavelength": 200.0, "width": 8.0, "peak": 2.5}
    res = soaring.run(template, duration=2.0)
    assert 0.0 < res.score <= 25.0
    assert res.details["battery_J"] == pytest.approx(1.9)


# --- efficiency ---------------------------------------------------------------------------

def test_efficiency_score_is_the_effective_glide_ratio():
    m, g = 0.4, 9.81
    # Level flight: 100 m on 100 J at constant speed -> m g d / E.
    score, d = efficiency.score_flight(m, 100.0, (0, 0, 20), (100, 0, 20), (9, 0, 0), (9, 0, 0),
                                       False)
    assert score == pytest.approx(m * g * 100 / 100.0) and d["reason"] == "ok"
    # Gliding down 3 m for free is charged as m g 3 of energy: a glider
    # scores its glide ratio (here 10).
    score, _ = efficiency.score_flight(m, 0.0, (0, 0, 20), (30, 0, 17), (9, 0, 0), (9, 0, 0),
                                       False)
    assert score == pytest.approx(10.0)
    # Speed given up is charged too; any direction counts, circling does not.
    s1, _ = efficiency.score_flight(m, 50.0, (0, 0, 20), (0, 60, 20), (9, 0, 0), (5, 0, 0), False)
    assert s1 == pytest.approx(m * g * 60 / (50.0 + 0.5 * m * (81 - 25)))
    # Outside the altitude band, crashed, or a non-physical balance: 0.
    assert efficiency.score_flight(m, 0.0, (0, 0, 20), (500, 0, 10), (9, 0, 0), (9, 0, 0),
                                   False)[0] == 0.0
    assert efficiency.score_flight(m, 10.0, (0, 0, 20), (50, 0, 20), (0, 0, 0), (0, 0, 0),
                                   True)[0] == 0.0
    assert efficiency.score_flight(m, 0.0, (0, 0, 20), (50, 0, 22), (0, 0, 0), (0, 0, 0),
                                   False)[1]["reason"] == "non-positive energy balance"


def test_efficiency_task_and_short_run(template):
    task = efficiency.make_task(template.spec)
    assert task == {"name": "efficiency", "duration": 60.0, "altitude_tolerance": 3.0}
    a = efficiency.run(template, duration=1.0)
    b = efficiency.run(template, duration=1.0)
    assert a.score == b.score and a.details == b.details
    assert a.details["energy_used_J"] > 0 and a.score >= 0.0


# --- gust ---------------------------------------------------------------------------------

def test_gust_task_and_pace_course(template):
    spec = template.spec
    task = gust.make_task(spec)
    assert task == {"name": "gust", "cruise_speed": 0.0,
                    "fail_radius": pytest.approx(1.0 + 2.0 * spec.wingspan),
                    "calm_time": 5.0, "ramp": 0.25}
    c = gust.PaceCourse(speed=10.0, radius=2.0)
    target, extra = c.observe_args(3.0)
    assert np.allclose(target, (30.0, 0.0, 20.0)) and extra == {"target_vel": [10.0, 0.0, 0.0]}
    assert not c.update(3.0, None, np.array((31.5, 1.0, 20.5)))
    assert c.update(3.0, None, np.array((30.0, 0.0, 17.9)))
    assert gust.intensity(4.0) == 0.0 and gust.intensity(25.0) == pytest.approx(5.0)
    assert gust.DURATION == 65.0


def test_gust_template_fails_in_calm_and_is_not_qualified(template):
    res = gust.run(template, duration=6.0)
    assert res.score == 0.0
    assert res.details["qualified"] is False
    assert [s["seed"] for s in res.details["per_seed"]] == [1, 2, 3]
    assert not gust.qualify(template)


def _entry_with(template, controller_cls):
    return ModelEntry(spec=template.spec, controller_cls=controller_cls, path=template.path)


@pytest.mark.parametrize("t_end, outcome, score, qualified", [
    (13.0, "left radius", 2.0, True),
    (65.0, "survived", 15.0, True),
    (4.0, "crash", 0.0, False),
])
def test_gust_score_is_intensity_at_failure(template, monkeypatch, t_end, outcome, score,
                                            qualified):
    """Scoring arithmetic, with the flight itself faked."""
    def fake_fly(entry, ep):
        assert ep.task["name"] == "gust" and ep.duration == gust.DURATION
        assert ep.wind.calm_time == 5.0 and ep.wind.ramp == 0.25 and ep.battery_J is None
        ep.course.failed = outcome == "left radius"
        return Flight(t=t_end, crashed=outcome == "crash", stopped=ep.course.failed,
                      energy_used=0.0, times=np.zeros(1), track=np.zeros((1, 3)))

    monkeypatch.setattr(gust, "fly_episode", fake_fly)
    res = gust.run(template)
    assert res.score == pytest.approx(score)
    assert res.details["qualified"] is qualified
    assert {s["reason"] for s in res.details["per_seed"]} == {outcome}


# --- errors from model code ---------------------------------------------------------------

def test_controller_exception_and_nan_become_error_notes(template):
    class Raises:
        def __init__(self, spec, task):
            pass

        def act(self, obs):
            raise ValueError("boom")

    class NaN(Raises):
        def act(self, obs):
            return Command(freq=float("nan"))

    for cls, text in ((Raises, "boom"), (NaN, "non-finite")):
        entry = _entry_with(template, cls)
        with pytest.raises(ControllerError, match=text):
            fly(entry, {}, 0.1)
        results = run_challenges(entry, ["agility", "featherweight"])
        for res in results.values():
            assert res.score == 0.0 and text in res.error
        doc = results_json(template.spec, "x", results)
        assert "error" in doc["challenges"]["agility"]


def test_fly_starts_at_20m_heading_x(template):
    flight = fly(template, {}, 0.05)
    assert np.allclose(flight.track[0], START_POS)
    assert flight.times[0] == 0.0 and len(flight.track) == len(flight.times)


# --- whole pipeline on the template --------------------------------------------------------

SHORT = {"gust": {"duration": 6.0}, "soaring": {"duration": 2.0}, "agility": {"duration": 2.0},
         "efficiency": {"duration": 2.0}}


def test_run_all_challenges_short_and_deterministic(template):
    a = results_json(template.spec, "_template", run_challenges(template, params=SHORT))
    b = results_json(template.spec, "_template", run_challenges(template, params=SHORT))
    assert a == b
    assert list(a["challenges"]) == list(CHALLENGES)
    assert a["mass_g"] == 19.0 and a["ornizoo_version"]
    assert a["challenges"]["featherweight"] == {
        "score": 19.0, "unit": "g", "details": {"qualified": False, "mass_g": 19.0}}
    text = json.dumps(a)
    assert "time" not in json.loads(text) and "runtime" not in text


def test_results_json_keeps_previous_challenges(template):
    old = {"folder": "m", "challenges": {"soaring": {"score": 9.0, "unit": "m", "details": {}}}}
    res = {"agility": ChallengeResult("agility", 3.0, "gates", {"missed": 0})}
    doc = results_json(template.spec, "m", res, old)
    assert doc["challenges"]["soaring"]["score"] == 9.0
    assert doc["challenges"]["agility"]["score"] == 3.0
    assert "soaring" not in results_json(template.spec, "other", res, old)["challenges"]


# --- leaderboards -------------------------------------------------------------------------

def _doc(model, mass_g, gust_score, qualified, soar, cleared, missed, error=None):
    agility_res = {"score": cleared, "unit": "gates",
                   "details": {"cleared": cleared, "missed": missed, "crashed": False,
                               "t_end": 20.0}}
    if error:
        agility_res = {"score": 0.0, "unit": "gates", "details": {}, "error": error}
    return {
        "model": model, "folder": model, "author": f"{model}-author", "mass_g": mass_g,
        "wingspan_m": 0.2, "ornizoo_version": "0.1.0",
        "challenges": {
            "gust": {"score": gust_score, "unit": "m/s", "details": {
                "qualified": qualified, "per_seed": [
                    {"seed": 1, "score": gust_score, "t_end": 9.0, "reason": "crash",
                     "qualified": qualified}]}},
            "soaring": {"score": soar, "unit": "m", "details": {
                "crashed": False, "t_end": 60.0, "max_altitude": 30.0, "in_ribbon_frac": 0.5}},
            "agility": agility_res,
            "featherweight": {"score": mass_g, "unit": "g",
                              "details": {"qualified": qualified, "mass_g": mass_g}},
        },
    }


FAKE = [
    _doc("crow", 400.0, 6.5, True, 25.0, 7, 3),
    _doc("hummingbird", 6.0, 9.0, True, 3.0, 7, 1),
    _doc("dragonfly", 1.2, 0.0, False, 2.0, 0, 0, error="ControllerError: act() raised"),
    _doc("moth", 3.0, 2.0, True, 12.0, 9, 0),
]


def _models_in(table: str) -> list[str]:
    return [line.split("|")[2].strip() for line in table.splitlines()[2:]]


def test_leaderboard_ranking():
    assert _models_in(challenge_table(FAKE, "gust")) == ["hummingbird", "crow", "moth", "dragonfly"]
    assert _models_in(challenge_table(FAKE, "soaring"))[0] == "crow"
    # Agility: moth 9 gates; crow and hummingbird tie on 7, fewer misses wins.
    assert _models_in(challenge_table(FAKE, "agility")) == ["moth", "hummingbird", "crow",
                                                             "dragonfly"]


def test_featherweight_ranking():
    table = challenge_table(FAKE, "featherweight")
    # Lightest QUALIFIED first; the 1.2 g dragonfly is not qualified.
    assert _models_in(table) == ["moth", "hummingbird", "crow", "dragonfly"]
    rows = table.splitlines()
    assert rows[2].startswith("| 1 | moth") and "| 3 |" in rows[2]
    assert rows[-1].startswith("| - | dragonfly") and "not qualified" in rows[-1]


def test_featherweight_reuses_gust_qualification(template):
    gust_ok = ChallengeResult("gust", 3.0, "m/s", {"qualified": True})
    res = featherweight.run(template, gust_result=gust_ok)
    assert res.score == pytest.approx(19.0) and res.details["qualified"] is True
    assert featherweight.HIGHER_IS_BETTER is False


def test_leaderboard_markdown_files(tmp_path):
    written = generate(FAKE, tmp_path)
    assert sorted(p.name for p in written) == sorted(
        ["gust.md", "soaring.md", "agility.md", "efficiency.md", "featherweight.md", "README.md"])
    agility_md = (tmp_path / "agility.md").read_text(encoding="utf-8")
    assert agility_md.startswith("<!--") and "# Agility" in agility_md
    assert "| Rank | Model | Author | Score (gates) | Details |" in agility_md
    assert "error: ControllerError" in agility_md
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    for module in CHALLENGES.values():
        assert f"## [{module.TITLE}]" in readme
    assert "hummingbird-author" in readme
    # Deterministic output.
    generate(FAKE, tmp_path / "again")
    assert (tmp_path / "again" / "README.md").read_text(encoding="utf-8") == readme
    assert "_No results yet._" in challenge_table([], "gust")


def test_leaderboard_cli_skips_underscore_folders(tmp_path, capsys):
    models, results, out = tmp_path / "models", tmp_path / "results", tmp_path / "lb"
    shutil.copytree(TEMPLATE, models / "_template")
    shutil.copytree(TEMPLATE, models / "moth")
    results.mkdir()
    (results / "moth.json").write_text(json.dumps(FAKE[3]), encoding="utf-8")
    (results / "_template.json").write_text(json.dumps(FAKE[0]), encoding="utf-8")
    cli_main(["leaderboard", "--models", str(models), "--results", str(results),
              "--out", str(out)])
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "moth" in readme and "crow" not in readme


def test_leaderboard_rerun_replaces_stale_results_with_lf_files(tmp_path, capsys):
    models, results, out = tmp_path / "models", tmp_path / "results", tmp_path / "lb"
    moth = models / "moth"
    shutil.copytree(TEMPLATE, moth)
    spec_file = moth / "model.yaml"
    spec_file.write_text(spec_file.read_text(encoding="utf-8").replace(
        "name: template", "name: moth"), encoding="utf-8")
    results.mkdir()
    stale = dict(FAKE[3], model="moth", folder="moth")
    (results / "moth.json").write_text(json.dumps(stale), encoding="utf-8")
    args = ["leaderboard", "--models", str(models), "--results", str(results), "--out", str(out)]
    cli_main(args + ["--run-missing"])        # the stale file is used as it is
    assert json.loads((results / "moth.json").read_text(encoding="utf-8")) == stale
    cli_main(args + ["--rerun"])              # re-scored from the model itself
    fresh = json.loads((results / "moth.json").read_text(encoding="utf-8"))
    assert fresh != stale and fresh["model"] == "moth"
    assert fresh["challenges"]["featherweight"]["details"]["qualified"] is False
    for path in [results / "moth.json", *out.glob("*.md")]:
        assert b"\r" not in path.read_bytes(), path
    assert "--rerun" in (out / "README.md").read_text(encoding="utf-8")


def test_soaring_and_agility_flag_models_not_gust_qualified():
    table = challenge_table(FAKE, "soaring")
    flagged = [line for line in table.splitlines() if "NOT gust-qualified" in line]
    assert [line.split("|")[2].strip() for line in flagged] == ["dragonfly"]


# --- lint / check -------------------------------------------------------------------------

def test_lint_accepts_template():
    assert lint_controller(TEMPLATE) == []


@pytest.mark.parametrize("source, message", [
    ("import os\nclass Controller:\n    def act(self, obs): pass\n", "import of 'os'"),
    ("from subprocess import run\nclass Controller:\n    def act(self, o): pass\n",
     "'subprocess'"),
    ("import numpy.random, socket\nclass Controller:\n    def act(self, o): pass\n", "'socket'"),
    ("class Controller:\n    def act(self, o):\n        open('x', 'w')\n", "'open'"),
    ("class Controller:\n    def act(self, o):\n        eval('1')\n", "'eval'"),
    ("import math\nclass Controller:\n    def act(self, o):\n        math.__import__\n",
     "'.__import__'"),
    ("from . import helper\nclass Controller:\n    def act(self, o): pass\n", "relative"),
    ("import math\n", "class Controller"),
    ("class Controller:\n    def step(self, o): pass\n", "'act(self, obs)'"),
    ("class Controller(\n", "syntax error"),
])
def test_lint_rejects(source, message):
    problems = lint_source(source)
    assert problems and any(message in p for p in problems), problems


def test_lint_allows_inherited_act_and_allowed_imports():
    source = ("from __future__ import annotations\nimport math\nimport numpy as np\n"
              "from dataclasses import dataclass\nfrom typing import Any\n"
              "from ornizoo.controller import BaseController, Command\n"
              "class Base(BaseController):\n    def act(self, obs): return Command()\n"
              "class Controller(Base):\n    pass\n")
    assert lint_source(source) == []


def test_check_model(tmp_path, capsys):
    assert check_model(TEMPLATE) == []
    bad = tmp_path / "bad"
    shutil.copytree(TEMPLATE, bad)
    # A ranked folder must carry its own name.
    problems = check_model(bad)
    assert len(problems) == 1 and "must be the folder name 'bad'" in problems[0]
    spec_file = bad / "model.yaml"
    spec_file.write_text(spec_file.read_text(encoding="utf-8").replace(
        "name: template", "name: bad"), encoding="utf-8")
    controller = bad / "controller.py"
    controller.write_text("import os\n" + controller.read_text(encoding="utf-8"),
                          encoding="utf-8")
    problems = check_model(bad)
    assert len(problems) == 1 and "'os'" in problems[0]
    with pytest.raises(SystemExit):
        cli_main(["check", str(bad)])


def test_cli_run_writes_json(tmp_path, capsys):
    out = tmp_path / "results" / "t.json"
    cli_main(["run", str(TEMPLATE), "--challenge", "featherweight", "--json", str(out)])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["folder"] == "_template"
    assert doc["challenges"]["featherweight"]["details"]["qualified"] is False
    printed = capsys.readouterr().out
    assert "featherweight" in printed and "19 g" in printed
