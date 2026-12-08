"""Tests of the showcase renderer (``ornizoo.showcase``).

Scene MJCF is built and compiled for every habitat and model without any
rendering; the replay is checked against the challenge loop it mirrors. A
one-frame render smoke test runs only where offscreen OpenGL is available.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from ornizoo import load_model
from ornizoo import showcase as S
from ornizoo.challenges.agility import Slalom
from ornizoo.challenges.common import fly

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["hummingbird", "dragonfly", "crow", "_template"]


@pytest.fixture(scope="module")
def entries():
    return {name: load_model(ROOT / "models" / name) for name in MODELS}


@pytest.mark.parametrize("scene_name", sorted(S.SCENES))
def test_scene_compiles_for_every_model(entries, scene_name):
    for name, entry in entries.items():
        scene = S.SCENES[scene_name](entry.spec, 0)
        model = S.compile_scene(scene, entry.spec)
        assert model.body("craft").mocapid[0] >= 0
        n_wings = 2 * len(entry.spec.wings)
        for i in range(n_wings):
            assert model.body(f"wing{i}").mocapid[0] >= 0, (scene_name, name)


def test_scenes_are_deterministic(entries):
    spec = entries["crow"].spec
    xml_a, files_a = S.build_scene_mjcf(S.hills_scene(spec, seed=3), spec)
    xml_b, files_b = S.build_scene_mjcf(S.hills_scene(spec, seed=3), spec)
    assert xml_a == xml_b and files_a == files_b
    xml_c, _ = S.build_scene_mjcf(S.hills_scene(spec, seed=4), spec)
    assert xml_c != xml_a


def test_replay_matches_the_challenge_loop(entries):
    """record_flight flies exactly the episode the challenge flies."""
    entry = entries["dragonfly"]
    course = Slalom(entry.spec.wingspan)
    flight = fly(entry, course.task(), 0.5, course)
    rec = S.record_flight(entry, "agility", duration=0.5)
    np.testing.assert_allclose(rec.pos, flight.track, atol=1e-12)
    np.testing.assert_allclose(rec.t, flight.times, atol=1e-12)
    # Wing frames are unit vectors, sampled at least once per control step.
    assert len(rec.wing_t) >= len(rec.t)
    np.testing.assert_allclose(np.linalg.norm(rec.span, axis=-1), 1.0, atol=1e-9)


def test_overlays_compile(entries):
    entry = entries["hummingbird"]
    rec = S.record_flight(entry, "agility", duration=0.1)
    assert "gates" in rec.overlay
    S.compile_scene(S.garden_scene(entry.spec), entry.spec, rec)
    rec = S.record_flight(entries["crow"], "soaring", duration=0.1)
    model = S.compile_scene(S.hills_scene(entries["crow"].spec), entries["crow"].spec, rec)
    assert model.body("mote0").mocapid[0] >= 0


def test_tour_course_is_smooth_and_periodic():
    tour = S.TourCourse([(0, 0, 20), (0.3, 0.1, 19.9), (0.1, -0.2, 20.1)], dwell=0.2, speed=0.5)
    t = np.linspace(tour.settle, tour.settle + tour.period, 2001)
    pos = np.array([tour.state(x)[0] for x in t])
    assert np.max(np.linalg.norm(np.diff(pos, axis=0), axis=1)) < 0.01
    np.testing.assert_allclose(pos[0], pos[-1], atol=1e-9)
    target, extra = tour.observe_args(tour.settle + 0.5 * tour.period)
    assert target.shape == (3,) and np.asarray(extra["target_vel"]).shape == (3,)


def test_png_encoder_round_trip():
    img = (np.random.default_rng(0).random((5, 7, 3)) * 255).astype(np.uint8)
    data = S.png_bytes(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (7, 5)
    start = data.index(b"IDAT") + 4
    length = struct.unpack(">I", data[start - 8:start - 4])[0]
    raw = np.frombuffer(zlib.decompress(data[start:start + length]), np.uint8).reshape(5, 1 + 21)
    np.testing.assert_array_equal(raw[:, 1:].reshape(5, 7, 3), img)


def test_one_frame_render(entries):
    """Smoke test of the full pipeline at a tiny size (skipped without GL)."""
    try:
        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 16, 16):
            pass
    except Exception as err:  # noqa: BLE001 - backend errors vary by platform
        pytest.skip(f"no offscreen OpenGL: {err}")
    entry = entries["dragonfly"]
    stage = S.prepare(entry, "pond", "free", duration=0.3)
    shot = S.Shot(start=0.1, seconds=0.04, fps=25, speed=0.5, blur=2, loop_fade=0)
    frames = S.render_clip(stage, shot, 64, 36)
    assert len(frames) == 1 and frames[0].shape == (36, 64, 3)
    assert frames[0].std() > 1.0                  # not a blank image


def test_plain_render_and_gif(entries, tmp_path):
    """The plain engine render (docs/media GIFs) at a tiny size (skipped without GL)."""
    try:
        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 16, 16):
            pass
    except Exception as err:  # noqa: BLE001 - backend errors vary by platform
        pytest.skip(f"no offscreen OpenGL: {err}")
    frames, slowmo = S.render_plain(entries["crow"], None, start=0.2, beats=1, clip_seconds=0.12,
                                    fps=25, width=48, height=36, subframes=2)
    assert len(frames) == 3 and frames[0].shape == (36, 48, 3)
    assert slowmo == pytest.approx(0.12 * entries["crow"].spec.defaults.freq)
    size = S.save_gif(frames, tmp_path / "plain.gif", 25, focus=True)
    assert size == (tmp_path / "plain.gif").stat().st_size > 100


def test_wing_frames_interpolate_between_physics_steps(entries):
    rec = S.record_flight(entries["hummingbird"], None, duration=0.05)
    t0, t1 = rec.wing_t[10], rec.wing_t[11]
    span, chord = rec.wing_frames(0.5 * (t0 + t1))
    np.testing.assert_allclose(np.linalg.norm(span, axis=1), 1.0)
    np.testing.assert_allclose(np.sum(span * chord, axis=1), 0.0, atol=1e-12)
    a, _ = rec.wing_frames(t0)
    b, _ = rec.wing_frames(t1)
    assert np.all(np.linalg.norm(span - a, axis=1) > 0) and np.all(np.linalg.norm(span - b, axis=1) > 0)
