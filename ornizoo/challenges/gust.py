"""Gust challenge -- which model resists wind the most?

Rules
-----
* Start at (0, 0, 20) m, heading +x, with the model's ``launch`` speed/pitch.
* A *pace target* starts at the start position and moves along +x at
  ``spec.cruise_speed`` (0 for hoverers) at constant altitude 20 m:
  ``target(t) = (cruise_speed * t, 0, 20)``.
* Observation: ``obs.target`` = current pace-target position,
  ``obs.extra = {"target_vel": [cruise_speed, 0, 0]}``.
* Task dict: ``{"name": "gust", "cruise_speed": v, "fail_radius": R,
  "calm_time": 5.0, "ramp": 0.25}``.
* Wind (:class:`ornizoo.wind.GustField`): calm for the first 5 s, then
  spatially uniform turbulence -- a seeded sum of 8 sinusoids (0.2-3 Hz,
  random 3D directions) normalised so its peak magnitude is about the
  intensity ``I(t) = 0.25 m/s per s * (t - 5 s)``.
* The run FAILS when the distance from the centre of mass to the pace target
  exceeds ``R = 1.0 m + 2 * wingspan`` (full tip-to-tip span), or on a crash
  (ground contact / NaN). Checked after every control step. Maximum 65 s,
  i.e. I = 15 m/s.

Score
-----
Intensity reached at failure, ``I(t_fail)`` in m/s (15 if the model survives
all 65 s), averaged over the 3 fixed seeds (1, 2, 3). Higher is better.
``qualified`` is True when the model survived the calm first 5 s in every
seed; the ``featherweight`` challenge uses it.
"""

from __future__ import annotations

import math

import numpy as np

from ..wind import GustField
from .common import START_POS, ChallengeResult, Episode, Timer, fly_episode, rnd

NAME = "gust"
TITLE = "Gust"
QUESTION = "Which model resists wind the most?"
UNIT = "m/s"
HIGHER_IS_BETTER = True

SEEDS = (1, 2, 3)
CALM_TIME = 5.0             # s of still air before the ramp
RAMP = 0.25                 # m/s of intensity per second
MAX_INTENSITY = 15.0        # m/s, reached at the end of the episode
DURATION = CALM_TIME + MAX_INTENSITY / RAMP   # 65 s


def fail_radius(spec) -> float:
    """Allowed distance from the pace target (m)."""
    return 1.0 + 2.0 * spec.wingspan


def make_task(spec) -> dict:
    return {"name": NAME, "cruise_speed": float(spec.cruise_speed),
            "fail_radius": fail_radius(spec), "calm_time": CALM_TIME, "ramp": RAMP}


def intensity(t: float) -> float:
    return RAMP * max(0.0, t - CALM_TIME)


class PaceCourse:
    """Target moving along +x at the cruise speed; fails beyond the radius."""

    def __init__(self, speed: float, radius: float):
        self.speed = speed
        self.radius = radius
        self.extra = {"target_vel": [speed, 0.0, 0.0]}
        self.failed = False

    def target(self, t: float) -> np.ndarray:
        return np.array((START_POS[0] + self.speed * t, START_POS[1], START_POS[2]))

    def observe_args(self, t):
        return self.target(t), self.extra

    def update(self, t, prev_pos, pos):
        tx = START_POS[0] + self.speed * t
        d = math.sqrt((pos[0] - tx) ** 2 + (pos[1] - START_POS[1]) ** 2
                      + (pos[2] - START_POS[2]) ** 2)
        if d > self.radius:
            self.failed = True
        return self.failed


def episode(spec, seed: int = SEEDS[0], duration: float = DURATION) -> Episode:
    """The episode of one seed (task, pace course, gust field)."""
    course = PaceCourse(float(spec.cruise_speed), fail_radius(spec))
    # Normalised over the full 65 s whatever ``duration`` is, so a shortened
    # run (tests) sees exactly the same wind as the real one.
    wind = GustField(seed, calm_time=CALM_TIME, ramp=RAMP, duration=DURATION)
    return Episode(task=make_task(spec), duration=duration, course=course, wind=wind, seed=seed)


def run_seed(entry, seed: int, duration: float = DURATION):
    """One episode. Returns (per-seed details dict, track)."""
    ep = episode(entry.spec, seed, duration)
    course = ep.course
    flight = fly_episode(entry, ep)
    if flight.crashed:
        reason = "crash"
    elif course.failed:
        reason = "left radius"
    else:
        reason = "survived"
    t_end = flight.t
    return ({"seed": seed, "score": rnd(intensity(t_end)), "t_end": rnd(t_end, 3),
             "reason": reason, "qualified": t_end > CALM_TIME}, flight.track)


def run(entry, seeds=SEEDS, duration: float = DURATION) -> ChallengeResult:
    """Fly every seed and score (see module docstring)."""
    with Timer() as timer:
        per_seed, tracks = [], []
        for seed in seeds:
            info, track = run_seed(entry, seed, duration)
            per_seed.append(info)
            tracks.append((f"seed {seed}", track))
    spec = entry.spec
    score = float(np.mean([s["score"] for s in per_seed]))
    details = {
        "qualified": all(s["qualified"] for s in per_seed),
        "per_seed": per_seed,
        "fail_radius_m": rnd(fail_radius(spec)),
        "cruise_speed": rnd(float(spec.cruise_speed)),
    }
    return ChallengeResult(
        name=NAME, score=score, unit=UNIT, details=details, tracks=tracks,
        drawing={"pace_speed": float(spec.cruise_speed), "radius": fail_radius(spec),
                 "t_end": max(s["t_end"] for s in per_seed)},
        runtime_s=timer.seconds)


def qualify(entry, seeds=SEEDS) -> bool:
    """Cheap qualification check: fly only the calm period of every seed."""
    return all(run_seed(entry, seed, CALM_TIME + 0.05)[0]["qualified"] for seed in seeds)


def summary(details: dict) -> str:
    """One-line description of the details for the leaderboard."""
    reasons = ", ".join(f"{s['reason']} @ {s['t_end']:.1f} s" for s in details["per_seed"])
    return ("" if details["qualified"] else "NOT qualified; ") + reasons
