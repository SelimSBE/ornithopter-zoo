"""Agility challenge -- which model is the most agile?

Rules
-----
* Start at (0, 0, 20) m, heading +x, with the model's ``launch`` speed/pitch.
  Still air. Duration 20 s; ends early on a crash.
* A slalom scaled to the model's full (tip-to-tip) wingspan ``b``: gate
  ``i = 1..200`` is centred at ``x_i = 10 b i``, ``y_i = +4 b`` for odd i and
  ``-4 b`` for even i (the first gate is on the left, +y), ``z = 20`` m. Gate
  radius ``r = 1.5 b``.
* The *active gate* is the lowest-index gate whose plane ``x = x_i`` the model
  has not crossed yet. When the centre of mass crosses that plane moving in
  +x, its crossing point is found by linear interpolation between the two
  control steps on either side of the plane; if that point is within ``r``
  (3D distance) of the gate centre the gate is CLEARED, otherwise MISSED.
  Either way the next gate becomes active (several gates may be decided in
  one step).
* Observation: ``obs.target`` = active gate centre, ``obs.extra =
  {"gate_index": i, "next_target": centre of gate i+1, "gate_radius": r}``.
* Task dict: ``{"name": "agility", "gate_spacing": 10 b, "gate_offset": 4 b,
  "gate_radius": 1.5 b, "duration": 20.0}``.

Score
-----
Number of gates cleared in 20 s. Higher is better; ties are broken by fewer
gates missed.
"""

from __future__ import annotations

import numpy as np

from .common import START_POS, ChallengeResult, Episode, Timer, fly_episode, rnd

NAME = "agility"
TITLE = "Agility"
QUESTION = "Which model is the most agile?"
UNIT = "gates"
HIGHER_IS_BETTER = True

DURATION = 20.0
N_GATES = 200
SPACING = 10.0      # x spacing, in wingspans
OFFSET = 4.0        # lateral offset, in wingspans
RADIUS = 1.5        # gate radius, in wingspans


class Slalom:
    """Gate geometry and the clear/miss bookkeeping (a :class:`Course`)."""

    def __init__(self, wingspan: float, n_gates: int = N_GATES):
        b = wingspan
        self.spacing, self.offset, self.radius = SPACING * b, OFFSET * b, RADIUS * b
        idx = np.arange(1, n_gates + 1)
        # Row i-1 is gate i (gates are numbered from 1).
        self.centres = np.column_stack((
            START_POS[0] + self.spacing * idx,
            START_POS[1] + np.where(idx % 2 == 1, self.offset, -self.offset),
            np.full(n_gates, START_POS[2])))
        self.active = 1             # index of the active gate (1-based)
        self.cleared = 0
        self.missed = 0
        self.log = []               # [(gate index, cleared?, miss distance)]

    def centre(self, i: int) -> np.ndarray:
        """Centre of gate i (1-based); beyond the last gate, the last one."""
        return self.centres[min(i, len(self.centres)) - 1]

    def task(self) -> dict:
        return {"name": NAME, "gate_spacing": self.spacing, "gate_offset": self.offset,
                "gate_radius": self.radius, "duration": DURATION}

    def observe_args(self, t):
        i = self.active
        return self.centre(i).copy(), {"gate_index": i, "next_target": self.centre(i + 1).copy(),
                                "gate_radius": self.radius}

    def update(self, t, prev_pos, pos) -> bool:
        x0, x1 = prev_pos[0], pos[0]
        while self.active <= len(self.centres):
            gate = self.centres[self.active - 1]
            if not x0 < gate[0] <= x1:      # plane not crossed (in +x) this step
                break
            s = (gate[0] - x0) / (x1 - x0)
            crossing = prev_pos + s * (pos - prev_pos)
            dist = float(np.linalg.norm(crossing - gate))
            ok = dist <= self.radius
            self.cleared += ok
            self.missed += not ok
            self.log.append((self.active, ok, dist))
            self.active += 1
        return False


def episode(spec, duration: float = DURATION, seed: int = 0) -> Episode:
    """The slalom episode (task and gate course; still air)."""
    course = Slalom(spec.wingspan)
    return Episode(task=course.task(), duration=duration, course=course, seed=seed)


def run(entry, duration: float = DURATION, seed: int = 0) -> ChallengeResult:
    """Fly the slalom and score (see module docstring)."""
    ep = episode(entry.spec, duration, seed)
    course = ep.course
    with Timer() as timer:
        flight = fly_episode(entry, ep)
    details = {
        "cleared": course.cleared,
        "missed": course.missed,
        "crashed": bool(flight.crashed),
        "t_end": rnd(flight.t, 3),
        "gate_radius_m": rnd(course.radius),
        "miss_distances": [rnd(d, 3) for _, _, d in course.log],
    }
    reached = max(course.active, 2)
    return ChallengeResult(name=NAME, score=float(course.cleared), unit=UNIT, details=details,
                           tracks=[("flight", flight.track)],
                           drawing={"gates": course.centres[:reached + 1].tolist(),
                                    "radius": course.radius},
                           runtime_s=timer.seconds)


def summary(details: dict) -> str:
    end = f"crashed @ {details['t_end']:.1f} s" if details["crashed"] else "no crash"
    return f"{details['missed']} missed; {end}"
