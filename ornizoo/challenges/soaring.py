"""Soaring challenge -- which model uses wind currents the most?

Rules
-----
* Start at (0, 0, 20) m, heading +x, with the model's ``launch`` speed/pitch.
* Battery: 100 J per kg of model mass (``Simulation(battery_J=...)``). At the
  zoo's 100 W/kg power limit that is about one second of full-power flapping.
  Once it is empty the wingbeat stops and every command that moves the wings
  (stroke amplitude, offset, stroke plane and their differentials, the
  upstroke fold) is frozen where it is, and a hand fold (and the feathering
  of a folding wing) only creeps; the controller keeps steering with
  feathering and the tail.
* Wind (:class:`ornizoo.wind.RibbonUpdraft`): a meandering updraft ribbon
  along +x, nothing else. Centreline ``y_c(x) = A sin(2 pi x / lambda)``,
  vertical wind ``w = peak * exp(-((y - y_c) / width)^2)`` with A = 15 m,
  lambda = 200 m, width = 8 m, peak = 2.5 m/s. The start point lies on the
  centreline.
* Task dict: ``{"name": "soaring", "ridge": {"amplitude": 15, "wavelength": 200,
  "width": 8, "peak": 2.5}, "battery_J": ...}``. The map is public:
  controllers may use it (e.g. ``RibbonUpdraft.from_dict(task["ridge"])``).
  ``obs.target`` is None; ``obs.wind`` gives the local wind as usual.
* Duration 60 s; ends early on a crash.

Score
-----
Time-averaged altitude above the ground over the full 60 s, in metres:
``(1/60 s) * integral of z(t) dt`` (trapezoidal rule over the control steps),
where every second after a crash counts as altitude 0. Higher is better. A
model that just falls scores a few metres at most; one that rides the ribbon
and climbs scores more than 20.

Since 0.2.0 the wings feel their own downwash, so a stopped, autorotating
wing sinks at the momentum-theory rate (faster than the ribbon rises for the
starter hover models; see docs/physics.md, "Induced velocity").
"""

from __future__ import annotations

import numpy as np

from ..wind import RibbonUpdraft
from .common import ChallengeResult, Episode, Timer, fly_episode, rnd

NAME = "soaring"
TITLE = "Soaring"
QUESTION = "Which model uses wind currents the most?"
UNIT = "m"
HIGHER_IS_BETTER = True

DURATION = 60.0
BATTERY_J_PER_KG = 100.0
RIDGE = {"amplitude": 15.0, "wavelength": 200.0, "width": 8.0, "peak": 2.5}


def make_task(spec) -> dict:
    return {"name": NAME, "ridge": dict(RIDGE), "battery_J": BATTERY_J_PER_KG * spec.mass}


def mean_altitude(times: np.ndarray, z: np.ndarray, duration: float) -> float:
    """Time-average of max(z, 0) over [0, duration]; time not covered by the
    samples (after a crash) counts as 0."""
    z = np.maximum(np.asarray(z, dtype=float), 0.0)
    times = np.asarray(times, dtype=float)
    keep = times <= duration + 1e-9
    times, z = times[keep], z[keep]
    if len(times) < 2:
        return 0.0
    area = float(np.sum(0.5 * (z[1:] + z[:-1]) * np.diff(times)))
    return area / duration


def episode(spec, duration: float = DURATION, seed: int = 0) -> Episode:
    """The soaring episode (task, updraft ribbon, battery; no course)."""
    task = make_task(spec)
    return Episode(task=task, duration=duration, wind=RibbonUpdraft.from_dict(task["ridge"]),
                   battery_J=task["battery_J"], seed=seed)


def run(entry, duration: float = DURATION, seed: int = 0) -> ChallengeResult:
    """Fly the ribbon and score (see module docstring)."""
    ep = episode(entry.spec, duration, seed)
    task, ribbon = ep.task, ep.wind
    with Timer() as timer:
        flight = fly_episode(entry, ep)
    track = flight.track
    score = mean_altitude(flight.times, track[:, 2], duration)
    in_lift = [abs(y - ribbon.centreline(x)) < ribbon.width for x, y in track[:, :2]]
    details = {
        "crashed": bool(flight.crashed),
        "t_end": rnd(flight.t, 3),
        "max_altitude": rnd(float(track[:, 2].max())),
        "final_altitude": rnd(0.0 if flight.crashed else float(track[-1, 2])),
        "distance_x": rnd(float(track[-1, 0])),
        "in_ribbon_frac": rnd(float(np.mean(in_lift))),
        "battery_J": rnd(task["battery_J"]),
        "energy_used_J": rnd(flight.energy_used),
    }
    return ChallengeResult(name=NAME, score=score, unit=UNIT, details=details,
                           tracks=[("flight", track)], drawing={"ridge": RIDGE},
                           runtime_s=timer.seconds)


def summary(details: dict) -> str:
    status = f"crashed @ {details['t_end']:.1f} s" if details["crashed"] else "airborne at end"
    return (f"{status}; max alt {details['max_altitude']:.1f} m; "
            f"{100 * details['in_ribbon_frac']:.0f}% of time in ribbon")
