"""Efficiency challenge -- which model carries its weight the furthest per joule?

Rules
-----
* Start at (0, 0, 20) m, heading +x, with the model's ``launch`` speed/pitch.
* Still air, no battery limit (the power governor still applies), 60 s.
* Fly anywhere: only the horizontal distance between the start and the end
  point counts (circling gains nothing).
* The flight must end airborne (no crash) with the final altitude within
  ``ALTITUDE_TOLERANCE`` = 3 m of the start altitude; otherwise the score is
  0. Together with the energy balance below this makes gliding down "for
  free" worthless: lost height is charged as energy.
* Task dict: ``{"name": "efficiency", "duration": 60, "altitude_tolerance": 3}``.
  ``obs.target`` is None.

Score
-----
The inverse cost of transport, a dimensionless "effective lift-to-drag
ratio":

    score = m g d / E_eff,
    E_eff = E_flap + m g (z_start - z_end) + 1/2 m (|v_start|^2 - |v_end|^2)

with d the horizontal distance (m), E_flap the aerodynamic energy used by
the wings (J, as counted by the simulation) and the last two terms the
potential and kinetic energy the flight took out of the aircraft (negative
if it gained them). A glider sliding down at constant speed scores exactly
its glide ratio (were it allowed to lose the height), a powered aircraft its
L/(D + P_losses/V). Higher is better. If E_eff <= 0 (impossible in still air,
except for rounding) the score is 0 and the details say so.

Typical values: hover-type flappers 0.2-0.5 (flapping in place is expensive),
birds 1-4.
"""

from __future__ import annotations

import numpy as np

from .common import ChallengeResult, Episode, Timer, fly_episode, rnd

NAME = "efficiency"
TITLE = "Efficiency"
QUESTION = "Which model carries its weight the furthest per joule?"
UNIT = "mgd/E"
HIGHER_IS_BETTER = True

DURATION = 60.0
ALTITUDE_TOLERANCE = 3.0
GRAVITY = 9.81


def make_task(spec) -> dict:
    return {"name": NAME, "duration": DURATION, "altitude_tolerance": ALTITUDE_TOLERANCE}


def episode(spec, duration: float = DURATION, seed: int = 0) -> Episode:
    """The efficiency episode: still air, no battery limit, no course."""
    task = make_task(spec)
    task["duration"] = duration
    return Episode(task=task, duration=duration, seed=seed)


def score_flight(mass: float, energy_used: float, start_pos, end_pos, start_vel, end_vel,
                 crashed: bool, tolerance: float = ALTITUDE_TOLERANCE) -> tuple[float, dict]:
    """Score and details of a flight (see module docstring)."""
    start_pos, end_pos = np.asarray(start_pos, float), np.asarray(end_pos, float)
    distance = float(np.hypot(*(end_pos[:2] - start_pos[:2])))
    dz = float(end_pos[2] - start_pos[2])
    potential = mass * GRAVITY * (start_pos[2] - end_pos[2])
    kinetic = 0.5 * mass * (float(np.dot(start_vel, start_vel)) - float(np.dot(end_vel, end_vel)))
    e_eff = energy_used + potential + kinetic
    details = {
        "crashed": bool(crashed),
        "distance_m": rnd(distance),
        "altitude_change_m": rnd(dz),
        "energy_used_J": rnd(energy_used),
        "energy_effective_J": rnd(e_eff),
        "mean_speed": None,
        "reason": "ok",
    }
    if crashed:
        details["reason"] = "crashed"
        return 0.0, details
    if abs(dz) > tolerance:
        details["reason"] = f"ended {dz:+.1f} m from the start altitude (limit {tolerance:g} m)"
        return 0.0, details
    if e_eff <= 0.0:
        details["reason"] = "non-positive energy balance"
        return 0.0, details
    return mass * GRAVITY * distance / e_eff, details


def run(entry, duration: float = DURATION, seed: int = 0) -> ChallengeResult:
    """Fly 60 s in still air and score (see module docstring)."""
    spec = entry.spec
    ep = episode(spec, duration, seed)
    with Timer() as timer:
        flight = fly_episode(entry, ep, record=True)
    log = flight.log
    start_vel = _launch_velocity(entry, ep)
    end_vel = log.vel[-1] if len(log.t) else start_vel
    score, details = score_flight(spec.mass, flight.energy_used, flight.track[0],
                                  flight.track[-1], start_vel, end_vel, flight.crashed)
    details["t_end"] = rnd(flight.t, 3)
    details["mean_speed"] = rnd(details["distance_m"] / max(flight.t, 1e-9))
    details["mean_power_W_per_kg"] = rnd(flight.energy_used / max(flight.t, 1e-9) / spec.mass)
    return ChallengeResult(name=NAME, score=score, unit=UNIT, details=details,
                           tracks=[("flight", flight.track)], drawing={},
                           runtime_s=timer.seconds)


def _launch_velocity(entry, ep) -> np.ndarray:
    """World velocity right after reset (the launch speed and pitch)."""
    from ..sim import Simulation
    sim = Simulation(entry.spec)
    sim.reset()
    return sim.vel.copy()


def summary(details: dict) -> str:
    if details.get("reason", "ok") != "ok":
        return f"0: {details['reason']}"
    return (f"{details['distance_m']:.0f} m at {details['mean_speed']:.1f} m/s, "
            f"{details['energy_used_J']:.0f} J ({details['mean_power_W_per_kg']:.0f} W/kg), "
            f"altitude {details['altitude_change_m']:+.1f} m")
