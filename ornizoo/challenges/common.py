"""Shared machinery for the challenges: the episode loop and the result type.

Every challenge flies the model the same way (see :func:`fly`):

* start at ``START_POS = (0, 0, 20)`` m, heading +x, with the model's own
  ``spec.launch`` speed and pitch;
* the controller is called at ``spec.control_rate`` Hz; before each call the
  challenge's *course* object supplies ``obs.target`` and ``obs.extra``, and
  after each control step it may end the episode;
* the episode ends early on a crash (ground contact or a numerical blow-up).

A controller that raises, or returns a non-finite command, aborts the
episode with :class:`ControllerError`; the CLI and the leaderboard turn that
into a score of 0 with an "error" note.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..controller import Command
from ..sim import Simulation

START_POS = (0.0, 0.0, 20.0)


class ControllerError(RuntimeError):
    """The model's controller raised or produced a non-finite command."""


class Course(Protocol):
    """What a challenge plugs into :func:`fly`."""

    def observe_args(self, t: float) -> tuple[Any, dict]:
        """``(target or None, extra dict)`` for the observation at time ``t``."""

    def update(self, t: float, prev_pos: np.ndarray, pos: np.ndarray) -> bool:
        """Called after every control step; return True to end the episode."""


class FreeCourse:
    """No target, no extra information, never stops the episode."""

    def observe_args(self, t):
        return None, {}

    def update(self, t, prev_pos, pos):
        return False


@dataclass
class Episode:
    """Everything that defines one challenge episode except the model: what
    ``fly`` needs, and what ``ornizoo fly/view --challenge`` and
    ``render_gif(challenge=...)`` use to replay a real challenge flight.
    Courses keep state, so build a fresh Episode for every flight."""

    task: dict
    duration: float             # s
    course: Any = None          # a Course; None = FreeCourse
    wind: Any = None            # wind(pos, t) callable or None
    battery_J: float | None = None
    seed: int = 0


@dataclass
class Flight:
    """Outcome of one episode."""

    t: float                    # simulated time at the end (s)
    crashed: bool
    stopped: bool               # the course ended the episode
    energy_used: float          # J
    times: np.ndarray           # (N+1,) control-step times, from 0
    track: np.ndarray           # (N+1, 3) centre-of-mass positions
    log: Any = None             # FlightLog when fly(..., record=True)


class EpisodeRunner:
    """One episode, one control step at a time (used by :func:`fly`, the
    viewer and ``render_gif``). ``step()`` returns True when the episode is
    over: crash, or the course ended it."""

    def __init__(self, entry, episode: Episode, *, pos=START_POS, record: bool = False):
        self.entry = entry
        self.spec = entry.spec
        self.sim = Simulation(self.spec, record=record)
        self.restart(episode, pos=pos)

    def restart(self, episode: Episode, *, pos=START_POS) -> None:
        """Start ``episode`` in the same Simulation object (the viewer keeps
        showing the same MuJoCo model and data)."""
        sim = self.sim
        sim.wind, sim.battery_J = episode.wind, episode.battery_J
        sim.rng = np.random.default_rng(episode.seed)
        sim.reset(pos=pos)
        self.course = episode.course or FreeCourse()
        self.duration = episode.duration
        self.stopped = False
        try:
            self.controller = self.entry.make_controller(episode.task)
        except Exception as err:  # noqa: BLE001 - any failure of model code
            raise ControllerError(f"Controller() raised {type(err).__name__}: {err}") from err

    def step(self) -> bool:
        sim, spec = self.sim, self.spec
        target, extra = self.course.observe_args(sim.t)
        obs = sim.observe(target, extra)
        try:
            command = self.controller.act(obs)
        except Exception as err:  # noqa: BLE001
            raise ControllerError(
                f"act() raised {type(err).__name__} at t = {sim.t:.3f} s: {err}") from err
        if command is not None and not isinstance(command, Command):
            raise ControllerError(f"act() returned {type(command).__name__}, not a Command")
        if command is not None and not np.all(np.isfinite(command.to_array(spec.defaults))):
            raise ControllerError(f"act() returned a non-finite command at t = {sim.t:.3f} s")
        prev = sim.pos
        sim.step(command)
        pos = sim.pos
        if sim.crashed or not np.all(np.isfinite(pos)):
            sim.crashed = True
            return True
        if self.course.update(sim.t, prev, pos):
            self.stopped = True
            return True
        return False


def fly(entry, task: dict, duration: float, course: Course | None = None, *,
        wind=None, battery_J: float | None = None, seed: int = 0,
        pos=START_POS, record: bool = False) -> Flight:
    """Fly one challenge episode with the model's controller (see module doc)."""
    episode = Episode(task=task, duration=duration, course=course, wind=wind,
                      battery_J=battery_J, seed=seed)
    runner = EpisodeRunner(entry, episode, pos=pos, record=record)
    sim = runner.sim
    times, track = [0.0], [sim.pos]
    for _ in range(round(duration * entry.spec.control_rate)):
        ended = runner.step()
        times.append(sim.t)
        track.append(sim.pos)
        if ended:
            break
    return Flight(t=sim.t, crashed=sim.crashed, stopped=runner.stopped,
                  energy_used=sim.energy_used, times=np.array(times), track=np.array(track),
                  log=sim.log)


def fly_episode(entry, episode: Episode, *, pos=START_POS, record: bool = False) -> Flight:
    """:func:`fly` with the settings of an :class:`Episode`."""
    return fly(entry, episode.task, episode.duration, episode.course, wind=episode.wind,
               battery_J=episode.battery_J, seed=episode.seed, pos=pos, record=record)


@dataclass
class ChallengeResult:
    """Score of one model on one challenge.

    ``details`` holds JSON-ready values only (numbers rounded so results
    files diff cleanly). ``tracks`` and ``drawing`` are for ``--plot`` only and
    are not saved. ``runtime_s`` is wall-clock time, printed but not saved
    (results files must not depend on the machine).
    """

    name: str
    score: float
    unit: str
    details: dict = field(default_factory=dict)
    error: str | None = None
    tracks: list = field(default_factory=list)      # [(label, (N, 3) array)]
    drawing: dict = field(default_factory=dict)     # challenge-specific plot data
    runtime_s: float = 0.0

    def to_json(self) -> dict:
        out = {"score": rnd(self.score), "unit": self.unit, "details": self.details}
        if self.error:
            out["error"] = self.error
        return out


def rnd(x, digits: int = 4):
    """Round floats (recursively through lists/dicts) for stable JSON."""
    if isinstance(x, (bool, int)) or x is None:
        return x
    if isinstance(x, float) or isinstance(x, np.floating):
        x = float(x)
        return round(x, digits) if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: rnd(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, digits) for v in x]
    return x


def error_result(name: str, unit: str, err: Exception) -> ChallengeResult:
    """Score 0 with an error note (controller raised, NaN command, bad spec...)."""
    return ChallengeResult(name=name, score=0.0, unit=unit,
                           error=f"{type(err).__name__}: {err}" if not isinstance(
                               err, ControllerError) else str(err))


class Timer:
    """``with Timer() as tm: ...; tm.seconds``"""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False
