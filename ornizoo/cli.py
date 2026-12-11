"""Command-line interface: ``ornizoo <command> ...``.

Each subcommand is a pair of functions: ``add_<name>(subparsers)`` declares
its arguments and registers its handler with ``set_defaults(func=...)``. To
add a command, write such a pair and append the ``add_`` function to
``SUBCOMMANDS``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .challenges import FLYING, make_episode
from .challenges.common import START_POS, EpisodeRunner, fly
from .loader import load_model
from .sim import auto_slowmo
from .unsteady import AERO_MODELS, set_default_aero_model


def _print_spec_summary(spec) -> None:
    print(f"model {spec.name}: mass {spec.mass * 1000:.1f} g, {len(spec.wings)} wing pair(s), "
          f"wingspan {spec.wingspan * 100:.1f} cm, wing area {spec.wing_area * 1e4:.1f} cm^2, "
          f"wing loading {spec.wing_loading:.2f} kg/m^2")
    print(f"  default freq {spec.defaults.freq:g} Hz (max {spec.limits.f_max:g}), control "
          f"{spec.control_rate:g} Hz, physics dt {spec.physics_dt * 1000:.3f} ms, "
          f"power limit {spec.power_limit:.2f} W")


# --- fly / view: free flight or a real challenge episode ---------------------------

def _add_episode_args(p) -> None:
    p.add_argument("model", help="model folder, e.g. models/hummingbird")
    p.add_argument("--challenge", default="free", choices=["free", *FLYING],
                   help="fly a real challenge episode (its task dict, targets, wind and "
                        "battery; gust uses seed 1) instead of free flight (default: free: "
                        "empty task dict, no target, still air)")
    p.add_argument("--altitude", type=float, default=None,
                   help=f"start altitude for free flight (m, default {START_POS[2]:g} like "
                        "the challenges)")
    add_aero_arg(p)


def add_aero_arg(p) -> None:
    """``--aero``: which aerodynamic model the simulation uses."""
    p.add_argument("--aero", default="quasi_steady", choices=list(AERO_MODELS),
                   help="aerodynamic model: quasi_steady (default; the official scores) or "
                        "unsteady (rotational lift, added mass, wing inertia, Wagner lag, "
                        "measured polars; see docs/physics.md)")


def _start_pos(args) -> tuple:
    if args.altitude is not None and args.challenge != "free":
        raise SystemExit("--altitude only applies to free flight: challenges start at "
                         f"{START_POS}")
    altitude = START_POS[2] if args.altitude is None else args.altitude
    return (START_POS[0], START_POS[1], altitude)


def add_fly(subparsers) -> None:
    p = subparsers.add_parser("fly", help="fly a model with its controller and print a summary")
    _add_episode_args(p)
    p.add_argument("--seconds", type=float, default=5.0,
                   help="simulated duration (default 5; a challenge may end earlier)")
    p.add_argument("--every", type=float, default=0.5, help="print interval (s)")
    p.set_defaults(func=cmd_fly)


def cmd_fly(args) -> None:
    set_default_aero_model(args.aero)
    pos = _start_pos(args)
    entry = load_model(args.model)
    spec = entry.spec
    _print_spec_summary(spec)
    episode = make_episode(spec, args.challenge)
    print(f"flying {'free flight' if args.challenge == 'free' else args.challenge + ' episode'} "
          f"from {pos} for up to {args.seconds:g} s")
    flight = fly(entry, episode.task, args.seconds, episode.course, wind=episode.wind,
                 battery_J=episode.battery_J, seed=episode.seed, pos=pos, record=True)
    log = flight.log
    print(f"{'t':>6} {'x':>8} {'y':>8} {'z':>8} {'speed':>7} {'roll':>7} {'pitch':>7} "
          f"{'yaw':>7} {'power':>8}")
    stride = max(1, round(args.every * spec.control_rate))
    for i in sorted(set(range(0, len(log), stride)) | {len(log) - 1}):
        x, y, z = log.pos[i]
        roll, pitch, yaw = np.degrees(log.euler[i])
        print(f"{log.t[i]:6.2f} {x:8.2f} {y:8.2f} {z:8.2f} {np.linalg.norm(log.vel[i]):7.2f} "
              f"{roll:7.1f} {pitch:7.1f} {yaw:7.1f} {log.power[i]:8.3f}")
    status = "CRASHED" if flight.crashed else ("ended by the challenge" if flight.stopped else "ok")
    mean_power = flight.energy_used / flight.t if flight.t > 0 else 0.0
    print(f"{status}: t = {flight.t:.2f} s, distance from start "
          f"{np.linalg.norm(flight.track[-1] - flight.track[0]):.2f} m, energy "
          f"{flight.energy_used:.2f} J, mean power {mean_power:.3f} W "
          f"({mean_power / spec.mass:.1f} W/kg)")


def add_view(subparsers) -> None:
    p = subparsers.add_parser("view", help="watch a model fly in the MuJoCo viewer")
    _add_episode_args(p)
    p.add_argument("--slowmo", type=float, default=None,
                   help="slow-motion factor (default: automatic, so wingbeats are visible)")
    p.add_argument("--seconds", type=float, default=None,
                   help="close after this much simulated time (default: run until closed)")
    p.add_argument("--debug-colors", action="store_true",
                   help="draw the wings flat blue (left) and red (right) instead of the model's look")
    p.set_defaults(func=cmd_view)


def cmd_view(args) -> None:
    import mujoco.viewer  # imported lazily: needs a display

    set_default_aero_model(args.aero)
    pos = _start_pos(args)
    entry = load_model(args.model)
    spec = entry.spec
    slowmo = args.slowmo if args.slowmo is not None else auto_slowmo(spec, fps=60.0)
    print(f"viewing {spec.name} ({args.challenge}) at 1/{slowmo:g} speed; close the window "
          "to quit")

    # A fresh Episode for every (re)start: courses (gates, pace target) keep state.
    runner = EpisodeRunner(entry, make_episode(spec, args.challenge), pos=pos)
    sim = runner.sim
    if args.debug_colors:
        from .visuals import debug_colors
        debug_colors(sim.model)
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        sim.configure_camera(viewer.cam)
        wall_start, sim_start = time.perf_counter(), sim.t
        while viewer.is_running():
            if args.seconds is not None and sim.t >= args.seconds:
                break
            ended = runner.step() or sim.t >= runner.duration
            sim.update_visuals()
            viewer.sync()
            if ended:
                reason = ("crashed" if sim.crashed else
                          "the challenge ended the episode" if runner.stopped else "time is up")
                print(f"{reason} at t = {sim.t:.2f} s, restarting")
                time.sleep(1.0)
                runner.restart(make_episode(spec, args.challenge), pos=pos)
                wall_start, sim_start = time.perf_counter(), sim.t
                continue
            # Keep simulated time in step with (slowed) wall-clock time.
            ahead = (sim.t - sim_start) * slowmo - (time.perf_counter() - wall_start)
            if ahead > 0:
                time.sleep(ahead)


# --- entry point --------------------------------------------------------------------

# Challenge commands live next to the code they drive.
from .leaderboard import add_leaderboard, add_run  # noqa: E402
from .lint import add_check  # noqa: E402
from .website import add_site  # noqa: E402

SUBCOMMANDS = [add_fly, add_view, add_run, add_leaderboard, add_check, add_site]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ornizoo", description="ornithopter-zoo command line")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in SUBCOMMANDS:
        add(subparsers)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
