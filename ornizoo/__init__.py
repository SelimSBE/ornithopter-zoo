"""ornithopter-zoo: flapping-wing aircraft models simulated with MuJoCo.

Typical use::

    from ornizoo import load_model, Simulation
    entry = load_model("models/hummingbird")
    sim = Simulation(entry.spec)
    sim.reset(pos=(0, 0, 10))
    controller = entry.make_controller({})
    for _ in range(500):
        sim.step(controller.act(sim.observe()))
"""

from .controller import PID, BaseController, Command, Observation
from .loader import ModelEntry, load_model
from .sim import (EpisodeResult, FlightLog, Simulation, WindTunnelResult, render_gif,
                  run_episode, wind_tunnel)
from .spec import ModelSpec, SpecError
from .unsteady import AeroOptions, set_default_aero_model, use_aero_model

__version__ = "0.2.0"

__all__ = [
    "PID", "BaseController", "Command", "Observation", "ModelEntry", "load_model",
    "EpisodeResult", "FlightLog", "Simulation", "WindTunnelResult", "render_gif",
    "run_episode", "wind_tunnel", "ModelSpec", "SpecError",
    "AeroOptions", "set_default_aero_model", "use_aero_model",
]
