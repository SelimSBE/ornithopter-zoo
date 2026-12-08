"""Template controller: open-loop flapping with the model's default command.

Copy this file next to your model.yaml and replace ``act`` with real control.
The engine calls ``act`` at ``spec.control_rate`` Hz with an ``Observation``
(position, velocity, attitude, airspeed, wind, target...) and applies the
returned ``Command`` until the next call. Any field left as None takes the
value from the ``defaults:`` section of model.yaml. Angles are in radians.

See ``ornizoo.controller.Command`` for what each field does to the wings and
for a measured table of which sign of each field produces which force/torque.

Challenges (rules in ``ornizoo/challenges/<name>.py``): every episode starts
at (0, 0, 20) m heading +x with your ``launch`` speed/pitch, and
``self.task.get("name")`` tells you which one you fly. In free flight
(``ornizoo fly`` / ``ornizoo view`` without ``--challenge``) the task dict is
empty, so ``.get("name")`` is None and ``obs.target`` is None; use
``--challenge <name>`` to replay a real challenge episode:

* ``"gust"``    -- follow ``obs.target`` (moves at your ``cruise_speed`` along
  +x, ``obs.extra["target_vel"]``) through ramping turbulence.
* ``"soaring"`` -- small battery, rising air along ``self.task["ridge"]``;
  ``obs.target`` is None. Once the battery is empty the wingbeat stops and
  every command that moves the wings (stroke amplitude/offset/plane and
  their differentials, fold_stroke) stays frozen where it is, and a hand
  fold only creeps: set the wings up for gliding BEFORE the battery runs
  out. Feathering and the tail still work.
* ``"agility"`` -- fly through ``obs.target`` (active slalom gate);
  ``obs.extra`` has ``gate_index``, ``next_target`` and ``gate_radius``.
* ``"efficiency"`` -- 60 s in still air; score m g d / E (horizontal
  distance per joule, lost height and speed charged as energy); end within
  3 m of the start altitude. ``obs.target`` is None.

Run ``ornizoo check models/<name>`` before submitting: controllers may only
import ``math``, ``numpy``, ``dataclasses``, ``typing``, ``ornizoo`` and
``__future__``, and must not touch files, processes or the network.
"""

from ornizoo.controller import BaseController, Command, Observation


class Controller(BaseController):
    """Flaps with the default wingbeat and never reacts to anything.

    ``self.spec`` (the ModelSpec), ``self.task`` (dict from the challenge) and
    ``self.dt`` (control period, s) are set by ``BaseController.__init__``.
    """

    def act(self, obs: Observation) -> Command:
        # Example of a closed-loop tweak (commented out): flap faster when
        # below the target altitude.
        #
        # if obs.target is not None:
        #     dz = obs.target[2] - obs.pos[2]
        #     return Command(freq=self.spec.defaults.freq + 2.0 * dz)
        return Command()
