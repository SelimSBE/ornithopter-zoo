"""The controller-facing API: what a controller sees and what it may command.

Every model folder ``models/<name>/`` contains a ``controller.py`` that defines
``class Controller``. The simulator calls ``Controller.act(obs)`` at the
model's fixed control rate and applies the returned :class:`Command` until the
next call. Subclassing :class:`BaseController` is recommended but not required:
any class with the same ``__init__(spec, task)`` / ``act(obs)`` signature works.

Frames and units used everywhere in this API
--------------------------------------------
* World frame: z up, gravity along -z. Distances in metres, times in seconds.
* Body frame: x forward (nose), y left, z up, origin at the centre of mass.
* Angles are radians in Python (YAML files use degrees).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # imported for type hints only, avoids a circular import
    from .spec import ModelSpec


# Order of the command vector used internally by the engine. ``Command`` fields
# below must appear in exactly this order.
COMMAND_FIELDS = (
    "freq",
    "stroke_amp",
    "stroke_amp_diff",
    "stroke_offset",
    "stroke_offset_diff",
    "feather_amp",
    "feather_amp_diff",
    "feather_bias",
    "feather_bias_diff",
    "stroke_plane",
    "fore_aft_amp_diff",
    "elevator",
    "rudder",
    "fold",
    "fold_diff",
    "fold_stroke",
    "tail_fan",
)


class CommandIndex:
    """Index of each command field in the engine's internal command vector."""

    FREQ = 0
    STROKE_AMP = 1
    STROKE_AMP_DIFF = 2
    STROKE_OFFSET = 3
    STROKE_OFFSET_DIFF = 4
    FEATHER_AMP = 5
    FEATHER_AMP_DIFF = 6
    FEATHER_BIAS = 7
    FEATHER_BIAS_DIFF = 8
    STROKE_PLANE = 9
    FORE_AFT_AMP_DIFF = 10
    ELEVATOR = 11
    RUDDER = 12
    FOLD = 13
    FOLD_DIFF = 14
    FOLD_STROKE = 15
    TAIL_FAN = 16


@dataclass
class Command:
    """Wingbeat command. Every field left as ``None`` takes the model's default
    (``defaults:`` section of its model.yaml). Values outside the model's
    ``limits:`` are clipped, and all commands pass through a first-order
    low-pass filter (time constant ``actuator_tau``) so the wing motion stays
    smooth. Angles are in radians.

    How a command shapes each wing (side s = +1 left, -1 right; "_diff" fields
    are always *left minus right*, i.e. each wing gets +/- diff/2):

    * stroke angle   phi   = stroke_offset + s*stroke_offset_diff/2
                             + (stroke_amp + s*stroke_amp_diff/2 [+/- fore_aft_amp_diff/2])
                               * sin(phase)
    * feather angle  theta = feather_neutral (from model.yaml) + feather_bias
                             + s*feather_bias_diff/2
                             + (feather_amp + s*feather_amp_diff/2) * flip(cos(phase))
    * stroke plane   beta  = stroke_plane_deg (from model.yaml) + stroke_plane
    * ``fore_aft_amp_diff`` adds +diff/2 to the first (front) wing pair's
      amplitude and -diff/2 to the second pair's; ignored with one pair.
    * ``freq`` in Hz. ``elevator`` > 0 = trailing edge up (nose-up moment);
      ``rudder`` > 0 = trailing edge left (nose-left moment).
    * Spanwise, the feather angle of each strip is theta + twist(r) with the
      feather amplitude scaled by gain(r) (``twist_*_deg``,
      ``feather_*_gain`` in model.yaml; linear from root to tip).
    * Wings with a wrist (``wrist`` in model.yaml) only: the hand folds
      (sweeps back about the wrist) by
      ``fold + s*fold_diff/2 + fold_stroke*(1 + cos(phase))/2``, clipped to
      [0, fold_max_deg] and rate-limited to ``fold_rate_max_deg_s``;
      ``fold_stroke`` peaks at mid-upstroke. Ignored on wings without one.
    * ``tail_fan`` (no unit) multiplies the horizontal tail area, within
      [tail.fan_min, tail.fan_max] (default 1 = no fanning tail).

    Measured effect of each command (sign table)
    --------------------------------------------
    Change of the cycle-averaged body-frame force F and torque T (about the
    centre of mass) when one field is increased from the model defaults by
    +5 deg (freq: +2 Hz hover, +1 Hz bird; tail_fan +0.2). Forces are
    divided by the weight, torques by weight * wingspan; only the
    significant components are listed. Torque signs: T_x > 0 rolls the right
    wing DOWN (positive roll), T_y > 0 pitches the nose DOWN (negative
    pitch!), T_z > 0 yaws the nose LEFT (positive yaw). Measured with
    ``ornizoo.sim.wind_tunnel`` (induced flow on) on the test models of
    ``tests/test_core.py`` (hover type: 19 g, one wing pair with a horizontal
    stroke plane, hinges 2 cm above the CoM, 30 Hz, still air; bird type:
    400 g, wings beating up/down, hinges 2 cm ahead of the CoM, 5 Hz at
    12 m/s, with tail and fin); the fold rows use the same models with a
    wrist at 45 % of the span, around a 20 deg fold (bird: 1 m/s sink, tail
    fan 0.6-1.8). The asserted signs are checked by ``test_sign_table``.

    ==================  =================================  =====================================
    field               hover type (still air)             bird type (12 m/s forward flight)
    ==================  =================================  =====================================
    freq                Fz +0.11                           Fx +0.027 (thrust)
    stroke_amp          Fz +0.15                           Fx +0.019, Fz -0.005
    stroke_amp_diff     Tx +0.023 (roll right)             Tz -0.003 (yaw right)
    stroke_offset       Ty -0.021 (nose up), Fx +0.002     Fz -0.001 (weak)
    stroke_offset_diff  (weak)                             Fy -0.016 (side force to the right)
    feather_amp         Fz +0.071 (*)                      Fx -0.053 (*)
    feather_amp_diff    Tx +0.013                          Tz +0.003, Fx -0.004
    feather_bias        Fx -0.10 (backwards), Ty -0.013    Fz +0.36, Fx -0.091, Ty -0.011
    feather_bias_diff   Tz +0.031 (yaw left)               Tx +0.059 (roll right), Tz +0.008
    stroke_plane        Fx -0.069, Ty -0.009               Fz +0.33, Fx -0.078, Ty -0.010
    fore_aft_amp_diff   Ty -0.014 (nose up; 2 pairs)       (weak)
    elevator            (no tail)                          Ty -0.019 (nose up), Fz -0.084
    rudder              (no tail)                          Tz +0.006 (nose left), Fy -0.028
    fold                Fz -0.043 (less lift)              Fz -0.022, Ty +0.003 (nose down)
    fold_diff           Tx -0.009 (roll left), Fy +0.009   Tx -0.004 (roll left)
    fold_stroke         Fz -0.021, Fx +0.010               Fz -0.003, Fx +0.001
    tail_fan            (no tail)                          Fz +0.016, Ty +0.004 (at 1 m/s sink)
    ==================  =================================  =====================================

    (*) feather_amp sets the mid-stroke angle of attack (hover) or the wing
    twist (bird); its effect depends on the operating point (e.g. thrust
    peaks at some twist), so test it on your own model.
    Several pitch torques above come from a force acting at the wing hinge,
    which is offset from the CoM: e.g. on the hover type, feather_bias tilts
    the mean force backwards, and that force acts 2 cm above the CoM.
    fold_diff > 0 folds the LEFT hand more: the left wing loses lift and
    drops (roll left). The tail fan scales the tail's force, whatever its
    sign: its effect follows the tail's angle of attack.
    Use ``wind_tunnel(spec, Command(...), airspeed=...)`` to build the same
    table for your own model.
    """

    freq: float | None = None
    stroke_amp: float | None = None
    stroke_amp_diff: float | None = None
    stroke_offset: float | None = None
    stroke_offset_diff: float | None = None
    feather_amp: float | None = None
    feather_amp_diff: float | None = None
    feather_bias: float | None = None
    feather_bias_diff: float | None = None
    stroke_plane: float | None = None
    fore_aft_amp_diff: float | None = None
    elevator: float | None = None
    rudder: float | None = None
    fold: float | None = None
    fold_diff: float | None = None
    fold_stroke: float | None = None
    tail_fan: float | None = None

    def to_array(self, defaults: Command) -> np.ndarray:
        """Command vector (``COMMAND_FIELDS`` order), ``None`` -> default."""
        values = []
        for name in COMMAND_FIELDS:
            value = getattr(self, name)
            values.append(getattr(defaults, name) if value is None else value)
        return np.array(values, dtype=float)


@dataclass
class Observation:
    """Everything a controller is allowed to know, at time ``t``.

    Attributes:
        t: simulation time (s).
        pos: position of the centre of mass, world frame (m).
        vel: velocity of the centre of mass, world frame (m/s).
        R: 3x3 rotation matrix, body -> world (columns are the body axes
            expressed in the world frame).
        quat: orientation quaternion (w, x, y, z), body -> world.
        omega: angular velocity in the BODY frame (rad/s): omega[0] > 0 rolls
            right wing down, omega[1] > 0 pitches nose DOWN, omega[2] > 0 yaws
            nose left.
        euler: (roll, pitch, yaw) in rad, computed from R as
            roll  = atan2(R[2,1], R[2,2])  > 0 = right wing down,
            pitch = asin(R[2,0])           > 0 = nose UP,
            yaw   = atan2(R[1,0], R[0,0])  > 0 = nose turned left from world +x.
            Equivalently R = Rz(yaw) @ Ry(-pitch) @ Rx(roll).
        airspeed: velocity of the body relative to the local air, in the body
            frame: R.T @ (vel - wind). Flying forward in still air gives
            airspeed[0] > 0.
        wind: local wind at the centre of mass, world frame (m/s).
        target: 3-vector set by the challenge (e.g. a waypoint), or None.
        battery_frac: remaining battery fraction (1.0 if unlimited).
        phase: wingbeat phase in [0, 2*pi). The stroke angle is at its centre
            and increasing at phase 0, maximal at pi/2.
        extra: free-form dict supplied by the challenge.
    """

    t: float
    pos: np.ndarray
    vel: np.ndarray
    R: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    euler: np.ndarray
    airspeed: np.ndarray
    wind: np.ndarray
    target: np.ndarray | None = None
    battery_frac: float = 1.0
    phase: float = 0.0
    extra: dict = field(default_factory=dict)


class BaseController:
    """Base class for model controllers.

    Subclasses implement :meth:`act`. The constructor receives the model's
    :class:`~ornizoo.spec.ModelSpec` and the challenge's task dict (e.g.
    ``{"name": "gust", ...}``; may be empty). A controller instance is used for
    exactly one episode, so it may keep internal state (integrators, timers).
    """

    def __init__(self, spec: ModelSpec, task: dict[str, Any] | None = None):
        self.spec = spec
        self.task = dict(task or {})
        # Time between two act() calls, handy for PID loops.
        self.dt = 1.0 / spec.control_rate

    def act(self, obs: Observation) -> Command:
        """Return the command to apply until the next control step."""
        raise NotImplementedError("Controllers must implement act(obs)")


class PID:
    """Minimal PID controller with optional integral and output clamping.

    Example::

        alt_pid = PID(kp=2.0, ki=0.5, kd=0.3, out_limit=5.0)
        u = alt_pid(target_z - obs.pos[2], dt, d_error=-obs.vel[2])

    Passing ``d_error`` (the measured rate of change of the error) avoids the
    derivative kick of differentiating a jumping setpoint.
    """

    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 out_limit: float | None = None, i_limit: float | None = None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self.i_limit = i_limit
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self._prev_error: float | None = None

    def __call__(self, error: float, dt: float, d_error: float | None = None) -> float:
        if d_error is None:
            d_error = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        self.integral += error * dt
        if self.i_limit is not None:
            self.integral = float(np.clip(self.integral, -self.i_limit, self.i_limit))
        out = self.kp * error + self.ki * self.integral + self.kd * d_error
        if self.out_limit is not None:
            out = float(np.clip(out, -self.out_limit, self.out_limit))
        return out
