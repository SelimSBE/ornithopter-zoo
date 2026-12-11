"""Free-flight autopilot of the crow-hardware candidate model.

It only uses what the hardware has: one flap rate (the motor), a fixed
35 deg stroke and passive 20 deg feathering, the two wing-incidence servos
(collective = ``feather_bias``, differential = ``feather_bias_diff``, the
aileron), the elevator, the rudder and the tail fan. No stroke offset, no
differential stroke, no fold.

Layers (a reduced version of models/crow/controller.py):

* Total-energy control. The flap rate answers for the total-energy error
  (climb-rate error / V + speed error / (tau g)); the pitch attitude answers
  for the balance between the two (``W_HEIGHT`` sets the priority: 0 =
  speed first, as in a launch; 2 = height only, as at full throttle). Both
  start from the trim tables (flap rate, body pitch, elevator, wing
  incidence vs airspeed) measured in the wind tunnel with
  tools/crow_hw_flight/trim.py and passed in ``task["trim"]``.
* The flap rate is limited to ``task["f_cap"]`` (5.6 Hz firmware cap, or the
  7.5 Hz full-throttle burst); the integrators stop winding up at the limit.
* Inner pitch loop: attitude error and pitch rate -> elevator, plus the
  trimmed elevator and a slow integrator.
* Lateral: heading error -> bank; bank error -> aileron; sideslip and yaw
  rate -> rudder (no differential stroke on the hardware).

Signs as in ornizoo.controller.Command: elevator > 0 nose up;
feather_bias_diff > 0 roll right; euler pitch > 0 nose up, omega[1] > 0 nose
DOWN.

Task keys: ``mode`` ("cruise" default, "launch", "fullspeed", "thrust" =
fixed flap rate, no autopilot), ``v_cmd`` (m/s), ``z_cmd`` (m, default the
start height), ``f_cap`` (Hz), ``climb`` (m/s, launch: climb rate wanted
once flying), ``trim`` (dict of lists V, freq, pitch_deg, elevator_deg,
bias_deg).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ornizoo.controller import BaseController, Command, Observation, PID

G = 9.81
DEG = math.pi / 180.0

# Default trim (quasi-steady model, ideal feathering, 0.75 kg, tail fan 0.6,
# wing incidence chosen for the least power at each speed; trim.py).
DEFAULT_TRIM = {
    "V": [6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
    "freq": [5.5, 5.0, 5.0, 5.3, 5.9, 6.6],
    "pitch_deg": [16.0, 12.0, 9.0, 6.0, 4.0, 3.0],
    "elevator_deg": [10.0, 10.0, 10.0, 8.0, 6.0, 5.0],
    "bias_deg": [-10.0, -10.0, -10.0, -10.0, -10.0, -10.0],
}


class BeatAverage:
    """Running mean over the last wingbeat (removes the flapping ripple)."""

    def __init__(self, rate: float, window_max: float = 0.5):
        self.rate = rate
        self.size = int(rate * window_max) + 1
        self.buf: list[np.ndarray] = []

    def __call__(self, value, freq: float) -> np.ndarray:
        self.buf.append(np.asarray(value, dtype=float))
        if len(self.buf) > self.size:
            self.buf.pop(0)
        n = int(round(self.rate / freq)) if freq > 2.0 else int(0.2 * self.rate)
        n = max(1, min(n, len(self.buf)))
        return sum(self.buf[-n:]) / n


class Controller(BaseController):
    ATT_KP, ATT_KI, PITCH_KD = 1.2, 0.8, 0.08
    ROLL_KP, ROLL_KD, ROLL_KI = 0.8, 0.06, 0.5
    BETA_GAIN, YAW_KD, ARI = 1.0, 0.15, 1.7
    HEIGHT_KP, VZ_MAX = 0.6, 2.0
    TAU_V = 2.0                  # s, speed error -> acceleration demand
    FREQ_PER_GAMMA = 6.0         # Hz per rad of flight-path angle (feed-forward)
    ALPHA_MAX = 14 * DEG         # body angle-of-attack limit (pitch above the flight path)

    def __init__(self, spec, task: dict[str, Any] | None = None):
        super().__init__(spec, task)
        t = self.task
        self.mode = t.get("mode", "cruise")
        self.v_cmd = float(t.get("v_cmd", spec.cruise_speed))
        self.f_cap = float(t.get("f_cap", 5.6))
        self.f_fixed = float(t.get("freq", self.f_cap))
        self.climb = float(t.get("climb", 1.0))
        self.z_cmd = t.get("z_cmd")
        self.w_height = float(t.get("w_height", {"launch": 0.3, "fullspeed": 2.0}.get(self.mode, 1.0)))
        trim = t.get("trim") or DEFAULT_TRIM
        self.tV = np.asarray(trim["V"], float)
        self.t_freq = np.asarray(trim["freq"], float)
        self.t_pitch = np.asarray(trim["pitch_deg"], float) * DEG
        self.t_elev = np.asarray(trim["elevator_deg"], float) * DEG
        self.t_bias = np.asarray(trim["bias_deg"], float) * DEG
        self.avg = BeatAverage(spec.control_rate)
        self.freq_now = spec.defaults.freq
        self.thrust_pi = PID(kp=4.0, ki=2.0, i_limit=1.0)
        self.balance_pi = PID(kp=1.0, ki=0.4, i_limit=0.25)
        self.speed_pi = PID(kp=0.08, ki=0.025, i_limit=12.0)   # launch: rad per m/s
        self.att_i = 0.0
        self.roll_pid = PID(kp=0.0, ki=self.ROLL_KI, i_limit=0.4)
        self.aileron_max = math.radians(spec.limits.feather_bias_diff_max_deg)
        self.rudder_max = math.radians(spec.tail.rudder_max_deg)
        self.start = None
        self.prev_v = None

    def tab(self, table, v):
        return float(np.interp(v, self.tV, table))

    def act(self, obs: Observation) -> Command:
        if self.start is None:
            self.start = obs.pos.copy()
            if self.z_cmd is None:
                self.z_cmd = float(obs.pos[2])
        air = obs.airspeed
        alpha = math.atan2(-air[2], air[0])
        m = self.avg([float(np.linalg.norm(air)), obs.vel[2], alpha, obs.euler[1]],
                     self.freq_now)
        v, vz = max(m[0], 3.0), m[1]

        if self.mode == "thrust":
            # Fixed flap rate and trimmed surfaces: no autopilot (ground run).
            self.freq_now = self.f_fixed
            return Command(freq=self.f_fixed, stroke_amp=35 * DEG, feather_amp=20 * DEG,
                           feather_bias=self.tab(self.t_bias, 6.0),
                           elevator=self.tab(self.t_elev, 6.0) + 0.08 * obs.omega[1],
                           tail_fan=1.4, fold=0.0, fold_stroke=0.0)

        # --- guidance: wanted climb rate --------------------------------------
        if self.mode == "launch":
            # Ask for the climb rate self.climb once near the climb speed
            # (blended in over the last 1.5 m/s); until then hold height,
            # the balance loop giving speed priority.
            vz_cmd = self.climb * float(np.clip((v - (self.v_cmd - 2.0)) / 1.5, 0.0, 1.0))
        else:
            vz_cmd = float(np.clip(self.HEIGHT_KP * (self.z_cmd - obs.pos[2]),
                                   -self.VZ_MAX, self.VZ_MAX))
        ev = self.v_cmd - v
        ez = vz_cmd - vz
        gamma_cmd = math.asin(float(np.clip(vz_cmd / v, -0.4, 0.4)))

        # --- total energy -> flap rate --------------------------------------------
        thrust_err = ez / v + ev / (self.TAU_V * G)
        f_ff = self.tab(self.t_freq, min(self.v_cmd, self.tV[-1])) + self.FREQ_PER_GAMMA * gamma_cmd
        saturated_hi = self.freq_now >= self.f_cap - 1e-6
        saturated_lo = self.freq_now <= 0.5
        if (saturated_hi and thrust_err > 0) or (saturated_lo and thrust_err < 0):
            pi = self.thrust_pi.kp * thrust_err + self.thrust_pi.integral * self.thrust_pi.ki
        else:
            pi = self.thrust_pi(thrust_err, self.dt)
        freq = float(np.clip(f_ff + pi, 0.5, self.f_cap))
        if self.mode == "fullspeed":
            freq = self.f_cap
        self.freq_now = freq

        # --- energy balance -> pitch attitude ----------------------------------
        if self.mode == "launch":
            # Full throttle; the pitch attitude holds the climb speed (too slow:
            # nose down to accelerate; faster: nose up and climb).
            freq = self.f_cap
            self.freq_now = freq
            pitch_cmd = self.tab(self.t_pitch, v) + self.speed_pi(-ev, self.dt)
        else:
            wh = self.w_height
            balance_err = wh * ez / v - (2.0 - wh) * ev / (self.TAU_V * G)
            pitch_cmd = (self.tab(self.t_pitch, v) + gamma_cmd
                         + self.balance_pi(balance_err, self.dt))
        if v < 6.0:                                     # stall protection
            pitch_cmd -= 0.08 * (6.0 - v)
        # angle-of-attack protection: never ask for more than ALPHA_MAX above
        # the current (wingbeat-averaged) flight path; a bird that cannot hold
        # height then descends at flying speed instead of stalling
        gamma_now = math.asin(float(np.clip(vz / v, -0.9, 0.9)))
        pitch_cmd = min(pitch_cmd, gamma_now + self.ALPHA_MAX)
        pitch_cmd = float(np.clip(pitch_cmd, -20 * DEG, 30 * DEG))

        # --- inner pitch loop -> elevator -----------------------------------------
        err = pitch_cmd - obs.euler[1]
        self.att_i = float(np.clip(self.att_i + self.ATT_KI * err * self.dt, -0.2, 0.2))
        elevator = (self.tab(self.t_elev, v) + self.ATT_KP * err + self.att_i
                    + self.PITCH_KD * obs.omega[1])

        # --- lateral: hold the start heading --------------------------------------
        course_err = -math.atan2(obs.vel[1], max(obs.vel[0], 0.1)) - 0.05 * obs.pos[1]
        bank_cmd = float(np.clip(-math.atan(v * 0.8 * course_err / G), -0.5, 0.5))
        aileron = (self.ROLL_KP * (bank_cmd - obs.euler[0]) - self.ROLL_KD * obs.omega[0]
                   + self.roll_pid(bank_cmd - obs.euler[0], self.dt))
        aileron = float(np.clip(aileron, -self.aileron_max, self.aileron_max))
        beta = air[1] / v
        turn_rate = -G * math.sin(obs.euler[0]) / v
        yaw = self.BETA_GAIN * beta - self.YAW_KD * (obs.omega[2] - turn_rate) - self.ARI * aileron
        rudder = float(np.clip(yaw, -self.rudder_max, self.rudder_max))

        return Command(freq=freq, stroke_amp=35 * DEG, feather_amp=20 * DEG,
                       feather_bias=self.tab(self.t_bias, v), feather_bias_diff=aileron,
                       elevator=elevator, rudder=rudder, tail_fan=0.6, fold=0.0,
                       fold_stroke=0.0)
