"""Swift controller: the crow's forward-flight controller (see
models/crow/controller.py for the layers) re-trimmed for the swift, plus
wing morphing:

* gliding faster than 11 m/s the hands sweep back (fold 0 -> 50 deg at
  15 m/s): wind tunnel, sink rate at 15 m/s 6.45 -> 4.86 m/s;
* the hands fold differentially to roll (fold_diff, together with the
  differential incidence aileron): a folded hand loses lift, so folding the
  right hand rolls right;
* the tail fans out when slow (1.8 x) and furls when fast (0.6 x).

Flapping, the wings stay spread: folding on the upstroke (fold_stroke) was
measured to cost power on this wing (+3 % at 9 m/s), unlike on the crow.

Layers, from the outside in:

1. Guidance (one method per task) decides where to go and turns it into a
   desired GROUND velocity vector. ``_follow_velocity`` subtracts the measured
   wind (``obs.wind``) to get the AIR velocity the bird must fly, i.e.
   airspeed, air heading and air climb rate (wind feed-forward).
2. Autopilot (``_autopilot``):
   * longitudinal, TECS-like: the wingbeat frequency (thrust) answers for the
     total energy error (speed + climb), the angle of attack for its split
     between speed and height. Both start from trim tables measured in the
     wind tunnel. When gliding (no battery) alpha holds the airspeed.
     In soaring the bird stops flapping with 2 % of the battery left, so the
     stroke amplitude dies out (wings level) while that motion can still be
     paid for: an empty battery freezes the strip-moving commands.
   * lateral: course error -> bank angle (coordinated turn); bank error ->
     differential wing incidence (``feather_bias_diff``, an aileron);
     sideslip, yaw rate and the aileron's adverse yaw -> rudder, then
     left/right stroke amplitude.
3. Inner pitch loop: angle-of-attack error, pitch-attitude error and pitch
   rate -> elevator.

Every flapping signal (pitch, climb rate, airspeed) heaves once per wingbeat,
so the outer loops use wingbeat-averaged measurements (``BeatAverage``).

Signs used below (see ``ornizoo.controller.Command``), checked in the wind
tunnel on this model at 9 m/s: elevator > 0 -> nose up; feather_bias_diff > 0
-> roll right (right wing down); rudder > 0 -> nose left; +1 Hz -> +0.15 W of
thrust. Euler pitch > 0 is nose UP but omega[1] > 0 is nose DOWN; roll > 0 is
right wing down, so turning LEFT (course increasing) needs a NEGATIVE bank.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ornizoo.controller import BaseController, Command, Observation, PID

G = 9.81
DEG = math.pi / 180.0

# --- trim tables, measured with ornizoo.sim.wind_tunnel on this model -------------
# Level flapping flight (stroke_amp 30 deg, twist 20 deg, wings spread, tail fan
# of tail_fan_for()): body pitch, elevator and wingbeat frequency for drag = 0,
# lift = weight, pitch torque = 0 (wind tunnel, induced drag included).
TRIM_V = np.array([6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])            # airspeed (m/s)
TRIM_PITCH = np.array([6.42, 3.55, 1.69, 0.40, -0.51, -1.20, -1.72]) * DEG
TRIM_ELEV = np.array([2.01, 0.30, -1.30, -2.53, -3.65, -5.04, -4.87]) * DEG
TRIM_FREQ = np.array([8.02, 8.16, 8.57, 9.16, 9.84, 10.58, 11.39])   # Hz
# (Level-flight power on that trim: 1.36, 1.34, 1.44, 1.63, 1.90, 2.24, 2.70 W.)
# Gliding (no flapping, no twist, hands swept by glide_fold()): angle of
# attack and sink rate vs airspeed.
GLIDE_V = np.array([6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
GLIDE_ALPHA_ALL = np.array([5.89, 3.15, 1.43, 0.26, -0.57, -1.19, -1.30, -1.26, -1.13, -1.03]) * DEG
GLIDE_SINK_ALL = np.array([1.45, 1.55, 1.75, 2.04, 2.42, 2.91, 3.49, 4.07, 4.55, 4.86])   # m/s
GLIDE_ALPHA = GLIDE_ALPHA_ALL[:7]
GLIDE_SINK = GLIDE_SINK_ALL[:7]

CRUISE_AMP = 30 * DEG          # stroke amplitude
CRUISE_TWIST = 20 * DEG        # feather_amp: incidence up on the upstroke, down on the downstroke
# Extra angle of attack per extra g of lift (flapping), on TRIM_V.
ALPHA_PER_G = np.array([10.7, 8.0, 6.2, 4.8, 3.9, 3.3, 2.7]) * DEG
V_MIN, V_MAX = 6.0, 12.0       # usable airspeed range when flapping (m/s)
MIN_SINK_SPEED = 6.5           # m/s, best gliding speed for staying up


def tail_fan_for(v: float) -> float:
    """Tail spread vs airspeed: fanned (1.8) when slow, furled (0.6) when fast."""
    return float(np.interp(v, [7.0, 11.0], [1.8, 0.6]))


def glide_fold(v: float, full: float = 50.0 * DEG) -> float:
    """Hand sweep when gliding: spread up to 11 m/s, ``full`` at 15 m/s
    (wind tunnel: less sink above ~12 m/s, more below)."""
    return float(np.interp(v, [11.0, 15.0], [0.0, full]))


def wrap(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def bank_for_turn(course_err: float, v: float, gain: float, curvature: float = 0.0) -> float:
    """Bank angle for a coordinated turn: turn rate = gain * course_err (+ the
    rate needed to follow a path of the given curvature, 1/m, > 0 = left)."""
    turn_rate = gain * course_err + v * curvature
    return -math.atan(v * turn_rate / G)


class BeatAverage:
    """Running mean over the last wingbeat (removes the flapping ripple)."""

    def __init__(self, rate: float, window_max: float = 0.3):
        self.rate = rate
        self.size = int(rate * window_max) + 1
        self.buf: list[np.ndarray] = []

    def __call__(self, value, freq: float) -> np.ndarray:
        self.buf.append(np.asarray(value, dtype=float))
        if len(self.buf) > self.size:
            self.buf.pop(0)
        n = int(round(self.rate / freq)) if freq > 0.5 else 5
        n = max(1, min(n, len(self.buf)))
        return sum(self.buf[-n:]) / n


class Controller(BaseController):
    def __init__(self, spec, task: dict[str, Any] | None = None):
        super().__init__(spec, task)
        self.name = self.task.get("name", "")
        self.avg = BeatAverage(spec.control_rate)
        self.freq_now = spec.defaults.freq
        self.start: np.ndarray | None = None
        self.climb_pid = PID(kp=0.03, ki=0.03, i_limit=5.0)    # climb error -> alpha (rad)
        self.speed_pid = PID(kp=1.0, ki=0.5, i_limit=4.0)      # energy error -> freq (Hz)
        self.bank_max = 45 * DEG
        self.course_gain = 0.8                                  # 1/s
        self.wind_slow = np.zeros(3)   # low-passed wind, see _measure
        self.v_min = V_MIN             # stall protection threshold (m/s)
        self.roll_pid = PID(kp=0.0, ki=0.5, i_limit=0.4)   # integral part of the roll loop
        self.aileron_max = math.radians(spec.limits.feather_bias_diff_max_deg)
        self.rudder_max = math.radians(spec.tail.rudder_max_deg)
        if self.name == "soaring":
            r = self.task["ridge"]
            self.ridge = (r["amplitude"], 2 * math.pi / r["wavelength"], r["width"], r["peak"])

    # --- measurements -------------------------------------------------------------
    WIND_TAU = 1.0     # s, time constant of the wind low-pass

    def _measure(self, obs: Observation) -> dict:
        """Wingbeat-averaged measurements.

        Fast gusts only shake the bird by a few tens of centimetres, while
        fighting them (pitching +/-30 deg every second) wastes the energy
        needed for the slow ones. So guidance works relative to a LOW-PASSED
        wind ``wind_slow``: ``v_rel`` and ``vz_rel`` are the speed and climb
        rate relative to that slowly-varying air mass. ``v_air`` is the true
        airspeed (for trim tables and stall protection).
        """
        a = min(1.0, self.dt / self.WIND_TAU)
        self.wind_slow += a * (obs.wind - self.wind_slow)
        rel = obs.vel - self.wind_slow
        air = obs.airspeed
        alpha = math.atan2(-air[2], air[0])     # angle of attack of the body x axis
        m = self.avg([float(np.linalg.norm(air)), float(np.linalg.norm(rel)),
                      rel[2], obs.pos[2], alpha], self.freq_now)
        return {"v_air": m[0], "v_rel": m[1], "vz_rel": m[2], "z": m[3], "alpha": m[4],
                "rel": rel}

    # --- autopilot ----------------------------------------------------------------
    ROLL_KP, ROLL_KD = 0.8, 0.06   # aileron per rad of bank error, per rad/s of roll rate
    BETA_GAIN, YAW_KD = 1.0, 0.15  # rudder per rad of sideslip, per rad/s of yaw rate
    ARI = 1.7                      # rudder per aileron cancelling the adverse yaw
    ALPHA_KP, PITCH_KD = 1.0, 0.08  # elevator per rad of alpha error, per rad/s of pitch rate
    ATTITUDE_KP = 1.0       # elevator per rad of pitch-attitude error (see _autopilot)
    SPEED_TO_CLIMB = 0.5    # m/s of climb rate traded per m/s of airspeed error
    CLIMB_TO_SPEED = 1.0    # m/s of airspeed error per m/s of climb-rate error (thrust)
    SPEED_PRIORITY = 0.03   # rad of alpha given up per m/s of airspeed deficit (> 1 m/s)
    STALL_GAIN = 0.10       # rad of alpha per m/s below v_min + 0.5

    def _autopilot(self, obs, f, v_cmd, vz_air_cmd, bank_cmd, flap=True) -> Command:
        """Fly the requested airspeed, air-relative climb rate and bank angle.

        The elevator flies an ANGLE OF ATTACK (measured from ``obs.airspeed``),
        not a pitch attitude: alpha sets the lift, which is what a climb, a
        turn (1/cos(bank) g) or a gust actually needs. alpha_cmd = trimmed
        alpha for this airspeed + alpha for the extra g of a turn + a climb-
        rate correction (PI)."""
        v = max(f["v_air"], 4.0)
        # Energy-aware bank limit: a steep turn costs more than the wings can
        # supply, so when the airspeed sags, open the turn up.
        sag = float(np.clip((v_cmd - 0.5 - f["v_air"]) / 1.5, 0.0, 1.0))
        bank_lim = self.bank_max - sag * max(0.0, self.bank_max - 30 * DEG)
        bank_cmd = float(np.clip(bank_cmd, -bank_lim, bank_lim))
        roll = float(np.clip(obs.euler[0], -1.3, 1.3))
        load = 1.0 / max(math.cos(roll), 0.3)               # g of lift for a level turn
        per_g = np.interp(v, TRIM_V, ALPHA_PER_G)

        if flap:
            # Energy management (TECS-like): the wings (thrust) answer for the
            # TOTAL energy error, alpha for its split between speed and height,
            # so being slow also means "descend a little".
            speed_err = v_cmd - f["v_rel"]
            climb_err = vz_air_cmd - f["vz_rel"]
            gamma_cmd = math.asin(float(np.clip(vz_air_cmd / v, -0.4, 0.4)))
            alpha_trim = np.interp(v, TRIM_V, TRIM_PITCH)
            alpha_cmd = (alpha_trim + per_g * (load * math.cos(gamma_cmd) - 1.0)
                         + self.climb_pid(climb_err - self.SPEED_TO_CLIMB * speed_err, self.dt))
            # Climbing needs thrust ~ weight * gamma (1 Hz gives 0.15 W of thrust),
            # turning needs extra thrust for the extra lift.
            freq = (np.interp(v_cmd, TRIM_V, TRIM_FREQ) + 6.7 * gamma_cmd + 3.0 * (load - 1.0)
                    + self.speed_pid(speed_err + self.CLIMB_TO_SPEED * climb_err, self.dt))
        else:
            # Gliding: the glide polar sets the flight path; alpha holds the speed.
            alpha_trim = np.interp(v, TRIM_V, GLIDE_ALPHA)
            gamma_cmd = -np.interp(v, TRIM_V, GLIDE_SINK) / v
            alpha_cmd = (np.interp(v_cmd, TRIM_V, GLIDE_ALPHA) + per_g * (load - 1.0)
                         - 0.03 * (v_cmd - f["v_rel"]))
            freq = 0.0
        # Speed protection: when the airspeed sags (gust, too steep a climb),
        # give up height rather than speed; near the stall do so firmly.
        v_now = float(np.linalg.norm(obs.airspeed))
        alpha_cmd -= (self.SPEED_PRIORITY * max(0.0, v_cmd - 1.0 - v_now)
                      + self.STALL_GAIN * max(0.0, self.v_min + 0.5 - v_now))
        alpha_cmd = float(np.clip(alpha_cmd, -10 * DEG, 30 * DEG))
        self.freq_now = freq

        # Elevator: trim + feed-forward (0.5 deg of elevator per deg of alpha,
        # wind tunnel) + alpha feedback + pitch-rate damping. omega[1] > 0 is nose
        # DOWN; a level turn has a steady nose-up body rate g sin(phi) tan(phi) / V
        # that must not be damped out.
        turn_pitch_rate = -G * math.sin(roll) * math.tan(roll) / v
        elevator = (np.interp(v, TRIM_V, TRIM_ELEV) + 0.5 * (alpha_cmd - alpha_trim)
                    + self.ALPHA_KP * (alpha_cmd - f["alpha"])
                    + self.PITCH_KD * (obs.omega[1] - turn_pitch_rate))
        # Pitch-attitude term: hold the attitude that gives alpha_cmd on the
        # commanded flight path. Alone, the alpha loop weathervanes into every
        # vertical gust (pitching +/-30 deg); blended with an attitude hold the
        # bird rides through them (gust score 8.0 -> 10.0 m/s).
        pitch_cmd = alpha_cmd * math.cos(roll) + gamma_cmd
        elevator += self.ATTITUDE_KP * (pitch_cmd - obs.euler[1])

        # Lateral: the aileron (differential incidence) holds the bank. The yaw
        # controls kill sideslip, damp yaw about the yaw rate of a coordinated
        # turn, and cancel the aileron's adverse yaw (wind tunnel: +5 deg of
        # feather_bias_diff gives Tz = +0.018 W b, +5 deg of rudder +0.010, +5 deg
        # of stroke_amp_diff -0.016). The yaw demand, in rudder units, goes to
        # the rudder first and the rest to the left/right stroke amplitude.
        aileron = (self.ROLL_KP * (bank_cmd - obs.euler[0]) - self.ROLL_KD * obs.omega[0]
                   + self.roll_pid(bank_cmd - obs.euler[0], self.dt))
        aileron = float(np.clip(aileron, -self.aileron_max, self.aileron_max))
        beta = obs.airspeed[1] / v
        turn_rate = -G * math.sin(obs.euler[0]) / v
        yaw = (self.BETA_GAIN * beta - self.YAW_KD * (obs.omega[2] - turn_rate)
               - self.ARI * aileron)
        rudder = float(np.clip(yaw, -self.rudder_max, self.rudder_max))
        amp_diff = -0.66 * (yaw - rudder) if flap else 0.0

        return Command(freq=freq, stroke_amp=CRUISE_AMP if flap else 0.0,
                       feather_amp=CRUISE_TWIST if flap else 0.0, stroke_amp_diff=amp_diff,
                       fold=0.0 if flap else glide_fold(v, self.GLIDE_FOLD),
                       fold_diff=-self.FOLD_ROLL * aileron, tail_fan=tail_fan_for(v),
                       elevator=elevator, feather_bias_diff=aileron, rudder=rudder)

    def _follow_velocity(self, obs, f, vel_cmd, flap=True, v_limits=(V_MIN + 0.5, V_MAX),
                         curvature=0.0) -> Command:
        """Fly the desired GROUND velocity (world frame): subtract the (slow)
        wind to get the air-relative velocity to fly."""
        air_cmd = np.asarray(vel_cmd, dtype=float) - self.wind_slow
        v_cmd = float(np.clip(math.hypot(air_cmd[0], air_cmd[1]), *v_limits))
        air_vel = f["rel"]
        course_err = wrap(math.atan2(air_cmd[1], air_cmd[0]) - math.atan2(air_vel[1], air_vel[0]))
        bank = bank_for_turn(course_err, max(f["v_air"], 4.0), self.course_gain, curvature)
        return self._autopilot(obs, f, v_cmd, air_cmd[2], bank, flap)

    # --- guidance -------------------------------------------------------------------
    def act(self, obs: Observation) -> Command:
        if self.start is None:
            self.start = obs.pos.copy()
        f = self._measure(obs)
        if self.name == "soaring":
            return self._soar(obs, f)
        if self.name == "agility" and obs.target is not None:
            return self._slalom(obs, f)
        if obs.target is not None:
            target_vel = np.asarray(obs.extra.get("target_vel", (0.0, 0.0, 0.0)), dtype=float)
            return self._formation(obs, f, obs.target, target_vel)
        # Free flight: a pace point moving along the launch heading at cruise
        # speed, at the start altitude (efficiency: at the speed of least
        # energy per metre).
        v = self.EFFICIENCY_SPEED if self.name == "efficiency" else self.spec.cruise_speed
        pace = self.start + np.array([v * obs.t, 0.0, 0.0])
        return self._formation(obs, f, pace, np.array([v, 0.0, 0.0]), along_gain=0.0)

    # Efficiency challenge: level flight at the airspeed with the most metres
    # per joule (trim table: V / P is 5.2, 5.6, 5.5, 5.3, 4.9 m/J at 7 ... 11 m/s).
    EFFICIENCY_SPEED = 8.5

    # Morphing (set to 0 for the A/B comparisons in README.md).
    FOLD_ROLL = 1.0                 # fold_diff per rad of aileron (feather_bias_diff)
    GLIDE_FOLD = 50.0 * DEG         # hand sweep at 15 m/s when gliding

    # Station keeping on a moving point (gust challenge, any target).
    ALONG_KP, ALONG_KI = 0.5, 0.25     # along-track error -> ground speed (1/s, 1/s^2)
    CROSS_KP = 0.6                     # cross-track error -> lateral speed (1/s)
    HEIGHT_KP = 0.8                    # height error -> climb rate (1/s)
    TRADE = 0.4                        # along-track lag -> descent (m/s per m)
    LEAD = 0.5                         # m: hold station this far AHEAD of the point
    VZ_MAX = 2.0                       # m/s, climb/descent rate limit

    def _formation(self, obs, f, target, target_vel, along_gain=None) -> Command:
        """Hold station on a moving point: velocity = target velocity + PI(error).
        Falling behind also asks for a shallow descent (and being ahead for a
        climb): trading height for speed is much quicker than flapping harder."""
        err = np.asarray(target, dtype=float) - obs.pos
        vel_cmd = np.array(target_vel, dtype=float)
        speed = float(np.linalg.norm(target_vel[:2]))
        along_err = 0.0
        if speed > 0.1:   # split the horizontal error into along- and cross-track parts
            along = target_vel[:2] / speed
            cross = np.array([-along[1], along[0]])
            along_err = float(err[:2] @ along) + (self.LEAD if along_gain is None else 0.0)
            kp = self.ALONG_KP if along_gain is None else along_gain
            if along_gain is None:
                self.along_int = float(np.clip(getattr(self, "along_int", 0.0)
                                               + along_err * self.dt, -10.0, 10.0))
            else:
                self.along_int = 0.0
            vel_cmd[:2] += (np.clip(kp * along_err + self.ALONG_KI * self.along_int, -3.0, 3.0)
                            * along + np.clip(self.CROSS_KP * (err[:2] @ cross), -5.0, 5.0) * cross)
        else:
            vel_cmd[:2] += np.clip(0.4 * err[:2], -3.0, 3.0)
        trade = self.TRADE * along_err if along_gain is None else 0.0
        vel_cmd[2] = float(np.clip(self.HEIGHT_KP * err[2] - trade + target_vel[2],
                                   -self.VZ_MAX, self.VZ_MAX))
        return self._follow_velocity(obs, f, vel_cmd)

    def _soar(self, obs, f) -> Command:
        """Ride the updraft ribbon: follow its centreline at minimum-sink speed;
        spend the small battery first on climbing (height early is worth the
        most for a time-averaged altitude)."""
        amp, k, width, peak = self.ridge
        x, y = obs.pos[0], obs.pos[1]
        slope = amp * k * math.cos(k * x)
        curvature = -amp * k * k * math.sin(k * x) / (1 + slope * slope) ** 1.5
        y_err = amp * math.sin(k * x) - y
        course = math.atan(slope) + math.atan(0.3 * y_err)
        flap = obs.battery_frac > 0.02
        v = 7.5 if flap else MIN_SINK_SPEED
        # While flapping, ask for a steep climb relative to the (rising) air.
        vz = 2.0 + self.wind_slow[2] if flap else 0.0
        vel_cmd = np.array([v * math.cos(course), v * math.sin(course), vz])
        return self._follow_velocity(obs, f, vel_cmd, flap=flap, curvature=curvature,
                                     v_limits=(MIN_SINK_SPEED, V_MAX))

    # --- slalom (agility challenge) ----------------------------------------------------
    SLALOM_SPEED = 7.75      # m/s: the swift's course is 1.75x tighter than the crow's
    SLALOM_MARGIN = 0.3      # m: pass this far inside the gate rim
    SLALOM_L1 = 3.0          # m: L1 guidance look-ahead distance
    SLALOM_BANK_MAX = 65 * DEG
    SLALOM_V_MIN = 5.0       # m/s: stall protection threshold while racing

    def _aim_point(self, gate, toward_y):
        """Gate centre moved laterally towards ``toward_y`` by (radius - margin):
        the racing line clips the inner side of every gate."""
        shift = max(0.0, self.gate_radius - self.SLALOM_MARGIN)
        aim = np.array(gate, dtype=float)
        aim[1] += math.copysign(min(shift, abs(toward_y - gate[1])), toward_y - gate[1])
        return aim

    def _slalom(self, obs, f):
        """Race through the gates: a smooth (half-cosine) racing line through
        aim points that clip the inner side of each gate, followed with L1
        guidance. Uses the challenge's ``extra`` (next gate, gate radius)."""
        gate = np.asarray(obs.target, dtype=float)
        nxt = np.asarray(obs.extra.get("next_target", gate), dtype=float)
        self.gate_radius = float(obs.extra.get("gate_radius", 1.0))
        index = obs.extra.get("gate_index", 1)
        if getattr(self, "gate_index", None) != index:   # new active gate
            if getattr(self, "aims", None) is None:
                prev = obs.pos.copy()                     # start: the path begins here
            else:
                prev = self.aims[1]
            self.gate_index = index
            a1 = self._aim_point(gate, 0.5 * (prev[1] + nxt[1]))
            a2 = self._aim_point(nxt, gate[1])
            self.aims = (prev, a1, a2)
        a0, a1, a2 = self.aims

        def path(x):
            """y of the half-cosine racing line a0 -> a1 -> a2 at abscissa x."""
            (xa, ya), (xb, yb) = ((a0[:2], a1[:2]) if x < a1[0] else (a1[:2], a2[:2]))
            u = min(max((x - xa) / max(xb - xa, 1e-3), 0.0), 1.0)
            return ya + (yb - ya) * (1 - math.cos(math.pi * u)) / 2

        # L1 guidance: steer towards the path point L1 metres ahead; the
        # lateral acceleration 2 V^2 sin(eta) / L1 (eta = angle between the
        # velocity and the line of sight) also anticipates the path's turns.
        x, y = obs.pos[0], obs.pos[1]
        ground_speed = math.hypot(obs.vel[0], obs.vel[1])
        l1 = self.SLALOM_L1
        x_ref = x + l1 * 0.8
        for _ in range(3):   # find the path point at distance l1
            y_ref = path(x_ref)
            d = math.hypot(x_ref - x, y_ref - y)
            x_ref = x + (x_ref - x) * l1 / max(d, 1e-3)
        y_ref = path(x_ref)
        eta = wrap(math.atan2(y_ref - y, x_ref - x) - math.atan2(obs.vel[1], obs.vel[0]))
        accel = 2.0 * ground_speed ** 2 * math.sin(eta) / l1      # > 0 = to the left
        bank = -math.atan(accel / G)
        self.bank_max = self.SLALOM_BANK_MAX
        self.v_min = self.SLALOM_V_MIN
        vz_cmd = float(np.clip(1.0 * (gate[2] - obs.pos[2]), -2.0, 2.0))
        return self._autopilot(obs, f, self.SLALOM_SPEED, vz_cmd, bank)
