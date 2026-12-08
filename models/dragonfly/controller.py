"""Dragonfly hover controller: a multirotor-style cascade for a four-winged flapper.

    position error --(outer PID)--> desired acceleration --> desired force vector
    force vector + heading --> desired attitude R_d --(geometric PD)--> body torques
    torques --(inverse of the measured control matrix)--> wingbeat commands

What is different from the hummingbird controller:

* The mean wing force is not along the body z axis: the inclined stroke plane
  leans it THRUST_TILT forward, so the body hovers nose-up (abdomen hanging)
  and the controller points that tilted "thrust axis" rather than body z.
* With inclined stroke planes the actuators are coupled: the left/right
  amplitude difference rolls AND yaws the body, the differential wing pitch
  yaws AND rolls it. The controller therefore inverts the full 3x3 matrix of
  measured torques instead of using one gain per axis.
* Drag and the moments it causes are coupled too (3x3 matrices).

All plant numbers below were measured with ornizoo.sim.wind_tunnel at the
hover trim (see README). Body torques and omega are in the right-handed body
frame (Ty > 0 = nose DOWN), so attitude errors are built from obs.R, not from
the Euler angles (whose pitch is nose-UP positive).

Task modes: hover/gust hold the target; agility tracks a half-cosine slalom
path with velocity/acceleration feed-forward; soaring hovers in the updraft
and, near the end of the battery, stops and parks the wings at a common phase,
sets them flat with opposite left/right twist and autorotates. All of that
starts with 30 % of the battery left: stopping the stroke, creeping the phase
and the stroke_offset levelling during spin-up move the wings and must be
paid for (an empty battery freezes those commands); flattening and twisting
are feathering, which keeps working on an empty battery.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ornizoo.controller import BaseController, Command, Observation

G = 9.81

# --- plant data measured with wind_tunnel at the hover trim ---------------------
# Direction of the mean wing force in the body frame: leaned forward by this angle.
THRUST_TILT = math.radians(17.9)
# Body torque (N m) per radian of [stroke_amp_diff, stroke_offset, feather_bias_diff].
CONTROL_MATRIX = np.array([
    [0.1104, 0.0, 0.0165],     # Tx (roll, + = right wing down)
    [0.0, -0.0626, 0.0],       # Ty (pitch, + = nose down)
    [-0.0313, 0.0, 0.1109],    # Tz (yaw, + = nose left)
])
CONTROL_INVERSE = np.linalg.inv(CONTROL_MATRIX)
# Aerodynamic force (as a fraction of the weight) per m/s of airspeed, body
# frame: F / W = -DRAG @ airspeed. Columns: airspeed x, y, z.
DRAG = np.array([
    [0.179, 0.0, 0.048],
    [0.0, 0.064, 0.0],
    [0.018, 0.0, 0.201],
])
# Torque (N m) per m/s of airspeed, body frame: T = AIR_TORQUE @ airspeed.
AIR_TORQUE = np.array([
    [0.0, -4.2e-4, 0.0],
    [-1.17e-3, 0.0, 0.22e-3],
    [0.0, 0.68e-4, 0.0],
])


class Controller(BaseController):
    # Outer loop (position).
    POS_WN = 4.0          # rad/s
    POS_ZETA = 0.9
    POS_KI = 1.5          # integral gain, scaled by POS_WN^2
    MAX_TILT = math.radians(70)   # of the thrust axis from vertical
    MAX_ACC_XY = 20.0     # m/s^2
    MAX_SPEED = 3.0       # m/s asked by the position loop
    # Inner loop (attitude): 2nd-order natural frequency and damping per axis.
    ATT_WN = np.array([30.0, 25.0, 12.0])   # roll, pitch, yaw (rad/s)
    ATT_ZETA = 0.8
    RATE_FILTER_TAU = 0.004                  # s, gyro low-pass (wingbeat ripple)
    # Thrust allocation.
    MIN_THRUST = 0.4                # fraction of the weight
    AMP_RESERVE = math.radians(5)   # amplitude kept free for the roll differential
    AOA_PER_INFLOW = math.radians(6)   # raise the angle of attack in sinking air
    AOA_MAX = math.radians(45)

    # Agility (slalom).
    SLALOM_SPEED = 3.5    # m/s along +x (power-limited: 4 m/s misses gates)
    # Efficiency: cruise speed (measured best m g d / E, see README).
    EFFICIENCY_SPEED = 5.0
    CORNER_CUT = 0.75     # aim this fraction of the gate radius inside the gate
    SLALOM_POS_WN = 6.0   # stiffer path tracking than in hover

    # Soaring: hover on the battery, then park the wings and autorotate like a
    # maple seed in the updraft at the start point (see autorotation()).
    SOAR_SWITCH = 0.3                     # battery fraction at which the wings stop
    STOP_TIME = 0.06                      # s for the stroke amplitude to die out
    PARK_PHASE = -math.pi / 4             # wingbeat phase where both pairs park alike
    FLAT_FEATHER = math.radians(40)       # feather angle that makes the chord horizontal
    AUTOROTATION_TWIST = math.radians(6)  # feather_bias_diff: opposite wing pitch
    SPINUP_TWIST = math.radians(15)
    SPIN_RATE = 30.0                      # rad/s: spun up

    def __init__(self, spec, task: dict[str, Any] | None = None):
        super().__init__(spec, task)
        d = spec.defaults
        self.f0 = d.freq
        self.amp0 = d.stroke_amp
        self.amp_max = math.radians(spec.limits.stroke_amp_max_deg) - self.AMP_RESERVE
        self.feather_amp0 = d.feather_amp          # = -(90 deg - alpha_mid)
        self.f_max = spec.limits.f_max
        self.inertia = spec.inertia
        self.mass = spec.mass
        self.thrust_axis = np.array([math.sin(THRUST_TILT), 0.0, math.cos(THRUST_TILT)])
        # Rotation taking the thrust axis onto body z: R_d = R_level @ tilt_back.
        c, s = math.cos(THRUST_TILT), math.sin(THRUST_TILT)
        self.tilt_back = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        self.hold = None
        self.heading = 0.0
        self.int_pos = np.zeros(3)
        self.omega_f = np.zeros(3)
        self.f_eff = self.f0
        self.last_phase = None
        self.gate = None
        self.prev_gate = None
        self.gate_aim = None
        self.soar_state = "flap"         # flap -> stopping -> parking -> spinning
        self.soar_time = 0.0

    # --- helpers --------------------------------------------------------------
    def drag_force(self, obs: Observation, air_body: np.ndarray) -> np.ndarray:
        """World-frame aerodynamic force caused by a body-frame airspeed."""
        return obs.R @ (-self.mass * G * (DRAG @ air_body))

    def desired_attitude(self, force: np.ndarray, yaw: float) -> np.ndarray:
        """Attitude whose thrust axis points along ``force`` with the given heading."""
        z = force / np.linalg.norm(force)
        tilt = math.acos(max(-1.0, min(1.0, z[2])))
        if tilt > self.MAX_TILT:
            h = z[:2] / max(1e-9, np.linalg.norm(z[:2]))
            z = np.array([h[0] * math.sin(self.MAX_TILT), h[1] * math.sin(self.MAX_TILT),
                          math.cos(self.MAX_TILT)])
        x_c = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        y = np.cross(z, x_c)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        return np.column_stack((x, y, z)) @ self.tilt_back

    # --- references -------------------------------------------------------------
    def reference(self, obs: Observation):
        """Position, velocity and feed-forward acceleration to track, plus a
        mask of the axes whose position error counts (0 = velocity only)."""
        if self.hold is None:
            self.hold = obs.pos.copy()
            self.heading = float(obs.euler[2])
        zero = np.zeros(3)
        if self.task.get("name") == "agility" and obs.target is not None:
            return self.slalom_reference(obs)
        if self.task.get("name") == "efficiency":
            # Cruise along +x at the speed of least energy per metre, at the
            # start altitude (only y and z positions are held).
            p = np.array([obs.pos[0], self.hold[1], self.hold[2]])
            return p, np.array([self.EFFICIENCY_SPEED, 0.0, 0.0]), zero, np.array([0.0, 1.0, 1.0])
        target = self.hold if obs.target is None else obs.target
        target_vel = np.asarray(obs.extra.get("target_vel", zero), dtype=float)
        return target, target_vel, zero, np.ones(3)

    def slalom_reference(self, obs: Observation):
        """Fly along +x at SLALOM_SPEED; y follows a half-cosine from the last
        gate to the active one, aimed a bit inside the gate towards the next
        one, with its velocity and acceleration as feed-forward."""
        gate = obs.target
        if self.gate is None or not np.allclose(gate, self.gate):
            self.prev_gate = self.hold.copy() if self.gate is None else self.gate_aim
            self.gate = gate.copy()
            nxt = np.asarray(obs.extra.get("next_target", gate), dtype=float)
            radius = float(obs.extra.get("gate_radius", 0.0))
            aim = gate.copy()
            aim[1] -= self.CORNER_CUT * radius * np.sign(gate[1] - nxt[1])
            self.gate_aim = aim
        x0, y0 = self.prev_gate[0], self.prev_gate[1]
        x1, y1 = self.gate_aim[0], self.gate_aim[1]
        v = self.SLALOM_SPEED
        span = max(x1 - x0, 1e-6)
        u = min(1.0, max(0.0, (obs.pos[0] - x0) / span))
        k = math.pi / span
        half = 0.5 * (y1 - y0)
        y = y0 + half * (1.0 - math.cos(math.pi * u))
        vy = half * k * math.sin(math.pi * u) * v
        ay = half * k * k * math.cos(math.pi * u) * v * v
        p = np.array([obs.pos[0], y, self.gate[2]])
        return p, np.array([v, vy, 0.0]), np.array([0.0, ay, 0.0]), np.array([0.0, 1.0, 1.0])

    # --- soaring: autorotation ------------------------------------------------
    def flips(self, phase: float) -> np.ndarray:
        """Feather flip factor tanh(k cos(phase + pair offset)) / tanh(k) per pair."""
        out = []
        for wing in self.spec.wings:
            k = wing.flip_sharpness
            out.append(math.tanh(k * math.cos(phase + math.radians(wing.phase_offset_deg)))
                       / math.tanh(k))
        return np.array(out)

    def autorotation(self, obs: Observation) -> Command | None:
        """Battery nearly used: stop the stroke, creep the wingbeat phase to a
        point where both wing pairs can be feathered flat, then twist the left
        and right wings in opposite directions: the body spins up like a maple
        seed and sinks slower than the updraft rises."""
        if self.soar_state == "flap":
            calm = np.linalg.norm(obs.omega) < 0.5 and np.linalg.norm(obs.vel) < 1.5
            if obs.battery_frac > self.SOAR_SWITCH or (not calm and obs.battery_frac > 0.05):
                return None
            self.soar_state, self.soar_time = "stopping", obs.t
        wings_still = Command(freq=0.0, stroke_amp=0.0, stroke_amp_diff=0.0,
                              fore_aft_amp_diff=0.0, feather_bias_diff=0.0)
        if self.soar_state == "stopping":
            if obs.t - self.soar_time < self.STOP_TIME:
                return wings_still
            self.soar_state = "parking"
        if self.soar_state == "parking":
            # The stroke amplitude is ~0 now: turn the phase slowly forward
            # (only the feathering moves) until it reaches PARK_PHASE.
            ahead = (self.PARK_PHASE - obs.phase) % (2 * math.pi)
            if ahead > 0.08 and ahead < 2 * math.pi - 0.02:
                wings_still.freq = min(4.0, 0.2 + 2.0 * ahead)
                return wings_still
            self.soar_state = "spinning"
        # Spinning: chord horizontal on both pairs, opposite twist left/right.
        f = float(np.mean(self.flips(obs.phase)))
        bias = -math.radians(30)
        amp = (self.FLAT_FEATHER - math.pi / 2 - bias) / f
        spin = abs(obs.omega[2])
        twist = self.SPINUP_TWIST if spin < self.SPIN_RATE else self.AUTOROTATION_TWIST
        # Until the spin stiffens it, level the body by moving the wings fore/aft
        # (stroke_offset > 0 puts their drag ahead of the CoM: nose up).
        offset = 0.0
        if spin < 0.5 * self.SPIN_RATE:
            offset = float(np.clip(-2.0 * obs.R[2, 0] + 0.1 * obs.omega[1], -0.5, 0.5))
        return Command(freq=0.0, stroke_amp=0.0, stroke_amp_diff=0.0, fore_aft_amp_diff=0.0,
                       stroke_offset=offset, feather_amp=amp, feather_bias=bias,
                       feather_bias_diff=twist)

    # --- control law ----------------------------------------------------------
    def act(self, obs: Observation) -> Command:
        dt = self.dt
        if self.task.get("name") == "soaring":
            command = self.autorotation(obs)
            if command is not None:
                return command
        R = obs.R
        p_ref, v_ref, a_ff, mask = self.reference(obs)

        # Outer loop: PID on position with a speed cap -> desired acceleration.
        wn, zeta = self.POS_WN, self.POS_ZETA
        if self.task.get("name") == "agility":
            wn = self.SLALOM_POS_WN
        err = (p_ref - obs.pos) * mask
        v_des = v_ref + np.clip(wn / (2 * zeta) * err, -self.MAX_SPEED, self.MAX_SPEED)
        self.int_pos = np.clip(self.int_pos + err * dt, -1.0, 1.0)
        acc = a_ff + 2 * zeta * wn * (v_des - obs.vel) + self.POS_KI * wn * wn * self.int_pos
        acc[:2] = np.clip(acc[:2], -self.MAX_ACC_XY, self.MAX_ACC_XY)
        # Feed-forward: cancel the drag due to the wind and to the planned velocity.
        wind_body = R.T @ obs.wind
        ff_air = R.T @ v_ref - wind_body          # airspeed the plan would produce
        force = self.mass * (acc + np.array([0.0, 0.0, G])) - self.drag_force(obs, ff_air)
        force[2] = max(force[2], 0.2 * self.mass * G)

        # Attitude: geometric error on SO(3), e_R = vee(R_d^T R - R^T R_d) / 2.
        Rd = self.desired_attitude(force, self.heading)
        E = Rd.T @ R - R.T @ Rd
        e_r = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        a = dt / (self.RATE_FILTER_TAU + dt)
        self.omega_f += a * (obs.omega - self.omega_f)
        wn_a = self.ATT_WN
        alpha = -wn_a * wn_a * e_r - 2 * self.ATT_ZETA * wn_a * self.omega_f
        torque = self.inertia * alpha - AIR_TORQUE @ (-wind_body)   # cancel wind moments

        # Thrust along the current thrust axis -> collective amplitude/frequency.
        thrust_ratio = max(self.MIN_THRUST, float(force @ (R @ self.thrust_axis)) / (self.mass * G))
        scale = math.sqrt(thrust_ratio)
        amp = min(self.amp0 * scale, self.amp_max)
        freq = min(self.f0 * scale * self.amp0 / amp, self.f_max)

        # Gain scheduling on the wingbeat speed (actual frequency from the phase).
        if self.last_phase is not None:
            f_meas = ((obs.phase - self.last_phase) % (2 * math.pi)) / (2 * math.pi * dt)
            self.f_eff += 0.3 * (f_meas - self.f_eff)
        self.last_phase = obs.phase
        speed = max(0.3, (self.f_eff / self.f0) * (amp / self.amp0))
        u = CONTROL_INVERSE @ torque / (speed * speed)

        # Raise the angle of attack when the air comes through the stroke plane
        # from above (sinking air, fast climb).
        inflow = float(obs.airspeed @ self.thrust_axis)
        aoa = (math.pi / 2 + self.feather_amp0) + self.AOA_PER_INFLOW * max(0.0, inflow - 1.0)
        feather_amp = -(math.pi / 2 - min(aoa, self.AOA_MAX))

        return Command(
            freq=freq,
            stroke_amp=amp,
            feather_amp=feather_amp,
            stroke_amp_diff=float(u[0]),
            stroke_offset=self.spec.defaults.stroke_offset + float(u[1]),
            feather_bias_diff=float(u[2]),
        )
