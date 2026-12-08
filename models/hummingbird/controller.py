"""Hummingbird hover controller: a multirotor-style cascade for a flapper.

    position error --(outer PID)--> desired acceleration --> desired thrust vector
    thrust vector + heading --> desired attitude R_d --(geometric PD)--> body torques
    torques --(measured control derivatives)--> wingbeat commands

Wingbeat "actuators" (signs measured with ornizoo.sim.wind_tunnel on this model):
    roll  torque Tx  <- stroke_amp_diff   (+  = right wing down)
    pitch torque Ty  <- stroke_offset     (+ stroke_offset = nose UP = -Ty)
    yaw   torque Tz  <- feather_bias_diff (+  = nose left)
    thrust Fz        <- stroke_amp first, then freq (Fz ~ (freq * amp)^2)

Body torques and omega are in the right-handed body frame (Ty > 0 = nose DOWN),
which is why the attitude error is built from the rotation matrix obs.R and not
from the Euler angles (whose pitch is nose-UP positive).

Wind feed-forward: obs.wind is a legitimate sensor. The flapping wings feel a
drag roughly proportional to the air velocity (and a nose-up/roll moment at the
hinges above the CoM); the controller cancels the part caused by the wind
before the position loop has to notice it.

Task modes: hover/gust hold the target; agility tracks a half-cosine slalom
path through the gates with velocity/acceleration feed-forward; soaring hovers
into the updraft and, once the battery is nearly used, stops the wings flat
with opposite left/right twist so the body autorotates like a maple seed.
The switch happens with 30 % of the battery left: an empty battery freezes
every command that moves the wings (stroke amplitude, offset, plane), so the
stroke is stopped, and the stroke_offset pitch damping of the spin-up is
paid for, from that reserve. The flattening and the twist are feathering,
which keeps working on an empty battery.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ornizoo.controller import BaseController, Command, Observation

G = 9.81

# --- plant data measured with wind_tunnel at the hover trim (see README) -------
# Torque per radian of command (N m / rad).
K_ROLL = 8.06e-3      # Tx per rad of stroke_amp_diff
K_PITCH = 7.98e-3     # -Ty per rad of stroke_offset
K_YAW = 1.33e-2       # Tz per rad of feather_bias_diff
# Force on the body per m/s of air velocity relative to the body (body frame),
# as a fraction of the weight: F = -W * DRAG * airspeed.
DRAG = np.array([0.108, 0.087, 0.158])
# Moments from that drag acting at the hinges, 2 cm above the CoM (N m per m/s
# of airspeed): flying forward pitches the nose up, sideways rolls away.
TY_PER_AX = -4.2e-4
TX_PER_AY = 2.6e-4


class Controller(BaseController):
    # Outer loop (position): natural frequency and damping, integral gain.
    POS_WN = 5.0          # rad/s
    POS_ZETA = 0.9
    POS_KI = 1.5          # 1/s^3 (scaled by POS_WN^2 below)
    MAX_TILT = math.radians(70)
    MAX_ACC_XY = 20.0     # m/s^2
    MAX_SPEED = 3.0       # m/s, cap on the speed asked by the position loop
    # Inner loop (attitude): natural frequency and damping, as for a 2nd-order system.
    ATT_WN = np.array([40.0, 40.0, 12.0])   # roll, pitch, yaw (rad/s)
    ATT_ZETA = 0.8
    RATE_FILTER_TAU = 0.004                  # s, low-pass on the gyro (wingbeat ripple)
    # Thrust allocation.
    MIN_THRUST = 0.4                # fraction of the weight
    AMP_RESERVE = math.radians(6)   # stroke amplitude kept free for the roll differential
    # "Collective pitch": when the air comes from above (sinking air or a fast
    # climb) the wings see a smaller angle of attack, so raise the mid-stroke
    # angle of attack by this much per m/s of inflow beyond 1 m/s (measured
    # optimum of thrust at the power limit, see README).
    AOA_PER_INFLOW = math.radians(6)
    AOA_MAX = math.radians(45)

    # Agility (slalom).
    SLALOM_SPEED = 2.8    # m/s along +x (power-limited: 3.1 m/s loses the slalom)
    # Efficiency: cruise speed (measured best m g d / E, see README).
    EFFICIENCY_SPEED = 5.0
    CORNER_CUT = 0.85     # aim this fraction of the gate radius inside the gate

    # Soaring: hover (and climb a little) on the battery, then stop the wings
    # and autorotate down like a maple seed, in the updraft at the start point.
    SOAR_CLIMB = 2.0                     # m climbed while the battery lasts
    SOAR_SWITCH = 0.3                    # battery fraction at which the wings stop
    AUTOROTATION_TWIST = math.radians(3)  # feather_bias_diff: opposite wing pitch
    SPINUP_TWIST = math.radians(20)      # larger twist to spin up quickly
    SPIN_RATE = 60.0                     # rad/s: spun up
    STOP_TIME = 0.03                     # s to let the stroke stop before twisting

    def __init__(self, spec, task: dict[str, Any] | None = None):
        super().__init__(spec, task)
        d = spec.defaults
        self.f0 = d.freq
        self.amp0 = d.stroke_amp
        # Keep some amplitude in reserve for the roll differential.
        self.amp_max = math.radians(spec.limits.stroke_amp_max_deg) - self.AMP_RESERVE
        self.feather_amp0 = d.feather_amp          # = -(90 deg - alpha_mid)
        self.f_max = spec.limits.f_max
        self.inertia = spec.inertia
        self.mass = spec.mass
        self.hold = None             # position held when the task gives no target
        self.heading = 0.0
        self.int_pos = np.zeros(3)
        self.omega_f = np.zeros(3)
        self.f_eff = self.f0
        self.last_phase = None
        self.gate = None             # slalom bookkeeping
        self.prev_gate = None
        self.gate_aim = None
        self.autorotating = False
        self.stop_time = 0.0

    # --- helpers --------------------------------------------------------------
    def wind_force(self, obs: Observation) -> np.ndarray:
        """Estimated aerodynamic force caused by the wind alone (world frame)."""
        wind_body = obs.R.T @ obs.wind
        return obs.R @ (self.mass * G * DRAG * wind_body)

    def desired_attitude(self, force: np.ndarray, yaw: float) -> np.ndarray:
        z = force / np.linalg.norm(force)
        tilt = math.acos(max(-1.0, min(1.0, z[2])))
        if tilt > self.MAX_TILT:            # keep the direction, limit the angle
            h = z[:2] / max(1e-9, np.linalg.norm(z[:2]))
            z = np.array([h[0] * math.sin(self.MAX_TILT), h[1] * math.sin(self.MAX_TILT),
                          math.cos(self.MAX_TILT)])
        x_c = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        y = np.cross(z, x_c)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        return np.column_stack((x, y, z))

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
        if self.task.get("name") == "soaring":
            target = self.hold + np.array([0.0, 0.0, self.SOAR_CLIMB])
        target_vel = np.asarray(obs.extra.get("target_vel", zero), dtype=float)
        return target, target_vel, zero, np.ones(3)

    def slalom_reference(self, obs: Observation):
        """Fly along +x at SLALOM_SPEED; y follows a half-cosine from the last
        gate to the active one, aimed a bit inside the gate towards the next
        one (corner cutting), with its velocity and acceleration as feed-forward."""
        gate = obs.target
        if self.gate is None or not np.allclose(gate, self.gate):
            # New active gate: the previous one (or the start) is where we come from.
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
    def flip(self, phase: float) -> float:
        k = self.spec.wings[0].flip_sharpness
        return math.tanh(k * math.cos(phase)) / math.tanh(k)

    def autorotation(self, obs: Observation) -> Command | None:
        """Once the battery is nearly used, stop the wings flat (chord
        horizontal) with opposite pitch on the two wings: the body spins up
        like a maple seed and sinks at about the updraft speed."""
        if not self.autorotating:
            # Wait for a calm, level hover so the spin-up starts cleanly.
            calm = (obs.R[2, 2] > math.cos(math.radians(3)) and np.linalg.norm(obs.omega) < 0.5
                    and np.linalg.norm(obs.vel) < 1.5)
            if obs.battery_frac > self.SOAR_SWITCH or (not calm and obs.battery_frac > 0.05):
                return None
            # The frequency command decays with the actuator time constant, so
            # the wings stop about 2 pi f tau further on. Stop where the
            # feather flip is near +/-1, so the wing can be set flat.
            stop_phase = obs.phase + 2 * math.pi * self.f_eff * self.spec.actuator_tau
            if abs(self.flip(stop_phase)) < 0.9 and obs.battery_frac > 0.02:
                return None
            self.autorotating = True
            self.stop_time = obs.t
        if obs.t - self.stop_time < self.STOP_TIME:
            # First let the stroke stop with the hover feathering unchanged.
            return Command(freq=0.0, stroke_amp=0.0, stroke_amp_diff=0.0, stroke_offset=0.0,
                           feather_bias_diff=0.0)
        f = self.flip(obs.phase)
        if abs(f) < 1e-3:
            f = 1e-3
        # theta = 90 deg + feather_bias + feather_amp * flip = 0 (flat wing).
        amp = -math.copysign(math.pi / 2, f)
        bias = -math.pi / 2 - amp * f
        spin = abs(obs.omega[2])
        twist = self.SPINUP_TWIST if spin < self.SPIN_RATE else self.AUTOROTATION_TWIST
        # Until the spin makes the body gyroscopically stiff, the stopped wings
        # still pitch it: moving them forward (stroke_offset > 0) moves their
        # drag ahead of the CoM, i.e. nose up. Damp the pitch with it.
        offset = 0.0
        if spin < 0.3 * self.SPIN_RATE:
            pitch_err = obs.R[2, 0]                   # sin(pitch), nose up > 0
            offset = float(np.clip(-2.0 * pitch_err + 0.1 * obs.omega[1], -0.5, 0.5))
        return Command(freq=0.0, stroke_amp=0.0, stroke_amp_diff=0.0, stroke_offset=offset,
                       feather_amp=amp, feather_bias=bias, feather_bias_diff=twist)

    # --- control law ----------------------------------------------------------
    def act(self, obs: Observation) -> Command:
        dt = self.dt
        if self.task.get("name") == "soaring":
            command = self.autorotation(obs)
            if command is not None:
                return command
        p_ref, v_ref, a_ff, mask = self.reference(obs)

        # Outer loop: PID on position with a speed cap -> desired acceleration.
        wn, zeta = self.POS_WN, self.POS_ZETA
        err = (p_ref - obs.pos) * mask
        v_des = v_ref + np.clip(wn / (2 * zeta) * err, -self.MAX_SPEED, self.MAX_SPEED)
        self.int_pos = np.clip(self.int_pos + err * dt, -1.0, 1.0)
        acc = a_ff + 2 * zeta * wn * (v_des - obs.vel) + self.POS_KI * wn * wn * self.int_pos
        acc[:2] = np.clip(acc[:2], -self.MAX_ACC_XY, self.MAX_ACC_XY)
        # Cancel the drag of the wind and of our own speed along the path.
        air_ff = obs.R @ (self.mass * G * DRAG * (obs.R.T @ v_ref))
        force = self.mass * (acc + np.array([0.0, 0.0, G])) - self.wind_force(obs) + air_ff
        force[2] = max(force[2], 0.2 * self.mass * G)

        # Attitude: geometric error on SO(3), e_R = vee(R_d^T R - R^T R_d) / 2.
        R = obs.R
        Rd = self.desired_attitude(force, self.heading)
        E = Rd.T @ R - R.T @ Rd
        e_r = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        a = dt / (self.RATE_FILTER_TAU + dt)
        self.omega_f += a * (obs.omega - self.omega_f)
        wn_a = self.ATT_WN
        alpha = -wn_a * wn_a * e_r - 2 * self.ATT_ZETA * wn_a * self.omega_f
        torque = self.inertia * alpha
        # Cancel the hinge moments caused by the wind.
        wind_body = R.T @ obs.wind
        torque[1] += TY_PER_AX * wind_body[0]
        torque[0] += TX_PER_AY * wind_body[1]

        # Thrust along the current body z axis -> collective stroke amplitude/frequency
        # (Fz ~ (freq * amp)^2). A floor keeps enough wingbeat for attitude control.
        thrust_ratio = max(self.MIN_THRUST, float(force @ R[:, 2]) / (self.mass * G))
        scale = math.sqrt(thrust_ratio)
        amp = min(self.amp0 * scale, self.amp_max)
        freq = min(self.f0 * scale * self.amp0 / amp, self.f_max)

        # Torque authority grows with the wingbeat speed: schedule the gains on
        # the actual frequency (measured from the wingbeat phase, so it includes
        # the power governor) and the commanded amplitude.
        if self.last_phase is not None:
            f_meas = ((obs.phase - self.last_phase) % (2 * math.pi)) / (2 * math.pi * dt)
            self.f_eff += 0.3 * (f_meas - self.f_eff)
        self.last_phase = obs.phase
        speed = max(0.3, (self.f_eff / self.f0) * (amp / self.amp0))
        roll_gain = 1.0 / (speed * self.f_eff / self.f0)   # amplitude differential ~ f^2 * amp
        gain = 1.0 / (speed * speed)                        # offset / feather ~ (f * amp)^2

        # Inflow through the stroke plane (air arriving from above the wings).
        inflow = float(obs.airspeed[2])
        aoa = (math.pi / 2 + self.feather_amp0) + self.AOA_PER_INFLOW * max(0.0, inflow - 1.0)
        feather_amp = -(math.pi / 2 - min(aoa, self.AOA_MAX))

        return Command(
            freq=freq,
            stroke_amp=amp,
            feather_amp=feather_amp,
            stroke_amp_diff=roll_gain * torque[0] / K_ROLL,
            stroke_offset=self.spec.defaults.stroke_offset - gain * torque[1] / K_PITCH,
            feather_bias_diff=gain * torque[2] / K_YAW,
        )
