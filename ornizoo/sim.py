"""The simulation engine.

MuJoCo integrates ONE free rigid body (the fuselage; frame x forward, y left,
z up, origin at the centre of mass) above a ground plane. The wings are
massless and kinematically prescribed (``kinematics.py``); their quasi-steady
blade-element forces (``aero.py``) are applied to the body as an external
wrench through ``data.xfrc_applied`` at every physics step. Wings appear in
the viewer as mocap bodies (procedural meshes without collision or mass, see
``visuals.py``) that :meth:`Simulation.update_visuals` poses.

Each control step (one controller call):
 1. clip the command; if the battery is empty, set the frequency to 0 and
    freeze every field that moves the wing strips (see ``STRIP_FIELDS``),
 2. low-pass filter it (``actuator_tau``), for every physics step of the
    period. The power governor's factor ``g`` slows ALL wing-strip motion:
    it scales the wingbeat frequency and the filter rate of ``STRIP_FIELDS``,
 3. wing frames for all those steps at once (the wing motion is prescribed);
    flapping velocity = finite difference of the span directions,
then each physics step: aerodynamic wrench + power from the current body
state (one matrix product per step thanks to the precomputed plan, see
``aero.py``), applied to the body through ``xfrc_applied``; ``mj_step``.

Energy rule: a strip moves only when the arm's span direction changes or when
a folded hand swings (fold, or feathering of an arm whose hand is folded);
every strip motion, whatever command caused it, is a finite difference of
the strip positions, counted in ``energy_used`` and seen by the governor.
Feathering of an unfolded wing and the tail surfaces move no strip point and
therefore do no work in this model. Once the battery is empty no command can
move a strip any more, except a slow creep of the fold (and, on folding
wings, of the feather fields) whose work is negligible (``GLIDE_*`` rates in
``spec.py``; tested).

Induced flow (``aero.InducedFlow``): the wing strips see the air velocity plus
a uniform momentum-theory induced velocity updated every physics step from
the wings' own force; the tail and fuselage see the free air.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from .aero import InducedFlow, wake_tail_factor
from .controller import Command, CommandIndex as C, Observation
from .kinematics import WingKinematics, euler_from_matrix, quat_from_euler
from .spec import GLIDE_FEATHER_RATE_DEG_S, GLIDE_FOLD_RATE_DEG_S, ModelSpec
from .unsteady import make_aero, resolve_aero_model

TWO_PI = 2.0 * math.pi
GRAVITY = 9.81

#: Command fields that move the wing strips through the arm's span direction
#: (or, for fold_stroke, through the cyclic fold): frozen at their filtered
#: values when the battery is empty, and slowed by the power governor.
#: ``freq`` moves them too and is handled separately. ``fold``/``fold_diff``
#: are slowed by the governor too, and creep at GLIDE_FOLD_RATE_DEG_S after
#: the battery is empty (see ``Simulation._advance``).
STRIP_FIELDS = (C.STROKE_AMP, C.STROKE_AMP_DIFF, C.STROKE_OFFSET, C.STROKE_OFFSET_DIFF,
                C.STROKE_PLANE, C.FORE_AFT_AMP_DIFF, C.FOLD_STROKE)
FOLD_FIELDS = (C.FOLD, C.FOLD_DIFF)
FEATHER_FIELDS = (C.FEATHER_AMP, C.FEATHER_AMP_DIFF, C.FEATHER_BIAS, C.FEATHER_BIAS_DIFF)


@dataclass(frozen=True)
class WingVisual:
    """Read-only pose of one wing for drawing (body frame, metres, radians).

    The arm runs from ``root`` along ``span`` for ``arm_length`` to ``wrist``;
    the hand runs from ``wrist`` along ``hand_span`` for ``hand_length``
    (0 without a wrist joint). ``chord``/``hand_chord`` are the chord
    directions (trailing -> leading edge) at mid-arm and mid-hand, ``normal``
    the arm normal. ``strip_pos``/``strip_chord``/``strip_normal`` (S, 3) give
    every blade-element strip (twist included). ``fold`` is the fold angle,
    ``fold_frac`` = fold / fold_max (0 without a wrist), ``valve_open`` the
    mean opening 0..1 of the feather valves (smoothed over ~5 ms; 0 unless
    ``surface: feathered``), ``camber`` the current camber shift (membrane:
    signed, follows the load side)."""

    root: np.ndarray
    span: np.ndarray
    chord: np.ndarray
    normal: np.ndarray
    arm_length: float
    wrist: np.ndarray
    hand_span: np.ndarray
    hand_chord: np.ndarray
    hand_length: float
    fold: float
    fold_frac: float
    valve_open: float
    camber: float
    strip_pos: np.ndarray
    strip_chord: np.ndarray
    strip_normal: np.ndarray


@dataclass(frozen=True)
class WingVisualState:
    """``Simulation.wing_visual_state``: every wing (order pair0-left,
    pair0-right, pair1-left, pair1-right) and the tail fan factor (area
    factor of the horizontal tail, 1 = nominal)."""

    wings: tuple
    tail_fan: float

WindFn = Callable[[np.ndarray, float], "np.ndarray"]


# --- MJCF -------------------------------------------------------------------------

def build_mjcf(spec: ModelSpec) -> str:
    """MuJoCo XML for a model: sky, ground, lights, the fuselage (free body
    with the model's mass and inertia, an invisible collision capsule and
    the visual model of :mod:`ornizoo.visuals`) and the wing mocap bodies.
    Compile it with :func:`build_model` (the meshes and textures are
    in-memory assets)."""
    from . import visuals

    m = spec.mass
    ixx, iyy, izz = spec.inertia
    half = max(spec.body.length / 2 - spec.body.radius, 0.0)
    r = spec.body.radius
    scale = spec.wingspan
    vis = visuals.build(spec)
    wing_bodies = "".join(f'<body name="wing{i}" mocap="true">{geoms}</body>'
                          for i, geoms in enumerate(vis.wings))
    # Moving visual parts (folding hands, fanning tail feathers): more mocap
    # bodies, posed by Simulation.update_visuals.
    wing_bodies += "".join(f'<body name="hand{i}" mocap="true">{geoms}</body>'
                           for i, geoms in enumerate(vis.hands) if geoms)
    wing_bodies += "".join(f'<body name="tail{k}" mocap="true">{geoms}</body>'
                           for k, geoms in enumerate(vis.tail))
    hull = (f'type="capsule" fromto="{-half} 0 0 {half} 0 0" size="{r}"' if half > 0
            else f'type="sphere" size="{r}"')
    sun = np.array([-0.45, 0.35, -1.0])
    sun /= np.linalg.norm(sun)
    sun_pos = " ".join(f"{v:.4g}" for v in -sun * 3 * scale)
    sun_dir = " ".join(f"{v:.4g}" for v in sun)
    # The collision capsule ("hull") is in geom group 3, hidden by default;
    # every visual geom has contype = conaffinity = 0 (no contacts, no mass:
    # the body's inertial is explicit).
    return f"""
<mujoco model="{spec.name}">
  <option timestep="{spec.physics_dt}" integrator="implicitfast" gravity="0 0 {-GRAVITY}"/>
  <statistic extent="{2 * scale}" center="0 0 0"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <map znear="0.005" zfar="5000" haze="0.4" shadowclip="1.2" shadowscale="0.6"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.24 0.26 0.30" diffuse="0.15 0.15 0.15" specular="0.06 0.06 0.06"/>
    <rgba haze="0.80 0.86 0.92 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.36 0.56 0.84" rgb2="0.93 0.95 0.97"
             width="256" height="256"/>
    <texture name="ground" type="2d" file="{visuals.PREFIX}ground.png"/>
    <material name="ground" texture="ground" texrepeat="0.05 0.05" texuniform="true"
              specular="0.05" shininess="0.05"/>
    {vis.assets}
  </asset>
  <worldbody>
    <light name="fill" directional="true" castshadow="false" pos="0 0 50" dir="0.4 -0.3 -0.5"
           diffuse="0.22 0.25 0.30" specular="0 0 0"/>
    <geom name="ground" type="plane" size="500 500 1" material="ground"/>
    <body name="fuselage" pos="0 0 1">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom name="hull" {hull} group="3" rgba=".85 .8 .6 1"/>
      {vis.body}
      <light name="sun" mode="trackcom" directional="true" castshadow="true" pos="{sun_pos}"
             dir="{sun_dir}" diffuse="0.80 0.77 0.70" specular="0.4 0.4 0.4"/>
    </body>
    {wing_bodies}
  </worldbody>
</mujoco>"""


def mjcf_assets(spec: ModelSpec) -> dict:
    """In-memory files (meshes, textures) that :func:`build_mjcf` refers to."""
    from . import visuals

    files = dict(visuals.build(spec).files)
    files[f"{visuals.PREFIX}ground.png"] = visuals.ground_texture()
    return files


def build_model(spec: ModelSpec) -> mujoco.MjModel:
    """Compile the engine's MuJoCo model of ``spec``."""
    return mujoco.MjModel.from_xml_string(build_mjcf(spec), mjcf_assets(spec))


# --- logging ----------------------------------------------------------------------

class FlightLog:
    """Per-control-step record. Attributes are numpy arrays over time:
    ``t``, ``pos`` (N,3), ``vel`` (N,3), ``euler`` (N,3), ``power`` (mean
    aerodynamic power over the control step, W), ``freq`` (effective wingbeat
    frequency, Hz) and ``battery_frac``."""

    FIELDS = ("t", "pos", "vel", "euler", "power", "freq", "battery_frac")

    def __init__(self):
        self._rows = {name: [] for name in self.FIELDS}

    def append(self, **values) -> None:
        for name in self.FIELDS:
            self._rows[name].append(values[name])

    def __len__(self) -> int:
        return len(self._rows["t"])

    def __getattr__(self, name: str) -> np.ndarray:
        rows = self.__dict__.get("_rows", {})
        if name not in rows:
            raise AttributeError(name)
        return np.array(rows[name])


# --- simulation ---------------------------------------------------------------------

class Simulation:
    """One aircraft in one world.

    Args:
        spec: the model specification.
        wind: optional ``wind(pos_world, t) -> (3,)`` world-frame wind (m/s).
            It is evaluated at the centre of mass once per physics step, and
            the same wind is used for every wing strip.
        battery_J: optional energy budget (J). When it is used up the
            wingbeat stops and the wing strips are frozen where they are;
            only feathering and the tail still respond.
        seed: seeds ``self.rng``, a numpy Generator that challenges and wind
            fields may use so that a whole episode is reproducible.
        record: keep a :class:`FlightLog` in ``self.log``.
        induced: model the induced velocity (default). ``False`` reproduces
            the 0.1 physics for A/B comparisons and validation; challenges
            always use the default.
        aero_model: "quasi_steady" (``aero.AeroModel``, the official
            scoring model), "unsteady" (``unsteady.UnsteadyAeroModel``) or an
            ``unsteady.AeroOptions``. None (default) uses
            ``unsteady.get_default_aero_model()``, which is "quasi_steady"
            unless changed with ``set_default_aero_model`` /
            ``use_aero_model`` (the CLI's ``--aero``).
    """

    def __init__(self, spec: ModelSpec, wind: WindFn | None = None,
                 battery_J: float | None = None, seed: int = 0, record: bool = False,
                 induced: bool = True, aero_model=None):
        self.spec = spec
        self.wind = wind
        self.battery_J = battery_J
        self.rng = np.random.default_rng(seed)
        self.record = record
        self.induced_on = bool(induced)

        self.model = build_model(spec)
        self.data = mujoco.MjData(self.model)
        self.body_id = self.model.body("fuselage").id
        self.kin = WingKinematics(spec)
        self.aero_options = resolve_aero_model(aero_model)   # None = quasi-steady
        self.aero = make_aero(spec, self.kin, self.aero_options, spec.physics_dt)
        # The unsteady model charges feathering (pitching moments, added mass,
        # wing inertia), so feathering is then governed and creeps after the
        # battery is empty, like the feathering of folding wings.
        self._feather_costs = self.kin.folds or (
            self.aero_options is not None and self.aero_options.charges_feathering)
        self.induced = InducedFlow(spec, self.kin)
        self._wing_mocap = [self.model.body(f"wing{i}").mocapid[0]
                            for i in range(self.kin.n_wings)]
        from . import visuals
        self._vis = visuals.build(spec)
        self._moving_mocap = {name: self.model.body(name).mocapid[0] for name in
                              [f"hand{i}" for i, g in enumerate(self._vis.hands) if g]
                              + [f"tail{k}" for k in range(len(self._vis.tail))]}

        self.dt = spec.physics_dt
        self.substeps = spec.substeps
        self.control_dt = 1.0 / spec.control_rate
        self._lo, self._hi = spec.command_bounds()
        self._defaults = np.clip(spec.defaults.to_array(spec.defaults), self._lo, self._hi)
        # Per-physics-step decay of the first-order actuator filter.
        self._filter_decay = math.exp(-self.dt / spec.actuator_tau)
        # Power governor filter: time constant of two wingbeats at f_max.
        self._power_a = 1.0 - math.exp(-self.dt * spec.limits.f_max / 2.0)
        self._power_limit = spec.power_limit
        self._strip = np.array(STRIP_FIELDS)
        # Fields the governor slows: everything that can move a strip. The
        # feather fields move strips only when a folded hand swings with them.
        governed = list(STRIP_FIELDS) + list(FOLD_FIELDS)
        if self._feather_costs:
            governed += list(FEATHER_FIELDS)
        self._governed = np.array(governed)
        self._feather = np.array(FEATHER_FIELDS)
        self._no_wind = np.zeros(3)
        self._rot9 = np.zeros(9)
        # (air velocity at CoM, omega, 1, induced velocity), body frame
        self._state = np.zeros(10)
        self._state[6] = 1.0
        self._valve_mean = None
        if self.aero.any_perm:
            # Area-weighted mean over each wing's strips of the valve opening.
            w = np.zeros((self.aero.n, self.kin.n_wings))
            a = self.kin.strip_area
            for i in range(self.kin.n_wings):
                w[i * self.kin.n_strips:(i + 1) * self.kin.n_strips, i] = a[i] / a[i].sum()
            self._valve_mean = w
        self.reset()

    # --- state ------------------------------------------------------------------
    def reset(self, pos=(0.0, 0.0, 10.0), vel=None, euler=None, omega=(0.0, 0.0, 0.0)) -> None:
        """Place the aircraft. Defaults come from ``spec.launch``: attitude
        (0, launch pitch, 0) and a horizontal velocity of ``launch.speed``
        along the heading (yaw)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        launch = self.spec.launch
        if euler is None:
            euler = (0.0, math.radians(launch.pitch_deg), 0.0)
        if vel is None:
            yaw = euler[2]
            vel = (launch.speed * math.cos(yaw), launch.speed * math.sin(yaw), 0.0)
        d.qpos[:3] = pos
        d.qpos[3:7] = quat_from_euler(*euler)
        d.qvel[:3] = vel
        d.qvel[3:6] = omega
        mujoco.mj_forward(m, d)

        self.phase = 0.0
        self.energy_used = 0.0
        self.power = 0.0            # aerodynamic power of the last physics step (W)
        self.crashed = False
        self._power_filtered = 0.0
        self._governor = 1.0        # frequency scale factor in (0, 1]
        self.aero.reset()
        self.induced.reset()
        self._state[7:] = 0.0
        self._valve_open = np.zeros(self.kin.n_wings)
        self._set_filtered_command(self._defaults)
        self.log = FlightLog() if self.record else None

    def _set_filtered_command(self, cmd: np.ndarray) -> None:
        """Set the actuator state and restart the finite differences from it."""
        self._cmd = np.array(cmd, dtype=float)
        self.freq = self._cmd[C.FREQ] * self._governor
        kin = self.kin
        self.fold = kin.fold_target(self.phase, self._cmd)          # (W,) current fold angles
        # Strip positions one step in the past, so the first flapping
        # velocity is already correct.
        back = self.phase - TWO_PI * self.freq * self.dt
        prev = kin.strip_geometry(np.array([back]), self._cmd[None],
                                  kin.fold_target(back, self._cmd)[None])
        self._pos_prev = prev["pos"][0]
        self._span_prev = prev["span"][0]
        if hasattr(self.aero, "prime"):
            back2 = back - TWO_PI * self.freq * self.dt
            prev2 = kin.strip_geometry(np.array([back2]), self._cmd[None],
                                       kin.fold_target(back2, self._cmd)[None])
            self.aero.prime({k: v[0] for k, v in prev2.items()},
                            {k: v[0] for k, v in prev.items()})
            if getattr(self.aero, "has_springs", False):
                phi_b, theta_b, _ = kin.angles(back, self._cmd)
                # Charge the energy already stored in the springs (once).
                self.energy_used += self.aero.prime_springs(phi_b, theta_b)
        geo = kin.strip_geometry(np.array([self.phase]), self._cmd[None], self.fold[None])
        self._geo_last = {k: v[0] for k, v in geo.items()}
        self._frames = (geo["span"][0], geo["chord_ref"][0])
        self._plan_span, self._plan_chord = geo["span"], geo["chord_ref"]
        self._plan_geo, self._plan_fold = geo, self.fold[None]
        self._tail_fan = float(self._cmd[C.TAIL_FAN])
        self._plan_fan = np.array([self._tail_fan])
        mujoco.mju_quat2Mat(self._rot9, self.data.qpos[3:7])
        air = np.dot(self.wind_at(self.data.qpos[:3], self.data.time) - self.data.qvel[:3],
                     self._rot9.reshape(3, 3))
        self.induced.set_geometry(self._amp_now(), self.fold, self.freq, air, self.dt)

    def _amp_now(self) -> np.ndarray:
        return self.kin.params(self.phase, self._cmd)[0]

    @property
    def t(self) -> float:
        return self.data.time

    @property
    def pos(self) -> np.ndarray:
        return self.data.qpos[:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.data.qvel[:3].copy()

    @property
    def rotation(self) -> np.ndarray:
        """Body -> world rotation matrix."""
        mujoco.mju_quat2Mat(self._rot9, self.data.qpos[3:7])
        return self._rot9.reshape(3, 3).copy()

    @property
    def euler(self) -> np.ndarray:
        return euler_from_matrix(self.rotation)

    @property
    def mean_power(self) -> float:
        """Average aerodynamic power since reset (W)."""
        return self.energy_used / self.t if self.t > 0 else 0.0

    @property
    def battery_empty(self) -> bool:
        """True once the energy used has reached the battery (checked at the
        start of every control step)."""
        return self.battery_J is not None and self.energy_used >= self.battery_J

    @property
    def battery_frac(self) -> float:
        if self.battery_J is None:
            return 1.0
        return max(0.0, 1.0 - self.energy_used / self.battery_J)

    def wind_at(self, pos: np.ndarray, t: float) -> np.ndarray:
        if self.wind is None:
            return self._no_wind
        return np.asarray(self.wind(pos, t), dtype=float)

    def observe(self, target=None, extra: dict | None = None) -> Observation:
        """Observation for the controller at the current time."""
        d = self.data
        R = self.rotation
        pos, vel = d.qpos[:3].copy(), d.qvel[:3].copy()
        wind = self.wind_at(pos, d.time).copy()
        return Observation(
            t=d.time, pos=pos, vel=vel, R=R, quat=d.qpos[3:7].copy(),
            omega=d.qvel[3:6].copy(), euler=euler_from_matrix(R),
            airspeed=R.T @ (vel - wind), wind=wind,
            target=None if target is None else np.asarray(target, dtype=float),
            battery_frac=self.battery_frac, phase=self.phase, extra=dict(extra or {}),
        )

    # --- stepping -------------------------------------------------------------------
    def step(self, command: Command | None = None) -> None:
        """Apply ``command`` for one control period (``spec.substeps`` physics
        steps). Does nothing once the aircraft has crashed."""
        if self.crashed:
            return
        if command is None:
            command = Command()
        target = np.clip(command.to_array(self.spec.defaults), self._lo, self._hi)
        energy_before = self.energy_used
        self._advance(target, self.substeps)
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            self.crashed = True  # MuJoCo detected a numerical blow-up
        if self.log is not None:
            self.log.append(t=self.t, pos=self.pos, vel=self.vel, euler=self.euler,
                            power=(self.energy_used - energy_before) / self.control_dt,
                            freq=self.freq, battery_frac=self.battery_frac)

    def _advance(self, target: np.ndarray, n_steps: int, integrate: bool = True) -> np.ndarray:
        """Run ``n_steps`` physics steps towards the command vector ``target``.

        Returns the sum over the steps of the body-frame aerodynamic wrench
        (force, torque). With ``integrate=False`` the body is held still
        (wind-tunnel mode): the wings move and forces are computed, but not
        applied.
        """
        empty = self.battery_empty
        if empty:
            # The wingbeat stops at once (phase frozen), and every field that
            # moves the wing strips keeps its current filtered value, so the
            # wings stay exactly where they are: nothing can move a strip
            # without paying for it. Feathering and the tail still respond;
            # the fold (and the feathering of folding wings, which swings a
            # folded hand) only creep, see _plan.
            target = target.copy()
            target[self._strip] = self._cmd[self._strip]
            target[C.FREQ] = 0.0
            self._cmd[C.FREQ] = 0.0
        plan = self._plan(target, n_steps, empty)
        d, x, R = self.data, self._state, self._rot9.reshape(3, 3)
        aero, induced, dt = self.aero, self.induced, self.dt
        wrench_sum = np.zeros(6)
        valve = self._valve_mean
        a_valve = 1.0 - math.exp(-dt / 0.005)
        for k in range(n_steps):
            # Body state: air velocity at the CoM and angular velocity (body frame).
            mujoco.mju_quat2Mat(self._rot9, d.qpos[3:7])
            x[:3] = np.dot(self.wind_at(d.qpos[:3], d.time) - d.qvel[:3], R)  # R.T (wind - v)
            x[3:6] = d.qvel[3:6]
            wrench, power, wing_force = aero.wrench(plan, k, x, dt)
            if self.induced_on:
                x[7:] = induced.update(wing_force, x[:3], dt, self.freq)
            if valve is not None:
                self._valve_open += a_valve * (np.dot(aero.opening, valve) - self._valve_open)
            wrench_sum += wrench
            self.power = power
            # Always counted; with an empty battery the strips are frozen
            # (or creep), so the power is 0 (or negligible).
            self.energy_used += power * dt
            self._update_governor(power)
            if integrate:
                d.xfrc_applied[self.body_id] = np.dot(wrench.reshape(2, 3), R.T).ravel()
                mujoco.mj_step(self.model, d)
                if d.ncon > 0 or not math.isfinite(d.qpos[2]):
                    self.crashed = True
                    break
            else:
                d.time += dt
        self._frames = (self._plan_span[k], self._plan_chord[k])
        self._geo_last = {key: value[k] for key, value in self._plan_geo.items()}
        self.fold = self._plan_fold[k].copy()
        self._tail_fan = float(self._plan_fan[k])
        return wrench_sum

    def _plan(self, target: np.ndarray, n_steps: int, empty: bool = False):
        """Filtered commands, phases and wing geometry for the next
        ``n_steps`` physics steps (the target is constant over a control
        period, so the whole wing motion is known in advance), turned into an
        AeroPlan.

        The governor factor g slows the filter of every field that can move a
        strip (its time constant becomes actuator_tau / g), as it slows the
        wingbeat, so no wing motion escapes the power limit. The fold angle of
        every wing is rate-limited (``fold_rate_max_deg_s``; after the battery
        is empty GLIDE_FOLD_RATE_DEG_S), and with an empty battery the feather
        fields of a folding model creep at GLIDE_FEATHER_RATE_DEG_S."""
        kin, dt = self.kin, self.dt
        steps = np.arange(1, n_steps + 1)
        decay = self._filter_decay ** steps                           # (n,)
        decay = np.repeat(decay[:, None], len(target), axis=1)        # (n, fields)
        if self._governor < 1.0:
            decay[:, self._governed] **= self._governor
        cmd0 = self._cmd
        cmds = target + (cmd0 - target) * decay                       # (n, fields)
        if empty and self._feather_costs:
            limit = math.radians(GLIDE_FEATHER_RATE_DEG_S) * dt * steps[:, None]
            f = self._feather
            cmds[:, f] = cmd0[f] + np.clip(cmds[:, f] - cmd0[f], -limit, limit)
        self._cmd = cmds[-1].copy()
        freqs = cmds[:, C.FREQ] * self._governor
        phases = self.phase + (TWO_PI * dt) * np.cumsum(freqs)
        self.phase = float(phases[-1] % TWO_PI)
        self.freq = float(freqs[-1])

        # Fold angles, rate-limited per wing.
        fold = np.zeros((n_steps, kin.n_wings))
        if kin.folds:
            wanted = kin.fold_target(phases, cmds)                    # (n, W)
            rate = kin.fold_rate * dt
            if empty:
                rate = np.minimum(rate, math.radians(GLIDE_FOLD_RATE_DEG_S) * dt)
            psi = self.fold.copy()
            for j in range(n_steps):
                psi = psi + np.clip(wanted[j] - psi, -rate, rate)
                fold[j] = psi
        geo = kin.strip_geometry(phases, cmds, fold)
        pos = geo["pos"]
        vel = np.diff(np.concatenate((self._pos_prev[None], pos)), axis=0) / dt
        self._pos_prev = pos[-1]
        self._span_prev = geo["span"][-1]
        self._plan_span, self._plan_chord = geo["span"], geo["chord_ref"]
        self._plan_geo = geo
        self._plan_fold = fold
        fan = cmds[:, C.TAIL_FAN]
        self._plan_fan = fan
        if self.induced_on:
            self.induced.set_geometry(kin.params(phases[-1], cmds[-1])[0], fold.mean(axis=0),
                                      self.freq, self._state[:3], dt)
            if self.aero.tail_downwash_model == "momentum" and self.aero.h_tail_pos is not None:
                ind = self.induced
                self.aero.tail_downwash = wake_tail_factor(
                    self.aero.h_tail_pos, ind.centre.mean(axis=0), self._state[:3], ind.v,
                    ind.area)
        if getattr(self.aero, "has_springs", False):
            phi, theta, _ = kin.angles(phases, cmds)
            return self.aero.prepare(geo["chord"], geo["normal"], pos, vel, geo["area_factor"],
                                     cmds[:, C.ELEVATOR:C.RUDDER + 1], fan, angles=(phi, theta))
        return self.aero.prepare(geo["chord"], geo["normal"], pos, vel, geo["area_factor"],
                                 cmds[:, C.ELEVATOR:C.RUDDER + 1], fan)

    def _update_governor(self, power: float) -> None:
        """Update the governor factor g (it scales the wingbeat frequency and
        the speed of every other wing-strip motion) so the filtered power
        converges to the limit. Aerodynamic power grows roughly as the cube
        of the wing speed, hence the cube root."""
        self._power_filtered += self._power_a * (power - self._power_filtered)
        if self._power_filtered > 0.0:
            wanted = min(1.0, self._governor * (self._power_limit / self._power_filtered) ** (1 / 3))
        else:
            wanted = 1.0
        self._governor += self._power_a * (wanted - self._governor)

    # --- visuals ----------------------------------------------------------------------
    @property
    def induced_velocity(self) -> np.ndarray:
        """Current induced velocity of the air at the wings (body frame, m/s)."""
        return self.induced.v.copy() if self.induced_on else np.zeros(3)

    @property
    def wing_visual_state(self) -> WingVisualState:
        """Read-only pose of every wing at the end of the last physics step
        (see :class:`WingVisual`): arm and hand poses after the fold, fold
        fraction, feather-valve opening, camber, and the tail fan factor."""
        kin, geo = self.kin, self._geo_last
        S = kin.n_strips
        wings = []
        for i in range(kin.n_wings):
            hand = kin.hand[i]
            arm_idx = np.flatnonzero(~hand)
            mid_arm = arm_idx[len(arm_idx) // 2]
            hand_idx = np.flatnonzero(hand)
            mid_hand = hand_idx[len(hand_idx) // 2] if hand_idx.size else mid_arm
            fmax = kin.fold_max[i]
            cam = self.aero.camber_now[i * S:(i + 1) * S]
            wings.append(WingVisual(
                root=kin.root[i].copy(), span=geo["span"][i].copy(),
                chord=geo["chord"][i, mid_arm].copy(), normal=geo["normal"][i, mid_arm].copy(),
                arm_length=float(kin.wrist_r[i]), wrist=geo["wrist"][i].copy(),
                hand_span=geo["hand_span"][i].copy(), hand_chord=geo["chord"][i, mid_hand].copy(),
                hand_length=float(kin.hand_len[i]), fold=float(self.fold[i]),
                fold_frac=float(self.fold[i] / fmax) if fmax > 0 else 0.0,
                valve_open=float(self._valve_open[i]), camber=float(np.mean(cam)),
                strip_pos=geo["pos"][i].copy(), strip_chord=geo["chord"][i].copy(),
                strip_normal=geo["normal"][i].copy()))
        return WingVisualState(wings=tuple(wings), tail_fan=self._tail_fan)

    def update_visuals(self) -> None:
        """Pose the wing mocap bodies (call before rendering / viewer sync)."""
        d = self.data
        span, chord = self._frames
        R = self.rotation
        quat = np.zeros(4)
        for i, mocap in enumerate(self._wing_mocap):
            # Wing box frame: x = chord, y = span, z = chord x span.
            basis = np.column_stack((chord[i], span[i], np.cross(chord[i], span[i])))
            d.mocap_pos[mocap] = d.qpos[:3] + R @ self.kin.root[i]
            mujoco.mju_mat2Quat(quat, (R @ basis).ravel())
            d.mocap_quat[mocap] = quat
        # Folding hands and fanning tail feathers (see visuals.moving_part_poses).
        from . import visuals
        geo = self._geo_last
        for name, pos, rot in visuals.moving_part_poses(
                self._vis, d.qpos[:3], R, self.kin.root, span, chord, geo["hand_span"],
                self._tail_fan):
            mocap = self._moving_mocap[name]
            d.mocap_pos[mocap] = pos
            mujoco.mju_mat2Quat(quat, rot.ravel())
            d.mocap_quat[mocap] = quat
        mujoco.mj_kinematics(self.model, d)

    def tracking_camera(self) -> mujoco.MjvCamera:
        """A free camera that follows the fuselage."""
        cam = mujoco.MjvCamera()
        self.configure_camera(cam)
        return cam

    def configure_camera(self, cam) -> None:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.body_id
        # Close enough that the model fills most of a 4:3 frame.
        cam.distance = 1.3 * max(self.spec.wingspan, 0.9 * self.spec.body.length)
        cam.azimuth = 150.0
        cam.elevation = -15.0


# --- convenience runners --------------------------------------------------------------

@dataclass
class EpisodeResult:
    t: float                    # simulated time at the end (s)
    crashed: bool
    stopped: bool               # True if stop_fn ended the episode
    energy_used: float          # J
    mean_power: float           # W
    log: FlightLog | None
    final_obs: Observation
    sim: Simulation             # for further inspection


def run_episode(entry, task: dict | None = None, wind: WindFn | None = None,
                duration: float = 10.0, target_fn: Callable[[float], object] | None = None,
                stop_fn: Callable[[Observation], bool] | None = None,
                battery_J: float | None = None, seed: int = 0,
                pos=(0.0, 0.0, 10.0), vel=None, euler=None, record: bool = True) -> EpisodeResult:
    """Fly one episode with the model's own controller.

    Args:
        entry: a :class:`~ornizoo.loader.ModelEntry` (spec + controller class).
        task: dict handed to the controller; ``task["extra"]`` (if any) is
            copied into every observation's ``extra``.
        target_fn: ``target_fn(t)`` -> target 3-vector or None, per control step.
        stop_fn: ``stop_fn(obs)`` -> True to end the episode early.
        Other arguments are passed to :class:`Simulation` / ``reset``.
    """
    task = dict(task or {})
    extra = task.get("extra", {})
    sim = Simulation(entry.spec, wind=wind, battery_J=battery_J, seed=seed, record=record)
    sim.reset(pos=pos, vel=vel, euler=euler)
    controller = entry.controller_cls(entry.spec, task)

    def observe() -> Observation:
        return sim.observe(target_fn(sim.t) if target_fn else None, extra)

    obs = observe()
    stopped = False
    for _ in range(round(duration * entry.spec.control_rate)):
        if stop_fn is not None and stop_fn(obs):
            stopped = True
            break
        sim.step(controller.act(obs))
        obs = observe()
        if sim.crashed:
            break
    return EpisodeResult(t=sim.t, crashed=sim.crashed, stopped=stopped,
                         energy_used=sim.energy_used, mean_power=sim.mean_power,
                         log=sim.log, final_obs=obs, sim=sim)


@dataclass
class WindTunnelResult:
    force: np.ndarray           # mean aerodynamic force, body frame (N)
    torque: np.ndarray          # mean torque about the CoM, body frame (N m)
    power: float                # mean aerodynamic power (W)
    weight: float               # m g (N), for comparison
    induced: np.ndarray | None = None  # mean induced velocity at the wings, body frame (m/s)
    tail_downwash: float = 0.0  # mean multiple of the induced velocity seen by the tail


def wind_tunnel(spec: ModelSpec, command: Command | None = None, airspeed=(0.0, 0.0, 0.0),
                euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), cycles: int = 10,
                seconds: float = 0.1, induced: bool = True,
                settle: float | None = None, aero_model=None,
                governor: bool = True, tail_downwash: float | str = 0.0) -> WindTunnelResult:
    """Hold the body fixed and average the aerodynamic wrench.

    The body moves with constant ``airspeed`` (body frame, same convention as
    ``Observation.airspeed``: forward flight = +x) and angular velocity
    ``omega`` through still air, while the wings flap with ``command``
    (unfiltered). Averages over ``cycles`` wingbeats, or ``seconds`` when not
    flapping, after a settling time (default: 3 wingbeats and at least 0.3 s;
    0.6 s when not flapping; not averaged) in which the induced flow, the membrane billow and the
    governor reach their steady state. The power governor is active, as in
    flight. Gravity is NOT included: compare ``force[2]`` with ``weight``.
    ``induced=False`` switches the induced velocity off (A/B comparisons).
    ``aero_model``: see :class:`Simulation`. ``governor=False`` lifts the
    power governor (offline studies that apply a hardware drive limit of
    their own instead of the 100 W/kg rule; never used for a score).
    ``tail_downwash`` (offline sensitivity, default 0 = free stream at the
    tail, as in flight): the tail surfaces see that multiple of the wings'
    induced velocity (1-2 for a tail inside the wing wake). ``"momentum"``:
    that multiple from the wake of a uniformly loaded actuator disc at the
    tail's position, updated every control period
    (:func:`ornizoo.aero.wake_tail_factor`); the result reports its mean.
    """
    sim = Simulation(spec, induced=induced, aero_model=aero_model)
    if not governor:
        sim._power_limit = math.inf
    if isinstance(tail_downwash, str):
        if tail_downwash != "momentum":
            raise ValueError(f"tail_downwash must be a number or 'momentum', got {tail_downwash!r}")
        sim.aero.tail_downwash_model = "momentum"
    else:
        sim.aero.tail_downwash = float(tail_downwash)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, quat_from_euler(*euler))
    sim.reset(vel=R.reshape(3, 3) @ np.asarray(airspeed, float), euler=euler, omega=omega)
    target = np.clip((command or Command()).to_array(spec.defaults), sim._lo, sim._hi)
    sim._set_filtered_command(target)

    freq = target[C.FREQ]
    if settle is None:
        settle = max(0.3, 3.0 / freq) if freq > 0 else 0.6
    duration = cycles / freq if freq > 0 else seconds
    if freq > 0 and settle > 0:
        settle = math.ceil(settle * freq - 1e-9) / freq      # whole wingbeats
    for n in (max(0, round(settle / sim.dt)), max(1, round(duration / sim.dt))):
        wrench, v_ind = np.zeros(6), np.zeros(3)
        k_tail = 0.0
        energy0 = sim.energy_used
        done = 0
        while done < n:
            chunk = min(sim.substeps, n - done)
            wrench += sim._advance(target, chunk, integrate=False)
            v_ind += sim.induced_velocity * chunk
            k_tail += sim.aero.tail_downwash * chunk
            done += chunk
    return WindTunnelResult(wrench[:3] / n, wrench[3:] / n,
                            (sim.energy_used - energy0) / (n * sim.dt), spec.mass * GRAVITY,
                            v_ind / n, k_tail / n)


def render_gif(entry, path, seconds: float = 2.0, fps: int = 30, slowmo: float | None = None,
               width: int = 640, height: int = 480, task: dict | None = None,
               wind: WindFn | None = None, pos=None, challenge: str | None = None,
               start: float = 0.0, frame_png=None, debug_colors: bool = False) -> int:
    """Render an episode with the model's controller to an animated GIF.

    By default a free flight (``task`` dict, optional ``wind``, no target)
    from ``pos`` (default (0, 0, 20) m, like the challenges). With
    ``challenge="gust"|"soaring"|"agility"`` it renders the real challenge
    episode instead (task, targets, wind, battery; gust seed 1), as
    ``ornizoo view --challenge`` shows it.

    ``seconds`` is simulated time; frames are recorded from ``start`` (s) on,
    the flight before that is simulated but not drawn. ``slowmo`` (default:
    automatic, about 8 frames per wingbeat) slows playback so the flapping is
    visible. The camera follows the fuselage. ``frame_png`` (optional path)
    also saves the middle frame as a PNG, handy to check framing.
    ``debug_colors`` draws the wings flat blue (left) / red (right). Returns the
    number of frames. Raises RuntimeError with an explanation if offscreen
    OpenGL is unavailable.
    """
    try:
        import imageio.v3 as iio
    except ImportError:
        raise RuntimeError("render_gif needs imageio: pip install imageio") from None
    from .challenges import make_episode   # lazy: the challenges import this module
    from .challenges.common import START_POS, EpisodeRunner

    spec = entry.spec
    if slowmo is None:
        slowmo = auto_slowmo(spec, fps)
    episode = make_episode(spec, challenge)
    if challenge in (None, "free"):
        episode.task, episode.wind = dict(task or {}), wind
    runner = EpisodeRunner(entry, episode, pos=START_POS if pos is None else pos)
    sim = runner.sim
    if debug_colors:
        from .visuals import debug_colors as paint
        paint(sim.model)
    try:
        renderer = mujoco.Renderer(sim.model, height=height, width=width)
    except Exception as err:  # noqa: BLE001 - backend errors vary by platform
        raise RuntimeError(
            f"Offscreen OpenGL rendering is unavailable here ({err}). On headless Linux "
            "set MUJOCO_GL=egl or MUJOCO_GL=osmesa; otherwise use `ornizoo view`.") from err
    camera = sim.tracking_camera()
    steps_per_frame = max(1, round(spec.control_rate / (fps * slowmo)))
    frames = []
    ended = False
    with renderer:
        while sim.t < start + seconds and not ended:
            for _ in range(steps_per_frame):
                ended = runner.step()
                if ended:
                    break
            if sim.t + 1e-9 < start:
                continue
            sim.update_visuals()
            renderer.update_scene(sim.data, camera=camera)
            frames.append(renderer.render())
    if not frames:
        raise RuntimeError(f"nothing to render: the flight ended at t = {sim.t:.2f} s")
    iio.imwrite(path, np.stack(frames), duration=1000.0 / fps, loop=0)
    if frame_png is not None:
        iio.imwrite(frame_png, frames[len(frames) // 2])
    return len(frames)


def auto_slowmo(spec: ModelSpec, fps: float) -> float:
    """Slow-motion factor giving about 8 displayed frames per wingbeat."""
    return max(1.0, 8.0 * spec.defaults.freq / fps)
