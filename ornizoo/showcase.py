"""Cinematic showcase renders: real simulated flights in procedural scenery.

A showcase render has three stages:

1. **Record** (:func:`record_flight`): fly an episode with the model's own
   controller, exactly as the challenges do (same start, same loop, same
   wind and battery for a challenge), and keep the fuselage pose at every
   control step and the wing frames at every physics step. Nothing here
   changes or slows down the simulation; the visuals are a pure replay.
2. **Stage** (:func:`build_scene_mjcf`): build a separate, purely visual MJCF
   world: a habitat (:func:`garden_scene`, :func:`pond_scene`,
   :func:`hills_scene`, ...), the aircraft's visual model (the engine's own,
   from :mod:`ornizoo.visuals`; mocap bodies without mass or collision) and the lights. Every mesh and texture is
   generated here with numpy from a seed: no downloaded assets.
3. **Shoot** (:func:`render_clip`): pose the replica from the recording,
   move the camera, render several sub-frames per output frame and average
   them (motion blur, so fast wingbeats do not alias), add aerial
   perspective and depth of field from the depth buffer, grade, and write a
   GIF / WebP / PNG.

The flight is placed in the scene by a pure translation (the challenges
start at (0, 0, 20) m; a garden scene moves that point to flower height).

Command line (from the repository root)::

    python -m ornizoo.showcase models/crow --scene hills --challenge soaring --out crow.gif
    python -m ornizoo.showcase models/hummingbird --scene garden --still hummingbird.png
    python -m ornizoo.showcase --gallery docs/media/showcase   # every README showcase render
    python -m ornizoo.showcase --plain docs/media               # the plain engine GIFs

Adding a habitat: write ``my_scene(spec, seed) -> Scene`` with the
:class:`SceneBuilder` / :class:`MeshBuilder` helpers and the plant functions
(:func:`add_tree`, :func:`add_flower`, ...), then register it in
:data:`SCENES`. The aircraft is the engine's own visual model
(:mod:`ornizoo.visuals`): a model chooses its look with the ``visual:``
block of its ``model.yaml``.

Rendering needs ``imageio`` (``pip install ornithopter-zoo[render]``) and an
offscreen OpenGL context (on headless Linux set ``MUJOCO_GL=egl``).
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from . import visuals
from .challenges.common import START_POS, ControllerError
from .controller import Command
from .sim import Simulation
from .spec import ModelSpec
from .visuals import (MeshBuilder, Palette, _mix, _unit, bezier, fbm, png_bytes,
                      quat_axis, quat_from_to, rotate, smoothstep)

# =====================================================================================
# 1. Recording a real flight
# =====================================================================================


@dataclass
class Recording:
    """Everything needed to replay a flight visually.

    Body pose at every control step (``t``, ``pos``, ``quat``: world frame,
    simulation coordinates) and the wing span/chord unit vectors in the BODY
    frame at every physics step (``wing_t``, ``span``, ``chord``: (M, W, 3)).
    ``overlay`` carries challenge geometry worth drawing (slalom gates, the
    updraft ribbon) and tour timing.
    """

    spec: ModelSpec
    label: str
    t: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    wing_t: np.ndarray
    span: np.ndarray
    chord: np.ndarray
    root: np.ndarray            # (W, 3) wing hinges, body frame
    crashed: bool = False
    overlay: dict = field(default_factory=dict)
    #: Hand span direction after the wrist fold, (M, W, 3) at ``wing_t``
    #: (= ``span`` without a wrist), and the tail fan factor at ``t``.
    hand_span: np.ndarray | None = None
    tail_fan: np.ndarray | None = None

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def body_pose(self, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """Fuselage position and quaternion at time ``tau`` (interpolated)."""
        i = int(np.clip(np.searchsorted(self.t, tau) - 1, 0, len(self.t) - 2))
        w = float(np.clip((tau - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-12), 0.0, 1.0))
        pos = (1 - w) * self.pos[i] + w * self.pos[i + 1]
        q0, q1 = self.quat[i], self.quat[i + 1]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - w) * q0 + w * q1
        return pos, q / np.linalg.norm(q)

    def wing_frames(self, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame (span, chord) of every wing at time ``tau``, interpolated
        between the recorded physics steps (and re-orthonormalised), so
        motion-blur sub-frames sweep smoothly."""
        wt = self.wing_t
        j = int(np.clip(np.searchsorted(wt, tau) - 1, 0, len(wt) - 2))
        w = float(np.clip((tau - wt[j]) / max(wt[j + 1] - wt[j], 1e-12), 0.0, 1.0))
        span = (1 - w) * self.span[j] + w * self.span[j + 1]
        chord = (1 - w) * self.chord[j] + w * self.chord[j + 1]
        span /= np.maximum(np.linalg.norm(span, axis=-1, keepdims=True), 1e-12)
        chord -= np.sum(chord * span, axis=-1, keepdims=True) * span
        chord /= np.maximum(np.linalg.norm(chord, axis=-1, keepdims=True), 1e-12)
        return span, chord

    def moving(self, tau: float) -> tuple[np.ndarray | None, float]:
        """Hand span directions (W, 3) and tail fan factor at ``tau``."""
        hand = None
        if self.hand_span is not None:
            wt = self.wing_t
            j = int(np.clip(np.searchsorted(wt, tau) - 1, 0, len(wt) - 2))
            w = float(np.clip((tau - wt[j]) / max(wt[j + 1] - wt[j], 1e-12), 0.0, 1.0))
            hand = (1 - w) * self.hand_span[j] + w * self.hand_span[j + 1]
            hand /= np.maximum(np.linalg.norm(hand, axis=-1, keepdims=True), 1e-12)
        fan = 1.0 if self.tail_fan is None else float(np.interp(tau, self.t, self.tail_fan))
        return hand, fan

    def pose_sim(self, sim, tau: float) -> None:
        """Set an engine's wing visual snapshot to time ``tau`` (wing frames,
        hand fold, tail fan) before ``sim.update_visuals()``."""
        span, chord = self.wing_frames(tau)
        sim._frames = (span, chord)
        hand, fan = self.moving(tau)
        geo = dict(getattr(sim, "_geo_last", {}) or {})
        geo["span"] = span
        geo["hand_span"] = span if hand is None else hand
        sim._geo_last = geo
        sim._tail_fan = fan

    def smoothed_track(self, times: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian-smoothed position and velocity at ``times`` (for cameras)."""
        dt = float(np.median(np.diff(self.t)))
        n = max(1, int(round(3 * sigma / dt)))
        k = np.exp(-0.5 * (np.arange(-n, n + 1) * dt / max(sigma, 1e-9)) ** 2)
        k /= k.sum()
        padded = np.concatenate([np.repeat(self.pos[:1], n, 0), self.pos,
                                 np.repeat(self.pos[-1:], n, 0)])
        smooth = np.stack([np.convolve(padded[:, a], k, mode="valid") for a in range(3)], 1)
        vel = np.gradient(smooth, self.t, axis=0)
        pos = np.stack([np.interp(times, self.t, smooth[:, a]) for a in range(3)], 1)
        v = np.stack([np.interp(times, self.t, vel[:, a]) for a in range(3)], 1)
        return pos, v


class FreeCourse:
    """No target: the controller holds its start point (or cruises)."""

    def observe_args(self, t):
        return None, {}

    def update(self, t, prev_pos, pos):
        return False


class TourCourse:
    """A showcase course: visit waypoints in turn, hovering ``dwell`` seconds
    at each, moving between them on minimum-jerk paths at about ``speed``
    m/s. ``obs.target`` is the moving point and ``obs.extra["target_vel"]``
    its velocity (the convention of the gust challenge), so any controller
    that tracks a target can fly it. After the last waypoint the tour goes
    back to the first, so it repeats with period :attr:`period` (after
    ``settle`` seconds holding the first point)."""

    def __init__(self, waypoints, dwell: float = 0.6, speed: float = 0.6, settle: float = 1.0):
        self.points = [np.asarray(p, dtype=float) for p in waypoints]
        self.dwell, self.settle = float(dwell), float(settle)
        self.legs = []                      # (t_start, duration, a, b)
        t = 0.0
        for i, a in enumerate(self.points):
            b = self.points[(i + 1) % len(self.points)]
            move = max(0.3, 1.875 * np.linalg.norm(b - a) / max(speed, 1e-6))
            self.legs.append((t + self.dwell, move, a, b))
            t += self.dwell + move
        self.period = t

    def state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if t < self.settle:
            return self.points[0].copy(), np.zeros(3)
        t = (t - self.settle) % self.period
        for t0, dur, a, b in self.legs:
            if t < t0:
                return a.copy(), np.zeros(3)
            if t < t0 + dur:
                s = (t - t0) / dur
                pos = a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)
                vel = (b - a) * (30 * s**2 - 60 * s**3 + 30 * s**4) / dur
                return pos, vel
        return self.points[0].copy(), np.zeros(3)

    def observe_args(self, t):
        pos, vel = self.state(t)
        return pos, {"target_vel": vel}

    def update(self, t, prev_pos, pos):
        return False


def challenge_setup(name: str | None, spec: ModelSpec, seed: int = 0) -> dict:
    """Task, course, wind, battery and default duration of a challenge, built
    from the challenge modules themselves (so a showcase flight is the real
    episode). ``None`` or ``"free"`` is plain free flight."""
    if name in (None, "free"):
        return dict(task={}, course=FreeCourse(), wind=None, battery_J=None,
                    duration=20.0, overlay={})
    if name == "soaring":
        from .challenges import soaring
        from .wind import RibbonUpdraft
        task = soaring.make_task(spec)
        ribbon = RibbonUpdraft.from_dict(task["ridge"])
        return dict(task=task, course=FreeCourse(), wind=ribbon, battery_J=task["battery_J"],
                    duration=soaring.DURATION, overlay={"ribbon": dict(task["ridge"])})
    if name == "agility":
        from .challenges import agility
        course = agility.Slalom(spec.wingspan)
        return dict(task=course.task(), course=course, wind=None, battery_J=None,
                    duration=agility.DURATION,
                    overlay={"gates": course.centres, "gate_radius": course.radius})
    if name == "gust":
        from .challenges import gust
        from .wind import GustField
        course = gust.PaceCourse(float(spec.cruise_speed), gust.fail_radius(spec))
        wind = GustField(seed, calm_time=gust.CALM_TIME, ramp=gust.RAMP, duration=gust.DURATION)
        return dict(task=gust.make_task(spec), course=course, wind=wind, battery_J=None,
                    duration=gust.DURATION, overlay={})
    raise ValueError(f"showcase supports the flights free, tour, soaring, agility and gust, "
                     f"not {name!r}")


def record_flight(entry, challenge: str | None = None, duration: float | None = None,
                  seed: int = 0, tour: TourCourse | None = None) -> Recording:
    """Fly one episode with the model's controller and record it for replay.

    The loop is the one of :func:`ornizoo.challenges.common.fly` (start at
    ``START_POS`` with the launch speed, controller at ``control_rate``, the
    course supplies target/extra and may end the episode, stop on a crash).
    ``tour`` (a :class:`TourCourse`) replaces the challenge course with a
    showcase route.
    """
    spec = entry.spec
    setup = challenge_setup(challenge, spec, seed)
    course = tour if tour is not None else setup["course"]
    task = dict(setup["task"]) if tour is None else {"name": "tour"}
    duration = setup["duration"] if duration is None else duration
    label = "tour" if tour is not None else (challenge or "free")

    sim = Simulation(spec, wind=setup["wind"], battery_J=setup["battery_J"], seed=seed)
    sim.reset(pos=START_POS)
    try:
        controller = entry.make_controller(task)
    except Exception as err:  # noqa: BLE001 - any failure of model code
        raise ControllerError(f"Controller() raised {type(err).__name__}: {err}") from err

    root = np.asarray(sim.kin.root, dtype=float)
    times, pos, quat = [sim.t], [sim.pos], [sim.data.qpos[3:7].copy()]
    span0, chord0 = _wing_frames_from_visuals(sim)
    wing_t, spans, chords = [np.array([sim.t])], [span0[None]], [chord0[None]]
    hands, fans = [_hand_span(sim, span0)[None]], [float(getattr(sim, "_tail_fan", 1.0))]
    dt = spec.physics_dt
    for _ in range(round(duration * spec.control_rate)):
        target, extra = course.observe_args(sim.t)
        command = controller.act(sim.observe(target, extra))
        if command is not None and not isinstance(command, Command):
            raise ControllerError(f"act() returned {type(command).__name__}, not a Command")
        prev, t_before = sim.pos, sim.t
        sim.step(command)
        times.append(sim.t)
        pos.append(sim.pos)
        quat.append(sim.data.qpos[3:7].copy())
        # Wing frames of every physics step, if the engine exposes them;
        # otherwise read the engine's own wing visuals once per control step.
        plan_span = getattr(sim, "_plan_span", None)
        plan_chord = getattr(sim, "_plan_chord", None)
        if plan_span is not None and plan_chord is not None and len(plan_span) > 1:
            n = len(plan_span)
            wing_t.append(t_before + dt * np.arange(1, n + 1))
            spans.append(np.asarray(plan_span))
            chords.append(np.asarray(plan_chord))
            geo = getattr(sim, "_plan_geo", None)
            hands.append(np.asarray(geo["hand_span"]) if geo is not None and "hand_span" in geo
                         and len(geo["hand_span"]) == n else np.asarray(plan_span))
        else:
            s, c = _wing_frames_from_visuals(sim)
            wing_t.append(np.array([sim.t]))
            spans.append(s[None])
            chords.append(c[None])
            hands.append(_hand_span(sim, s)[None])
        fans.append(float(getattr(sim, "_tail_fan", 1.0)))
        if sim.crashed or not np.all(np.isfinite(sim.pos)):
            break
        if course.update(sim.t, prev, sim.pos):
            break
    return Recording(spec=spec, label=label, t=np.array(times), pos=np.array(pos),
                     quat=np.array(quat), wing_t=np.concatenate(wing_t),
                     span=np.concatenate(spans), chord=np.concatenate(chords), root=root,
                     crashed=bool(sim.crashed), overlay=dict(setup["overlay"]),
                     hand_span=np.concatenate(hands), tail_fan=np.array(fans))


def _hand_span(sim, span: np.ndarray) -> np.ndarray:
    """The engine's current hand span directions (W, 3), else ``span``."""
    geo = getattr(sim, "_geo_last", None)
    return np.asarray(geo["hand_span"]) if geo is not None and "hand_span" in geo else span


def _wing_frames_from_visuals(sim: Simulation) -> tuple[np.ndarray, np.ndarray]:
    """Body-frame wing span/chord read back from the engine's wing visuals."""
    sim.update_visuals()
    R = sim.rotation
    span, chord = [], []
    mat = np.zeros(9)
    for i in range(sim.kin.n_wings):
        mujoco.mju_quat2Mat(mat, sim.data.mocap_quat[sim.model.body(f"wing{i}").mocapid[0]])
        basis = R.T @ mat.reshape(3, 3)
        chord.append(basis[:, 0])
        span.append(basis[:, 1])
    return np.array(span), np.array(chord)


# =====================================================================================
# 2. Procedural textures: PNG encoding, noise, sky
# =====================================================================================


@dataclass
class Sky:
    """Sky look shared by all scenes: a vertical gradient, a sun with a warm
    glow, soft procedural clouds and a hazy horizon (matched by the aerial
    perspective of the scenery)."""

    zenith: tuple = (0.30, 0.50, 0.80)
    horizon: tuple = (0.85, 0.85, 0.85)
    ground: tuple = (0.35, 0.38, 0.33)
    sun_elevation: float = 30.0        # degrees above the horizon
    sun_azimuth: float = 200.0         # degrees, 0 = +x, 90 = +y
    sun_colour: tuple = (1.0, 0.90, 0.75)
    clouds: float = 0.35               # cloud cover 0..1

    @property
    def sun_dir(self) -> np.ndarray:
        """Unit vector pointing TO the sun."""
        e, a = math.radians(self.sun_elevation), math.radians(self.sun_azimuth)
        return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])

    def faces(self, rng: np.random.Generator, size: int = 256) -> dict[str, bytes]:
        """The six skybox faces as PNG bytes, keyed by MuJoCo file attribute."""
        c = (np.arange(size) + 0.5) / size * 2 - 1
        A, B = np.meshgrid(c, c)
        one = np.ones_like(A)
        # Face -> direction of texel (column A, row B), measured for MuJoCo's skybox.
        dirs = {"fileright": (one, A, -B), "fileback": (-A, one, -B), "fileleft": (-one, -A, -B),
                "filefront": (A, -one, -B), "fileup": (A, -B, one), "filedown": (A, B, -one)}
        tile = fbm((512, 512), rng, base=3, octaves=6, persistence=0.55)
        return {k: png_bytes(self.colour(np.stack(v, -1), tile)) for k, v in dirs.items()}

    def panorama(self, rng: np.random.Generator, width: int = 1024, height: int = 256) -> np.ndarray:
        """Equirectangular sky (columns = azimuth 0..360 degrees, rows =
        elevation 90..-8 degrees) for :func:`dome_mesh`."""
        az = (np.arange(width) + 0.5) / width * 2 * math.pi
        el = np.radians(90 - (np.arange(height) + 0.5) / height * 98)
        E, A = np.meshgrid(el, az, indexing="ij")
        d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
        return self.colour(d, fbm((512, 512), rng, base=3, octaves=6, persistence=0.55))

    def colour(self, d: np.ndarray, cloud_tile: np.ndarray) -> np.ndarray:
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        z = d[..., 2]
        sky = _mix(self.horizon, self.zenith, np.clip(z, 0, 1) ** 0.4)
        below = _mix(self.horizon, self.ground, smoothstep(0.0, 0.25, -z))
        col = np.where((z >= 0)[..., None], sky, below)
        # Sun: disc and two glows; the wide one also warms the horizon.
        cos = np.clip(d @ self.sun_dir, 0, 1)
        sun = np.asarray(self.sun_colour)
        col = col + sun * (0.35 * cos**8 + 0.5 * cos**64)[..., None]
        col = np.where((cos > 0.9993)[..., None], np.array([1.0, 0.98, 0.92]) * 1.2, col)
        if self.clouds > 0:     # clouds on a plane overhead, lit from the sun side
            h = np.maximum(z, 0.03) + 0.05
            u = (d[..., 0] / h * 0.18) % 1.0
            v = (d[..., 1] / h * 0.18) % 1.0
            n = cloud_tile.shape[0]
            k = cloud_tile[(v * n).astype(int) % n, (u * n).astype(int) % n]
            thr = float(np.quantile(cloud_tile, 1.0 - self.clouds))
            cover = smoothstep(thr - 0.03, thr + 0.10, k) * smoothstep(0.0, 0.12, z) * 0.85
            lit = _mix(np.array([0.95, 0.95, 0.97]), sun, 0.35) * (0.8 + 0.3 * cos[..., None])
            col = _mix(col, lit, cover)
        return np.clip(col, 0, 1)


# =====================================================================================
# 3. Procedural meshes
# =====================================================================================


# The mesh toolkit (Palette, MeshBuilder, loft, quaternion helpers) lives in
# ornizoo.visuals, shared with the engine's own visual models.


# =====================================================================================
# 4. Scene building blocks
# =====================================================================================


@dataclass
class CameraStyle:
    """How the virtual camera moves.

    ``mode="locked"``: a tripod shot framing the whole clip (static
    background, which also keeps GIFs small). ``mode="orbit"``: look at the
    smoothed aircraft from a world azimuth that swings by ``sweep`` degrees
    (a sine over the clip, so it loops). ``mode="follow"``: azimuth relative
    to the direction of travel, easing by ``sweep`` degrees over the clip.
    Distance is ``distance`` wingspans (a minimum for locked shots);
    ``lead`` seconds of velocity are added to the look-at point.
    """

    mode: str = "orbit"
    distance: float = 3.0
    elevation: float = -12.0
    azimuth: float = 120.0
    sweep: float = 25.0
    lead: float = 0.15
    smooth: float = 0.25
    fovy: float = 35.0
    lift: float = 0.0           # look-at offset above the aircraft, in wingspans


@dataclass
class Scene:
    """A habitat, built by a scene function such as :func:`garden_scene`."""

    name: str
    sky: Sky
    anchor: np.ndarray                  # world point where the challenge START_POS lands
    extent: float                       # m, overall size (MuJoCo statistic)
    fog: tuple                          # (start, end) of the aerial perspective, metres
    camera: CameraStyle
    assets: list = field(default_factory=list)      # MJCF <asset> children
    world: list = field(default_factory=list)       # MJCF <worldbody> children
    files: dict = field(default_factory=dict)       # in-memory asset files (PNG, meshes, hfield)
    shadow_size: float = 4.0            # m, size of the sharp-shadow area around the subject
    tour: list | None = None            # waypoints in SCENE coordinates, or None
    default_flight: str = "tour"        # "tour" or a challenge name
    tour_speed: float = 0.6
    tour_dwell: float = 0.6
    dof: float = 0.0                    # depth-of-field strength (0 = off)
    grade: tuple = (1.0, 1.0, 1.0)      # final colour balance multipliers
    sun_intensity: float = 0.9
    fill: tuple = (0.18, 0.22, 0.30)    # cool fill light colour (sky bounce)
    ambient: tuple = (0.22, 0.22, 0.24)
    motes: dict | None = None           # animated updraft particles, see hills_scene
    clip_start: float = 2.0             # simulated time where challenge clips start
    sky_dome: float = 0.0               # m, radius of a reflectable sky dome (0 = skybox only)
    znear: float = 0.005                # m, near clipping plane (depth precision)

    def to_world(self, sim_pos) -> np.ndarray:
        return np.asarray(sim_pos, float) - np.asarray(START_POS) + self.anchor

    def to_sim(self, world_pos) -> np.ndarray:
        return np.asarray(world_pos, float) - self.anchor + np.asarray(START_POS)


class SceneBuilder:
    """Collects scene MJCF: primitives (:meth:`geom`), smooth merged meshes
    by surface (:meth:`layer`), a shared colour :class:`Palette`, textures
    and heightfields. Names carry ``prefix`` so two builders can share a model."""

    #: Surface finishes for :meth:`layer`: (specular, shininess).
    SURFACES = {"matte": (0.08, 0.1), "leaf": (0.25, 0.35), "petal": (0.3, 0.45),
                "glossy": (0.6, 0.7), "bark": (0.05, 0.05)}

    def __init__(self, seed: int = 0, prefix: str = "s"):
        self.rng = np.random.default_rng(seed)
        self.prefix = prefix
        self.assets: list[str] = []
        self.world: list[str] = []
        self.files: dict[str, bytes] = {}
        self.palette = Palette()
        self._layers: dict[str, MeshBuilder] = {}
        self._materials: dict = {}
        self._n = 0

    def uid(self, kind: str) -> str:
        self._n += 1
        return f"{self.prefix}{kind}{self._n}"

    def ramp(self, *colours) -> float:
        return self.palette.ramp(*colours)

    def layer(self, surface: str = "matte") -> MeshBuilder:
        """The merged mesh of all static geometry with this surface finish."""
        if surface not in self._layers:
            self._layers[surface] = MeshBuilder(self.palette)
        return self._layers[surface]

    def material(self, rgba, specular=0.2, shininess=0.2, reflectance=0.0, texture=None,
                 texrepeat=None, emission=0.0) -> str:
        key = (tuple(np.round(rgba, 3)), specular, shininess, reflectance, texture, texrepeat,
               emission)
        if key not in self._materials:
            name = self.uid("mat")
            extra = f' texture="{texture}"' if texture else ""
            if texrepeat:
                extra += f' texrepeat="{texrepeat[0]} {texrepeat[1]}"'
            self.assets.append(
                f'<material name="{name}" rgba="{_f(rgba)}" specular="{specular}" '
                f'shininess="{shininess}" reflectance="{reflectance}" emission="{emission}"{extra}/>')
            self._materials[key] = name
        return self._materials[key]

    def texture2d(self, image: np.ndarray, name: str | None = None) -> str:
        name = name or self.uid("tex")
        self.files[f"{name}.png"] = png_bytes(image)
        self.assets.append(f'<texture name="{name}" type="2d" file="{name}.png"/>')
        return name

    def geom(self, type_: str, material: str, size=None, pos=None, quat=None, fromto=None) -> None:
        self.world.append(_g(type_, material, size, pos, quat, fromto))

    def mesh_asset(self, mesh: MeshBuilder) -> str:
        """Register a mesh (binary, in memory) and return its asset name."""
        name = self.uid("mesh")
        self.files[f"{name}.msh"] = mesh.msh()
        self.assets.append(f'<mesh name="{name}" file="{name}.msh" inertia="shell" '
                           f'maxhullvert="4"/>')
        return name

    def palette_material(self, surface: str, rgba=(1, 1, 1, 1)) -> str:
        if "_palette_tex" not in self.__dict__:
            self._palette_tex = f"{self.prefix}palette"
            self.assets.append(f'<texture name="{self._palette_tex}" type="2d" '
                               f'file="{self._palette_tex}.png"/>')
        spec, shine = self.SURFACES[surface]
        return self.material(rgba, specular=spec, shininess=shine, texture=self._palette_tex)

    def flush(self) -> list[str]:
        """Turn the layers into mesh geoms; returns the geom elements. Call
        once, after all geometry was added (the palette is written here)."""
        out = []
        for surface, mesh in self._layers.items():
            if len(mesh):
                out.append(f'<geom type="mesh" mesh="{self.mesh_asset(mesh)}" '
                           f'material="{self.palette_material(surface)}" contype="0" conaffinity="0"/>')
        self._layers = {}
        if "_palette_tex" in self.__dict__:
            self.files[f"{self._palette_tex}.png"] = png_bytes(self.palette.image())
        return out

    def scene(self, **kwargs) -> Scene:
        self.world += self.flush()
        return Scene(assets=self.assets, world=self.world, files=self.files, **kwargs)


def _f(values, fmt: str = "{:.5g}") -> str:
    return " ".join(fmt.format(v) for v in np.ravel(values))


def _g(type_, material, size=None, pos=None, quat=None, fromto=None) -> str:
    s = f'<geom type="{type_}" material="{material}" contype="0" conaffinity="0"'
    if size is not None:
        s += f' size="{_f(np.atleast_1d(size))}"'
    if fromto is not None:
        s += f' fromto="{_f(fromto)}"'
    if pos is not None:
        s += f' pos="{_f(pos)}"'
    if quat is not None:
        s += f' quat="{_f(quat)}"'
    return s + "/>"


# --- plants and props -------------------------------------------------------------------


def add_tree(b: SceneBuilder, base, height: float, kind: str = "broadleaf",
             tint: float = 0.0) -> None:
    """A tree: tapered, slightly bent trunk with a few branches, and a
    crown of soft noise-displaced lobes shaded darker underneath
    (``kind="conifer"``: a tiered spire instead)."""
    rng = b.rng
    base = np.asarray(base, float)
    tint = round(float(tint) * 4) / 4                   # a few shades: the palette is finite
    green = np.clip(np.array([0.20, 0.34, 0.13]) * (1 + 0.3 * tint), 0, 1)
    crown_ramp = b.ramp(green * 0.35, green * 0.8, green * 1.25 + [0.05, 0.05, 0])
    bark = b.ramp((0.16, 0.12, 0.09), (0.34, 0.26, 0.19))
    lean = rng.normal(0, 0.04, 2) * height
    if kind == "conifer":
        top = base + [lean[0] * 0.3, lean[1] * 0.3, height]
        b.layer("bark").tube(bezier(base - [0, 0, 0.3], base + [0, 0, 0.3 * height], top, 5),
                             np.linspace(0.03, 0.01, 5) * height, bark, sides=7)
        n = 40
        t = np.linspace(0, 1, n)
        tiers = 0.62 + 0.38 * ((t * 5.5) % 1.0) ** 0.6
        radius = 0.24 * height * (1 - t) ** 1.05 * tiers + 0.002 * height
        path = base + np.outer(0.18 + 0.82 * t, [lean[0] * 0.3, lean[1] * 0.3, height])
        b.layer("leaf").tube(path, radius, crown_ramp, t=0.25 + 0.75 * t, sides=12)
        return
    trunk_top = base + [lean[0], lean[1], 0.55 * height]
    mid = base + [0.4 * lean[0] + rng.normal(0, 0.02 * height), 0.4 * lean[1], 0.3 * height]
    b.layer("bark").tube(bezier(base - [0, 0, 0.3], mid, trunk_top, 6),
                         np.linspace(0.045, 0.022, 6) * height, bark, sides=8)
    centre = trunk_top + [0, 0, 0.18 * height]
    for _ in range(int(rng.integers(2, 4))):            # branches into the crown
        d = _unit(np.r_[rng.normal(0, 1, 2), 1.2])
        end = trunk_top + d * 0.3 * height
        b.layer("bark").tube(bezier(trunk_top - [0, 0, 0.08 * height],
                                    trunk_top + d * 0.12 * height, end, 4),
                             np.linspace(0.016, 0.006, 4) * height, bark, sides=6)
    lobes = int(rng.integers(5, 9))
    for k in range(lobes):
        off = rng.normal(0, 1, 3) * [0.17, 0.17, 0.11] * height
        r = height * rng.uniform(0.15, 0.24)
        b.layer("leaf").blob(centre + off, (r, r, 0.85 * r), rng, crown_ramp, subdiv=2,
                             noise=0.12, rot=rng.uniform(0, 6.3),
                             shade=(0.05 + 0.4 * (off[2] / height + 0.25), 0.95))


def add_rock(b: SceneBuilder, pos, size: float, colour=(0.48, 0.46, 0.42)) -> None:
    c = np.round(np.asarray(colour, float) * 20) / 20
    b.layer("matte").blob(pos, (size, size * 0.8, size * 0.55), b.rng,
                          b.ramp(c * 0.55, c, c * 1.15), subdiv=2, noise=0.25, waves=8,
                          rot=b.rng.uniform(0, 6.3), shade=(0.0, 1.0))


def add_grass(b: SceneBuilder, centre, radius: float, count: int, height: float,
              colour=(0.30, 0.46, 0.16), ground: Callable | None = None) -> None:
    """A tuft field of curved, tapered grass blades (dark roots, light tips)."""
    rng = b.rng
    c = np.round(np.asarray(colour, float) * 20) / 20   # a few shades: the palette is finite
    ramps = [b.ramp(c * 0.45, c * k, c * k * 1.3 + [0.06, 0.06, 0]) for k in (0.9, 1.05, 1.2)]
    mesh = b.layer("leaf")
    for _ in range(count):
        r, a = radius * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        p = np.asarray(centre, float) + [r * math.cos(a), r * math.sin(a), 0]
        if ground is not None:
            p[2] = ground(p[0], p[1])
        h = height * rng.uniform(0.5, 1.2)
        d = _unit(np.r_[rng.normal(0, 1, 2), 0])
        lean = rng.uniform(0.1, 0.5) * h
        path = bezier(p, p + [0, 0, 0.6 * h], p + d * lean + [0, 0, h * (1 - 0.15 * lean / h)], 5)
        w = h * rng.uniform(0.025, 0.045) * np.linspace(1, 0.15, 5)
        mesh.ribbon(path, w, np.cross(d, [0, 0, 1]), ramps[int(rng.integers(0, 3))], fold=0.15)


def add_flower(b: SceneBuilder, base, height: float, colour, size: float = 1.0,
               face=None, lean=(0.0, 0.0), leaves: int = 2, petals: int | None = None) -> np.ndarray:
    """A flower: curved stem, arching leaves with a midrib, and a cupped
    blossom of gradient petals (two rings) around a domed centre. ``face``
    points the blossom (default: up, slightly tilted). Returns the blossom
    centre."""
    rng = b.rng
    base = np.asarray(base, float)
    top = base + [lean[0], lean[1], height]
    stem = b.ramp((0.12, 0.25, 0.08), (0.30, 0.50, 0.18))
    path = bezier(base, base + [0.2 * lean[0] + rng.normal(0, 0.01), 0.2 * lean[1], 0.6 * height],
                  top, 8)
    b.layer("leaf").tube(path, np.linspace(0.0042, 0.0028, 8) * size, stem, sides=6)
    leaf = b.ramp((0.10, 0.24, 0.07), (0.24, 0.45, 0.14), (0.36, 0.58, 0.20))
    for k in range(leaves):
        h = rng.uniform(0.12, 0.5) * height
        a = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        p0 = base + [0.2 * lean[0] * h / height, 0.2 * lean[1] * h / height, h]
        L = rng.uniform(0.07, 0.12) * size
        leaf_path = bezier(p0, p0 + d * 0.5 * L + [0, 0, 0.35 * L], p0 + d * L + [0, 0, 0.05 * L], 7)
        w = 0.32 * L * np.sin(np.linspace(0.05, 1, 7) * math.pi) ** 0.8
        b.layer("leaf").ribbon(leaf_path, w, [0, 0, 1], leaf, fold=0.18)
    q = (quat_axis(_unit(np.r_[rng.normal(0, 1, 2), 0]), rng.uniform(0, 0.35)) if face is None
         else quat_from_to([0, 0, 1], face))
    c = np.asarray(colour, float)
    petal = b.ramp(np.clip(c * 0.6 + 0.35, 0, 1), c, c * 0.8)
    n = petals or int(rng.integers(5, 8))
    a0 = rng.uniform(0, 2 * math.pi)
    for ring, (scale, cup, lift) in enumerate(((1.0, 0.35, 0.0), (0.62, 0.7, 0.004))):
        for k in range(n):
            a = a0 + 2 * math.pi * (k + 0.5 * ring) / n
            d = np.array([math.cos(a), math.sin(a), 0.0])
            L = 0.042 * size * scale * rng.uniform(0.9, 1.1)
            local = [d * 0.004 * size + [0, 0, lift],
                     d * 0.5 * L + [0, 0, lift + 0.05 * L],
                     d * L + [0, 0, lift + cup * L]]
            pts = bezier(*[top + rotate(q, p) for p in local], n=6)
            w = 0.5 * L * np.sin(np.linspace(0.12, 0.92, 6) * math.pi) ** 0.6
            b.layer("petal").ribbon(pts, w, rotate(q, [0, 0, 1]), petal, fold=0.08)
    centre = b.ramp((0.45, 0.28, 0.05), (0.98, 0.80, 0.25))
    b.layer("petal").blob(top + rotate(q, [0, 0, 0.004 * size]), np.array([1, 1, 0.6]) * 0.008 * size,
                          rng, centre, subdiv=1, noise=0.1)
    return top


def add_reed(b: SceneBuilder, base, height: float, cattail: bool = False, dry: bool = False) -> None:
    """A reed: a few long, folded, tapering blades arching from one base,
    optionally with a cattail spike."""
    rng = b.rng
    base = np.asarray(base, float)
    green = b.ramp((0.12, 0.20, 0.07), (0.32, 0.46, 0.16), (0.50, 0.58, 0.24))
    straw = b.ramp((0.30, 0.26, 0.14), (0.62, 0.55, 0.32), (0.76, 0.68, 0.42))
    for k in range(int(rng.integers(2, 4))):
        d = _unit(np.r_[rng.normal(0, 1, 2), 0])
        h = height * rng.uniform(0.7, 1.0)
        bend = rng.uniform(0.05, 0.25) * h
        path = bezier(base, base + [0, 0, 0.6 * h], base + d * bend + [0, 0, h - 0.3 * bend], 9)
        w = 0.016 * height ** 0.5 * np.linspace(1, 0.05, 9)
        b.layer("leaf").ribbon(path, w, np.cross(d, [0, 0, 1]),
                               straw if (dry or rng.random() < 0.15) else green, fold=0.3)
    if cattail:
        stalk = base + [0, 0, height * 1.05]
        b.layer("leaf").tube(bezier(base, base + [0, 0, 0.5 * height], stalk, 5), 0.003, green,
                             sides=5)
        head = np.linspace(0, 1, 8)
        prof = 0.011 * np.sin(np.clip(head * 1.1, 0, 1) * math.pi) ** 0.35 + 0.002
        spike = stalk + np.outer(head, [0, 0, 0.13])
        b.layer("matte").tube(spike - [0, 0, 0.17], prof, b.ramp((0.22, 0.13, 0.07),
                                                                   (0.40, 0.25, 0.13)), sides=10)


def add_heightfield(b: SceneBuilder, heights: np.ndarray, size_x: float, size_y: float,
                    colour_map: np.ndarray, pos=(0, 0, 0)) -> None:
    """A MuJoCo heightfield (rows = y from -size_y to +size_y, columns = x)
    textured with ``colour_map`` (same orientation, stretched over it)."""
    h = np.asarray(heights, dtype=np.float32)
    lo, hi = float(h.min()), float(h.max())
    norm = (h - lo) / max(hi - lo, 1e-6)
    name = b.uid("terrain")
    b.files[f"{name}.bin"] = struct.pack("<ii", *norm.shape) + norm.astype("<f4").tobytes()
    b.assets.append(f'<hfield name="{name}" file="{name}.bin" '
                    f'size="{size_x} {size_y} {max(hi - lo, 1e-3)} 0.1"/>')
    tex = b.texture2d(colour_map)
    mat = b.material((1, 1, 1, 1), specular=0.05, shininess=0.05, texture=tex)
    b.world.append(f'<geom type="hfield" hfield="{name}" material="{mat}" contype="0" '
                   f'conaffinity="0" pos="{_f([pos[0], pos[1], pos[2] + lo])}"/>')


def grid_xy(size_x: float, size_y: float, ncol: int, nrow: int):
    x = np.linspace(-size_x, size_x, ncol)
    y = np.linspace(-size_y, size_y, nrow)
    return np.meshgrid(x, y)


def sample_grid(field_: np.ndarray, size_x: float, size_y: float, x, y):
    """Bilinear sample of a heightfield-shaped array at world (x, y)."""
    nrow, ncol = field_.shape
    u = np.clip((np.asarray(x) + size_x) / (2 * size_x) * (ncol - 1), 0, ncol - 1.001)
    v = np.clip((np.asarray(y) + size_y) / (2 * size_y) * (nrow - 1), 0, nrow - 1.001)
    i, j = v.astype(int), u.astype(int)
    fv, fu = v - i, u - j
    return ((field_[i, j] * (1 - fu) + field_[i, j + 1] * fu) * (1 - fv)
            + (field_[i + 1, j] * (1 - fu) + field_[i + 1, j + 1] * fu) * fv)


# =====================================================================================
# 5. Scenes
# =====================================================================================


def garden_scene(spec: ModelSpec | None = None, seed: int = 0) -> Scene:
    """A sunny garden close-up for small hoverers: two feeding flowers in a
    bed of blossoms, grass tufts, a soft hedge with flowering shrubs, a
    wooden fence and trees beyond. Real metres (flowers 0.3-0.8 m tall).
    The tour hovers at one blossom, darts to the other and back."""
    b = SceneBuilder(seed)
    rng = b.rng
    # Feeding blossoms face -x; the aircraft keeps heading +x and hovers in front.
    feeding = [((0.02, 0.0, 0.60), (0.92, 0.18, 0.42)), ((0.21, 0.04, 0.52), (0.80, 0.22, 0.78))]
    tour = [np.array(top) - [0.085, 0.0, 0.005] for top, _ in feeding]
    camera = CameraStyle(mode="locked", distance=3.0, elevation=-4, azimuth=92, fovy=30,
                         lift=0.05)

    n = 512
    k1, k2 = fbm((n, n), rng, base=8, octaves=6), fbm((n, n), rng, base=32, octaves=3)
    lawn = _mix((0.20, 0.36, 0.12), (0.38, 0.52, 0.18), k1 * 0.8 + 0.2 * k2)
    lawn = _mix(lawn, (0.50, 0.48, 0.25), smoothstep(0.62, 0.75, k1) * 0.4)
    lawn *= (0.85 + 0.3 * k2)[..., None]
    ground = b.material((1, 1, 1, 1), specular=0.02, shininess=0.0, texture=b.texture2d(lawn),
                        texrepeat=(8, 8))
    b.geom("plane", ground, size=[60, 60, 1], pos=[0, 0, 0])

    palette = [(0.92, 0.18, 0.42), (0.98, 0.52, 0.14), (0.80, 0.22, 0.78), (0.98, 0.80, 0.22),
               (0.95, 0.36, 0.30), (0.60, 0.38, 0.92), (0.98, 0.92, 0.90)]
    for top, colour in feeding:
        add_flower(b, np.array(top) * [1, 1, 0] + [0.02, 0, 0], top[2], colour, size=1.25,
                   lean=(-0.02, 0.0), face=(-1, 0, 0.45), petals=6)
    for x, y, h, c in [(0.14, 0.22, 0.70, 1), (-0.14, 0.18, 0.48, 4), (0.40, 0.25, 0.62, 5),
                       (-0.30, 0.35, 0.66, 3)]:
        add_flower(b, (x, y, 0), h, palette[c], size=1.15)
    a = math.radians(camera.azimuth)
    to_camera = -np.array([math.cos(a), math.sin(a)])
    middle = 0.5 * (tour[0][:2] + tour[1][:2])
    for _ in range(140):            # the bed, leaving the camera's line of sight clear
        r, a = rng.uniform(0.3, 2.6), rng.uniform(0, 2 * math.pi)
        x, y = 0.1 + r * math.cos(a), r * math.sin(a)
        rel = np.array([x, y]) - middle
        along = rel @ to_camera
        if 0 < along < 2.5 and abs(rel @ [-to_camera[1], to_camera[0]]) < 0.25 + 0.25 * along:
            continue
        add_flower(b, (x, y, 0), rng.uniform(0.25, 0.85), palette[int(rng.integers(0, 7))],
                   size=rng.uniform(0.8, 1.3), lean=rng.normal(0, 0.03, 2),
                   leaves=int(rng.integers(1, 3)))
    for _ in range(26):             # grass tufts
        r, a = rng.uniform(0.2, 3.5), rng.uniform(0, 2 * math.pi)
        add_grass(b, (r * math.cos(a), r * math.sin(a), 0), 0.25, 60, 0.16)
    # Hedge of soft shrubs, some flowering; fence; trees beyond.
    hedge = [b.ramp((0.05, 0.12, 0.04), (0.16, 0.32, 0.11), (0.30, 0.48, 0.18)),
             b.ramp((0.06, 0.14, 0.05), (0.20, 0.36, 0.12), (0.36, 0.52, 0.20))]
    bloom = [b.ramp(np.array(c) * 0.6, c) for c in
             ((0.88, 0.58, 0.78), (0.58, 0.64, 0.92), (0.97, 0.94, 0.88))]
    for k in range(80):
        a = math.radians(95 + 170 * k / 79)
        r = 5.0 + rng.normal(0, 0.25)
        s = rng.uniform(0.4, 0.65)
        p = np.array([r * math.cos(a), r * math.sin(a), s * 0.75])
        b.layer("leaf").blob(p, (s, s, 0.9 * s), rng, hedge[k % 2], subdiv=3, noise=0.12,
                             waves=10, rot=rng.uniform(0, 6.3), shade=(0.0, 1.0))
        if rng.random() < 0.35:
            ramp = bloom[int(rng.integers(0, 3))]
            for _ in range(7):
                q = p + _unit(rng.normal(0, 1, 3) * [1, 1, 0.6] + [0, 0, 0.5]) * s * 0.95
                b.layer("petal").blob(q, (0.07, 0.07, 0.06), rng, ramp, subdiv=1, noise=0.2)
    wood = b.ramp((0.36, 0.26, 0.17), (0.58, 0.44, 0.30))
    posts = [math.radians(115 + 130 * k / 23) for k in range(24)]
    for a in posts:
        x, y = 6.0 * math.cos(a), 6.0 * math.sin(a)
        b.layer("bark").tube([[x, y, 0], [x, y, 1.35], [x, y, 1.42]], [0.045, 0.045, 0.02], wood,
                             sides=6)
    for z in (0.45, 1.1):
        arc = np.array([[6.0 * math.cos(a), 6.0 * math.sin(a), z] for a in
                        np.linspace(posts[0], posts[-1], 60)])
        b.layer("bark").tube(arc, 0.025, wood, sides=6)
    for _ in range(22):
        a = math.radians(rng.uniform(80, 280))
        r = rng.uniform(20, 34)
        add_tree(b, (r * math.cos(a), r * math.sin(a), 0), rng.uniform(6, 10),
                 tint=rng.uniform(-0.3, 0.4))

    sky = Sky(zenith=(0.35, 0.58, 0.88), horizon=(0.90, 0.88, 0.82), ground=(0.4, 0.45, 0.3),
              sun_elevation=38, sun_azimuth=35, sun_colour=(1.0, 0.92, 0.78), clouds=0.3)
    return b.scene(
        name="garden", sky=sky, anchor=tour[0], extent=8.0, fog=(6.0, 40.0), camera=camera,
        shadow_size=2.0, tour=tour, tour_speed=0.9, tour_dwell=0.4, dof=1.5,
        grade=(1.03, 1.0, 0.96), sun_intensity=0.95)


def pond_scene(spec: ModelSpec | None = None, seed: int = 0) -> Scene:
    """A pond at golden hour: still water mirroring the sky (a reflectable
    sky dome), lily pads with blossoms, reed and cattail clumps, grassy banks
    and a treeline in the haze. The aircraft patrols about 0.7 m above the
    water, darting between two hover points."""
    b = SceneBuilder(seed)
    rng = b.rng
    anchor = np.array([0.0, 0.0, 0.7])

    size = 60.0
    xs, ys = grid_xy(size, size, 257, 257)
    r = np.sqrt((xs / 1.3) ** 2 + ys**2)
    noise = fbm(xs.shape, rng, base=6, octaves=5)
    shore = 9.0 + 3.0 * (noise - 0.5)
    h = 0.6 * smoothstep(0.0, 4.0, r - shore) + 2.5 * smoothstep(10, 45, r) * noise - 0.25
    h += 0.4 * (fbm(xs.shape, rng, base=16, octaves=3) - 0.5) * smoothstep(0, 3, r - shore)
    grass = _mix((0.34, 0.42, 0.15), (0.52, 0.52, 0.22), noise)
    colour = _mix(np.array([0.25, 0.22, 0.15]), grass, smoothstep(0.0, 0.25, h))
    add_heightfield(b, h, size, size, colour)

    water_tex = b.texture2d(_mix((0.10, 0.16, 0.16), (0.14, 0.20, 0.18),
                                 fbm((256, 256), rng, base=4, octaves=4)))
    water = b.material((1, 1, 1, 1), specular=0.8, shininess=0.95, reflectance=0.6,
                       texture=water_tex, texrepeat=(4, 4))
    b.geom("plane", water, size=[size, size, 1], pos=[0, 0, 0.0])

    pad_ramps = [b.ramp((0.28, 0.42, 0.14), (0.16, 0.34, 0.10), (0.30, 0.40, 0.16)),
                 b.ramp((0.32, 0.46, 0.16), (0.20, 0.40, 0.12), (0.40, 0.36, 0.14))]
    lily = b.ramp((0.98, 0.95, 0.85), (0.97, 0.80, 0.88), (0.92, 0.55, 0.72))
    for _ in range(150):
        rr, a = 7.5 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        x, y = 1.3 * rr * math.cos(a), rr * math.sin(a)
        if abs(x - 0.15) < 0.55 and abs(y) < 0.35:     # nothing right under the flight
            continue
        s = rng.uniform(0.08, 0.2)
        b.layer("leaf").disc((x, y, 0.006), s, pad_ramps[int(rng.integers(0, 2))], notch=0.5,
                             rim=0.006, angle=rng.uniform(0, 6.3))
        if rng.random() < 0.12:
            top = np.array([x, y, 0.012])
            for ring, (n, L, cup) in enumerate(((10, 0.055, 0.5), (8, 0.04, 1.1))):
                for k in range(n):
                    ang = 2 * math.pi * (k + 0.5 * ring) / n
                    d = np.array([math.cos(ang), math.sin(ang), 0])
                    pts = bezier(top, top + d * 0.5 * L + [0, 0, 0.1 * L], top + d * L + [0, 0, cup * L], 6)
                    w = 0.4 * L * np.sin(np.linspace(0.1, 0.92, 6) * math.pi) ** 0.6
                    b.layer("petal").ribbon(pts, w, [0, 0, 1], lily, fold=0.1)
            b.layer("petal").blob(top + [0, 0, 0.012], (0.012, 0.012, 0.01), rng,
                                  b.ramp((0.8, 0.5, 0.1), (1.0, 0.85, 0.3)), subdiv=1)

    clumps = [(-2.4, 1.6), (2.2, 2.6), (-1.5, -2.6), (3.6, -1.2), (-4.4, -0.5), (0.6, 4.4),
              (5.4, 2.0), (-3.6, 3.8), (1.4, -4.2), (-6.0, 2.6), (6.8, -3.0)]
    for _ in range(16):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(8.5, 11)
        clumps.append((1.3 * rr * math.cos(a), rr * math.sin(a)))
    for cx, cy in clumps:
        for _ in range(int(rng.integers(12, 22))):
            x, y = cx + rng.normal(0, 0.35), cy + rng.normal(0, 0.35)
            add_reed(b, (x, y, -0.05), rng.uniform(0.8, 1.7), cattail=rng.random() < 0.3)
    bank = lambda x, y: float(sample_grid(h, size, size, x, y))   # noqa: E731
    for _ in range(40):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(9.5, 14)
        add_grass(b, (1.3 * rr * math.cos(a), rr * math.sin(a), 0), 1.0, 70, 0.35,
                  colour=(0.40, 0.46, 0.18), ground=bank)
    for _ in range(170):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(40, 70)
        x, y = 1.2 * rr * math.cos(a), rr * math.sin(a)
        add_tree(b, (x, y, bank(x, y) - 0.1), rng.uniform(6, 12),
                 kind="conifer" if rng.random() < 0.4 else "broadleaf", tint=rng.uniform(-0.4, 0.3))

    sky = Sky(zenith=(0.30, 0.42, 0.66), horizon=(0.98, 0.72, 0.46), ground=(0.3, 0.3, 0.25),
              sun_elevation=13, sun_azimuth=170, sun_colour=(1.0, 0.70, 0.40), clouds=0.4)
    tour = [anchor.copy(), anchor + [0.32, 0.05, -0.06]]
    return b.scene(
        name="pond", sky=sky, anchor=anchor, extent=30.0, fog=(25.0, 110.0), sky_dome=140.0,
        camera=CameraStyle(mode="locked", distance=1.6, elevation=-6, azimuth=110, fovy=34),
        shadow_size=3.0, tour=tour, tour_speed=0.8, tour_dwell=0.35, dof=0.5,
        grade=(1.05, 0.98, 0.9), sun_intensity=1.0, fill=(0.15, 0.18, 0.28))


def hills_scene(spec: ModelSpec | None = None, seed: int = 0) -> Scene:
    """Open rolling hills for gliders and birds: a grassy ridge that follows
    the soaring challenge's updraft ribbon (ridge lift made visible), rock
    outcrops, scattered trees, higher hills fading into the haze.
    Simulation coordinates are kept as they are (ground at z = 0)."""
    from .challenges.soaring import RIDGE

    b = SceneBuilder(seed)
    rng = b.rng
    sx, sy, x0 = 520.0, 320.0, 300.0          # terrain half-sizes and x centre
    xs, ys = grid_xy(sx, sy, 513, 321)
    xs = xs + x0
    amp, lam = RIDGE["amplitude"], RIDGE["wavelength"]
    yc = amp * np.sin(2 * np.pi * xs / lam)
    n1 = fbm(xs.shape, rng, base=5, octaves=6)
    n2 = fbm(xs.shape, rng, base=12, octaves=4)
    d = ys - (yc - 18.0)                      # the ridge sits just upwind of the ribbon
    ridge = 13.0 * np.exp(-((d / 34.0) ** 2)) * (0.85 + 0.3 * n2)
    far = 70.0 * smoothstep(110, 300, np.abs(ys)) * (0.5 + n1)
    h = ridge + 9.0 * (n1 - 0.45) + far - 4.0 * np.exp(-(((ys - 70) / 30) ** 2))
    h = np.minimum(h, 16.0 + far)             # keep the flight corridor clear
    # Colour map at twice the terrain resolution: lush valleys, dry crests,
    # rock on steep ground, fine grass mottling and a little baked shading.
    cx, cy = grid_xy(sx, sy, 1024, 640)
    H, N1, N2 = (sample_grid(a, sx, sy, cx, cy) for a in (h, n1, n2))
    fine = fbm(H.shape, rng, base=64, octaves=3)
    gy, gx = np.gradient(H, 2 * sy / 639, 2 * sx / 1023)
    slope = np.sqrt(gx**2 + gy**2)
    col = _mix((0.20, 0.36, 0.12), (0.58, 0.55, 0.27),
               np.clip((H - 2) / 18 + 0.5 * (N2 - 0.5) + 0.3 * (fine - 0.5), 0, 1))
    col = _mix(col, (0.47, 0.45, 0.40), smoothstep(0.38, 0.6, slope + 0.25 * (N1 - 0.5)))
    col *= (0.78 + 0.3 * N2 + 0.18 * fine)[..., None]
    lap = H - 0.25 * (np.roll(H, 4, 0) + np.roll(H, -4, 0) + np.roll(H, 4, 1) + np.roll(H, -4, 1))
    col *= np.clip(1.0 + 0.06 * lap, 0.8, 1.15)[..., None]
    add_heightfield(b, h, sx, sy, np.clip(col, 0, 1), pos=(x0, 0, 0))

    def ground(x, y):
        return float(sample_grid(h, sx, sy, x - x0, y))

    clump_noise = fbm((64, 64), rng, base=4, octaves=3)
    placed = 0
    while placed < 380:
        x, y = rng.uniform(-150, 750), rng.uniform(-220, 220)
        u, v = int((x + 150) / 900 * 63), int((y + 220) / 440 * 63)
        on_ridge = abs(y - (amp * math.sin(2 * math.pi * x / lam) - 18)) < 25
        if rng.random() > clump_noise[v, u] ** 2 * (0.35 if on_ridge else 1.0):
            continue
        add_tree(b, (x, y, ground(x, y) - 0.2), rng.uniform(6, 13),
                 kind="conifer" if rng.random() < 0.35 else "broadleaf", tint=rng.uniform(-0.4, 0.4))
        placed += 1
    for _ in range(70):
        x = rng.uniform(-50, 700)
        y = amp * math.sin(2 * math.pi * x / lam) - 18 + rng.normal(0, 12)
        s = rng.uniform(1.0, 4.0)
        add_rock(b, (x, y, ground(x, y) + 0.1 * s), s)

    sky = Sky(zenith=(0.28, 0.45, 0.75), horizon=(0.92, 0.80, 0.64), ground=(0.4, 0.4, 0.35),
              sun_elevation=22, sun_azimuth=-120, sun_colour=(1.0, 0.82, 0.58), clouds=0.45)
    return b.scene(
        name="hills", sky=sky, anchor=np.array(START_POS, float), extent=300.0,
        fog=(60.0, 520.0),
        camera=CameraStyle(mode="follow", distance=1.5, elevation=-2, azimuth=105, sweep=50,
                           lead=0.0, smooth=0.3, fovy=40),
        shadow_size=30.0, default_flight="soaring", grade=(1.04, 1.0, 0.94), sun_intensity=1.0,
        motes={"count": 60, "radius": 10.0, "size": 0.012}, clip_start=0.6, znear=0.1)


#: Registry of habitats: name -> scene function ``f(spec, seed) -> Scene``.
SCENES: dict[str, Callable[..., Scene]] = {
    "garden": garden_scene,
    "pond": pond_scene,
    "hills": hills_scene,
}

# =====================================================================================
# 6. The aircraft replica
# =====================================================================================


def aircraft_xml(b: SceneBuilder, spec: ModelSpec) -> list[str]:
    """Mocap bodies of the showcase replica: ``craft`` (the fuselage) and
    ``wing{i}`` (one per wing, engine order), drawn with the engine's own
    visual model (:mod:`ornizoo.visuals`, the model's ``visual:`` block)."""
    vis = visuals.build(spec)
    b.assets.append(vis.assets)
    b.files.update(vis.files)
    bodies = [f'<body name="craft" mocap="true">{vis.body}</body>']
    bodies += [f'<body name="wing{i}" mocap="true">{geoms}</body>' for i, geoms in enumerate(vis.wings)]
    bodies += [f'<body name="hand{i}" mocap="true">{geoms}</body>'
               for i, geoms in enumerate(vis.hands) if geoms]
    bodies += [f'<body name="tail{k}" mocap="true">{geoms}</body>' for k, geoms in enumerate(vis.tail)]
    return bodies


# =====================================================================================
# 7. Assembling and shooting
# =====================================================================================


def build_scene_mjcf(scene: Scene, spec: ModelSpec, recording: Recording | None = None,
                     seed: int = 0) -> tuple[str, dict]:
    """MJCF string and in-memory asset files of ``scene`` with ``spec``'s
    replica (and the overlays of ``recording``, if given)."""
    b = SceneBuilder(seed + 7, prefix="c")
    craft = aircraft_xml(b, spec)
    extras = []
    overlay = recording.overlay if recording is not None else {}
    if "gates" in overlay:                              # agility: glowing rings
        glow = b.material((1.0, 0.75, 0.25, 0.85), emission=0.8, specular=0)
        rad = overlay["gate_radius"]
        for centre in overlay["gates"][:40]:
            c = scene.to_world(centre)
            a = np.linspace(0, 2 * math.pi, 49)
            ring = MeshBuilder()
            ring.tube(c + rad * np.stack([np.zeros_like(a), np.cos(a), np.sin(a)], 1),
                      0.025 * rad, sides=8, caps=False)
            extras.append(f'<geom type="mesh" mesh="{b.mesh_asset(ring)}" material="{glow}" '
                          f'contype="0" conaffinity="0"/>')
    if scene.motes and "ribbon" in overlay:
        mote = b.material((1.0, 0.93, 0.75, 0.3), emission=0.7, specular=0)
        for k in range(scene.motes["count"]):          # short vertical streaks: rising air
            extras.append(f'<body name="mote{k}" mocap="true">'
                          f'{_g("capsule", mote, [scene.motes["size"], 6 * scene.motes["size"]])}'
                          f'</body>')
    extras += b.flush()

    sky = scene.sky
    files = dict(scene.files)
    files.update(b.files)
    files.update({f"sky_{k}.png": v for k, v in sky.faces(np.random.default_rng(seed + 3)).items()})
    if scene.sky_dome > 0:
        # MuJoCo mirrors geometry but not the skybox: a dome mesh with
        # inward faces gives reflective water a sky to reflect.
        verts, faces, uv = dome_mesh(scene.sky_dome)
        files["sky_dome.png"] = png_bytes(sky.panorama(np.random.default_rng(seed + 3)))
        b.assets.append('<texture name="skydome" type="2d" file="sky_dome.png"/>'
                        '<material name="skydome" texture="skydome" emission="1" specular="0" '
                        'shininess="0" rgba="0.82 0.82 0.82 1"/>'
                        f'<mesh name="skydome" vertex="{_f(verts)}" face="{_f(faces, "{:d}")}" '
                        f'texcoord="{_f(uv)}" inertia="shell"/>')
        extras.append(f'<geom type="mesh" mesh="skydome" material="skydome" contype="0" '
                      f'conaffinity="0" pos="{_f(scene.anchor * [1, 1, 0])}"/>')
    sky_attr = " ".join(f'{k}="sky_{k}.png"' for k in SKY_FACES)
    sun = -sky.sun_dir
    fill = sky.sun_dir * [1, 1, 0] + [0, 0, -0.6]       # from the opposite side
    E = scene.extent
    si = scene.sun_intensity
    xml = f"""<mujoco model="showcase-{scene.name}-{spec.name}">
  <compiler inertiafromgeom="false"/>
  <statistic extent="{E}" center="{_f(scene.anchor)}"/>
  <visual>
    <global offwidth="2560" offheight="1440" fovy="{scene.camera.fovy}"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="{scene.znear / E:.3g}" zfar="6" haze="0.35"
         shadowclip="{scene.shadow_size / E:.4g}" shadowscale="1"/>
    <rgba haze="{_f(sky.horizon)} 1"/>
    <headlight ambient="{_f(scene.ambient)}" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <asset>
    <texture type="skybox" {sky_attr}/>
    {''.join(scene.assets)}
    {''.join(b.assets)}
  </asset>
  <worldbody>
    <body name="sunrig" mocap="true">
      <light name="sun" directional="true" castshadow="true" pos="{_f(-sun * 0.5 * E)}"
             dir="{_f(sun)}" diffuse="{_f(np.asarray(sky.sun_colour) * si)}"
             specular="{_f(np.asarray(sky.sun_colour) * 0.4)}"/>
    </body>
    <light name="fill" directional="true" castshadow="false" pos="0 0 50" dir="{_f(fill)}"
           diffuse="{_f(scene.fill)}" specular="0 0 0"/>
    {''.join(scene.world)}
    {''.join(craft)}
    {''.join(extras)}
  </worldbody>
</mujoco>"""
    return xml, files


SKY_FACES = ("fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")


def dome_mesh(radius: float, n_az: int = 64, n_el: int = 20):
    """Inward-facing hemisphere (from 8 degrees below the horizon to the
    zenith) with panorama texture coordinates. Returns (vertices, faces, uv)."""
    el = np.radians(np.linspace(-8, 90, n_el + 1))
    az = np.linspace(0, 2 * math.pi, n_az + 1)          # duplicated seam column
    E, A = np.meshgrid(el, az, indexing="ij")
    v = radius * np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    uv = np.stack([A / (2 * math.pi), 1 - (E - el[0]) / (el[-1] - el[0])], -1)
    faces = []
    w = n_az + 1
    for j in range(n_el):
        for i in range(n_az):
            a, b_, c, d = j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i
            faces += [(a, c, b_), (a, d, c)]
    return v.reshape(-1, 3), np.array(faces), uv.reshape(-1, 2)


def compile_scene(scene: Scene, spec: ModelSpec, recording: Recording | None = None,
                  seed: int = 0) -> mujoco.MjModel:
    """Compile the showcase world (no rendering)."""
    xml, files = build_scene_mjcf(scene, spec, recording, seed)
    return mujoco.MjModel.from_xml_string(xml, files)


@dataclass
class Shot:
    """Timing of a clip: ``start`` (simulated s), ``seconds`` of output at
    ``fps``, ``speed`` simulated seconds per output second (0.25 = 4x slow
    motion), ``blur`` sub-frames per frame spread over ``shutter`` of the
    frame interval, ``loop_fade`` seconds of cross-fade so the GIF loops.
    The camera move is periodic over ``cycle`` simulated seconds from
    ``cycle_start`` (default: the clip itself), so a still taken from the
    middle of a clip uses the clip's camera."""

    start: float = 2.0
    seconds: float = 5.0
    fps: float = 25.0
    speed: float = 0.25
    blur: int = 6
    shutter: float = 0.6
    loop_fade: float = 0.5
    cycle: float | None = None
    cycle_start: float | None = None

    def still(self, at: float = 0.5) -> "Shot":
        """A one-frame shot at fraction ``at`` of this clip, same camera."""
        return Shot(start=self.start + at * self.seconds * self.speed, seconds=1 / self.fps,
                    fps=self.fps, speed=self.speed, blur=self.blur, shutter=self.shutter,
                    loop_fade=0, cycle=self.seconds * self.speed, cycle_start=self.start)


class Stage:
    """A compiled showcase world plus the camera logic for one recording."""

    def __init__(self, scene: Scene, recording: Recording, seed: int = 0):
        self.scene, self.rec, self.spec = scene, recording, recording.spec
        self.model = compile_scene(scene, recording.spec, recording, seed)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._craft = m.body("craft").mocapid[0]
        self._wings = [m.body(f"wing{i}").mocapid[0] for i in range(len(recording.root))]
        self._vis = visuals.build(recording.spec)
        self._moving = {name: m.body(name).mocapid[0] for name in
                        [f"hand{i}" for i, g in enumerate(self._vis.hands) if g]
                        + [f"tail{k}" for k in range(len(self._vis.tail))]}
        self._sun = m.body("sunrig").mocapid[0]
        self._motes = ([m.body(f"mote{k}").mocapid[0] for k in range(scene.motes["count"])]
                       if _has_body(m, "mote0") else [])
        self._mote_seed = np.random.default_rng(seed + 11).random((len(self._motes), 3))
        self.aspect = 16 / 9                            # set by render_clip
        self._rot = np.zeros(9)

    def pose(self, tau: float) -> np.ndarray:
        """Put the replica (and animated extras) at simulated time ``tau``;
        returns the aircraft's world position."""
        rec, d = self.rec, self.data
        pos, q = rec.body_pose(tau)
        pos = self.scene.to_world(pos)
        mujoco.mju_quat2Mat(self._rot, q)
        R = self._rot.reshape(3, 3)
        d.mocap_pos[self._craft] = pos
        d.mocap_quat[self._craft] = q
        span, chord = rec.wing_frames(tau)
        wq = np.zeros(4)
        for i, mid in enumerate(self._wings):
            basis = np.column_stack((chord[i], span[i], np.cross(chord[i], span[i])))
            d.mocap_pos[mid] = pos + R @ rec.root[i]
            mujoco.mju_mat2Quat(wq, (R @ basis).ravel())
            d.mocap_quat[mid] = wq
        if self._moving:
            hand, fan = rec.moving(tau)
            for name, p, rot in visuals.moving_part_poses(
                    self._vis, pos, R, rec.root, span, chord, span if hand is None else hand, fan):
                d.mocap_pos[self._moving[name]] = p
                mujoco.mju_mat2Quat(wq, rot.ravel())
                d.mocap_quat[self._moving[name]] = wq
        if self._motes:
            self._pose_motes(tau, pos)
        return pos

    def _pose_motes(self, tau: float, centre: np.ndarray) -> None:
        """Updraft motes: tracers inside the ribbon around the aircraft,
        rising at the ribbon's local vertical wind (wrapped in a box that
        travels with the aircraft so the clip always shows some)."""
        rib = self.rec.overlay["ribbon"]
        rad = self.scene.motes["radius"]
        for k, mid in enumerate(self._motes):
            s = self._mote_seed[k]
            x = centre[0] + ((s[0] * 2 * rad - centre[0]) % (2 * rad)) - rad
            yc = rib["amplitude"] * math.sin(2 * math.pi * x / rib["wavelength"])
            y = yc + (s[1] - 0.5) * 2 * rib["width"]
            w = rib["peak"] * math.exp(-(((y - yc) / rib["width"]) ** 2))
            z = centre[2] - rad + ((s[2] * 2 * rad + w * tau - centre[2]) % (2 * rad))
            self.data.mocap_pos[mid] = (x, y, z)

    def camera(self, times: np.ndarray, clip_u: np.ndarray,
               window: tuple[float, float] | None = None) -> list[mujoco.MjvCamera]:
        """Camera for each time (``clip_u`` in [0, 1] = position in the
        camera cycle; ``window`` = simulated time span of the whole clip, used
        by the locked-off camera to frame the entire flight)."""
        style, scene = self.scene.camera, self.scene
        b = self.spec.wingspan
        pos, vel = self.rec.smoothed_track(times, style.smooth)
        pos = scene.to_world(pos)
        if style.mode == "locked":
            w0, w1 = window if window is not None else (times[0], times[-1])
            track, _ = self.rec.smoothed_track(np.linspace(w0, w1, 60), style.smooth)
            track = scene.to_world(track)
            centre = 0.5 * (track.min(0) + track.max(0))
            pos[:] = centre
            vel[:] = 0.0
            locked_distance = self._frame_distance(track - centre, style, b)
        cams = []
        for k, u in enumerate(clip_u):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = pos[k] + style.lead * vel[k] + [0, 0, style.lift * b]
            if style.mode == "locked":
                cam.azimuth, cam.elevation = style.azimuth, style.elevation
                cam.distance = locked_distance
            else:
                if style.mode == "follow":
                    heading = (math.degrees(math.atan2(vel[k][1], vel[k][0]))
                               if np.linalg.norm(vel[k][:2]) > 0.2 else 0.0)
                    ease = 0.5 - 0.5 * math.cos(math.pi * u)
                    cam.azimuth = heading + style.azimuth + style.sweep * (ease - 0.5)
                else:
                    cam.azimuth = style.azimuth + style.sweep * math.sin(2 * math.pi * u)
                cam.elevation = style.elevation + 3.0 * math.sin(2 * math.pi * u + 1.0)
                cam.distance = style.distance * b * (1 + 0.06 * math.sin(2 * math.pi * u + 2.0))
            cams.append(cam)
        return cams

    def _frame_distance(self, offsets: np.ndarray, style: CameraStyle, b: float) -> float:
        """Distance at which a locked camera keeps the whole flight (plus a
        margin) in frame, and at least ``style.distance`` wingspans."""
        a, e = math.radians(style.azimuth), math.radians(style.elevation)
        view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = _unit(np.cross(view, [0.0, 0.0, 1.0]))
        up = np.cross(right, view)
        tan_v = math.tan(math.radians(style.fovy) / 2)
        tan_h = tan_v * self.aspect
        half_w = np.abs(offsets @ right).max() + 0.6 * b
        half_h = np.abs(offsets @ up).max() + 0.45 * b
        return max(style.distance * b, half_w / tan_h, half_h / tan_v)


def _has_body(model, name: str) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0


def render_clip(stage: Stage, shot: Shot, width: int = 640, height: int = 360,
                supersample: int = 1, progress: bool = False) -> list[np.ndarray]:
    """Render a clip: list of (height, width, 3) uint8 frames."""
    n_out = max(1, int(round(shot.seconds * shot.fps)))
    n_fade = int(round(shot.loop_fade * shot.fps)) if shot.loop_fade > 0 else 0
    n = n_out + n_fade
    frame_dt = shot.speed / shot.fps
    t_frames = shot.start + frame_dt * np.arange(n)
    if t_frames[-1] > stage.rec.t_end:
        raise ValueError(f"the flight ends at t = {stage.rec.t_end:.2f} s (crash or course end); "
                         f"the shot needs {t_frames[-1]:.2f} s")
    W, H = width * supersample, height * supersample
    stage.aspect = width / height
    zfar = stage.model.vis.map.zfar * stage.model.stat.extent
    offsets = ((np.arange(shot.blur) + 0.5) / shot.blur - 0.5) * shot.shutter * frame_dt
    cycle = shot.cycle or n_out * frame_dt
    cycle_start = shot.start if shot.cycle_start is None else shot.cycle_start
    frames = []
    with mujoco.Renderer(stage.model, height=H, width=W) as renderer:
        flags = renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        flags[mujoco.mjtRndFlag.mjRND_FOG] = 0     # it would hide the sky: see aerial_perspective
        flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
        flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
        for f in range(n):
            acc = np.zeros((H, W, 3), np.float32)
            times = t_frames[f] + offsets
            cams = stage.camera(times, ((times - cycle_start) / cycle) % 1.0,
                                (cycle_start, cycle_start + cycle))
            for tau, cam in zip(times, cams):
                stage.pose(tau)
                stage.data.mocap_pos[stage._sun] = np.asarray(cam.lookat)   # shadows follow
                mujoco.mj_kinematics(stage.model, stage.data)
                mujoco.mj_camlight(stage.model, stage.data)
                renderer.update_scene(stage.data, camera=cam)
                acc += renderer.render()
            img = acc / len(times)
            # One depth pass (middle sub-frame) drives aerial perspective and focus.
            mid = len(times) // 2
            stage.pose(times[mid])
            mujoco.mj_kinematics(stage.model, stage.data)
            renderer.enable_depth_rendering()
            renderer.update_scene(stage.data, camera=cams[mid])
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            img = aerial_perspective(img, depth, stage.scene, zfar)
            if stage.scene.dof > 0:
                img = depth_of_field(img, depth, cams[mid].distance, stage.scene.dof)
            img = grade(img, stage.scene.grade)
            if supersample > 1:
                img = img.reshape(height, supersample, width, supersample, 3).mean((1, 3))
            frames.append(np.clip(img + 0.5, 0, 255).astype(np.uint8))
            if progress:
                print(f"\r  frame {f + 1}/{n}", end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return loop_crossfade(frames, n_fade)


def loop_crossfade(frames: list[np.ndarray], n_fade: int) -> list[np.ndarray]:
    """Cross-fade the extra ``n_fade`` frames at the end into the start, so
    the returned ``len(frames) - n_fade`` frames loop seamlessly."""
    if n_fade <= 0:
        return frames
    n = len(frames) - n_fade
    out = list(frames[n_fade:n + n_fade])
    for k in range(n - n_fade, n):
        a = (k - (n - n_fade) + 1) / (n_fade + 1)
        out[k] = ((1 - a) * frames[k + n_fade].astype(np.float32)
                  + a * frames[k + n_fade - n].astype(np.float32) + 0.5).astype(np.uint8)
    return out


def aerial_perspective(img: np.ndarray, depth: np.ndarray, scene: Scene, zfar: float) -> np.ndarray:
    """Distance haze from the depth buffer: blend towards the horizon colour
    between ``scene.fog[0]`` and ``scene.fog[1]`` metres. Sky pixels (far
    plane or sky dome) are left alone, unlike MuJoCo's fog which covers the sky."""
    start, end = scene.fog
    a = np.clip((depth - start) / max(end - start, 1e-6), 0.0, 1.0) ** 0.8 * 0.85
    a[depth > 0.98 * zfar] = 0.0
    if scene.sky_dome > 0:
        a[depth > 0.8 * scene.sky_dome] = 0.0
    haze = np.asarray(scene.sky.horizon, np.float32) * 255.0
    return img * (1 - a[..., None]) + haze * a[..., None]


def _box_blur(img: np.ndarray, r: int) -> np.ndarray:
    if r < 1:
        return img
    out = img
    for axis in (0, 1):
        pad = [(r + 1, r) if a == axis else (0, 0) for a in range(img.ndim)]
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float32)
        hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
        out = (hi - lo) / (2 * r + 1)
    return out


def depth_of_field(img: np.ndarray, depth: np.ndarray, focus: float, strength: float) -> np.ndarray:
    """Cheap depth of field: blend towards a blurred copy by the circle of
    confusion |1/focus - 1/depth| (thin-lens behaviour)."""
    r = max(1, int(img.shape[0] / 180))
    blur = _box_blur(_box_blur(img, r), r)
    coc = np.abs(1.0 / focus - 1.0 / np.maximum(depth, 1e-3)) * focus
    a = np.clip(strength * 1.6 * coc, 0, 1)[..., None]
    return img * (1 - a) + blur * a


def grade(img: np.ndarray, balance=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Gentle filmic grade: colour balance, soft S-curve, vignette."""
    x = np.clip(img / 255.0 * np.asarray(balance, np.float32), 0, 1)
    x = x + 0.12 * (x - x * x) * (2 * x - 0.3)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    x *= (1 - 0.18 * np.clip(r2 - 0.3, 0, None))[..., None]
    return x * 255.0


# =====================================================================================
# 8. Writing files
# =====================================================================================


def _pil():
    try:
        import imageio.v3  # noqa: F401  (the documented optional dependency; brings Pillow)
        from PIL import Image
    except ImportError:
        raise RuntimeError("showcase renders need imageio (and Pillow): "
                           "pip install 'ornithopter-zoo[render]'") from None
    return Image


def save_gif(frames: list[np.ndarray], path, fps: float, colors: int = 256,
             max_bytes: int | None = None, focus: bool = False) -> int:
    """Write an animated GIF with one global palette (no flicker; static
    regions stay identical between frames, which GIF stores cheaply). If the
    file exceeds ``max_bytes``, retry with fewer colours, then smaller frames.
    ``focus`` weights the palette towards the middle of the frame (a
    tracked subject).
    Returns the file size in bytes."""
    Image = _pil()
    path = Path(path)
    scale = 1.0
    while True:
        imgs = [Image.fromarray(f) for f in frames]
        if scale < 1.0:
            w, h = imgs[0].size
            size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
            imgs = [im.resize(size, Image.LANCZOS) for im in imgs]
        picks = [np.asarray(im) for im in imgs[:: max(1, len(imgs) // 12)]]
        if focus:       # the subject is near the centre: give its colours more weight
            h, w = picks[0].shape[:2]
            picks += [p[h // 4: 3 * h // 4, w // 4: 3 * w // 4] for p in picks] * 3
            picks = [np.pad(p, ((0, 0), (0, w - p.shape[1]), (0, 0)), mode="edge") for p in picks]
        sample = np.concatenate(picks, 0)
        palette = Image.fromarray(sample).quantize(colors, method=Image.Quantize.MEDIANCUT)
        out = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in imgs]
        out[0].save(path, save_all=True, append_images=out[1:], duration=int(round(1000 / fps)),
                    loop=0, optimize=False, disposal=1)
        size = path.stat().st_size
        if max_bytes is None or size <= max_bytes:
            return size
        if colors > 96:
            colors = int(colors * 0.75)
        elif scale > 0.6:
            scale *= 0.9
        else:
            return size


def save_webp(frames: list[np.ndarray], path, fps: float, quality: int = 82) -> int:
    """Animated WebP (much smaller and smoother than GIF; GitHub shows it)."""
    Image = _pil()
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(round(1000 / fps)),
                 loop=0, quality=quality, method=4)
    return Path(path).stat().st_size


def save_png(frame: np.ndarray, path) -> int:
    Path(path).write_bytes(png_bytes(frame))
    return Path(path).stat().st_size


# =====================================================================================
# 9. High-level API, gallery and command line
# =====================================================================================


def prepare(entry, scene: str | Scene = "garden", challenge: str | None = None,
            seed: int = 0, duration: float | None = None) -> Stage:
    """Fly and stage: record the flight that ``scene`` asks for (its tour,
    or ``challenge``), and compile the showcase world around it."""
    sc = SCENES[scene](entry.spec, seed) if isinstance(scene, str) else scene
    flight = challenge or sc.default_flight
    if flight == "tour":
        if not sc.tour:
            raise ValueError(f"scene {sc.name!r} has no tour; choose a challenge")
        tour = TourCourse([sc.to_sim(p) for p in sc.tour], dwell=sc.tour_dwell,
                          speed=sc.tour_speed)
        rec = record_flight(entry, tour=tour, duration=duration or tour.settle + 2 * tour.period + 1)
        rec.overlay.update(tour_period=tour.period, tour_settle=tour.settle)
    else:
        rec = record_flight(entry, flight, duration=duration, seed=seed)
    return Stage(sc, rec, seed)


def default_shot(stage: Stage, seconds: float = 6.0, fps: float = 25.0, **overrides) -> Shot:
    """A good clip for this stage: exactly one tour period (so the loop
    closes on itself) after one period of warm-up; for challenges,
    ``scene.clip_start`` onwards at real time (slow motion for hoverers)."""
    rec = stage.rec
    if "tour_period" in rec.overlay:
        period = rec.overlay["tour_period"]
        shot = Shot(start=rec.overlay["tour_settle"] + period, seconds=seconds, fps=fps,
                    speed=period / seconds)
    else:
        speed = 1.0 if stage.spec.cruise_speed > 0 else 0.3
        shot = Shot(start=stage.scene.clip_start, seconds=seconds, fps=fps, speed=speed)
    for k, v in overrides.items():
        setattr(shot, k, v)
    return shot


@dataclass
class GalleryItem:
    """One model of the README gallery."""

    model: str                  # folder name under models/
    scene: str
    flight: str | None = None   # None = the scene's default (tour / challenge)
    shot: dict = field(default_factory=dict)    # Shot overrides
    label: str = ""
    # The hero montage has narrow panels: a closer camera that tracks the
    # animal (CameraStyle overrides) and a shorter exposure (Shot overrides).
    hero_camera: dict = field(default_factory=dict)
    hero_shot: dict = field(default_factory=dict)


#: The renders in ``docs/media/showcase``.
GALLERY = [
    GalleryItem("hummingbird", "garden", label="hummingbird · garden tour",
                hero_camera=dict(mode="orbit", distance=3.0, sweep=8, lead=0.0, smooth=0.1,
                                 elevation=-6),
                hero_shot=dict(shutter=0.25)),
    GalleryItem("dragonfly", "pond", label="dragonfly · pond patrol",
                hero_camera=dict(mode="orbit", distance=2.6, sweep=8, lead=0.0, smooth=0.1,
                                 elevation=-10),
                hero_shot=dict(shutter=0.25)),
    GalleryItem("crow", "hills", "soaring", label="crow · soaring challenge",
                shot=dict(shutter=0.3, blur=12)),
    GalleryItem("swift", "hills", "agility", label="swift · agility challenge",
                shot=dict(shutter=0.3, blur=12)),
]


def render_gallery(out_dir, models_dir="models", seconds: float = 6.0, fps: float = 25.0,
                   width: int = 640, panel: tuple[int, int] = (320, 400)) -> dict[str, int]:
    """Render every showcase file into ``out_dir``: per model a GIF, an
    animated WebP and a 1280 px PNG still, plus ``hero.gif`` / ``hero.webp``
    / ``hero.png``, a montage with one panel per model. Returns {file name: bytes}."""
    from .loader import load_model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes, panels, stills = {}, [], []
    for item in GALLERY:
        print(f"{item.model}: flying and staging...", file=sys.stderr)
        stage = prepare(load_model(Path(models_dir) / item.model), item.scene, item.flight)
        shot = default_shot(stage, seconds, fps, **item.shot)
        frames = render_clip(stage, shot, width, width * 9 // 16, progress=True)
        sizes[f"{item.model}.gif"] = save_gif(frames, out_dir / f"{item.model}.gif", fps,
                                              max_bytes=5_000_000, focus=True)
        sizes[f"{item.model}.webp"] = save_webp(frames, out_dir / f"{item.model}.webp", fps)
        still = render_clip(stage, shot.still(0.35), 1280, 720, supersample=2)[0]
        sizes[f"{item.model}.png"] = save_png(still, out_dir / f"{item.model}.png")
        camera = stage.scene.camera
        stage.scene.camera = replace(camera, **item.hero_camera)
        hero_shot = default_shot(stage, seconds, fps, **{**item.shot, **item.hero_shot})
        stills.append(render_clip(stage, hero_shot.still(0.35), 2 * panel[0], 2 * panel[1])[0])
        panels.append(label_frames(render_clip(stage, hero_shot, *panel, progress=True),
                                   item.label))
        stage.scene.camera = camera
    hero = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    sizes["hero.gif"] = save_gif(hero, out_dir / "hero.gif", fps, max_bytes=8_000_000, focus=True)
    sizes["hero.webp"] = save_webp(hero, out_dir / "hero.webp", fps)
    hero_still = label_frames([np.concatenate(stills, axis=1)],
                              [it.label for it in GALLERY], scale=2)[0]
    sizes["hero.png"] = save_png(hero_still, out_dir / "hero.png")
    for name, size in sizes.items():
        print(f"  {name:18s} {size / 1e6:6.2f} MB", file=sys.stderr)
    return sizes


# --- plain engine renders (docs/media/<model>.gif) ---------------------------------------

@dataclass
class PlainItem:
    """One plain GIF of ``docs/media``: the engine's own scene and visual
    model, a close camera, slow motion."""

    model: str
    flight: str | None          # challenge (None = free flight)
    start: float                # simulated time of the first frame (s)
    beats: int                  # clip length in wingbeats (whole beats loop cleanly)
    azimuth: float = -135.0     # camera direction relative to the heading (deg)
    elevation: float = -14.0
    shutter: float = 0.35       # exposure, fraction of the frame interval
    fill: float = 0.72          # share of the frame width the wingspan fills
    label: str = ""


#: The plain renders in ``docs/media``.
PLAIN = [
    PlainItem("hummingbird", "agility", 0.6, 10, azimuth=-120, elevation=-8, label="hummingbird"),
    PlainItem("dragonfly", "agility", 0.6, 8, azimuth=-140, elevation=-30, label="dragonfly"),
    PlainItem("crow", None, 1.0, 5, azimuth=-140, elevation=-16, shutter=0.2, fill=0.66,
              label="bionic crow"),
    PlainItem("swift", "agility", 1.0, 8, azimuth=-140, elevation=-16, shutter=0.2, fill=0.70,
              label="bionic swift"),
]


def render_plain(entry, flight: str | None = None, start: float = 0.5, beats: int = 8,
                 clip_seconds: float = 4.0, fps: float = 25.0, width: int = 640,
                 height: int = 480, subframes: int = 8, azimuth: float = -135.0,
                 elevation: float = -14.0, fill: float = 0.72, shutter: float = 0.35) -> tuple[list[np.ndarray], float]:
    """Frames of a slow-motion engine render: the real flight replayed in the
    engine's own model (sky, ground, visual model) with a close camera that
    follows the smoothed track at a fixed angle to the initial heading, and
    motion blur from ``subframes`` poses per frame spread over ``shutter``
    (a fraction of the frame interval). The clip
    covers ``beats`` wingbeats at the default frequency. Returns (frames,
    slow-motion factor)."""
    spec = entry.spec
    sim_seconds = beats / spec.defaults.freq
    rec = record_flight(entry, flight, duration=start + sim_seconds + 0.2)
    if rec.t_end < start + sim_seconds:
        raise RuntimeError(f"{spec.name}: the flight ended at t = {rec.t_end:.2f} s")
    sim = Simulation(spec)
    m, d = sim.model, sim.data
    n = max(1, round(clip_seconds * fps))
    times = start + sim_seconds * np.arange(n) / n
    track, _ = rec.smoothed_track(times, sigma=max(0.05, 2.0 / spec.defaults.freq))
    _, q0 = rec.body_pose(start)
    heading = math.degrees(math.atan2(2 * (q0[0] * q0[3] + q0[1] * q0[2]),
                                      1 - 2 * (q0[2] ** 2 + q0[3] ** 2)))
    size = max(spec.wingspan, 0.9 * spec.body.length)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = heading + azimuth, elevation
    fovy = float(m.vis.global_.fovy)
    half_w = math.tan(math.radians(fovy) / 2) * width / height
    cam.distance = size / (2 * half_w * fill)
    frames = []
    shutter = shutter * sim_seconds / n                 # exposure, in simulated seconds
    with mujoco.Renderer(m, height, width) as renderer:
        for k, t in enumerate(times):
            acc = np.zeros((height, width, 3))
            for j in range(subframes):
                tau = t + shutter * j / subframes
                pos, quat = rec.body_pose(tau)
                d.qpos[:3], d.qpos[3:7] = pos, quat
                rec.pose_sim(sim, tau)
                sim.update_visuals()
                cam.lookat[:] = track[k]
                renderer.update_scene(d, camera=cam)
                acc += renderer.render()
            frames.append((acc / subframes + 0.5).astype(np.uint8))
    return frames, clip_seconds / sim_seconds


def render_plain_media(out_dir, models_dir="models", fps: float = 25.0, width: int = 640,
                       height: int = 480, clip_seconds: float = 3.2,
                       panel: tuple[int, int] = (300, 300)) -> dict[str, int]:
    """Render ``docs/media/<model>.gif`` for every :data:`PLAIN` model and
    ``demo.gif`` (all of them side by side). Returns {file name: bytes}."""
    from .loader import load_model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes, panels = {}, []
    for item in PLAIN:
        entry = load_model(Path(models_dir) / item.model)
        frames, slowmo = render_plain(entry, item.flight, item.start, item.beats, clip_seconds,
                                      fps, width, height, azimuth=item.azimuth,
                                      elevation=item.elevation, shutter=item.shutter,
                                      fill=item.fill)
        print(f"{item.model}: slow motion x{slowmo:.1f}", file=sys.stderr)
        sizes[f"{item.model}.gif"] = save_gif(frames, out_dir / f"{item.model}.gif", fps,
                                              max_bytes=5_000_000, focus=True)
        small, _ = render_plain(entry, item.flight, item.start, item.beats, clip_seconds, fps,
                                *panel, azimuth=item.azimuth, elevation=item.elevation,
                                shutter=item.shutter, fill=item.fill)
        panels.append(label_frames(small, f"{item.label} · x{slowmo:.0f} slow motion"))
    demo = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    sizes["demo.gif"] = save_gif(demo, out_dir / "demo.gif", fps, max_bytes=5_000_000, focus=True)
    for name, size in sizes.items():
        print(f"  {name:18s} {size / 1e6:6.2f} MB", file=sys.stderr)
    return sizes


def label_frames(frames: list[np.ndarray], labels, scale: int = 1) -> list[np.ndarray]:
    """Small caption(s) in the bottom-left corner of each frame (one label
    per equal-width panel when ``labels`` is a list)."""
    Image = _pil()
    from PIL import ImageDraw, ImageFont

    labels = [labels] if isinstance(labels, str) else list(labels)
    try:
        font = ImageFont.load_default(size=13 * scale)
    except TypeError:                                   # Pillow < 10.1
        font = ImageFont.load_default()
    out = []
    for f in frames:
        im = Image.fromarray(f)
        draw = ImageDraw.Draw(im)
        w = im.size[0] // len(labels)
        for k, text in enumerate(labels):
            x, y = k * w + 10 * scale, im.size[1] - 24 * scale
            draw.text((x + scale, y + scale), text, fill=(0, 0, 0), font=font)
            draw.text((x, y), text, fill=(250, 246, 236), font=font)
        out.append(np.asarray(im))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ornizoo.showcase",
        description="Render a model's real simulated flight in procedural scenery.")
    parser.add_argument("model", nargs="?", help="model folder, e.g. models/crow")
    parser.add_argument("--scene", default=None, choices=sorted(SCENES),
                        help="habitat (default: garden for hoverers, hills for forward fliers)")
    parser.add_argument("--challenge", default=None,
                        help="tour (the scene's route), free, soaring, agility or gust "
                             "(default: the scene's choice)")
    parser.add_argument("--out", default=None, help="animation file (.gif or .webp)")
    parser.add_argument("--still", default=None, help="write one 1280x720 PNG still here")
    parser.add_argument("--start", type=float, default=None, help="simulated start time (s)")
    parser.add_argument("--seconds", type=float, default=6.0, help="clip length (s)")
    parser.add_argument("--speed", type=float, default=None,
                        help="simulated seconds per clip second (default: automatic)")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--seed", type=int, default=0, help="scenery seed")
    parser.add_argument("--gallery", metavar="DIR", default=None,
                        help="render every README showcase file into DIR "
                             "(run from the repository root)")
    parser.add_argument("--plain", metavar="DIR", default=None,
                        help="render the plain engine GIFs of the README into DIR "
                             "(<model>.gif and demo.gif; run from the repository root)")
    args = parser.parse_args(argv)
    if args.gallery or args.plain:
        if args.plain:
            render_plain_media(args.plain)
        if args.gallery:
            render_gallery(args.gallery)
        return 0
    if not args.model:
        parser.error("give a model folder (or --gallery DIR)")
    if not args.out and not args.still:
        parser.error("nothing to do: give --out and/or --still")
    from .loader import load_model

    entry = load_model(args.model)
    scene = args.scene or ("garden" if entry.spec.cruise_speed == 0 else "hills")
    stage = prepare(entry, scene, args.challenge, seed=args.seed)
    shot = default_shot(stage, args.seconds, args.fps)
    if args.speed is not None:
        shot.speed = args.speed
    if args.start is not None:
        shot.start = args.start
    if args.out:
        frames = render_clip(stage, shot, args.width, args.height, progress=True)
        if str(args.out).lower().endswith(".webp"):
            size = save_webp(frames, args.out, shot.fps)
        else:
            size = save_gif(frames, args.out, shot.fps)
        print(f"wrote {args.out} ({size / 1e6:.2f} MB, {len(frames)} frames)")
    if args.still:
        frame = render_clip(stage, shot.still(), 1280, 720, supersample=2)[0]
        print(f"wrote {args.still} ({save_png(frame, args.still) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
