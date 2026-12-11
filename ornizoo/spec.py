"""Model specification: parse and validate ``model.yaml``.

A :class:`ModelSpec` is the single source of truth for a model's geometry,
mass, aerodynamic coefficients, command limits and defaults. It is built from
the YAML file (degrees, SI units) and stores angles in radians. See
``models/_template/model.yaml`` for the documented schema.

The validation rules double as the zoo's fairness rules: every model must obey
the same mass range, wing-loading floor, tip-speed ceiling and stroke-amplitude
ceiling, so challenge results are comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .controller import COMMAND_FIELDS, Command

# --- fairness rules -----------------------------------------------------------
MASS_MIN = 0.0005          # kg (0.5 g)
MASS_MAX = 2.0             # kg
WING_LOADING_MIN = 0.3     # kg/m^2: mass / total wing area
TIP_SPEED_MAX = 30.0       # m/s: 2*pi*f_max*stroke_amp_max*span
STROKE_AMP_MAX_DEG = 80.0  # deg
POWER_LIMIT_PER_KG = 100.0  # W/kg, enforced by the engine's power governor
# Flat-plate coefficients: a flat plate's measured CL peaks at about 1.2-1.8
# (the upper end with a leading-edge vortex on a flapping wing) and its drag
# broadside to the flow (alpha = 90 deg) is about 1.8-2.0 or more; drag at 90
# deg is never below the peak lift; skin friction alone gives a CD0 of about
# 0.02-0.03 at these Reynolds numbers, more for rough or thick wings.
CL_MAX_MAX = 1.8
CD_MAX_MIN = 2.0
CD0_MIN = 0.03
# Fuselage: Cd >= 0.1 on its frontal area pi r^2 (a well-streamlined body of
# revolution is about 0.05-0.1 on frontal area, bird bodies 0.1-0.4), and the
# whole mass must fit in the fuselage capsule at a density <= 2000 kg/m^3 (so
# the radius, and with it the drag floor, cannot be shrunk at will).
BODY_CD_MIN = 0.1
BODY_DENSITY_MAX = 2000.0  # kg/m^3
# A declared inertia may be at most 2x below the default estimate.
INERTIA_MIN_FRACTION = 0.5
# Wing hinges must sit on the fuselage: within half a body length of the CoM.
# Tail surfaces carry no mass in the model, so their total area is capped at
# half the wing area and their arm at one body length.
TAIL_AREA_MAX_FRACTION = 0.5
# Every angle limit in ``limits:`` is at most 90 deg.
ANGLE_LIMIT_MAX_DEG = 90.0
# Controller timing: control_rate in [100, 500] Hz (the range of the
# default), actuator_tau no faster than the default 1/(2 f_max).
CONTROL_RATE_RANGE = (100.0, 500.0)
# Launch: the start speed (free kinetic energy in soaring and agility) is at
# most 1.2 x the declared cruise speed, and the launch attitude within 30 deg.
LAUNCH_SPEED_MAX_FACTOR = 1.2
LAUNCH_PITCH_MAX_DEG = 30.0

# --- wing mechanisms (see docs/physics.md, "Wing mechanisms") ------------------
SURFACES = ("rigid", "membrane", "feathered")
CAMBER_MAX_DEG = 10.0          # |camber_deg|: zero-lift angle shift of a ~9 % camber
PERMEABILITY_MAX = 0.8         # feather valves: open-valve normal-force loss
TWIST_MAX_DEG = 30.0           # |twist_root_deg|, |twist_tip_deg|
FEATHER_GAIN_RANGE = (0.0, 1.5)  # feather_root_gain, feather_tip_gain
STROKE_DEVIATION_MAX_DEG = 40.0  # stroke_deviation_deg (peak-to-peak; insects > 25, Fry et al. 2005)
WRIST_RANGE = (0.2, 0.8)       # wrist position, fraction of the span
FOLD_MAX_DEG = 75.0            # fold_max_deg
FOLD_RATE_MAX_DEG_S = 3000.0   # fold_rate_max_deg_s
# General wrist (optional keys; docs/physics.md "Wrist geometry and fold
# schedule"). The kinematics accept any fold angle; fold_max_deg above is the
# fairness bound of model.yaml files, which a study may lift with
# dataclasses.replace on the loaded spec.
FOLD_AXIS_TILT_MAX_DEG = 90.0  # fold_axis_tilt_deg: 0 = sweep back in the wing plane, 90 = drop
HAND_SWEEP_MAX_DEG = 45.0      # hand_sweep_deg: built-in rest sweep of the hand
SHOULDER_SWEEP_MAX_DEG = 30.0  # |shoulder_sweep_deg|: whole wing turned about body z
FOLD_PROFILES = ("cosine", "plateau", "table")
FAN_RANGE = (0.5, 2.5)         # tail.fan_min >= 0.5, tail.fan_max <= 2.5
# Structural mass floor: mass >= min_mass = sum over wings of area x areal
# density of the surface type, + a fixed increment per mechanism (one table in
# docs/physics.md). Rigid and membrane wings at 0.3 kg/m^2 reproduce the old
# wing-loading rule; feather blades (shaft + overlapping vanes) and moving
# joints are heavier.
AREAL_DENSITY = {"rigid": 0.30, "membrane": 0.30, "feathered": 0.38}   # kg/m^2 of wing
FOLD_JOINT_MASS = 0.0005       # kg per folding wing (wrist hinge + drive) ...
FOLD_JOINT_AREAL = 0.06        # ... + kg/m^2 of that wing (longer, stiffer hand spar)
VALVE_MASS = 0.0002            # kg per feathered wing (valve hinges, stops)
FAN_MASS = 0.0003              # kg for a fanning tail ...
FAN_AREAL = 0.3                # ... + kg/m^2 of the extra fanned tail area
# Post-battery "no free work" rule: once the battery is empty, the fold and
# (on folding wings) the feather fields may only creep at these rates.
GLIDE_FOLD_RATE_DEG_S = 20.0
GLIDE_FEATHER_RATE_DEG_S = 30.0
# Hinge springs (wings[i].spring; used by the unsteady aero model, see
# docs/physics.md "Elastic recovery: the spring rule"). Each spring stores
# 1/2 k (angle - rest)^2; the fraction `loss` of the energy put into it is lost
# on every load-unload (1 - resilience) and the spring's mass, its largest
# storable energy / SPRING_ENERGY_DENSITY, counts in min_mass.
SPRING_LOSS_MIN = 0.05         # best biological spring (resilin) ~0.03, tendon ~0.07-0.1, + mounts
SPRING_ENERGY_DENSITY = 1000.0  # J/kg of spring at the largest deflection the limits allow

# Command fields that are angles: written as "<field>_deg" in YAML defaults.
ANGLE_FIELDS = tuple(f for f in COMMAND_FIELDS if f not in ("freq", "tail_fan"))


class SpecError(ValueError):
    """Raised for an invalid or inconsistent model.yaml."""


@dataclass(frozen=True)
class BodySpec:
    length: float               # m, fuselage length (visual + contact capsule)
    radius: float               # m, fuselage radius
    CdA: float                  # m^2, fuselage drag area (Cd * frontal area)
    inertia: tuple | None       # (Ixx, Iyy, Izz) kg m^2, or None to estimate


@dataclass(frozen=True)
class SpringSpec:
    """Optional torsion springs of each wing of a pair (``wings[i].spring``):
    about the flap (stroke) hinge and, optionally, about the feather axis.
    Simulated by the unsteady aero model only."""
    flap_stiffness: float = 0.0     # N m/rad, per wing, about the stroke axis
    flap_rest_deg: float = 0.0      # stroke angle at which the flap spring is relaxed
    feather_stiffness: float = 0.0  # N m/rad, per wing, about the feather axis
    feather_rest_deg: float | None = None   # relaxed feather angle (None: feather_neutral_deg)
    loss: float = SPRING_LOSS_MIN   # fraction of the stored energy lost per load-unload


@dataclass(frozen=True)
class WingPairSpec:
    """One left/right pair of wings. Geometry is given for the LEFT wing; the
    right wing is its mirror image in the body x-z plane."""

    root: tuple                 # hinge of the left wing, body frame (m)
    span: float                 # length of ONE wing, hinge to tip (m)
    chord: float                # mean chord (m)
    taper: float                # tip chord / root chord (linear planform)
    planform: str               # "linear" or "elliptical"
    stroke_plane_deg: float     # beta: 0 = horizontal stroke, 90 = up/down
    phase_offset_deg: float     # wingbeat phase lead of this pair
    feather_neutral_deg: float  # theta0: feather angle at zero feather command
    flip_sharpness: float       # k in tanh(k cos)/tanh(k); small = sinusoid
    CD0: float | None           # zero-lift drag override for this pair
    # --- wing mechanisms (all optional; the defaults are a plain rigid plate) ---
    surface: str = "rigid"      # "rigid" | "membrane" | "feathered"
    camber_deg: float = 0.0     # zero-lift angle shift (membrane: towards the loaded side)
    permeability: float = 0.0   # feathered: normal-force loss when the valves are open
    valve_from: float = 0.0     # feathered: valves only on strips outboard of this span fraction
    twist_root_deg: float = 0.0  # static feather angle added at the root ...
    twist_tip_deg: float = 0.0   # ... and at the tip (linear in between): washout < 0
    feather_root_gain: float = 1.0  # commanded feather amplitude x gain, root ...
    feather_tip_gain: float = 1.0   # ... and tip (linear in between)
    stroke_deviation_deg: float = 0.0        # peak-to-peak deviation out of the stroke plane,
    stroke_deviation_phase_deg: float = 0.0  # at twice the wingbeat frequency (0: "U", up at reversals)
    feather_phase_deg: float = 0.0  # lead of the feather flip over the stroke (0: flip at reversal)
    wrist: float | None = None  # wrist joint, fraction of the span; None = no fold
    fold_max_deg: float = 0.0   # largest fold (hand swept back about the wrist)
    fold_rate_max_deg_s: float = 600.0   # fold speed limit
    spring: SpringSpec | None = None     # hinge springs (unsteady aero model only)
    # --- general wrist (all optional; the defaults are the fold above) ---------
    fold_axis_tilt_deg: float = 0.0  # 0: the hand sweeps back in the wing plane (axis =
                                     # wing normal); 90: it drops below the wing (axis =
                                     # chord line); between: back and down
    hand_sweep_deg: float = 0.0      # built-in rest sweep of the hand (in the wing plane)
    fold_overlap: float = 1.0        # exposed hand area = 1 - fold_overlap (1 - cos fold)
    fold_profile: str = "cosine"     # fold_stroke shape: "cosine" | "plateau" | "table"
    fold_phase_deg: float = 0.0      # phase of the fold peak (0 = mid-upstroke)
    fold_duty: float = 0.5           # "plateau": fraction of the beat folded (above half)
    fold_sharpness: float = 4.0      # "plateau": tanh sharpness of the edges
    fold_table: tuple | None = None  # "table": fold_stroke fraction (0..1) at equal phase
                                     # steps over one beat, from the peak phase
    # --- shoulder sweep (optional; the default 0 is the plain hinge) -----------
    shoulder_sweep_deg: float = 0.0  # whole wing turned about the body z axis through its
                                     # hinge: > 0 tips forward (a pitch-trim means)

    @property
    def area(self) -> float:
        """Planform area of ONE wing, unfolded (m^2)."""
        return self.span * self.chord

    @property
    def folds(self) -> bool:
        return self.wrist is not None and self.fold_max_deg > 0

    def chord_at(self, r: np.ndarray) -> np.ndarray:
        """Local chord at distance ``r`` from the hinge (same mean chord for
        both planforms)."""
        x = np.clip(np.asarray(r) / self.span, 0.0, 1.0)
        if self.planform == "elliptical":
            return 4.0 * self.chord / math.pi * np.sqrt(1.0 - x * x)
        root_chord = 2.0 * self.chord / (1.0 + self.taper)
        return root_chord * (1.0 + (self.taper - 1.0) * x)


@dataclass(frozen=True)
class AeroSpec:
    CL_max: float = 1.8
    CD_max: float = 3.0
    CD0: float = 0.05


@dataclass(frozen=True)
class LimitsSpec:
    f_max: float
    stroke_amp_max_deg: float
    stroke_amp_diff_max_deg: float = 20.0
    stroke_offset_max_deg: float = 30.0
    stroke_offset_diff_max_deg: float = 20.0
    feather_amp_max_deg: float = 90.0
    feather_amp_diff_max_deg: float = 20.0
    feather_bias_max_deg: float = 30.0
    feather_bias_diff_max_deg: float = 20.0
    stroke_plane_max_deg: float = 30.0
    fore_aft_amp_diff_max_deg: float = 20.0


@dataclass(frozen=True)
class TailSpec:
    h_area: float = 0.0         # horizontal tail area (m^2), 0 = none
    h_arm: float = 0.0          # distance behind the CoM (m)
    elevator_max_deg: float = 30.0
    v_area: float = 0.0         # vertical fin area (m^2), 0 = none
    v_arm: float = 0.0
    rudder_max_deg: float = 30.0
    fan_min: float = 1.0        # horizontal-tail area factor range of the tail_fan
    fan_max: float = 1.0        #   command (1, 1 = no fanning tail)

    @property
    def fans(self) -> bool:
        return self.h_area > 0 and self.fan_max > self.fan_min


@dataclass(frozen=True)
class LaunchSpec:
    speed: float = 0.0          # initial horizontal speed (m/s), 0 for hoverers
    pitch_deg: float = 0.0      # initial pitch attitude, nose up positive


#: Styles of the procedural visual model (``ornizoo.visuals``).
VISUAL_STYLES = ("bird", "mecha_bird", "bionic_bird", "bionic_swift", "hummingbird",
                 "bionic_hummingbird", "dragonfly", "bionic_dragonfly", "generic")
VISUAL_COLORS = ("body", "belly", "wing", "accent", "beak", "eye")
VISUAL_PROPORTIONS = {"head": 1.0, "beak": 1.0, "tail": 1.0, "girth": 1.0, "posture_deg": None, "feathers": None, "tail_feathers": None, "feather_width": 1.0}
MESH_SUFFIXES = (".obj", ".stl", ".msh")


@dataclass(frozen=True)
class MeshFileSpec:
    """A mesh file supplied with the model (``visual.body_mesh`` /
    ``visual.wing_mesh``), drawn instead of the procedural part."""
    file: Path                  # absolute path
    scale: float = 1.0
    pos: tuple = (0.0, 0.0, 0.0)
    euler_deg: tuple = (0.0, 0.0, 0.0)
    color: tuple | None = None  # RGBA; None = texture (if any) or the style colour
    texture: Path | None = None  # PNG, for an OBJ with texture coordinates


@dataclass(frozen=True)
class VisualSpec:
    """Optional ``visual:`` block: how the model is DRAWN. Purely cosmetic:
    it changes no mass, inertia, collision, aerodynamics or score."""
    style: str = "generic"
    colors: tuple = ()          # ((name, (r, g, b, a)), ...)
    proportions: tuple = ()     # ((name, value), ...)
    body_mesh: MeshFileSpec | None = None
    wing_mesh: MeshFileSpec | None = None
    accent: str | None = None   # stripe | feather | none (None: the style's default)

    def color(self, name: str, default=None):
        return dict(self.colors).get(name, default)

    def proportion(self, name: str, default=None):
        value = dict(self.proportions).get(name)
        return default if value is None else value


@dataclass(frozen=True)
class ModelSpec:
    name: str
    author: str
    description: str
    inspiration: str
    mass: float
    body: BodySpec
    wings: tuple                # tuple[WingPairSpec, ...], 1 or 2 pairs
    aero: AeroSpec
    limits: LimitsSpec
    defaults: Command           # fully populated, radians
    tail: TailSpec
    launch: LaunchSpec
    cruise_speed: float         # m/s, informative (used by challenges)
    control_rate: float         # Hz
    actuator_tau: float         # s
    strips: int                 # blade elements per wing
    path: Path | None = None    # folder the spec was loaded from
    visual: VisualSpec = VisualSpec()   # cosmetic only (see ornizoo.visuals)

    # --- derived quantities ---------------------------------------------------
    @property
    def wing_area(self) -> float:
        """Total planform area of all wings (m^2)."""
        return sum(2.0 * w.area for w in self.wings)

    @property
    def wing_loading(self) -> float:
        return self.mass / self.wing_area

    @property
    def wingspan(self) -> float:
        """Tip-to-tip span of the widest wing pair at zero stroke (m)."""
        return max(2.0 * (abs(w.root[1]) + w.span) for w in self.wings)

    @property
    def inertia_estimate(self) -> np.ndarray:
        """Default inertia: Ixx = m (0.12 wingspan)^2, Iyy = m (0.25 length)^2,
        Izz = Ixx + Iyy."""
        ixx = self.mass * (0.12 * self.wingspan) ** 2
        iyy = self.mass * (0.25 * self.body.length) ** 2
        return np.array([ixx, iyy, ixx + iyy])

    @property
    def inertia(self) -> np.ndarray:
        """Diagonal inertia (Ixx, Iyy, Izz), given or estimated."""
        if self.body.inertia is not None:
            return np.array(self.body.inertia, dtype=float)
        return self.inertia_estimate

    @property
    def body_volume(self) -> float:
        """Volume of the fuselage capsule (m^3)."""
        r = self.body.radius
        cylinder = max(self.body.length - 2.0 * r, 0.0)
        return math.pi * r * r * cylinder + 4.0 / 3.0 * math.pi * r ** 3

    @property
    def min_mass(self) -> float:
        """Structural mass floor (kg): wing area x areal density of its
        surface type, plus a fixed increment per mechanism (fold joints,
        feather valves, fanning tail). ``mass`` must be at least this."""
        total = 0.0
        for w in self.wings:
            per_wing = AREAL_DENSITY[w.surface] * w.area
            if w.folds:
                per_wing += FOLD_JOINT_MASS + FOLD_JOINT_AREAL * w.area
            if w.surface == "feathered":
                per_wing += VALVE_MASS
            total += 2.0 * per_wing
        t = self.tail
        if t.fans:
            total += FAN_MASS + FAN_AREAL * t.h_area * (t.fan_max - t.fan_min)
        return total + self.spring_mass

    def spring_deflection_max(self, w: WingPairSpec) -> tuple[float, float]:
        """Largest |stroke - flap rest| and |feather - feather rest| (rad) the
        limits allow for wing pair ``w``: what its springs must survive."""
        lim = self.limits
        sp = w.spring
        flap = (lim.stroke_amp_max_deg + lim.stroke_offset_max_deg
                + 0.5 * (lim.stroke_amp_diff_max_deg + lim.stroke_offset_diff_max_deg)
                + (0.5 * lim.fore_aft_amp_diff_max_deg if len(self.wings) == 2 else 0.0)
                + abs(sp.flap_rest_deg if sp else 0.0))
        rest = w.feather_neutral_deg if sp is None or sp.feather_rest_deg is None \
            else sp.feather_rest_deg
        feather = (lim.feather_amp_max_deg + lim.feather_bias_max_deg
                   + 0.5 * (lim.feather_amp_diff_max_deg + lim.feather_bias_diff_max_deg)
                   + abs(rest - w.feather_neutral_deg))
        return math.radians(flap), math.radians(feather)

    @property
    def spring_mass(self) -> float:
        """Mass of the declared hinge springs (kg, all wings): the largest
        energy they can be made to store / SPRING_ENERGY_DENSITY."""
        total = 0.0
        for w in self.wings:
            if w.spring is None:
                continue
            flap, feather = self.spring_deflection_max(w)
            energy = 0.5 * (w.spring.flap_stiffness * flap ** 2
                            + w.spring.feather_stiffness * feather ** 2)
            total += 2.0 * energy / SPRING_ENERGY_DENSITY
        return total

    @property
    def folds(self) -> bool:
        """True if any wing pair has a wrist joint."""
        return any(w.folds for w in self.wings)

    @property
    def power_limit(self) -> float:
        """Maximum sustained aerodynamic power (W)."""
        return POWER_LIMIT_PER_KG * self.mass

    @property
    def substeps(self) -> int:
        """Physics steps per control step."""
        dt_max = min(1e-3, 1.0 / (40.0 * self.limits.f_max))
        return math.ceil((1.0 / self.control_rate) / dt_max - 1e-9)

    @property
    def physics_dt(self) -> float:
        """Physics timestep (s): <= min(1 ms, 1/(40 f_max)), and an exact
        divisor of the control period."""
        return 1.0 / (self.control_rate * self.substeps)

    def command_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper clip bounds of the command vector (radians, Hz)."""
        lim = self.limits
        sym = {  # symmetric +/- bounds, degrees
            "stroke_amp_diff": lim.stroke_amp_diff_max_deg,
            "stroke_offset": lim.stroke_offset_max_deg,
            "stroke_offset_diff": lim.stroke_offset_diff_max_deg,
            "feather_amp": lim.feather_amp_max_deg,
            "feather_amp_diff": lim.feather_amp_diff_max_deg,
            "feather_bias": lim.feather_bias_max_deg,
            "feather_bias_diff": lim.feather_bias_diff_max_deg,
            "stroke_plane": lim.stroke_plane_max_deg,
            "fore_aft_amp_diff": lim.fore_aft_amp_diff_max_deg if len(self.wings) == 2 else 0.0,
            # A missing tail surface cannot be deflected.
            "elevator": self.tail.elevator_max_deg if self.tail.h_area > 0 else 0.0,
            "rudder": self.tail.rudder_max_deg if self.tail.v_area > 0 else 0.0,
        }
        fold_max = math.radians(max([w.fold_max_deg for w in self.wings if w.folds] or [0.0]))
        sym["fold_diff"] = math.degrees(fold_max)
        lo, hi = [], []
        for name in COMMAND_FIELDS:
            if name == "freq":
                lo.append(0.0)
                hi.append(lim.f_max)
            elif name == "stroke_amp":
                lo.append(0.0)
                hi.append(math.radians(lim.stroke_amp_max_deg))
            elif name in ("fold", "fold_stroke"):
                # Each wing's total fold is also clipped to its own pair's fold_max.
                lo.append(0.0)
                hi.append(fold_max)
            elif name == "tail_fan":
                fan = (self.tail.fan_min, self.tail.fan_max) if self.tail.fans else (1.0, 1.0)
                lo.append(fan[0])
                hi.append(fan[1])
            else:
                b = math.radians(sym[name])
                lo.append(-b)
                hi.append(b)
        return np.array(lo), np.array(hi)

    # --- construction ---------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any], path: Path | None = None) -> ModelSpec:
        """Build and validate a spec from the parsed YAML mapping."""
        return _parse_spec(data, path)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelSpec:
        """Load ``model.yaml`` (or the ``model.yaml`` inside a folder)."""
        path = Path(path)
        if path.is_dir():
            path = path / "model.yaml"
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        try:
            return _parse_spec(data, path.parent)
        except SpecError as err:
            raise SpecError(f"{path}: {err}") from None


# --- parsing helpers ------------------------------------------------------------

_REQUIRED = object()


def _section(data: Any, where: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Check a YAML mapping against ``fields`` ({key: default or _REQUIRED}).
    Unknown keys are errors, so typos never pass silently."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SpecError(f"'{where}' must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise SpecError(f"unknown key(s) {unknown} in '{where}'; allowed: {sorted(fields)}")
    out = {}
    for key, default in fields.items():
        if key in data and data[key] is not None:
            out[key] = data[key]
        elif default is _REQUIRED:
            raise SpecError(f"missing required key '{where}.{key}'")
        else:
            out[key] = default
    return out


def _num(value: Any, where: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise SpecError(f"'{where}' must be a number, got {value!r}") from None
    if not math.isfinite(x):
        raise SpecError(f"'{where}' must be finite, got {value!r}")
    return x


def _vec(value: Any, n: int, where: str) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise SpecError(f"'{where}' must be a list of {n} numbers, got {value!r}")
    return tuple(_num(v, f"{where}[{i}]") for i, v in enumerate(value))


def _numbers(section: dict[str, Any], where: str, skip=()) -> dict[str, Any]:
    return {k: (v if k in skip or v is None else _num(v, f"{where}.{k}"))
            for k, v in section.items()}


def _parse_spec(data: Any, path: Path | None) -> ModelSpec:
    top = _section(data, "model", {
        "name": _REQUIRED, "author": "", "description": "", "inspiration": "",
        "mass": _REQUIRED, "body": _REQUIRED, "wings": _REQUIRED, "aero": None,
        "limits": _REQUIRED, "defaults": _REQUIRED, "tail": None, "launch": None,
        "cruise_speed": None, "control_rate": None, "actuator_tau": None,
        "strips": 8, "visual": None,
    })
    mass = _num(top["mass"], "mass")

    b = _section(top["body"], "body", {"length": _REQUIRED, "radius": _REQUIRED,
                                       "CdA": _REQUIRED, "inertia": None})
    body = BodySpec(
        length=_num(b["length"], "body.length"),
        radius=_num(b["radius"], "body.radius"),
        CdA=_num(b["CdA"], "body.CdA"),
        inertia=None if b["inertia"] is None else _vec(b["inertia"], 3, "body.inertia"),
    )

    aero = AeroSpec(**_numbers(_section(top["aero"], "aero", {
        "CL_max": AeroSpec.CL_max, "CD_max": AeroSpec.CD_max, "CD0": AeroSpec.CD0}), "aero"))

    if not isinstance(top["wings"], list) or not 1 <= len(top["wings"]) <= 2:
        raise SpecError("'wings' must be a list of 1 or 2 wing pairs")
    wings = []
    for i, w in enumerate(top["wings"]):
        where = f"wings[{i}]"
        w = _section(w, where, {
            "root": _REQUIRED, "span": _REQUIRED, "chord": _REQUIRED, "taper": 1.0,
            "planform": "linear", "stroke_plane_deg": _REQUIRED, "phase_offset_deg": 0.0,
            "feather_neutral_deg": _REQUIRED, "flip_sharpness": 3.0, "CD0": None,
            "surface": "rigid", "camber_deg": 0.0, "permeability": None, "valve_from": 0.0,
            "twist_root_deg": 0.0, "twist_tip_deg": 0.0,
            "feather_root_gain": 1.0, "feather_tip_gain": 1.0,
            "stroke_deviation_deg": 0.0, "stroke_deviation_phase_deg": 0.0,
            "feather_phase_deg": 0.0,
            "wrist": None, "fold_max_deg": None, "fold_rate_max_deg_s": 600.0,
            "spring": None,
            "fold_axis_tilt_deg": 0.0, "hand_sweep_deg": 0.0, "fold_overlap": 1.0,
            "fold_profile": "cosine", "fold_phase_deg": 0.0, "fold_duty": 0.5,
            "fold_sharpness": 4.0, "fold_table": None, "shoulder_sweep_deg": 0.0,
        })
        spring = None
        if w["spring"] is not None:
            s = _numbers(_section(w["spring"], f"{where}.spring", {
                "flap_stiffness": 0.0, "flap_rest_deg": 0.0, "feather_stiffness": 0.0,
                "feather_rest_deg": None, "loss": SPRING_LOSS_MIN}), f"{where}.spring")
            spring = SpringSpec(**s)
        w = {k: v for k, v in w.items() if k != "spring"}
        if w["planform"] not in ("linear", "elliptical"):
            raise SpecError(f"'{where}.planform' must be 'linear' or 'elliptical'")
        if w["surface"] not in SURFACES:
            raise SpecError(f"'{where}.surface' must be one of {list(SURFACES)}, "
                            f"got {w['surface']!r}")
        if w["permeability"] is not None and w["surface"] != "feathered":
            raise SpecError(f"'{where}.permeability' only applies to surface: feathered")
        if w["valve_from"] not in (0, 0.0) and w["surface"] != "feathered":
            raise SpecError(f"'{where}.valve_from' only applies to surface: feathered")
        if (w["wrist"] is None) != (w["fold_max_deg"] is None):
            raise SpecError(f"'{where}': a folding wing needs both 'wrist' (fraction of the "
                            "span) and 'fold_max_deg'")
        nums = _numbers(w, where, skip=("root", "planform", "surface", "fold_profile",
                                        "fold_table"))
        nums["fold_profile"] = str(w["fold_profile"])
        if w["fold_table"] is not None:
            if not isinstance(w["fold_table"], (list, tuple)):
                raise SpecError(f"'{where}.fold_table' must be a list of numbers")
            nums["fold_table"] = tuple(_num(v, f"{where}.fold_table[{i}]")
                                       for i, v in enumerate(w["fold_table"]))
        nums["root"] = _vec(w["root"], 3, f"{where}.root")
        nums["planform"] = w["planform"]
        nums["surface"] = w["surface"]
        if nums["permeability"] is None:
            nums["permeability"] = 0.0
        if nums["fold_max_deg"] is None:
            nums["fold_max_deg"] = 0.0
        wings.append(WingPairSpec(**nums, spring=spring))

    limit_fields = {name: f.default for name, f in LimitsSpec.__dataclass_fields__.items()}
    limit_fields.update(f_max=_REQUIRED, stroke_amp_max_deg=_REQUIRED)
    limits = LimitsSpec(**_numbers(_section(top["limits"], "limits", limit_fields), "limits"))

    tail = TailSpec(**_numbers(_section(top["tail"], "tail", {
        name: f.default for name, f in TailSpec.__dataclass_fields__.items()}), "tail"))
    launch = LaunchSpec(**_numbers(_section(top["launch"], "launch", {
        name: f.default for name, f in LaunchSpec.__dataclass_fields__.items()}), "launch"))

    # Defaults: "freq" in Hz, "tail_fan" a factor, every other field as "<field>_deg".
    d = _section(top["defaults"], "defaults", {
        "freq": _REQUIRED, "stroke_amp_deg": _REQUIRED, "tail_fan": 1.0,
        **{f"{name}_deg": 0.0 for name in ANGLE_FIELDS if name != "stroke_amp"},
    })
    defaults = Command(freq=_num(d["freq"], "defaults.freq"),
                       tail_fan=_num(d["tail_fan"], "defaults.tail_fan"), **{
        name: math.radians(_num(d[f"{name}_deg"], f"defaults.{name}_deg"))
        for name in ANGLE_FIELDS})

    f_max = limits.f_max
    control_rate = (min(500.0, max(100.0, 4.0 * f_max)) if top["control_rate"] is None
                    else _num(top["control_rate"], "control_rate"))
    actuator_tau = (1.0 / (2.0 * f_max) if top["actuator_tau"] is None
                    else _num(top["actuator_tau"], "actuator_tau"))
    strips = top["strips"]
    if not isinstance(strips, int) or not 2 <= strips <= 32:
        raise SpecError(f"'strips' must be an integer in [2, 32], got {strips!r}")

    spec = ModelSpec(
        name=str(top["name"]), author=str(top["author"]),
        description=str(top["description"]).strip(),
        inspiration=str(top["inspiration"]).strip(),
        mass=mass, body=body, wings=tuple(wings), aero=aero, limits=limits,
        defaults=defaults, tail=tail, launch=launch,
        cruise_speed=(launch.speed if top["cruise_speed"] is None
                      else _num(top["cruise_speed"], "cruise_speed")),
        control_rate=control_rate, actuator_tau=actuator_tau, strips=strips, path=path,
        visual=_parse_visual(top["visual"], path),
    )
    validate(spec)
    return spec


def _color(value: Any, where: str) -> tuple:
    """RGB(A) from [r, g, b(, a)] in 0..1 or a "#rrggbb(aa)" string."""
    if isinstance(value, str):
        h = value.strip().lstrip("#")
        if len(h) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in h):
            raise SpecError(f"'{where}' must be '#rrggbb', '#rrggbbaa' or a list of 3-4 numbers "
                            f"in [0, 1], got {value!r}")
        rgba = tuple(int(h[i:i + 2], 16) / 255.0 for i in range(0, len(h), 2))
    elif isinstance(value, (list, tuple)) and len(value) in (3, 4):
        rgba = tuple(_num(v, f"{where}[{i}]") for i, v in enumerate(value))
        if not all(0.0 <= v <= 1.0 for v in rgba):
            raise SpecError(f"'{where}' components must be in [0, 1], got {value!r}")
    else:
        raise SpecError(f"'{where}' must be '#rrggbb' or a list of 3-4 numbers in [0, 1], "
                        f"got {value!r}")
    return rgba if len(rgba) == 4 else rgba + (1.0,)


def _parse_mesh_file(data: Any, where: str, folder: Path | None) -> MeshFileSpec | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = {"file": data}
    m = _section(data, where, {"file": _REQUIRED, "scale": 1.0, "pos": None, "euler_deg": None,
                               "color": None, "texture": None})
    base = folder if folder is not None else Path.cwd()

    def resolve(name, key, suffixes):
        p = Path(str(name))
        p = p if p.is_absolute() else base / p
        if p.suffix.lower() not in suffixes:
            raise SpecError(f"'{where}.{key}' must be a {'/'.join(suffixes)} file, got {name!r}")
        if not p.is_file():
            raise SpecError(f"'{where}.{key}': file not found: {p}")
        return p.resolve()

    scale = _num(m["scale"], f"{where}.scale")
    if scale <= 0:
        raise SpecError(f"'{where}.scale' must be positive")
    return MeshFileSpec(
        file=resolve(m["file"], "file", MESH_SUFFIXES), scale=scale,
        pos=(0.0, 0.0, 0.0) if m["pos"] is None else _vec(m["pos"], 3, f"{where}.pos"),
        euler_deg=(0.0, 0.0, 0.0) if m["euler_deg"] is None
        else _vec(m["euler_deg"], 3, f"{where}.euler_deg"),
        color=None if m["color"] is None else _color(m["color"], f"{where}.color"),
        texture=None if m["texture"] is None else resolve(m["texture"], "texture", (".png",)))


def _parse_visual(data: Any, folder: Path | None) -> VisualSpec:
    """The optional, purely cosmetic ``visual:`` block. Unknown keys are
    errors (typos); an unknown ``style`` only warns and draws the generic
    look, so a model written for a newer zoo still loads."""
    if data is None:
        return VisualSpec()
    v = _section(data, "visual", {"style": "generic", "colors": None, "proportions": None,
                                  "body_mesh": None, "wing_mesh": None, "accent": None})
    style = str(v["style"])
    accent = None if v["accent"] is None else str(v["accent"])
    if accent not in (None, "stripe", "feather", "none"):
        raise SpecError(f"'visual.accent' must be stripe, feather or none, got {accent!r}")
    if style not in VISUAL_STYLES:
        import warnings
        warnings.warn(f"visual.style {style!r} is not one of {list(VISUAL_STYLES)}; "
                      "drawing the generic look", stacklevel=3)
    colors = _section(v["colors"], "visual.colors", {k: None for k in VISUAL_COLORS})
    props = _section(v["proportions"], "visual.proportions", dict.fromkeys(VISUAL_PROPORTIONS))
    proportions = []
    for key, value in props.items():
        if value is None:
            continue
        x = _num(value, f"visual.proportions.{key}")
        if key == "posture_deg":
            if not -90.0 <= x <= 90.0:
                raise SpecError("'visual.proportions.posture_deg' must be in [-90, 90]")
        elif not (3 <= x <= 16 and x == int(x) if key in ("feathers", "tail_feathers") else 0.25 <= x <= 4.0):
            raise SpecError(f"'visual.proportions.{key}' is a size factor in [0.25, 4], got {x}")
        proportions.append((key, x))
    return VisualSpec(
        style=style,
        colors=tuple((k, _color(c, f"visual.colors.{k}")) for k, c in colors.items()
                     if c is not None),
        proportions=tuple(proportions),
        body_mesh=_parse_mesh_file(v["body_mesh"], "visual.body_mesh", folder),
        wing_mesh=_parse_mesh_file(v["wing_mesh"], "visual.wing_mesh", folder),
        accent=accent)


def _validate_wrist_shape(w: WingPairSpec, where: str) -> None:
    """Bounds of the optional wrist geometry and fold-schedule keys."""
    general = {"fold_axis_tilt_deg": 0.0, "hand_sweep_deg": 0.0, "fold_overlap": 1.0,
               "fold_profile": "cosine", "fold_phase_deg": 0.0, "fold_duty": 0.5,
               "fold_sharpness": 4.0, "fold_table": None}
    if w.wrist is None and any(getattr(w, k) != v for k, v in general.items()):
        raise SpecError(f"'{where}': the wrist keys {sorted(general)} need a 'wrist'")
    if not 0.0 <= w.fold_axis_tilt_deg <= FOLD_AXIS_TILT_MAX_DEG:
        raise SpecError(f"'{where}.fold_axis_tilt_deg' must be in [0, "
                        f"{FOLD_AXIS_TILT_MAX_DEG:g}], got {w.fold_axis_tilt_deg}")
    if not 0.0 <= w.hand_sweep_deg <= HAND_SWEEP_MAX_DEG:
        raise SpecError(f"'{where}.hand_sweep_deg' must be in [0, {HAND_SWEEP_MAX_DEG:g}], "
                        f"got {w.hand_sweep_deg}")
    if not 0.0 <= w.fold_overlap <= 1.0:
        raise SpecError(f"'{where}.fold_overlap' must be in [0, 1], got {w.fold_overlap}")
    if w.fold_profile not in FOLD_PROFILES:
        raise SpecError(f"'{where}.fold_profile' must be one of {list(FOLD_PROFILES)}, "
                        f"got {w.fold_profile!r}")
    if abs(w.fold_phase_deg) > 180.0:
        raise SpecError(f"'{where}.fold_phase_deg' must be within +/-180")
    if not 0.05 <= w.fold_duty <= 0.95:
        raise SpecError(f"'{where}.fold_duty' must be in [0.05, 0.95], got {w.fold_duty}")
    if not 0.5 <= w.fold_sharpness <= 50.0:
        raise SpecError(f"'{where}.fold_sharpness' must be in [0.5, 50], got {w.fold_sharpness}")
    if (w.fold_profile == "table") != (w.fold_table is not None):
        raise SpecError(f"'{where}': fold_profile 'table' needs a fold_table (and only it)")
    if w.fold_table is not None:
        if not 4 <= len(w.fold_table) <= 720:
            raise SpecError(f"'{where}.fold_table' needs 4..720 values")
        if not all(0.0 <= v <= 1.0 for v in w.fold_table):
            raise SpecError(f"'{where}.fold_table' values are fractions of fold_stroke in [0, 1]")


def _validate_mechanisms(w: WingPairSpec, where: str) -> None:
    """Bounds of the optional wing mechanisms of one wing pair."""
    if abs(w.camber_deg) > CAMBER_MAX_DEG:
        raise SpecError(f"'{where}.camber_deg' must be within +/-{CAMBER_MAX_DEG:g} deg, "
                        f"got {w.camber_deg}")
    if w.surface == "membrane" and w.camber_deg < 0:
        raise SpecError(f"'{where}.camber_deg' of a membrane is a magnitude (it billows "
                        "towards whichever side is loaded): must be >= 0")
    if not 0.0 <= w.permeability <= PERMEABILITY_MAX:
        raise SpecError(f"'{where}.permeability' must be in [0, {PERMEABILITY_MAX}], "
                        f"got {w.permeability}")
    if not 0.0 <= w.valve_from <= 0.95:
        raise SpecError(f"'{where}.valve_from' must be in [0, 0.95], got {w.valve_from}")
    for key in ("twist_root_deg", "twist_tip_deg"):
        if abs(getattr(w, key)) > TWIST_MAX_DEG:
            raise SpecError(f"'{where}.{key}' must be within +/-{TWIST_MAX_DEG:g} deg")
    if not 0.0 <= w.stroke_deviation_deg <= STROKE_DEVIATION_MAX_DEG:
        raise SpecError(f"'{where}.stroke_deviation_deg' (peak-to-peak) must be in "
                        f"[0, {STROKE_DEVIATION_MAX_DEG:g}], got {w.stroke_deviation_deg}")
    if abs(w.stroke_deviation_phase_deg) > 180.0:
        raise SpecError(f"'{where}.stroke_deviation_phase_deg' must be within +/-180")
    if abs(w.feather_phase_deg) > 90.0:
        raise SpecError(f"'{where}.feather_phase_deg' must be within +/-90")
    if abs(w.shoulder_sweep_deg) > SHOULDER_SWEEP_MAX_DEG:
        raise SpecError(f"'{where}.shoulder_sweep_deg' must be within "
                        f"+/-{SHOULDER_SWEEP_MAX_DEG:g}, got {w.shoulder_sweep_deg}")
    lo, hi = FEATHER_GAIN_RANGE
    for key in ("feather_root_gain", "feather_tip_gain"):
        if not lo <= getattr(w, key) <= hi:
            raise SpecError(f"'{where}.{key}' must be in [{lo:g}, {hi:g}], "
                            f"got {getattr(w, key)}")
    if w.wrist is not None:
        lo, hi = WRIST_RANGE
        if not lo <= w.wrist <= hi:
            raise SpecError(f"'{where}.wrist' (fraction of the span) must be in "
                            f"[{lo:g}, {hi:g}], got {w.wrist}")
        if not 0.0 < w.fold_max_deg <= FOLD_MAX_DEG:
            raise SpecError(f"'{where}.fold_max_deg' must be in (0, {FOLD_MAX_DEG:g}], "
                            f"got {w.fold_max_deg}")
    if not 0.0 < w.fold_rate_max_deg_s <= FOLD_RATE_MAX_DEG_S:
        raise SpecError(f"'{where}.fold_rate_max_deg_s' must be in (0, "
                        f"{FOLD_RATE_MAX_DEG_S:g}], got {w.fold_rate_max_deg_s}")
    _validate_wrist_shape(w, where)
    sp = w.spring
    if sp is not None:
        for key in ("flap_stiffness", "feather_stiffness"):
            if getattr(sp, key) < 0.0:
                raise SpecError(f"'{where}.spring.{key}' must be >= 0, got {getattr(sp, key)}")
        if not SPRING_LOSS_MIN <= sp.loss <= 1.0:
            raise SpecError(f"'{where}.spring.loss' (fraction of the stored energy lost per "
                            f"load-unload) must be in [{SPRING_LOSS_MIN:g}, 1], got {sp.loss}")
        if abs(sp.flap_rest_deg) > 90.0:
            raise SpecError(f"'{where}.spring.flap_rest_deg' must be within +/-90, "
                            f"got {sp.flap_rest_deg}")
        if sp.feather_rest_deg is not None and abs(sp.feather_rest_deg) > 180.0:
            raise SpecError(f"'{where}.spring.feather_rest_deg' must be within +/-180, "
                            f"got {sp.feather_rest_deg}")


def validate(spec: ModelSpec) -> None:
    """Check physical sanity and the zoo's fairness rules; raise SpecError.

    Every bound below is a fairness rule (see the constants at the top of the
    module and docs/physics.md): a value outside it would buy performance
    the model does not pay for anywhere else in the simulation."""
    def positive(value: float, where: str) -> None:
        if not value > 0:
            raise SpecError(f"'{where}' must be > 0, got {value}")

    def non_negative(value: float, where: str) -> None:
        if value < 0:
            raise SpecError(f"'{where}' must be >= 0, got {value}")

    if not MASS_MIN <= spec.mass <= MASS_MAX:
        raise SpecError(f"mass {spec.mass} kg is outside the allowed range "
                        f"[{MASS_MIN}, {MASS_MAX}] kg")

    # --- fuselage ---
    body = spec.body
    positive(body.length, "body.length")
    positive(body.radius, "body.radius")
    density = spec.mass / spec.body_volume
    if density > BODY_DENSITY_MAX:
        raise SpecError(
            f"the whole mass must fit in the fuselage capsule (length {body.length} m, radius "
            f"{body.radius} m): that gives a density of {density:.0f} kg/m^3, above the maximum "
            f"{BODY_DENSITY_MAX:.0f} kg/m^3. Make the fuselage larger.")
    cda_min = BODY_CD_MIN * math.pi * body.radius ** 2
    if body.CdA < cda_min * (1 - 1e-9):
        raise SpecError(
            f"body.CdA {body.CdA:.3g} m^2 is below the minimum {cda_min:.3g} m^2 "
            f"(Cd {BODY_CD_MIN} on the frontal area pi * radius^2)")
    if body.inertia is not None:
        for i, v in enumerate(body.inertia):
            positive(v, f"body.inertia[{i}]")
        ixx, iyy, izz = body.inertia
        if ixx + iyy < izz or iyy + izz < ixx or ixx + izz < iyy:
            raise SpecError("body.inertia violates the triangle inequality "
                            "(not a physical rigid body)")
        floor = INERTIA_MIN_FRACTION * spec.inertia_estimate
        for axis, v, f in zip("xyz", body.inertia, floor):
            if v < f * (1 - 1e-9):
                raise SpecError(
                    f"body.inertia I{axis}{axis} = {v:.3g} kg m^2 is below {INERTIA_MIN_FRACTION} x "
                    f"the default estimate ({f:.3g} kg m^2); a lighter-than-physical inertia "
                    "would make attitude control easier for free")

    # --- aerodynamic coefficients ---
    aero = spec.aero
    if not 0.0 < aero.CL_max <= CL_MAX_MAX:
        raise SpecError(f"aero.CL_max {aero.CL_max} must be in (0, {CL_MAX_MAX}] "
                        "(flat-plate lift peaks at about 1.2-1.8)")
    if aero.CD_max < CD_MAX_MIN:
        raise SpecError(f"aero.CD_max {aero.CD_max} must be >= {CD_MAX_MIN} "
                        "(a flat plate broadside to the flow)")
    if aero.CD_max < aero.CL_max:
        raise SpecError(f"aero.CD_max {aero.CD_max} must be >= aero.CL_max {aero.CL_max} "
                        "(a plate's drag at 90 deg is never below its peak lift)")

    def check_cd0(value: float, where: str) -> None:
        if value < CD0_MIN:
            raise SpecError(f"'{where}' {value} must be >= {CD0_MIN} (skin friction alone "
                            "gives about 0.02-0.03 at these Reynolds numbers)")
        if value > aero.CD_max:
            raise SpecError(f"'{where}' {value} must be <= aero.CD_max {aero.CD_max}")

    check_cd0(aero.CD0, "aero.CD0")

    # --- limits ---
    lim = spec.limits
    positive(lim.f_max, "limits.f_max")
    positive(lim.stroke_amp_max_deg, "limits.stroke_amp_max_deg")
    if lim.stroke_amp_max_deg > STROKE_AMP_MAX_DEG:
        raise SpecError(f"limits.stroke_amp_max_deg {lim.stroke_amp_max_deg} exceeds "
                        f"the zoo maximum of {STROKE_AMP_MAX_DEG} deg")
    for name in LimitsSpec.__dataclass_fields__:
        non_negative(getattr(lim, name), f"limits.{name}")
        if name.endswith("_deg") and getattr(lim, name) > ANGLE_LIMIT_MAX_DEG:
            raise SpecError(f"limits.{name} {getattr(lim, name)} exceeds the zoo maximum "
                            f"of {ANGLE_LIMIT_MAX_DEG:g} deg")

    # --- wings ---
    for i, w in enumerate(spec.wings):
        where = f"wings[{i}]"
        positive(w.span, f"{where}.span")
        positive(w.chord, f"{where}.chord")
        positive(w.flip_sharpness, f"{where}.flip_sharpness")
        if not 0.0 < w.taper <= 2.0:
            raise SpecError(f"'{where}.taper' must be in (0, 2], got {w.taper}")
        if w.root[1] < 0:
            raise SpecError(f"'{where}.root' is the LEFT wing hinge: y must be >= 0")
        hinge = math.sqrt(sum(c * c for c in w.root))
        if hinge > body.length / 2 + 1e-12:
            raise SpecError(f"'{where}.root' is {hinge:.3g} m from the CoM: wing hinges must "
                            f"be on the fuselage, within half the body length "
                            f"({body.length / 2:.3g} m)")
        if w.CD0 is not None:
            check_cd0(w.CD0, f"{where}.CD0")
        if w.chord > 2.0 * w.span:
            raise SpecError(f"'{where}': chord {w.chord} m is more than twice the span")
        tip_speed = 2 * math.pi * lim.f_max * math.radians(lim.stroke_amp_max_deg) * w.span
        if tip_speed > TIP_SPEED_MAX:
            raise SpecError(f"'{where}': peak tip speed 2*pi*f_max*stroke_amp_max*span"
                            f" = {tip_speed:.1f} m/s exceeds {TIP_SPEED_MAX} m/s")
        _validate_mechanisms(w, where)

    if spec.wing_loading < WING_LOADING_MIN:
        raise SpecError(f"wing loading {spec.wing_loading:.3f} kg/m^2 (mass / total wing "
                        f"area) is below the minimum {WING_LOADING_MIN} kg/m^2")

    # --- tail ---
    t = spec.tail
    for name in ("h_area", "v_area", "elevator_max_deg", "rudder_max_deg"):
        non_negative(getattr(t, name), f"tail.{name}")
    for name in ("elevator_max_deg", "rudder_max_deg"):
        if getattr(t, name) > ANGLE_LIMIT_MAX_DEG:
            raise SpecError(f"tail.{name} exceeds the zoo maximum of {ANGLE_LIMIT_MAX_DEG:g} deg")
    for area, arm in (("h_area", "h_arm"), ("v_area", "v_arm")):
        if getattr(t, area) > 0:
            positive(getattr(t, arm), f"tail.{arm}")
            if getattr(t, arm) > body.length:
                raise SpecError(f"tail.{arm} {getattr(t, arm)} m is longer than the body "
                                f"({body.length} m)")
    lo_fan, hi_fan = FAN_RANGE
    if not lo_fan <= t.fan_min <= 1.0 <= t.fan_max <= hi_fan:
        raise SpecError(f"tail.fan_min / fan_max must satisfy {lo_fan} <= fan_min <= 1 <= "
                        f"fan_max <= {hi_fan}, got {t.fan_min}, {t.fan_max}")
    if t.fan_max > t.fan_min and t.h_area <= 0:
        raise SpecError("a fanning tail (fan_max > fan_min) needs a horizontal tail (h_area > 0)")
    tail_max = TAIL_AREA_MAX_FRACTION * spec.wing_area
    spread = t.h_area * t.fan_max
    if spread + t.v_area > tail_max * (1 + 1e-9):
        raise SpecError(f"tail area h_area * fan_max + v_area = {spread + t.v_area:.4g} m^2 "
                        f"exceeds {TAIL_AREA_MAX_FRACTION} x the wing area ({tail_max:.4g} m^2)")

    # --- structural mass floor ---
    if spec.mass < spec.min_mass * (1 - 1e-9):
        raise SpecError(
            f"mass {spec.mass * 1000:.4g} g is below the structural minimum "
            f"{spec.min_mass * 1000:.4g} g of its wings and mechanisms (wing area x areal "
            "density of the surface type + fold joints, feather valves, tail fan, hinge "
            "springs; see docs/physics.md)")

    # --- launch, cruise speed, timing ---
    non_negative(spec.launch.speed, "launch.speed")
    non_negative(spec.cruise_speed, "cruise_speed")
    if spec.launch.speed > LAUNCH_SPEED_MAX_FACTOR * spec.cruise_speed + 1e-9:
        raise SpecError(f"launch.speed {spec.launch.speed} m/s exceeds {LAUNCH_SPEED_MAX_FACTOR} x "
                        f"cruise_speed ({spec.cruise_speed} m/s): the launch speed is free "
                        "kinetic energy, so it is tied to the speed the model really cruises at")
    if abs(spec.launch.pitch_deg) > LAUNCH_PITCH_MAX_DEG:
        raise SpecError(f"|launch.pitch_deg| must be <= {LAUNCH_PITCH_MAX_DEG:g}, "
                        f"got {spec.launch.pitch_deg}")
    lo_rate, hi_rate = CONTROL_RATE_RANGE
    if not lo_rate <= spec.control_rate <= hi_rate:
        raise SpecError(f"control_rate {spec.control_rate} Hz must be in "
                        f"[{lo_rate:g}, {hi_rate:g}] Hz")
    tau_min = 1.0 / (2.0 * lim.f_max)
    if spec.actuator_tau < tau_min * (1 - 1e-9):
        raise SpecError(f"actuator_tau {spec.actuator_tau} s is faster than the minimum "
                        f"1/(2 f_max) = {tau_min:.4g} s")

    lo, hi = spec.command_bounds()
    values = spec.defaults.to_array(spec.defaults)
    for name, v, a, b in zip(COMMAND_FIELDS, values, lo, hi):
        if not a - 1e-9 <= v <= b + 1e-9:
            plain = name in ("freq", "tail_fan")
            unit = {"freq": "Hz", "tail_fan": "x area"}.get(name, "deg")
            shown = (v, a, b) if plain else tuple(map(math.degrees, (v, a, b)))
            raise SpecError(f"default {name} = {shown[0]:.4g} {unit} is outside its limits "
                            f"[{shown[1]:.4g}, {shown[2]:.4g}] {unit}")
