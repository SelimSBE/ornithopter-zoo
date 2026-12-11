"""Unsteady reduced-order blade-element aerodynamics (``aero_model="unsteady"``).

This is the second aerodynamic model of the engine. It sits next to the
quasi-steady flat plate of ``aero.py`` (the default, ``"quasi_steady"``) and
uses the same strips, the same induced flow (:class:`~ornizoo.aero.InducedFlow`),
the same tail and fuselage and the same per-step interface
(:meth:`prepare` once per control period, :meth:`wrench` once per physics
step). Every equation and constant is listed, with its source, in
docs/physics.md "Unsteady aerodynamic model"; this docstring is the summary.

Per wing strip (chord c, span width dr, feather axis at FEATHER_AXIS = 1/4 of
the chord behind the leading edge), with u_c, u_n the air velocity relative to
the strip at the axis (as in aero.py) and r the pitch rate of the plate
relative to the air (feathering rate + body rotation about the strip's
c x n axis):

1. Translational force, blended between two polars by
   W = w_Re(Re) * f(alpha_e):

   * separated / leading-edge-vortex polar (always available), camber
     aware: a pressure force CN90(Re) sin(alpha + delta) along the plate
     normal leaned towards the leading edge by gamma = 3.3 delta_load
     sin(1.5 alpha) (leading-edge thrust of a cambered wing; none when
     delta = 0), CN90 3.20 at Re 1e2 (Dickinson et al. 1999 fits, flat) to
     1.75 at Re 1e4 (Kruyt et al. 2014, upright wing), plus the strip's skin
     friction max(CD0, 2.656 / sqrt(Re)) along the flow (laminar plate, both
     sides). polar="d99" keeps the stage-0 version (the 1999 CL, CD fits);
   * attached-flow polar with full leading-edge suction (thin-airfoil
     theory): CL = pi sin(2 alpha_e), CD = max(CD0, 2.656 / sqrt(Re)),
     where alpha_e is the angle of the Wagner-lagged normal velocity at the
     3/4-chord point (Pistolesi: this carries the quasi-steady rotational
     circulation of Theodorsen's theory, C_rot = pi (3/4 - x_axis));
   * w_Re rises smoothly from 0 at Re = 1e4 to 1 at Re = 1e5 (no attached
     flow with leading-edge suction at insect and hummingbird Reynolds
     numbers; 1e3 to 1e4 for polar="d99");
     f(alpha_e) = 1 / (1 + exp((|alpha_e| - 12 deg) / 2 deg)) is the attached
     fraction (stall), lagged by T_F = 3 semichords of travel (dynamic-stall
     delay of separation, Leishman-Beddoes type).

2. Rotational circulation in the separated part (Sane & Dickinson 2002):
   f_n = (1 - W) pi (xi_34 - x_axis) rho |u| c^2 dr r, at the 1/4-chord.
   Rotational damping (chordwise cross-flow drag of the rotating plate,
   coefficient CN90(Re) of the separated polar) as a pure torque.

3. Added mass (2D flat plate, Kirchhoff / Theodorsen non-circulatory terms):
   f_n = m22 d(u_n at mid-chord)/dt at the mid-chord, f_c = -m22 r u_n,mid
   (together: the time derivative of the impulse m22 u_n,mid n, zero mean
   over a periodic motion), M = -m33 dr/dt, m22 = rho pi c^2 / 4 dr,
   m33 = rho pi c^4 / 128 dr. The Munk moment is left out (the 1/4-chord
   circulatory lift already carries the steady moment).

4. Wing inertia: every strip is a point mass at its mid-chord (areal density
   of the fairness mass floor, spec.AREAL_DENSITY, or with wing_mass="scaled"
   proportional to wing length below it) plus a chordwise moment of
   inertia; the reaction of their relative acceleration acts on the body
   (precomputed per control period: the wing motion is prescribed), and the
   change of their kinetic energy is inertial power at the actuator.

5. Chordwise centre of pressure: Dickinson et al. (1999) fit for the
   separated part, the 1/4-chord for the attached part, so the strips have a
   pitching moment about the feather axis.

Power at the actuator, per wing: P_w = sum over its strips of
(-F . w - M r_feather) + P_inertial + P_spring, and the engine counts
sum_w max(0, P_w): no energy comes back from the air. P_spring is the rate
of change of the energy of the hinge springs declared in model.yaml
(wings[i].spring: 1/2 k (angle - rest)^2 about the flap hinge and the
feather axis), plus the fraction ``loss`` of every energy input; the spring
torque is internal (body-wing), so it changes no body force. Without a
spring the inertial power is paid in full. ``elastic_recovery`` is an
internal test option only.

Wake capture is NOT modelled (no transferable reduced-order model; the
momentum inflow carries only the mean wake). With this model feathering
costs power, so the engine governs the feather fields and lets them only
creep once the battery is empty (Simulation._feather_costs).

The quasi-steady model is a limit of this one: ``AeroOptions(polar="plate",
...)`` with every unsteady term off (:data:`QUASI_STEADY_LIMIT`) reproduces
``aero.AeroModel`` to round-off (tested).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np

from .aero import (MEMBRANE_ALPHA, MEMBRANE_CHORDS, RHO, VALVE_ALPHA, AeroModel,
                   AeroPlan, plate_force)
from .kinematics import WingKinematics, cross3
from .spec import AREAL_DENSITY, FOLD_JOINT_AREAL, FOLD_JOINT_MASS, VALVE_MASS, ModelSpec

NU = 1.5e-5                       # kinematic viscosity of air, m^2/s (20 C)
FEATHER_AXIS = 0.25               # feather (pitch) axis, fraction of chord behind the LE

# Wagner function, R. T. Jones' two-exponential approximation in semichords s:
# phi(s) = 1 - 0.165 exp(-0.0455 s) - 0.335 exp(-0.3 s)
JONES_A = np.array([0.165, 0.335])
JONES_B = np.array([0.0455, 0.3])

STALL_ALPHA = math.radians(12.0)  # attached fraction f = 1/2 here ...
STALL_WIDTH = math.radians(2.0)   # ... over this width (logistic)
DYN_STALL_TF = 3.0                # lag of f, semichords of travel
# w_Re: 0 below, 1 above (smooth in log Re). "literature" polar: no attached
# flow with leading-edge suction up to Re 1e4 (the revolving hummingbird wing
# of Kruyt et al. 2014 at Re ~1e4 has the low-angle drag of a normal force,
# CD ~ CL tan(alpha) + friction; Lentink & Dickinson 2009: the LEV of a
# revolving wing persists up to Re 14,000, the highest they tested); full
# attached flow from 1e5, where smooth airfoils behave conventionally
# (Lissaman 1983, Annu Rev Fluid Mech 15:223; from memory, not re-checked).
# Set without looking at the glide checks. The stage-0 polar ("d99") used
# 1e3..1e4.
RE_ATTACHED = (1.0e4, 1.0e5)
RE_ATTACHED_D99 = (1.0e3, 1.0e4)
# Separated / LEV polar of the "literature" model, camber-aware. The
# pressure force has magnitude CN90(Re) sin(alpha + delta) (delta: camber,
# the zero-lift angle shift, on the loaded side) and acts along the plate
# normal leaned forward, towards the leading edge, by
#     gamma = LEV_TILT_PER_CAMBER * delta * sin(1.5 alpha)
# (leading-edge thrust of a cambered wing with a LEV); skin friction acts
# along the flow. delta = 0 gives a pure normal force (Sane & Dickinson
# 2001: "the net aerodynamic force is nearly perpendicular to the wing
# surface"; Usherwood & Ellington 2002). Fitted constants, and to what:
#  * CN90_LOW: Dickinson et al. 1999 fit (flat robotic fly wing, Re ~ 1e2):
#    CN = CL cos a + CD sin a of the fit gives CN / sin a = 3.47 (least
#    squares, 0-90 deg), minus the model's own friction at Re 1e2 (0.27): 3.20;
#  * CN90_HIGH, LEV_TILT_PER_CAMBER and the camber of the wing (9.0 deg,
#    i.e. 7.9 % circular-arc camber; Maeda et al. 2017 measured 7.7 % mean
#    in the hovering downstroke): least squares on the UPRIGHT (cambered)
#    Calypte anna wing of Kruyt et al. 2014 (CL and CD, 5-90 deg); CN90_HIGH
#    then rescaled through the simulated spinner with momentum inflow at
#    Re 1e4. Held out: the inverted wing, all flapping, hover and glide cases.
# The Re ramp of CN90 is kept: the two anchors differ by 1.8x and a constant
# would miss one of them; Lentink & Dickinson 2009 report weak Re dependence
# for one wing, so the ramp may be a wing/rig difference, not Re.
CN90_LOW = 3.20
CN90_HIGH = 1.75
LEV_TILT_PER_CAMBER = 3.3
LEV_TILT_MAX = 2.0 / 3.0     # rad: keeps |gamma| <= alpha (no negative pressure drag)
# Wing areal density proportional to wing length R (wing_mass="scaled"):
# sigma = rho_w h R with wing density rho_w = 1200 kg/m^3 and dimensionless
# thickness h = 5.4e-4, measured on Drosophila and found isometric over a
# threefold size range of drosophilid flies (Lehmann & Dickinson 1997, J Exp
# Biol 200:1133, Table 1 and Methods). Built flapping-robot wings (Mylar on
# carbon spars) follow m = 3e-4 R^3 (mg, R in mm), i.e. sigma ~ 1.0 R at
# aspect ratio 3.2 (Nabawy & Marcinkeviciute 2021, R Soc Open Sci 8:210452,
# eq. 2.5, from the data of Roll et al.). Capped at the fairness floor,
# reached at R = 0.46 m.
WING_AREAL_PER_LENGTH = 1200.0 * 5.4e-4      # kg/m^2 per m of wing length (0.648)
RE_CN90 = (1.0e2, 1.0e4)          # CN90 goes from LOW to HIGH between these (smooth in log Re)

# Dickinson, Lehmann & Sane (1999) revolving-wing fits (alpha in rad here):
#   CL = 0.225 + 1.58 sin(2.13 alpha - 7.2 deg)
#   CD = 1.92 - 1.55 cos(2.04 alpha - 9.82 deg)
#   x_cp / c = 0.05 + 0.82 alpha / pi   (centre of pressure from the leading edge)
_CL_D = (0.225, 1.58, 2.13, math.radians(7.2))
_CD_D = (1.92, 1.55, 2.04, math.radians(9.82))
_CP_D = (0.05, 0.82)


def cl_dickinson(a):
    """Lift coefficient of the separated / LEV polar at the folded angle of
    attack a in [0, pi/2]. The fit is made exactly zero at 0 and 90 deg by
    subtracting its end values linearly (|correction| <= 0.10), so the lift
    is odd about both angles."""
    c0, c1, k, p = _CL_D
    raw = c0 + c1 * np.sin(k * a - p)
    end0 = c0 + c1 * math.sin(-p)
    end90 = c0 + c1 * math.sin(k * math.pi / 2 - p)
    t = a * (2.0 / math.pi)
    return raw - end0 * (1.0 - t) - end90 * t


def cd_dickinson_rise(a):
    """CD(a) - CD(0) of the Dickinson et al. (1999) fit: the pressure-drag rise
    with angle of attack (the zero-alpha value is replaced by the strip's skin
    friction)."""
    c0, c1, k, p = _CD_D
    return c1 * (math.cos(-p) - np.cos(k * a - p))


CD90_RISE = float(cd_dickinson_rise(math.pi / 2))   # 3.03: + CD0 = CD at 90 deg


def friction_cd(re):
    """Laminar flat-plate skin friction, both sides (Blasius): 2 x 1.328 / sqrt(Re)."""
    return 2.656 / np.sqrt(np.maximum(re, 1.0))


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _log_ramp(re, band):
    lo, hi = math.log10(band[0]), math.log10(band[1])
    return smoothstep((np.log10(np.maximum(re, 1.0)) - lo) / (hi - lo))


def reynolds_weight(re, band=RE_ATTACHED):
    """w_Re: 0 (separated/LEV polar only) below band[0], 1 (attached flow
    available) above band[1], smooth in log10 Re."""
    return _log_ramp(re, band)


def cn90(re):
    """Normal-force coefficient at 90 deg of the separated / LEV polar
    (``CN = cn90(Re) sin(alpha)``): CN90_LOW at Re <= 1e2, CN90_HIGH at
    Re >= 1e4, smooth in log10 Re between."""
    return CN90_LOW + (CN90_HIGH - CN90_LOW) * _log_ramp(re, RE_CN90)


def attached_fraction(alpha_abs):
    """Static attached-flow fraction f(|alpha|) (1 attached, 0 stalled)."""
    return 1.0 / (1.0 + np.exp((alpha_abs - STALL_ALPHA) / STALL_WIDTH))


# Tables for the per-step interpolation (0.5 deg steps, 0..90 deg; Re on a
# log grid). Linear interpolation error < 0.002 in CL, CD.
_TABLE_A = np.linspace(0.0, math.pi / 2, 181)
_TABLE_CL = cl_dickinson(_TABLE_A)
_TABLE_CD = cd_dickinson_rise(_TABLE_A)
_TABLE_XCP = _CP_D[0] + _CP_D[1] * _TABLE_A / math.pi
_TABLE_F = attached_fraction(_TABLE_A)
_TABLE_RE = np.logspace(math.log10(RE_ATTACHED[0]), math.log10(RE_ATTACHED[1]), 41)
_TABLE_WRE = reynolds_weight(_TABLE_RE)
_TABLE_RE_D99 = np.logspace(math.log10(RE_ATTACHED_D99[0]), math.log10(RE_ATTACHED_D99[1]), 41)
_TABLE_WRE_D99 = reynolds_weight(_TABLE_RE_D99, RE_ATTACHED_D99)
# "literature" polar: Re-dependent stall angle instead of a Re weight:
# alpha_s(Re) = STALL_ALPHA * log10(Re / RE_ATTACHED[0]) / log10(RE_ATTACHED[1] / RE_ATTACHED[0]),
# capped at STALL_ALPHA above RE_ATTACHED[1] and at -STALL_ALPHA / 2 below
# (no attached flow at any angle). Thin wings between Re 1e4 and 1e5 keep
# attached flow at low angles of attack only.
def stall_angle(re):
    x = np.log10(np.maximum(re, 1.0) / RE_ATTACHED[0]) / math.log10(RE_ATTACHED[1] / RE_ATTACHED[0])
    return STALL_ALPHA * np.clip(x, -0.5, 1.0)


_TABLE_RE_AS = np.logspace(math.log10(RE_ATTACHED[0]) - 0.5, math.log10(RE_ATTACHED[1]), 61)
_TABLE_AS = stall_angle(_TABLE_RE_AS)
_TABLE_RE_CN = np.logspace(math.log10(RE_CN90[0]), math.log10(RE_CN90[1]), 41)
_TABLE_CN90 = cn90(_TABLE_RE_CN)
JONES_NB = -JONES_B
try:                                   # np.interp without its Python wrapper
    from numpy._core.multiarray import interp as _interp
except ImportError:                    # numpy < 2
    from numpy.core.multiarray import interp as _interp
JONES_A0 = 1.0 - float(JONES_A.sum())


# --- model selection --------------------------------------------------------------

@dataclass(frozen=True)
class AeroOptions:
    """Settings of the unsteady model. The defaults are the full model;
    :data:`QUASI_STEADY_LIMIT` switches everything off and reproduces the
    quasi-steady flat plate of ``aero.py``.

    polar: "literature" (regime-blended normal-force LEV / thin-airfoil
        polars, the model's own coefficients), "d99" (the stage-0 version of
        it: Dickinson et al. 1999 CL, CD fits as the separated polar and the
        attached band at Re 1e3-1e4; kept for comparison) or "plate" (the
        author's CL_max, CD_max, CD0 flat plate of aero.py, camber, membrane
        and valves included).
    rotational: rotational circulation and rotational damping.
    added_mass: added-mass force and moment.
    wagner: Wagner (Jones) lag of the attached circulation.
    dynamic_stall: lag of the attached fraction f.
    centre_of_pressure: chordwise centre of pressure (pitching moments);
        off = every force acts on the feather axis.
    inertia: wing mass (reaction on the body and inertial power).
    elastic_recovery: INTERNAL TEST OPTION (not a model setting): fraction
        of the inertial power returned by an ideal frequency-independent
        spring (0 = none, the default; 1 = perfect). Models declare a real
        spring in model.yaml instead (``wings[i].spring``), simulated as a
        hinge torque with losses, see :class:`UnsteadyAeroModel`.
    springs: simulate the springs declared in model.yaml (default True).
    wing_mass: "floor" (default): wing strips at the fairness areal density
        (spec.AREAL_DENSITY); "scaled": that density x min(1, R / R_ref),
        R the wing length, i.e. areal density proportional to wing length
        below R_ref = 0.46 m (WING_AREAL_PER_LENGTH), as measured wings are;
        "custom": the masses ``strip_mass_kg`` (one value per strip, root to
        tip, the same on every wing), e.g. from a hardware mass budget.
        Inertia only: ``min_mass`` (fairness) is unchanged.
    strip_mass_kg: per-strip wing masses for wing_mass="custom" (kg).
    mass_chord_frac: optional chordwise position of each strip's mass
        (fraction of the chord from the leading edge; default 0.5, the
        mid-chord), e.g. a spar near the leading edge.
    rot_gain: multiplier of the separated rotational circulation (default
        1, the thin-airfoil value pi c^2 (3/4 - x0) r). ROT_GAIN_DVM = 1.5 is
        the value fitted to the 2-D discrete-vortex reference (stroke
        reversal, no-wake hover set; docs/physics.md); UNSTEADY_DVM uses it.
    re_stall: experimental, "literature" polar only (default False): instead
        of the Re weight w_Re, attached flow below a stall angle that grows
        with Re (stall_angle), judged on the incidence to the chord. Not
        calibrated against any low-Re airfoil data (see docs/physics.md).
    camber_moment: "literature" polar only (default False): the attached
        lift that camber adds acts at mid-chord, not at the quarter chord
        (thin-airfoil theory: a parabolic arc of zero-lift angle -delta has
        Cm_c/4 = -pi delta / 2). Adds the nose-down moment
        -(pi / 2) sin(delta) cos(alpha) rho/2 U^2 c^2 dr x the attached weight
        about each strip's quarter chord. Found missing by the comparison with
        Ptera Software at crow scale (docs/physics.md, "Reference solver:
        Ptera Software"); off by default so published results do not move.
    power_clip: "wing" (counted power = sum over wings of max(0, P_wing),
        a rigid wing passes energy between its strips) or "strip" (sum over
        strips of max(0, P_strip), as in aero.py).
    """

    polar: str = "literature"
    rotational: bool = True
    added_mass: bool = True
    wagner: bool = True
    dynamic_stall: bool = True
    centre_of_pressure: bool = True
    inertia: bool = True
    elastic_recovery: float = 0.0
    power_clip: str = "wing"
    springs: bool = True
    wing_mass: str = "floor"
    re_stall: bool = False
    rot_gain: float = 1.0
    camber_moment: bool = False
    strip_mass_kg: tuple | None = None
    mass_chord_frac: tuple | None = None

    def __post_init__(self):
        if self.polar not in ("literature", "d99", "plate"):
            raise ValueError(f"polar must be 'literature', 'd99' or 'plate', got {self.polar!r}")
        if self.wing_mass not in ("floor", "scaled", "custom"):
            raise ValueError(f"wing_mass must be 'floor', 'scaled' or 'custom', "
                             f"got {self.wing_mass!r}")
        if (self.wing_mass == "custom") != (self.strip_mass_kg is not None):
            raise ValueError("wing_mass='custom' needs strip_mass_kg (and only it)")
        if self.strip_mass_kg is not None and any(m < 0 for m in self.strip_mass_kg):
            raise ValueError("strip_mass_kg must be >= 0")
        if self.mass_chord_frac is not None and not all(0.0 <= x <= 1.0
                                                         for x in self.mass_chord_frac):
            raise ValueError("mass_chord_frac must be in [0, 1] (fraction of chord from the LE)")
        if self.power_clip not in ("wing", "strip"):
            raise ValueError(f"power_clip must be 'wing' or 'strip', got {self.power_clip!r}")
        if not 0.0 <= self.elastic_recovery <= 1.0:
            raise ValueError("elastic_recovery must be in [0, 1]")

    @property
    def charges_feathering(self) -> bool:
        """True when feathering moves force or mass, i.e. costs power."""
        return self.rotational or self.added_mass or self.centre_of_pressure or self.inertia


#: The full unsteady model.
UNSTEADY = AeroOptions()
#: Everything off, plate polar, per-strip power clip: the quasi-steady model.
QUASI_STEADY_LIMIT = AeroOptions(polar="plate", rotational=False, added_mass=False,
                                 wagner=False, dynamic_stall=False, centre_of_pressure=False,
                                 inertia=False, power_clip="strip", springs=False)
#: Rotational-circulation gain fitted to the 2-D discrete-vortex reference
#: (ornizoo/reference, training set of hoverset.py; docs/physics.md).
ROT_GAIN_DVM = 1.5
#: The full model with that gain (for comparisons; not the default "unsteady").
UNSTEADY_DVM = AeroOptions(rot_gain=ROT_GAIN_DVM)
#: The full model with the stage-0 polar (for comparisons only).
UNSTEADY_D99 = AeroOptions(polar="d99")

AERO_MODELS = ("quasi_steady", "unsteady")
_default = ["quasi_steady"]


def get_default_aero_model() -> str:
    return _default[0]


def set_default_aero_model(name: str) -> None:
    """Aero model used by every Simulation created without ``aero_model=``
    (the challenges, ``fly``, ``wind_tunnel``...). The official scores use
    "quasi_steady"."""
    if name not in AERO_MODELS:
        raise ValueError(f"unknown aero model {name!r}; choose from {list(AERO_MODELS)}")
    _default[0] = name


@contextlib.contextmanager
def use_aero_model(name: str):
    """``with use_aero_model("unsteady"): run_challenges(...)``"""
    old = get_default_aero_model()
    set_default_aero_model(name)
    try:
        yield
    finally:
        set_default_aero_model(old)


def resolve_aero_model(aero_model) -> AeroOptions | None:
    """None for the quasi-steady model, else the AeroOptions to use. Accepts
    None (the current default), a name, or an AeroOptions."""
    if aero_model is None:
        aero_model = get_default_aero_model()
    if isinstance(aero_model, AeroOptions):
        return aero_model
    if aero_model == "quasi_steady":
        return None
    if aero_model == "unsteady":
        return UNSTEADY
    raise ValueError(f"unknown aero model {aero_model!r}; choose from {list(AERO_MODELS)} "
                     "or pass an AeroOptions")


# --- the model --------------------------------------------------------------------

@dataclass
class UnsteadyPlan(AeroPlan):
    """AeroPlan plus, for the Nw wing strips: pitch-rate rows (velocity rows
    2N..2N+Nw: r = [0, z, r_feather, 0] . x, z = c x n), moment rows of the
    wrench map, the feathering rate (power), and the prescribed inertial
    wrench (n, 6) and inertial power per wing (n, W)."""

    inertia_wrench: np.ndarray = None    # (n, 6)
    inertia_power: np.ndarray = None     # (n, W)
    spring_power: np.ndarray = None      # (n, W): d(E_spring)/dt + losses, or None


class UnsteadyAeroModel(AeroModel):
    """Drop-in replacement of :class:`~ornizoo.aero.AeroModel` (same
    ``prepare`` / ``wrench`` / ``reset`` interface) with the unsteady terms of
    the module docstring. The tail surfaces keep the author's flat plate."""

    def __init__(self, spec: ModelSpec, kin: WingKinematics, options: AeroOptions | None = None,
                 dt: float | None = None):
        super().__init__(spec, kin)
        self.opt = opt = options or UNSTEADY
        self.dt = spec.physics_dt if dt is None else dt
        nw = self.n_wing_strips
        self.nw = nw
        W, S = kin.n_wings, kin.n_strips
        c = kin.strip_chord_len.ravel()
        area = kin.strip_area.ravel()
        dr = area / c
        x0 = FEATHER_AXIS
        self.cw = c
        self.half_rho_area_w = 0.5 * RHO * area
        self.cd0_w = self.cd0[:nw]
        self.camber_w = self.camber[:nw]
        self.membrane_w = self.membrane[:nw]
        self.perm_w = self.perm[:nw]
        self.rigid_w = (self.camber_w != 0) & ~self.membrane_w
        self.cambered = bool(np.any(self.camber_w != 0))
        self.cos_d, self.sin_d = np.cos(self.camber_w), np.sin(self.camber_w)
        self.re_per_speed = c / NU
        self.k_friction = 2.656 / np.sqrt(c / NU)     # friction_cd(U c / nu) = k / sqrt(U)
        # Added mass (2D plate) and rotational damping per strip.
        self.m22 = RHO * math.pi * c * c / 4.0 * dr
        self.m33 = RHO * math.pi * c ** 4 / 128.0 * dr
        # Rotational damping: k_rd0 x (90-deg normal-force coefficient).
        self.k_rd0 = 0.5 * RHO * ((1.0 - x0) ** 4 + x0 ** 4) / 4.0 * c ** 4 * dr
        if opt.polar == "d99":
            self.k_rd = self.k_rd0 * (CD90_RISE + self.cd0_w)
        elif opt.polar == "plate":
            self.k_rd = self.k_rd0 * self.cd_max
        else:                                          # per step: cn90(Re)
            self.k_rd = self.k_rd0 * CN90_HIGH
        self._cn90_now = None
        if opt.polar == "d99":
            self._tab_re, self._tab_wre = _TABLE_RE_D99, _TABLE_WRE_D99
        else:
            self._tab_re, self._tab_wre = _TABLE_RE, _TABLE_WRE
        self.k_rot = RHO * math.pi * c * c * dr        # x (xi_34 - x0) |u| r
        self.am_lever = (0.5 - x0) * c                 # mid-chord behind the axis
        self.am_arm = (x0 - 0.5) * c                   # moment arm of the mid-chord force
        # Wing mass: the fairness mass floor, spread over the planform; the
        # wrist joint sits on the first hand strip.
        mass = np.zeros((W, S))
        for w in range(W):
            pair = spec.wings[kin.pair[w]]
            sigma = AREAL_DENSITY[pair.surface]
            if opt.wing_mass == "scaled":
                sigma = sigma * min(1.0, pair.span * WING_AREAL_PER_LENGTH
                                    / AREAL_DENSITY["rigid"])
            sigma = sigma + (FOLD_JOINT_AREAL if pair.folds else 0.0)
            m = sigma * kin.strip_area[w]
            if pair.surface == "feathered":
                m = m + VALVE_MASS * kin.strip_area[w] / kin.strip_area[w].sum()
            if pair.folds:
                m = m.copy()
                m[int(np.argmax(kin.hand[w]))] += FOLD_JOINT_MASS
            if opt.wing_mass == "custom":
                if len(opt.strip_mass_kg) != S:
                    raise ValueError(f"strip_mass_kg needs {S} values (one per strip)")
                m = np.asarray(opt.strip_mass_kg, float)
            mass[w] = m
        self.strip_mass = mass.ravel()
        self.wing_mass = mass.sum(axis=1)
        self.strip_inertia = self.strip_mass * c * c / 12.0   # about the strip's mid-chord
        xm = 0.5
        if opt.mass_chord_frac is not None:
            if len(opt.mass_chord_frac) != S:
                raise ValueError(f"mass_chord_frac needs {S} values (one per strip)")
            xm = np.tile(np.asarray(opt.mass_chord_frac, float), W)
        self.cg_offset = (xm - x0) * c                        # mass centre behind the axis
        # Sum of strip values into wings.
        self.wing_sum = np.zeros((nw, W))
        for w in range(W):
            self.wing_sum[w * S:(w + 1) * S, w] = 1.0
        # Hinge springs declared in model.yaml (wings[i].spring), per wing.
        self.k_flap = np.zeros(W)
        self.k_feather = np.zeros(W)
        self.phi_rest = np.zeros(W)
        self.theta_rest = np.zeros(W)
        self.spring_loss = np.zeros(W)
        for w in range(W):
            pair = spec.wings[kin.pair[w]]
            sp = getattr(pair, "spring", None)
            self.theta_rest[w] = math.radians(pair.feather_neutral_deg)
            if sp is None:
                continue
            self.k_flap[w] = sp.flap_stiffness
            self.k_feather[w] = sp.feather_stiffness
            self.phi_rest[w] = math.radians(sp.flap_rest_deg)
            if sp.feather_rest_deg is not None:
                self.theta_rest[w] = math.radians(sp.feather_rest_deg)
            self.spring_loss[w] = sp.loss
        self.has_springs = bool(opt.springs and opt.inertia
                                and (np.any(self.k_flap > 0) or np.any(self.k_feather > 0)))
        self.reset()

    # --- springs -----------------------------------------------------------------------
    def spring_energy(self, phi, theta):
        """Elastic energy of every wing's hinge springs (..., W) at stroke
        angles ``phi`` and feather angles ``theta`` (..., W) (rad, the
        reference angles of ``WingKinematics.angles``)."""
        dphi = phi - self.phi_rest
        dth = theta - self.theta_rest
        return 0.5 * (self.k_flap * dphi * dphi + self.k_feather * dth * dth)

    def prime_springs(self, phi, theta) -> float:
        """Spring energy one physics step before the first planned step.
        Returns the energy the actuators must have put into the springs to
        reach that state from rest, (1 + loss) E_spring summed over the
        wings: the engine charges it once, so a model cannot start with free
        stored energy."""
        if not self.has_springs:
            return 0.0
        es = self.spring_energy(np.asarray(phi, float), np.asarray(theta, float))
        self._es_prev = es
        return float(((1.0 + self.spring_loss) * es).sum())

    # --- state -----------------------------------------------------------------------
    def reset(self) -> None:
        super().reset()
        nw = getattr(self, "nw", 0)
        self.wagner = np.zeros((2, nw))
        self.f_dyn = np.ones(nw)
        self.un_mid_prev = np.zeros(nw)
        self.r_prev = np.zeros(nw)
        self._fresh = True
        self._c_prev = self._n_prev = None
        self._P_prev = self._v_prev = None
        self._H_prev = None
        self._ke_prev = None
        self._es_prev = None

    def prime(self, geo_prev2: dict, geo_prev: dict) -> None:
        """Set the finite-difference history from the strip geometry one and
        two physics steps in the past (dicts of (W, S, 3) arrays from
        ``WingKinematics.strip_geometry``), so the first step of a flight
        sees the wings already moving (no start-up spike)."""
        nw, dt = self.nw, self.dt
        c2, n2 = geo_prev2["chord"].reshape(nw, 3), geo_prev2["normal"].reshape(nw, 3)
        c1, n1 = geo_prev["chord"].reshape(nw, 3), geo_prev["normal"].reshape(nw, 3)
        P2 = self._mass_points(geo_prev2["pos"].reshape(nw, 3), c2)
        P1 = self._mass_points(geo_prev["pos"].reshape(nw, 3), c1)
        v1 = (P1 - P2) / dt
        r1 = ((c1 - c2) * (0.5 * (n1 + n2))).sum(-1) / dt
        z1 = cross3(c1, n1)
        self._c_prev, self._n_prev = c1, n1
        self._P_prev, self._v_prev = P1, v1
        self._r_rel_prev = r1
        self._H_prev = self._angular_momentum(0.5 * (P1 + P2), v1, r1, z1)
        self._ke_prev = self._kinetic(v1, r1)

    def _mass_points(self, pos, chord):
        return pos - self.cg_offset[:, None] * chord

    def _angular_momentum(self, P, v, r, z):
        m = self.strip_mass[:, None]
        return (m * cross3(P, v)).sum(-2) + (self.strip_inertia[:, None] * r[..., None] * z).sum(-2)

    def _kinetic(self, v, r):
        """Kinetic energy of each wing's strips relative to the body (..., W)."""
        e = 0.5 * self.strip_mass * (v * v).sum(-1) + 0.5 * self.strip_inertia * r * r
        return e @ self.wing_sum

    # --- per control period ---------------------------------------------------------
    def prepare(self, chord, normal, pos, vel, area_factor, deflections, tail_fan,
                angles=None) -> UnsteadyPlan:
        """As AeroModel.prepare; ``angles`` = (phi, theta), each (n, W): the
        reference stroke and feather angles of every wing at the n steps,
        needed only when the model has springs."""
        base = super().prepare(chord, normal, pos, vel, area_factor, deflections, tail_fan)
        n = chord.shape[0]
        nw, N, dt = self.nw, self.n, self.dt
        c = chord.reshape(n, nw, 3)
        nn = normal.reshape(n, nw, 3)
        p = pos.reshape(n, nw, 3)
        if self._c_prev is None:            # not primed: start from rest
            self.prime({"chord": c[0], "normal": nn[0], "pos": p[0]},
                       {"chord": c[0], "normal": nn[0], "pos": p[0]})
        c_all = np.concatenate((self._c_prev[None], c))
        n_all = np.concatenate((self._n_prev[None], nn))
        # Feathering rate of every strip relative to the body: dc/dt . n.
        r_rel = ((c_all[1:] - c_all[:-1]) * 0.5 * (n_all[1:] + n_all[:-1])).sum(-1) / dt
        z = cross3(c, nn)
        rate = np.zeros((n, nw, 10))
        rate[..., 3:6] = z
        rate[..., 6] = r_rel
        moment = np.zeros((n, nw, 9))
        moment[..., 3:6] = z
        velocity = np.concatenate((base.velocity, rate), axis=1)
        wrench_map = np.concatenate((base.wrench_map, moment), axis=1)
        af = base.area[:, :nw]
        area = np.concatenate((base.area, af), axis=1)
        power = np.concatenate((base.power, -r_rel), axis=1)

        inertia_wrench = np.zeros((n, 6))
        inertia_power = np.zeros((n, self.n_wings))
        if self.opt.inertia:
            P = self._mass_points(p, c)
            P_all = np.concatenate((self._P_prev[None], P))
            v = (P_all[1:] - P_all[:-1]) / dt
            v_all = np.concatenate((self._v_prev[None], v))
            m = self.strip_mass[:, None]
            inertia_wrench[:, :3] = -(m * (v_all[1:] - v_all[:-1])).sum(-2) / dt
            H = self._angular_momentum(0.5 * (P_all[1:] + P_all[:-1]), v, r_rel, z)
            H_all = np.concatenate((self._H_prev[None], H))
            inertia_wrench[:, 3:] = -(H_all[1:] - H_all[:-1]) / dt
            ke = self._kinetic(v, r_rel)
            ke_all = np.concatenate((self._ke_prev[None], ke))
            inertia_power = (ke_all[1:] - ke_all[:-1]) / dt
            self._P_prev, self._v_prev, self._H_prev, self._ke_prev = P[-1], v[-1], H[-1], ke[-1]
        self._c_prev, self._n_prev = c[-1], nn[-1]
        spring_power = None
        if self.has_springs:
            if angles is None:
                raise ValueError("a model with springs needs the wing angles in prepare()")
            es = self.spring_energy(np.asarray(angles[0], float), np.asarray(angles[1], float))
            if self._es_prev is None:
                self._es_prev = es[0]
            es_all = np.concatenate((self._es_prev[None], es))
            p_store = (es_all[1:] - es_all[:-1]) / dt
            # Hysteresis: the fraction `loss` of the energy put into the spring
            # is lost (1 - resilience of the material and its mounts).
            spring_power = p_store + self.spring_loss * np.maximum(p_store, 0.0)
            self._es_prev = es[-1]
        return UnsteadyPlan(velocity, wrench_map, area, power, inertia_wrench, inertia_power,
                            spring_power)

    # --- per physics step -----------------------------------------------------------
    def wrench(self, plan: UnsteadyPlan, step: int, x: np.ndarray, dt: float = 0.0):
        N, nw = self.n, self.nw
        u = np.dot(plan.velocity[step], x)
        u_c, u_n, r = u[:N], u[N:2 * N], u[2 * N:]
        if self.opt.polar == "plate":
            if self.plain:
                f_c, f_n = plate_force(u_c, u_n, self.k_lift, self.k_drag0, self.k_drag_extra)
            else:
                f_c, f_n = self._general(u_c, u_n, dt)
            valve = 1.0 - self.perm_w * self.opening[:nw] if self.any_perm else 1.0
            m = np.zeros(nw)
            fc_w, fn_w = f_c[:nw], f_n[:nw]
            fn_w = fn_w + self._extras(u_c[:nw], u_n[:nw], r, dt, valve, None, m)
            fc_w = fc_w + self._fc_am
            f_c = np.concatenate((fc_w, f_c[nw:]))
            f_n = np.concatenate((fn_w, f_n[nw:]))
        else:
            fc_w, fn_w, m = self._literature(u_c[:nw], u_n[:nw], r, dt)
            if self.n_tail:
                fc_t, fn_t = plate_force(u_c[nw:], u_n[nw:], self.k_lift[nw:],
                                         self.k_drag0[nw:], self.k_drag_extra[nw:])
                f_c = np.concatenate((fc_w, fc_t))
                f_n = np.concatenate((fn_w, fn_t))
            else:
                f_c, f_n = fc_w, fn_w
        self._fresh = False
        f = np.concatenate((f_c, f_n, m))
        f *= plan.area[step]
        out = np.dot(f, plan.wrench_map[step])
        wrench, wing_force = out[:6], out[6:]
        work = f * plan.power[step]
        strip_work = work[:nw] + work[N:N + nw] + work[2 * N:]
        if self.opt.power_clip == "strip":
            power = float(np.maximum(strip_work, 0.0).sum())
            if self.opt.inertia:
                p_in = plan.inertia_power[step]
                if plan.spring_power is not None:
                    p_in = p_in + plan.spring_power[step]
                power += float(np.maximum(p_in, 0.0).sum())
        else:
            per_wing = np.dot(strip_work, self.wing_sum)
            if self.opt.inertia:
                per_wing = per_wing + (1.0 - self.opt.elastic_recovery) * plan.inertia_power[step]
            if plan.spring_power is not None:
                per_wing = per_wing + plan.spring_power[step]
            power = float(np.maximum(per_wing, 0.0).sum())
        if self.opt.inertia:
            wrench = wrench + plan.inertia_wrench[step]
        ax, ay, az = x[:3].tolist()                                      # fuselage drag
        drag = self.body_k * math.sqrt(ax * ax + ay * ay + az * az)
        wrench[0] += drag * ax
        wrench[1] += drag * ay
        wrench[2] += drag * az
        return wrench, power, wing_force

    def _camber_now(self, u_c, u_n, speed, dt):
        """Current camber shift delta of every wing strip (rad): rigid camber
        fixed, membrane billow lagged as in aero.py; also stores camber_now."""
        if self.any_membrane:
            target = np.tanh(u_n / (speed * math.sin(MEMBRANE_ALPHA)))
            a = 1.0 - np.exp(-dt * speed / (MEMBRANE_CHORDS * self.cw))
            lm = self.load_m[:self.nw]
            lm += np.where(self.membrane_w, a * (target - lm), 0.0)
            delta = np.where(self.membrane_w, self.camber_w * lm, self.camber_w)
            self.camber_now = np.concatenate((delta, self.camber_now[self.nw:]))
            return delta
        return self.camber_w

    def _literature(self, u_c, u_n, r, dt):
        """Wing strips with the literature polars: (f_c, f_n, M) per strip
        (before the area factor). Written for few numpy calls per step: the
        polars are tabulated (``_TABLE_*``, 0.5 deg steps) and interpolated."""
        opt = self.opt
        c = self.cw
        x0 = FEATHER_AXIS
        U = np.sqrt(u_c * u_c + u_n * u_n + 1e-24)
        inv_u = 1.0 / U
        cos_a, sin_a = -u_c * inv_u, u_n * inv_u
        cd0 = np.maximum(self.cd0_w, self.k_friction * np.sqrt(inv_u))
        # Feather valves (aero.py): pressure forces x (1 - p * open).
        if self.any_perm:
            opening = 0.5 * (1.0 - np.tanh(sin_a * (1.0 / math.sin(VALVE_ALPHA))))
            self.opening[:self.nw] = opening
            valve = 1.0 - self.perm_w * opening
        else:
            valve = 1.0
        # Camber shift delta (zero-lift angle), as in aero.py.
        if self.cambered:
            delta = self._camber_now(u_c, u_n, U, dt)
            if self.any_membrane:
                cd_, sd_ = np.cos(delta), np.sin(delta)
            else:
                cd_, sd_ = self.cos_d, self.sin_d
            sa = sin_a * cd_ + cos_a * sd_
            ca = cos_a * cd_ - sin_a * sd_
        else:
            sa, ca = sin_a, cos_a
        # 1. Separated / LEV polar at the axis angle.
        af = np.arctan2(np.abs(sa), np.abs(ca))
        re = U * self.re_per_speed
        if opt.polar == "d99":
            cl_sep = np.sign(sa * ca) * _interp(af, _TABLE_A, _TABLE_CL) * valve
            cd_sep = cd0 + _interp(af, _TABLE_A, _TABLE_CD) * valve
            g_sep = cd_sep * u_n - cl_sep * u_c            # normal force / k
            h_sep = cl_sep * u_n + cd_sep * u_c            # chordwise force / k
        else:
            # Pressure force CN90(Re) sin(alpha + delta) normal to the plate,
            # skin friction cd0 along the flow; camber leans it forward below.
            cn = _interp(re, _TABLE_RE_CN, _TABLE_CN90)
            self._cn90_now = cn
            g_sep = (cn * valve) * U * sa + cd0 * u_n
            h_sep = cd0 * u_c
            if self.cambered and LEV_TILT_PER_CAMBER > 0.0:
                # Leading-edge thrust of a cambered wing with a LEV: the
                # pressure resultant leans towards the (effective) leading edge
                # by gamma = kappa delta_load sin(1.5 alpha) (alpha folded into
                # [0, 90] deg), delta_load the camber on the loaded side (> 0:
                # concave side loaded). kappa |delta| <= 2/3 rad keeps
                # |gamma| <= alpha: the pressure force never leans ahead of the
                # flow normal (no negative pressure drag).
                d_load = delta * np.sign(sin_a * cos_a)
                kd = np.clip(LEV_TILT_PER_CAMBER * d_load, -LEV_TILT_MAX, LEV_TILT_MAX)
                a_geo = np.arctan2(np.abs(sin_a), np.abs(cos_a))
                gamma = kd * np.sin(1.5 * a_geo)
                h_sep = h_sep + (cn * valve) * U * np.abs(sa) * np.tan(gamma) * np.sign(cos_a)
        # 2. Attached polar from the (lagged) 3/4-chord normal velocity.
        xi34 = 0.5 + 0.25 * cos_a                  # 3/4 chord from the effective LE
        w34 = u_n + r * (xi34 - x0) * c if opt.rotational else u_n
        ds = (2.0 * dt) * U / c                     # semichords travelled this step
        if opt.wagner:
            if self._fresh:
                self.wagner[:] = JONES_A[:, None] * w34
            e = np.exp(JONES_NB[:, None] * ds)
            self.wagner = self.wagner * e + (JONES_A[:, None] * w34) * (1.0 - e)
            w_eff = JONES_A0 * w34 + self.wagner[0] + self.wagner[1]
        else:
            w_eff = w34
        if self.cambered:
            se = w_eff * cd_ - u_c * sd_
            ce = -u_c * cd_ - w_eff * sd_
        else:
            se, ce = w_eff, -u_c
        cl_att = (2.0 * math.pi) * se * ce / (se * se + ce * ce + 1e-24) * valve
        a_e = np.arctan2(np.abs(se), np.abs(ce))
        if opt.polar == "d99" or not opt.re_stall:
            f = _interp(a_e, _TABLE_A, _TABLE_F)
        else:
            # Separation is governed by the incidence at the leading edge,
            # i.e. the angle to the chord (a circular-arc plate meets the flow
            # smoothly at zero incidence), not the camber-shifted angle.
            a_s = _interp(re, _TABLE_RE_AS, _TABLE_AS)
            a_g = np.arctan2(np.abs(w_eff), np.abs(u_c))
            f = 1.0 / (1.0 + np.exp((a_g - a_s) * (1.0 / STALL_WIDTH)))
        if opt.dynamic_stall:
            if self._fresh:
                self.f_dyn = f
            self.f_dyn = f + (self.f_dyn - f) * np.exp(ds * (-1.0 / DYN_STALL_TF))
            f = self.f_dyn
        Wt = f if (opt.polar != "d99" and opt.re_stall) else _interp(re, self._tab_re, self._tab_wre) * f
        k = self.half_rho_area_w * U
        g_att = cd0 * u_n - cl_att * u_c
        h_att = cl_att * u_n + cd0 * u_c
        fc = k * (h_sep + Wt * (h_att - h_sep))
        fn = k * (g_sep + Wt * (g_att - g_sep))
        xi_att = 0.5 - 0.25 * cos_a                # 1/4 chord from the effective LE
        if opt.centre_of_pressure:
            xcp = _interp(af, _TABLE_A, _TABLE_XCP)
            xi_sep = 0.5 + (xcp - 0.5) * cos_a / np.maximum(np.abs(cos_a), 0.1)
            m = (k * c) * ((1.0 - Wt) * (x0 - xi_sep) * g_sep + Wt * (x0 - xi_att) * g_att)
        else:
            m = np.zeros(self.nw)
        if opt.camber_moment and self.cambered:
            # Camber's attached lift increment 2 pi sin(delta) cos(alpha) acts at
            # mid-chord: moment about the feather axis x0 (< 0: nose down).
            m = m + (k * c) * (x0 - 0.5) * Wt * (2.0 * math.pi) * sd_ * cos_a * U * valve
        fn = fn + self._extras(u_c, u_n, r, dt, valve, (Wt, xi34, xi_att, U), m)
        return fc + self._fc_am, fn, m

    def _extras(self, u_c, u_n, r, dt, valve, lit, m):
        """Rotational circulation (separated part), rotational damping and
        added mass: returns their normal force, adds their moments to m (in
        place) and leaves the chordwise added-mass force in ``_fc_am``."""
        opt, c, x0 = self.opt, self.cw, FEATHER_AXIS
        fn = 0.0
        if lit is None:                       # plate polar: all of it is "separated"
            U = np.sqrt(u_c * u_c + u_n * u_n)
            cos_a = -u_c / np.maximum(U, 1e-12)
            sep, xi34, xi_att = 1.0, 0.5 + 0.25 * cos_a, 0.5 - 0.25 * cos_a
        else:
            Wt, xi34, xi_att, U = lit
            sep = 1.0 - Wt
        if opt.rotational:
            sv = sep * valve
            f_rot = (self.k_rot * U * r) * (xi34 - x0) * sv
            if opt.rot_gain != 1.0:
                f_rot = f_rot * opt.rot_gain
            fn = f_rot
            if opt.centre_of_pressure:
                m += (x0 - xi_att) * c * f_rot
            k_rd = (self.k_rd0 * self._cn90_now if self.opt.polar == "literature"
                    and self._cn90_now is not None else self.k_rd)
            m -= k_rd * (r * np.abs(r)) * sv
        if opt.added_mass:
            un_mid = u_n + r * self.am_lever
            if self._fresh or dt <= 0.0:
                self.un_mid_prev, self.r_prev = un_mid, r
            # Normal force: rate of change of the normal impulse m22 u_mid
            # (at the mid-chord); chordwise force: the same impulse turning
            # with the plate (-m22 r u_mid), so the whole force is the time
            # derivative of the impulse vector m22 u_mid n (zero mean over a
            # periodic motion).
            inv_dt = 1.0 / max(dt, 1e-12)
            f_am = (self.m22 * inv_dt) * (un_mid - self.un_mid_prev) * valve
            m += self.am_arm * f_am - (self.m33 * inv_dt) * (r - self.r_prev) * valve
            fn = fn + f_am
            self._fc_am = (-0.5 * self.m22) * r * (un_mid + self.un_mid_prev) * valve
            self.un_mid_prev, self.r_prev = un_mid, r
        else:
            self._fc_am = 0.0
        return fn


def make_aero(spec: ModelSpec, kin: WingKinematics, aero_model=None, dt: float | None = None):
    """The aerodynamic model a Simulation uses: ``aero.AeroModel`` for
    "quasi_steady", :class:`UnsteadyAeroModel` otherwise."""
    options = resolve_aero_model(aero_model)
    if options is None:
        return AeroModel(spec, kin)
    return UnsteadyAeroModel(spec, kin, options, dt)


__all__ = ["AeroOptions", "UNSTEADY", "UNSTEADY_D99", "UNSTEADY_DVM", "ROT_GAIN_DVM", "QUASI_STEADY_LIMIT", "AERO_MODELS",
           "UnsteadyAeroModel", "make_aero", "resolve_aero_model", "get_default_aero_model",
           "set_default_aero_model", "use_aero_model", "cl_dickinson", "cd_dickinson_rise",
           "friction_cd", "reynolds_weight", "attached_fraction", "cn90"]
