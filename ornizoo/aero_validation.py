"""Validation harness for the aerodynamic models (both ``quasi_steady`` and
``unsteady``) against published measurements and analytic results.

Used by ``tests/test_aero_validation.py`` (with tolerances) and by
``tools/validate_aero.py`` (table and plots for docs/physics.md). Every
measured number lives in :data:`MEASURED` with the key of its source in
:data:`SOURCES`; ``opened`` says whether the source itself was read
(``"abstract"`` / ``"full text"``) or whether a value is quoted from memory.

Tools:

* :func:`glide_polar`: wind-tunnel glide polar of a spec (wings held still,
  lift = weight found by secant iteration at each airspeed);
* :func:`jackdaw_spec`: a glider with the measured mass, span, wing area and
  body frontal area of a jackdaw (KleinHeerenbrink & Hedenstrom 2017);
* :class:`Tank`: one wing pair on a fixed body driven by ANY stroke and
  feather angle histories phi(t), theta(t) (bypassing the zoo's kinematic
  family and limits), in still air, with the momentum inflow; for robotic
  wing (insect-scale) comparisons and revolving-wing (spinner) tests;
* :func:`theodorsen`: Theodorsen's function C(k) from Bessel functions
  computed by quadrature (no scipy).
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np

from .aero import RHO, InducedFlow
from .controller import Command
from .kinematics import WingKinematics
from .sim import wind_tunnel
from .spec import ModelSpec
from .unsteady import NU, UnsteadyAeroModel, make_aero, resolve_aero_model

SOURCES = {
    "rosen2001": dict(
        cite="Rosen M, Hedenstrom A (2001) Gliding flight in a jackdaw: a wind tunnel study. "
             "J Exp Biol 204:1153-1166. doi:10.1242/jeb.204.6.1153",
        opened="abstract"),
    "klein2017": dict(
        cite="KleinHeerenbrink M, Hedenstrom A (2017) Wake analysis of drag components in "
             "gliding flight of a jackdaw (Corvus monedula) during moult. Interface Focus "
             "7:20160081. doi:10.1098/rsfs.2016.0081 (Methods)",
        opened="full text"),
    "henningsson2011": dict(
        cite="Henningsson P, Hedenstrom A (2011) Aerodynamics of gliding flight in common "
             "swifts. J Exp Biol 214:382-393. doi:10.1242/jeb.050609",
        opened="abstract"),
    "kruyt2014": dict(
        cite="Kruyt JW, Quicazan-Rubio EM, van Heijst GF, Altshuler DL, Lentink D (2014) "
             "Hummingbird wing efficacy depends on aspect ratio and compares with helicopter "
             "rotors. J R Soc Interface 11:20140585. doi:10.1098/rsif.2014.0585 (Fig. 6, "
             "first-order Fourier fits for Calypte anna, alpha >= 0; coefficients on the "
             "second (lift) and third (drag torque) moments of area, Methods 2.2)",
        opened="full text"),
    "sane2001": dict(
        cite="Sane SP, Dickinson MH (2001) The control of flight force by a flapping wing: "
             "lift and drag production. J Exp Biol 204:2607-2626. doi:10.1242/jeb.204.15.2607 "
             "(Fig. 3 mean coefficients, eqs 3, 5, 6; author copy CaltechAUTHORS:SANjeb01)",
        opened="full text"),
    "fry2005": dict(
        cite="Fry SN, Sayaman R, Dickinson MH (2005) The aerodynamics of hovering flight in "
             "Drosophila. J Exp Biol 208:2303-2318. doi:10.1242/jeb.01612 (Table 1, free "
             "flight means; morphometric regressions in Methods; author copy "
             "CaltechAUTHORS:FRYjeb05)",
        opened="full text"),
    "maeda2017": dict(
        cite="Maeda M et al. (2017) R Soc Open Sci 4:170307, doi:10.1098/rsos.170307 "
             "(hovering hummingbird wing morphing; full author list not re-checked)",
        opened="full text (Europe PMC, first half)",
        note="Amazilia amazilia, R 69.3 mm, f 28.8 Hz, stroke amplitude 103 deg peak-to-peak, "
             "camber h/c 6.9-10.2 % downstroke, -2.5..-6.6 % upstroke (Table 4), twist"),
    "lehmann1997": dict(
        cite="Lehmann F-O, Dickinson MH (1997) The changes in power requirements and muscle "
             "efficiency during elevated force production in the fruit fly Drosophila "
             "melanogaster. J Exp Biol 200:1133-1143",
        opened="full text (Caltech repository PDF)",
        note="dimensionless wing thickness 5.4e-4, wing density 1200 kg/m^3 (Table 1); wing "
             "mass per area isometric over a threefold size range of drosophilids"),
    "nabawy2021": dict(
        cite="Nabawy MRA, Marcinkeviciute R (2021) R Soc Open Sci 8:210452, "
             "doi:10.1098/rsos.210452 (flapping-robot scaling; title not re-checked)",
        opened="full text (Europe PMC, partly)",
        note="robot wing structural mass m = 3e-4 R^3 (mg, R in mm), n = 16, R^2 = 0.95"),
    "lentink2009": dict(
        cite="Lentink D, Dickinson MH (2009) Rotational accelerations stabilize leading edge "
             "vortices on revolving fly wings. J Exp Biol 212:2705-2719. "
             "doi:10.1242/jeb.022269 (author copy CaltechAUTHORS, record 15114)",
        opened="full text (coefficients only in figures; used for the text statements)"),
    "usherwood2002": dict(
        cite="Usherwood JR, Ellington CP (2002) The aerodynamics of revolving wings I. Model "
             "hawkmoth wings. J Exp Biol 205:1547-1564. doi:10.1242/jeb.205.11.1547",
        opened="abstract"),
    "lim2025": dict(
        cite="Lim H, Ha G, Park HC (2025) Prediction and measurement of hovering flapping "
             "frequency under simulated low-air-density and low-gravity conditions. "
             "Biomimetics 10(2):83. doi:10.3390/biomimetics10020083",
        opened="full text (Europe PMC PMC11852999); stroke amplitude not given in the text"),
    "haque2023": dict(
        cite="Haque MN et al. (2023) Hummingbirds use wing inertial effects to improve "
             "manoeuvrability. J R Soc Interface 20:20230229 (Table 1, Table 2; CFD with "
             "measured kinematics, not a direct power measurement)",
        opened="full text (Europe PMC PMC10547554); stroke amplitude not found in the text"),
    "sane2002": dict(
        cite="Sane SP, Dickinson MH (2002) The aerodynamic effects of wing rotation and a "
             "revised quasi-steady model of flapping flight. J Exp Biol 205:1087-1096. "
             "doi:10.1242/jeb.205.8.1087",
        opened="abstract"),
    "dickinson1999": dict(
        cite="Dickinson MH, Lehmann F-O, Sane SP (1999) Wing rotation and the aerodynamic "
             "basis of insect flight. Science 284:1954-1960. doi:10.1126/science.284.5422.1954",
        opened="abstract; the CL and CD fits were checked against their reproduction in "
               "Sane & Dickinson 2001, eqs 5-6 (full text); the centre-of-pressure fit is "
               "quoted from memory, not re-checked"),
    "nakata2015": dict(
        cite="Nakata T, Liu H, Bomphrey RJ (2015) A CFD-informed quasi-steady model of flapping "
             "wing aerodynamics. J Fluid Mech 783:323-343. doi:10.1017/jfm.2015.537",
        opened="full text"),
    "ramesh2014": dict(
        cite="Ramesh K, Gopalarathnam A, Granlund K, Ol MV, Edwards JR (2014) Discrete-vortex "
             "method with novel shedding criterion for unsteady aerofoil flows with intermittent "
             "leading-edge vortex shedding. J Fluid Mech 751:500-538. doi:10.1017/jfm.2014.297",
        opened="record and abstract (Enlighten 99370); full text not opened, so no critical "
               "LESP value was transcribed"),
    "wang2004": dict(
        cite="Wang ZJ, Birch JM, Dickinson MH (2004) Unsteady forces and flows in low Reynolds "
             "number hovering flight: two-dimensional computations vs robotic wing experiments. "
             "J Exp Biol 207:449-460. doi:10.1242/jeb.00739",
        opened="abstract (the author PDF was fetched but its text could not be extracted)",
        note="stroke amplitudes 3-5 chords; computed 2-D drag compares well with the 3-D "
             "experiments in all cases; lift agrees for symmetric and advanced rotation and "
             "lags in the delayed case; forces quickly become almost periodic"),
    "lees2016": dict(
        cite="Lees JJ, Dimitriadis G, Nudds RL (2016) The influence of flight style on the "
             "aerodynamic properties of avian wings as fixed lifting surfaces. PeerJ 4:e2495. "
             "doi:10.7717/peerj.2495",
        opened="full text (Europe PMC REST, PMC5075716)",
        note="dried, isolated wings of 10 species, 8-16 m/s; Table 1: jackdaw CL_max 1.09, "
             "CD_min 0.09, max CL/CD 4.01; all species max CL/CD 2.8-4.0; lift comparable with "
             "the Eppler 387 at Re ~70e3; quotes Withers (1981): CL_max 0.9 at 15 deg "
             "(woodcock), max CL/CD up to ~17 for gliding specialists, 3.8-6 otherwise"),
    "vandenberg1995": dict(
        cite="van den Berg C, Rayner JMV (1995) The moment of inertia of bird wings and the "
             "inertial power requirement for flapping flight. J Exp Biol 198:1655-1664. "
             "doi:10.1242/jeb.198.8.1655",
        opened="abstract only (no wing-mass fractions in it)",
        note="29 bird and 3 bat species; moment of inertia ~ wing mass x wing length^2 "
             "(r^2 = 0.997); inertial power 11-15 % of minimum flight power"),
}

MEASURED = {
    # jackdaw, wind tunnel, gliding (Rosen & Hedenstrom 2001, abstract)
    "jackdaw_LD_max": (12.6, "rosen2001"),
    "jackdaw_V_LD_max": (8.5, "rosen2001"),          # m/s
    "jackdaw_V_min_sink": (7.4, "rosen2001"),        # m/s
    "jackdaw_min_sink": (0.62, "rosen2001"),         # m/s
    # jackdaw morphology (KleinHeerenbrink & Hedenstrom 2017, Methods)
    "jackdaw_mass": (0.215, "klein2017"),            # kg ("typically")
    "jackdaw_span": (0.67, "klein2017"),             # m, maximum wingspan
    "jackdaw_wing_area": (0.0652, "klein2017"),      # m^2
    "jackdaw_body_frontal_area": (0.00502, "klein2017"),   # m^2
    # common swift, gliding (Henningsson & Hedenstrom 2011, abstract)
    "swift_LD_max": (12.5, "henningsson2011"),
    "swift_V_LD_max": (9.5, "henningsson2011"),      # m/s
    "swift_parasite_cd": ((0.22, 0.30), "henningsson2011"),
    # Calypte anna revolving wing (Kruyt et al. 2014), alpha in degrees, alpha >= 0
    "anna_CL": ("0.0031 + 1.5842 cos(0.0301 a + 4.7124)", "kruyt2014"),
    "anna_CD": ("8.3171 + 8.1909 cos(0.0073 a + 3.1416)", "kruyt2014"),
    "anna_CL_inverted": ("0.0028 + 1.1251 cos(0.0332 a + 4.6963), a < 0", "kruyt2014"),
    "anna_CD_inverted": ("1.1993 + 1.0938 cos(0.0281 a + 3.1277), a < 0", "kruyt2014"),
    "anna_min_power_alpha": (16.0, "kruyt2014"),     # deg, maximum power factor
    # robotic fly wing (Sane & Dickinson 2001, abstract)
    "robofly_best_alpha": (50.0, "sane2001"),        # deg, mean lift optimum at 180 deg stroke
}


def kruyt_anna(alpha_deg):
    """Calypte anna revolving-wing CL, CD at alpha >= 0 (Kruyt et al. 2014)."""
    a = np.asarray(alpha_deg, float)
    cl = 0.0031 + 1.5842 * np.cos(0.0301 * a + 4.7124)
    cd = 8.3171 + 8.1909 * np.cos(0.0073 * a + 3.1416)
    return cl, cd


def kruyt_anna_inverted(alpha_deg):
    """The same wing inverted (alpha < 0 fit of Kruyt et al. 2014), returned
    as |CL|, CD at |alpha| = ``alpha_deg`` >= 0. The paper notes that the
    resultant force is normal to the wing (flat-plate like) only for the
    inverted wing; the alpha >= 0 (cambered) side has less drag."""
    a = -np.asarray(alpha_deg, float)
    cl = 0.0028 + 1.1251 * np.cos(0.0332 * a + 4.6963)
    cd = 1.1993 + 1.0938 * np.cos(0.0281 * a + 3.1277)
    return -cl, cd


# --- gliding -------------------------------------------------------------------------

_GLIDER = {
    "name": "glider", "mass": 0.2,
    "body": {"length": 0.3, "radius": 0.04, "CdA": 0.00126},
    "aero": {"CL_max": 1.8, "CD_max": 3.0, "CD0": 0.03},
    "wings": [{"root": [0.0, 0.04, 0.0], "span": 0.295, "chord": 0.11, "planform": "elliptical",
               "stroke_plane_deg": 90, "feather_neutral_deg": -90, "flip_sharpness": 0.5}],
    "limits": {"f_max": 6, "stroke_amp_max_deg": 40},
    "defaults": {"freq": 4, "stroke_amp_deg": 30},
    "strips": 12,
}


def jackdaw_spec(cd0: float = 0.03, body_cd: float = 0.25) -> ModelSpec:
    """Glider with the jackdaw's measured mass, maximum span, wing area and
    body frontal area (MEASURED, klein2017). Elliptical planform, no tail.
    ``cd0``: wing zero-lift drag (default: the zoo's floor, 0.03);
    ``body_cd``: body drag coefficient on the frontal area (default 0.25,
    inside the 0.22-0.30 parasite drag range measured on a swift,
    henningsson2011; not measured on this jackdaw)."""
    data = copy.deepcopy(_GLIDER)
    m = MEASURED
    half = m["jackdaw_span"][0] / 2
    root_y = 0.04
    span = half - root_y
    area = m["jackdaw_wing_area"][0]
    data["mass"] = m["jackdaw_mass"][0]
    data["wings"][0].update(root=[0.0, root_y, 0.0], span=span, chord=area / 2 / span)
    data["aero"]["CD0"] = cd0
    r = math.sqrt(m["jackdaw_body_frontal_area"][0] / math.pi)
    data["body"].update(radius=r, CdA=body_cd * m["jackdaw_body_frontal_area"][0])
    return ModelSpec.from_dict(data)


def glide_forces(spec, alpha, speed, aero_model):
    """(lift, drag) of the still wings at angle of attack ``alpha`` (rad, body
    x to the flow) and ``speed``, body fixed, induced flow on."""
    airspeed = (speed * math.cos(alpha), 0.0, -speed * math.sin(alpha))
    cmd = Command(freq=0.0, stroke_amp=0.0, feather_amp=0.0)
    r = wind_tunnel(spec, cmd, airspeed=airspeed, aero_model=aero_model, seconds=0.1)
    lift = r.force @ np.array([math.sin(alpha), 0.0, math.cos(alpha)])
    drag = -r.force @ np.array([math.cos(alpha), 0.0, -math.sin(alpha)])
    return lift, drag


def trim_glide(spec, speed, aero_model, alpha0=math.radians(4.0)):
    """Angle of attack with lift = weight at ``speed``: (alpha, L/D) or None
    when the weight cannot be carried (beyond the lift maximum)."""
    w = spec.mass * 9.81
    a0, a1 = alpha0, alpha0 + math.radians(1.0)
    l0, d0 = glide_forces(spec, a0, speed, aero_model)
    l1, d1 = glide_forces(spec, a1, speed, aero_model)
    for _ in range(12):
        if abs(l1 - w) < 1e-4 * w:
            break
        if l1 == l0:
            return None
        a2 = a1 + (w - l1) * (a1 - a0) / (l1 - l0)
        a2 = min(max(a2, math.radians(-5.0)), math.radians(25.0))
        a0, l0, d0 = a1, l1, d1
        a1 = a2
        l1, d1 = glide_forces(spec, a1, speed, aero_model)
    if abs(l1 - w) > 0.01 * w:
        return None
    return a1, l1 / d1


def glide_polar(spec, aero_model, speeds) -> dict:
    """Glide polar: per airspeed the trimmed angle of attack, L/D and sink
    speed V D / L (NaN where lift = weight is not reached)."""
    alpha, ld = [], []
    guess = math.radians(4.0)
    for v in speeds:
        res = trim_glide(spec, v, aero_model, guess)
        if res is None:
            alpha.append(np.nan)
            ld.append(np.nan)
        else:
            alpha.append(res[0])
            ld.append(res[1])
            guess = res[0]
    speeds = np.asarray(speeds, float)
    ld = np.array(ld)
    return {"speed": speeds, "alpha": np.array(alpha), "LD": ld, "sink": speeds / ld}


# --- flapping and revolving wings on a fixed body ------------------------------------

_TANK_WING = {
    "name": "tank", "mass": 0.01,
    "body": {"length": 0.08, "radius": 0.012, "CdA": 0.0003},
    "aero": {"CL_max": 1.8, "CD_max": 3.0, "CD0": 0.05},
    "wings": [{"root": [0.0, 0.0, 0.0], "span": 0.025, "chord": 0.0083,
               "planform": "elliptical", "stroke_plane_deg": 0, "feather_neutral_deg": 90,
               "flip_sharpness": 3}],
    "limits": {"f_max": 10, "stroke_amp_max_deg": 80},
    "defaults": {"freq": 5, "stroke_amp_deg": 60},
    "strips": 12,
}


class Tank:
    """One wing pair (mirror images) on a fixed body in still air, driven by
    stroke angle phi(t) and feather angle theta(t) (rad, conventions of
    kinematics.py: horizontal stroke plane, theta = alpha when sweeping
    towards +phi). The hinge is on the body axis (root offset 0).

    ``span`` (one wing), ``chord`` (mean), ``planform``: the wing; ``dt``:
    physics step; ``aero_model``: as for Simulation. Momentum inflow on
    unless ``induced=False``.
    """

    def __init__(self, span, chord, aero_model, dt, planform="elliptical", strips=12,
                 induced=True, cd0=0.05, spring=None, camber_deg=0.0, surface="rigid",
                 wing_mass=None):
        data = copy.deepcopy(_TANK_WING)
        data["wings"][0].update(span=span, chord=chord, planform=planform, surface=surface,
                                camber_deg=camber_deg)
        if spring is not None:
            data["wings"][0]["spring"] = dict(spring)
        data["strips"] = strips
        data["aero"]["CD0"] = cd0
        spec = _unchecked_spec(data)
        self.spec = spec
        self.kin = WingKinematics(spec)
        options = resolve_aero_model(aero_model)
        if wing_mass is not None and options is not None:
            options = dataclasses.replace(options, wing_mass=wing_mass)
        self.aero = make_aero(spec, self.kin, options, dt)
        self.unsteady = isinstance(self.aero, UnsteadyAeroModel)
        self.induced = InducedFlow(spec, self.kin) if induced else None
        self.dt = dt
        self.x = np.zeros(10)
        self.x[6] = 1.0
        self._pos_prev = None

    def geometry(self, phi, theta, eps=None):
        """Strip chord, normal, positions (n, W, S, 3) for (n,) stroke angles
        ``phi``, feather angles ``theta`` ((n,), or (n, S) per strip: twist)
        and optional stroke deviation ``eps`` (n,) out of the (horizontal)
        stroke plane, the wing rotating about the sweep direction."""
        kin = self.kin
        n = len(phi)
        S = kin.n_strips
        s = kin.side[None, :, None]                                   # (1, W, 1)
        phi = np.asarray(phi, float)[:, None, None]
        theta = np.asarray(theta, float)
        theta = (theta[:, None, :] if theta.ndim == 2 else theta[:, None, None]) + 0 * s
        cp, sp = np.cos(phi), np.sin(phi)
        z = np.zeros(np.broadcast_shapes(phi.shape, s.shape))
        span = np.stack((sp + z, s * cp, z), -1)                     # (n, W, 1, 3)
        e_phi = np.stack((cp + z, -s * sp, z), -1)
        nz = np.stack((z, z, 1.0 + z), -1)
        if eps is not None:
            e = np.asarray(eps, float)[:, None, None, None]
            span, nz = np.cos(e) * span + np.sin(e) * nz, np.cos(e) * nz - np.sin(e) * span
        ct, st = np.cos(theta)[..., None], np.sin(theta)[..., None]   # (n, W, S|1, 1)
        chord = np.broadcast_to(ct * e_phi + st * nz, (n, kin.n_wings, S, 3))
        normal = np.broadcast_to(ct * nz - st * e_phi, (n, kin.n_wings, S, 3))
        pos = kin.root[None, :, None, :] + kin.strip_r[None, :, :, None] * span
        return {"chord": chord, "normal": normal, "pos": pos}, n

    def run(self, phi, theta, amp_for_disc, freq_for_disc, chunk=10, rest=None, eps=None):
        """Drive the wings through the angle histories (one value per physics
        step). Returns the total aerodynamic wing force (n, 3) (body frame,
        wing inertia excluded) and the counted power (n,) per step.

        By default the wings are already moving at the first step (history
        extrapolated). ``rest=(phi0, theta0)``: they start from rest at those
        angles, with no circulation (impulsive-start tests)."""
        kin, dt = self.kin, self.dt
        phi, theta = np.asarray(phi, float), np.asarray(theta, float)
        e = None if eps is None else np.asarray(eps, float)
        total = len(phi)

        def one(p, t, ee=None):
            g, _ = self.geometry(np.array([p]), np.array([t]),
                                 None if ee is None else np.array([ee]))
            return {k: v[0] for k, v in g.items()}

        def back(x, k):
            return (k + 1) * x[0] - k * x[1] if x is not None else None

        if rest is not None:
            g1 = g2 = one(*rest)
        else:
            g1 = one(back(phi, 1), back(theta, 1), back(e, 1))
            g2 = one(back(phi, 2), back(theta, 2), back(e, 2))
        if self.unsteady:
            self.aero.prime(g2, g1)
            if self.aero.has_springs:
                p0, t0 = rest if rest is not None else (2 * phi[0] - phi[1],
                                                        2 * theta[0] - theta[1])
                t0 = np.mean(t0)                  # reference feather angle (no twist)
                self.aero.prime_springs(np.full(kin.n_wings, p0), np.full(kin.n_wings, t0))
            if rest is not None:
                self.aero._fresh = False          # no circulation, no motion before t = 0
        pos_prev = g1["pos"]
        if self.induced is not None:
            amp = np.full(kin.n_wings, amp_for_disc)
            self.induced.set_geometry(amp, np.zeros(kin.n_wings), freq_for_disc,
                                      np.zeros(3), dt)
        forces = np.zeros((total, 3))
        power = np.zeros(total)
        for start in range(0, total, chunk):
            sl = slice(start, min(total, start + chunk))
            g, n = self.geometry(phi[sl], theta[sl], None if e is None else e[sl])
            pos = g["pos"]
            vel = np.diff(np.concatenate((pos_prev[None], pos)), axis=0) / dt
            pos_prev = pos[-1]
            extra = {}
            if self.unsteady and self.aero.has_springs:
                W = kin.n_wings
                th_ref = theta[sl] if theta.ndim == 1 else theta[sl].mean(axis=1)
                extra["angles"] = (np.repeat(phi[sl, None], W, 1), np.repeat(th_ref[:, None], W, 1))
            plan = self.aero.prepare(g["chord"], g["normal"], pos, vel,
                                     np.ones(pos.shape[:3]), np.zeros((n, 2)), np.ones(n),
                                     **extra)
            for k in range(n):
                _, p, wing_force = self.aero.wrench(plan, k, self.x, dt)
                if self.induced is not None:
                    self.x[7:] = self.induced.update(wing_force, self.x[:3], dt)
                forces[start + k] = wing_force
                power[start + k] = p
        return forces, power


def _unchecked_spec(data: dict) -> ModelSpec:
    """A ModelSpec from a dict WITHOUT the fairness checks (validation rigs
    such as a 180 deg robotic wing are outside the zoo's limits)."""
    from . import spec as specmod
    saved = specmod.validate
    specmod.validate = lambda s: None
    try:
        return ModelSpec.from_dict(data)
    finally:
        specmod.validate = saved


def smooth_triangle(phase, k=0.95):
    """Stroke shape between sinusoidal (k -> 0) and triangular (k -> 1),
    unit amplitude: asin(k sin(phase)) / asin(k)."""
    return np.arcsin(k * np.sin(phase)) / math.asin(k)


def robotic_wing_stroke(alpha_deg, amplitude_deg=180.0, flip_shift=0.0, re=150.0,
                        aero_model="unsteady", cycles=4, steps_per_cycle=400, k_flip=3.0,
                        span=0.025, chord=0.0083):
    """Mean lift and drag coefficients of a flapping robotic-fly-like wing
    pair (insect scale, horizontal stroke plane, near-triangular stroke of
    peak-to-peak ``amplitude_deg``, mid-stroke angle of attack ``alpha_deg``,
    tanh wing flip of sharpness ``k_flip`` advanced by ``flip_shift`` of a
    cycle (> 0: before stroke reversal). The frequency is set so that the
    Reynolds number at 2/3 of the span (mean stroke speed) is ``re``.

    Returns (CL_mean, CD_mean, t, CL(t)) with coefficients on
    1/2 rho U_ref^2 S_wings, U_ref the mean stroke speed at 2/3 span; the
    last cycle is averaged."""
    amp = math.radians(amplitude_deg) / 2
    r_ref = 2.0 / 3.0 * span
    u_ref = re * NU / chord
    # mean speed of the (near-triangular) stroke = 4 amp f r_ref
    freq = u_ref / (4 * amp * r_ref)
    dt = 1.0 / (freq * steps_per_cycle)
    n = cycles * steps_per_cycle
    t = np.arange(1, n + 1) * dt
    ph = 2 * math.pi * freq * t
    phi = amp * smooth_triangle(ph)
    a = math.radians(alpha_deg)
    flip = np.tanh(k_flip * np.cos(ph + 2 * math.pi * flip_shift)) / math.tanh(k_flip)
    theta = math.pi / 2 - (math.pi / 2 - a) * flip
    tank = Tank(span, chord, aero_model, dt)
    force, _ = tank.run(phi, theta, amp, freq)
    s_wings = float(tank.kin.strip_area.sum())
    q = 0.5 * RHO * u_ref ** 2 * s_wings
    last = slice(n - steps_per_cycle, n)
    lift = force[:, 2] / q
    # drag: force against the stroke direction, magnitude of the horizontal force
    drag = np.abs(force[:, 0]) / q
    return float(lift[last].mean()), float(drag[last].mean()), t, lift


def revolving_wing(alpha_deg, re, aero_model="unsteady", revolutions=1.0, steps=1200,
                   span=0.05, chord=0.0125, induced=True, camber_deg=0.0):
    """Spinner test (as Kruyt et al. 2014): a wing pair revolving at constant
    angular velocity omega (after a 0.1 revolution ramp) at a fixed angle of
    attack. Coefficients as in that paper: CL = L / (1/2 rho omega^2 S R2^2),
    CD = Q / (1/2 rho omega^2 S R3^3), L the vertical force, Q the drag
    torque (from the aerodynamic power, Q = P / omega), S the area of both
    wings, R2^2 = int c r^2 dr / S, R3^3 = int c r^3 dr / S. ``re`` is the
    Reynolds number at the radius R2 (mean chord). Averages the last 20 %
    of one revolution. Returns (CL, CD)."""
    tank = Tank(span, chord, aero_model, 1.0, induced=induced, camber_deg=camber_deg)
    kin = tank.kin
    a = kin.strip_area[0]
    r = kin.strip_r[0]
    s_one = float(a.sum())
    r2 = math.sqrt(float((a * r * r).sum()) / s_one)
    r3 = (float((a * r ** 3).sum()) / s_one) ** (1.0 / 3.0)
    omega = re * NU / chord / r2
    t_end = revolutions * 2 * math.pi / omega
    dt = t_end / steps
    tank = Tank(span, chord, aero_model, dt, induced=induced, camber_deg=camber_deg)
    t = np.arange(1, steps + 1) * dt
    ramp = 0.1 * 2 * math.pi / omega
    phi = np.where(t < ramp, 0.5 * omega * t * t / ramp, omega * (t - 0.5 * ramp))
    theta = np.full(steps, math.radians(alpha_deg))
    force, power = tank.run(phi, theta, math.pi / 2, omega / (2 * math.pi))
    q = 0.5 * RHO * omega ** 2 * 2 * s_one
    tail = slice(int(0.8 * steps), steps)
    cl = force[tail, 2].mean() / (q * r2 * r2)
    cd = (power[tail].mean() / omega) / (q * r3 ** 3)
    return float(cl), float(cd)


# --- hover: prescribed measured kinematics -------------------------------------------------

G = 9.81

#: Hovering animals / robots with measured kinematics and power. Wing area is
#: one wing; chord = area / wing length (the Tank's mean chord). Power in W per
#: kg of total body mass. ``amplitude_deg`` is the peak-to-peak stroke angle.
HOVER_CASES = {
    "drosophila": dict(
        source="fry2005", mass=0.96e-6, wing_length=2.39e-3, area=2.155e-6, freq=218.0,
        amplitude_deg=140.0, alphas=(30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0),
        # Table 1: P*_aero = 97 W/kg muscle; P*_mech 97 (perfect elastic
        # storage) .. 115 W/kg muscle; flight muscle = 30 % of body mass.
        p_aero=(0.30 * 97.0, 0.30 * 97.0), p_total=(0.30 * 97.0, 0.30 * 115.0),
        note="free flight, 6 flies; area from the paper's regression at R = 2.39 mm; "
             "mid-stroke angle of attack not tabulated (scanned)"),
    "hummingbird": dict(
        source="haque2023", mass=7.61e-3, wing_length=0.0737, area=11.58e-4, freq=23.75,
        amplitude_deg=140.0, amplitude_bracket=(103.0, 170.0),
        alphas=(30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0),
        # Table 2: hover aerodynamic power 46.6 and 64.3 W/kg (two birds, CFD
        # driven by measured kinematics); inertial power not reported.
        p_aero=(46.6, 64.3), p_total=None,
        # Camber: Maeda et al. 2017 (Amazilia hummingbird, hovering) measured
        # h/c of 6.9-10.2 % (downstroke, 10-80 % span, mean 7.7 %) and -2.5 to
        # -6.6 % in the upstroke, i.e. (our reading) cambered towards the
        # loaded side on both half-strokes: a membrane wing of 9 deg camber
        # shift (circular arc 2 h/c = 8.8 deg at 7.7 %).
        camber_deg=9.0, surface="membrane",
        note="Rivoli's hummingbird, means of the two birds; stroke amplitude not given "
             "in the text: 170 deg if the reported mean tip speed is 2 Phi f R; Maeda "
             "et al. 2017 measured 103 deg (Amazilia); 140 deg (110-170) is used; angle "
             "of attack scanned; camber from Maeda et al. 2017"),
    "robot_lim2025": dict(
        source="lim2025", mass=11.70e-3, wing_length=0.090, area=25.5e-4, freq=14.16,
        amplitude_deg=None, amplitude_scan=(100.0, 120.0, 140.0, 160.0, 180.0),
        alphas=(45.0, 50.0, 55.0, 60.0),
        # electrical input power in hover (90 deg tilt), 3.10 W: an upper bound
        # on aerodynamic + inertial power (motor, gear, rack-pinion losses).
        p_aero=None, p_total=(0.0, 3.10 / 11.70e-3),
        note="Mylar-wing DC-motor robot, no spring; stroke amplitude not given in the "
             "text, so the amplitude that carries the weight at 45 deg is found and its "
             "power compared with the electrical input (upper bound only)"),
}


def hover(case, alpha_deg, amplitude_deg=None, aero_model="unsteady", spring=None,
          cycles=5, steps_per_cycle=200, k_flip=3.0, aero_only=False, camber_deg=None,
          surface=None, wing_mass=None, twist_deg=0.0, deviation_deg=0.0,
          deviation_phase_deg=0.0):
    """Prescribed hovering kinematics of HOVER_CASES[case] (or a dict of the
    same keys) in the Tank: horizontal stroke plane, sinusoidal stroke of
    peak-to-peak ``amplitude_deg`` at the measured frequency, tanh wing flip
    with mid-stroke angle of attack ``alpha_deg``, momentum inflow on.
    Returns (vertical force / weight, counted power / body mass in W/kg),
    averaged over the last cycle. ``aero_only``: wing inertia off (the
    aerodynamic power alone). ``camber_deg`` / ``surface``: the wing's camber
    (default: the case's ``camber_deg`` and ``surface``, else a flat rigid
    wing); a membrane wing cambers towards the loaded side on both
    half-strokes. ``wing_mass``: "floor" or "scaled" (AeroOptions).
    ``twist_deg``: spanwise twist, the mid-stroke angle of attack at 80 %
    span minus that at the root (Maeda et al. 2017: about -30 deg), linear
    in r; ``alpha_deg`` is then the angle at mid-span. ``deviation_deg``:
    peak-to-peak stroke deviation at twice the wingbeat frequency, "U"
    shaped (up at both reversals, down at mid-stroke; Fry et al. 2005) for
    ``deviation_phase_deg`` = 0."""
    c = HOVER_CASES[case] if isinstance(case, str) else case
    amp_deg = c["amplitude_deg"] if amplitude_deg is None else amplitude_deg
    amp = math.radians(amp_deg) / 2
    freq = c["freq"]
    dt = 1.0 / (freq * steps_per_cycle)
    n = cycles * steps_per_cycle
    ph = 2 * math.pi * freq * np.arange(1, n + 1) * dt
    phi = amp * np.sin(ph)
    a = math.radians(alpha_deg)
    flip = np.tanh(k_flip * np.cos(ph)) / math.tanh(k_flip)
    if twist_deg:
        rho = np.linspace(0.5, 11.5, 12) / 12                # strip mid-points (12 strips)
        a_j = a + math.radians(twist_deg) / 0.8 * (rho - 0.5)
        theta = math.pi / 2 - (math.pi / 2 - a_j[None, :]) * flip[:, None]
    else:
        theta = math.pi / 2 - (math.pi / 2 - a) * flip
    eps = (-0.5 * math.radians(deviation_deg) * np.cos(2 * ph + math.radians(deviation_phase_deg))) if deviation_deg else None
    options = resolve_aero_model(aero_model)
    if options is not None and aero_only:
        options = dataclasses.replace(options, inertia=False)
    camber = c.get("camber_deg", 0.0) if camber_deg is None else camber_deg
    surf = c.get("surface", "rigid") if surface is None else surface
    tank = Tank(c["wing_length"], c["area"] / c["wing_length"], options, dt, spring=spring,
                camber_deg=camber, surface=surf, wing_mass=wing_mass)
    force, power = tank.run(phi, theta, amp, freq, eps=eps)
    last = slice(n - steps_per_cycle, n)
    m = c["mass"]
    return float(force[last, 2].mean() / (m * G)), float(power[last].mean() / m)


def flapping_spring(case, amplitude_deg=None, loss=None, wing_mass=None):
    """A flap spring that resonates the Tank wing of HOVER_CASES[case] at its
    flapping frequency: k = I omega^2, I the wing's moment of inertia about
    the stroke axis (at the model's areal density; added mass ignored).
    Returns the spring dict for Tank / model.yaml."""
    from .spec import SPRING_LOSS_MIN
    c = HOVER_CASES[case] if isinstance(case, str) else case
    tank = Tank(c["wing_length"], c["area"] / c["wing_length"], "unsteady", 1e-4,
                wing_mass=wing_mass)
    m = tank.aero.strip_mass
    r = np.tile(tank.kin.strip_r[0], tank.kin.n_wings)
    inertia = float((m * r * r).sum()) / tank.kin.n_wings
    k = inertia * (2 * math.pi * c["freq"]) ** 2
    return {"flap_stiffness": k, "loss": SPRING_LOSS_MIN if loss is None else loss}


# --- analytic references -----------------------------------------------------------------

def _bessel_jy(nu: int, x: float):
    """J_nu(x), Y_nu(x) for integer nu >= 0 and x > 0 by quadrature of
    Bessel's integrals (accurate to ~1e-8 for 0.01 <= x <= 50)."""
    tau = np.linspace(0.0, math.pi, 4001)
    j = np.trapezoid(np.cos(nu * tau - x * np.sin(tau)), tau) / math.pi
    y1 = np.trapezoid(np.sin(x * np.sin(tau) - nu * tau), tau) / math.pi
    tt = np.linspace(0.0, 12.0, 24001)
    integrand = (np.exp(nu * tt) + (-1) ** nu * np.exp(-nu * tt)) * np.exp(-x * np.sinh(tt))
    y2 = np.trapezoid(integrand, tt) / math.pi
    return float(j), float(y1 - y2)


def theodorsen(k: float) -> complex:
    """Theodorsen's function C(k) = H1(k) / (H1(k) + i H0(k)), H = J - i Y
    (Hankel functions of the second kind), reduced frequency k = omega b / U."""
    j0, y0 = _bessel_jy(0, k)
    j1, y1 = _bessel_jy(1, k)
    h0 = complex(j0, -y0)
    h1 = complex(j1, -y1)
    return h1 / (h1 + 1j * h0)


def jones_c(k: float) -> complex:
    """Frequency response of the Jones two-state Wagner approximation used by
    the unsteady model: the C(k) it implies. With s = U t / b (semichords),
    a harmonic exp(i k s) gives C = 1 - sum A_j i k / (i k + b_j)."""
    from .unsteady import JONES_A, JONES_B
    ik = 1j * k
    return complex(1.0 - sum(a * ik / (ik + b) for a, b in zip(JONES_A, JONES_B)))


__all__ = ["SOURCES", "MEASURED", "kruyt_anna", "kruyt_anna_inverted", "jackdaw_spec",
           "glide_polar", "trim_glide",
           "Tank", "robotic_wing_stroke", "revolving_wing", "theodorsen", "jones_c",
           "smooth_triangle", "HOVER_CASES", "hover", "flapping_spring"]
