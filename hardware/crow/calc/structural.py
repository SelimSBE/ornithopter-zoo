"""Structural integrity and fatigue of the crow (paper design, never built).

    python -m hardware.crow.calc.structural        # writes data/structural.json, prints a summary
    python -m hardware.crow.calc.structural_figures  # plots into img/

What it does, in order (STRUCTURAL.md explains every step and assumption):

1. Wing mass model: lumps (mass, radius from the flap axis, x, spar station
   where the load enters the spar) from the same items as
   calc/massbudget.py (bought wing items + printed wing parts).
2. Independent quasi-steady blade-element aerodynamics (8 strips = 8
   blades): normal force per strip from the flapping velocity, forward
   speed, rigging incidence and prescribed feathering (rigid wing: no fold); flat-plate
   added mass. The rigging incidence is trimmed so the mean wing lift equals
   the weight (or n x weight). The simulator's cruise wingbeat
   (data/cruise_cycle.json, written earlier by calc/simloads.py; the
   simulator is NOT run here) is only a cross-check.
3. Crank dynamics: the crank speed is NOT held constant. One degree of
   freedom (crank angle) with the motor (DC model, ESC current limit), the
   rotor + gear inertia reflected to the crank, the wing inertia and added
   mass through the linkage ratio dphi/dtheta, and the aerodynamic moments.
   Integrated to a periodic solution; the duty cycle is found for 5.09 Hz;
   full throttle gives the highest reachable flap rate.
4. Load time histories over one beat, per wing: flap moment, conrod force,
   crank torque, gear tooth forces, output-gear bearing and axle loads,
   hinge-stub reactions, spar bending at stations, spar-root bearing
   couple, spar torsion and incidence-servo torque, moments at the spar
   splice and the spar-end fitting. Plus static cases: stall/jam at the current limit (and a jam at
   speed), glide lock with loaded wings, hard landing / hand catch.
5. Stresses, static safety factors and fatigue lives per part, with
   material data from calc/materials.py (each with its source).
6. Natural frequencies (spar bending and torsion, blade twist, quill bending
   and torsion, linkage, keel), gear-mesh frequencies; passive twist of the
   quill-carried outer blades.
7. Spar sizing table, ranked weak links, proposed fixes with new margins.

Units inside: SI (m, kg, s, N) unless a name ends in _mm / _g / _MPa / _deg.
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..cad import geom as G
from ..cad import params as P
from . import flapspring
from . import linkage
from . import materials as MAT

DATA = P.HW / "data"
RHO = 1.225                      # kg/m^3 (memory_misc)
GRAV = 9.81
V_CRUISE = P.CRUISE_V            # m/s, candidate-B cruise of the scratch flight study (was 9.0 from cruise_cycle.json)
MASS_KG = None                   # filled from the mass budget
CYCLES_PER_HOUR_CRUISE = None

# flight-hour spectrum (assumption, STRUCTURAL.md 3.1): fraction of flapping time
SPECTRUM = {"cruise": 0.85, "max_rate": 0.12, "gust_pullup": 0.03}


# =====================================================================================
# 1. wing mass model
# =====================================================================================
def wing_lumps():
    """Per-wing mass lumps: list of dict(name, m [kg], r [m] from the flap axis,
    x [mm], attach_r [m] spar station where its load enters the spar, or None
    if it sits on the yoke). Same items as massbudget.wing_inertia_kg_m2()."""
    from . import massbudget as MB
    hy, hz = P.HINGE_Y, P.HINGE_Z
    lumps = []

    def add(name, g, r_mm, x_mm, attach_mm):
        lumps.append(dict(name=name, m=g * 1e-3, r=r_mm * 1e-3, x=x_mm,
                          attach_r=None if attach_mm is None else attach_mm * 1e-3))

    for name, g, (x, y, z) in MB._wing_items():
        r = math.hypot(y - hy, z - hz)
        if "servo" in name or "MR85" in name:
            continue
        if name.endswith("arm spar"):
            r0, r1 = -9.0, P.WRIST_R - 2.0
            n = 12
            for k in range(n):
                rr = r0 + (k + 0.5) * (r1 - r0) / n
                add(f"arm spar seg {k}", g / n, abs(rr), G.spar_x(rr), max(rr, 0.0))
            continue
        if name.endswith("hand spar"):
            r0, r1 = P.WRIST_R + 3.0, P.SPAR_END_R
            n = 14
            for k in range(n):
                rr = r0 + (k + 0.5) * (r1 - r0) / n
                add(f"hand spar seg {k}", g / n, rr, G.spar_x(rr), rr)
            continue
        if name.startswith(("PET film blade", "CF rod quill", "PET film covert")):
            add(name, g, r, x, y - hy)          # rigid quill / bonded film: load at its own span station
            continue
        if name.startswith("music-wire"):
            idx = int(name.split()[-1])
            add(name, g, r, x, G.blades()[idx]["clip_r"])
            continue
        if name.startswith("MR128"):
            add(name, g, r, x, None)
            continue
        add(name, g, r, x, max(r, 0.0) if r > 25 else None)
    printed = {it["name"]: it for it in MB.printed_items()}
    for name in ("le_panel_arm", "le_panel_hand"):
        if name not in printed:
            continue
        it = printed[name]
        r0, r1 = {"le_panel_arm": (G.PANEL_Y0 - hy, P.WRIST_R), "le_panel_hand": (P.WRIST_R, P.HAND_PANEL_END)}[name]
        n = 8
        for k in range(n):
            rr = r0 + (k + 0.5) * (r1 - r0) / n
            add(f"{name} seg {k}", it["unit_g"] / n, rr, G.spar_x(rr), rr)
    for name in ("spar_splice", "spar_end_fitting", "spar_horn", "yoke"):
        if name not in printed:
            continue
        it = printed[name]
        x, y, z = it["positions"][0]
        r = math.hypot(y - hy, z - hz)
        attach = None if name in ("yoke", "spar_horn") else r
        add(name, it["unit_g"], r, x, attach)
    for name in ("blade_clip_arm", "blade_clip_hand"):
        if name not in printed:
            continue
        mine = [b for b in G.blades() if b["hand"] == (name == "blade_clip_hand") and not b["socket"]]
        for b in mine:
            add(f"{name} {b['index']}", printed[name]["unit_g"] / len(mine), b["clip_r"], G.spar_x(b["clip_r"]),
                b["clip_r"])
    # incidence servo (10 g) ~15 mm off the axis, as massbudget
    add("incidence servo", 10.0, 15.0, 60.0, None)
    return lumps


def lumps_inertia(lumps):
    return sum(l["m"] * l["r"] ** 2 for l in lumps)


def lumps_first_moment(lumps, outboard_of=0.0):
    return sum(l["m"] * l["r"] for l in lumps if l["r"] > outboard_of)


# =====================================================================================
# 2. kinematics: linkage as a smooth Fourier series
# =====================================================================================
class Kin:
    """phi(theta) of the crank-rocker as a 24-harmonic Fourier series, with
    analytic g = dphi/dtheta and g' = d2phi/dtheta2; transmission geometry."""

    def __init__(self, nh=24):
        th = np.linspace(0, 2 * math.pi, 4096, endpoint=False)
        phi = linkage.solve(th)[0]
        c = np.fft.rfft(phi) / len(th)
        self.c = c[: nh + 1]
        self.nh = nh
        self.th0 = math.radians(linkage.summary()["phase_theta0_deg"])

    def _eval(self, th, d=0):
        th = np.asarray(th, float)
        k = np.arange(self.nh + 1)
        e = np.exp(1j * np.multiply.outer(th, k))
        coef = self.c * (1j * k) ** d
        w = np.where(k == 0, 1.0, 2.0)
        return np.real((e * coef * w).sum(-1))

    def phi(self, th):
        return self._eval(th, 0)

    def g(self, th):
        return self._eval(th, 1)

    def gp(self, th):
        return self._eval(th, 2)

    def geometry(self, th):
        """Pins and unit vectors (y, z in m) at crank angle th (array)."""
        phi, mu, Pp, Q = linkage.solve(np.atleast_1d(th))
        H = np.array([P.HINGE_Y, P.HINGE_Z])[:, None] * 1e-3
        O = np.array([P.OUT_GEAR_Y, P.CRANK_Z])[:, None] * 1e-3
        Pp, Q = Pp * 1e-3, Q * 1e-3
        e = (Pp - Q) / np.hypot(*(Pp - Q))
        return dict(H=H, O=O, P=Pp, Q=Q, e=e, mu=mu)


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


# =====================================================================================
# 3. aerodynamics: independent quasi-steady blade element
# =====================================================================================
def aspect_ratio():
    return (P.WINGSPAN * 1e-3) ** 2 / (2 * P.SEMI_SPAN * P.MEAN_CHORD * 1e-6)


LIFT_SLOPE = 2 * math.pi * aspect_ratio() / (aspect_ratio() + 2)   # memory_misc
CN_MAX = 1.6           # load cap (dynamic stall allowance; STRUCTURAL.md 2.2)
CN90 = 1.8             # flat-plate normal force at 90 deg (memory_misc)
FEATHER_K = 2.0        # tanh sharpness of the prescribed feathering (the simulator uses a tanh flip)


_STRIPS = None


def strips():
    """Strip geometry (8 strips = 8 blades): radius, width, chord, twist gain, hand flag."""
    global _STRIPS
    if _STRIPS is None:
        _STRIPS = [dict(r=b["rc"] * 1e-3, dr=(b["r1"] - b["r0"]) * 1e-3, c=b["chord"] * 1e-3,
                        gain=b["gain"], hand=b["hand"], clip_r=b["clip_r"] * 1e-3, index=b["index"],
                        socket=b["socket"], load_r=blade_load_r(b) * 1e-3)
                   for b in G.blades()]
    return _STRIPS


def blade_load_r(b):
    """Span station (mm) where a blade's air load acts: its film centroid. The clip ring
    or the quill socket passes the spanwise moment of the offset load into the spar."""
    pts = G.blade_outline(b)
    return sum(p[1] for p in pts) / len(pts) - P.HINGE_Y


def _strip_arrays():
    S = strips()
    col = lambda k: np.array([float(s[k]) for s in S])[:, None]
    return col("r"), col("dr"), col("c"), col("gain"), np.array([s["hand"] for s in S])[:, None]


def added_mass_per_strip():
    """Flat-plate added mass rho pi c^2 / 4 per unit span (memory_misc), per strip (kg)."""
    return np.array([RHO * math.pi * s["c"] ** 2 / 4 * s["dr"] for s in strips()])


def strip_radius(ph):
    """Radius (m) of each strip over the beat: (8, n). The wing is rigid (no fold)."""
    r = _strip_arrays()[0]
    return r * np.ones((1, np.atleast_1d(np.asarray(ph, float)).size))


def strip_forces(phid, ph, i0, f_ref, V=V_CRUISE, feather_amp_deg=None):
    """Circulatory normal force per strip (N, + = up, along the wing normal) and
    pitching moment about the spar (N m, + = nose up), arrays (8, n).

    phid: flap rate (rad/s), ph: simulator phase (rad), i0: rigging + body
    incidence (rad, the camber folded in as an equivalent angle), f_ref: flap
    frequency used to normalise the prescribed feathering."""
    fa = math.radians(P.FEATHER_AMP_DEG if feather_amp_deg is None else feather_amp_deg)
    A = math.radians(P.STROKE_AMP_DEG)
    phid_ref = A * 2 * math.pi * f_ref
    phid = np.atleast_1d(np.asarray(phid, float))[None, :]
    ph = np.atleast_1d(np.asarray(ph, float))
    r0, dr, c0, gain, hand = _strip_arrays()
    r = r0 * np.ones((1, ph.size))                       # rigid wing: strips stay where they are
    c = c0 * np.ones((1, ph.size))
    theta_f = gain * fa * np.tanh(FEATHER_K * phid / phid_ref) / math.tanh(FEATHER_K)
    vn = r * phid
    alpha = i0 + theta_f - np.arctan2(vn, V)
    U2 = V * V + vn * vn
    sa = np.sin(alpha)
    cn = LIFT_SLOPE * sa * np.cos(alpha) + CN90 * sa * np.abs(sa)
    cn = np.clip(cn, -CN_MAX, CN_MAX)
    F = 0.5 * RHO * U2 * c * dr * cn
    xcp = (0.25 + 0.2 * np.abs(sa) - P.SPAR_FRAC) * c      # CP behind the spar (the design's CP model)
    return F, -F * xcp                                     # lift behind the axis -> nose down


# =====================================================================================
# 4. crank dynamics
# =====================================================================================
class Drive:
    def __init__(self, kin, I_struct, I_am, spring_k=0.0, I_lim=None, regen=True, J_rot=None,
                 R_total=None, spring_phi0=0.0, spring_fn=None):
        self.kin = kin
        self.I = I_struct + I_am           # per wing, kg m^2
        self.I_struct = I_struct
        self.I_am = I_am
        self.k = spring_k
        self.phi0 = spring_phi0            # spring neutral angle (rad) of the linear spring option
        self.spring_fn = spring_fn         # restoring moment (N m) on one wing as a function of phi (F1)
        self.I_lim = P.ESC_I_LIMIT_A if I_lim is None else I_lim
        self.regen = regen
        self.N = P.GEAR_RATIO
        self.eta = P.GEAR_EFF_STAGE ** 2
        self.J = P.MOTOR_ROTOR_J * self.N ** 2 if J_rot is None else J_rot
        self.R = (P.MOTOR_R_OHM + P.ESC_R_OHM + P.BATTERY_R_OHM) if R_total is None else R_total
        self.Kt = P.MOTOR_KT

    def motor(self, w_crank, volts):
        wm = w_crank * self.N
        i = (volts - self.Kt * wm) / self.R
        lo = -self.I_lim if self.regen else 0.0
        i = np.clip(i, lo, self.I_lim)
        Tm = self.Kt * (i - P.MOTOR_I0_A * np.sign(wm))
        Tc = np.where(Tm > 0, Tm * self.N * self.eta, Tm * self.N / self.eta)
        return Tc, i

    def aero_moment(self, th, w, i0, f_ref, V):
        g = self.kin.g(th)
        ph = th - self.kin.th0
        Fn, _ = strip_forces(g * w, ph, i0, f_ref, V)
        return float(np.sum(Fn[:, 0] * strip_radius(ph)[:, 0]))

    def accel(self, th, w, volts, i0, f_ref, V):
        g = float(self.kin.g(th))
        gp = float(self.kin.gp(th))
        phi = float(self.kin.phi(th))
        Jt = self.J + 2 * self.I * g * g
        dJ = 4 * self.I * g * gp
        Tc, _ = self.motor(w, volts)
        Ma = self.aero_moment(th, w, i0, f_ref, V)
        Q = float(Tc) + 2 * g * Ma + 2 * g * float(self.spring_moment(phi))
        return (Q - 0.5 * dJ * w * w) / Jt

    def spring_moment(self, phi):
        """Restoring moment of the flap spring on ONE wing (N m, + = wing up)."""
        if self.spring_fn is not None:
            return self.spring_fn(phi)
        return -self.k * (np.asarray(phi, float) - self.phi0)

    def run(self, volts, i0, f_ref, V=V_CRUISE, beats=16, steps=240, w0=None):
        w = 2 * math.pi * f_ref if w0 is None else w0
        th = 0.0
        dt = 1.0 / (f_ref * steps)
        hist = []
        t = 0.0
        n = int(beats * steps * 1.0)
        for k in range(n):
            a1 = self.accel(th, w, volts, i0, f_ref, V)
            a2 = self.accel(th + 0.5 * dt * w, w + 0.5 * dt * a1, volts, i0, f_ref, V)
            a3 = self.accel(th + 0.5 * dt * (w + 0.5 * dt * a1), w + 0.5 * dt * a2, volts, i0, f_ref, V)
            a4 = self.accel(th + dt * (w + 0.5 * dt * a2), w + dt * a3, volts, i0, f_ref, V)
            th_new = th + dt * (w + dt * (a1 + a2 + a3) / 6)
            w = w + dt * (a1 + 2 * a2 + 2 * a3 + a4) / 6
            th = th_new
            t += dt
            hist.append((t, th, w))
            if w < 0.2:
                break
        hist = np.array(hist)
        # last full crank turn
        th_end = hist[-1, 1]
        sel = hist[:, 1] > th_end - 2 * math.pi
        last = hist[sel]
        T = last[-1, 0] - last[0, 0]
        return dict(t=last[:, 0] - last[0, 0], theta=last[:, 1], w=last[:, 2], period=T,
                    freq=1.0 / T if T > 0 else 0.0, volts=volts)

    def solve_freq(self, f_target, i0, V=V_CRUISE, v_max=P.BATTERY_V_LOADED, tol=0.005):
        """Supply voltage (duty x pack) giving a mean flap rate f_target (secant on
        the voltage; frequency is close to linear in it)."""
        v0, v1 = 0.45 * v_max, 0.7 * v_max
        r0 = self.run(v0, i0, f_target, V)
        r1 = self.run(v1, i0, f_target, V)
        for _ in range(8):
            if abs(r1["freq"] - f_target) < tol * f_target:
                break
            slope = (r1["freq"] - r0["freq"]) / (v1 - v0)
            v2 = min(v_max, max(1.0, v1 + (f_target - r1["freq"]) / slope))
            r0, v0 = r1, v1
            r1, v1 = self.run(v2, i0, f_target, V, w0=2 * math.pi * f_target), v2
            if v2 >= v_max and r1["freq"] < f_target:
                break
        return r1


def beat_history(drive, res, i0, f_ref, V=V_CRUISE, n=360):
    """Resample one beat of a periodic run at n equal crank angles and compute every
    load history (SI units). Returns a dict of arrays + scalars."""
    th_raw = res["theta"] - res["theta"][0]
    w_raw = res["w"]
    t_raw = res["t"]
    th = np.linspace(0, 2 * math.pi, n, endpoint=False) + res["theta"][0]
    w = np.interp(th - res["theta"][0], th_raw, w_raw)
    t = np.interp(th - res["theta"][0], th_raw, t_raw)
    kin = drive.kin
    # crank acceleration from the equation of motion (exact, not differentiated)
    wd = np.array([drive.accel(a, b, res["volts"], i0, f_ref, V) for a, b in zip(th, w)])
    g, gp, phi = kin.g(th), kin.gp(th), kin.phi(th)
    phid = g * w
    phidd = gp * w * w + g * wd
    ph = th - kin.th0
    Fn, Mp = strip_forces(phid, ph, i0, f_ref, V)              # (8, n)
    reff = strip_radius(ph)
    m_am = added_mass_per_strip()
    F_am = -m_am[:, None] * reff * phidd[None, :]              # added-mass force (opposes acceleration)
    M_circ = np.sum(Fn * reff, 0)
    M_aero = M_circ + np.sum(F_am * reff, 0)
    M_spring = drive.spring_moment(phi)
    M_drive = drive.I_struct * phidd - M_aero - M_spring     # per wing, moment the conrod applies to the yoke
    geo = kin.geometry(th)
    lever = cross2(geo["P"] - geo["H"], geo["e"])                # m, moment arm of the rod force
    F_rod = M_drive / lever                                      # + = compression (pushes the lever)
    arm_c = cross2(geo["Q"] - geo["O"], geo["e"])
    T_crank_wing = F_rod * arm_c                                 # torque the gear supplies (one wing)
    Tc_motor, i_motor = drive.motor(w, res["volts"])
    out = dict(theta=th, t=t, w=w, wd=wd, phi=phi, phid=phid, phidd=phidd, ph=ph,
               Fn=Fn, Mp=Mp, F_am=F_am, reff=reff, M_circ=M_circ, M_aero=M_aero, M_drive=M_drive,
               F_rod=F_rod, lever=lever, mu=geo["mu"], T_wing=T_crank_wing, T_both=2 * T_crank_wing,
               T_vw=2 * M_drive * g, i_motor=i_motor, T_motor_crank=Tc_motor,
               freq=res["freq"], volts=res["volts"], i0=i0, V=V, geo=geo, M_spring=M_spring,
               F_horn=(flapspring.horn_force(phi) if drive.spring_fn is not None else np.zeros_like(phi)))
    out["lift_both_mean"] = float(np.mean(2 * np.sum(Fn, 0) * np.cos(phi)))
    return out


def trim_incidence(drive, f, n_load, weight, V=V_CRUISE):
    """Rigging + body incidence i0 such that the mean lift of both wings at
    constant crank speed f equals n_load x weight (bisection)."""
    th = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    kin = drive.kin
    phid = kin.g(th) * 2 * math.pi * f
    phi = kin.phi(th)
    ph = th - kin.th0

    def lift(i0):
        Fn, _ = strip_forces(phid, ph, i0, f, V)
        return float(np.mean(2 * np.sum(Fn, 0) * np.cos(phi)))

    lo, hi = math.radians(-10), math.radians(40)
    if lift(hi) < n_load * weight:
        return hi, lift(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if lift(mid) < n_load * weight:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), lift(0.5 * (lo + hi))


# =====================================================================================
# 5. load cases
# =====================================================================================
def weight_N():
    from . import massbudget as MB
    return MB.budget()["total_g"] * 1e-3 * GRAV


def build_model(added_mass=True, spring_k=0.0, inertia_scale=1.0, extra_I=0.0, spring=False, I_lim=None):
    """spring=True: the F1 cartridge spring of the design (calc/flapspring.py, real
    geometry: softening with cos phi, preload step); spring_k: a linear spring instead."""
    lumps = wing_lumps()
    I_s = lumps_inertia(lumps) * inertia_scale + extra_I
    r = np.array([s["r"] for s in strips()])
    I_am = float(np.sum(added_mass_per_strip() * r ** 2)) if added_mass else 0.0
    kin = Kin()
    fn = flapspring.moment if spring else None
    return lumps, Drive(kin, I_s, I_am, spring_k=spring_k, spring_fn=fn, I_lim=I_lim)


def run_cases(spring=True, f_cap=None):
    """The three flapping load cases (one periodic beat each) of the design: F1 flap
    spring (spring=True) and the F12 flap-rate cap f_cap (default params.F_FLAP_CAP):
    cruise at the simulator's cruise rate; max_rate = the cap at the cruise incidence;
    gust_pullup = the cap with the incidence raised to N_GUST x weight. The highest
    rate the motor could reach without the cap (full throttle at the loaded pack voltage
    and at 3.5 V per cell) is reported in meta."""
    f_cap = P.F_FLAP_CAP if f_cap is None else f_cap
    lumps, drv = build_model(spring=spring)
    W = weight_N()
    f_cr = P.CRUISE_F
    i0_1, lift1 = trim_incidence(drv, f_cr, 1.0, W)
    cases = {}
    r = drv.solve_freq(f_cr, i0_1)
    cases["cruise"] = beat_history(drv, r, i0_1, f_cr)
    rfull = drv.run(P.BATTERY_V_LOADED, i0_1, 7.0, beats=20, w0=2 * math.pi * 7.0)
    rsag = drv.run(3.5 * P.BATTERY_CELLS, i0_1, 7.0, beats=20, w0=2 * math.pi * 7.0)
    rmax = drv.solve_freq(f_cap, i0_1)
    cases["max_rate"] = beat_history(drv, rmax, i0_1, rmax["freq"])
    i0_g, lift_g = trim_incidence(drv, f_cap, N_GUST, W)
    rg = drv.solve_freq(f_cap, i0_g)
    cases["gust_pullup"] = beat_history(drv, rg, i0_g, rg["freq"])
    meta = dict(weight_N=W, f_cruise=f_cr, i0_cruise_deg=math.degrees(i0_1), lift_cruise_N=lift1,
                f_cap=f_cap, spring=spring, esc_current_limit_A=drv.I_lim,
                f_max_uncapped_full=rfull["freq"], f_max_uncapped_3v5_cell=rsag["freq"],
                volts_cruise=r["volts"], volts_at_cap=rmax["volts"], volts_gust=rg["volts"],
                i0_gust_deg=math.degrees(i0_g), lift_gust_N=lift_g, n_gust_achieved=lift_g / W,
                gust_velocity_equiv_m_s=V_CRUISE * math.tan(i0_g - i0_1))
    return lumps, drv, cases, meta


N_GUST = 2.5      # load factor for the gust / pull-up case (STRUCTURAL.md 2.4)


def spar_moment(h, lumps, r_station):
    """Flapwise bending moment (N m) of the spar at station r (m), over the beat:
    aero (blade forces at their film centroids, added mass included) minus the inertia of
    every lump attached outboard of r. + = tip-up bending."""
    S = strips()
    M = np.zeros_like(h["phidd"])
    for k, s in enumerate(S):
        if s["load_r"] > r_station:
            M += (h["Fn"][k] + h["F_am"][k]) * (s["load_r"] - r_station)
    for l in lumps:
        if l["attach_r"] is not None and l["attach_r"] > r_station:
            M -= l["m"] * l["r"] * h["phidd"] * (l["attach_r"] - r_station)
    return M


def spar_shear(h, lumps, r_station):
    S = strips()
    V = np.zeros_like(h["phidd"])
    for k, s in enumerate(S):
        if s["load_r"] > r_station:
            V += h["Fn"][k] + h["F_am"][k]
    for l in lumps:
        if l["attach_r"] is not None and l["attach_r"] > r_station:
            V -= l["m"] * l["r"] * h["phidd"]
    return V


def spar_torsion(h, r_station=0.0):
    """Spar torsion (N m) inboard of r: the blades' pitching moments (springs -> panel -> spar)."""
    S = strips()
    return sum(h["Mp"][k] for k, s in enumerate(S) if s["clip_r"] > r_station)


def wing_forces_yz(h, lumps):
    """Net force (N, y-z components) the wing+yoke exert on the hinge system, and the
    x-moment-arm-weighted sum (for the two-bearing split). Per wing (left)."""
    phi, phid, phidd = h["phi"], h["phid"], h["phidd"]
    n_hat = np.vstack([-np.sin(phi), np.cos(phi)])
    s_hat = np.vstack([np.cos(phi), np.sin(phi)])
    S = strips()
    F = np.zeros((2, len(phi)))
    Fx = np.zeros((2, len(phi)))
    for k, s in enumerate(S):
        f = (h["Fn"][k] + h["F_am"][k]) * n_hat
        xb = (G.spar_x(s["clip_r"] * 1e3) - (0.25 - P.SPAR_FRAC) * s["c"] * 1e3) * 1e-3
        F += f
        Fx += f * xb
    for l in lumps:
        # force on the hinge system = - m a (d'Alembert), a = r phidd n - r phid^2 s
        acc = l["r"] * phidd * n_hat - l["r"] * phid ** 2 * s_hat
        f = -l["m"] * acc
        F += f
        Fx += f * l["x"] * 1e-3
    # weight of the wing (small)
    mw = sum(l["m"] for l in lumps)
    F[1] -= mw * GRAV
    # F1 spring cartridge: force along y on the horn tip (compression pushes the left horn to +y)
    if "F_horn" in h:
        f = np.vstack([h["F_horn"], np.zeros_like(phi)])
        F += f
        Fx += f * X_SPRING
    return F, Fx


# geometry of the design (all from cad/params.py and cad/geom.py), m
X_BRG_REAR, X_BRG_FRONT = (x * 1e-3 for x in G.YOKE_BRG_X)        # yoke F695ZZ centres
X_ROD = 0.5e-3 * sum(P.GEARBOX_X["conrod"])                        # conrod mid-plane (left wing)
X_ROD_R = 0.5e-3 * sum(P.GEARBOX_X["conrod_r"])                    # right conrod: staggered CONROD_STAGGER forward
X_SPRING = 0.5e-3 * sum(P.FLAP_HORN_X)                             # spring-cartridge horn


def hinge_reactions(h, lumps, x_rod=None):
    """Reactions (N, vectors y-z) at the rear and front yoke bearings: what the stubs carry.
    x_rod: the conrod's mid-plane (default the left wing's; the right one is X_ROD_R)."""
    x_rod = X_ROD if x_rod is None else x_rod
    Fw, Fwx = wing_forces_yz(h, lumps)      # includes the spring-cartridge force on the horn
    Frod = h["F_rod"] * h["geo"]["e"]        # force of the rod ON the lever: compression pushes P away from Q
    Ftot = Fw + Frod
    Mx = Fwx + Frod * x_rod
    # Rr + Rf = -Ftot ; xr Rr + xf Rf = -Mx
    Rf = (-Mx + X_BRG_REAR * Ftot) / (X_BRG_FRONT - X_BRG_REAR)
    Rr = -Ftot - Rf
    return Rr, Rf, Fw


def gear_loads(h):
    """Tooth forces (N) and output-gear bearing / axle loads over the beat.
    Left gear: driven by the stage-2 pinion (both wings' torque), drives the right
    gear (right wing's torque = mirror, same magnitude as the left wing's)."""
    r_out = P.Z_OUT * P.MOD2 / 2e3
    r_s1 = P.Z_STAGE1 * P.MOD1 / 2e3
    Tb = h["T_both"]
    Tw = h["T_wing"]
    Ft2 = Tb / r_out                                   # pinion -> left gear
    Ft_lr = Tw / r_out                                 # left -> right gear
    T_inter = Tb / (P.Z_OUT / P.Z_PINION2)
    Ft1 = T_inter / r_s1
    c = P.gear_centres()
    O = np.array(c["out_l"]) * 1e-3
    u_p = (np.array(c["inter"]) * 1e-3 - O)
    u_p /= np.linalg.norm(u_p)
    u_r = np.array([-1.0, 0.0])
    t_p = np.array([-u_p[1], u_p[0]])                  # CCW tangent at the pinion mesh
    t_r = np.array([-u_r[1], u_r[0]])
    tan20 = math.tan(math.radians(20))
    # force of the pinion on the left gear: tangential (drives CCW for Tb > 0) + separating
    F_p = np.outer(t_p, Ft2) - np.outer(u_p, np.abs(Ft2) * tan20)
    # force of the right gear on the left gear: resists (-tangential) + separating
    F_r = -np.outer(t_r, Ft_lr) - np.outer(u_r, np.abs(Ft_lr) * tan20)
    # crank-pin force on the gear: reaction of the rod force on Q
    F_pin = -h["F_rod"] * h["geo"]["e"]
    return dict(Ft2=Ft2, Ft_lr=Ft_lr, Ft1=Ft1, T_inter=T_inter, F_p=F_p, F_r=F_r, F_pin=F_pin)


_xs2 = P.GEARBOX_X["stage2"]
# hub-bearing supports (m): centre of the rear bearing and of the front bearing (the right
# gear's front PAIR acts as one support at its centre, sharing the load)
X_GEAR_BRG_SIDE = {sd: tuple(0.5e-3 * (b0 + b1) for b0, b1 in P.OUT_BRG_X[sd]) for sd in ("L", "R")}
X_GEAR_BRG = X_GEAR_BRG_SIDE["L"]
X_TOOTH = 0.5e-3 * sum(_xs2)                                        # mid-face of the 42T gear
X_GEAR_FACE = _xs2[1] * 1e-3                                        # crank pin leaves the gear boss
X_PLATE_FRONT = tuple(x * 1e-3 for x in P.GEARBOX_X["front_plate"])
X_PLATE_REAR = tuple(x * 1e-3 for x in P.GEARBOX_X["rear_plate"])
# Crank pins are OVERHUNG (no crank cheek): the conrod force acts on the pin at the conrod's
# mid-plane, X_ROD (left) or X_ROD_R (right), ahead of the gear's front face; the pin is pressed
# through the full boss, so gear + pin is one rigid body on the two hub bearings.
CRANK_OVERHANG = {"L": X_ROD - X_GEAR_FACE, "R": X_ROD_R - X_GEAR_FACE}     # m: 3.5 / 10 mm


def mirror_y(v):
    """A (2, n) y-z vector history mirrored to the other wing (y -> -y)."""
    return np.vstack([-v[0], v[1]])


def output_gear_bearings(h, gl, side="L"):
    """F695ZZ reactions in an output-gear hub (N): moment balance about x of the tooth
    forces (mid-face) and the crank-pin force (at the conrod mid-plane, overhung).
    Left gear: pinion + L-R mesh forces, its own pin. Right gear: the reaction of the L-R
    mesh (-F_r) and the mirror image of the left pin force (the wings flap as mirror
    images), the pin overhanging further (staggered conrod)."""
    a, b = X_GEAR_BRG_SIDE[side]
    if side == "L":
        F_teeth, Fp, xp = gl["F_p"] + gl["F_r"], gl["F_pin"], X_ROD
    else:
        F_teeth, Fp, xp = -gl["F_r"], mirror_y(gl["F_pin"]), X_ROD_R
    tot = F_teeth + Fp
    mom = F_teeth * X_TOOTH + Fp * xp
    Rb = (mom - a * tot) / (b - a)    # load carried by the front bearing (force from gear onto bearing)
    Ra = tot - Rb
    return Ra, Rb, tot, mom


def pin_bearing_factors(x_rod, side="L"):
    """|front|, |rear| hub-bearing load per newton of crank-pin force alone (lever rule)."""
    a, b = X_GEAR_BRG_SIDE[side]
    return (x_rod - a) / (b - a), (x_rod - b) / (b - a)


def axle_cases(Ra, Rb, side="L"):
    """The fixed 10 mm output axle, simply supported in the rear plate and the front
    plate and ending at the gear's (boss's) front face, carrying the gear bearings (the
    front support overhung 12.5 / 16.5 mm ahead of the front plate). Returns the bending
    moment at the front plate (N m) and the plate reactions (N)."""
    xa, xb = X_GEAR_BRG_SIDE[side]
    xr = 0.5 * sum(X_PLATE_REAR)
    xF = 0.5 * sum(X_PLATE_FRONT)
    V = Ra + Rb
    M_F = Ra * (xa - xF) + Rb * (xb - xF)       # moment at the front support
    R_rear = -M_F / (xr - xF)
    R_front = V - R_rear
    return dict(V=V, R_rear_plate=R_rear, R_front_plate=R_front, M_through=M_F)


def _conrod_eyes():
    """(small-end, big-end) eye radii of the conrod, read from its part module's source
    (importing a part loads the CAD kernel)."""
    import ast
    src = (P.HW / "cad" / "parts" / "conrod.py").read_text(encoding="utf-8")
    vals = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("EYE_R", "BIG_EYE_R"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    return vals["EYE_R"], vals["BIG_EYE_R"]


def socket_pressure(V, M, d, L):
    """Peak bearing pressure (Pa) of a pin in a socket of diameter d, length L (m)
    loaded at the socket face by a shear V and a moment M (linear pressure
    distribution, rigid pin): p = 4V/(dL) + 6M/(dL^2) (+ for same sense)."""
    return 4 * np.abs(V) / (d * L) + 6 * np.abs(M) / (d * L * L)


def tube_Z(od, idd):
    return math.pi * (od ** 4 - idd ** 4) / (32 * od)


def d_section_Z(R, c, n=801):
    """Smallest elastic section modulus (mm^3) over all bending directions of a solid
    round bar of radius R with one flat c from its axis (numerical, on a grid)."""
    s = np.linspace(-R, R, n)
    Y, Zg = np.meshgrid(s, s)
    m = (Y * Y + Zg * Zg <= R * R) & (Y <= c)
    dA = (s[1] - s[0]) ** 2
    y, z = Y[m], Zg[m]
    y, z = y - y.mean(), z - z.mean()
    best = np.inf
    for a in np.linspace(0.0, math.pi, 181):
        d = y * math.cos(a) + z * math.sin(a)             # distance from the neutral axis
        best = min(best, float(np.sum(d * d) * dA / np.abs(d).max()))
    return best


def right_cheek_notch():
    """The incidence-servo pocket of the RIGHT yoke notches its front clevis cheek (the
    staggered cheek x 52 .. 56 lies in the pocket's x range; cad/parts/yoke.py). Returns
    (u, depth, u / ROCKER_R) at the cheek section (perpendicular to the cheek, u mm from the
    lever pin) where moment / section modulus is largest; depth = how much of the 2
    YOKE_CHEEK_R deep section the pocket (below its top z, inside its y range) removes."""
    import ast
    src = (P.HW / "cad" / "parts" / "yoke.py").read_text(encoding="utf-8")
    v = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("SERVO", "SERVO_SHAFT"):
            v[node.targets[0].id] = ast.literal_eval(node.value)
    servo, shaft = v["SERVO"], v["SERVO_SHAFT"]
    hy, hz = P.HINGE_Y, P.HINGE_Z
    z_top = shaft[1] + servo[1] / 2
    w = G.YOKE_SHELL
    y_lo, y_hi = hy + 9.5 - servo[2], hy + 10.5                      # pocket y range (cy0 + w, cy1 + 1)
    psi = math.pi + math.radians(P.ROCKER_DELTA_DEG)
    p = np.array([hy + P.ROCKER_R * math.cos(psi), hz + P.ROCKER_R * math.sin(psi)])
    dvec = (np.array([hy, hz]) - p) / P.ROCKER_R
    nvec = np.array([-dvec[1], dvec[0]])
    R = G.YOKE_CHEEK_R
    s = np.linspace(-R, R, 561)
    best = (0.0, 0.0, 0.0, 0.0)
    for u in np.linspace(1.0, P.ROCKER_R - 0.5 * G.YOKE_BEAM_OD, 241):     # free cheek, up to the beam
        pts = p + u * dvec + s[:, None] * nvec
        cut = (pts[:, 1] < z_top) & (pts[:, 0] > y_lo) & (pts[:, 0] < y_hi)
        dep = float(cut.sum()) * (s[1] - s[0])
        crit = u / (2 * R - dep) ** 2
        if crit > best[0]:
            best = (crit, float(u), dep, float(u) / P.ROCKER_R)
    return best[1], best[2], best[3]


def cage_Z(n=720):
    """Smallest section modulus (mm^3, over all bending directions) of the yoke's spar-housing
    cage: the annulus from the cage bore to the housing OD with the bottom window
    (+/- SPAR_CAGE_WINDOW_DEG about straight down) removed. Numerical (polar grid)."""
    ro = 0.5 * G.SPAR_BEARING[0] + G.SPAR_HOUSING_WALL
    ri = G.SPAR_CAGE_BORE_R
    w = math.radians(G.SPAR_CAGE_WINDOW_DEG)
    r = np.linspace(ri, ro, 24)
    r = 0.5 * (r[1:] + r[:-1])
    dr = (ro - ri) / 23
    th = np.linspace(-math.pi, math.pi, n, endpoint=False) + math.pi / n
    R, T = np.meshgrid(r, th)
    keep = np.abs(np.angle(np.exp(1j * (T + math.pi / 2)))) > w          # angle from straight down
    R, T = R[keep], T[keep]
    dA = R * dr * (2 * math.pi / n)
    x, z = R * np.cos(T), R * np.sin(T)
    xc, zc = (dA * x).sum() / dA.sum(), (dA * z).sum() / dA.sum()
    best = math.inf
    for a in np.linspace(0, math.pi, 90, endpoint=False):
        d = (x - xc) * math.sin(a) - (z - zc) * math.cos(a)                  # distance from the axis
        best = min(best, float((dA * d * d).sum() / (np.abs(d).max() + 0.5 * dr)))
    return best


def tube_J(od, idd):
    return math.pi * (od ** 4 - idd ** 4) / 32


def amp_mean(x):
    x = np.asarray(x, float)
    return 0.5 * (x.max() - x.min()), 0.5 * (x.max() + x.min())


def vnorm(v):
    return np.hypot(v[0], v[1])


# =====================================================================================
# 6. load histories (named loads, SI) per flapping case
# =====================================================================================
R_BRG_IN, R_BRG_OUT = (r * 1e-3 for r in G.SPAR_BRG_R)           # MR148 centres (r from the hinge)
R_ROOT = R_BRG_OUT + 0.5e-3 * G.SPAR_BEARING[1]                    # arm spar at the outer bearing's outer face
R_HORN_CLAMP = 0.5 * (R_BRG_IN + R_BRG_OUT)                         # spar-horn clamp (no hole) between the bearings
R_SPLICE = P.WRIST_R * 1e-3                                         # splice vertex (the fixed bend)
R_SPLICE_HAND = (P.WRIST_R + P.SPLICE["hand_socket"]) * 1e-3        # hand spar leaves the splice (socket mouth)
R_SPLICE_ARM = (P.WRIST_R - P.SPLICE["arm_socket"]) * 1e-3          # arm spar enters the splice (socket mouth)
R_FIT = (P.SPAR_END_R - P.SPAR_END_FIT["spar_socket"]) * 1e-3       # hand spar enters the spar-end fitting
R_HOUSING = 0.003                    # yoke spar housing meets the web (hy +/- 3)
QUILL_ROOT = 0.022                   # quill leaves the clip tail 22 mm behind the spar axis (_clip.py)
CLIP_RING = 0.0056                   # clip tail meets the ring (arm clip; hand 4.1 mm)


def socket_blade_loads(h, lumps):
    """Per socketed blade (quill in the spar-end fitting): shear (N) and moment (N m) at the
    socket mouth over the beat: the blade's air load at its film centroid minus the
    flapping inertia of its film (at the centroid) and quill (at the middle of its free
    length)."""
    out = {}
    by = {l["name"]: l for l in lumps}
    mouth = P.SPAR_END_FIT["quill_socket"]
    for k, b in enumerate(G.blades()):
        if not b["socket"]:
            continue
        ux, uy = b["dir"]
        sx, sy = b["spar_pt"]
        pts = G.blade_outline(b)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        d_air = max((cx - sx) * ux + (cy - sy) * uy - mouth, 0.0) * 1e-3
        d_q = 0.5 * (b["quill_len"] - mouth) * 1e-3
        lf = by[f"PET film blade {k}"]
        lq = by[f"CF rod quill {b['quill_d']:g} mm {k}"]
        a_f = lf["m"] * lf["r"] * h["phidd"]
        a_q = lq["m"] * lq["r"] * h["phidd"]
        V = h["Fn"][k] + h["F_am"][k] - a_f - a_q
        M = (h["Fn"][k] + h["F_am"][k] - a_f) * d_air - a_q * d_q
        out[k] = dict(V=V, M=M, d_air=d_air, m_blade=lf["m"] + lq["m"])
    return out


def load_histories(h, lumps):
    L = {}
    L["M_drive"] = h["M_drive"]
    L["F_rod"] = h["F_rod"]
    L["T_both"] = h["T_both"]
    L["M_root"] = spar_moment(h, lumps, R_ROOT)
    L["V_root"] = spar_shear(h, lumps, R_ROOT)
    L["M_horn_clamp"] = spar_moment(h, lumps, R_HORN_CLAMP)
    L["M_housing"] = spar_moment(h, lumps, R_HOUSING)
    L["M_splice_hand"] = spar_moment(h, lumps, R_SPLICE_HAND)
    L["M_splice_arm"] = spar_moment(h, lumps, R_SPLICE_ARM)
    L["M_splice"] = spar_moment(h, lumps, R_SPLICE)
    L["V_splice"] = spar_shear(h, lumps, R_SPLICE)
    L["M_fit"] = spar_moment(h, lumps, R_FIT)
    L["V_fit"] = spar_shear(h, lumps, R_FIT)
    L["T_splice"] = spar_torsion(h, R_SPLICE)        # pitching moments of the blades outboard of the bend
    L["T_fit"] = spar_torsion(h, R_FIT)
    L["T_spar"] = spar_torsion(h, 0.0)
    # MR128 couple: outer-bearing reaction = V + M(R_out)/s, inner = -M(R_out)/s
    s = R_BRG_OUT - R_BRG_IN
    M_bo = spar_moment(h, lumps, R_BRG_OUT)
    V_bo = spar_shear(h, lumps, R_BRG_OUT)
    L["R_mr128_out"] = V_bo + M_bo / s
    L["R_mr128_in"] = -M_bo / s
    Rr, Rf, Fw = hinge_reactions(h, lumps)
    Rr_r, Rf_r, _ = hinge_reactions(h, lumps, X_ROD_R)
    # the hinge checks take the wing whose bearing peak is higher (left / right clevis differ
    # by the conrod stagger); both are kept
    L["R_hinge_rear_L"], L["R_hinge_front_L"], L["R_hinge_rear_R"], L["R_hinge_front_R"] = Rr, Rf, Rr_r, Rf_r
    L["R_hinge_rear"] = Rr if vnorm(Rr).max() >= vnorm(Rr_r).max() else Rr_r
    L["R_hinge_front"] = Rf if vnorm(Rf).max() >= vnorm(Rf_r).max() else Rf_r
    gl = gear_loads(h)
    L["Ft1"], L["Ft2"], L["Ft_lr"], L["T_inter"] = gl["Ft1"], gl["Ft2"], gl["Ft_lr"], gl["T_inter"]
    for sd in ("L", "R"):
        Ra, Rb, tot, mom = output_gear_bearings(h, gl, sd)
        L[f"R_gear_brg_rear_{sd}"], L[f"R_gear_brg_front_{sd}"] = Ra, Rb
        ax = axle_cases(Ra, Rb, sd)
        L[f"V_axle_{sd}"] = ax["V"]
        L[f"M_axle_thru_{sd}"], L[f"R_plate_front_thru_{sd}"], L[f"R_plate_rear_thru_{sd}"] = (
            ax["M_through"], ax["R_front_plate"], ax["R_rear_plate"])
    L["R_gear_brg_rear"], L["R_gear_brg_front"] = L["R_gear_brg_rear_L"], L["R_gear_brg_front_L"]
    L["F_pin_gear"] = h["F_rod"]                      # overhung pin: the whole rod force goes into the gear boss
    L["F_horn"] = h["F_horn"]
    L["Fn"] = h["Fn"] + h["F_am"]
    L["Mp"] = h["Mp"]
    L["_sock"] = socket_blade_loads(h, lumps)
    return L


def project_peak(v):
    """A vector load history (2, n) projected on the direction of its peak: (n,) signed."""
    mag = vnorm(v)
    k = int(np.argmax(mag))
    u = v[:, k] / max(mag[k], 1e-12)
    return u[0] * v[0] + u[1] * v[1]


# =====================================================================================
# 7. static / one-off cases
# =====================================================================================
LOCK_R = P.LOCK_R * 1e-3          # glide-lock pin radius on the left gear (drawn in the CAD)
LOCK_D = P.LOCK_PIN_D * 1e-3       # 2 mm steel lock pin
A_HAND_CATCH = 10.0       # g, hand catch (assumption)
A_HARD_LANDING = 25.0     # g, hard landing on grass / belly (assumption)


def static_cases(lumps, drv, cases, meta):
    kin = drv.kin
    W = meta["weight_N"]
    out = {}
    th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    geo = kin.geometry(th)
    arm_c = cross2(geo["Q"] - geo["O"], geo["e"])
    lever = cross2(geo["P"] - geo["H"], geo["e"])
    phi = kin.phi(th)
    # --- stall / slow jam at the current limit: one wing blocked, full limited torque into it
    from . import drivetrain as D
    T_cur = D.analyse()["crank_torque_at_current_limit_Nm"]
    T_clutch = P.CLUTCH["slip_torque_crank_Nm"]
    T_lim = min(T_cur, T_clutch)          # the slip clutch (F11) or the ESC current limit, whichever is lower
    F_jam = T_lim / np.abs(arm_c)
    near_bottom = phi < phi.min() + math.radians(5)
    near_top = phi > phi.max() - math.radians(5)
    mid = np.abs(phi) < math.radians(10)
    out["stall_jam"] = dict(
        T_crank_Nm=T_lim, T_current_limit_Nm=T_cur, T_clutch_slip_Nm=T_clutch,
        limited_by="slip clutch" if T_clutch < T_cur else "ESC current limit",
        F_rod_mid_stroke_N=float(np.median(F_jam[mid])),
        F_rod_5deg_from_bottom_N=float(F_jam[near_bottom].min()),
        F_rod_5deg_from_top_N=float(F_jam[near_top].min()),
        F_rod_median_N=float(np.median(F_jam)),
        M_wing_mid_stroke_Nm=float(np.median((F_jam * np.abs(lever))[mid])),
        note="wing blocked by hand or ground; the closer the crank is to a dead centre "
             "(stroke end), the larger the rod force for the same motor torque (toggle)")
    # design value for the jam: the wing blocked 5 deg above its bottom (landing / hand catch)
    F_jam_design = out["stall_jam"]["F_rod_5deg_from_bottom_N"]
    out["stall_jam"]["F_rod_design_N"] = F_jam_design
    # --- jam at speed: rotor kinetic energy into the drivetrain stiffness
    w = 2 * math.pi * meta["f_cruise"]
    J = drv.J
    c_steel = 14e9                                        # N/m per m of face = 14 N/(mm um) (memory_polymer_gears)
    c_pom = c_steel * MAT.POM["E_GPa"] / 206.0
    k2 = c_pom * P.FACE2 * 1e-3 * (P.Z_OUT * P.MOD2 / 2e3) ** 2
    k1 = c_pom * P.FACE1 * 1e-3 * (P.Z_STAGE1 * P.MOD1 / 2e3) ** 2 * (P.Z_OUT / P.Z_PINION2) ** 2
    k_t = 1 / (1 / k1 + 1 / k2)
    E_kin = 0.5 * J * w * w
    T_spike = w * math.sqrt(J * k_t)
    # with the slip clutch on the intermediate shaft the rotor and stage 1 are cut off at the
    # slip torque; only the stage-2 pinion + output gears (small inertia) remain downstream
    out["jam_at_speed"] = dict(rotor_inertia_at_crank=J, E_kin_J=E_kin, k_torsion_crank_Nm_rad=k_t,
                               T_spike_without_clutch_Nm=T_spike, T_spike_Nm=T_clutch * 1.1,
                               ratio_to_current_limit=T_spike / T_cur,
                               clutch_note="with the clutch the torque into the crank is the slip torque "
                                           "(x 1.1 for static vs kinetic friction, estimate)",
                               note="elastic estimate; the real spike is cut by whatever breaks or slips "
                                    "first; even with 100x more compliance the spike is ~3x the current limit")
    # --- glide lock: wings parked at phi = 0, loaded by gliding lift at n = 1 and n = N_GUST
    th_p = math.radians(linkage.crank_angle_level(descending=True))
    gp = float(kin.g(th_p))
    gpar = kin.geometry(np.array([th_p]))
    lever_p = float(cross2(gpar["P"] - gpar["H"], gpar["e"])[0])
    arm_p = float(cross2(gpar["Q"] - gpar["O"], gpar["e"])[0])
    gl = {}
    for n in (1.0, N_GUST):
        # glide: no flapping; incidence trimmed for n W
        lo, hi = math.radians(-5), math.radians(40)
        for _ in range(40):
            i0 = 0.5 * (lo + hi)
            Fn, Mp = strip_forces(np.zeros(1), np.array([math.pi]), i0, meta["f_cruise"])
            if 2 * Fn.sum() < n * W:
                lo = i0
            else:
                hi = i0
        r = strip_radius(np.array([math.pi]))[:, 0]
        clip = np.array([s["clip_r"] for s in strips()])
        M = float(np.sum(Fn[:, 0] * r))
        M_root = float(np.sum(Fn[:, 0] * np.maximum(clip - R_ROOT, 0)))
        F_rod = M / lever_p
        T_lock = 2 * M * gp
        F_pin = T_lock / LOCK_R
        gl[f"n{n:g}"] = dict(i0_deg=math.degrees(i0), M_wing_Nm=M, M_spar_root_Nm=M_root, F_rod_N=F_rod,
                             T_lock_Nm=T_lock, F_lock_pin_N=F_pin,
                             tau_lock_pin_MPa=F_pin / (math.pi * (LOCK_D / 2) ** 2) * 1e-6,
                             p_lock_pin_in_POM_MPa=F_pin / (LOCK_D * P.LOCK_ENGAGE * 1e-3) * 1e-6,
                             T_spar_Nm=float(Mp.sum()), Ft_LR_N=M * gp / (P.Z_OUT * P.MOD2 / 2e3))
    out["glide_lock"] = dict(theta_park_deg=math.degrees(th_p), dphi_dtheta=gp, lever_mm=lever_p * 1e3,
                             crank_arm_mm=arm_p * 1e3, cases=gl,
                             note="lock pin: %.0f mm steel pin at r = %.0f mm, %.0f mm engagement in the left "
                                  "output gear (CAD: gear_output.py, gearbox_front_plate.py)" % (P.LOCK_PIN_D, P.LOCK_R, P.LOCK_ENGAGE))
    # --- hard landing / hand catch: body decelerates at a, wings parked and locked
    land = {}
    S1 = sum(l["m"] * l["r"] for l in lumps if l["attach_r"] is not None or l["r"] > 0.02)
    S1_root = sum(l["m"] * (l["attach_r"] - R_ROOT) for l in lumps
                  if l["attach_r"] is not None and l["attach_r"] > R_ROOT)
    S1_at = lambda rs: sum(l["m"] * (l["attach_r"] - rs) for l in lumps          # noqa: E731
                           if l["attach_r"] is not None and l["attach_r"] > rs)
    for name, a in (("hand_catch_10g", A_HAND_CATCH), ("hard_landing_25g", A_HARD_LANDING)):
        M = a * GRAV * S1
        land[name] = dict(a_g=a, M_wing_Nm=M, M_spar_root_Nm=a * GRAV * S1_root,
                          M_splice_hand_Nm=a * GRAV * S1_at(R_SPLICE_HAND),
                          M_splice_arm_Nm=a * GRAV * S1_at(R_SPLICE_ARM), M_splice_Nm=a * GRAV * S1_at(R_SPLICE),
                          M_fit_Nm=a * GRAV * S1_at(R_FIT), F_rod_N=M / lever_p,
                          T_lock_Nm=2 * M * gp, F_lock_pin_N=2 * M * gp / LOCK_R)
    # keel: everything aft of the gearbox collar (x < 15 mm) decelerates with the body
    from . import massbudget as MB
    items = MB.bought_items() + MB.printed_items()
    m_aft, mx_aft = 0.0, 0.0
    for it in items:
        if it["group"] == "wing":
            continue
        for p in it["positions"]:
            if p[0] < 15.0 and it["name"] not in ("shell_mid_upper", "shell_mid_lower"):
                m_aft += it["unit_g"] * 1e-3
                mx_aft += it["unit_g"] * 1e-3 * (15.0 - p[0]) * 1e-3
    for name, a in (("hand_catch_10g", A_HAND_CATCH), ("hard_landing_25g", A_HARD_LANDING)):
        land[name]["M_keel_Nm"] = a * GRAV * mx_aft
    land["aft_mass_kg"] = m_aft
    land["aft_arm_m"] = mx_aft / max(m_aft, 1e-9)
    out["landing"] = land
    out["first_moment_wing_kgm"] = S1
    return out


# =====================================================================================
# 8. part checks: stress, static safety factor, fatigue life
# =====================================================================================
def rect_Z_eff(depth, breadth, wall, skin, infill):
    """Section modulus (mm^3) of a printed rectangle bent across `depth`:
    solid perimeter walls (thickness `wall`) at the depth extremes, solid skins
    (`skin`) at the breadth extremes, the core at the infill fraction."""
    I_full = breadth * depth ** 3 / 12
    bc, dc = max(breadth - 2 * skin, 0), max(depth - 2 * wall, 0)
    I_core = bc * dc ** 3 / 12
    return (I_full - (1 - infill) * I_core) / (depth / 2)


def tube_Z_eff(od, idd, wall, infill):
    """Printed tube: perimeters `wall` thick at the outer and inner surfaces, infill between."""
    ri, ro = od / 2 - wall, idd / 2 + wall
    I_full = math.pi * (od ** 4 - idd ** 4) / 64
    if ri <= ro:
        return I_full / (od / 2)
    I_core = math.pi * ((2 * ri) ** 4 - (2 * ro) ** 4) / 64
    return (I_full - (1 - infill) * I_core) / (od / 2)


def tube_J_eff(od, idd, wall, infill):
    J_full = tube_J(od, idd)
    ri, ro = od / 2 - wall, idd / 2 + wall
    if ri <= ro:
        return J_full
    J_core = math.pi * ((2 * ri) ** 4 - (2 * ro) ** 4) / 32
    return J_full - (1 - infill) * J_core


WALL = 0.45                  # mm per perimeter (cad/build_mass.py line width)
PETG_TEMP_GEARBOX = 0.8      # strength factor for printed parts next to the motor (~45 degC, assumption)
SERVO_RATED_NM = P.SERVO_RATED_KGCM * 0.0981   # N m (DESIGN.md 13.2)


class Checker:
    def __init__(self, cases):
        self.cases = cases
        self.rows = []

    def add(self, part, check, sig, static=None, strength=None, life=None, cpb=1.0, reversed_=False,
            confidence="medium", source="", mode="", note="", material="", strength_label="",
            peak_only=False, units="MPa", group="", interlayer=None, target_override=None):
        """sig(case) -> stress history over the beat (MPa) for the flapping cases.
        static: dict(case -> stress) of one-off cases. life(sa, sm) -> cycles, or
        None (the check has no fatigue mechanism: static, creep or wear)."""
        hist = {c: np.atleast_1d(np.asarray(sig(c), float)) for c in self.cases}
        peaks = {c: float(np.max(np.abs(v))) for c, v in hist.items()}
        if static:
            peaks.update({k: float(abs(v)) for k, v in static.items()})
        worst_case = max(peaks, key=peaks.get)
        peak = peaks[worst_case]
        sf = (strength / peak) if (strength and peak > 0) else math.inf
        sf_flap = (strength / max(peaks[c] for c in self.cases)) if strength and max(peaks[c] for c in self.cases) > 0 else math.inf
        row = dict(part=part, check=check, mode=mode, material=material, units=units, peak=peak,
                   worst_case=worst_case, peaks=peaks, strength=strength, strength_basis=strength_label,
                   SF_static=sf, SF_flapping=sf_flap, confidence=confidence, source=source, note=note,
                   group=group or part)
        # design target (params.py, STRUCTURAL.md 1): bearings vs C0r; low-confidence data or
        # load across the print layers; everything else
        across = ("ACROSS" in check or "interlayer" in strength_label) if interlayer is None else interlayer
        if target_override is not None:
            target = target_override
        elif group == "bearings":
            target = P.TARGET_SF_BEARING
        elif confidence == "low" or across:
            target = P.TARGET_SF_LOW_CONF
        else:
            target = P.TARGET_SF
        row["SF_target"] = target
        row["meets_SF"] = bool(sf >= target)
        if life is not None:
            dmg, dmg_cr, blocks = 0.0, 0.0, {}
            for c, v in hist.items():
                if peak_only or reversed_:
                    sa, sm = float(np.max(np.abs(v))), 0.0
                else:
                    sa, sm = amp_mean(v)
                N = life(sa, sm)
                n_h = self.cases[c]["freq"] * 3600 * cpb
                d = n_h / N if (N and N != math.inf) else 0.0
                blocks[c] = dict(sa=sa, sm=sm, N_cycles=N, cycles_per_hour=n_h)
                dmg += SPECTRUM[c] * d
                if c == "cruise":
                    dmg_cr = d
            row["fatigue_blocks"] = blocks
            row["life_h"] = (1 / dmg) if dmg > 0 else math.inf
            row["life_cruise_only_h"] = (1 / dmg_cr) if dmg_cr > 0 else math.inf
        else:
            row["life_h"] = None
            row["life_cruise_only_h"] = None
        row["life_target_h"] = P.TARGET_LIFE_H
        row["meets_life"] = bool(row["life_h"] is None or row["life_h"] >= P.TARGET_LIFE_H)
        self.rows.append(row)
        return row


def petg_life_fn(interlayer=False, temp=1.0):
    return lambda sa, sm: MAT.petg_life(sa, sm, interlayer=interlayer, temp_factor=temp)


def analyse_parts(lumps, drv, cases, meta, st, loads):
    """Every part of the REDESIGN against its target (params.TARGET_*): one Checker
    row per failure mode. All geometry from cad/params.py, cad/geom.py, the part
    modules' constants and calc/flapspring.py (no special cases)."""
    from . import drivetrain as D
    from .structures import twist_springs
    L = loads
    ck = Checker(cases)
    cfrp = MAT.CFRP_TUBE
    s_lo = cfrp["flex_strength"][0]
    jam = st["stall_jam"]["F_rod_design_N"]
    land = st["landing"]["hard_landing_25g"]
    catch = st["landing"]["hand_catch_10g"]
    glide = st["glide_lock"]["cases"][f"n{N_GUST:g}"]
    pin_steel = MAT.STEEL_PIN
    Sut, Sy = pin_steel["Sut"][0], pin_steel["Sy"][0]
    Se_fret = MAT.steel_endurance(Sut, kf_fretting=2.0)
    Se = MAT.steel_endurance(Sut)
    steel_fret = lambda sa, sm: MAT.steel_life(sa, sm, Sut, Se_fret)
    steel_free = lambda sa, sm: MAT.steel_life(sa, sm, Sut, Se)
    src_petg = "martins2024 (S-N), amza2021 (strength, interlayer), memory_peterson (Kt)"
    src_pacf = "memory_polymers (PA-CF strength, low end); S-N shape of the PETG fit (assumption)"
    uts_xy = MAT.PETG["uts_inplane"][0]
    pa_xy, pa_z = MAT.PA_CF["uts_inplane"][0], MAT.PA_CF["uts_interlayer"][0]
    PA_T = 0.9                       # PA-CF strength factor next to the motor (~45 degC, judgement)
    pa_life = lambda inter=False, k=1.0: (lambda sa, sm: MAT.pacf_life(sa / k, sm / k, interlayer=inter))
    pa_bear = MAT.PACF_BEARING_ALLOW
    A7 = MAT.AL7075
    a7_life = lambda inter=False, k=1.0: MAT.al7075_life
    src_a7 = "memory_metals_7075 (from memory, not re-checked); Kt judgement"

    def mat(key):
        """Strengths of the material params.PART_MATERIAL[key] (yoke, splice): machined
        7075-T6 or printed PA-CF. Metal: isotropic, solid section, Sy for the static
        SF, Basquin (al7075_life) for fatigue."""
        if P.PART_MATERIAL[key] == "AL-7075":
            return dict(tag="Al 7075-T6", xy=A7["Sy"], z=A7["Sy"], life=a7_life, bear=A7["bearing_allow"],
                        fill=1.0, lab="Al 7075-T6 yield 503 (memory)", zlab="Al 7075-T6 yield 503 (isotropic)",
                        blab="Al 7075-T6 bearing 0.6 Sy = 302 (judgement)", material="aluminium 7075-T6, machined",
                        conf="medium", src=src_a7, inter=False)
        return dict(tag="PA-CF", xy=pa_xy, z=pa_z, life=pa_life, bear=pa_bear, fill=None,
                    lab="PA-CF in-plane 60 MPa (low)", zlab="PA-CF interlayer 30 MPa (low)",
                    blab="long-term bearing 15 MPa (0.25 x 60)", material="PA-CF 40 %", conf="low",
                    src=src_pacf, inter=True)
    YM, WM, FM = mat("yoke"), mat("splice"), mat("fitting")
    yk = f"yoke ({YM['tag']})"
    cf_life = lambda s: (lambda sa, sm: MAT.cfrp_life(sa, sm, s))
    Zpin = lambda d: math.pi * d ** 3 / 32
    tau2 = lambda F, d: np.abs(F) / (2 * math.pi * d * d / 4)          # double shear
    yb = P.BRG_DIMS

    # ---------------- spars ----------------
    ao, ai = P.ARM_SPAR
    ho, hi = P.HAND_SPAR
    Za, Zh_ = tube_Z(ao, ai), tube_Z(ho, hi)
    po, pi_, pr = P.ARM_SPAR_PLUG
    Za_p = math.pi * (ao ** 4 - pi_ ** 4) / (32 * ao)          # spar + bonded inner plug (same E)
    Za_root = Za_p if R_ROOT * 1e3 < pr else Za
    Za_horn = Za_p if R_HORN_CLAMP * 1e3 < pr else Za
    M_plug = {c: spar_moment(cases[c], lumps, pr * 1e-3) for c in cases}
    ck.add(f"arm spar {ao:g}x{ai:g} CF", f"bending at the outer {P.SPAR_BRG} (r = {R_ROOT * 1e3:.1f} mm; {po:g}x{pi_:g} plug inside)",
           lambda c: L[c]["M_root"] * 1e3 / Za_root,
           static={"glide n=2.5": glide["M_spar_root_Nm"] * 1e3 / Za_root,
                   "hard landing 25 g": land["M_spar_root_Nm"] * 1e3 / Za_root},
           strength=s_lo, strength_label="flexural 250 MPa (low end of vendor TDS range)",
           life=cf_life(s_lo), mode="bending fatigue", material="pultruded CFRP", confidence="medium",
           source="easycomp_8x6, easycomp_tds_secondary, memory_cfrp", group="spars")
    ck.add(f"arm spar {ao:g}x{ai:g} CF", "bending at the spar-horn clamp edge (clamp, no hole: Kt 1.3)",
           lambda c: 1.3 * L[c]["M_horn_clamp"] * 1e3 / Za_horn,
           static={"hard landing 25 g": 1.3 * 0.7 * land["M_spar_root_Nm"] * 1e3 / Za_horn},
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
           mode="bending fatigue at a clamp edge", material="pultruded CFRP", confidence="medium",
           source="memory_peterson (clamp edge, judgement)", group="spars")
    ck.add(f"arm spar {ao:g}x{ai:g} CF", f"bending at the end of the inner plug (r = {pr:g} mm, Kt 1.3)",
           lambda c: 1.3 * np.abs(M_plug[c]) * 1e3 / Za,
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
           mode="bending fatigue at a bonded step", material="pultruded CFRP", confidence="medium",
           source="memory_peterson (step, judgement)", group="spars")
    ck.add(f"hand spar {ho:g}x{hi:g} CF", f"bending at the splice mouth (r = {R_SPLICE_HAND * 1e3:.1f} mm)",
           lambda c: L[c]["M_splice_hand"] * 1e3 / Zh_,
           static={"hard landing 25 g": land["M_splice_hand_Nm"] * 1e3 / Zh_},
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
           mode="bending fatigue", material="pultruded CFRP", confidence="medium",
           source="easycomp_8x6 (family), memory_cfrp", group="spars")
    ck.add(f"arm spar {ao:g}x{ai:g} CF", "torsion from the blade pitching moments",
           lambda c: L[c]["T_spar"] * 1e3 * (ao / 2) / tube_J(ao, ai), strength=50.0,
           strength_label="shear ~50 MPa (memory)", life=cf_life(50.0), mode="torsion fatigue",
           material="pultruded CFRP", confidence="low", source="memory_cfrp", group="spars")

    def crush(M, d, t, Ls):
        p = 6 * np.abs(M) * 1e3 / (d * Ls * Ls)
        return 0.35 * 6 * 0.318 * p * d * (d / 2 - t / 2) / t ** 2
    th_ = 0.5 * (ho - hi)
    SPL, FIT = P.SPLICE, P.SPAR_END_FIT

    def crush_row(part, where, key, d_, t_, Ls_):
        ck.add(part, f"hoop crushing at the {where} mouth ({Ls_:g} mm socket)",
               lambda c: crush(L[c][key], d_, t_, Ls_),
               static={"hard landing 25 g": crush(land[key + "_Nm"], d_, t_, Ls_)},
               strength=cfrp["hoop_strength"], strength_label="hoop (matrix) ~30 MPa (memory)",
               life=cf_life(cfrp["hoop_strength"]), mode="local crushing, lengthwise split",
               material="pultruded CFRP", confidence="low",
               source="memory_cfrp; ring with spread contact = 0.35 x line-load ring (judgement)", group="spars")
    PL = P.SPAR_PLUGS
    t_pl = lambda key, t0: t0 + 0.5 * (PL[key][0] - PL[key][1])          # noqa: E731  wall + bonded plug wall
    crush_row(f"hand spar {ho:g}x{hi:g} CF", "splice socket", "M_splice_hand", ho, t_pl("hand_root", th_),
              SPL["hand_socket"])
    ck.add(f"arm spar {ao:g}x{ai:g} CF", f"bending at the splice mouth (r = {R_SPLICE_ARM * 1e3:.1f} mm, Kt 1.3)",
           lambda c: 1.3 * L[c]["M_splice_arm"] * 1e3 / Za,
           static={"hard landing 25 g": 1.3 * land["M_splice_arm_Nm"] * 1e3 / Za},
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
           mode="bending fatigue at a bonded step", material="pultruded CFRP", confidence="medium",
           source="memory_peterson (step, judgement)", group="spars")
    crush_row(f"arm spar {ao:g}x{ai:g} CF", "splice socket", "M_splice_arm", ao, t_pl("arm_end", 0.5 * (ao - ai)),
              SPL["arm_socket"])
    ck.add(f"hand spar {ho:g}x{hi:g} CF", f"bending at the spar-end fitting mouth (r = {R_FIT * 1e3:.1f} mm)",
           lambda c: L[c]["M_fit"] * 1e3 / Zh_,
           static={"hard landing 25 g": land["M_fit_Nm"] * 1e3 / Zh_},
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
           mode="bending fatigue", material="pultruded CFRP", confidence="medium",
           source="easycomp_8x6 (family), memory_cfrp", group="spars")
    crush_row(f"hand spar {ho:g}x{hi:g} CF", "spar-end fitting", "M_fit", ho, t_pl("hand_end", th_),
              FIT["spar_socket"])
    for key, tube_, Z_ in (("arm_end", f"arm spar {ao:g}x{ai:g} CF", Za), ("hand_root", f"hand spar {ho:g}x{hi:g} CF", Zh_),
                           ("hand_end", f"hand spar {ho:g}x{hi:g} CF", Zh_)):
        r_pl = PL[key][3] * 1e-3
        M_pl = {c: spar_moment(cases[c], lumps, r_pl) for c in cases}
        ck.add(tube_, f"bending at the end of the {key.replace('_', ' ')} plug (r = {PL[key][3]:.0f} mm, Kt 1.3)",
               lambda c, M_pl=M_pl, Z_=Z_: 1.3 * np.abs(M_pl[c]) * 1e3 / Z_,
               strength=s_lo, strength_label="flexural 250 MPa (low)", life=cf_life(s_lo),
               mode="bending fatigue at a bonded step", material="pultruded CFRP", confidence="medium",
               source="memory_peterson (step, judgement)", group="spars")
    ck.add(f"hand spar {ho:g}x{hi:g} CF", "torsion outboard of the splice (blade pitching moments)",
           lambda c: L[c]["T_splice"] * 1e3 * (ho / 2) / tube_J(ho, hi), strength=50.0,
           strength_label="shear ~50 MPa (memory)", life=cf_life(50.0), mode="torsion fatigue",
           material="pultruded CFRP", confidence="low", source="memory_cfrp", group="spars")

    # ---------------- yoke (PA-CF, cheeks flat on the bed: x vertical) ----------------
    lev_t = G.LEVER_X[1] - G.LEVER_X[0]
    Zlev = 2 * ((2 * G.YOKE_CHEEK_R) ** 2 * lev_t / 6 if YM["fill"] else rect_Z_eff(18.0, lev_t, 4 * WALL, 4 * 0.16, 0.40))
    ck.add(yk, "clevis cheeks: lever bending at the beam (in-plane, Kt 1.5)",
           lambda c: 1.5 * L[c]["M_drive"] * (16 / 25) * 1e3 / Zlev,
           static={"stall/jam": 1.5 * jam * 16.0 / Zlev,
                   "hard landing 25 g": 1.5 * land["M_wing_Nm"] * (16 / 25) * 1e3 / Zlev},
           strength=YM["xy"], strength_label=YM["lab"], life=YM["life"](),
           mode="bending fatigue", material=YM["material"], confidence=YM["conf"], source=YM["src"], group="yoke",
           interlayer=False)
    # The RIGHT yoke's front cheek (x 52 .. 56, staggered) lies inside the incidence-servo
    # pocket's x range: the pocket (top z 14.25) notches the cheek's lower edge. Worst section
    # of the notched cheek, carrying half the lever moment (equal split, judgement), Kt 2.5
    # for the milled notch corner (r ~1 mm, judgement).
    u_n, dep_n, M_frac = right_cheek_notch()
    Zn = (2 * G.YOKE_CHEEK_R - dep_n) ** 2 * lev_t / 6
    ck.add(yk, f"right front cheek at the servo-pocket notch ({dep_n:.1f} mm deep, {u_n:.0f} mm from the "
           "lever pin; half the moment, Kt 2.5)",
           lambda c: 2.5 * 0.5 * L[c]["M_drive"] * M_frac * 1e3 / Zn,
           static={"stall/jam": 2.5 * 0.5 * jam * u_n / Zn,
                   "hard landing 25 g": 2.5 * 0.5 * land["M_wing_Nm"] * M_frac * 1e3 / Zn},
           strength=YM["xy"], strength_label=YM["lab"], life=YM["life"](),
           mode="bending fatigue at the notch", material=YM["material"], confidence=YM["conf"],
           source=YM["src"] + ", judgement (Kt, load split)", group="yoke", interlayer=False)
    dpin = P.LINK_PIN_D
    ck.add(yk, f"{dpin:g} mm lever-pin bearing in each cheek ({lev_t:g} mm, half the load)",
           lambda c: 0.5 * np.abs(L[c]["F_rod"]) / (dpin * lev_t), static={"stall/jam": 0.5 * jam / (dpin * lev_t)},
           strength=YM["bear"], strength_label=YM["blab"], life=None,
           mode="creep / fretting, pin works loose", material=YM["material"], confidence=YM["conf"],
           source=YM["src"] + ", judgement", group="yoke")
    ck.add(f"lever pin {dpin:g} mm steel", "double shear (clevis)", lambda c: tau2(L[c]["F_rod"], dpin),
           static={"stall/jam": float(tau2(jam, dpin))}, strength=0.577 * Sy, strength_label="shear yield 0.577 x 1200",
           life=lambda sa, sm: steel_fret(math.sqrt(3) * sa, math.sqrt(3) * sm), mode="shear fatigue, fretting",
           material="hardened steel", confidence="medium", source="memory_shigley", group="pins")
    Ro = G.YOKE_BEAM_OD
    Jy = tube_J(Ro, G.YOKE_BORE_D) if YM["fill"] else tube_J_eff(Ro, 8.0, 4 * WALL, 0.40)
    ck.add(yk, "beam torsion (sqrt(3) tau; across the layers if printed)",
           lambda c: math.sqrt(3) * L[c]["M_drive"] * 1e3 * (Ro / 2) / Jy,
           static={"stall/jam": math.sqrt(3) * jam * 25.0 * (Ro / 2) / Jy,
                   "hard landing 25 g": math.sqrt(3) * land["M_wing_Nm"] * 1e3 * (Ro / 2) / Jy},
           strength=YM["z"], strength_label=YM["zlab"], life=YM["life"](True),
           mode="shear fatigue", material=YM["material"], confidence=YM["conf"], source=YM["src"],
           group="yoke", interlayer=YM["inter"])
    Dh = G.SPAR_BEARING[0] + 2 * G.SPAR_HOUSING_WALL
    Zh = tube_Z(Dh, G.SPAR_BEARING[0]) if YM["fill"] else tube_Z_eff(Dh, G.SPAR_BEARING[0], 4 * WALL, 1.0)
    ck.add(yk, "spar housing bending where it meets the web (Kt 2)",
           lambda c: 2.0 * L[c]["M_housing"] * 1e3 / Zh,
           static={"hard landing 25 g": 2.0 * land["M_spar_root_Nm"] * 1e3 / Zh},
           strength=YM["xy"], strength_label=YM["lab"], life=YM["life"](), mode="bending fatigue",
           material=YM["material"], confidence=YM["conf"], source=YM["src"],
           note="3D junction: the hand calculation is a bound, not a prediction", group="yoke")
    # cage between the two spar bearings (round 2 of the fit check: bored for the spar horn's
    # ring and open at the bottom for its arm): a C-section carries the outer bearing's load
    # to the inner end of the housing
    Zc = cage_Z()
    arm_c = (G.SPAR_BRG_R[1] - (G.spar_cage_y()[0] - P.HINGE_Y)) * 1e-3
    ck.add(yk, f"spar-housing cage between the bearings (C-section, wall {Dh / 2 - G.SPAR_CAGE_BORE_R:.1f} mm, "
           f"open +/-{G.SPAR_CAGE_WINDOW_DEG:g} deg; Kt 2)",
           lambda c: 2.0 * np.abs(L[c]["R_mr128_out"]) * arm_c * 1e3 / Zc,
           static={"hard landing 25 g": 2.0 * land["M_spar_root_Nm"] / (R_BRG_OUT - R_BRG_IN) * arm_c * 1e3 / Zc},
           strength=YM["xy"], strength_label=YM["lab"], life=YM["life"](), mode="bending fatigue",
           material=YM["material"], confidence=YM["conf"], source=YM["src"] + ", judgement (Kt)",
           note="weakest direction of the open section (cage_Z)", group="yoke")
    sbw = G.SPAR_BEARING[1]
    hw_ = G.SPAR_HOUSING_WALL
    ck.add(yk, f"{P.SPAR_BRG} pocket ring, {hw_:g} mm wall, hoop (across the layers if printed; Kt 2)",
           lambda c: 2.0 * np.abs(L[c]["R_mr128_out"]) / (2 * hw_ * sbw),
           static={"hard landing 25 g": 2.0 * land["M_spar_root_Nm"] / (R_BRG_OUT - R_BRG_IN) / (2 * hw_ * sbw)},
           strength=YM["z"], strength_label=YM["zlab"], life=YM["life"](True),
           mode="ring cracking", material=YM["material"], confidence=YM["conf"], source=YM["src"], group="yoke",
           interlayer=YM["inter"])
    ck.add(f"{P.SPAR_BRG} spar-root bearings", "outer bearing radial load vs C0r",
           lambda c: np.abs(L[c]["R_mr128_out"]),
           static={"hard landing 25 g": land["M_spar_root_Nm"] / (R_BRG_OUT - R_BRG_IN)},
           strength=MAT.BEARINGS[P.SPAR_BRG][1], strength_label=f"C0r {MAT.BEARINGS[P.SPAR_BRG][1]:.0f} N (NSK)",
           life=None, mode="brinelling; false brinelling (pitch bearing barely turns)", material="bearing",
           confidence="high", source="nsk_catalogue", units="N", group="bearings")
    # flap-spring horn and cartridge (F1)
    hp = P.FLAP_PIN_D
    lug = 3.0
    ck.add(yk, f"spring-horn lugs: {hp:g} mm pin bearing, 2 x {lug:g} mm",
           lambda c: np.abs(L[c]["F_horn"]) / (2 * hp * lug),
           strength=YM["bear"], strength_label=YM["blab"], life=None, mode="creep / fretting, lug ovalises",
           material=YM["material"], confidence=YM["conf"], source=YM["src"] + ", judgement", group="yoke")
    ck.add(f"spring-horn pin {hp:g} mm steel", "double shear", lambda c: tau2(L[c]["F_horn"], hp),
           strength=0.577 * Sy, strength_label="shear yield",
           life=lambda sa, sm: steel_fret(math.sqrt(3) * sa, math.sqrt(3) * sm),
           mode="shear fatigue", material="hardened steel", confidence="medium", source="memory_shigley", group="pins")
    # push-pull cartridge (round 2 of the fit check): 7075 eye ends, steel tube and inner rod
    et = P.FLAP_EYE["t"]
    ck.add("flap-spring eye ends (Al 7075-T6)", f"{hp:g} mm pin bearing in the {et:g} mm eye",
           lambda c: np.abs(L[c]["F_horn"]) / (hp * et), strength=A7["bearing_allow"],
           strength_label="Al 7075-T6 bearing 0.6 Sy = 302 (judgement)", life=None,
           mode="eye ovalises / frets", material="aluminium 7075-T6, machined", confidence="medium",
           source=src_a7 + ", judgement", group="springs")
    ck.add("flap-spring tube rod in the left eye", "1 mm steel cross pin, double shear (bond ignored)",
           lambda c: tau2(L[c]["F_horn"], 1.0), strength=0.577 * Sy, strength_label="shear yield",
           life=lambda sa, sm: steel_fret(math.sqrt(3) * sa, math.sqrt(3) * sm),
           mode="shear fatigue", material="hardened steel", confidence="medium", source="memory_shigley",
           group="springs")
    A_m25 = 3.39                                                          # M2.5 tensile-stress area
    ck.add("flap-spring inner rod (2.5 mm steel, M2.5 end)", "thread root tension/compression, Kt 3 in fatigue",
           lambda c: np.abs(L[c]["F_horn"]) / A_m25, strength=Sy, strength_label="yield",
           life=lambda sa, sm: steel_free(3.0 * sa, sm), mode="fatigue at the thread root",
           material="hardened steel", confidence="medium", source="memory_shigley, judgement (Kt 3)",
           group="springs")
    ck.add("flap-spring right eye: M2.5 thread in 7075", "thread shear, 2.4 mm engagement",
           lambda c: np.abs(L[c]["F_horn"]) / (math.pi * 2.0 * 2.4 * 0.5), strength=0.577 * A7["Sy"],
           strength_label="Al 7075-T6 shear yield 0.577 Sy", life=lambda sa, sm: MAT.al7075_life(3.0 * sa, sm),
           mode="thread strips (fatigue)", material="aluminium 7075-T6, machined", confidence="medium",
           source=src_a7 + ", judgement (minor-diameter shear area, Kt 3)", group="springs")
    fs = P.FLAP_SPRING
    dw, Dc = fs["wire_d"], fs["coil_D"]
    Kw = flapspring.wahl(Dc / dw)
    tau_s = lambda F: Kw * 8 * np.abs(F) * Dc / (math.pi * dw ** 3)
    sut_w = MAT.music_wire_uts(dw)
    ck.add(f"flap spring (music wire {dw:g} mm, D {Dc:g}, {fs['n_active']:g} active)",
           "coil shear (Wahl) vs 0.45 Sut; fatigue Zimmerli/Goodman",
           lambda c: tau_s(L[c]["F_horn"]), strength=0.45 * sut_w,
           strength_label=f"Ssy 0.45 x {sut_w:.0f} MPa (A228 min)",
           life=lambda sa, sm: MAT.compression_spring_life(sa, sm, dw), mode="shear fatigue",
           material="music wire", confidence="medium", source="memory_shigley, astm_a228_excerpt", group="springs")
    for key, lab, stc in (("R_hinge_rear", "rear", {"stall/jam": 1.1 * jam}), ("R_hinge_front", "front", None)):
        ck.add(f"{P.YOKE_BRG} yoke bearings", f"{lab} bearing radial load vs C0r",
               lambda c, key=key: vnorm(L[c][key]), static=stc, strength=MAT.BEARINGS[P.YOKE_BRG][1],
               strength_label=f"C0r {MAT.BEARINGS[P.YOKE_BRG][1]:.0f} N (NSK)", life=None,
               mode="brinelling (oscillates +/-35 deg)", material="bearing", confidence="high",
               source="nsk_catalogue", units="N", group="bearings")

    # ---------------- conrod (PETG 100 %, printed flat) ----------------
    eyeD = yb[P.ROD_BRG][1]
    eyeB = yb[P.ROD_BRG][2]
    t_rod = P.GEARBOX_X["conrod"][1] - P.GEARBOX_X["conrod"][0]
    EYE_R = min(_conrod_eyes())         # the big end (9 mm) since the drive was staggered
    A_sh = 8.0 * t_rod
    CM = mat("conrod")
    cr = f"conrod ({CM['tag']})"
    ck.add(cr, f"shank axial stress (8 x {t_rod:g} mm)", lambda c: L[c]["F_rod"] / A_sh,
           static={"stall/jam": jam / A_sh, "hard landing 25 g": land["F_rod_N"] / A_sh,
                   "glide n=2.5": glide["F_rod_N"] / A_sh},
           strength=CM["xy"], strength_label=CM["lab"], life=CM["life"](), mode="axial fatigue",
           material=CM["material"], confidence=CM["conf"], source=CM["src"], group="conrod")
    net = (2 * EYE_R - eyeD) * t_rod
    ck.add(cr, f"eye net section in tension (lug Kt 3; {2 * EYE_R:g} mm eye, {eyeD:g} mm bore)",
           lambda c: 3.0 * np.maximum(-L[c]["F_rod"], 0) / net, static={"stall/jam": 3.0 * jam / net},
           strength=CM["xy"], strength_label=CM["lab"], life=CM["life"](), mode="lug fatigue",
           material=CM["material"], confidence=CM["conf"], source=CM["src"], group="conrod")
    I_thin = 8 * t_rod ** 3 / 12
    E_rod = A7["E_GPa"] if CM["fill"] else MAT.PA_CF["E_GPa"][0]
    Pe = math.pi ** 2 * E_rod * 1e3 * I_thin / P.CONROD_B ** 2
    ck.add(cr, f"Euler buckling, thin direction, E {E_rod:g} GPa",
           lambda c: np.maximum(L[c]["F_rod"], 0), static={"stall/jam": jam}, strength=Pe,
           strength_label=f"P_E = {Pe:.0f} N", life=None, mode="buckling", material=CM["material"],
           confidence=CM["conf"], source=CM["src"], units="N", group="conrod")
    ck.add(f"{P.ROD_BRG} conrod-eye bearings", "radial load vs C0r", lambda c: np.abs(L[c]["F_rod"]),
           static={"stall/jam": jam}, strength=MAT.BEARINGS[P.ROD_BRG][1],
           strength_label=f"C0r {MAT.BEARINGS[P.ROD_BRG][1]:.0f} N (NSK)", life=None,
           mode="brinelling (oscillating)", material="bearing", confidence="high",
           source="nsk_catalogue", units="N", group="bearings")
    ck.add(cr, f"{P.ROD_BRG} seat pressure in the eye ({eyeD:g} x {eyeB:g} mm)",
           lambda c: np.abs(L[c]["F_rod"]) / (eyeD * eyeB), static={"stall/jam": jam / (eyeD * eyeB)},
           strength=CM["bear"], strength_label=CM["blab"], life=None,
           mode="seat loosens / frets (bonded)", material=CM["material"], confidence=CM["conf"],
           source=CM["src"] + ", judgement", group="conrod")

    # ---------------- crank pins (overhung), output gears, hub bearings ----------------
    # No crank cheek (fit check, DESIGN.md 8.2): each crank pin is pressed through its gear's
    # 14 mm boss and overhangs to its conrod: 3.5 mm (left, rod x 40 .. 45) and 10 mm (right,
    # rod staggered to x 46.5 .. 51.5) from the gear face to the rod's mid-plane. One row per
    # side wherever the overhang matters.
    so = P.CRANK_PIN_SLEEVE[0] if P.CRANK_PIN_SLEEVE else dpin
    face2 = P.GEARBOX_X["stage2"][1] - P.GEARBOX_X["stage2"][0]
    OM = mat("gear_out")
    og = OM["tag"]
    C0o = MAT.BEARINGS[P.OUT_BRG][1]
    for sd, x_rod in (("L", X_ROD), ("R", X_ROD_R)):
        arm = CRANK_OVERHANG[sd] * 1e3                                       # mm
        side = "left" if sd == "L" else "right"
        ck.add(f"crank pin {dpin:g} mm steel", f"{side}: bending at the gear face (overhung {arm:g} mm)",
               lambda c, arm=arm: np.abs(L[c]["F_rod"]) * arm / Zpin(dpin),
               static={"stall/jam": jam * arm / Zpin(dpin)},
               strength=Sy, strength_label="yield 1200", life=steel_fret, reversed_=True,
               mode="bending fatigue (load turns with the crank), fretting at the boss face",
               material="hardened steel", confidence="medium", source="memory_shigley", group="pins")
        ck.add(f"output gear ({og})", f"{side}: crank-pin bearing in the full-face boss ({so:g} x {face2:g} mm, "
               f"pin bonded, overhung {arm:g} mm)",
               lambda c, arm=arm: socket_pressure(L[c]["F_pin_gear"], L[c]["F_pin_gear"] * arm * 1e-3,
                                                 so * 1e-3, face2 * 1e-3) * 1e-6,
               static={"stall/jam": socket_pressure(jam, jam * arm * 1e-3, so * 1e-3, face2 * 1e-3) * 1e-6},
               strength=OM["bear"] * (1.0 if OM["fill"] else PA_T), strength_label=OM["blab"], life=None,
               mode="boss creeps / frets, pin loosens", material=OM["material"], confidence=OM["conf"],
               source=OM["src"] + ", judgement", group="gears")
        kf, kr = pin_bearing_factors(x_rod, sd)
        nf = P.OUT_BRG_FRONT_N[sd]
        for key, lab, k_, nb in ((f"R_gear_brg_rear_{sd}", "rear", abs(kr), 1),
                                 (f"R_gear_brg_front_{sd}", "front" + (f" pair ({nf} x)" if nf > 1 else ""), abs(kf), nf)):
            ck.add(f"{P.OUT_BRG} output bearings", f"gear hub {sd}, {lab}: radial load vs C0r (pin overhung {arm:g} mm)",
                   lambda c, key=key: vnorm(L[c][key]),
                   static={"stall/jam": jam * k_},
                   strength=nb * C0o, strength_label=f"{nb} x C0r {C0o:.0f} N (NSK)" if nb > 1 else
                   f"C0r {C0o:.0f} N (NSK)", life=None, mode="brinelling",
                   material="bearing", confidence="high",
                   source="nsk_catalogue, CAD positions; jam: crank-pin force alone, lever rule"
                          + ("; the pair shares the support load equally (rigid axle, judgement)" if nb > 1 else ""),
                   units="N", group="bearings")
    r_out = P.Z_OUT * P.MOD2 / 2

    def lewis_hist(c, which):
        w = float(np.mean(cases[c]["w"]))
        if which == "s1":
            v = w * (P.Z_OUT / P.Z_PINION2) * P.Z_STAGE1 * P.MOD1 / 2e3
            return D.lewis(np.abs(L[c]["Ft1"]), P.MOD1, P.FACE1, P.Z_STAGE1, v)
        v = w * r_out / 1e3
        F = L[c]["Ft2"] if which == "s2" else L[c]["Ft_lr"]
        return D.lewis(np.abs(F), P.MOD2, P.FACE2, P.Z_OUT, v)
    T_lim = st["stall_jam"]["T_crank_Nm"]
    g_lim = D.gear_stresses(T_lim, 2 * math.pi * P.F_FLAP_CAP)
    lim_lab = "clutch slip / ESC limit"
    SG = MAT.STEEL_GEAR
    s1_steel = P.PART_MATERIAL["gear_stage1"] == "steel"
    s1_al = P.PART_MATERIAL["gear_stage1"] == "AL-7075"
    if s1_al:
        ck.add("stage-1 gear 96T m0.5 (Al 7075-T6)", "tooth-root bending (Lewis + Barth)",
               lambda c: lewis_hist(c, "s1"), static={lim_lab: g_lim["stage1_gear_MPa"]},
               strength=A7["Sy"], strength_label="Al 7075-T6 yield 503 (memory)",
               life=lambda sa, sm: MAT.al7075_life(sa / 2, sa / 2), peak_only=True, cpb=P.Z_OUT / P.Z_PINION2,
               mode="tooth fatigue (pulsating)", material="aluminium 7075-T6, hard anodised", confidence="medium",
               source=src_a7, group="gears")
    elif s1_steel:
        ck.add("stage-1 gear 96T m0.5 (steel)", "tooth-root bending (Lewis + Barth)",
               lambda c: lewis_hist(c, "s1"), static={lim_lab: g_lim["stage1_gear_MPa"]},
               strength=SG["St"], strength_label=f"AGMA St {SG['St']:.0f} MPa at 1e7, ~300 HB (memory)",
               life=lambda sa, sm: MAT.steel_gear_life(sa), peak_only=True, cpb=P.Z_OUT / P.Z_PINION2,
               mode="tooth fatigue", material="through-hardened alloy steel", confidence="medium",
               source="memory_agma", group="gears")
    else:
        ck.add("stage-1 gear 96T m0.5 (POM)", "tooth-root bending (Lewis + Barth), 60 degC next to the motor",
               lambda c: lewis_hist(c, "s1"), static={lim_lab: g_lim["stage1_gear_MPa"]},
               strength=MAT.POM["uts"] * 0.75, strength_label="POM ~65 MPa x 0.75 (60 degC)",
               life=lambda sa, sm: MAT.pom_gear_life(sa, 0.75), peak_only=True, cpb=P.Z_OUT / P.Z_PINION2,
               mode="tooth fatigue", material="moulded POM", confidence="low", source="memory_polymer_gears",
               group="gears")
    if OM["fill"]:
        ck.add(f"output gear L 42T m1 ({og})", "tooth-root bending, both flanks (idler-like, reversed)",
               lambda c: lewis_hist(c, "s2"), static={lim_lab: g_lim["stage2_output_MPa"]},
               strength=A7["Sy"], strength_label=OM["lab"], life=a7_life(), reversed_=True,
               mode="tooth fatigue (reversed)", material=OM["material"] + ", hard anodised", confidence="medium",
               source=src_a7, note="each output-gear tooth meshes at the same crank angle every beat", group="gears")
        ck.add(f"output gear R 42T m1 ({og})", "tooth-root bending at the L-R mesh",
               lambda c: lewis_hist(c, "lr"), static={lim_lab: g_lim["output_LR_mesh_MPa"]},
               strength=A7["Sy"], strength_label=OM["lab"], life=a7_life(), peak_only=True,
               mode="tooth fatigue", material=OM["material"] + ", hard anodised", confidence="medium",
               source=src_a7, group="gears")
    else:
        ck.add("output gear L 42T m1 (PA-CF)", "tooth-root bending, both flanks (idler-like), teeth in the layers",
               lambda c: lewis_hist(c, "s2"), static={lim_lab: g_lim["stage2_output_MPa"]},
               strength=pa_xy * PA_T, strength_label="PA-CF in-plane 60 x 0.9",
               life=pa_life(k=PA_T), reversed_=True, mode="tooth fatigue (reversed)", material="printed PA-CF 100 %",
               confidence="low", source=src_pacf, note="each output-gear tooth meshes at the same crank angle every beat",
               group="gears")
        ck.add("output gear R 42T m1 (PA-CF)", "tooth-root bending at the L-R mesh",
               lambda c: lewis_hist(c, "lr"), static={lim_lab: g_lim["output_LR_mesh_MPa"]},
               strength=pa_xy * PA_T, strength_label="PA-CF in-plane 60 x 0.9", life=pa_life(k=PA_T), peak_only=True,
               mode="tooth fatigue", material="printed PA-CF 100 %", confidence="low", source=src_pacf, group="gears")
    zfac = lambda E1, n1, E2, n2: 1 / math.sqrt(math.pi * ((1 - n1 ** 2) / E1 + (1 - n2 ** 2) / E2))
    ZE = (zfac(206e3, 0.3, 206e3, 0.3) if s1_steel else zfac(206e3, 0.3, A7["E_GPa"] * 1e3, 0.33) if s1_al else
          zfac(206e3, 0.3, MAT.POM["E_GPa"] * 1e3, MAT.POM["nu"]))

    def hertz(Ft, b, d1, u, ze=None):
        return (ZE if ze is None else ze) * 2.49 * np.sqrt(np.abs(Ft) / (b * d1) * (u + 1) / u)
    if s1_al:
        ck.add("stage-1 gear 96T m0.5 (Al 7075-T6)", "flank contact (Hertz, steel pinion on anodised 7075)",
               lambda c: hertz(L[c]["Ft1"], P.FACE1, P.Z_MOTOR * P.MOD1, P.Z_STAGE1 / P.Z_MOTOR),
               static={lim_lab: hertz(g_lim["stage1_Ft_N"], P.FACE1, P.Z_MOTOR * P.MOD1, 8.0)},
               strength=A7["Sy"], strength_label="Al 7075-T6 yield 503 as a contact limit (judgement)", life=None,
               mode="pitting / anodise wear", material="aluminium 7075-T6, hard anodised", confidence="low",
               source=src_a7 + "; contact limit judgement", group="gears")
    elif s1_steel:
        ck.add("stage-1 gear 96T m0.5 (steel)", "flank contact (Hertz, steel pinion on steel)",
               lambda c: hertz(L[c]["Ft1"], P.FACE1, P.Z_MOTOR * P.MOD1, P.Z_STAGE1 / P.Z_MOTOR),
               static={lim_lab: hertz(g_lim["stage1_Ft_N"], P.FACE1, P.Z_MOTOR * P.MOD1, 8.0)},
               strength=SG["Sc"], strength_label=f"AGMA Sc {SG['Sc']:.0f} MPa at 1e7, ~300 HB (memory)", life=None,
               mode="pitting", material="through-hardened alloy steel", confidence="medium",
               source="memory_agma", group="gears")
    else:
        ck.add("stage-1 gear 96T m0.5 (POM)", "flank contact (Hertz, steel pinion on POM)",
               lambda c: hertz(L[c]["Ft1"], P.FACE1, P.Z_MOTOR * P.MOD1, P.Z_STAGE1 / P.Z_MOTOR),
               static={lim_lab: hertz(g_lim["stage1_Ft_N"], P.FACE1, P.Z_MOTOR * P.MOD1, 8.0)},
               strength=MAT.POM["contact_allow"][0], strength_label="POM contact ~40 MPa (memory)", life=None,
               mode="flank wear / pitting", material="moulded POM", confidence="low",
               source="memory_polymer_gears, memory_shigley", group="gears")
    if OM["fill"]:
        ze_sa = zfac(206e3, 0.3, A7["E_GPa"] * 1e3, 0.33)
        ze_aa = zfac(A7["E_GPa"] * 1e3, 0.33, A7["E_GPa"] * 1e3, 0.33)
        d2 = P.Z_PINION2 * P.MOD2
        ck.add(f"output gear L 42T m1 ({og})", "flank contact with the steel stage-2 pinion (Hertz)",
               lambda c: hertz(L[c]["Ft2"], P.FACE2, d2, P.Z_OUT / P.Z_PINION2, ze_sa),
               static={lim_lab: hertz(T_lim / P.GEAR_EFF_STAGE / r_out * 1e3, P.FACE2, d2,
                                      P.Z_OUT / P.Z_PINION2, ze_sa)},
               strength=A7["Sy"], strength_label="Al 7075-T6 yield 503 as a contact limit (judgement; "
                                                 "no contact-fatigue data found for anodised 7075)",
               life=None, mode="pitting / anodise wear", material=OM["material"] + ", hard anodised",
               confidence="low", source=src_a7 + "; contact limit judgement", group="gears")
        ck.add(f"output gear R 42T m1 ({og})", "flank contact at the L-R mesh (Hertz, Al on Al, 1:1)",
               lambda c: hertz(L[c]["Ft_lr"], P.FACE2, P.Z_OUT * P.MOD2, 1.0, ze_aa),
               strength=A7["Sy"], strength_label="Al 7075-T6 yield 503 as a contact limit (judgement)",
               life=None, mode="pitting / galling (anodised, greased)", material=OM["material"] + ", hard anodised",
               confidence="low", source=src_a7 + "; contact limit judgement", group="gears")
    T_slip = P.CLUTCH["slip_torque_crank_Nm"]
    ck.add("stage-1 slip clutch", "must NOT slip in flight: crank torque vs slip torque",
           lambda c: np.abs(L[c]["T_both"]), strength=T_slip,
           strength_label=f"slip {T_slip:g} N m at the crank (bench-set)",
           life=None, mode="clutch slips in a gust (loss of flap rate)", material="fibre washers", confidence="low",
           source="design; mu 0.25 estimate, set on the bench (BUILD.md B13)", units="N m", group="gears",
           target_override=P.CLUTCH_MARGIN)
    tau_sh = lambda T: 1.7 * 16 * np.abs(T) * 1e3 / (math.pi * 125)
    ck.add("intermediate shaft 5 mm DD steel", "torsion at the flats (Kt 1.7)", lambda c: tau_sh(L[c]["T_inter"]),
           static={lim_lab: tau_sh(g_lim["inter_shaft_torque_Nm"])},
           strength=0.577 * Sy, strength_label="shear yield 0.577 x 1200",
           life=lambda sa, sm: steel_free(math.sqrt(3) * sa, math.sqrt(3) * sm), mode="torsion fatigue",
           material="silver steel", confidence="medium", source="memory_shigley", group="pins")
    Z5s = Zpin(5.0)
    da = P.OUTPUT_AXLE_D
    Zax = tube_Z(da, P.OUTPUT_AXLE_ID)
    tf = P.GEARBOX_X["front_plate"][1] - P.GEARBOX_X["front_plate"][0]
    tr = P.GEARBOX_X["rear_plate"][1] - P.GEARBOX_X["rear_plate"][0]
    xF = 0.5 * sum(X_PLATE_FRONT)
    xR = 0.5 * sum(X_PLATE_REAR)
    for sd, x_rod in (("L", X_ROD), ("R", X_ROD_R)):
        side = "left" if sd == "L" else "right"
        ax_x = P.OUTPUT_AXLE_X if sd == "L" else P.OUTPUT_AXLE_X_R
        ck.add(f"output axle {da:g} x {P.OUTPUT_AXLE_ID:g} mm steel (fixed, both plates)",
               f"{side}: bending at the front plate ({ax_x[1] - ax_x[0]:g} mm long; crank pin "
               f"{CRANK_OVERHANG[sd] * 1e3:g} mm past the gear face)",
               lambda c, sd=sd: vnorm(L[c][f"M_axle_thru_{sd}"]) * 1e3 / Zax,
               static={"stall/jam": jam * (x_rod - xF) * 1e3 / Zax},
               strength=Sy, strength_label="yield 1200", life=steel_fret, reversed_=True,
               mode="bending fatigue (load direction turns with the crank)", material="silver steel",
               confidence="medium", source="memory_shigley", group="pins")
        if sd == "L":
            fl = P.OUTPUT_AXLE_FLAT_L
            Zd = d_section_Z(0.5 * da, fl["c"])
            xf1 = fl["x"][1] * 1e-3                       # m, like X_PLATE_*
            fr = (xf1 - xR) / (xF - xR)                   # moment at the flat's front end / at the front plate
            ck.add(f"output axle {da:g} x {P.OUTPUT_AXLE_ID:g} mm steel (fixed, both plates)",
                   f"left: bending at the flat by the stage-1 gear (solid, flat {fl['c']:g} mm from the axis, "
                   f"Z {Zd:.1f} mm^3; {fr:.2f} x the front-plate moment; Kt 2)",
                   lambda c, fr=fr, Zd=Zd: 2.0 * fr * vnorm(L[c]["M_axle_thru_L"]) * 1e3 / Zd,
                   static={"stall/jam": 2.0 * fr * jam * (X_ROD - xF) * 1e3 / Zd},
                   strength=Sy, strength_label="yield 1200", life=steel_free, reversed_=True,
                   mode="bending fatigue at the flat (load direction turns with the crank)",
                   material="silver steel", confidence="medium", source="memory_shigley", group="pins")
        ck.add(f"gearbox front plate (CF {tf:g} mm)", f"{side}: output-axle bore bearing",
               lambda c, sd=sd: vnorm(L[c][f"R_plate_front_thru_{sd}"]) / (da * tf),
               strength=MAT.CF_PLATE["bearing"], strength_label="CF plate bearing ~300 MPa (memory)", life=None,
               mode="bore elongation", material="woven CF plate", confidence="low", source="memory_sheet",
               group="plates")
        ck.add(f"gearbox rear plate (G10 {tr:g} mm)", f"{side}: output-axle bore bearing",
               lambda c, sd=sd: vnorm(L[c][f"R_plate_rear_thru_{sd}"]) / (da * tr),
               strength=MAT.G10["bearing"], strength_label="G10 bearing ~200 MPa (memory)", life=None,
               mode="bore elongation", material="G10", confidence="low", source="memory_sheet", group="plates")

    # ---------------- hinge stubs ----------------
    Rr = lambda c: project_peak(L[c]["R_hinge_rear"])
    Rf = lambda c: project_peak(L[c]["R_hinge_front"])
    a_r = G.YOKE_BRG_X[0] - G.REAR_STUB_BOSS_X[1]
    a_f = G.FRONT_FRAME_X[0] - G.YOKE_BRG_X[1]
    for nm, R_, arm_, Ls_ in (("rear", Rr, a_r, G.REAR_STUB_BOSS_X[1] - P.GEARBOX_X["front_plate"][0]),
                              ("front", Rf, a_f, G.FRONT_STUB_BOSS_X[1] - G.FRONT_FRAME_X[0])):
        st_ = {"stall/jam": 1.1 * jam * arm_ / Z5s} if nm == "rear" else None
        ck.add(f"{nm} hinge stub 5 mm steel", f"bending at the boss face ({arm_:.1f} mm arm)",
               lambda c, R_=R_, arm_=arm_: R_(c) * arm_ / Z5s, static=st_,
               strength=Sy, strength_label="yield 1200", life=steel_fret, mode="bending fatigue",
               material="silver steel", confidence="medium", source="memory_shigley", group="pins")
        ck.add(f"stub boss {nm} (Al 6061-T6) + plate", f"stub socket pressure ({Ls_:.1f} mm of boss + plate)",
               lambda c, R_=R_, arm_=arm_, Ls_=Ls_: socket_pressure(R_(c), R_(c) * arm_ * 1e-3, 5e-3, Ls_ * 1e-3) * 1e-6,
               static=({"stall/jam": socket_pressure(1.1 * jam, 1.1 * jam * arm_ * 1e-3, 5e-3, Ls_ * 1e-3) * 1e-6}
                       if nm == "rear" else None),
               strength=MAT.AL6061["Sy"], strength_label="Al 6061-T6 yield 276 (bearing, conservative)", life=None,
               mode="stub loosens, bore yields", material="aluminium 6061-T6", confidence="low",
               source="memory_metals", group="plates")
    Zboss = tube_Z(12.0, 5.0)
    lr = G.YOKE_BRG_X[0] - P.GEARBOX_X["front_plate"][1]
    ck.add("stub boss rear (Al 6061-T6)", "boss root bending at the flange (bound: steel stub ignored, Kt 1.5)",
           lambda c: 1.5 * Rr(c) * lr / Zboss, static={"stall/jam": 1.5 * 1.1 * jam * lr / Zboss},
           strength=MAT.AL6061["Sy"], strength_label="Al 6061-T6 yield 276",
           life=MAT.al_life, mode="fatigue crack at the flange fillet",
           material="aluminium 6061-T6", confidence="low", source="memory_metals", group="plates")

    # ---------------- spar splice (7075) and spar-end fitting (PA-CF) ----------------
    wt = WM["tag"]
    Zsh = tube_Z(ho + 2 * (SPL["hand_wall"] + SPL["bond"]), ho + 2 * SPL["bond"])
    Zsa = tube_Z(ao + 2 * (SPL["arm_wall"] + SPL["bond"]), ao + 2 * SPL["bond"])
    for side, Zs_ in (("hand", Zsh), ("arm", Zsa)):
        ck.add(f"spar splice ({wt})", f"{side} socket bending at its root by the vertex (Kt 2.5)",
               lambda c, Zs_=Zs_: 2.5 * L[c]["M_splice"] * 1e3 / Zs_,
               static={"hard landing 25 g": 2.5 * land["M_splice_Nm"] * 1e3 / Zs_},
               strength=WM["xy"], strength_label=WM["lab"], life=WM["life"](), mode="bending fatigue",
               material=WM["material"], confidence=WM["conf"], source=WM["src"], group="splice")
    tau_ep = MAT.EPOXY_LAP_SHEAR["tau_allow"]
    for tube, d_, Ls_, key in (("hand", ho, SPL["hand_socket"], "M_splice_hand"),
                               ("arm", ao, SPL["arm_socket"], "M_splice_arm")):
        # bond: torsion (uniform) + the bending couple as a linear bearing pressure, half of it
        # taken as bond shear (judgement), on the full bonded area
        ck.add(f"spar splice bond ({tube} socket, epoxy)",
               f"shear: torsion + bending couple over {Ls_:g} mm (judgement)",
               lambda c, d_=d_, Ls_=Ls_, key=key: (2 * np.abs(L[c]["T_splice"]) * 1e3 / (math.pi * d_ ** 2 * Ls_)
                                                 + 0.5 * socket_pressure(L[c]["V_splice"], L[c][key], d_ * 1e-3,
                                                                         Ls_ * 1e-3) * 1e-6),
               static={"hard landing 25 g": 0.5 * 6 * abs(land[key + "_Nm"]) * 1e3 / (d_ * Ls_ ** 2)},
               strength=tau_ep, strength_label="epoxy lap shear 10 MPa (memory, low end)",
               life=cf_life(tau_ep), mode="bond fatigue / peel at the socket mouth", material="structural epoxy",
               confidence="low", source="memory_misc (epoxy lap shear); load split judgement", group="splice")
    ro_f = ho / 2 + 0.1 + FIT["wall"]
    Zfit = tube_Z(2 * ro_f, ho + 0.2)
    ft = FM["tag"]
    ck.add(f"spar-end fitting ({ft})", "spar sleeve bending at its mouth (Kt 2.5)",
           lambda c: 2.5 * L[c]["M_fit"] * 1e3 / Zfit,
           static={"hard landing 25 g": 2.5 * land["M_fit_Nm"] * 1e3 / Zfit},
           strength=FM["xy"], strength_label=FM["lab"], life=FM["life"](),
           mode="bending fatigue", material=FM["material"], confidence=FM["conf"], source=FM["src"], group="fitting")
    ck.add("spar-end fitting bond (spar, epoxy)", f"shear: torsion + bending couple over {FIT['spar_socket']:g} mm (judgement)",
           lambda c: (2 * np.abs(L[c]["T_fit"]) * 1e3 / (math.pi * ho ** 2 * FIT["spar_socket"])
                      + 0.5 * socket_pressure(L[c]["V_fit"], L[c]["M_fit"], ho * 1e-3, FIT["spar_socket"] * 1e-3) * 1e-6),
           strength=tau_ep, strength_label="epoxy lap shear 10 MPa (memory, low end)", life=cf_life(tau_ep),
           mode="bond fatigue / peel at the socket mouth", material="structural epoxy", confidence="low",
           source="memory_misc (epoxy lap shear); load split judgement", group="fitting")

    # ---------------- blades (one per WING_FEATHERS row) ----------------
    springs = twist_springs()
    for k, b in enumerate(G.blades()):
        qd = b["quill_d"]
        pts = G.blade_outline(b)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        ux, uy = b["dir"]
        sx, sy = b["spar_pt"]
        Zq = Zpin(qd)
        strength_q = MAT.CF_ROD_1MM["flex_strength"][1]
        if b["socket"]:
            mouth = FIT["quill_socket"]
            sk = L["cruise"]["_sock"][k]
            ck.add(f"blade quill {k + 1} ({qd:g} mm CF rod, {b['length']:.0f} mm blade, socketed)",
                   f"root bending at the socket mouth (vane load at {sk['d_air'] * 1e3:.0f} mm; air + inertia, Kt 1.3)",
                   lambda c, k=k, Zq=Zq: 1.3 * np.abs(L[c]["_sock"][k]["M"]) * 1e3 / Zq,
                   static={"hard landing 25 g": 1.3 * A_HARD_LANDING * GRAV * sk["m_blade"] * sk["d_air"] * 1e3 / Zq},
                   strength=strength_q, strength_label="~1500 MPa flexural (memory)",
                   life=cf_life(strength_q), mode="bending fatigue at a stiff socket", material="pultruded CF rod",
                   confidence="low", source="memory_cfrp; film shares no load (conservative); Kt judgement",
                   group="quills")
            ck.add(f"quill socket {k + 1} (spar-end fitting, epoxy bond)",
                   f"bond shear of the {qd:g} mm quill in its {mouth:g} mm socket (half the bearing pressure, judgement)",
                   lambda c, k=k, qd=qd, mouth=mouth: 0.5 * socket_pressure(L[c]["_sock"][k]["V"], L[c]["_sock"][k]["M"],
                                                                            qd * 1e-3, mouth * 1e-3) * 1e-6,
                   strength=tau_ep, strength_label="epoxy lap shear 10 MPa (memory, low end)",
                   life=cf_life(tau_ep), mode="bond fatigue, quill works loose", material="structural epoxy",
                   confidence="low", source="memory_misc (epoxy lap shear); load split judgement", group="fitting")
            ck.add(f"quill socket {k + 1} (spar-end fitting, {FM['tag']})",
                   f"boss wall bending at the mouth ({FIT['quill_wall']:g} mm wall, Kt 2.5)",
                   lambda c, k=k, qd=qd: 2.5 * np.abs(L[c]["_sock"][k]["M"]) * 1e3
                   / tube_Z(qd + 0.1 + 2 * FIT["quill_wall"], qd + 0.1),
                   strength=FM["xy"], strength_label=FM["lab"], life=FM["life"](),
                   mode="bending fatigue", material=FM["material"], confidence=FM["conf"], source=FM["src"],
                   group="fitting")
            continue
        d_c = max((cx - sx) * ux + (cy - sy) * uy - G.CLIP_TAIL, 0.0) * 1e-3   # m, clip exit -> vane centroid
        ck.add(f"blade quill {k + 1} ({qd:g} mm CF rod, {b['length']:.0f} mm blade)",
               f"root bending where it leaves the clip (vane load at {d_c * 1e3:.0f} mm)",
               lambda c, k=k, d_c=d_c, Zq=Zq: np.abs(L[c]["Fn"][k]) * d_c * 1e3 / Zq,
               strength=strength_q, strength_label="~1500 MPa flexural (memory)",
               life=cf_life(strength_q), mode="bending fatigue", material="pultruded CF rod", confidence="low",
               source="memory_cfrp; film shares no load (conservative)", group="quills")
        ring = CLIP_RING if not b["hand"] else 0.0041
        from ..cad.parts._clip import TAIL_T, TAIL_W
        Zclip = 0.9 * TAIL_W * TAIL_T ** 2 / 6
        ck.add(f"blade clip {k + 1} (PA-CF)", f"tail bending at the ring (Kt 2; {TAIL_W:g} x {TAIL_T:g} mm)",
               lambda c, k=k, ring=ring: 2.0 * (L[c]["Mp"][k] + ring * L[c]["Fn"][k]) * 1e3 / Zclip,
               strength=pa_xy, strength_label="PA-CF in-plane 60 (low)", life=pa_life(), mode="bending fatigue",
               material="PA-CF 100 %", confidence="low", source=src_pacf, group="clips")
        d = springs[k]["wire_d_mm"]
        cap = springs[k].get("stress_at_stop_MPa", math.inf)
        ck.add(f"twist spring {k + 1} (music wire {d} mm)", "coil bending stress (Kb 1.1), capped by the twist stop",
               lambda c, k=k, d=d, cap=cap: np.minimum(1.1 * 32 * np.abs(L[c]["Mp"][k]) * 1e3 / (math.pi * d ** 3), cap),
               strength=0.75 * MAT.music_wire_uts(d), strength_label="0.75 x A228 min UTS",
               life=lambda sa, sm, d=d: MAT.spring_life(sa, sm, d), mode="bending fatigue", material="music wire",
               confidence="medium", source="astm_a228_excerpt, memory_shigley (Zimmerli)", group="springs")

    # ---------------- incidence servo path ----------------
    ck.add("incidence servo", f"torque through the 3:1 link vs {P.SERVO_RATED_KGCM:g} kg cm",
           lambda c: np.abs(L[c]["T_spar"]) / 3.0, static={"glide n=2.5": abs(glide["T_spar_Nm"]) / 3},
           strength=SERVO_RATED_NM, strength_label=f"{SERVO_RATED_NM:.3f} N m ({P.SERVO_RATED_KGCM:g} kg cm class)", life=None,
           mode="servo gear wear under a once-per-beat load", material="servo", confidence="low",
           source="design (DESIGN.md 13.2)", units="N m", group="servos")
    ck.add("spar horn (PA-CF)", "horn arm bending (in the layers: printed standing)",
           lambda c: np.abs(L[c]["T_spar"]) * 1e3 / (9.5 * 7 ** 2 / 6), strength=pa_xy,
           strength_label="PA-CF in-plane 60", life=pa_life(), mode="bending fatigue",
           material="PA-CF 100 %", confidence="low", source=src_pacf, group="servos")

    # ---------------- tail ----------------
    q = 0.5 * RHO * V_CRUISE ** 2
    L_tail = q * P.TAIL_H_AREA * 1e-6 * P.FAN_MAX * 0.9 * 1.5
    F_blade = L_tail / P.TAIL_FEATHERS
    from ..cad.parts.tail_blade_root import ARM_W as TR_W, T as TR_T
    sig_tr = F_blade * 0.080 * 1e3 / (TR_W * TR_T ** 2 / 6)
    sig_trim = sig_tr * (0.3 * 1.0) / (0.9 * P.FAN_MAX * 1.5)
    ripple = 1 + 0.3 * np.sin(np.linspace(0, 2 * math.pi, 36))
    ck.add("tail blade root (PA-CF)", f"root arm bending ({TR_W:g} x {TR_T:g} mm); flap-rate ripple 30 % (assumption)",
           lambda c: sig_trim * ripple, static={"tail gust bound": sig_tr}, strength=pa_xy,
           strength_label="PA-CF in-plane 60 (low)", life=pa_life(),
           mode="creep + fatigue", material="PA-CF 100 %", confidence="low", source=src_pacf,
           note="tail load = q S_h x 1.4 x C_L 0.9 x 1.5 (assumption)", group="tail")
    arm_t = 0.4 * G.TAIL_LEN * 1e-3 - 0.040                      # blade centre of pressure beyond the root arm
    ck.add("tail quill (1 mm CF)", f"bending at the root arm ({G.TAIL_LEN:.0f} mm blades)",
           lambda c: sig_trim / sig_tr * F_blade * arm_t * 1e3 / Zpin(1.0) * ripple,
           static={"tail gust bound": F_blade * arm_t * 1e3 / Zpin(1.0)},
           strength=MAT.CF_ROD_1MM["flex_strength"][1], strength_label="~1500 MPa (memory)",
           life=cf_life(MAT.CF_ROD_1MM["flex_strength"][1]), mode="bending", material="CF rod", confidence="low",
           source="memory_cfrp", group="tail")
    ck.add("elevator servo", f"hinge moment ~1.7 kg cm (DESIGN est.) vs {P.SERVO_RATED_KGCM:g} kg cm",
           lambda c: np.array([0.167]), strength=SERVO_RATED_NM, strength_label=f"{SERVO_RATED_NM:.3f} N m", life=None,
           mode="stall / gear wear", material="servo", confidence="low", source="design", units="N m", group="servos")
    F_fin = q * P.TAIL_V_AREA * 1e-6 * 0.9
    ck.add("fin pivot rod 2 mm CF", "bending at the carriage bushing (rudder 30 deg)",
           lambda c: np.array([F_fin * 0.06 * 1e3 / (math.pi * 8 / 32)]),
           strength=MAT.CF_ROD_1MM["flex_strength"][1], strength_label="~1500 MPa (memory)", life=None,
           mode="static; a ground strike is not assessable", material="CF rod", confidence="low",
           source="memory_cfrp", group="tail")

    # ---------------- body, landing, glide lock ----------------
    Zk = tube_Z(*G.KEEL_D)
    ck.add("keel tube 8x6 CF", "bending aft of the gearbox (bonded through the plates)",
           lambda c: np.array([0.0]),
           static={"hard landing 25 g": land["M_keel_Nm"] * 1e3 / Zk, "hand catch 10 g": catch["M_keel_Nm"] * 1e3 / Zk},
           strength=s_lo, strength_label="flexural 250 MPa (low)", life=None, mode="static overload",
           material="pultruded CFRP", confidence="medium", source="easycomp_tds_secondary", group="body")
    A_lock = math.pi * (P.LOCK_PIN_D / 2) ** 2
    ck.add(f"glide-lock pin {P.LOCK_PIN_D:g} mm steel", "shear",
           lambda c: np.array([0.0]),
           static={"glide n=2.5": glide["tau_lock_pin_MPa"], "hard landing 25 g": land["F_lock_pin_N"] / A_lock},
           strength=0.577 * Sy, strength_label="shear yield", life=None, mode="static",
           material="steel", confidence="medium", source="memory_shigley; geometry in the CAD", group="body")
    ck.add(f"output gear L ({og})", f"glide-lock pin bearing in the gear ({P.LOCK_ENGAGE:g} mm engagement)",
           lambda c: np.array([0.0]),
           static={"glide n=2.5": glide["p_lock_pin_in_POM_MPa"],
                   "hard landing 25 g": land["F_lock_pin_N"] / (P.LOCK_PIN_D * P.LOCK_ENGAGE)},
           strength=OM["bear"] if OM["fill"] else pa_xy,
           strength_label=OM["blab"] if OM["fill"] else "PA-CF static bearing ~ in-plane UTS 60 (judgement)",
           life=None, mode="static", material=OM["material"], confidence=OM["conf"], source=OM["src"], group="body")
    return ck.rows


# =====================================================================================
# 9. natural frequencies
# =====================================================================================
E_CF = (28e9, 70e9, 120e9)          # tube modulus range, Pa (materials.CFRP_TUBE)


def beam_fe(lumps, arm=None, hand=None, E=70e9, n=60, r0=R_ROOT, loads=None, mass_scale=None):
    """Euler-Bernoulli FE of the spar from the outer root bearing (clamped) to the spar
    end (SPAR_END_R): arm tube to the splice, hand tube beyond (splice taken as rigid),
    the tube mass distributed (from the spar lumps), every other lump attached at its
    spar station; the quill-carried blades (stations past the spar end) on the end node
    (their own quill modes: blade_modes).
    Returns (frequencies Hz [first 3], tip deflection under `loads` (N per lump
    station list) or None)."""
    arm = arm or P.ARM_SPAR
    hand = hand or P.HAND_SPAR
    r1 = P.SPAR_END_R * 1e-3
    x = np.linspace(r0, r1, n + 1)
    nd = 2 * (n + 1)
    K = np.zeros((nd, nd))
    M = np.zeros((nd, nd))
    rw = P.WRIST_R * 1e-3
    for e in range(n):
        L = x[e + 1] - x[e]
        xm = 0.5 * (x[e] + x[e + 1])
        od, idd = arm if xm < rw else hand
        I = math.pi * ((od * 1e-3) ** 4 - (idd * 1e-3) ** 4) / 64
        k = E * I / L ** 3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                        [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += k
    for l in lumps:
        ra = l["attach_r"]
        if ra is None or ra < r0:
            continue
        j = int(np.argmin(np.abs(x - min(ra, r1))))
        M[2 * j, 2 * j] += l["m"]
    # lumped (diagonal) mass: condense the massless DOFs out exactly (static condensation),
    # then a symmetric eigenproblem M^-1/2 Kc M^-1/2 (numpy only)
    free = np.arange(2, nd)
    Kf = K[np.ix_(free, free)]
    mf = np.diag(M)[free]
    a_ = np.where(mf > 0)[0]
    o_ = np.where(mf <= 0)[0]
    Kc = Kf[np.ix_(a_, a_)] - Kf[np.ix_(a_, o_)] @ np.linalg.solve(Kf[np.ix_(o_, o_)], Kf[np.ix_(o_, a_)])
    mi = 1 / np.sqrt(mf[a_])
    w2 = np.linalg.eigvalsh(mi[:, None] * Kc * mi[None, :])
    f = np.sqrt(np.abs(np.sort(w2)[:3])) / (2 * math.pi)
    tip = None
    if loads is not None:
        F = np.zeros(nd)
        for r, val in loads:
            if r < r0:
                continue
            F[2 * int(np.argmin(np.abs(x - min(r, r1))))] += val
        u = np.linalg.solve(K[np.ix_(free, free)], F[free])
        tip = float(u[-2])
    return f, tip


def spar_static_loads(h, lumps, k):
    """Load list (station m, force N) of the wing at beat sample k (aero + inertia)."""
    out = []
    for j, s in enumerate(strips()):
        out.append((s["load_r"], float(h["Fn"][j][k] + h["F_am"][j][k])))
    for l in lumps:
        if l["attach_r"] is not None:
            out.append((l["attach_r"], float(-l["m"] * l["r"] * h["phidd"][k])))
    return out


def blade_modes(lumps):
    """Blade twist (spring + blade + air inertia, Theodorsen pitch about the spar)
    and quill bending (cantilever, rod + film; air added mass of the film strip)."""
    from .structures import twist_springs
    springs = twist_springs()
    out = []
    by = {l["name"]: l for l in lumps}
    for s, b in zip(strips(), G.blades()):
        i = b["index"]
        c = s["c"]
        m_film = by[f"PET film blade {i}"]["m"]
        m_q = by[f"CF rod quill {b['quill_d']:g} mm {i}"]["m"]
        Lq = b["quill_len"] * 1e-3
        # blade pitch inertia about the spar (12 % chord): film = plate over the chord, quill along it
        a_le, a_te = -P.SPAR_FRAC * c, (1 - P.SPAR_FRAC) * c
        I_film = m_film * (a_te ** 3 - a_le ** 3) / (3 * c)
        I_q = m_q * Lq ** 2 / 3
        bsemi = c / 2
        a = (P.SPAR_FRAC * c - c / 2) / bsemi                 # axis position in semi-chords from mid-chord
        I_air = math.pi * RHO * bsemi ** 4 * (1 / 8 + a * a) * s["dr"]
        EI = (E_CF[1] * 110 / 70) * math.pi * (b["quill_d"] * 1e-3) ** 4 / 64
        if b["socket"]:
            # no hinge: the vane twists by twisting its quill over the free length -> k = GJ / L;
            # the vane is symmetric about its quill: I = m w^2 / 12 (film) + air about mid-chord
            Lq = Lq - P.SPAR_END_FIT["quill_socket"] * 1e-3
            GJ = MAT.CF_ROD_SHEAR["G_GPa"][0] * 1e9 * math.pi * (b["quill_d"] * 1e-3) ** 4 / 32
            k = GJ / Lq
            w_v = b["film_width"] * 1e-3
            I_film = m_film * w_v ** 2 / 12
            I_q = 0.0
            I_air = math.pi * RHO * (w_v / 2) ** 4 / 8 * b["length"] * 1e-3
        else:
            k = springs[i]["k_Nmm_rad"] * 1e-3
        f_tw_vac = math.sqrt(k / (I_film + I_q)) / (2 * math.pi)
        f_tw_air = math.sqrt(k / (I_film + I_q + I_air)) / (2 * math.pi)
        # quill bending: rod + its share of film (half the blade film per quill length), air mass of the strip
        mlin = (m_q + 0.5 * m_film) / Lq
        mlin_air = mlin + RHO * math.pi * (s["dr"] / 2) ** 2 / 4 * 0.5    # crude: half a strip-width plate
        f_q = 1.875 ** 2 / (2 * math.pi) * math.sqrt(EI / (mlin * Lq ** 4))
        f_q_air = 1.875 ** 2 / (2 * math.pi) * math.sqrt(EI / (mlin_air * Lq ** 4))
        out.append(dict(blade=i + 1, mount=b["mount"], k_Nm_rad=k, I_blade=I_film + I_q, I_air=I_air,
                        f_twist_vac_Hz=f_tw_vac,
                        f_twist_air_Hz=f_tw_air, quill_len_mm=Lq * 1e3, f_quill_Hz=f_q, f_quill_air_Hz=f_q_air))
    return out


def outer_twist(lumps, cases):
    """Passive twist of the quill-carried outer blades (no hinge, no spring) and how the
    servo's incidence reaches them. Per socketed blade, at the cruise and gust peaks of its
    air load F (at the film centroid, d from the socket mouth):
      bending: quill slope at the load theta_b = F d^2 / (2 EI); its component in the flight
               direction, theta_b cos(beta) (beta = quill angle from straight aft), pitches the
               vane nose-down (trailing part lifts) = feathering, like the clip blades' springs;
      torsion: the vane's centre of pressure sits ~1/4 of its flight-direction width
               (w sin beta) ahead of the quill -> torque F e, e = 0.25 w sin(beta), twist
               theta_t = F e d / GJ, nose-up (estimate: quarter-chord CP, judgement).
    Net passive nose-down twist vs the simulator's prescribed feathering gain x 20 deg.
    Incidence: the fitting is bonded to the spar, so a servo rotation i of the spar pitches
    every socketed blade by i cos(hand sweep) (rigid-body rotation); the spar windup between
    the servo and the fitting under the blades' pitching moments is reported."""
    E_q = E_CF[1] * 110 / 70
    Gq = MAT.CF_ROD_SHEAR["G_GPa"][0] * 1e9
    out = []
    for k, b in enumerate(G.blades()):
        if not b["socket"]:
            continue
        qd = b["quill_d"] * 1e-3
        EI = E_q * math.pi * qd ** 4 / 64
        GJ = Gq * math.pi * qd ** 4 / 32
        beta = math.radians(b["angle"])
        sk = {c: socket_blade_loads(h, lumps)[k] for c, h in cases.items()}
        d_air = sk["cruise"]["d_air"]
        e = 0.25 * b["film_width"] * 1e-3 * math.sin(beta)
        row = dict(blade=k + 1, quill_d_mm=b["quill_d"], angle_from_aft_deg=b["angle"], load_arm_mm=d_air * 1e3,
                   free_length_mm=b["quill_len"] - P.SPAR_END_FIT["quill_socket"],
                   prescribed_feather_deg=b["gain"] * P.FEATHER_AMP_DEG)
        for c in ("cruise", "gust_pullup"):
            F = float(np.max(np.abs(cases[c]["Fn"][k] + cases[c]["F_am"][k])))
            th_b = F * d_air ** 2 / (2 * EI)
            th_t = F * e * d_air / GJ
            defl = F * d_air ** 3 / (3 * EI)
            row[c] = dict(F_peak_N=F, defl_at_load_mm=defl * 1e3, bend_slope_deg=math.degrees(th_b),
                          feather_from_bending_deg=math.degrees(th_b * math.cos(beta)),
                          nose_up_from_torsion_deg=math.degrees(th_t),
                          net_feather_deg=math.degrees(th_b * math.cos(beta) - th_t))
        row["net_vs_prescribed_cruise"] = row["cruise"]["net_feather_deg"] / max(row["prescribed_feather_deg"], 1e-9)
        out.append(row)
    ao, ai = P.ARM_SPAR
    ho, hi = P.HAND_SPAR
    G_tube = MAT.CF_ROD_SHEAR["G_GPa"][0] * 1e9
    L_arm, L_hand = (P.WRIST_R - R_HORN_CLAMP * 1e3) * 1e-3, (P.SPAR_END_R - P.WRIST_R) * 1e-3
    Ja, Jh = tube_J(ao, ai) * 1e-12, tube_J(ho, hi) * 1e-12
    wind = {}
    for c, h in cases.items():
        T_in = float(np.max(np.abs(spar_torsion(h, R_HORN_CLAMP))))
        T_out = float(np.max(np.abs(spar_torsion(h, R_SPLICE))))
        wind[c] = dict(T_spar_Nm=T_in, T_outboard_of_splice_Nm=T_out,
                       windup_at_fitting_deg=math.degrees(T_in * L_arm / (G_tube * Ja) + T_out * L_hand / (G_tube * Jh)))
    return dict(blades=out, incidence_transfer=math.cos(math.radians(G.HAND_SWEEP_DEG)), spar_windup=wind,
                G_used_GPa=MAT.CF_ROD_SHEAR["G_GPa"][0],
                note="estimates: tube shear modulus taken as the UD rod's G12 low end (a +/-45 deg wrapped "
                     "tube is stiffer); CP offset judgement; the film's own stiffness ignored")


def linkage_mode(drv, st):
    """Flap mode of the wing on its drive: wing (+ added mass) on the series stiffness
    of the conrod (axial), the yoke beam (torsion, PETG) and the gear mesh + crank
    reflected through the linkage ratio, with the motor rotor as the other end."""
    E_petg = MAT.PETG["E_GPa"][0] * 1e9
    k_rod = E_petg * 40e-6 / (P.CONROD_B * 1e-3)
    lev = 0.025
    k_rod_rot = k_rod * lev ** 2
    G_petg = E_petg / (2 * 1.38)
    J = tube_J_eff(13.0, 5.6, 3 * WALL, 0.30) * 1e-12
    k_yoke = G_petg * J / 0.030
    g_mean = 0.6
    k_gear = st["jam_at_speed"]["k_torsion_crank_Nm_rad"] / g_mean ** 2 / 2    # shared by 2 wings
    k_tot = 1 / (1 / k_rod_rot + 1 / k_yoke + 1 / k_gear)
    I = drv.I
    f_locked = math.sqrt(k_tot / I) / (2 * math.pi)        # rotor much heavier (reflected) -> wing on springs
    return dict(k_rod_rot_Nm_rad=k_rod_rot, k_yoke_Nm_rad=k_yoke, k_gear_at_wing_Nm_rad=k_gear,
                k_series_Nm_rad=k_tot, I_wing_with_air=I, f_flap_elastic_Hz=f_locked)


def keel_mode(st):
    m = st["landing"]["aft_mass_kg"]
    L = st["landing"]["aft_arm_m"]
    out = {}
    for E in E_CF:
        I = math.pi * ((8e-3) ** 4 - (6e-3) ** 4) / 64
        k = 3 * E * I / L ** 3
        out[f"E{E / 1e9:.0f}GPa"] = math.sqrt(k / m) / (2 * math.pi)
    return dict(aft_mass_kg=m, aft_arm_m=L, f_cantilever_Hz=out,
                note="aft mass lumped at its centroid on the keel cantilevered from the gearbox collar "
                     "(a free-free body mode is higher; this is a lower bound)")


def frequencies(lumps, drv, cases, st):
    out = {}
    out["spar_bending_Hz"] = {f"E{E / 1e9:.0f}GPa": [float(v) for v in beam_fe(lumps, E=E)[0]] for E in E_CF}
    out["blades"] = blade_modes(lumps)
    out["linkage"] = linkage_mode(drv, st)
    out["keel"] = keel_mode(st)
    mesh = {}
    for c, h in cases.items():
        f = h["freq"]
        mesh[c] = dict(flap_Hz=f, stage2_mesh_Hz=f * P.Z_OUT, stage1_mesh_Hz=f * P.GEAR_RATIO * P.Z_MOTOR,
                       motor_rot_Hz=f * P.GEAR_RATIO)
    out["excitation"] = mesh
    # proximity check: every mode vs harmonics 1..6 of cruise and max rate
    fl = []
    modes = [("spar 1st (E 70)", out["spar_bending_Hz"]["E70GPa"][0]),
             ("spar 1st (E 28)", out["spar_bending_Hz"]["E28GPa"][0]),
             ("spar 2nd (E 70)", out["spar_bending_Hz"]["E70GPa"][1]),
             ("linkage flap", out["linkage"]["f_flap_elastic_Hz"])]
    modes += [(f"blade {b['blade']} twist (air)", b["f_twist_air_Hz"]) for b in out["blades"]]
    modes += [(f"blade {b['blade']} quill (air)", b["f_quill_air_Hz"]) for b in out["blades"]]
    for name, fm in modes:
        for c in ("cruise", "max_rate"):
            f = cases[c]["freq"]
            n = fm / f
            if abs(n - round(n)) < 0.15 and 1 <= round(n) <= 6:
                fl.append(dict(mode=name, f_mode_Hz=fm, case=c, harmonic=int(round(n)), ratio=n))
    out["near_harmonics"] = fl
    out["modes_list"] = [dict(mode=a, f_Hz=b) for a, b in modes]
    return out


# =====================================================================================
# 10. spar sizing
# =====================================================================================
ARM_OPTIONS = [(6, 4), (7, 5), (8, 6), (10, 8)]
HAND_OPTIONS = [(4, 2), (4, 3), (5, 3), (5, 4), (6, 4)]


def lumps_with_tubes(lumps, arm, hand):
    from . import massbudget as MB
    fa = MB.tube_g(*arm, 1.0) / MB.tube_g(*P.ARM_SPAR, 1.0)
    fh = MB.tube_g(*hand, 1.0) / MB.tube_g(*P.HAND_SPAR, 1.0)
    out = []
    for l in lumps:
        l2 = dict(l)
        if l["name"].startswith("arm spar seg"):
            l2["m"] = l["m"] * fa
        elif l["name"].startswith("hand spar seg"):
            l2["m"] = l["m"] * fh
        out.append(l2)
    return out


def spar_sizing(lumps, cases, drv):
    from . import massbudget as MB
    I0 = lumps_inertia(lumps)
    rows = []
    s_lo = MAT.CFRP_TUBE["flex_strength"][0]
    hc, hg = cases["cruise"], cases["gust_pullup"]
    for which, opts in (("arm", ARM_OPTIONS), ("hand", HAND_OPTIONS)):
        for od, idd in opts:
            arm = (od, idd) if which == "arm" else P.ARM_SPAR
            hand = (od, idd) if which == "hand" else P.HAND_SPAR
            lm = lumps_with_tubes(lumps, arm, hand)
            dI = lumps_inertia(lm) - I0
            m_tubes = sum(l["m"] for l in lm if "spar seg" in l["name"])
            r_st = R_ROOT if which == "arm" else R_SPLICE_HAND
            Z = tube_Z(od, idd)
            res = {}
            for cname, h in (("cruise", hc), ("gust_pullup", hg)):
                M = spar_moment(h, lm, r_st)
                res[cname] = M
            sig_c = res["cruise"] * 1e3 / Z
            sig_g = res["gust_pullup"] * 1e3 / Z
            sa, sm = amp_mean(sig_c)
            N = MAT.cfrp_life(sa, sm, s_lo)
            life_c = N / (hc["freq"] * 3600)
            Mdr = hc["M_drive"] + dI * hc["phidd"]
            Frod = Mdr / hc["lever"]
            k = int(np.argmax(np.abs(spar_moment(hc, lm, R_ROOT))))
            f, tip = beam_fe(lm, arm=arm, hand=hand, E=E_CF[1], loads=spar_static_loads(hc, lm, k))
            f_lo, tip_lo = beam_fe(lm, arm=arm, hand=hand, E=E_CF[0], loads=spar_static_loads(hc, lm, k))
            rows.append(dict(which=which, od=od, id=idd, tubes_g_per_wing=m_tubes * 1e3,
                             delta_mass_g_both=2 * (m_tubes * 1e3 - sum(l["m"] for l in lumps if "spar seg" in l["name"]) * 1e3),
                             delta_I_kgm2=dI, I_wing_kgm2=lumps_inertia(lm),
                             sigma_cruise_peak_MPa=float(np.max(np.abs(sig_c))),
                             sigma_gust_peak_MPa=float(np.max(np.abs(sig_g))),
                             SF_gust_250=s_lo / float(np.max(np.abs(sig_g))),
                             life_cruise_h=life_c, f1_E70_Hz=float(f[0]), f1_E28_Hz=float(f_lo[0]),
                             tip_defl_cruise_peak_mm_E70=abs(tip) * 1e3, tip_defl_cruise_peak_mm_E28=abs(tip_lo) * 1e3,
                             F_rod_cruise_peak_N=float(np.max(np.abs(Frod))),
                             M_drive_cruise_peak_Nm=float(np.max(np.abs(Mdr))),
                             station_mm=r_st * 1e3))
    return rows


# =====================================================================================
# 11. before / after: the checks of the design before the rigid-wing redesign
#     (data/structural_before.json: this module's run on the 779 g folding-wrist design)
#     next to the rigid wing's checks, one line per failure mode
# =====================================================================================
BEFORE = DATA / "structural_before.json"

# (label, (part prefix, check substring) in the baseline, (part prefix, check substring) now)
BEFORE_AFTER = [
    ("arm spar at the outer root bearing", ("arm spar", "outer MR128"), ("arm spar", f"outer {P.SPAR_BRG}")),
    ("arm spar at the spar horn", ("arm spar", "cross-pin hole"), ("arm spar", "spar-horn clamp")),
    ("hand spar at the wrist / splice", ("hand spar", "bending at the wrist"), ("hand spar", "bending at the splice")),
    ("hand spar hoop crushing", ("hand spar", "hoop crushing"), ("hand spar", "hoop crushing at the splice")),
    ("yoke lever bending", ("yoke", "lever bending"), ("yoke", "clevis cheeks")),
    ("lever-pin seat in the yoke", ("yoke", "lever-pin socket"), ("yoke", "lever-pin bearing")),
    ("lever pin", ("lever pin", "bending"), ("lever pin", "double shear")),
    ("yoke beam torsion (across layers)", ("yoke", "beam torsion"), ("yoke", "beam torsion")),
    ("yoke spar housing", ("yoke", "spar housing"), ("yoke", "spar housing")),
    ("spar-bearing pocket ring (across layers)", ("yoke", "pocket ring"), ("yoke", "pocket ring")),
    ("spar-root bearing vs C0r", ("MR128ZZ", "outer bearing"), (f"{P.SPAR_BRG}", "outer bearing")),
    ("yoke bearing rear vs C0r", ("MR85ZZ yoke", "rear bearing"), ("F695ZZ yoke", "rear bearing")),
    ("yoke bearing front vs C0r", ("MR85ZZ yoke", "front bearing"), ("F695ZZ yoke", "front bearing")),
    ("conrod shank", ("conrod", "shank"), ("conrod", "shank")),
    ("conrod eye net section", ("conrod", "eye net"), ("conrod", "eye net")),
    ("conrod buckling", ("conrod", "Euler"), ("conrod", "Euler")),
    ("conrod-eye bearing vs C0r", ("683ZZ", "radial"), ("F695ZZ conrod", "radial")),
    ("conrod bearing seat", ("conrod", "seat pressure"), ("conrod", "seat pressure")),
    ("crank pin bending", ("crank pin", "bending"), ("crank pin", "bending")),
    ("crank-pin seat in the output gear", ("output gear (POM)", "crank-pin socket"), ("output gear (", "crank-pin bearing")),
    ("output-gear bearing vs C0r (worst)", ("MR85ZZ in the output", "front bearing"), ("F695ZZ output", "")),
    ("stage-1 gear teeth", ("stage-1 gear 96T m0.5", "tooth-root"), ("stage-1 gear 96T m0.5", "tooth-root")),
    ("stage-1 gear flank", ("stage-1 gear 96T m0.5", "flank"), ("stage-1 gear 96T m0.5", "flank")),
    ("output gear L teeth", ("output gear L 42T", "tooth-root"), ("output gear L 42T", "tooth-root")),
    ("output gear R teeth", ("output gear R 42T", "tooth-root"), ("output gear R 42T", "tooth-root")),
    ("stage-1 gear on its shaft", ("stage-1 gear 96T (POM) hub", "D-flat"), ("stage-1 slip clutch", "")),
    ("intermediate shaft torsion", ("intermediate shaft", "torsion"), ("intermediate shaft", "torsion")),
    ("output axle bending", ("output axle 5 mm steel (31", "bending"), ("output axle", "bending")),
    ("front plate axle bore", ("gearbox front plate", "axle bore"), ("gearbox front plate", "axle bore")),
    ("rear hinge stub bending", ("rear hinge stub", "bending"), ("rear hinge stub", "bending")),
    ("rear stub socket", ("gearbox front plate", "rear-stub socket"), ("stub boss rear", "socket pressure")),
    ("rear stub boss root", ("gearbox front plate", "stub boss root"), ("stub boss rear", "boss root")),
    ("front stub socket", ("shoulder front frame", "front-stub socket"), ("stub boss front", "socket pressure")),
    ("wrist_hand socket -> splice hand socket", ("wrist_hand", "socket bending"), ("spar splice", "hand socket")),
    ("wrist_arm socket -> splice arm socket", ("wrist_arm", "socket bending"), ("spar splice", "arm socket")),
    ("wrist_arm cheeks (removed)", ("wrist_arm", "cheek plates"), ("wrist_arm", "cheek plates")),
    ("fold horn (removed)", ("fold horn", "horn arm"), ("fold horn", "horn arm")),
    ("fold cable (removed)", ("fold cable", "tension"), ("fold cable", "tension")),
] + [row for k in range(1, 9) for row in (
    (f"blade quill {k}", (f"blade quill {k} ", "root bending"), (f"blade quill {k} ", "root bending")),
    (f"blade clip {k}", (f"blade clip {k} ", "tail bending"), (f"blade clip {k} ", "tail bending")),
    (f"twist spring {k}", (f"twist spring {k} ", "coil"), (f"twist spring {k} ", "coil")))] + [
    ("incidence servo", ("incidence servo", ""), ("incidence servo", "")),
    ("spar horn", ("spar horn", "horn arm"), ("spar horn", "horn arm")),
    ("tail blade root", ("tail blade root", ""), ("tail blade root", "")),
    ("tail quill", ("tail quill", ""), ("tail quill", "")),
    ("elevator servo", ("elevator servo", ""), ("elevator servo", "")),
    ("keel tube", ("keel tube", ""), ("keel tube", "")),
    ("glide-lock pin", ("glide-lock pin", "shear"), ("glide-lock pin", "shear")),
    ("glide-lock pin seat in the gear", ("output gear L (POM)", "glide-lock"), ("output gear L", "glide-lock")),
]


def _find(rows, part, check):
    hits = [r for r in rows if r["part"].startswith(part) and check in r["check"]]
    if not hits:
        return None
    return min(hits, key=lambda r: r["SF_static"])      # several rows (e.g. three F685): the worst


def before_after(rows):
    """One line per failure mode: baseline vs redesign (SF over all cases, life over the
    spectrum), the target and whether it is met. New rows with no baseline are listed too."""
    try:
        old = json.loads(BEFORE.read_text())["checks"]
    except (OSError, ValueError):
        old = []
    num = lambda v: v if isinstance(v, (int, float)) or v is None else (math.inf if v == "inf" else None)
    out, used = [], set()
    for label, b, a in BEFORE_AFTER:
        rb, ra = _find(old, *b), _find(rows, *a)
        if rb is None:                 # same check under its current name in the folding-wrist run
            rb = _find(old, *a)
        if ra is not None:
            used.add(id(ra))
        out.append(dict(item=label,
                        before_part=rb["part"] if rb else None, before_SF=num(rb["SF_static"]) if rb else None,
                        before_life_h=num(rb["life_h"]) if rb else None,
                        after_part=ra["part"] if ra else None, after_check=ra["check"] if ra else None,
                        after_SF=ra["SF_static"] if ra else None, after_life_h=ra["life_h"] if ra else None,
                        SF_target=ra["SF_target"] if ra else None,
                        meets=(ra["meets_SF"] and ra["meets_life"]) if ra else None))
    for r in rows:
        if id(r) not in used and not any(r is _find(rows, *a) for _, _, a in BEFORE_AFTER):
            rb = next((o for o in old if o["part"] == r["part"] and o["check"] == r["check"]), None)
            out.append(dict(item=f"{r['part']}: {r['check']}" + ("" if rb else " (new)"),
                            before_part=rb["part"] if rb else None, before_SF=num(rb["SF_static"]) if rb else None,
                            before_life_h=num(rb["life_h"]) if rb else None, after_part=r["part"], after_check=r["check"],
                            after_SF=r["SF_static"], after_life_h=r["life_h"], SF_target=r["SF_target"],
                            meets=r["meets_SF"] and r["meets_life"]))
    return out


def spring_effect(meta_cap):
    """F1 alone: the redesign's drive WITHOUT the flap spring, same cap, peak loads."""
    lumps, drv, cases, meta = run_cases(spring=False)
    return {c: dict(F_rod_peak_N=float(np.max(np.abs(h["F_rod"]))),
                    T_crank_both_peak_Nm=float(np.max(np.abs(h["T_both"]))),
                    T_crank_both_min_Nm=float(np.min(h["T_both"])),
                    motor_current_peak_A=float(np.max(h["i_motor"])), freq_Hz=h["freq"])
            for c, h in cases.items()}


# =====================================================================================
# 12. supporting estimates: decomposition, aero cross-check, heat, press fits, wear
# =====================================================================================
def decomposition(drv, h):
    """Peak conrod force at cruise, built up: aero only at constant crank speed,
    + structural wing inertia, + added mass, + crank-speed ripple (= the full case)."""
    kin = drv.kin
    th = h["theta"]
    w = 2 * math.pi * h["freq"]
    g, gp = kin.g(th), kin.gp(th)
    phid, phidd = g * w, gp * w * w
    ph = th - kin.th0
    Fn, _ = strip_forces(phid, ph, h["i0"], h["freq"])
    reff = strip_radius(ph)
    Mc = np.sum(Fn * reff, 0)
    Mam = -np.sum(added_mass_per_strip()[:, None] * reff ** 2, 0) * phidd
    lever = h["lever"]
    out = {}
    for name, M in (("aero only, constant speed", -Mc),
                    ("+ structural inertia", drv.I_struct * phidd - Mc),
                    ("+ added mass", drv.I_struct * phidd - Mc - Mam)):
        out[name] = dict(M_drive_peak_Nm=float(np.max(np.abs(M))), F_rod_peak_N=float(np.max(np.abs(M / lever))))
    out["+ crank-speed ripple (full model)"] = dict(M_drive_peak_Nm=float(np.max(np.abs(h["M_drive"]))),
                                                     F_rod_peak_N=float(np.max(np.abs(h["F_rod"]))))
    out["speed_ripple_pp_rel"] = float((h["w"].max() - h["w"].min()) / np.mean(h["w"]))
    return out


def aero_crosscheck(h):
    sim = json.loads((DATA / "cruise_cycle.json").read_text())
    sl = json.loads((DATA / "sim_loads.json").read_text())["free"]
    return dict(
        flap_moment_peak_here_Nm=float(np.max(h["M_circ"])),
        flap_moment_peak_sim_Nm=float(np.max(sim["Mflap_Nm"])),
        flap_moment_min_here_Nm=float(np.min(h["M_circ"])),
        flap_moment_min_sim_Nm=float(np.min(sim["Mflap_Nm"])),
        blade_pitch_moment_peak_here_Nm=[float(np.max(np.abs(m))) for m in h["Mp"]],
        blade_pitch_moment_peak_sim_Nm=sl["blade_pitch_moment_max_Nm"],
        mean_lift_here_N=h["lift_both_mean"],
        note="the simulator was NOT run; its stored cruise cycle (data/cruise_cycle.json, data/sim_loads.json) "
             "is read as a cross-check only; the simulator's unsteady model is being changed by another task")


def thermal(cases):
    h = cases["cruise"]
    i_rms = float(np.sqrt(np.mean(h["i_motor"] ** 2)))
    hm = cases["max_rate"]
    i_rms_m = float(np.sqrt(np.mean(hm["i_motor"] ** 2)))
    R = P.MOTOR_R_OHM
    return dict(motor_current_rms_cruise_A=i_rms, copper_loss_cruise_W=i_rms ** 2 * R,
                motor_current_rms_max_A=i_rms_m, copper_loss_max_W=i_rms_m ** 2 * R,
                PETG_Tg_C=MAT.PETG["Tg_C"],
                note="22xx outrunners commonly run 50-80 degC at the can in sustained use (memory, not "
                     "re-checked); the motor mount and the gearbox plates are printed PETG with Tg 73.5 degC "
                     "(martins2024): a 5 mm air gap or an aluminium/G10 motor plate is needed; strength of "
                     "printed parts next to the motor taken at 0.8 x (assumption)")


def press_fits():
    E = MAT.PETG["E_GPa"][1] * 1e3
    out = []
    for name, d, D, w in (("MR85 in the yoke (8 mm in 13 mm)", 8.0, 13.0, 3.6),
                          ("MR128 in the yoke housing (12 mm in 17 mm)", 12.0, 17.0, 3.5),
                          ("683 in the conrod eye (7 mm in 12 mm)", 7.0, 12.0, 3.0)):
        for delta in (0.02, 0.05):
            # thick ring on a rigid shaft: p = E delta/d (D^2 - d^2)/(2 D^2); hoop at the bore = p (D^2+d^2)/(D^2-d^2)
            p = E * delta / d * (D * D - d * d) / (2 * D * D)
            hoop = p * (D * D + d * d) / (D * D - d * d)
            out.append(dict(fit=name, interference_mm=delta, contact_p_MPa=p, hoop_MPa=hoop,
                            hoop_vs_interlayer=hoop / MAT.PETG["uts_interlayer"][0]))
    return dict(rows=out, note="PETG relaxes under constant strain: a press fit loses a large part of its "
                               "grip within weeks (from memory, not re-checked); bearings in printed "
                               "pockets should be bonded (retaining compound or epoxy) or clamped, not "
                               "relied on as press fits")


def wear(cases, lumps):
    """Sliding joints of the wing outboard of the root: only the clip rings of the clip
    blades, turning a few degrees on the spar (the rigid wing has no wrist pivot)."""
    from ..cad.parts._clip import CLIP_W
    out = {}
    for c, h in cases.items():
        pv = []
        for b in G.blades():
            if b["socket"]:
                continue
            od = P.HAND_SPAR[0] if b["hand"] else P.ARM_SPAR[0]
            p = np.abs(h["Fn"][b["index"]]) / (od * CLIP_W)
            v = math.radians(b["gain"] * P.FEATHER_AMP_DEG) * 2 * math.pi * h["freq"] * od / 2 * 1e-3
            pv.append(float(np.max(p)) * v)
        out[c] = dict(clip_ring_PV_peak_MPa_m_s=max(pv))
    out["note"] = ("dry PV limits of unfilled thermoplastics are of the order of 0.05-0.1 MPa m/s (memory, "
                   "not re-checked); the PA-CF clip rings on the carbon spar are far below that. The rigid "
                   "wing has no wrist pivot")
    return out


# =====================================================================================
# 13. ranking and output
# =====================================================================================
LIFE_TARGET_H = P.TARGET_LIFE_H


def rank(rows):
    out = []
    for r in rows:
        sf = r["SF_flapping"]
        life = r["life_h"]
        sf_all = r["SF_static"]
        fat = (life / LIFE_TARGET_H) ** 0.125 if (life is not None and life != math.inf) else math.inf
        score = min(sf, sf_all * 1.25, fat)
        out.append((score, r))
    out.sort(key=lambda t: t[0])
    return [dict(score=s, part=r["part"], check=r["check"], SF_flapping=r["SF_flapping"], SF_static=r["SF_static"],
                 worst_case=r["worst_case"], life_h=r["life_h"], life_cruise_only_h=r["life_cruise_only_h"],
                 confidence=r["confidence"], SF_target=r["SF_target"], meets_SF=r["meets_SF"],
                 meets_life=r["meets_life"]) for s, r in out]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if math.isnan(v):
            return None
        return v
    if isinstance(o, np.integer):
        return int(o)
    return o


def case_summary(h):
    return dict(freq_Hz=h["freq"], volts=h["volts"], i0_deg=math.degrees(h["i0"]),
                mean_lift_both_N=h["lift_both_mean"],
                crank_speed_min_max_rad_s=[float(h["w"].min()), float(h["w"].max())],
                M_drive_per_wing_Nm=[float(h["M_drive"].min()), float(h["M_drive"].max())],
                M_aero_circ_per_wing_Nm=[float(h["M_circ"].min()), float(h["M_circ"].max())],
                F_rod_N=[float(h["F_rod"].min()), float(h["F_rod"].max())],
                T_crank_both_Nm=[float(h["T_both"].min()), float(h["T_both"].max())],
                motor_current_A=[float(h["i_motor"].min()), float(h["i_motor"].max())])


def histories_for_json(h, L, n=72):
    ang = np.degrees(h["theta"]) % 360.0                      # absolute crank angle (same zero for all cases)
    order = np.argsort(ang)
    k = order[np.linspace(0, len(order) - 1, n).astype(int)]
    pick = lambda a: [float(v) for v in np.asarray(a)[k]]
    return dict(crank_deg=pick(ang), t_s=pick(h["t"]), phi_deg=pick(np.degrees(h["phi"])),
                M_drive_Nm=pick(h["M_drive"]), M_aero_circ_Nm=pick(h["M_circ"]), F_rod_N=pick(h["F_rod"]),
                T_crank_both_Nm=pick(h["T_both"]), motor_current_A=pick(h["i_motor"]),
                M_spar_root_Nm=pick(L["M_root"]), M_splice_hand_Nm=pick(L["M_splice_hand"]),
                M_splice_Nm=pick(L["M_splice"]), M_fit_Nm=pick(L["M_fit"]),
                R_MR128_outer_N=pick(L["R_mr128_out"]), R_gear_front_brg_N=pick(vnorm(L["R_gear_brg_front"])),
                R_hinge_rear_N=pick(vnorm(L["R_hinge_rear"])), Ft_stage2_N=pick(L["Ft2"]), Ft_stage1_N=pick(L["Ft1"]),
                T_spar_Nm=pick(L["T_spar"]))


def analyse(verbose=False, with_spring_effect=True):
    lumps, drv, cases, meta = run_cases()
    loads = {c: load_histories(h, lumps) for c, h in cases.items()}
    st = static_cases(lumps, drv, cases, meta)
    rows = analyse_parts(lumps, drv, cases, meta, st, loads)
    out = dict(
        units="SI unless the key says otherwise; stresses MPa; 'units' per check row (MPa, N or N m)",
        status="paper design: every number is PREDICTED by hand calculation, nothing was built or tested",
        targets=dict(SF=P.TARGET_SF, SF_low_confidence_or_across_layers=P.TARGET_SF_LOW_CONF,
                     SF_bearings_vs_C0r=P.TARGET_SF_BEARING, life_h=P.TARGET_LIFE_H),
        spectrum=SPECTRUM, life_target_h=LIFE_TARGET_H,
        meta=meta,
        mass_model=dict(wing_inertia_lumps_kgm2=lumps_inertia(lumps), added_mass_inertia_kgm2=drv.I_am,
                        wing_mass_g=sum(l["m"] for l in lumps) * 1e3),
        cases={c: case_summary(h) for c, h in cases.items()},
        histories={c: histories_for_json(h, loads[c]) for c, h in cases.items()},
        static_cases=st,
        checks=rows,
    )
    out["decomposition_cruise"] = decomposition(drv, cases["cruise"])
    out["aero_crosscheck"] = aero_crosscheck(cases["cruise"])
    out["frequencies"] = frequencies(lumps, drv, cases, st)
    out["spar_sizing"] = spar_sizing(lumps, cases, drv)
    out["outer_twist"] = outer_twist(lumps, cases)
    out["thermal"] = thermal(cases)
    out["press_fits"] = press_fits()
    out["wear"] = wear(cases, lumps)
    out["ranking"] = rank(rows)
    out["below_target"] = [r for r in out["ranking"] if not (r["meets_SF"] and r["meets_life"])]
    out["before_after"] = before_after(rows)
    if with_spring_effect:
        out["without_flap_spring"] = spring_effect(meta)
    out["sources"] = MAT.source_list()
    out = _clean(out)
    (DATA / "structural.json").write_text(json.dumps(out, indent=1))
    if verbose:
        for r in out["ranking"][:30]:
            print(f"{r['score']:6.2f} {r['part'][:40]:40s} {r['check'][:50]:50s} SF {r['SF_static']:.2f}"
                  f"/{r['SF_target']} life {r['life_h']}")
        print("below target:", len(out["below_target"]))
    return out


if __name__ == "__main__":
    analyse(verbose=True)
