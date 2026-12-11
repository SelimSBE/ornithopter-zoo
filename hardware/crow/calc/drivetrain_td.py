"""Flap drivetrain, time-domain: what flap rate and aerodynamic power the
drivetrain REALLY delivers through the wingbeat (the crank speed is not
constant).

    python -m hardware.crow.calc.drivetrain_td     # writes data/drivetrain_td.json

One degree of freedom, the crank angle theta (calc/structural.py: Kin), with

  battery  : open-circuit voltage E0, internal resistance R_b (pack + leads)
  ESC      : averaged buck converter, duty d in [0, 1], series resistance R_esc,
             motor-current limit +/- I_lim (ESC current limiting); bus current
             I_b = d i (synchronous rectification: negative i returns energy)
  motor    : V_m = d (E0 - R_b I_b) = Ke w_m + R_m i, so
             i = (d E0 - Ke w_m) / (R_m + R_esc + d^2 R_b), clipped to +/- I_lim;
             shaft torque Kt (i - I0 sgn w_m) (I0: no-load current = iron + friction)
  gearbox  : ratio N, efficiency eta_g per stage, applied in the direction of the
             power flow; rotor (+ flywheel) inertia reflected J N^2
  linkage  : crank-rocker phi(theta) (24-harmonic Fourier fit of calc/linkage.py),
             g = dphi/dtheta; bearing/pin losses as an efficiency eta_L, power-flow
             direction as for the gears
  wing     : structural inertia + flat-plate added mass of air (I per wing),
             flap spring (calc/flapspring.py cartridge, rate k_c settable),
             quasi-steady blade-element air load of calc/structural.py
             (circulatory part), times an optional calibration factor k_aero

  equation of motion (both wings):
     (J_r N^2 + 2 I g^2) theta'' + 2 I g g' theta'^2
        = T_c,eff + 2 g (M_aero + M_spring)

The state also carries the energy integrals (battery, every loss, air,
spring), so the energy balance over whole beats closes to the integration
error (tested in tests/test_hardware_crow.py). Integration: RK4, fixed step,
run until periodic. A governor (secant on the duty) holds a target flap
rate; duty 1 gives the highest rate the drivetrain can reach.

All motor and battery numbers come from cad/params.py, each with its source
(datasheet opened) or marked as an estimate there.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..cad import params as P
from . import flapspring
from . import structural as S

DATA = P.HW / "data"


@dataclass
class Drivetrain:
    """Electrical + mechanical parameters (SI). Defaults: the design in params.py."""
    E0: float = P.BATTERY_V_LOADED          # V, pack open-circuit voltage at mid-discharge
    R_b: float = P.BATTERY_R_OHM            # ohm, pack + leads
    R_esc: float = P.ESC_R_OHM              # ohm, ESC on-resistance + wiring
    I_lim: float = P.ESC_I_LIMIT_A          # A, motor-current limit
    Kv: float = P.MOTOR_KV                  # rpm/V
    R_m: float = P.MOTOR_R_OHM              # ohm, phase-to-phase winding resistance
    I0: float = P.MOTOR_I0_A                # A, no-load current
    J_r: float = P.MOTOR_ROTOR_J            # kg m^2, rotor (+ pinion) inertia
    J_fly: float = 0.0                      # kg m^2, flywheel on the motor shaft (option)
    N: float = P.GEAR_RATIO
    eta_g: float = P.GEAR_EFF_STAGE ** 2
    eta_L: float = P.LINKAGE_EFF
    k_c: float | None = None                # N/mm, flap-spring cartridge rate (None: params)
    spring: bool = True
    k_aero: float = 1.0                     # calibration factor on the circulatory air moment
    regen: bool = True
    label: str = "design"

    @property
    def Kt(self):
        return 60.0 / (2 * math.pi * self.Kv)

    @property
    def J_crank(self):
        return (self.J_r + self.J_fly) * self.N ** 2


@dataclass
class Wing:
    I: float                     # kg m^2 per wing, structure + added mass of air
    I_struct: float
    I_am: float
    i0: float                    # rad, rigging + body incidence (trimmed)
    V: float                     # m/s
    f_ref: float                 # Hz, feathering normalisation
    kin: S.Kin = field(repr=False, default=None)


def wing_model(V, f, n_load=1.0, weight_N=None, kin=None):
    """Wing inertia (structure + added mass, calc/structural.py) and the rigging
    incidence that makes mean lift = n_load x weight at constant crank speed f."""
    lumps, drv = S.build_model(spring=True)
    W = S.weight_N() if weight_N is None else weight_N
    i0, _ = S.trim_incidence(drv, f, n_load, W, V)
    return Wing(I=drv.I, I_struct=drv.I_struct, I_am=drv.I_am, i0=i0, V=V, f_ref=f, kin=drv.kin)


class Model:
    NE = 9          # energy integrals: batt, R_b, copper(R_m+R_esc), I0, gear, linkage, air, spring, (spare)

    def __init__(self, dt: Drivetrain, wing: Wing):
        self.d = dt
        self.w = wing
        self.kin = wing.kin or S.Kin()
        kc = flapspring.spring_rate() if dt.k_c is None else dt.k_c
        self.spring_fn = (lambda phi: flapspring.moment(phi, k_c=kc)) if dt.spring else (lambda phi: 0.0 * phi)

    # --- sub-models -------------------------------------------------------------
    def electrical(self, wm, duty):
        d = self.d
        Ke = d.Kt
        i = (duty * d.E0 - Ke * wm) / (d.R_m + d.R_esc + duty * duty * d.R_b)
        lo = -d.I_lim if d.regen else 0.0
        ic = min(max(i, lo), d.I_lim)
        if ic != i:
            # the ESC limits the current by lowering its effective duty: solve
            # d E0 - d^2 R_b i = Ke w_m + R i for the smaller root d
            i = ic
            R = d.R_m + d.R_esc
            c = Ke * wm + R * i
            if abs(d.R_b * i) < 1e-12:
                duty = c / d.E0
            else:
                disc = max(d.E0 * d.E0 - 4 * d.R_b * i * c, 0.0)
                duty = (d.E0 - math.sqrt(disc)) / (2 * d.R_b * i)
            duty = min(max(duty, 0.0), 1.0)
        Ib = duty * i
        return i, Ib, duty

    def aero_moment(self, th, w):
        g = float(self.kin.g(th))
        ph = th - self.kin.th0
        Fn, _ = S.strip_forces(g * w, ph, self.w.i0, self.w.f_ref, self.w.V)
        return self.d.k_aero * float(np.sum(Fn[:, 0] * S.strip_radius(ph)[:, 0]))

    def deriv(self, y, duty):
        d, wg = self.d, self.w
        th, w = y[0], y[1]
        g = float(self.kin.g(th))
        gp = float(self.kin.gp(th))
        phi = float(self.kin.phi(th))
        wm = w * d.N
        i, Ib, duty = self.electrical(wm, duty)
        Tm = d.Kt * (i - d.I0 * math.tanh(wm / 5.0))          # tanh: smooth sign at standstill
        Tc = Tm * d.N * d.eta_g if Tm * w >= 0 else Tm * d.N / d.eta_g
        Te = Tc * d.eta_L if Tc * w >= 0 else Tc / d.eta_L
        Ma = self.aero_moment(th, w)
        Ms = float(self.spring_fn(phi))
        Jt = d.J_crank + 2 * wg.I * g * g
        acc = (Te + 2 * g * (Ma + Ms) - 2 * wg.I * g * gp * w * w) / Jt
        Rcu = d.R_m + d.R_esc
        dE = np.array([
            duty * d.E0 * i,                                  # battery chemical power (E0 I_b)
            d.R_b * Ib * Ib,                                  # pack resistance
            Rcu * i * i,                                      # copper + ESC
            d.Kt * d.I0 * math.tanh(wm / 5.0) * wm,           # no-load loss
            Tm * wm - Tc * w,                                 # gear loss
            (Tc - Te) * w,                                    # linkage loss
            -2 * g * Ma * w,                                  # work into the air
            -2 * g * Ms * w,                                  # work into the spring
            0.0])
        return np.concatenate([[w, acc], dE]), dict(i=i, Ib=Ib, Tc=Tc, Ma=Ma, Ms=Ms, g=g, phi=phi)

    def kinetic(self, th, w):
        g = float(self.kin.g(th))
        return 0.5 * (self.d.J_crank + 2 * self.w.I * g * g) * w * w

    def run(self, duty, f_guess, beats=14, steps=240, settle=10):
        """Integrate `beats` crank turns at fixed duty; return the averages over the
        last (beats - settle) whole turns, the energy balance and histories."""
        y = np.zeros(2 + self.NE)
        y[1] = 2 * math.pi * f_guess
        dt = 1.0 / (f_guess * steps)
        t = 0.0
        turns_done = 0
        rec = None
        th_start = None
        hist = []
        n_max = int(beats * steps * 4)
        for _ in range(n_max):
            k1, _ = self.deriv(y, duty)
            k2, _ = self.deriv(y + 0.5 * dt * k1, duty)
            k3, _ = self.deriv(y + 0.5 * dt * k2, duty)
            k4, aux = self.deriv(y + dt * k3, duty)
            y_new = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t += dt
            if y_new[1] <= 0.05:          # stalled
                return dict(stalled=True, duty=duty, freq=0.0)
            # count whole crank turns from theta = 0
            if math.floor(y_new[0] / (2 * math.pi)) > math.floor(y[0] / (2 * math.pi)):
                turns_done += 1
                # exact crossing: interpolate linearly
                if turns_done == settle:
                    rec = dict(t=t, y=y_new.copy())
                    th_start = y_new[0]
                if turns_done == beats:
                    end = dict(t=t, y=y_new.copy())
                    y = y_new
                    break
            if rec is not None:
                _, a = self.deriv(y_new, duty)
                hist.append((t, y_new[0], y_new[1], a["i"], a["Ib"], a["Tc"], a["Ma"], a["Ms"], a["g"], a["phi"]))
            y = y_new
        else:
            return dict(stalled=True, duty=duty, freq=0.0)
        T = end["t"] - rec["t"]
        n = beats - settle
        dE = (end["y"][2:] - rec["y"][2:]) / T                # mean powers (W)
        dKE = (self.kinetic(end["y"][0], end["y"][1]) - self.kinetic(rec["y"][0], rec["y"][1])) / T
        dU = dE[7]
        P_batt, P_Rb, P_cu, P_I0, P_gear, P_link, P_air = dE[:7]
        losses = P_Rb + P_cu + P_I0 + P_gear + P_link
        balance = P_batt - losses - P_air - dU - dKE
        h = np.array(hist)
        w = h[:, 2]
        return dict(stalled=False, duty=duty, freq=n / T, period_s=T / n,
                    P_batt_W=P_batt, P_air_W=P_air, P_loss_W=dict(pack=P_Rb, copper_esc=P_cu, no_load=P_I0,
                                                                  gears=P_gear, linkage=P_link),
                    P_spring_mean_W=dU, dKE_W=dKE, energy_balance_W=balance,
                    energy_balance_rel=balance / max(abs(P_batt), 1e-9),
                    efficiency_air_over_batt=P_air / P_batt if P_batt > 0 else 0.0,
                    I_motor_peak_A=float(h[:, 3].max()), I_motor_min_A=float(h[:, 3].min()),
                    I_motor_rms_A=float(np.sqrt(np.mean(h[:, 3] ** 2))),
                    I_batt_mean_A=float(np.trapezoid(h[:, 4], h[:, 0]) / (h[-1, 0] - h[0, 0])),
                    I_batt_peak_A=float(h[:, 4].max()),
                    time_at_current_limit=float(np.mean(np.abs(h[:, 3]) >= self.d.I_lim - 1e-6)),
                    crank_speed_ripple_pp=float((w.max() - w.min()) / w.mean()),
                    T_crank_peak_Nm=float(h[:, 5].max()), T_crank_min_Nm=float(h[:, 5].min()),
                    motor_rpm_mean=float(w.mean() * self.d.N * 60 / (2 * math.pi)),
                    copper_loss_motor_W=float(np.mean(h[:, 3] ** 2) * self.d.R_m),
                    hist=h)

    def at_freq(self, f_target, tol=0.004, **kw):
        """Duty that holds f_target (secant); if duty 1 cannot reach it, the duty-1 result."""
        full = self.run(1.0, f_target, **kw)
        if full["stalled"] or full["freq"] < f_target * (1 - tol):
            full["reached"] = False
            return full
        d0, r0 = 1.0, full
        d1 = min(0.95, 0.5 + 0.5 * f_target / max(full["freq"], 1e-6))
        r1 = self.run(d1, f_target, **kw)
        for _ in range(10):
            if not r1["stalled"] and abs(r1["freq"] - f_target) < tol * f_target:
                break
            f1 = r1["freq"] if not r1["stalled"] else 0.0
            slope = (r0["freq"] - f1) / (d0 - d1)
            d2 = min(1.0, max(0.05, d1 + (f_target - f1) / max(slope, 1e-3)))
            d0, r0 = d1, r1
            d1, r1 = d2, self.run(d2, f_target, **kw)
        r1["reached"] = True
        return r1


def calibrate_aero(V=P.CRUISE_V, f=P.CRUISE_F, P_target=P.CRUISE_P_AERO_SIM_W):
    """Aerodynamic power of the structural quasi-steady model at the cruise point
    (constant crank speed, trimmed to the weight) and the factor that brings it to the
    flight study's value."""
    wg = wing_model(V, f)
    kin = wg.kin
    th = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    w = 2 * math.pi * f
    g = kin.g(th)
    ph = th - kin.th0
    Fn, _ = S.strip_forces(g * w, ph, wg.i0, f, V)
    M = np.sum(Fn * S.strip_radius(ph), 0)
    P_qs = float(np.mean(-2 * g * M * w))
    return dict(V=V, f=f, i0_deg=math.degrees(wg.i0), P_air_qs_W=P_qs, P_air_study_W=P_target,
                k_aero=P_target / P_qs if P_qs > 0 else 1.0)


def scan(dt: Drivetrain, cases, f_cap=P.F_FLAP_CAP):
    out = {}
    for name, (V, f, n) in cases.items():
        wg = wing_model(V, f, n)
        m = Model(dt, wg)
        r = m.at_freq(f)
        full = m.run(1.0, f) if r.get("reached") else r
        out[name] = dict(V=V, f_target=f, n_load=n, i0_deg=math.degrees(wg.i0),
                         held=_strip(r), full_throttle=_strip(full))
    return out


def _strip(r):
    return {k: v for k, v in r.items() if k != "hist"}


OLD = dict(label="before: 22xx ~2000 Kv (est.) on 2S, 15 A, k_c 12.5 N/mm", E0=7.6, R_b=0.06, R_esc=0.02,
           I_lim=15.0, Kv=2000.0, R_m=0.09, I0=0.5, J_r=5.0e-6, k_c=12.5)


def analyse(verbose=False, quick=False):
    cal = calibrate_aero()
    k_aero = max(1.0, cal["k_aero"])
    W = S.weight_N()
    cases = {"cruise": (P.CRUISE_V, P.CRUISE_F, 1.0), "cap_climb_8ms": (8.0, P.F_FLAP_CAP, 1.0),
             "cap_10ms": (P.CRUISE_V, P.F_FLAP_CAP, 1.0)}
    res = dict(units="SI", status="paper design: PREDICTED by a 1-DOF time-domain model; never measured",
               weight_N=W, calibration=cal, k_aero_used=k_aero, cases={})
    design = Drivetrain(k_aero=k_aero)
    configs = [("design", design), ("design, air load uncalibrated (QS model only)", replace(design, k_aero=1.0)),
               ("before (old drivetrain, new wing)", replace(design, **OLD, k_aero=k_aero))]
    if not quick:
        configs.append(("design without flap spring", replace(design, spring=False)))
    for name, dt in configs:
        res["cases"][name] = dict(params={k: getattr(dt, k) for k in ("E0", "R_b", "R_esc", "I_lim", "Kv", "R_m", "I0",
                                                                         "J_r", "J_fly", "N", "eta_g", "eta_L", "k_c",
                                                                         "spring", "k_aero")},
                                  results=scan(dt, cases))
    d = res["cases"]["design"]["results"]
    P_cr = d["cruise"]["held"]["P_air_W"]
    cap = d["cap_climb_8ms"]
    P_cap = (cap["held"] if cap["held"].get("reached") else cap["full_throttle"])["P_air_W"]
    res["margin"] = dict(P_air_cruise_W=P_cr, P_air_at_cap_W=P_cap, ratio=P_cap / P_cr,
                         target_ratio=P.DRIVE_MARGIN_TARGET, cap_reached=bool(cap["held"].get("reached")),
                         f_full_throttle_8ms_Hz=cap["full_throttle"]["freq"],
                         note="ratio = mean aerodynamic power the drivetrain delivers at the 5.6 Hz cap "
                              "(8 m/s, best climb) / at cruise; target >= %.1f" % P.DRIVE_MARGIN_TARGET)
    # endurance at cruise (governed), real mass
    cr = d["cruise"]["held"]
    I_tot = cr["I_batt_mean_A"] + P.AVIONICS_SERVO_A * P.BEC_V / P.BATTERY_V_NOM / 0.85
    cap_Ah = P.BATTERY_MAH / 1000 * P.BATTERY_USABLE
    res["endurance"] = dict(I_batt_drive_A=cr["I_batt_mean_A"], I_batt_total_A=I_tot, usable_Ah=cap_Ah,
                            minutes=cap_Ah / I_tot * 60, P_batt_drive_W=cr["P_batt_W"])
    # thermal: motor copper loss vs the datasheet's 3-minute test points
    res["thermal"] = dict(copper_cruise_W=cr["copper_loss_motor_W"],
                          copper_cap_W=(cap["held"] if cap["held"].get("reached") else cap["full_throttle"])["copper_loss_motor_W"],
                          I_rms_cruise_A=cr["I_motor_rms_A"],
                          I_rms_cap_A=(cap["held"] if cap["held"].get("reached") else cap["full_throttle"])["I_motor_rms_A"],
                          motor_rating=P.MOTOR_RATING)
    if not quick:
        res["spring_scan"] = spring_scan(design)
    (DATA / "drivetrain_td.json").write_text(json.dumps(S._clean(res), indent=1))
    if verbose:
        print(json.dumps(S._clean({k: v for k, v in res.items() if k != "cases"}), indent=1))
        for n, c in res["cases"].items():
            for cn, r in c["results"].items():
                h, f = r["held"], r["full_throttle"]
                print(f"{n[:40]:40s} {cn:14s} held {h.get('reached')} f {h['freq']:.2f} Pair {h.get('P_air_W', 0):.1f} "
                      f"Pb {h.get('P_batt_W', 0):.1f} Ipk {h.get('I_motor_peak_A', 0):.1f} | full f {f['freq']:.2f} "
                      f"Pair {f.get('P_air_W', 0):.1f}")
    return res


def spring_scan(dt, rates=(0.5, 0.75, 1.0, 1.25, 1.5)):
    """Flap-spring rate around the design value: cruise battery power and the cap result."""
    k0 = flapspring.spring_rate()
    out = []
    wc = wing_model(P.CRUISE_V, P.CRUISE_F)
    wcap = wing_model(8.0, P.F_FLAP_CAP)
    for s in rates:
        d = replace(dt, k_c=k0 * s)
        rc = Model(d, wc).at_freq(P.CRUISE_F)
        rf = Model(d, wcap).run(1.0, P.F_FLAP_CAP)
        out.append(dict(k_c_N_mm=k0 * s, k_eq_Nm_rad=flapspring.k_equivalent() * s,
                        cruise_P_batt_W=rc.get("P_batt_W"), cruise_I_peak_A=rc.get("I_motor_peak_A"),
                        cruise_ripple=rc.get("crank_speed_ripple_pp"), full_throttle_8ms_Hz=rf.get("freq"),
                        full_throttle_P_air_W=rf.get("P_air_W")))
    return out


if __name__ == "__main__":
    analyse(verbose=True)
