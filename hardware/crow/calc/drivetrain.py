"""Flap drivetrain (constant crank speed; the flap rate and power the drive really
delivers are in calc/drivetrain_td.py): crank torque over a wingbeat, motor operating point,
battery current and endurance, gear tooth stresses.

Inputs:
  * data/cruise_cycle.json: phase-averaged cruise wingbeat from the
    simulator (calc/simloads.py): aerodynamic flap moment per wing, drive
    power, frequency;
  * data/sim_loads.json: peaks of the agility and gust flights;
  * the linkage (calc/linkage.py), the gear train and the motor constants
    (cad/params.py), the wing inertia (calc/massbudget.py).

Model (each assumption is listed in DESIGN.md 5.4-5.6 and 14):
  * the crank turns at constant speed within a beat (the motor rotor seen
    through the gear ratio is a flywheel; the speed ripple is computed and
    reported to check this);
  * the simulator's wings are massless; the real wing's inertia about the
    flap axis adds I * phi'' to the drive moment (it averages to zero
    power but raises the peak torque);
  * the aerodynamic moment is taken as a function of the simulator phase,
    mapped to the crank angle by theta = ph + theta0 (calc/linkage.py);
  * DC motor model: V = I R + omega / Kv, torque = Kt (I - I0); negative
    (generating) half-beats are counted as zero battery power (conservative);
  * Lewis bending stress with a Barth velocity factor.

    python -m hardware.crow.calc.drivetrain      # prints, writes data/drivetrain.json
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..cad import params as P
from . import linkage

DATA = P.HW / "data"
LEWIS_Y = {12: 0.245, 14: 0.277, 28: 0.353, 42: 0.383, 96: 0.432}   # 20 deg full depth (table values)
ALLOW_MPA = {  # tooth-root bending fatigue allowables at ~1e6 cycles (~20 h of flapping at
    # 5 Hz), room temperature, greased. ESTIMATES from typical datasheet ranges: printed
    # values are knocked down for layer adhesion. Real gear life must be bench-tested.
    "steel (hardened pinion)": 200.0,
    "POM (moulded)": 30.0,
    "PA-CF (printed, 100 %)": 20.0,
    "PETG (printed, 100 %)": 12.0,
}
I_LIMIT_A = P.ESC_I_LIMIT_A   # ESC current limit (protects gears and motor; was 20 A)
BARTH_A = 3.05            # Barth velocity factor Kv = (A + v) / A: 3.05 = cast/moulded profile (Shigley,
                          # memory_shigley); the conservative value for moulded or printed plastic gears
AVIONICS_A = 0.35         # FC + Rx + GPS + airspeed at 7.4 V (estimate)
SERVO_A_CRUISE = 0.35     # 5 servos, light cruise activity (estimate)


def _load(name):
    return json.loads((DATA / name).read_text())


def wing_inertia():
    from . import massbudget
    return massbudget.wing_inertia_kg_m2()


def crank_torque_cycle(freq=None, inertia=None, spring_k=0.0, n=720, spring_fn=None):
    """Crank torque (N m, both wings) over one crank turn at constant speed,
    from the simulator's cruise moments. Returns a dict of arrays."""
    cyc = _load("cruise_cycle.json")
    f = cyc["freq_mean_Hz"] if freq is None else freq
    I = wing_inertia() if inertia is None else inertia
    ph_s = np.radians(np.asarray(cyc["phase_deg"]))
    M_s = np.asarray(cyc["Mflap_Nm"])
    phid_s = np.asarray(cyc["phid_rad_s"])
    Pd_s = np.asarray(cyc["Pdrive_both_W"])
    # sign: drive moment is the moment the yoke must apply, positive with phi
    sgn = 1.0 if np.mean(M_s * phid_s) * np.mean(Pd_s) >= 0 else -1.0
    th0 = math.radians(linkage.summary()["phase_theta0_deg"])
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    ph = (th - th0) % (2 * math.pi)
    ph_ext = np.concatenate([ph_s - 2 * math.pi, ph_s, ph_s + 2 * math.pi])
    M_aero = sgn * np.interp(ph, ph_ext, np.tile(M_s, 3))
    phi, mu, _, _ = linkage.solve(th)
    phi = np.unwrap(phi)
    d1 = np.gradient(phi, th)
    d2 = np.gradient(d1, th)
    w = 2 * math.pi * f
    M_spring = spring_fn(phi) if spring_fn is not None else -spring_k * phi
    M_wing = M_aero + I * d2 * w * w - M_spring                 # moment the drive applies, per wing
    T = 2.0 * M_wing * d1 / (P.LINKAGE_EFF if True else 1.0)
    return {"theta": th, "phi": phi, "dphi": d1, "M_aero": M_aero, "M_wing": M_wing, "T_crank": T,
            "mu": mu, "freq": f, "omega_crank": w, "inertia": I}


def motor_point(T_crank, omega_crank, v_batt=7.4):
    N = P.GEAR_RATIO
    eta_g = P.GEAR_EFF_STAGE ** 2
    T_m = np.where(T_crank > 0, T_crank / (N * eta_g), T_crank * eta_g / N)
    w_m = omega_crank * N
    I = T_m / P.MOTOR_KT + np.sign(T_m) * 0.0 + P.MOTOR_I0_A
    emf = w_m * P.MOTOR_KT
    V = emf + I * P.MOTOR_R_OHM
    P_in = np.maximum(V * I, 0.0)
    return {"T_m": T_m, "I": I, "V": V, "P_motor_in": P_in, "w_m": w_m, "emf": emf,
            "rpm": w_m * 60 / (2 * math.pi), "duty": V / v_batt}


def speed_ripple(T_crank, theta, omega, inertia_total):
    """Relative crank-speed ripple from the energy swing of the torque ripple."""
    dT = T_crank - T_crank.mean()
    E = np.cumsum(dT) * (theta[1] - theta[0])
    return float((E.max() - E.min()) / (inertia_total * omega ** 2))


def lewis(Ft, m, face, z, v):
    Kv = (BARTH_A + v) / BARTH_A
    return Ft * Kv / (face * m * LEWIS_Y[z])


def gear_stresses(T_crank_both, omega_crank):
    """Tooth bending stresses (MPa) at a given crank torque (both wings)."""
    N1 = P.Z_STAGE1 / P.Z_MOTOR
    N2 = P.Z_OUT / P.Z_PINION2
    eff = P.GEAR_EFF_STAGE
    r_out = P.Z_OUT * P.MOD2 / 2
    r_p2 = P.Z_PINION2 * P.MOD2 / 2
    r_s1 = P.Z_STAGE1 * P.MOD1 / 2
    # stage 2: pinion -> left output gear carries both wings; L -> R mesh carries one wing
    Ft2 = T_crank_both / eff / r_out * 1000.0
    Ft_lr = 0.5 * T_crank_both / r_out * 1000.0
    T_inter = T_crank_both / (N2 * eff)
    Ft1 = T_inter / eff / r_s1 * 1000.0
    v2 = omega_crank * r_out / 1000.0
    v1 = omega_crank * N2 * r_s1 / 1000.0
    return {
        "stage1_Ft_N": Ft1, "stage1_v_m_s": v1,
        "stage1_pinion_MPa": lewis(Ft1, P.MOD1, P.FACE1, P.Z_MOTOR, v1),
        "stage1_gear_MPa": lewis(Ft1, P.MOD1, P.FACE1, P.Z_STAGE1, v1),
        "stage2_Ft_N": Ft2, "stage2_v_m_s": v2,
        "stage2_pinion_MPa": lewis(Ft2, P.MOD2, P.FACE2, P.Z_PINION2, v2),
        "stage2_output_MPa": lewis(Ft2, P.MOD2, P.FACE2, P.Z_OUT, v2),
        "output_LR_mesh_MPa": lewis(Ft_lr, P.MOD2, P.FACE2, P.Z_OUT, v2),
        "inter_shaft_torque_Nm": T_inter,
        "pinion2_bore_r_mm": r_p2,
    }


def analyse(verbose=False) -> dict:
    loads = _load("sim_loads.json")
    I_w = wing_inertia()
    N = P.GEAR_RATIO
    J_rot = P.MOTOR_ROTOR_J * N * N
    out = {"gear_ratio": N, "wing_inertia_kg_m2": I_w, "rotor_inertia_at_crank_kg_m2": J_rot,
           "motor_kv": P.MOTOR_KV, "motor_kt_Nm_A": P.MOTOR_KT, "current_limit_A": I_LIMIT_A}
    # --- cruise wingbeat, with and without the wing inertia, with the optional spring
    cases = {}
    from . import flapspring
    for label, inertia, k in (("cruise, massless wing (= sim)", 0.0, 0.0),
                              ("cruise, real wing inertia, no spring", I_w, 0.0),
                              ("cruise, real wing inertia + flap spring (design)", I_w, None)):
        f = _load("cruise_cycle.json")["freq_mean_Hz"]
        kk = flapspring.k_equivalent() if k is None else k
        c = crank_torque_cycle(inertia=inertia, spring_k=kk, spring_fn=flapspring.moment if k is None else None)
        m = motor_point(c["T_crank"], c["omega_crank"])
        P_mech = c["T_crank"] * c["omega_crank"]
        P_batt = m["P_motor_in"] / P.ESC_EFF
        ripple = speed_ripple(c["T_crank"], c["theta"], c["omega_crank"], J_rot)
        cases[label] = {
            "freq_Hz": c["freq"], "spring_Nm_rad_per_wing": kk,
            "crank_torque_peak_Nm": float(np.abs(c["T_crank"]).max()),
            "crank_torque_mean_Nm": float(c["T_crank"].mean()),
            "crank_power_mean_W": float(P_mech.mean()),
            "motor_rpm": float(m["rpm"]),
            "motor_current_peak_A": float(m["I"].max()), "motor_current_rms_A": float(np.sqrt(np.mean(m["I"] ** 2))),
            "motor_current_mean_A": float(m["I"].mean()),
            "battery_power_mean_W": float(P_batt.mean()),
            "battery_current_mean_A": float(P_batt.mean() / P.BATTERY_V_NOM),
            "duty_at_nominal_V": float(np.max(m["duty"])),
            "speed_ripple_rel": ripple,
            "conrod_force_peak_N": float(np.max(np.abs(c["M_wing"]) / (P.ROCKER_R * 1e-3 * np.sin(c["mu"])))),
        }
    out["cases"] = cases
    base = cases["cruise, real wing inertia + flap spring (design)"]
    # --- endurance (cruise, real wing)
    I_tot = base["battery_current_mean_A"] + AVIONICS_A + SERVO_A_CRUISE
    cap_Ah = P.BATTERY_MAH / 1000 * P.BATTERY_USABLE
    out["cruise_total_current_A"] = I_tot
    out["endurance_cruise_min"] = cap_Ah / I_tot * 60
    # --- top speed check: f_max at the loaded motor
    w_c = 2 * math.pi * P.F_FLAP_CAP
    out["flap_rate_cap_Hz"] = P.F_FLAP_CAP
    out["motor_rpm_at_flap_cap"] = w_c * N * 60 / (2 * math.pi)
    out["motor_no_load_rpm_nominal"] = P.MOTOR_KV * P.BATTERY_V_NOM
    out["motor_no_load_rpm_3v5_per_cell"] = P.MOTOR_KV * 3.5 * P.BATTERY_CELLS
    out["superseded_by"] = "calc/drivetrain_td.py (time-domain, non-constant crank speed): data/drivetrain_td.json"
    # --- peaks of the manoeuvring flights (drive power peak at the frequency then)
    peaks = {}
    for flight in ("agility", "gust"):
        L = loads[flight]
        f = L["freq_effective_range_Hz"][1]
        w = 2 * math.pi * f
        T_aero = L["drive_power_both_peak_W"] / w
        # wing inertia torque peak at that frequency (kinematics at A = 35 deg)
        th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
        phi = np.unwrap(linkage.solve(th)[0])
        d1 = np.gradient(phi, th)
        d2 = np.gradient(d1, th)
        T_in = float(np.max(np.abs(2 * I_w * d2 * d1))) * w * w
        T_pk = T_aero + T_in                      # conservative: peaks assumed to coincide
        T_lim = P.MOTOR_KT * (I_LIMIT_A - P.MOTOR_I0_A) * N * P.GEAR_EFF_STAGE ** 2
        peaks[flight] = {"freq_Hz": f, "aero_crank_torque_Nm": T_aero, "inertia_crank_torque_Nm": T_in,
                         "demand_peak_Nm": T_pk, "current_limited_peak_Nm": min(T_pk, T_lim),
                         "motor_current_for_demand_A": T_pk / (N * P.GEAR_EFF_STAGE ** 2) / P.MOTOR_KT + P.MOTOR_I0_A,
                         "mean_drive_power_W": L["drive_power_both_mean_W"]}
    out["peaks"] = peaks
    T_lim = P.MOTOR_KT * (I_LIMIT_A - P.MOTOR_I0_A) * N * P.GEAR_EFF_STAGE ** 2
    out["crank_torque_at_current_limit_Nm"] = T_lim
    out["crank_torque_at_clutch_slip_Nm"] = P.CLUTCH["slip_torque_crank_Nm"]
    out["barth_A"] = BARTH_A
    # --- gear stresses: cruise peak and current-limit torque (the design case)
    out["gears_cruise_peak"] = gear_stresses(base["crank_torque_peak_Nm"], 2 * math.pi * base["freq_Hz"])
    out["gears_current_limit"] = gear_stresses(min(T_lim, P.CLUTCH["slip_torque_crank_Nm"]),
                                               2 * math.pi * P.F_FLAP_CAP)
    out["allowables_MPa"] = ALLOW_MPA

    def sf(case):
        g = out[case]
        return {
            "stage1_pinion (steel)": ALLOW_MPA["steel (hardened pinion)"] / g["stage1_pinion_MPa"],
            "stage1_gear (POM)": ALLOW_MPA["POM (moulded)"] / g["stage1_gear_MPa"],
            "stage1_gear (PETG print)": ALLOW_MPA["PETG (printed, 100 %)"] / g["stage1_gear_MPa"],
            "stage2_pinion (steel)": ALLOW_MPA["steel (hardened pinion)"] / g["stage2_pinion_MPa"],
            "output_gear (POM)": ALLOW_MPA["POM (moulded)"] / g["stage2_output_MPa"],
            "output_gear (PA-CF print)": ALLOW_MPA["PA-CF (printed, 100 %)"] / g["stage2_output_MPa"],
            "output_gear (PETG print)": ALLOW_MPA["PETG (printed, 100 %)"] / g["stage2_output_MPa"],
        }
    out["safety_factors_cruise_peak"] = sf("gears_cruise_peak")
    out["safety_factors_current_limit"] = sf("gears_current_limit")
    if verbose:
        print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    r = analyse(verbose=True)
    (DATA / "drivetrain.json").write_text(json.dumps(r, indent=1, default=float))
