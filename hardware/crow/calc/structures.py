"""Structural checks and the feather-blade twist springs.

Every check prints load, section property, stress and safety factor
(SF = allowable / stress). Loads are the simulator peaks (data/sim_loads.json,
gust flight unless said) plus the real wing's inertia, which the simulator
does not have; aerodynamic and inertial peaks are added as if they coincided
(conservative). Allowables are ESTIMATES from typical material data.

    python -m hardware.crow.calc.structures      # prints, writes data/structures.json
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..cad import geom as G
from ..cad import params as P

DATA = P.HW / "data"
ALLOW = {  # MPa, estimates (fatigue / knock-down included)
    "CFRP tube (bending)": 400.0,     # pultruded / roll-wrapped, flexural strength ~800-1200
    "steel pin (hardened)": 900.0,    # dowel / silver steel, yield ~1200-1800
    "music wire": 1000.0,             # ~0.5 x UTS (2000-2400 MPa for 0.3-1 mm)
    "PETG print (bearing)": 20.0,
}
E = {"PETG": 1800.0, "steel": 200000.0, "CFRP": 70000.0}
G_STEEL = 79000.0


def tube_Z(od, idd):
    return math.pi * (od ** 4 - idd ** 4) / (32.0 * od)


def _loads():
    return json.loads((DATA / "sim_loads.json").read_text())


def wing_inertial_moment(f_hz, about_r=0.0):
    """Flap-inertia bending moment (N m) at radius about_r of one wing at
    stroke reversal: sum m_i (r_i - about_r) * r_i * A * w^2, A = stroke amp."""
    from . import massbudget
    A = math.radians(P.STROKE_AMP_DEG) * 1.09     # linkage peak (38 deg down) / 35 deg
    w = 2 * math.pi * f_hz
    M = 0.0
    for name, g, (x, y, z) in massbudget._wing_items():
        r = y - P.HINGE_Y
        if r > about_r and "servo" not in name:
            M += g * 1e-3 * (r - about_r) * 1e-3 * r * 1e-3 * A * w * w
    items = {it["name"]: it for it in massbudget.printed_items()}
    for name, n in (("le_panel_arm", 1), ("le_panel_hand", 1), ("spar_splice", 1), ("spar_end_fitting", 1)):
        if name in items:
            it = items[name]
            r = abs(it["positions"][0][1]) - P.HINGE_Y
            if r > about_r:
                M += it["unit_g"] * 1e-3 * (r - about_r) * r * 1e-6 * A * w * w
    for name in ("blade_clip_arm", "blade_clip_hand"):
        if name in items:
            mine = [b for b in G.blades() if b["hand"] == (name == "blade_clip_hand") and not b["socket"]]
            for b in mine:
                if b["clip_r"] > about_r:
                    M += (items[name]["unit_g"] / len(mine) * 1e-3 * (b["clip_r"] - about_r) * b["clip_r"] * 1e-6
                          * A * w * w)
    return M


def blade_aero_moment(about_r, flight="gust"):
    F = _loads()[flight]["blade_normal_force_max_N"]
    return sum(f * max(b["rc"] - about_r, 0.0) * 1e-3 for f, b in zip(F, G.blades()))


def twist_springs():
    """Passive feather (twist) stiffness per blade and the music-wire
    torsion spring that provides it.

    Target: the simulator prescribes a feathering amplitude
    gain(r) * feather_amp (20 deg) about the blade axis. A blade free to
    pivot on the spar against a spring k twists by M/k under its pitching
    moment M; choose k_i = M_i / (gain_i * feather_amp), with M_i the CRUISE
    peak pitching moment of strip i about the spar line (simloads CP model,
    an estimate). Spring: a helical torsion spring of music wire wound
    round the spar beside the clip, one leg in the clip tab, the other in
    the leading-edge panel:  k = E d^4 / (64 D n)  [N mm/rad],
    stress = Kb 32 M / (pi d^3), Kb = 1.1, at 1.5 x the design twist.
    Choose the smallest standard wire with n >= 1.5 coils and stress below
    the allowable.
    """
    L = _loads()
    M = L["free"]["blade_pitch_moment_max_Nm"]
    out = []
    for b, m in zip(G.blades(), M):
        dt = math.radians(b["gain"] * P.FEATHER_AMP_DEG)
        k = m * 1000.0 / dt                        # N mm / rad
        if b["socket"]:                            # no spring: the quill's own bending + torsion (structural.py)
            out.append({"blade": b["index"], "mount": "socket", "gain": b["gain"],
                        "twist_amp_deg": math.degrees(dt), "M_cruise_peak_Nm": m, "k_Nmm_rad": k,
                        "wire_d_mm": None, "wire_d_strength_min_mm": None, "coil_mean_d_mm": None,
                        "coils": None, "coil_length_mm": None, "stop_deg": None,
                        "stress_at_stop_MPa": None, "stress_at_1p5x_MPa": None})
            continue
        spar = P.HAND_SPAR[0] if b["hand"] else P.ARM_SPAR[0]
        sizes = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
        best = None
        for i, d in enumerate(sizes):
            D = spar + 1.0 + d
            n = E["steel"] * d ** 4 / (64 * D * k)
            sig = 1.1 * 32 * (k * P.TWIST_STOP_FACTOR * dt) / (math.pi * d ** 3)
            if n >= 1.5 and sig <= ALLOW["music wire"]:
                d_min = d
                # F8: one wire step up (TWIST_WIRE_STEP_MM) for fatigue margin; same k -> more coils
                d = round(d + P.TWIST_WIRE_STEP_MM, 2)
                D = spar + 1.0 + d
                n = E["steel"] * d ** 4 / (64 * D * k)
                sig = 1.1 * 32 * (k * P.TWIST_STOP_FACTOR * dt) / (math.pi * d ** 3)
                best = (d, D, n, sig, d_min)
                break
        out.append({"blade": b["index"], "mount": "clip", "gain": b["gain"], "twist_amp_deg": math.degrees(dt),
                    "M_cruise_peak_Nm": m, "k_Nmm_rad": k,
                    "wire_d_mm": best[0] if best else None, "wire_d_strength_min_mm": best[4] if best else None,
                    "coil_mean_d_mm": best[1] if best else None,
                    "coils": best[2] if best else None,
                    "coil_length_mm": (best[2] + 1) * best[0] if best else None,
                    "stop_deg": P.TWIST_STOP_FACTOR * math.degrees(dt),
                    "stress_at_stop_MPa": best[3] if best else None,
                    "stress_at_1p5x_MPa": best[3] if best else None})
    return out


def analyse(verbose=False) -> dict:
    L = _loads()
    f_pk = 7.0
    res = {}
    # 1. arm spar at the outboard yoke bearing (r = 24.5 mm)
    r_b = G.SPAR_BEARING_Y[1] - P.HINGE_Y + G.SPAR_BEARING[1]
    Ma = blade_aero_moment(r_b)
    Mi = wing_inertial_moment(f_pk, r_b)
    Z = tube_Z(*P.ARM_SPAR)
    s = (Ma + Mi) * 1000 / Z
    res["arm_spar_root"] = {"r_mm": r_b, "M_aero_Nm": Ma, "M_inertia_Nm": Mi, "Z_mm3": Z,
                            "stress_MPa": s, "SF": ALLOW["CFRP tube (bending)"] / s}
    # torsion on the arm spar from the incidence servo (spar pitch moment)
    Mt = L["gust"]["spar_pitch_moment_max_Nm"]
    Jp = math.pi * (P.ARM_SPAR[0] ** 4 - P.ARM_SPAR[1] ** 4) / 32
    tau = Mt * 1000 * (P.ARM_SPAR[0] / 2) / Jp
    res["arm_spar_torsion"] = {"T_Nm": Mt, "tau_MPa": tau, "SF": 0.5 * ALLOW["CFRP tube (bending)"] / tau}
    # 2. hand spar at the splice mouth (first pass: the simulated crow's bending moment at its
    #    wrist station, from sim_loads.json, + flap inertia; calc/structural.py has the full check)
    r_w = P.WRIST_R + P.SPLICE["hand_socket"]
    Mw = L["gust"]["wrist_bending_max_Nm"]
    Miw = wing_inertial_moment(f_pk, r_w)
    Zh = tube_Z(*P.HAND_SPAR)
    s = (Mw + Miw) * 1000 / Zh
    res["hand_spar_splice"] = {"M_aero_Nm": Mw, "M_inertia_Nm": Miw, "Z_mm3": Zh, "stress_MPa": s,
                               "SF": ALLOW["CFRP tube (bending)"] / s}
    # 4. conrod force: wing moment / (lever * sin(transmission angle))
    from . import linkage
    th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    mu = linkage.solve(th)[1]
    sin_mu_min = float(np.min(np.sin(mu)))
    M_wing_pk = L["gust"]["flap_moment_max_Nm"] + wing_inertial_moment(f_pk, 0.0)
    Fc = M_wing_pk / (P.ROCKER_R * 1e-3 * sin_mu_min)
    x0, x1 = P.GEARBOX_X["conrod"]
    t, w = x1 - x0, 8.0
    I_min = min(w * t ** 3, t * w ** 3) / 12
    Pcr = math.pi ** 2 * E["PETG"] * I_min / P.CONROD_B ** 2
    res["conrod"] = {"F_peak_N": Fc, "M_wing_peak_Nm": M_wing_pk, "sin_mu_min": sin_mu_min,
                     "section_mm": [w, t], "P_euler_N": Pcr, "SF_buckling": Pcr / Fc,
                     # eye net section: 12 mm eye (r 6) minus the 7 mm 683ZZ bore, t thick
                     # (was (8 - 3) x t: shank width and a 3 mm hole; corrected in STRUCTURAL.md)
                     "tension_stress_MPa": Fc / ((12.0 - 7.0) * t)}
    # 5. crank pin (3 mm steel, cantilever from the gear boss to the conrod bearing centre)
    lever = (x0 + 0.5 * t) - (P.GEARBOX_X["stage2"][1] + 0.5)
    Mp = Fc * lever
    sp = 32 * Mp / (math.pi * 3.0 ** 3)
    res["crank_pin"] = {"F_N": Fc, "lever_mm": lever, "stress_MPa": sp, "SF": ALLOW["steel pin (hardened)"] / sp}
    # 6. output axle (5 mm steel, cantilever from the front plate; load at the gear centre)
    from . import drivetrain
    T_lim = drivetrain.analyse()["crank_torque_at_current_limit_Nm"]
    Ft = T_lim / (P.Z_OUT * P.MOD2 / 2e3)
    Fr = Ft * math.tan(math.radians(20))
    Fax = math.hypot(Fc + Ft, Fr)
    lev = 0.5 * (P.GEARBOX_X["stage2"][1] - P.GEARBOX_X["stage2"][0]) + 1.0
    sa = 32 * Fax * lev / (math.pi * P.SHAFT_D ** 3)
    res["output_axle"] = {"F_N": Fax, "lever_mm": lev, "stress_MPa": sa, "SF": ALLOW["steel pin (hardened)"] / sa}
    # 7. flap hinge stubs (5 mm), each carrying half the wing's lift + conrod reaction
    lift_pk = sum(L["gust"]["blade_normal_force_max_N"]) + 0.0
    Fs = 0.5 * math.hypot(lift_pk + Fc, 0.0)
    ss = 32 * Fs * 4.0 / (math.pi * G.STUB_D ** 3)
    res["hinge_stub"] = {"F_N": Fs, "lever_mm": 4.0, "stress_MPa": ss, "SF": ALLOW["steel pin (hardened)"] / ss}
    res["twist_springs"] = twist_springs()
    res["allowables_MPa"] = ALLOW
    if verbose:
        print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = analyse(verbose=True)
    (DATA / "structures.json").write_text(json.dumps(r, indent=1, default=float))
