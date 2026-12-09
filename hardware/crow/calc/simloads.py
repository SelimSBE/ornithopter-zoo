"""Fly the simulated crow with its own controller and log what the
mechanism must deliver: command ranges, wing angles and rates, aerodynamic
hinge moments and drive power, wrist moments, per-blade loads.

    python -m hardware.crow.calc.simloads        # ~70 s of CPU, writes data/

Three flights: ``free`` (10 s level cruise at 9 m/s, the design point),
``agility`` (20 s slalom, hardest manoeuvring) and ``gust`` (seed 1 of the
gust challenge until it leaves the radius, the power-limited envelope).

Instrumentation only wraps the engine's own functions (no physics is
changed): per physics step it recomputes the strip forces exactly as
``AeroModel.wrench`` does and keeps them with the strip geometry.

Outputs:
  data/sim_loads.json      command ranges and peak loads per flight
  data/cruise_cycle.json   cruise quantities binned over one wingbeat
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from ..cad import params as P

DATA = P.HW / "data"
BINS = 72
CP_BASE, CP_SLOPE = 0.25, 0.20     # x_cp / c = 0.25 + 0.20 |sin alpha|  (estimate)


def _instrument(sim):
    """Wrap the engine of one Simulation; returns the record dict."""
    from ornizoo import aero as aero_mod

    am, kin = sim.aero, sim.kin
    W, S = kin.n_wings, kin.n_strips
    store = {}
    rec = {k: [] for k in ("phase", "fold", "Mflap", "phid", "Mwrist", "Mbend_wrist",
                           "Mpitch", "Fn", "acc_n", "power", "cmd")}
    o_geom, o_prepare, o_wrench = kin.strip_geometry, am.prepare, am.wrench

    def strip_geometry(phases, cmds, fold):
        geo = o_geom(phases, cmds, fold)
        store.update(phases=np.asarray(phases), cmds=np.asarray(cmds), fold=np.asarray(fold),
                     span=geo["span"], wrist=geo["wrist"], hand_span=geo["hand_span"])
        return geo

    def prepare(chord, normal, pos, vel, area_factor, deflections, tail_fan):
        store.update(chord=chord, normal=normal, pos=pos, vel=vel)
        return o_prepare(chord, normal, pos, vel, area_factor, deflections, tail_fan)

    prev = {"vel": None}

    def wrench(plan, step, x, dt=0.0):
        res = o_wrench(plan, step, x, dt)
        if "chord" not in store:      # wind_tunnel-free path never happens in flight
            return res
        N, nw = am.n, W * S
        u = np.dot(plan.velocity[step], x)
        u_c, u_n = u[:N], u[N:]
        if am.plain:
            f_c, f_n = aero_mod.plate_force(u_c, u_n, am.k_lift, am.k_drag0, am.k_drag_extra)
        else:
            f_c, f_n = am._general(u_c, u_n, dt)
        a = plan.area[step][:nw]
        fc = (f_c[:nw] * a).reshape(W, S)
        fn = (f_n[:nw] * a).reshape(W, S)
        c, n = store["chord"][step], store["normal"][step]
        p, v = store["pos"][step], store["vel"][step]
        F = fc[..., None] * c + fn[..., None] * n
        side = kin.side
        # shoulder: flap axis k = side * x (stroke plane 90 deg); moment of the
        # air on the wing about +k, and the drive power -M . phid
        k = side[:, None] * np.array([1.0, 0.0, 0.0])
        r = p - kin.root[:, None, :]
        Mflap = (np.cross(r, F).sum(1) * k).sum(-1)
        span = store["span"][step]
        e_phi = np.cross(k, span)                        # d span / d phi
        phid = ((v[:, 0, :] * e_phi).sum(-1)) / np.maximum(kin.strip_r[:, 0], 1e-9)
        # wrist: hand strips about the wrist, axis = wing-plane normal (fold
        # torque) and axis parallel to k (spar bending at the wrist)
        wr = store["wrist"][step]
        hand = kin.hand
        rh = p - wr[:, None, :]
        Mh = (np.cross(rh, F) * hand[..., None]).sum(1)
        nh = (n * hand[..., None]).sum(1)
        nh /= np.linalg.norm(nh, axis=-1, keepdims=True)
        Mwrist = (Mh * nh).sum(-1)
        Mbend_w = (Mh * k).sum(-1)
        # blade pitch moment about the spar (pivot at SPAR_FRAC behind the LE);
        # feather rotation axis k_theta = -side * span (see module doc of
        # ornizoo/kinematics.py: d c/d theta = n)
        chord_len = kin.strip_chord_len                 # (W,S) m
        alpha = np.arctan2(u_n[:nw], -u_c[:nw]).reshape(W, S)
        x_cp = CP_BASE + CP_SLOPE * np.abs(np.sin(alpha))
        arm_cp = ((P.SIM_AXIS_FRAC - x_cp) - (P.SIM_AXIS_FRAC - P.SPAR_FRAC)) * chord_len
        # (cp - pivot) along c_hat; moment = (arm c) x F . k_theta
        s_strip = np.where(hand[..., None], store["hand_span"][step][:, None, :], span[:, None, :])
        k_th = -side[:, None, None] * s_strip
        Mpitch = (np.cross(arm_cp[..., None] * c, F) * k_th).sum(-1)
        rec["phase"].append(float(store["phases"][step]))
        rec["fold"].append(store["fold"][step].copy())
        rec["cmd"].append(store["cmds"][step].copy())
        rec["Mflap"].append(Mflap)
        rec["phid"].append(phid)
        rec["Mwrist"].append(Mwrist)
        rec["Mbend_wrist"].append(Mbend_w)
        rec["Mpitch"].append(Mpitch)
        rec["Fn"].append(fn)
        # strip acceleration along the strip normal (for blade inertia)
        if prev["vel"] is None:
            acc = np.zeros((W, S))
        else:
            acc = (((v - prev["vel"]) / sim.dt) * n).sum(-1)
        prev["vel"] = v.copy()
        rec["acc_n"].append(acc)
        rec["power"].append(res[1])
        return res

    kin.strip_geometry, am.prepare, am.wrench = strip_geometry, prepare, wrench
    return rec


def fly(name: str, duration: float):
    from ornizoo.challenges import make_episode
    from ornizoo.challenges.common import EpisodeRunner
    from ornizoo.loader import load_model

    entry = load_model(P.ROOT / "models" / "crow")
    ep = make_episode(entry.spec, name)
    if name == "gust":
        from ornizoo.challenges import gust
        ep = gust.episode(entry.spec, seed=gust.SEEDS[0])
    ep.duration = min(ep.duration, duration)
    runner = EpisodeRunner(entry, ep, record=True)
    rec = _instrument(runner.sim)
    t0 = time.time()
    for _ in range(round(ep.duration * entry.spec.control_rate)):
        if runner.step():
            break
    out = {k: np.array(v) for k, v in rec.items()}
    out["t_end"] = runner.sim.t
    out["mean_power"] = runner.sim.mean_power
    out["dt"] = runner.sim.dt
    out["wall_s"] = time.time() - t0
    out["log_freq"] = runner.sim.log.freq
    out["log_vel"] = runner.sim.log.vel
    return out, entry.spec


def peaks(d, spec) -> dict:
    from ornizoo.controller import COMMAND_FIELDS
    deg = 180.0 / math.pi
    skip = int(round(0.2 / d["dt"]))          # first 0.2 s: finite differences start up
    d = {k: (v[skip:] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(d["phase"]) else v)
         for k, v in d.items()}
    cmd = d["cmd"]
    ranges = {}
    for i, f in enumerate(COMMAND_FIELDS):
        conv = 1.0 if f in ("freq", "tail_fan") else deg
        lo, hi = float(cmd[:, i].min() * conv), float(cmd[:, i].max() * conv)
        if abs(lo) + abs(hi) > 1e-9:
            ranges[f] = [round(lo, 3), round(hi, 3)]
    dt = d["dt"]
    rate = np.abs(np.diff(cmd, axis=0)) / dt
    rates = {f: round(float(np.percentile(rate[:, i], 99.9) * (1 if f in ("freq", "tail_fan") else deg)), 2)
             for i, f in enumerate(COMMAND_FIELDS) if f in ranges}
    fold_rate = np.abs(np.diff(d["fold"], axis=0)) / dt
    Pdrive = -(d["Mflap"] * d["phid"])          # per wing, W
    from ornizoo.controller import CommandIndex as C
    amp_diff = np.abs(cmd[:, C.STROKE_AMP_DIFF])
    return {
        "t_end_s": round(float(d["t_end"]), 2),
        "mean_aero_power_W": round(float(d["mean_power"]), 3),
        "command_ranges": ranges,                            # deg (freq Hz, tail_fan -)
        "command_rate_p999": rates,                          # deg/s after the engine's filter
        "stroke_amp_diff_active_frac": round(float(np.mean(amp_diff > math.radians(0.5))), 4),
        "phid_max_deg_s": round(float(np.abs(d["phid"]).max() * deg), 1),
        "flap_moment_max_Nm": round(float(np.abs(d["Mflap"]).max()), 4),
        "flap_moment_rms_Nm": round(float(np.sqrt(np.mean(d["Mflap"] ** 2))), 4),
        "drive_power_per_wing_peak_W": round(float(Pdrive.max()), 2),
        "drive_power_both_mean_W": round(float(Pdrive.sum(1).mean()), 3),
        "drive_power_both_peak_W": round(float(Pdrive.sum(1).max()), 2),
        "drive_power_both_min_W": round(float(Pdrive.sum(1).min()), 2),
        "fold_max_deg": round(float(d["fold"].max() * deg), 2),
        "fold_rate_max_deg_s": round(float(fold_rate.max() * deg), 1),
        "wrist_fold_moment_max_Nm": round(float(np.abs(d["Mwrist"]).max()), 4),
        "wrist_bending_max_Nm": round(float(np.abs(d["Mbend_wrist"]).max()), 4),
        "blade_normal_force_max_N": [round(float(x), 3) for x in np.abs(d["Fn"]).max(axis=(0, 1))],
        "blade_pitch_moment_max_Nm": [round(float(x), 4) for x in np.abs(d["Mpitch"]).max(axis=(0, 1))],
        "spar_pitch_moment_max_Nm": round(float(np.abs(d["Mpitch"].sum(-1)).max()), 4),
        "spar_pitch_moment_rms_Nm": round(float(np.sqrt(np.mean(d["Mpitch"].sum(-1) ** 2))), 4),
        "freq_effective_range_Hz": [round(float(d["log_freq"].min()), 3), round(float(d["log_freq"].max()), 3)],
    }


def cycle(d) -> dict:
    """Bin the cruise flight over the wingbeat phase (left wing)."""
    ph = np.mod(d["phase"], 2 * math.pi)
    idx = np.minimum((ph / (2 * math.pi) * BINS).astype(int), BINS - 1)
    skip = len(ph) // 5                      # drop the first 2 s (settling)
    idx = idx[skip:]

    def b(x):
        x = np.asarray(x)[skip:]
        return [np.mean(x[idx == i], axis=0).tolist() for i in range(BINS)]

    Pdrive = -(d["Mflap"] * d["phid"])
    return {
        "phase_deg": [(i + 0.5) * 360.0 / BINS for i in range(BINS)],
        "Mflap_Nm": b(d["Mflap"][:, 0]),
        "phid_rad_s": b(d["phid"][:, 0]),
        "Pdrive_both_W": b(Pdrive.sum(1)),
        "fold_rad": b(d["fold"][:, 0]),
        "Mwrist_Nm": b(d["Mwrist"][:, 0]),
        "Mpitch_Nm": b(d["Mpitch"][:, 0, :]),          # (bins, strips)
        "acc_n_m_s2": b(d["acc_n"][:, 0, :]),
        "Fn_N": b(d["Fn"][:, 0, :]),
        "freq_mean_Hz": float(np.mean(d["log_freq"][len(d["log_freq"]) // 5:])),
        "speed_mean_m_s": float(np.mean(np.linalg.norm(d["log_vel"][len(d["log_vel"]) // 5:], axis=1))),
    }


def main():
    DATA.mkdir(exist_ok=True)
    result, cyc = {"cp_model": f"x_cp/c = {CP_BASE} + {CP_SLOPE} |sin(alpha)| (estimate)",
                   "pitch_axis_frac": P.SPAR_FRAC}, None
    for name, dur in (("free", 10.0), ("agility", 20.0), ("gust", 65.0)):
        d, spec = fly(name, dur)
        print(f"{name}: {d['t_end']:.1f} s simulated in {d['wall_s']:.0f} s, mean power {d['mean_power']:.2f} W")
        result[name] = peaks(d, spec)
        if name == "free":
            cyc = cycle(d)
    (DATA / "sim_loads.json").write_text(json.dumps(result, indent=1))
    (DATA / "cruise_cycle.json").write_text(json.dumps(cyc))
    print("wrote", DATA / "sim_loads.json")


if __name__ == "__main__":
    main()
