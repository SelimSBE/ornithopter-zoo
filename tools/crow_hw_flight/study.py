"""The three-phase flight study of the crow-hardware candidate model.

    PYTHONPATH=. python tools/crow_hw_flight/study.py --trims DIR --out DIR [--phase takeoff|cruise|fullspeed|all]

DIR (``--trims``) holds the trim.py results ``trim_<aero>_<tip>.json``.
Every flight is run for both aero models (quasi-steady, unsteady), both
tips (ideal feathering, as-built outer blades) and two masses (0.75 kg and
+30 g), in parallel processes. Each flight's time history goes to
``<out>/runs/<name>.npz`` and its summary to ``<out>/summary_<phase>.json``.

Phases
------
takeoff    hand launch from 1.8 m at 0 (a drop), 4, 6, 8 and 10 m/s, thrown
           level, 15 deg and 30 deg up, flap rate capped at 5.6 Hz or a
           7.5 Hz burst; 10 s each. Plus the ground case: on a stand (that can
           push up but not hold down), from rest, full 7.5 Hz, 5 s.
cruise     25 s level flight at 10 m/s and at the best-endurance speed, a
           1.5 m/s vertical gust at 8 s and a 2 m/s head gust at 15 s.
fullspeed  25 s at full throttle (flap rate at the 5.6 Hz cap, and at the
           7.5 Hz burst; the drive's 110 W air-power limit applies) holding
           height; the speed it settles at is the maximum level speed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcrow as H  # noqa: E402

AEROS = ("quasi_steady", "unsteady")
TIPS = ("ideal", "asbuilt")
MASSES = (0.75, 0.78)
RELEASE_Z = 1.8
BIAS = -6.0          # wing incidence used for the trim tables (power is flat in it)


def tables(trim_dir: Path) -> dict:
    """Controller trim table per (aero, tip). The as-built quasi-steady wing
    has no level trim at all, so it flies with the ideal wing's table."""
    out = {}
    for aero, tip in itertools.product(AEROS, TIPS):
        rows = []
        for f in (trim_dir / f"trim_{aero}_{tip}.json",
                  trim_dir / f"trim_{aero}_{tip}_fast.json"):
            if f.is_file():
                rows += [r for r in json.loads(f.read_text()) if "error" not in r]
        tab = H.trim_table(rows, BIAS)
        out[(aero, tip)] = tab if len(tab["V"]) >= 4 else None
    for aero in AEROS:
        if out[(aero, "asbuilt")] is None:
            out[(aero, "asbuilt")] = out[(aero, "ideal")]
    return out


def best_endurance_speed(tab) -> float:
    V, P = np.array(tab["V"]), np.array(tab["p_air"])
    i = int(np.argmin(P))
    lo, hi = max(0, i - 2), min(len(V), i + 3)
    c = np.polyfit(V[lo:hi], P[lo:hi], 2)
    v = -c[1] / (2 * c[0]) if c[0] > 0 else V[i]
    return float(np.clip(v, V[lo], V[hi - 1]))


def interp(tab, key, v):
    return float(np.interp(v, tab["V"], tab[key]))


# --- jobs ------------------------------------------------------------------------------

def takeoff_jobs(tabs):
    jobs = []
    for aero, tip, mass, cap in itertools.product(AEROS, TIPS, MASSES, (5.6, 7.5)):
        tab = tabs[(aero, tip)]
        for v0, ang in itertools.product((0.0, 4.0, 6.0, 8.0, 10.0), (0.0, 15.0, 30.0)):
            if v0 == 0.0 and ang:
                continue
            a = math.radians(ang)
            jobs.append(dict(
                name=f"takeoff_{aero}_{tip}_{int(mass * 1000)}g_cap{cap}_v{v0:g}_a{ang:g}",
                phase="takeoff", aero=aero, tip=tip, mass=mass, cap=cap, v0=v0, angle=ang,
                trim=tab, task=dict(mode="launch", v_cmd=9.0, f_cap=cap, climb=3.0),
                pos=(0.0, 0.0, RELEASE_Z), vel=(v0 * math.cos(a), 0.0, v0 * math.sin(a)),
                pitch_deg=ang + 5.0, duration=10.0))
    for aero, tip in itertools.product(AEROS, TIPS):
        jobs.append(dict(name=f"ground_{aero}_{tip}_750g", phase="ground", aero=aero, tip=tip,
                         mass=0.75, trim=tabs[(aero, tip)],
                         task=dict(mode="thrust", freq=7.5), pos=(0.0, 0.0, 0.45),
                         vel=(0.0, 0.0, 0.0), pitch_deg=10.0, duration=5.0, stand=True))
    return jobs


GUSTS = [(8.0, 1.0, (0.0, 0.0, 1.5)), (15.0, 1.0, (-2.0, 0.0, 0.0))]


def cruise_jobs(tabs):
    jobs = []
    for aero, tip, mass in itertools.product(AEROS, TIPS, MASSES):
        tab = tabs[(aero, tip)]
        v_be = best_endurance_speed(tab)
        for label, v in (("vbe", v_be), ("v10", 10.0)):
            jobs.append(dict(name=f"cruise_{aero}_{tip}_{int(mass * 1000)}g_{label}",
                             phase="cruise", aero=aero, tip=tip, mass=mass, v=v, label=label,
                             trim=tab, task=dict(mode="cruise", v_cmd=v, f_cap=H.F_CAP),
                             pos=(0.0, 0.0, 30.0), vel=(v, 0.0, 0.0),
                             pitch_deg=interp(tab, "pitch_deg", v), duration=25.0, gusts=GUSTS))
    return jobs


def fullspeed_jobs(tabs):
    jobs = []
    for aero, tip, mass, cap in itertools.product(AEROS, TIPS, MASSES, (5.6, 7.5)):
        tab = tabs[(aero, tip)]
        v0 = 12.0
        jobs.append(dict(name=f"fullspeed_{aero}_{tip}_{int(mass * 1000)}g_cap{cap}",
                         phase="fullspeed", aero=aero, tip=tip, mass=mass, cap=cap,
                         trim=tab, task=dict(mode="fullspeed", v_cmd=30.0, f_cap=cap),
                         pos=(0.0, 0.0, 30.0), vel=(v0, 0.0, 0.0),
                         pitch_deg=interp(tab, "pitch_deg", v0), duration=25.0))
    return jobs


# --- summaries -------------------------------------------------------------------------

def _mean(o, key, t0, t1):
    m = (o["t"] >= t0) & (o["t"] <= t1)
    return float(np.mean(o[key][m])) if m.any() else float("nan")


def summarize(job, o) -> dict:
    t = o["t"]
    s = {k: job[k] for k in ("name", "phase", "aero", "tip", "mass") if k in job}
    s.update(t_end=float(t[-1]), crashed=bool(o["crashed"]))
    ph = job["phase"]
    if ph == "takeoff":
        z = o["z"]
        hit = bool(o["crashed"] or z.min() <= 0.06)
        last = (t >= t[-1] - 3.0)
        vz_end = float(np.mean(o["vz"][last])) if not hit else float("nan")
        s.update(cap=job["cap"], v0=job["v0"], angle=job["angle"], ground_hit=hit,
                 t_ground=float(t[np.argmax(z <= 0.06)]) if hit and (z <= 0.06).any() else
                 (float(t[-1]) if hit else None),
                 z_min=float(z.min()), height_lost=float(max(0.0, RELEASE_Z - z.min())),
                 t_z_min=float(t[int(np.argmin(z))]), z_end=float(z[-1]),
                 climb_rate_end=vz_end, airspeed_end=_mean(o, "airspeed", t[-1] - 3, t[-1]),
                 freq_end=_mean(o, "freq", t[-1] - 3, t[-1]),
                 p_air_mean=float(np.mean(o["p_air"])),
                 sustained=bool((not hit) and t[-1] >= 9.99 and vz_end > 0.1
                                and z[-1] > RELEASE_Z))
        s["p_batt_mean"] = H.battery_power(s["p_air_mean"])
    elif ph == "ground":
        gain = o["z"] - job["pos"][2]
        s.update(z_max_gain=float(gain.max()),
                 airborne_frac=float(1.0 - np.mean(o["on_stand"])),
                 lifted=bool(gain.max() > 0.10 or gain[-1] > 0.05),
                 p_air_mean=float(np.mean(o["p_air"][t > 1.0])),
                 freq_mean=float(np.mean(o["freq"][t > 1.0])))
    else:
        win = (t[-1] - 5.0, t[-1])     # last 5 s (cruise: after both gusts)
        p_air = _mean(o, "p_air", *win)
        s.update({k: job[k] for k in ("v", "label", "cap") if k in job})
        s.update(airspeed=_mean(o, "airspeed", *win), freq=_mean(o, "freq", *win),
                 pitch_deg=math.degrees(_mean(o, "pitch", *win)),
                 elevator_deg=math.degrees(_mean(o, "elevator", *win)),
                 bias_deg=math.degrees(_mean(o, "bias", *win)),
                 vz=_mean(o, "vz", *win), p_air=p_air, p_batt=H.battery_power(p_air),
                 z_start=float(o["z"][0]), z_end=float(o["z"][-1]))
        s["endurance_min"] = H.endurance_min(s["p_batt"])
        if ph == "cruise":
            m = t >= 3.0
            s.update(z_dev_max=float(np.max(np.abs(o["z"][m] - o["z"][0]))),
                     pitch_dev_max_deg=math.degrees(float(np.max(np.abs(
                         o["pitch"][m] - _mean(o, "pitch", *win))))),
                     roll_max_deg=math.degrees(float(np.max(np.abs(o["roll"][m])))),
                     v_dev_max=float(np.max(np.abs(o["airspeed"][m] - job["v"]))),
                     level=bool(abs(o["z"][-1] - o["z"][0]) < 2.0 and not o["crashed"]),
                     sink_rate=float(-(o["z"][-1] - o["z"][int(3 / (t[1] - t[0]))]) / (t[-1] - 3.0)))
        else:
            s.update(level=bool(abs(s["vz"]) < 0.3 and abs(o["z"][-1] - o["z"][0]) < 3.0),
                     pitch_rms_deg=math.degrees(float(np.std(o["pitch"][t > t[-1] - 5]))))
    return s


def run_job(job_and_out):
    job, out = job_and_out
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import flight as F
    t0 = time.time()
    try:
        o = F.fly(job)
    except Exception as err:  # noqa: BLE001
        return {"name": job["name"], "error": repr(err)}
    np.savez_compressed(Path(out) / "runs" / f"{job['name']}.npz",
                        **{k: v for k, v in o.items() if k != "frames"})
    s = summarize(job, o)
    s["wall_s"] = time.time() - t0
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trims", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="all")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="", help="substring filter on job names")
    ap.add_argument("--resummarize", action="store_true",
                    help="rebuild the summaries from the saved runs without flying")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    tabs = tables(Path(a.trims))
    (out / "tables.json").write_text(json.dumps({f"{k[0]}_{k[1]}": v for k, v in tabs.items()},
                                                indent=1))
    makers = {"takeoff": takeoff_jobs, "cruise": cruise_jobs, "fullspeed": fullspeed_jobs}
    phases = list(makers) if a.phase == "all" else [a.phase]
    for ph in phases:
        jobs = [j for j in makers[ph](tabs) if a.only in j["name"]]
        # slow (unsteady) jobs first so the pool drains evenly
        jobs.sort(key=lambda j: (j["aero"] != "unsteady", -j["duration"]))
        print(f"{ph}: {len(jobs)} flights", flush=True)
        if a.resummarize:
            res = []
            for j in jobs:
                f = out / "runs" / f"{j['name']}.npz"
                if f.is_file():
                    o = dict(np.load(f))
                    o["crashed"] = bool(o["crashed"])
                    res.append(summarize(j, o))
        else:
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(run_job, [(j, str(out)) for j in jobs]))
        old = out / f"summary_{ph}.json"
        prev = json.loads(old.read_text()) if (old.is_file() and a.only) else []
        names = {r["name"] for r in res}
        res = [r for r in prev if r["name"] not in names] + res
        old.write_text(json.dumps(res, indent=1))
        bad = [r for r in res if "error" in r]
        print(f"{ph}: done, {len(bad)} errors", flush=True)
        for r in bad[:5]:
            print(r)


if __name__ == "__main__":
    main()
