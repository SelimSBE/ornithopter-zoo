"""Rough conrod force at cruise and full speed (quasi-steady model only).

The flap-hinge moment of the air on each wing is recorded per physics step
with the hardware study's own instrumentation (hardware/crow/calc/simloads.py,
imported read-only; it reproduces the quasi-steady strip forces). The drive
moment per wing is then

    M_drive = (I_wing + I_air) * phi'' + k_spring * (phi - phi_rest) - M_air

with the hardware's wing inertia 0.00287 kg m^2, added air 0.00173 kg m^2,
flap spring 1.99 N m/rad and rest angle -8.6 deg (DESIGN.md 5.5, 10;
cad/params.py), and the conrod force is estimated as M_drive / 25 mm (the
rocker lever). The transmission angle of the crank-rocker is ignored, so
this is an estimate to compare with the 443.7 N gust design load, not a
structural check.

    PYTHONPATH=. python tools/crow_hw_flight/loads.py --trims DIR
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcrow as H  # noqa: E402

I_TOT = 0.002867 + 0.00173
K_SPRING = 1.9866
PHI_REST = math.radians(-8.6)
LEVER = 0.025
AMP = math.radians(35.0)
CONROD_DESIGN_N = 443.7


def run(tab, v, cap, mode, seconds=4.0, tip="ideal"):
    from hardware.crow.calc import simloads
    sys.path.insert(0, str(H.MODEL_DIR))
    from controller import Controller
    spec = H.load_spec()
    sim = H.make_sim(spec, "quasi_steady", tip, record=False)
    pitch = math.radians(float(np.interp(v, tab["V"], tab["pitch_deg"])))
    sim.reset(pos=(0.0, 0.0, 30.0), vel=(v, 0.0, 0.0), euler=(0.0, pitch, 0.0))
    ctrl = Controller(spec, dict(mode=mode, v_cmd=(30.0 if mode == "fullspeed" else v),
                                 f_cap=cap, trim=tab))
    rec = simloads._instrument(sim)
    speeds = []
    for _ in range(int(seconds * spec.control_rate)):
        obs = sim.observe()
        sim.step(ctrl.act(obs))
        speeds.append(float(np.linalg.norm(obs.airspeed)))
    ph = np.array(rec["phase"])
    M_air = np.array(rec["Mflap"])                   # (n, wings)
    n = len(ph)
    keep = slice(n // 2, n)                          # last half
    f = sim.freq
    w = 2 * math.pi * f
    phi = AMP * np.sin(ph)
    phidd = -AMP * w * w * np.sin(ph)
    M_drive = I_TOT * phidd[:, None] + K_SPRING * (phi[:, None] - PHI_REST) - M_air
    return dict(v_start=v, cap=cap, mode=mode, tip=tip, freq=f,
                airspeed_end=float(np.mean(speeds[-50:])),
                M_air_peak=float(np.max(np.abs(M_air[keep]))),
                M_inertia_peak=float(I_TOT * AMP * w * w),
                M_drive_peak=float(np.max(np.abs(M_drive[keep]))),
                conrod_N=float(np.max(np.abs(M_drive[keep])) / LEVER),
                conrod_design_N=CONROD_DESIGN_N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trims", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    trim_dir = Path(a.trims)
    rows = []
    for f in ("trim_quasi_steady_ideal.json", "trim_quasi_steady_ideal_fast.json"):
        p = trim_dir / f
        if p.is_file():
            rows += [r for r in json.loads(p.read_text()) if "error" not in r]
    tab = H.trim_table(rows, -6.0)
    res = [run(tab, 10.0, 5.6, "cruise"), run(tab, 12.2, 5.6, "fullspeed"),
           run(tab, 17.5, 7.5, "fullspeed")]
    for r in res:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
