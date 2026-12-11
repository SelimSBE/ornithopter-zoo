"""Level-flight trim of the crow-hardware candidate model in the wind tunnel.

For an airspeed V, a wing incidence (feather_bias) and a tail fan, solve for
the flap rate f, the body pitch theta (= angle of attack in level flight) and
the elevator so that thrust = drag, lift = weight and the pitch torque is 0
(Newton iterations on wingbeat-averaged forces, finite-difference Jacobian).
Each point is independent, so a grid runs in parallel processes.

    PYTHONPATH=. .venv/Scripts/python tools/crow_hw_flight/trim.py --out trims.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcrow as H  # noqa: E402
from ornizoo.controller import Command  # noqa: E402

DEG = math.pi / 180.0


def residual(spec, x, V, bias, fan, aero, tip):
    f, theta, elev = x
    cmd = Command(freq=f, stroke_amp=35 * DEG, feather_amp=20 * DEG, feather_bias=bias * DEG,
                  elevator=elev, tail_fan=fan, fold=0.0, fold_stroke=0.0)
    F, T, P = H.tunnel(spec, cmd, V, theta, aero, tip)
    W = spec.mass * H.G
    return np.array([F[0] / W, F[2] / W - 1.0, T[1] / (W * 0.05)]), P


def trim_point(V, bias, fan=0.6, aero="quasi_steady", tip="ideal", mass=H.MASS,
               x0=(5.0, 4 * DEG, 5 * DEG), iters=8):
    spec = H.load_spec(mass)
    x = np.array(x0, float)
    steps = np.array([0.15, 1.0 * DEG, 1.0 * DEG])
    lo = np.array([0.5, -15 * DEG, -30 * DEG])
    hi = np.array([H.F_BURST + 2.0, 25 * DEG, 30 * DEG])
    out = {"V": V, "bias_deg": bias, "fan": fan, "aero": aero, "tip": tip, "mass": mass}
    for it in range(iters):
        r, P = residual(spec, x, V, bias, fan, aero, tip)
        if np.max(np.abs(r)) < 0.01:
            break
        J = np.zeros((3, 3))
        for j in range(3):
            dx = np.zeros(3)
            dx[j] = steps[j]
            rj, _ = residual(spec, x + dx, V, bias, fan, aero, tip)
            J[:, j] = (rj - r) / steps[j]
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            break
        # damp large steps
        scale = min(1.0, 1.5 / max(1e-9, abs(step[0])), (6 * DEG) / max(1e-9, abs(step[1])),
                    (10 * DEG) / max(1e-9, abs(step[2])))
        x = np.clip(x + scale * step, lo, hi)
    else:
        r, P = residual(spec, x, V, bias, fan, aero, tip)
    out.update(freq=float(x[0]), pitch_deg=float(x[1] / DEG), elevator_deg=float(x[2] / DEG),
               p_air=float(P), p_batt=H.battery_power(P), residual=[float(v) for v in r],
               converged=bool(np.max(np.abs(r)) < 0.02), iters=it + 1)
    out["endurance_min"] = H.endurance_min(out["p_batt"])
    return out


def _run(args):
    try:
        return trim_point(*args)
    except Exception as err:  # noqa: BLE001
        return {"args": list(map(str, args)), "error": repr(err)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", default="6,7,8,9,10,11,12,13,14")
    ap.add_argument("--biases", default="-14,-10,-6,-2")
    ap.add_argument("--fan", type=float, default=0.6)
    ap.add_argument("--aero", default="quasi_steady")
    ap.add_argument("--tip", default="ideal")
    ap.add_argument("--mass", type=float, default=H.MASS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    speeds = [float(v) for v in a.speeds.split(",")]
    biases = [float(v) for v in a.biases.split(",")]
    jobs = [(V, b, a.fan, a.aero, a.tip, a.mass) for V, b in itertools.product(speeds, biases)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_run, jobs))
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in res:
        if "error" in r:
            print(r)
            continue
        print(f"V {r['V']:5.1f} bias {r['bias_deg']:5.1f}  f {r['freq']:5.2f} Hz  pitch "
              f"{r['pitch_deg']:6.2f}  elev {r['elevator_deg']:6.2f}  Pair {r['p_air']:6.1f} W  "
              f"Pbatt {r['p_batt']:6.1f} W  end {r['endurance_min']:5.1f} min  "
              f"ok {r['converged']} res {np.round(r['residual'], 3)}")


if __name__ == "__main__":
    main()
