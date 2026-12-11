"""Print the headline tables of the crow-hardware flight study.

    python tools/crow_hw_flight/summary.py --study DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(study, phase):
    f = Path(study) / f"summary_{phase}.json"
    return [r for r in json.loads(f.read_text()) if "error" not in r] if f.is_file() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    a = ap.parse_args()

    print("== take-off: minimum throw speed with a sustained climb (any angle), "
          "height lost, climb rate at 10 s ==")
    rows = load(a.study, "takeoff")
    groups = {}
    for r in rows:
        if r["phase"] != "takeoff":
            continue
        groups.setdefault((r["aero"], r["tip"], r["mass"], r["cap"]), []).append(r)
    for key in sorted(groups):
        ok = [r for r in groups[key] if r["sustained"]]
        if not ok:
            print(f"{key}: no sustained climb at any throw "
                  f"(best height at 10 s {max(r['z_end'] for r in groups[key]):.2f} m)")
            continue
        vmin = min(r["v0"] for r in ok)
        best = [r for r in ok if r["v0"] == vmin]
        for r in sorted(best, key=lambda r: r["angle"]):
            print(f"{key}: min throw {vmin:g} m/s at {r['angle']:g} deg: height lost "
                  f"{r['height_lost']:.2f} m, climb {r['climb_rate_end']:.2f} m/s at "
                  f"{r['airspeed_end']:.1f} m/s, {r['freq_end']:.2f} Hz, battery "
                  f"{r['p_batt_mean']:.0f} W")
    for r in rows:
        if r["phase"] == "ground":
            print(f"ground {r['aero']} {r['tip']}: lifted {r['lifted']}, max height gain "
                  f"{r['z_max_gain'] * 100:.1f} cm, airborne {r['airborne_frac'] * 100:.0f} % "
                  f"of the time, {r['freq_mean']:.2f} Hz")

    for phase in ("cruise", "fullspeed"):
        print(f"== {phase} ==")
        for r in sorted(load(a.study, phase), key=lambda r: (r["aero"], r["tip"], r["mass"],
                                                             str(r.get("label", r.get("cap"))))):
            tag = r.get("label", f"cap {r.get('cap')}")
            extra = (f"z dev {r['z_dev_max']:.2f} m, pitch dev {r['pitch_dev_max_deg']:.1f} deg, "
                     f"speed dev {r['v_dev_max']:.2f} m/s, sink {r['sink_rate']:.2f} m/s"
                     if phase == "cruise" else
                     f"vz {r['vz']:+.2f} m/s, pitch rms {r['pitch_rms_deg']:.1f} deg")
            print(f"{r['aero']:12s} {r['tip']:7s} {r['mass']:.2f} {tag:8s} crashed {r['crashed']!s:5s} "
                  f"V {r['airspeed']:5.2f}  f {r['freq']:4.2f}  pitch {r['pitch_deg']:5.1f}  "
                  f"elev {r['elevator_deg']:5.1f}  bias {r['bias_deg']:5.1f}  air {r['p_air']:5.1f} W  "
                  f"batt {r['p_batt']:5.1f} W  endurance {r['endurance_min']:4.1f} min  "
                  f"level {r['level']!s:5s} {extra}")


if __name__ == "__main__":
    main()
