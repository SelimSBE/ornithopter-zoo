"""Time-history figures of the crow-hardware flight study.

    PYTHONPATH=. python tools/crow_hw_flight/figures.py --study DIR --media docs/media

Writes crow_flight_takeoff.png, crow_flight_takeoff_map.png,
crow_flight_cruise.png and crow_flight_fullspeed.png: altitude, airspeed,
body pitch, flap rate and battery power against time for the two aero
models and the two tips (0.75 kg), +30 g dashed for the ideal tip.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcrow as H  # noqa: E402
from flight import beat_mean  # noqa: E402

STYLE = {("quasi_steady", "ideal"): ("#1f5fa8", "quasi-steady, ideal feathering"),
         ("unsteady", "ideal"): ("#d9622b", "unsteady, ideal feathering"),
         ("quasi_steady", "asbuilt"): ("#6fa3d8", "quasi-steady, as-built tip"),
         ("unsteady", "asbuilt"): ("#f0a36e", "unsteady, as-built tip")}
ROWS = (("z", "height (m)"), ("airspeed", "airspeed (m/s)"), ("pitch", "body pitch (deg)"),
        ("freq", "flap rate (Hz)"), ("p_batt", "battery power (W)"))


def load(study: Path, name: str):
    f = study / "runs" / f"{name}.npz"
    if not f.is_file():
        return None
    d = dict(np.load(f))
    t = d["t"]
    fl = d["freq"][d["freq"] > 1.0]
    win = 3.0 / float(np.median(fl)) if fl.size else 0.5    # s: three wingbeats
    d["p_batt"] = np.array([H.battery_power(p) for p in beat_mean(t, d["p_air"], win)])
    d["pitch"] = np.degrees(beat_mean(t, d["pitch"], win))
    d["airspeed"] = beat_mean(t, d["airspeed"], win)
    return d


def history(study, names, title, path, marks=()):
    fig = Figure(figsize=(9, 11), dpi=110)
    axes = fig.subplots(len(ROWS), 1, sharex=True)
    for key, name in names:
        aero, tip, mass = key[:3]
        d = load(study, name)
        if d is None:
            continue
        colour, label = STYLE[(aero, tip)]
        ls = "-" if mass < 0.76 else "--"
        if mass > 0.76:
            label += ", +30 g"
        if len(key) > 3:              # extra runs: (aero, tip, mass, linestyle, label suffix)
            ls = key[3]
            label += key[4]
        for ax, (key, _) in zip(axes, ROWS):
            ax.plot(d["t"], d[key], ls, color=colour, lw=1.4, label=label)
    for ax, (_, ylabel) in zip(axes, ROWS):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        for t0, txt in marks:
            ax.axvline(t0, color="0.5", lw=0.8, ls=":")
    for t0, txt in marks:
        axes[0].annotate(txt, (t0, 1.0), xycoords=("data", "axes fraction"), fontsize=8,
                         ha="left", va="top", color="0.3")
    axes[3].axhline(H.F_CAP, color="k", lw=0.7, ls=":")
    axes[3].text(0.0, H.F_CAP, " 5.6 Hz firmware cap", fontsize=7, va="bottom")
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)


def takeoff_map(study, path):
    rows = json.loads((study / "summary_takeoff.json").read_text())
    rows = [r for r in rows if "error" not in r and r["phase"] == "takeoff"]
    fig = Figure(figsize=(11, 7), dpi=110)
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    combos = [(a, t) for a in ("quasi_steady", "unsteady") for t in ("ideal", "asbuilt")]
    for j, (aero, tip) in enumerate(combos):
        for i, cap in enumerate((5.6, 7.5)):
            ax = axes[i, j]
            for r in rows:
                if r["aero"] != aero or r["tip"] != tip or r["cap"] != cap:
                    continue
                dx = -0.3 if r["mass"] < 0.76 else 0.3
                ok = r["sustained"]
                colour = "#2a9d4b" if ok else ("#c0392b" if r["ground_hit"] else "#888888")
                if ok:
                    ax.scatter(r["v0"] + dx, r["angle"], s=70, marker="o", c=colour,
                               edgecolors="k" if r["mass"] > 0.76 else "none")
                else:
                    ax.scatter(r["v0"] + dx, r["angle"], s=70, marker="x", c=colour)
            ax.set_title(f"{STYLE[(aero, tip)][1]}\ncap {cap} Hz", fontsize=8)
            ax.grid(alpha=0.3)
            ax.set_xticks([0, 4, 6, 8, 10])
            ax.set_yticks([0, 15, 30])
    for ax in axes[-1]:
        ax.set_xlabel("throw speed (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("throw angle (deg)")
    fig.suptitle("Hand launch from 1.8 m: o = sustained climb at 10 s, x red = hit the ground, "
                 "x grey = airborne but not climbing\n(left of each pair 0.75 kg, right, "
                 "outlined: +30 g)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--launch", default="cap5.6_v8_a15", help="takeoff run suffix to plot")
    a = ap.parse_args()
    study, media = Path(a.study), Path(a.media)
    combos = [(aero, tip, m) for aero in ("quasi_steady", "unsteady")
              for tip in ("ideal", "asbuilt") for m in (0.75, 0.78)
              if m < 0.76 or tip == "ideal"]

    def g(m):
        return f"{int(round(m * 1000))}g"

    history(study, [((a_, t_, m), f"takeoff_{a_}_{t_}_{g(m)}_{a.launch}") for a_, t_, m in combos],
            "Hand launch at {1} m/s, {2} deg up, released at 1.8 m, flap rate {0} Hz "
            "(full throttle)".format(*re.match(r"cap([\d.]+)_v([\d.]+)_a([\d.]+)", a.launch).groups()),
            media / "crow_flight_takeoff.png")
    if (study / "summary_takeoff.json").is_file():
        takeoff_map(study, media / "crow_flight_takeoff_map.png")
    history(study, [((a_, t_, m), f"cruise_{a_}_{t_}_{g(m)}_v10") for a_, t_, m in combos],
            "Cruise at 10 m/s, 5.6 Hz cap (vertical gust 1.5 m/s at 8 s, head gust 2 m/s at 15 s)",
            media / "crow_flight_cruise.png", marks=((8.0, " up-gust"), (15.0, " head gust")))
    history(study, [((a_, t_, m), f"fullspeed_{a_}_{t_}_{g(m)}_cap7.5") for a_, t_, m in combos]
            + [((a_, "ideal", 0.75, ":", ", 5.6 Hz cap"), f"fullspeed_{a_}_ideal_750g_cap5.6")
               for a_ in ("quasi_steady", "unsteady")],
            "Full throttle holding height: flap rate up to the 7.5 Hz burst (110 W air-power "
            "limit);\ndotted: limited to the 5.6 Hz firmware cap",
            media / "crow_flight_fullspeed.png")


if __name__ == "__main__":
    main()
