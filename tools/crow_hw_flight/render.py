"""Animated GIFs of the three phases (no video encoder is installed, so GIF).

    PYTHONPATH=. python tools/crow_hw_flight/render.py --study DIR --media docs/media \
        [--which takeoff,cruise,fullspeed] [--launch 8,15,5.6] [--aero quasi_steady]

Side view that follows the bird, half speed, with the flight path traced in
orange and posts every 2 m (white bands every metre of height, a red post
every 10 m). Each GIF also gets a frame strip ``*_frames.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flight as F  # noqa: E402
import study as ST  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--which", default="takeoff,cruise,fullspeed")
    ap.add_argument("--launch", default="8,15,5.6", help="throw speed, angle, cap")
    ap.add_argument("--aero", default="unsteady", help="model for cruise and full speed")
    ap.add_argument("--launch-aero", default="quasi_steady")
    ap.add_argument("--fast-cap", type=float, default=7.5)
    a = ap.parse_args()
    study, media = Path(a.study), Path(a.media)
    tabs = {tuple(k.rsplit("_", 1)): v for k, v in
            json.loads((study / "tables.json").read_text()).items()}
    rset = dict(size=(480, 300), fps=15, slowmo=0.5, distance=2.4, elevation=-4.0)
    which = a.which.split(",")

    if "takeoff" in which:
        v0, ang, cap = (float(x) for x in a.launch.split(","))
        aero = a.launch_aero
        tab = tabs[(aero, "ideal")]
        ground = dict(ST.takeoff_jobs({k: tab for k in tabs})[-4])   # a ground job, then edit
        ground.update(aero=aero, tip="ideal", trim=tab, duration=2.5,
                      render=dict(rset, t0=0.0, t1=2.5, distance=2.6,
                                  title=f"1/2 From rest on a 0.45 m stand (not drawn), 7.5 Hz: no lift-off ({aero.replace('_', '-')})"))
        g = F.fly(ground)
        r = math.radians(ang)
        launch = dict(aero=aero, tip="ideal", mass=0.75, trim=tab,
                      task=dict(mode="launch", v_cmd=9.0, f_cap=cap, climb=3.0),
                      pos=(0.0, 0.0, ST.RELEASE_Z), vel=(v0 * math.cos(r), 0.0, v0 * math.sin(r)),
                      pitch_deg=ang + 5.0, duration=5.0,
                      render=dict(rset, t0=0.0, t1=5.0, elevation=-2.0, distance=3.2,
                                  title=f"2/2 Hand launch {v0:g} m/s at {ang:g} deg, cap {cap:g} Hz "
                                        f"({aero.replace('_', '-')}, 0.75 kg)"))
        lo = F.fly(launch)
        frames = g["frames"] + lo["frames"]
        F.write_gif(frames, media / "crow_flight_takeoff.gif", rset["fps"])
        F.write_strip(lo["frames"], media / "crow_flight_takeoff_frames.png", n=6)
        print("takeoff", len(frames), "frames")

    if "cruise" in which:
        tab = tabs[(a.aero, "ideal")]
        job = dict(aero=a.aero, tip="ideal", mass=0.75, trim=tab,
                   task=dict(mode="cruise", v_cmd=10.0, f_cap=5.6), pos=(0.0, 0.0, 30.0),
                   vel=(10.0, 0.0, 0.0), pitch_deg=ST.interp(tab, "pitch_deg", 10.0),
                   duration=10.0, gusts=ST.GUSTS,
                   render=dict(rset, t0=5.5, t1=10.5,
                               title=f"Cruise 10 m/s, up-gust 1.5 m/s at 8 s ({a.aero.replace('_', '-')}, 0.75 kg)"))
        o = F.fly(job)
        F.write_gif(o["frames"], media / "crow_flight_cruise.gif", rset["fps"])
        F.write_strip(o["frames"], media / "crow_flight_cruise_frames.png", n=6)
        print("cruise", len(o["frames"]), "frames")

    if "fullspeed" in which:
        tab = tabs[(a.aero, "ideal")]
        cap = a.fast_cap
        job = dict(aero=a.aero, tip="ideal", mass=0.75, trim=tab,
                   task=dict(mode="fullspeed", v_cmd=30.0, f_cap=cap), pos=(0.0, 0.0, 30.0),
                   vel=(12.0, 0.0, 0.0), pitch_deg=ST.interp(tab, "pitch_deg", 12.0),
                   duration=13.0,
                   render=dict(rset, t0=8.0, t1=13.0, distance=2.8,
                               title=f"Full throttle, {cap:g} Hz limit ({a.aero.replace('_', '-')}, 0.75 kg)"))
        o = F.fly(job)
        F.write_gif(o["frames"], media / "crow_flight_fullspeed.gif", rset["fps"])
        F.write_strip(o["frames"], media / "crow_flight_fullspeed_frames.png", n=6)
        print("fullspeed", len(o["frames"]), "frames")


if __name__ == "__main__":
    main()
