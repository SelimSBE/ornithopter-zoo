"""Free flights of the crow-hardware candidate model, logging and rendering.

``fly(cfg)`` runs one flight and returns a dict of time histories plus a
summary. ``cfg`` keys (all optional except where noted):

    aero        "quasi_steady" | "unsteady"
    tip         "ideal" | "asbuilt"
    mass        kg (default 0.75)
    task        controller task dict (see crow_hw/controller.py)
    trim        trim table dict for the controller (task["trim"])
    pos, vel    initial position / world velocity (m, m/s)
    pitch_deg   initial body pitch
    duration    s
    gusts       list of (t0, duration, (wx, wy, wz)) 1-cosine gusts (m/s)
    stand       True: the bird starts on a stand that can push it up but not
                hold it down (ground case; the wings clear the ground)
    render      dict(path=..., t0=..., t1=..., slowmo=..., fps=..., size=(w, h),
                title=...) to also write an animated GIF (and a frame strip)

Run as a script it does nothing; see study.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcrow as H  # noqa: E402

DEG = math.pi / 180.0


def gust_wind(gusts):
    if not gusts:
        return None

    def wind(pos, t):
        w = np.zeros(3)
        for t0, dur, amp in gusts:
            if t0 <= t <= t0 + dur:
                w += np.asarray(amp, float) * 0.5 * (1 - math.cos(2 * math.pi * (t - t0) / dur))
        return w
    return wind


def _controller(spec, cfg):
    sys.path.insert(0, str(H.MODEL_DIR))
    from importlib import import_module
    mod = import_module("controller")
    task = dict(cfg.get("task", {}))
    if cfg.get("trim") is not None:
        task["trim"] = cfg["trim"]
    return mod.Controller(spec, task)


class Overlay:
    """Draws the flight path trail and distance markers into a mujoco scene."""

    def __init__(self):
        import mujoco
        self.mj = mujoco

    def add(self, scene, trail, centre):
        mj = self.mj
        def geom(type_, size, pos, rgba, mat=None):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g, type_, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).ravel() if mat is None else mat, np.asarray(rgba, np.float32))
            scene.ngeom += 1
        for p in trail:
            geom(mj.mjtGeom.mjGEOM_SPHERE, [0.025, 0, 0], p, [0.95, 0.35, 0.15, 0.9])
        # distance posts every 2 m along the flight line, 3 m beyond it (seen through the translucent wings), with
        # a band every metre of height
        x0 = 2.0 * math.floor((centre[0] - 12) / 2.0)
        for k in range(14):
            x = x0 + 2.0 * k
            top = max(centre[2] + 3.0, 4.0)
            geom(mj.mjtGeom.mjGEOM_CYLINDER, [0.02, top / 2, 0], [x, 3.0, top / 2],
                 [0.25, 0.25, 0.3, 1] if int(round(x)) % 10 else [0.8, 0.1, 0.1, 1])
            for h in range(1, int(top) + 1):
                geom(mj.mjtGeom.mjGEOM_CYLINDER, [0.045, 0.02, 0], [x, 3.0, float(h)],
                     [0.95, 0.95, 0.95, 1])


def _hud(img, lines):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    y = 6
    for ln in lines:
        d.rectangle([4, y - 2, 8 + 7 * len(ln), y + 12], fill=(255, 255, 255))
        d.text((7, y), ln, fill=(10, 10, 10))
        y += 16
    return np.asarray(im)


def fly(cfg: dict) -> dict:
    import mujoco
    spec = H.load_spec(cfg.get("mass", H.MASS))
    aero, tip = cfg.get("aero", "quasi_steady"), cfg.get("tip", "ideal")
    sim = H.make_sim(spec, aero, tip, wind=gust_wind(cfg.get("gusts")), record=False)
    pitch = cfg.get("pitch_deg", 0.0) * DEG
    pos = np.asarray(cfg.get("pos", (0.0, 0.0, 30.0)), float)
    vel = np.asarray(cfg.get("vel", (10.0, 0.0, 0.0)), float)
    sim.reset(pos=tuple(pos), vel=tuple(vel), euler=(0.0, pitch, 0.0))
    ctrl = _controller(spec, cfg)
    stand = bool(cfg.get("stand", False))
    z_stand, quat_stand = float(pos[2]), sim.data.qpos[3:7].copy()
    on_stand = stand

    rend = cfg.get("render")
    renderer = frames = None
    if rend:
        w, h = rend.get("size", (560, 340))
        renderer = mujoco.Renderer(sim.model, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = rend.get("distance", 2.6)
        cam.azimuth = rend.get("azimuth", 90.0)
        cam.elevation = rend.get("elevation", -6.0)
        frames, overlay, trail = [], Overlay(), []
        fps, slowmo = rend.get("fps", 20), rend.get("slowmo", 0.5)
        frame_dt = slowmo / fps
        next_frame = rend.get("t0", 0.0)
        look = pos.copy()

    rate = spec.control_rate
    n = int(round(cfg.get("duration", 10.0) * rate))
    keys = ("t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "airspeed", "alpha",
            "freq", "freq_cmd", "p_air", "elevator", "bias", "aileron", "on_stand")
    log = {k: [] for k in keys}
    el_max = math.radians(spec.tail.elevator_max_deg)
    crashed = False
    for i in range(n):
        obs = sim.observe()
        cmd = ctrl.act(obs)
        e0 = sim.energy_used
        sim.step(cmd)
        if stand:
            d = sim.data
            on_stand = bool(d.qpos[2] <= z_stand and d.qvel[2] <= 0.0)
            if on_stand:
                # the stand pushes back (it cannot pull): position, attitude and
                # velocity held while the bird presses on it
                d.qpos[:2] = pos[:2]          # no sliding on the stand either
                d.qpos[2] = z_stand
                d.qpos[3:7] = quat_stand
                d.qvel[:] = 0.0
                mujoco.mj_forward(sim.model, d)
        if sim.crashed:
            crashed = True
        air = sim.observe().airspeed
        e = sim.euler
        p, v = sim.pos, sim.vel
        vals = (sim.t, p[0], p[1], p[2], v[0], v[1], v[2], e[0], e[1], e[2],
                float(np.linalg.norm(air)), math.atan2(-air[2], air[0]) if air[0] > 0.1 else 0.0,
                sim.freq, cmd.freq or 0.0, (sim.energy_used - e0) * rate,
                float(np.clip(cmd.elevator or 0.0, -el_max, el_max)),
                cmd.feather_bias or 0.0, cmd.feather_bias_diff or 0.0, float(stand and on_stand))
        for k, val in zip(keys, vals):
            log[k].append(float(val))
        if rend and sim.t >= next_frame - 1e-9 and sim.t <= rend.get("t1", 1e9):
            next_frame += frame_dt
            # follow the bird horizontally, smooth the wingbeat heave out of the height
            look[:2] = p[:2]
            look[2] += 0.3 * (p[2] - look[2]) if len(frames) else (p[2] - look[2])
            cam.lookat[:] = look
            sim.update_visuals()
            renderer.update_scene(sim.data, camera=cam)
            trail.append(p.copy())
            overlay.add(renderer.scene, trail[-150::2], p)
            img = renderer.render()
            hud = [rend.get("title", ""),
                   f"t {sim.t:5.2f} s   height {p[2]:5.2f} m   airspeed {np.linalg.norm(air):5.1f} m/s",
                   f"flap {sim.freq:4.2f} Hz   pitch {e[1] / DEG:5.1f} deg   "
                   f"battery {H.battery_power(np.mean(log['p_air'][-int(rate / 2):])):5.0f} W"
                   + (f"   ({rend['slowmo']:g}x speed)" if rend.get("slowmo", 1) != 1 else "")]
            frames.append(_hud(img, [h for h in hud if h]))
        if crashed or p[2] < -0.5:
            break
    out = {k: np.array(v) for k, v in log.items()}
    out["crashed"] = crashed
    if rend:
        renderer.close()
        out["frames"] = frames
    return out


def write_gif(frames, path, fps=20):
    import imageio.v3 as iio
    iio.imwrite(path, np.stack(frames), duration=1000.0 / fps, loop=0)


def write_strip(frames, path, n=6, cols=3):
    from PIL import Image
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    h, w = frames[0].shape[:2]
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for k, i in enumerate(idx):
        sheet.paste(Image.fromarray(frames[i]), ((k % cols) * w, (k // cols) * h))
    sheet.save(path)


def beat_mean(t, x, window):
    """Running mean over ``window`` seconds (removes the wingbeat ripple)."""
    t, x = np.asarray(t), np.asarray(x)
    if len(t) < 2:
        return x
    n = max(1, int(round(window / (t[1] - t[0]))))
    k = np.ones(n) / n
    pad = np.concatenate((np.full(n - 1, x[0]), x))
    return np.convolve(pad, k, mode="valid")
