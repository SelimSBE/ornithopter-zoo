"""Data for the static web site in ``site/`` (leaderboards and 3D replays).

``ornizoo site build`` (or ``python -m ornizoo.website build``) flies every
model on every challenge with the challenges' own code and seeds, exactly as
``ornizoo leaderboard --rerun`` does, and writes into ``site/data/``:

* ``index.json``: challenges (title, rules, plain-language description),
  models (mass, wingspan and the fairness-rule values), the ranked
  leaderboard of every challenge (built with :mod:`ornizoo.leaderboard`'s own
  ranking and notes) and the list of replay files;
* ``models/<model>.bin``: the engine's visual geometry of each model (meshes in
  their body frame, normals, texture coordinates, palette textures, material
  colours), read from the compiled MuJoCo model like :mod:`ornizoo.export`;
* ``replays/<challenge>/<model>[-s<seed>].bin``: one flight per (challenge,
  model) (gust: one per seed): body pose and the pose of every visual part
  (wings, folding hands, tail feathers) relative to the body, sampled at least
  12 times per wingbeat at the model's highest wingbeat frequency; telemetry
  at 30 Hz; the challenge's scene (gates, pace target, updraft ribbon ...).

Each replay is re-flown with :func:`ornizoo.export.record` (the challenges'
own :class:`~ornizoo.challenges.common.EpisodeRunner`) and checked against the
scored flight: the build fails if the replayed track differs from the track
the challenge scored, or if the replay's final running score differs from the
challenge score. Nothing on the page is typed by hand.

Binary files (``.bin``, little-endian): ``b"ORZ1"``, a uint32 header length
``H``, ``H`` bytes of UTF-8 JSON (space-padded so the data starts on an
8-byte boundary), then the arrays. ``header["arrays"][name]`` gives
``dtype`` (``f4``, ``i2``, ``i1``, ``u1``, ``u2``, ``u4``), ``shape`` and
``offset`` (from the start of the data); int16 arrays of unit quaternions are
scaled by 32767, other int16 arrays by ``header["scales"][name]``.

World frame as in the engine: metres, x forward at the start, y left, z up;
quaternions (w, x, y, z).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from . import __version__, export
from .challenges import CHALLENGES, gust, results_json, run_challenges
from .challenges.common import START_POS
from .loader import load_model

SITE_FORMAT = "ornizoo-site/1"
MAGIC = b"ORZ1"
SAMPLES_PER_BEAT = 12          # pose samples per wingbeat at the model's f_max (at least)
TELEMETRY_HZ = 30.0
Q = 32767.0                    # int16 scale of unit quaternions

#: Shortened durations (s) for ``--quick`` builds (tests, previews). Scores of
#: a quick build are NOT the official ones.
QUICK_DURATIONS = {"gust": 6.0, "soaring": 2.0, "agility": 2.0, "efficiency": 2.0}

#: Plain-language summary of each challenge: the README's challenge table.
DESCRIPTIONS = {
    "gust": {
        "measures": "Holding position (or a steady pace) in turbulence that grows "
                    "stronger every second.",
        "score": "Wind intensity reached before drifting too far, m/s, averaged over "
                 "3 seeds. Higher is better."},
    "soaring": {
        "measures": "Using a meandering band of rising air with a battery that lasts about "
                    "one second of full-power flapping.",
        "score": "Average altitude over 60 s, m. Higher is better."},
    "agility": {
        "measures": "Flying a slalom of gates scaled to the model's wingspan.",
        "score": "Gates cleared in 20 s. Higher is better."},
    "efficiency": {
        "measures": "Covering distance in still air for as little energy as possible.",
        "score": "Weight x distance / energy over 60 s (an effective glide ratio; lost "
                 "height and speed count as energy spent), ending within 3 m of the start "
                 "altitude. Higher is better."},
    "featherweight": {
        "measures": "Being light while still flying stably.",
        "score": "Mass in grams, among models that survive the calm start of the gust "
                 "challenge. Lower is better."},
}

#: What the replay of each challenge shows (the scored flight, or for
#: featherweight the flight that decides qualification).
REPLAY_NOTES = {
    "gust": "One replay per seed; the score is the mean of the three seeds.",
    "soaring": "The scored 60 s flight.",
    "agility": "The scored 20 s slalom.",
    "efficiency": "The scored 60 s flight.",
    "featherweight": ("Featherweight flies nothing of its own: a model qualifies if it "
                      "survives the calm first 5 s of every gust seed. The replay is that "
                      "calm phase for seed 1 (all three seeds are calm, so they fly alike)."),
}


class SiteBuildError(RuntimeError):
    """A replay does not reproduce the scored flight."""


# --------------------------------------------------------------------------------------
# Binary container
# --------------------------------------------------------------------------------------

_DTYPES = {"f4": np.float32, "i2": np.int16, "i1": np.int8, "u1": np.uint8,
           "u2": np.uint16, "u4": np.uint32, "i4": np.int32}


def write_container(path, header: dict, arrays: dict) -> int:
    """Write header + arrays (see module docstring); return the file size."""
    meta, blobs, offset = {}, [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        code = a.dtype.str.lstrip("<|=>")
        if code not in _DTYPES:
            raise TypeError(f"{name}: unsupported dtype {a.dtype}")
        a = a.astype(np.dtype(_DTYPES[code]).newbyteorder("<"), copy=False)
        pad = (-offset) % 8
        blobs.append(b"\0" * pad)
        offset += pad
        meta[name] = {"dtype": code, "shape": list(a.shape), "offset": offset}
        blobs.append(a.tobytes())
        offset += a.nbytes
    head = json.dumps(dict(header, arrays=meta), separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    head += b" " * ((-(8 + len(head))) % 8)
    data = MAGIC + struct.pack("<I", len(head)) + head + b"".join(blobs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data)


def read_container(path) -> tuple[dict, dict]:
    """``(header, arrays)`` of a file written by :func:`write_container`."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not an ornizoo site file")
    (n,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8:8 + n].decode("utf-8"))
    start = 8 + n
    arrays = {}
    for name, m in header["arrays"].items():
        dt = np.dtype(_DTYPES[m["dtype"]]).newbyteorder("<")
        count = int(np.prod(m["shape"])) if m["shape"] else 1
        arrays[name] = np.frombuffer(data, dt, count, start + m["offset"]).reshape(m["shape"])
    return header, arrays


def _clean(x):
    """JSON-safe copy (non-finite floats -> None, numpy -> Python)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.9g}") if math.isfinite(float(x)) else None
    return x


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------

def _hex(rgba) -> str:
    return "#" + "".join(f"{int(round(255 * max(0.0, min(1.0, c)))):02x}" for c in rgba)


def model_geometry(sim) -> tuple[dict, dict]:
    """The engine's visual model of one aircraft as indexed triangle meshes in
    their body frames (see :func:`ornizoo.export.visual_geometry`, which this
    follows), with the engine's own normals and texture coordinates."""
    model = sim.model
    W = sim.kin.n_wings
    parts = ["fuselage"] + [f"wing{i}" for i in range(W)] + export.moving_part_names(sim)
    body_index = {model.body(name).id: k for k, name in enumerate(parts)}
    tex_index: dict[int, int] = {}
    arrays, meshes = {}, []
    rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b not in body_index or int(model.geom_group[g]) >= 3:
            continue
        gtype = int(model.geom_type[g])
        mat = int(model.geom_matid[g])
        mat_name = model.mat(mat).name if mat >= 0 else ""
        rgba = (np.array(model.mat_rgba[mat], float) if mat >= 0
                else np.array(model.geom_rgba[g], float))
        normals = uv = None
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[g])
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
            na, nn = int(model.mesh_normaladr[mid]), int(model.mesh_normalnum[mid])
            verts = np.array(model.mesh_vert[va:va + vn], float)
            faces = np.array(model.mesh_face[fa:fa + fn], np.int64)
            norms = np.array(model.mesh_normal[na:na + nn], float)
            fnorm = np.array(model.mesh_facenormal[fa:fa + fn], np.int64)
            tn = int(model.mesh_texcoordnum[mid])
            if tn > 0:
                ta = int(model.mesh_texcoordadr[mid])
                tc = np.array(model.mesh_texcoord[ta:ta + tn], float)
                ftc = np.array(model.mesh_facetexcoord[fa:fa + fn], np.int64)
            else:
                tc, ftc = np.zeros((1, 2)), np.zeros_like(faces)
            # One web vertex per distinct (position, normal, texcoord) corner.
            corners = np.stack((faces, fnorm, ftc), -1).reshape(-1, 3)
            keys, inverse = np.unique(corners, axis=0, return_inverse=True)
            index = inverse.reshape(-1, 3)
            pos = verts[keys[:, 0]]
            normals = norms[keys[:, 1]]
            uv = tc[keys[:, 2]] if tn > 0 else None
            name = model.mesh(mid).name or f"mesh{mid}"
        else:
            prim = export._prim_mesh(gtype, np.array(model.geom_size[g], float))
            if prim is None:
                continue
            pos, index = prim
            name = model.geom(g).name or f"{model.body(b).name}_geom{g}"
        R = export._quat_mat(model.geom_quat[g])
        pos = pos @ R.T + np.array(model.geom_pos[g], float)
        k = len(meshes)
        arrays[f"m{k}_pos"] = pos.astype(np.float32)
        arrays[f"m{k}_idx"] = index.astype(np.uint16 if len(pos) < 65536 else np.uint32)
        if normals is not None:
            normals = normals @ R.T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            arrays[f"m{k}_nrm"] = np.round(normals * 127).astype(np.int8)
        texture = None
        if uv is not None and mat >= 0 and int(model.mat_texid[mat, rgb_role]) >= 0:
            tid = int(model.mat_texid[mat, rgb_role])
            if tid not in tex_index:
                tex = export._texture(model, mat)
                j = len(tex_index)
                tex_index[tid] = j
                arrays[f"tex{j}"] = np.ascontiguousarray(tex[..., :3]).astype(np.uint8)
            texture = tex_index[tid]
            arrays[f"m{k}_uv"] = uv.astype(np.float32)
        meshes.append({
            "name": name, "part": body_index[b], "material": mat_name,
            "look": export._look(mat_name), "rgba": [round(float(c), 4) for c in rgba],
            "specular": float(model.mat_specular[mat]) if mat >= 0 else 0.5,
            "shininess": float(model.mat_shininess[mat]) if mat >= 0 else 0.5,
            "emission": float(model.mat_emission[mat]) if mat >= 0 else 0.0,
            "texture": texture, "primitive": gtype != mujoco.mjtGeom.mjGEOM_MESH,
        })
    spec = sim.spec
    header = {
        "format": SITE_FORMAT, "kind": "geometry", "model": spec.name,
        "style": getattr(spec.visual, "style", None),
        "colors": {k: _hex(v) for k, v in spec.visual.colors},
        "wingspan": float(spec.wingspan), "body_length": float(spec.body.length),
        "n_wings": W, "parts": parts, "meshes": meshes,
        "textures": len(tex_index),
        "note": "Meshes in their part's body frame (metres); texture rows from the top "
                "(MuJoCo's convention), colours sRGB; corner colour = texture x rgba.",
    }
    return header, arrays


# --------------------------------------------------------------------------------------
# Replays
# --------------------------------------------------------------------------------------

def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw), -1)


def _qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _qmat(q):
    """(..., 4) unit quaternions -> (..., 3, 3) rotation matrices."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((
        np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
        np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
        np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)), -2)


def _continuous(q):
    """Flip signs along axis 0 so consecutive quaternions share a hemisphere."""
    q = q.copy()
    for k in range(1, len(q)):
        flip = np.sum(q[k] * q[k - 1], axis=-1) < 0
        q[k][flip] *= -1
    return q


def pose_rate(spec) -> float:
    """Pose samples per second: at least SAMPLES_PER_BEAT per wingbeat at the
    model's highest wingbeat frequency f_max, rounded up to 10 Hz, at least
    60 Hz. Between samples the engine's poses are interpolated (wing frames
    from every physics step, as :func:`ornizoo.export.resample`)."""
    return float(max(60, 10 * math.ceil(SAMPLES_PER_BEAT * spec.limits.f_max / 10 - 1e-9)))


def sample_times(t_end: float, rate: float) -> np.ndarray:
    """i / rate for i = 0, 1, ... up to t_end, plus t_end itself."""
    n = int(math.floor(t_end * rate + 1e-6)) + 1
    t = np.arange(n) / rate
    t = np.minimum(t, t_end)
    if t_end - t[-1] > 1e-9:
        t = np.append(t, t_end)
    return t


def replay_episodes(spec, name: str, durations: dict | None, seeds) -> list:
    """``[(seed, Episode)]`` to replay for one challenge (fresh objects)."""
    d = (durations or {}).get(name)
    if name == "gust":
        return [(s, gust.episode(spec, s, d if d else gust.DURATION)) for s in seeds]
    if name == "featherweight":
        # The flight gust.qualify() flies for seed 1: the calm phase.
        return [(seeds[0], gust.episode(spec, seeds[0], gust.CALM_TIME + 0.05))]
    module = CHALLENGES[name]
    return [(None, module.episode(spec, d) if d else module.episode(spec))]


class _Logger:
    """``export.record`` hook: telemetry at every control step (read only)."""

    def __init__(self):
        self.rows, self.events = [], []
        self._n_log = 0

    def __call__(self, sim, runner):
        pos, vel, t = sim.pos.copy(), sim.vel.copy(), float(sim.t)
        wind = np.array(sim.wind_at(pos, t), float)
        course = runner.course
        ws, fan = export.wing_state(sim, sim.kin.n_wings)
        row = {"t": t, "pos": pos, "vel": vel, "wind": wind,
               "energy": float(sim.energy_used), "freq": float(getattr(sim, "freq", 0.0)),
               "battery": float(sim.battery_frac) if sim.battery_J is not None else math.nan,
               "fold": float(np.mean(ws[:, 0])) if len(ws) else 0.0, "tail_fan": float(fan)}
        if hasattr(course, "cleared"):
            row.update(cleared=course.cleared, missed=course.missed, gate=course.active)
            log = getattr(course, "log", [])
            for i, ok, dist in log[self._n_log:]:
                self.events.append({"t": round(t, 4), "gate": int(i), "cleared": bool(ok),
                                    "miss_distance": round(float(dist), 4)})
            self._n_log = len(log)
        target = course.observe_args(t)[0]
        row["target"] = (np.full(3, np.nan) if target is None
                         else np.asarray(target, float).copy())
        self.rows.append(row)

    def column(self, key):
        return np.array([r.get(key, np.nan) for r in self.rows], float)


def _running_score(name: str, spec, lg: _Logger, duration: float) -> np.ndarray | None:
    """The challenge's score as it builds up, at every control step."""
    t = lg.column("t")
    pos = np.array([r["pos"] for r in lg.rows])
    if name == "gust":
        return np.array([gust.intensity(x) for x in t])
    if name == "soaring":
        z = np.maximum(pos[:, 2], 0.0)
        area = np.concatenate(([0.0], np.cumsum(0.5 * (z[1:] + z[:-1]) * np.diff(t))))
        return area / duration
    if name == "agility":
        return lg.column("cleared")
    if name == "efficiency":
        vel = np.array([r["vel"] for r in lg.rows])
        m, g = spec.mass, 9.81
        d = np.hypot(pos[:, 0] - pos[0, 0], pos[:, 1] - pos[0, 1])
        e_eff = (lg.column("energy") + m * g * (pos[0, 2] - pos[:, 2])
                 + 0.5 * m * (np.dot(vel[0], vel[0]) - np.sum(vel * vel, axis=1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(e_eff > 1e-9, m * g * d / e_eff, np.nan)
    return None


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise SiteBuildError(message)


def build_replay(entry, name: str, seed, episode, result, out_path) -> dict:
    """Re-fly one scored flight, check it against the score, write the file.
    Returns its index entry."""
    spec = entry.spec
    lg = _Logger()
    rec = export.record(entry, name, episode.duration, episode=episode, hook=lg)
    sim = rec["sim"]
    t_end = float(rec["ctrl_t"][-1])
    label = f"{spec.name}/{name}" + (f"/seed {seed}" if seed is not None else "")

    # --- the replay is the scored flight -------------------------------------
    tracks = dict(result.tracks) if result is not None else {}
    track = tracks.get(f"seed {seed}") if name == "gust" else tracks.get("flight")
    if track is not None:
        _check(track.shape == rec["pos"].shape and np.allclose(track, rec["pos"], rtol=0,
                                                                atol=1e-9),
               f"{label}: replayed track differs from the scored flight")
    running = _running_score(name, spec, lg, episode.duration)
    final = None if running is None else float(running[-1])
    details = result.details if result is not None else {}
    if result is not None and result.error is None:
        if name == "gust":
            seed_info = next(s for s in details["per_seed"] if s["seed"] == seed)
            _check(abs(final - seed_info["score"]) < 1e-3 and
                   abs(t_end - seed_info["t_end"]) < 1e-3, f"{label}: seed score mismatch")
        elif name == "soaring":
            _check(abs(final - result.score) < 1e-6, f"{label}: running score {final} != "
                                                     f"{result.score}")
        elif name == "agility":
            _check(final == result.score, f"{label}: gates {final} != {result.score}")
        elif name == "efficiency" and details.get("reason") == "ok":
            _check(abs(final - result.score) < 1e-6 * max(1.0, abs(result.score)),
                   f"{label}: running score {final} != {result.score}")
        elif name == "featherweight":
            _check(not details["qualified"] or t_end > gust.CALM_TIME,
                   f"{label}: qualified, but the replay did not survive the calm phase")

    # --- poses -----------------------------------------------------------------
    rate = pose_rate(spec)
    times = sample_times(t_end, rate)
    moving = export.moving_part_names(sim)
    smp = export.resample(rec, rate, 1, moving, time=times)
    pb, qb = smp["body_pos"], smp["body_quat"]
    qb = _continuous(qb / np.linalg.norm(qb, axis=1, keepdims=True))
    Rb = _qmat(qb)
    pp, qp = smp["part_pos"][:, 1:], smp["part_quat"][:, 1:]
    local_p = np.einsum("kji,kpj->kpi", Rb, pp - pb[:, None, :])
    local_q = _qmul(_qconj(qb)[:, None, :], qp)
    local_q /= np.linalg.norm(local_q, axis=-1, keepdims=True)
    local_q = _continuous(local_q)
    P = local_p.shape[1]
    varies = [bool(np.ptp(local_p[:, j], axis=0).max() > 1e-7) for j in range(P)]
    static = [None if varies[j] else [round(float(v), 7) for v in local_p[0, j]]
              for j in range(P)]
    moving_idx = [j for j in range(P) if varies[j]]
    arrays = {"body_pos": pb.astype(np.float32),
              "body_quat": np.round(qb * Q).astype(np.int16),
              "part_quat": np.round(local_q * Q).astype(np.int16)}
    scales = {}
    if moving_idx:
        mp = local_p[:, moving_idx]
        scale = max(float(np.abs(mp).max()), 1e-6) / 32000.0
        arrays["part_pos"] = np.round(mp / scale).astype(np.int16)
        scales["part_pos"] = scale

    # --- telemetry -------------------------------------------------------------
    tc = lg.column("t")
    tt = sample_times(t_end, TELEMETRY_HZ)
    lin = lambda v: np.interp(tt, tc, v)                                  # noqa: E731
    stepped = lambda v: v[np.clip(np.searchsorted(tc, tt + 1e-9, "right") - 1, 0,  # noqa: E731
                                  len(v) - 1)]
    pos = np.array([r["pos"] for r in lg.rows])
    vel = np.array([r["vel"] for r in lg.rows])
    wind = np.array([r["wind"] for r in lg.rows])
    energy = lin(lg.column("energy"))
    power = np.empty_like(tt)
    power[1:] = np.diff(energy) / np.maximum(np.diff(tt), 1e-9)
    ctrl_dt = np.diff(tc)
    power[0] = (lg.rows[1]["energy"] - lg.rows[0]["energy"]) / ctrl_dt[0] if len(tc) > 1 else 0.0
    cols = {
        "t": tt, "x": lin(pos[:, 0]), "y": lin(pos[:, 1]), "z": lin(pos[:, 2]),
        "speed": lin(np.linalg.norm(vel, axis=1)),
        "airspeed": lin(np.linalg.norm(vel - wind, axis=1)),
        "climb": lin(vel[:, 2]), "power": power, "energy": energy,
        "freq": lin(lg.column("freq")), "fold": lin(lg.column("fold")),
        "tail_fan": lin(lg.column("tail_fan")),
        "wind_x": lin(wind[:, 0]), "wind_y": lin(wind[:, 1]), "wind_z": lin(wind[:, 2]),
    }
    if sim.battery_J is not None:
        cols["battery"] = lin(lg.column("battery"))
    target = np.array([r["target"] for r in lg.rows])
    if np.all(np.isfinite(target)):
        cols["target_dist"] = lin(np.linalg.norm(pos - target, axis=1))
    if name == "gust" or name == "featherweight":
        cols["intensity"] = np.array([gust.intensity(x) for x in tt])
    if running is not None and name != "gust":
        cols["score"] = stepped(running) if name == "agility" else lin(running)
    if name == "gust":
        cols["score"] = cols["intensity"]
    if "cleared" in lg.rows[0]:
        for key in ("cleared", "missed", "gate"):
            cols[key] = stepped(lg.column(key))
    arrays["telemetry"] = np.column_stack(list(cols.values())).astype(np.float32)

    # --- scene -----------------------------------------------------------------
    task = episode.task or {}
    scene: dict = {"start": list(START_POS), "ground_z": 0.0}
    course = episode.course
    if name == "agility":
        reached = int(course.active)
        last = min(len(course.centres), reached + 2)
        scene["gates"] = np.asarray(course.centres[:last]).round(4).tolist()
        scene["gate_radius"] = float(course.radius)
        scene["gate_events"] = lg.events
    if name in ("gust", "featherweight"):
        scene["pace"] = {"speed": float(task["cruise_speed"]),
                         "fail_radius": float(task["fail_radius"]),
                         "calm_time": float(task["calm_time"]), "ramp": float(task["ramp"]),
                         "max_intensity": gust.MAX_INTENSITY}
        scene["wind"] = "spatially uniform turbulence (telemetry wind_x/y/z)"
    if name == "soaring":
        scene["ribbon"] = {k: float(v) for k, v in task["ridge"].items()}
    if episode.battery_J is not None:
        scene["battery_J"] = float(episode.battery_J)
    if name == "efficiency":
        from .challenges import efficiency
        scene["altitude_tolerance"] = efficiency.ALTITUDE_TOLERANCE

    crashed, stopped = bool(rec["crashed"]), bool(rec["stopped"])
    if name == "gust" or name == "featherweight":
        reason = "crash" if crashed else ("left radius" if stopped else "survived")
        if name == "featherweight":
            reason = ("crash" if crashed else "left radius" if stopped
                      else "survived the calm phase")
    elif name == "efficiency":
        reason = details.get("reason", "crashed" if crashed else "ok")
    else:
        reason = "crashed" if crashed else ("ended by the course" if stopped else "time up")
    header = {
        "format": SITE_FORMAT, "kind": "replay", "model": spec.name, "challenge": name,
        "seed": seed, "t_end": t_end, "duration": float(episode.duration),
        "crashed": crashed, "stopped": stopped, "reason": reason,
        "pose_rate": rate, "pose_count": len(times),
        "parts": ["fuselage"] + [f"wing{i}" for i in range(sim.kin.n_wings)] + list(moving),
        "static_pos": static, "moving_pos": moving_idx,
        "scales": scales, "telemetry_rate": TELEMETRY_HZ,
        "telemetry_columns": list(cols), "telemetry_count": len(tt),
        "running_score_final": final, "task": _clean(export._jsonable(task)),
        "scene": _clean(scene), "control_rate": float(spec.control_rate),
        "f_max": float(spec.limits.f_max),
    }
    size = write_container(out_path, _clean(header), arrays)
    return {"seed": seed, "t_end": round(t_end, 4), "reason": reason, "crashed": crashed,
            "bytes": size, "frames": len(times)}


# --------------------------------------------------------------------------------------
# Per model
# --------------------------------------------------------------------------------------

def model_info(spec) -> dict:
    """Mass, size and the values the fairness rules limit."""
    from . import spec as S
    tips = [2 * math.pi * spec.limits.f_max * math.radians(spec.limits.stroke_amp_max_deg)
            * w.span for w in spec.wings]
    return _clean({
        "name": spec.name, "author": spec.author, "mass_g": spec.mass * 1000.0,
        "wingspan_m": spec.wingspan, "wing_area_cm2": spec.wing_area * 1e4,
        "body_length_m": spec.body.length, "n_wing_pairs": len(spec.wings),
        "surfaces": [w.surface for w in spec.wings],
        "folding": bool(spec.folds), "fanning_tail": bool(spec.tail.fans),
        "cruise_speed": spec.cruise_speed, "launch_speed": spec.launch.speed,
        "f_max_hz": spec.limits.f_max, "control_rate_hz": spec.control_rate,
        "style": getattr(spec.visual, "style", None),
        "fairness": {
            "mass_g": {"value": spec.mass * 1000, "min": S.MASS_MIN * 1000,
                       "max": S.MASS_MAX * 1000},
            "min_mass_g": {"value": spec.min_mass * 1000,
                           "rule": "mass >= structural mass floor"},
            "wing_loading": {"value": spec.wing_loading, "min": S.WING_LOADING_MIN,
                             "unit": "kg/m^2"},
            "tip_speed": {"value": max(tips), "max": S.TIP_SPEED_MAX, "unit": "m/s",
                          "per_pair": tips},
            "launch_speed": {"value": spec.launch.speed,
                             "max": S.LAUNCH_SPEED_MAX_FACTOR * spec.cruise_speed,
                             "unit": "m/s"},
            "power_limit_W": {"value": spec.power_limit, "per_kg": S.POWER_LIMIT_PER_KG},
            "soaring_battery_J": {"value": spec.mass * 100.0, "per_kg": 100.0},
        },
    })


def build_model_data(folder, out_dir, names, durations=None, seeds=gust.SEEDS) -> dict:
    """Fly one model on the challenges, write its geometry and replays.
    Returns ``{"document": results document, "model": info, "replays": ...}``."""
    folder, out_dir = Path(folder), Path(out_dir)
    entry = load_model(folder)
    spec = entry.spec
    params = {}
    if durations:
        for n, d in durations.items():
            params[n] = {"duration": d}
        params.setdefault("gust", {})["seeds"] = tuple(seeds)
    results = run_challenges(entry, names, params)
    document = results_json(spec, folder.name, results)

    from .sim import Simulation
    header, arrays = model_geometry(Simulation(spec))
    geo_bytes = write_container(out_dir / "models" / f"{spec.name}.bin", header, arrays)

    replays = {}
    for name in names:
        files = []
        for seed, ep in replay_episodes(spec, name, durations, list(seeds)):
            fname = f"{spec.name}-s{seed}.bin" if name == "gust" else f"{spec.name}.bin"
            entry_ = build_replay(entry, name, seed, ep, results.get(name),
                                  out_dir / "replays" / name / fname)
            entry_["file"] = f"replays/{name}/{fname}"
            files.append(entry_)
        replays[name] = files
    return {"document": document, "model": model_info(spec), "replays": replays,
            "geometry": {"file": f"models/{spec.name}.bin", "bytes": geo_bytes}}


# --------------------------------------------------------------------------------------
# Leaderboard and index
# --------------------------------------------------------------------------------------

def leaderboard_data(documents: list[dict], names) -> dict:
    """Ranked rows per challenge, with :mod:`ornizoo.leaderboard`'s own ranking
    and notes (the same table ``ornizoo leaderboard`` writes)."""
    from . import leaderboard as lb
    out = {}
    for name in names:
        ranked, others = lb._rows(documents, name)
        rows = []
        for rank, r in [(i, r) for i, r in enumerate(ranked, 1)] + [(None, r) for r in others]:
            rows.append({
                "rank": rank, "model": r["model"], "author": r["author"],
                "mass_g": r["mass_g"], "score": r["score"], "score_text": lb._fmt(r["score"]),
                "unit": CHALLENGES[name].UNIT, "details": r["details"], "error": r["error"],
                "note": lb._note(name, r), "gust_qualified": r["gust_qualified"],
                "ok": _row_ok(name, r),
            })
        out[name] = rows
    return _clean(out)


def _row_ok(name: str, row: dict) -> bool:
    """Did the scored run complete without a failure (crash, disqualification)?"""
    d = row["details"] or {}
    if row["error"]:
        return False
    if name == "gust":
        return bool(d.get("qualified")) and all(s["reason"] != "crash"
                                                for s in d.get("per_seed", []))
    if name in ("soaring", "agility"):
        return not d.get("crashed", False)
    if name == "efficiency":
        return d.get("reason") == "ok"
    if name == "featherweight":
        return bool(d.get("qualified"))
    return True


def challenge_info(name: str) -> dict:
    m = CHALLENGES[name]
    return {"name": name, "title": m.TITLE, "question": m.QUESTION, "unit": m.UNIT,
            "higher_is_better": m.HIGHER_IS_BETTER, "rules": (m.__doc__ or "").strip(),
            "source": f"ornizoo/challenges/{name}.py", **DESCRIPTIONS.get(name, {}),
            "replay_note": REPLAY_NOTES.get(name, "")}


def _worker(args):
    folder, out_dir, names, durations, seeds = args
    t0 = _time.perf_counter()
    data = build_model_data(folder, out_dir, names, durations, seeds)
    data["seconds"] = _time.perf_counter() - t0
    return data


def build(out_dir="site/data", models_dir="models", only=None, names=None, quick=False,
          jobs: int = 1, results_dir="results", log=print) -> dict:
    """Build ``out_dir`` (see module docstring); return the index document."""
    from . import leaderboard as lb
    out_dir = Path(out_dir)
    names = list(CHALLENGES) if names is None else [n for n in CHALLENGES if n in names]
    if "featherweight" in names and "gust" not in names:
        names = ["gust"] + names
        names = [n for n in CHALLENGES if n in names]
    folders = lb.model_folders(models_dir)
    if only:
        folders = [f for f in folders if f.name in set(only)]
    if not folders:
        raise SystemExit(f"no models found in {models_dir}")
    durations = dict(QUICK_DURATIONS) if quick else None
    seeds = gust.SEEDS[:1] if quick else gust.SEEDS
    for sub in ("models", "replays"):
        if (out_dir / sub).is_dir():
            shutil.rmtree(out_dir / sub)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(f, out_dir, names, durations, seeds) for f in folders]
    log(f"flying {len(folders)} model(s) x {len(names)} challenge(s)"
        + (" (QUICK: shortened, not official)" if quick else "") + f" with {jobs} job(s)")
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            outputs = list(pool.map(_worker, tasks))
    else:
        outputs = [_worker(t) for t in tasks]
    for o in outputs:
        log(f"  {o['model']['name']:<14} {o['seconds']:6.1f} s")
    documents = [o["document"] for o in outputs]
    match = {}
    for o in outputs:
        committed = lb.read_json(Path(results_dir) / f"{o['document']['folder']}.json")
        match[o["model"]["name"]] = (None if committed is None or quick else
                                     json.dumps(committed, sort_keys=True)
                                     == json.dumps(_clean(o["document"]), sort_keys=True)
                                     or _same_scores(committed, o["document"]))
    index = {
        "format": SITE_FORMAT, "ornizoo_version": __version__, "quick": bool(quick),
        "durations": durations, "gust_seeds": list(seeds),
        "source": ("fresh simulation of every model, as `ornizoo leaderboard --rerun`; "
                   "ranking and notes from ornizoo.leaderboard"),
        "results_match_committed": match,
        "challenges": {n: challenge_info(n) for n in names},
        "models": {o["model"]["name"]: dict(o["model"], geometry=o["geometry"]["file"])
                   for o in outputs},
        "leaderboard": leaderboard_data(documents, names),
        "replays": {n: {o["model"]["name"]: o["replays"][n] for o in outputs} for n in names},
        "documents": _clean(documents),
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1, allow_nan=False) + "\n",
                                        encoding="utf-8", newline="\n")
    total = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    log(f"wrote {out_dir} ({total / 1e6:.1f} MB)")
    if not quick and not all(v in (True, None) for v in match.values()):
        log("WARNING: scores differ from results/*.json: " + json.dumps(match))
    return index


def _same_scores(a: dict, b: dict) -> bool:
    ca, cb = a.get("challenges", {}), b.get("challenges", {})
    return set(ca) == set(cb) and all(ca[k].get("score") == cb[k].get("score") for k in ca)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _add_build_args(p) -> None:
    p.add_argument("--out", default="site/data", help="output folder (default site/data)")
    p.add_argument("--models", default="models", help="models directory (default models)")
    p.add_argument("--only", nargs="*", default=None, metavar="MODEL",
                   help="only these model folders (default: every model)")
    p.add_argument("--challenges", nargs="*", default=None, choices=list(CHALLENGES),
                   help="only these challenges (default: all)")
    p.add_argument("--jobs", type=int, default=4, help="models flown in parallel (default 4)")
    p.add_argument("--quick", action="store_true",
                   help="shortened episodes and one gust seed (a preview; NOT official scores)")


def _add_serve_args(p) -> None:
    p.add_argument("--dir", default="site", help="folder to serve (default site)")
    p.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    p.add_argument("--bind", default="127.0.0.1", help="address (default 127.0.0.1)")


def _add_subcommands(sub) -> None:
    b = sub.add_parser("build", help="fly every model on every challenge and write site/data/")
    _add_build_args(b)
    b.set_defaults(func=cmd_site_build)
    s = sub.add_parser("serve", help="serve site/ locally (static files, correct MIME types)")
    _add_serve_args(s)
    s.set_defaults(func=cmd_site_serve)


def add_site(subparsers) -> None:
    p = subparsers.add_parser("site", help="build or serve the static web site (site/)")
    _add_subcommands(p.add_subparsers(dest="site_command", required=True))


def cmd_site_build(args) -> None:
    build(args.out, args.models, args.only, args.challenges, args.quick, args.jobs)


def cmd_site_serve(args) -> None:
    """Like ``python -m http.server``, but with fixed MIME types: on some
    Windows machines the registry maps ``.js`` to text/plain, which browsers
    refuse for ES modules."""
    import functools
    import http.server

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                          ".js": "text/javascript", ".mjs": "text/javascript",
                          ".json": "application/json", ".css": "text/css",
                          ".bin": "application/octet-stream", ".html": "text/html",
                          ".png": "image/png", ".svg": "image/svg+xml",
                          ".jpg": "image/jpeg", ".webp": "image/webp",
                          ".mp4": "video/mp4"}

    handler = functools.partial(Handler, directory=str(Path(args.dir).resolve()))
    with http.server.ThreadingHTTPServer((args.bind, args.port), handler) as httpd:
        print(f"serving {args.dir} at http://{args.bind}:{args.port}/ (Ctrl+C to stop)",
              flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ornizoo.website",
                                 description="Build or serve the static web site.")
    _add_subcommands(ap.add_subparsers(dest="cmd", required=True))
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
