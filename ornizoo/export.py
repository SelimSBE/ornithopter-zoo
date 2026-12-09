"""Export a real simulated flight as a self-contained animation file.

The file is what the Blender renderer (``tools/blender/render_flight.py``,
see ``docs/rendering.md``) imports; nothing in it is hand-animated:

* the flight is one episode flown with the model's own controller through
  the challenge machinery (:class:`ornizoo.challenges.common.EpisodeRunner`:
  same start, task, course, wind, battery and stop rules as the challenges);
* the geometry is the engine's own visual model, read from the compiled
  MuJoCo model at export time (so it is whatever :mod:`ornizoo.visuals`
  currently generates: meshes, primitive eyes, palette colours, materials);
* the motion is sampled ``subframes`` times per output frame (wing frames at
  every physics step, body pose interpolated between control steps), so a
  renderer can do real motion blur on a 30 Hz wingbeat.

The export only reads the simulation: scores and physics are untouched.

Command line::

    python -m ornizoo.export models/crow --challenge agility --seconds 6 --out flight.npz
    python -m ornizoo.export models/hummingbird --seconds 5 --fps 30 --subframes 16 --out hb.npz

File format (numpy ``.npz``, no pickled objects; load with
``np.load(path)``; all positions in metres, world frame of the simulation:
x forward at the start, y left, z up; quaternions w, x, y, z):

==========================  ============================================================
``meta``                    0-d string, JSON: format version, model name/style/wingspan/
                            mass, fps, subframes, n_frames, challenge, context (gates,
                            updraft ribbon, pace target ...), part list with materials
``time``                    (K,) sample times, s; K = n_frames * subframes + 1, uniform
``body_pos`` / ``body_quat`` (K, 3) / (K, 4) fuselage pose
``part_pos`` / ``part_quat`` (K, P, 3) / (K, P, 4) pose of every visual body: fuselage,
                            wing0, wing1 ..., then the moving parts (hand0 ...,
                            tail0 ...: folding hands, fanned tail feathers)
``wing_fold_frac`` etc.     (K, W) wing visual state (fold_frac, valve_open, camber),
                            ``tail_fan`` (K,), from ``sim.wing_visual_state`` when the
                            engine has it, else neutral defaults (0, 0, 0, 1)
``wingbeat_freq``           (K,) effective wingbeat frequency, Hz
``target``                  (K, 3) course target (NaN when the course has none)
``track_t`` / ``track_pos``  control-step times and positions (unsmoothed)
``mesh{k}_verts``           (V, 3) float32 vertices of mesh k in its BODY frame
``mesh{k}_faces``           (F, 3) int32 triangles
``mesh{k}_colors``          (F, 3, 4) float32 sRGB(A) colour per face corner (palette
                            texture x material colour)
``mesh{k}_uv``              (F, 3, 2) float32 texture coordinates per face corner
``palette``                 (H, W, 3) uint8 palette texture (for reference)
==========================  ============================================================

``meta["meshes"][k]`` gives ``body`` (index into the part list), ``name``,
``material`` (engine material name) and ``look``: a material hint
(``shell``, ``blade``, ``membrane``, ``glossy``, ``metal``, ``satin``,
``matte``, ``sheen``, ``eye``, ``glint``, ``glow`` ...) plus the engine's
``rgba``, ``specular``, ``shininess`` and ``emission``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from .challenges import make_episode
from .challenges.common import START_POS, EpisodeRunner
from .loader import load_model

FORMAT = "ornizoo-flight/1"

#: Neutral wing visual state (used when the engine has no ``wing_visual_state``).
NEUTRAL_WING = {"fold_frac": 0.0, "valve_open": 0.0, "camber": 0.0}
NEUTRAL_TAIL_FAN = 1.0


# --------------------------------------------------------------------------------------
# Geometry: the engine's compiled visual model
# --------------------------------------------------------------------------------------

def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _prim_mesh(gtype: int, size: np.ndarray, n: int = 24):
    """Triangle mesh of a primitive geom in its geom frame (spheres,
    ellipsoids, capsules, cylinders, boxes: what the visual models use for
    eyes and small details)."""
    G = mujoco.mjtGeom
    if gtype == G.mjGEOM_BOX:
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return v * size[:3], f
    # UV sphere, stretched (ellipsoid) or split into a capsule/cylinder.
    rings, segs = n // 2, n
    th = np.linspace(0, math.pi, rings + 1)
    ph = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    v = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    faces = []
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            c, d = a + segs, b + segs
            if i > 0:
                faces.append((a, c, b))
            if i < rings - 1:
                faces.append((b, c, d))
    f = np.array(faces)
    if gtype == G.mjGEOM_SPHERE:
        return v * size[0], f
    if gtype == G.mjGEOM_ELLIPSOID:
        return v * size[:3], f
    if gtype in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        r, half = size[0], size[1]
        v = v * r
        if gtype == G.mjGEOM_CYLINDER:
            v[:, 2] = np.sign(v[:, 2]) * half
        else:
            v[:, 2] += np.sign(v[:, 2]) * half
        return v, f
    return None


def _look(material: str) -> str:
    """Material hint from the engine material name (``viz_shell`` -> ``shell``)."""
    name = material or "default"
    return name[4:] if name.startswith("viz_") else name


def _texture(model, mat_id: int):
    """(H, W, C) uint8 RGB texture of a material, or None."""
    if mat_id < 0:
        return None
    tex = int(model.mat_texid[mat_id, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
    if tex < 0:
        return None
    h, w, c = int(model.tex_height[tex]), int(model.tex_width[tex]), int(model.tex_nchannel[tex])
    adr = int(model.tex_adr[tex])
    return model.tex_data[adr:adr + h * w * c].reshape(h, w, c)


def visual_geometry(model, part_bodies: list[str]) -> tuple[list[dict], np.ndarray | None]:
    """Every visual geom of the given bodies as a triangle mesh in its BODY
    frame, with per-corner colours and a material description.

    Reads the compiled engine model, so it follows :mod:`ornizoo.visuals`
    automatically. The invisible collision hull (geom group 3) is skipped."""
    body_index = {model.body(name).id: k for k, name in enumerate(part_bodies)}
    meshes, palette = [], None
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b not in body_index or int(model.geom_group[g]) >= 3:
            continue
        gtype = int(model.geom_type[g])
        mat = int(model.geom_matid[g])
        mat_name = model.mat(mat).name if mat >= 0 else ""
        rgba = (np.array(model.mat_rgba[mat], float) if mat >= 0
                else np.array(model.geom_rgba[g], float))
        uv = None
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[g])
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
            verts = np.array(model.mesh_vert[va:va + vn], float)
            faces = np.array(model.mesh_face[fa:fa + fn], np.int64)
            tn = int(model.mesh_texcoordnum[mid])
            if tn > 0:
                ta = int(model.mesh_texcoordadr[mid])
                tc = np.array(model.mesh_texcoord[ta:ta + tn], float)
                uv = tc[np.array(model.mesh_facetexcoord[fa:fa + fn], np.int64)]   # (F, 3, 2)
            name = model.mesh(mid).name or f"mesh{mid}"
        else:
            prim = _prim_mesh(gtype, np.array(model.geom_size[g], float))
            if prim is None:
                continue
            verts, faces = prim
            name = model.geom(g).name or f"{model.body(b).name}_geom{g}"
        # Geom frame -> body frame (MuJoCo re-centres meshes; geom_pos/quat undo it).
        R = _quat_mat(model.geom_quat[g])
        verts = verts @ R.T + np.array(model.geom_pos[g], float)
        # Colour per face corner: palette texture (sRGB) x material rgba.
        F = len(faces)
        colors = np.empty((F, 3, 4), np.float32)
        colors[:] = rgba
        tex = _texture(model, mat)
        if tex is not None and uv is not None:
            palette = tex[..., :3] if palette is None else palette
            h, w = tex.shape[:2]
            # MuJoCo samples 2D textures with v measured from the top row.
            px = np.clip((uv[..., 0] * w).astype(int), 0, w - 1)
            py = np.clip((uv[..., 1] * h).astype(int), 0, h - 1)
            colors[..., :3] *= tex[py, px, :3] / 255.0
        meshes.append({
            "name": name, "body": body_index[b], "verts": verts.astype(np.float32),
            "faces": faces.astype(np.int32), "colors": colors,
            "uv": (uv if uv is not None else np.zeros((F, 3, 2))).astype(np.float32),
            "material": mat_name, "look": _look(mat_name),
            "rgba": [round(float(x), 4) for x in rgba],
            "specular": float(model.mat_specular[mat]) if mat >= 0 else 0.5,
            "shininess": float(model.mat_shininess[mat]) if mat >= 0 else 0.5,
            "emission": float(model.mat_emission[mat]) if mat >= 0 else 0.0,
            "primitive": gtype != mujoco.mjtGeom.mjGEOM_MESH,
        })
    return meshes, palette


# --------------------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------------------

def wing_state(sim, n_wings: int) -> tuple[np.ndarray, float]:
    """Adapter over ``sim.wing_visual_state``: (W, 3) array of (fold_frac,
    valve_open, camber) and the tail fan factor. Neutral defaults for an
    engine (or a field) that does not provide them, so the file format does
    not change when the engine gains folding or feather valves."""
    out = np.array([[NEUTRAL_WING[k] for k in ("fold_frac", "valve_open", "camber")]] * n_wings,
                   float)
    fan = NEUTRAL_TAIL_FAN
    try:
        state = getattr(sim, "wing_visual_state", None)
    except Exception:  # noqa: BLE001 - a half-built engine feature must not break exports
        state = None
    if state is None:
        return out, fan
    for i, w in enumerate(list(getattr(state, "wings", ()))[:n_wings]):
        for j, key in enumerate(("fold_frac", "valve_open", "camber")):
            v = getattr(w, key, None)
            if v is not None and np.isfinite(v):
                out[i, j] = float(v)
    v = getattr(state, "tail_fan", None)
    if v is not None and np.isfinite(v):
        fan = float(v)
    return out, fan


def _context(episode, spec) -> dict:
    """Challenge geometry worth showing (JSON-ready)."""
    ctx: dict = {"start": list(START_POS)}
    course, task = episode.course, episode.task or {}
    if course is not None and hasattr(course, "centres"):
        ctx["gates"] = np.asarray(course.centres).round(4).tolist()
        ctx["gate_radius"] = float(course.radius)
    if "ridge" in task:
        ctx["ribbon"] = {k: float(v) for k, v in task["ridge"].items()}
    if task.get("name") == "gust":
        ctx["pace"] = {"speed": float(task.get("cruise_speed", 0.0)),
                       "fail_radius": float(task.get("fail_radius", 0.0)),
                       "calm_time": float(task.get("calm_time", 0.0))}
    if episode.battery_J is not None:
        ctx["battery_J"] = float(episode.battery_J)
    return ctx


def tour_episode(spec, seconds: float):
    """A short showcase route for hoverers (:class:`ornizoo.showcase.TourCourse`):
    visit a few points a couple of wingspans apart, hovering at each. The
    controller tracks a moving target, as in the gust challenge."""
    from .challenges.common import Episode
    from .showcase import TourCourse

    b = float(spec.wingspan)
    x0 = np.asarray(START_POS, float)
    pts = [x0, x0 + (1.8 * b, 0.9 * b, 0.4 * b), x0 + (2.6 * b, -0.6 * b, 0.1 * b),
           x0 + (0.8 * b, -1.0 * b, -0.2 * b)]
    course = TourCourse(pts, dwell=0.8, speed=max(0.3, 3.0 * b), settle=0.6)
    return Episode(task={"name": "tour"}, duration=seconds, course=course)


def record(entry, challenge: str | None = None, seconds: float = 6.0, seed: int | None = None,
           *, episode=None, hook=None):
    """Fly ``seconds`` of one episode; return the raw per-step data.

    The loop is :class:`EpisodeRunner` (the challenges' own). After every
    control step the wing frames of all its physics steps are read from the
    engine's precomputed plan (read-only).

    ``episode`` (optional) is flown instead of the one named by
    ``challenge``/``seed``; ``hook(sim, runner)`` (optional) is called, read
    only, at the start and after every control step (the web site's build
    uses it to log telemetry)."""
    spec = entry.spec
    given = episode is not None
    if given:
        pass
    elif challenge == "tour":
        episode = tour_episode(spec, seconds)
    else:
        episode = make_episode(spec, challenge)
    if seed is not None and not given:
        episode.seed = seed
        if challenge == "gust":     # the gust field is seeded too
            from .challenges import gust
            episode = gust.episode(spec, seed)
    runner = EpisodeRunner(entry, episode)
    sim = runner.sim
    W = sim.kin.n_wings
    root = np.asarray(sim.kin.root, float)

    def frames_now():
        sim.update_visuals()
        R = sim.rotation
        span, chord = [], []
        for i in range(W):
            basis = R.T @ _quat_mat(sim.data.mocap_quat[sim.model.body(f"wing{i}").mocapid[0]])
            chord.append(basis[:, 0])
            span.append(basis[:, 1])
        return np.array(span), np.array(chord)

    def moving_now():
        """Hand span directions (W, 3) and tail fan of the current step."""
        geo = getattr(sim, "_geo_last", None) or {}
        hs = geo.get("hand_span")
        hs = np.zeros((W, 3)) if hs is None else np.asarray(hs, float)
        return hs, float(getattr(sim, "_tail_fan", 1.0))

    ctrl_t, pos, quat, target, freq, wstate, fan = [], [], [], [], [], [], []

    def snap():
        ctrl_t.append(sim.t)
        pos.append(sim.pos.copy())
        quat.append(np.array(sim.data.qpos[3:7], float))
        tgt, _ = runner.course.observe_args(sim.t)
        target.append(np.full(3, np.nan) if tgt is None else np.asarray(tgt, float))
        freq.append(float(getattr(sim, "freq", 0.0)))
        ws, f = wing_state(sim, W)
        wstate.append(ws)
        fan.append(f)
        if hook is not None:
            hook(sim, runner)

    snap()
    s0, c0 = frames_now()
    h0, f0 = moving_now()
    wing_t, spans, chords = [np.array([sim.t])], [s0[None]], [c0[None]]
    hands, fans = [h0[None]], [np.array([f0])]
    dt = spec.physics_dt
    ended = False
    n_steps = int(round(seconds * spec.control_rate))
    for _ in range(n_steps):
        t_before = sim.t
        ended = runner.step()
        plan_span = getattr(sim, "_plan_span", None)
        plan_chord = getattr(sim, "_plan_chord", None)
        if plan_span is not None and plan_chord is not None and len(plan_span) > 1:
            n = len(plan_span)
            wing_t.append(t_before + dt * np.arange(1, n + 1))
            spans.append(np.asarray(plan_span, float))
            chords.append(np.asarray(plan_chord, float))
            # Folding hands and tail fan, per physics step (same plan).
            pg = getattr(sim, "_plan_geo", None) or {}
            hs = pg.get("hand_span")
            hands.append(np.zeros((n, W, 3)) if hs is None or len(hs) != n
                         else np.asarray(hs, float))
            pf = getattr(sim, "_plan_fan", None)
            fans.append(np.full(n, moving_now()[1]) if pf is None or len(pf) != n
                        else np.asarray(pf, float))
        else:
            s, c = frames_now()
            wing_t.append(np.array([sim.t]))
            spans.append(s[None])
            chords.append(c[None])
            h, f = moving_now()
            hands.append(h[None])
            fans.append(np.array([f]))
        snap()
        if ended:
            break
    return {
        "sim": sim, "episode": episode, "root": root, "crashed": bool(sim.crashed),
        "stopped": bool(runner.stopped),
        "ctrl_t": np.array(ctrl_t), "pos": np.array(pos), "quat": np.array(quat),
        "target": np.array(target), "freq": np.array(freq), "wstate": np.array(wstate),
        "fan": np.array(fan), "wing_t": np.concatenate(wing_t),
        "span": np.concatenate(spans), "chord": np.concatenate(chords),
        "hand_span": np.concatenate(hands), "step_fan": np.concatenate(fans),
    }


def moving_part_names(sim) -> list[str]:
    """Visual bodies that move relative to the wings (folding hands, fanned
    tail feathers), in the order of ``visuals.moving_part_poses``."""
    from . import visuals
    vis = getattr(sim, "_vis", None)
    if vis is None or not hasattr(visuals, "moving_part_poses"):
        return []
    W = sim.kin.n_wings
    z = np.zeros((W, 3))
    z[:, 1] = 1.0
    c = np.zeros((W, 3))
    c[:, 0] = 1.0
    return [name for name, _, _ in visuals.moving_part_poses(
        vis, np.zeros(3), np.eye(3), sim.kin.root, z, c, z, 1.0)]


def _interp(t_src, values, t):
    """Linear interpolation along axis 0 of an (N, ...) array."""
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(t, t_src, flat[:, j]) for j in range(flat.shape[1])], -1)
    return out.reshape((len(t),) + values.shape[1:])


def _continuous_quats(q: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive quaternions are in the same hemisphere."""
    q = q.copy()
    for k in range(1, len(q)):
        if np.dot(q[k - 1], q[k]) < 0:
            q[k] = -q[k]
    return q


def _mat_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def resample(rec: dict, fps: float, subframes: int, moving: list[str] | None = None,
             time: np.ndarray | None = None) -> dict:
    """Uniform samples (``fps * subframes`` per second) of the body pose and
    of every visual part's pose: fuselage, wings, then the ``moving`` parts
    (hands, tail feathers) posed by ``visuals.moving_part_poses`` exactly
    as ``Simulation.update_visuals`` does. ``time`` (optional, increasing,
    within the flight) replaces the uniform sample times."""
    t_end = float(rec["ctrl_t"][-1])
    if time is None:
        n_frames = max(1, int(math.floor(t_end * fps + 1e-9)))
        K = n_frames * subframes + 1
        time = np.linspace(0.0, n_frames / fps, K)
        time = np.minimum(time, t_end)
    else:
        time = np.minimum(np.asarray(time, float), t_end)
        K = len(time)
        n_frames = K - 1
    pos = _interp(rec["ctrl_t"], rec["pos"], time)
    q = _interp(rec["ctrl_t"], _continuous_quats(rec["quat"]), time)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # Wing frames (body frame), interpolated between physics steps and
    # re-orthonormalised.
    wt = rec["wing_t"]
    span = _interp(wt, rec["span"], time)
    chord = _interp(wt, rec["chord"], time)
    span /= np.maximum(np.linalg.norm(span, axis=-1, keepdims=True), 1e-12)
    chord -= np.sum(chord * span, axis=-1, keepdims=True) * span
    chord /= np.maximum(np.linalg.norm(chord, axis=-1, keepdims=True), 1e-12)
    W = span.shape[1]
    moving = list(moving or [])
    P = W + 1 + len(moving)
    part_pos = np.zeros((K, P, 3))
    part_quat = np.zeros((K, P, 4))
    part_pos[:, 0], part_quat[:, 0] = pos, q
    root = rec["root"]
    if moving:
        from . import visuals
        hand = _interp(wt, rec["hand_span"], time)
        hand /= np.maximum(np.linalg.norm(hand, axis=-1, keepdims=True), 1e-12)
        fan_s = np.interp(time, wt, rec["step_fan"])
        vis = rec["sim"]._vis
    for k in range(K):
        R = _quat_mat(q[k])
        for i in range(W):
            # Same frame as Simulation.update_visuals: x = chord, y = span.
            basis = np.column_stack((chord[k, i], span[k, i], np.cross(chord[k, i], span[k, i])))
            part_pos[k, i + 1] = pos[k] + R @ root[i]
            part_quat[k, i + 1] = _mat_quat(R @ basis)
        if moving:
            poses = {name: (p, r) for name, p, r in visuals.moving_part_poses(
                vis, pos[k], R, root, span[k], chord[k], hand[k], float(fan_s[k]))}
            for j, name in enumerate(moving):
                p, r = poses[name]
                part_pos[k, W + 1 + j] = p
                part_quat[k, W + 1 + j] = _mat_quat(r)
    for i in range(P):
        part_quat[:, i] = _continuous_quats(part_quat[:, i])
    step = lambda arr: arr[np.clip(np.searchsorted(rec["ctrl_t"], time, side="right") - 1,
                                   0, len(arr) - 1)]
    tgt = rec["target"]
    target = (_interp(rec["ctrl_t"], tgt, time) if np.all(np.isfinite(tgt))
              else step(tgt))
    return {"time": time, "n_frames": n_frames, "body_pos": pos, "body_quat": q,
            "part_pos": part_pos, "part_quat": part_quat,
            "wing_fold_frac": _interp(rec["ctrl_t"], rec["wstate"][..., 0], time),
            "wing_valve_open": _interp(rec["ctrl_t"], rec["wstate"][..., 1], time),
            "wing_camber": _interp(rec["ctrl_t"], rec["wstate"][..., 2], time),
            "tail_fan": np.interp(time, rec["ctrl_t"], rec["fan"]),
            "wingbeat_freq": np.interp(time, rec["ctrl_t"], rec["freq"]),
            "target": target}


def recolored(spec, colors: str | None):
    """``spec`` with another colourway for the DRAWING only (the flight
    always uses the model's own spec): ``None``/"model" = unchanged,
    "style" = the style's default colours (the model's ``colors`` dropped),
    or ``"body=#eef0f3,accent=#1f60dc,wing=#f7f9ffcc"`` (hex RGB or RGBA)."""
    from dataclasses import replace
    if colors in (None, "", "model"):
        return spec
    if colors == "style":
        return replace(spec, visual=replace(spec.visual, colors=()))
    table = dict(spec.visual.colors)
    for item in colors.split(","):
        key, _, value = item.partition("=")
        h = value.strip().lstrip("#")
        if len(h) not in (6, 8) or not key.strip():
            raise ValueError(f"bad colour {item!r}: use name=#rrggbb or name=#rrggbbaa")
        table[key.strip()] = tuple(int(h[i:i + 2], 16) / 255.0 for i in range(0, len(h), 2))
    return replace(spec, visual=replace(spec.visual, colors=tuple(table.items())))


def export_flight(model_path, out, challenge: str | None = None, seconds: float = 6.0,
                  fps: float = 30.0, subframes: int = 16, seed: int | None = None,
                  colors: str | None = None) -> dict:
    """Fly, sample and write ``out`` (``.npz``). Returns the ``meta`` dict."""
    entry = load_model(model_path)
    spec = entry.spec
    if challenge == "free":
        challenge = None
    rec = record(entry, challenge, seconds, seed)
    sim = rec["sim"]
    W = sim.kin.n_wings
    moving = moving_part_names(sim)
    parts = ["fuselage"] + [f"wing{i}" for i in range(W)] + moving
    if colors in (None, "", "model"):
        vis_model = sim.model
    else:
        from .sim import build_model
        vis_model = build_model(recolored(spec, colors))
    meshes, palette = visual_geometry(vis_model, parts)
    smp = resample(rec, fps, subframes, moving)

    arrays = {k: np.asarray(v, np.float32 if k != "time" else np.float64)
              for k, v in smp.items() if k != "n_frames"}
    arrays["track_t"] = rec["ctrl_t"]
    arrays["track_pos"] = rec["pos"].astype(np.float32)
    if palette is not None:
        arrays["palette"] = np.asarray(palette, np.uint8)
    mesh_meta = []
    for k, m in enumerate(meshes):
        arrays[f"mesh{k}_verts"] = m["verts"]
        arrays[f"mesh{k}_faces"] = m["faces"]
        arrays[f"mesh{k}_colors"] = m["colors"]
        arrays[f"mesh{k}_uv"] = m["uv"]
        mesh_meta.append({key: m[key] for key in ("name", "body", "material", "look", "rgba",
                                                  "specular", "shininess", "emission",
                                                  "primitive")})
    style = getattr(spec.visual, "style", None)
    meta = {
        "format": FORMAT,
        "model": spec.name, "folder": str(Path(model_path).as_posix()),
        "style": style, "wingspan": float(spec.wingspan), "mass": float(spec.mass),
        "body_length": float(spec.body.length), "n_wings": W,
        "fps": float(fps), "subframes": int(subframes), "n_frames": int(smp["n_frames"]),
        "seconds": float(smp["time"][-1]), "physics_dt": float(spec.physics_dt),
        "control_rate": float(spec.control_rate),
        "colors": colors or "model",
        "challenge": challenge or "free", "task": _jsonable(rec["episode"].task),
        "seed": int(rec["episode"].seed), "crashed": rec["crashed"], "stopped": rec["stopped"],
        "context": _context(rec["episode"], spec),
        "parts": parts, "meshes": mesh_meta,
        "wing_state_fields": ["fold_frac", "valve_open", "camber", "tail_fan"],
        "units": "metres, seconds; quaternions (w, x, y, z); world z up",
    }
    arrays["meta"] = np.array(json.dumps(meta))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return meta


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool, str)) or x is None:
        return x.item() if isinstance(x, np.generic) else x
    return str(x)


def load_flight(path) -> tuple[dict, dict]:
    """``(meta, arrays)`` of an exported flight file."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta")))
    return meta, arrays


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ornizoo.export",
                                 description="Export a simulated flight for the Blender renderer.")
    ap.add_argument("model", help="model folder (models/<name>) or name")
    ap.add_argument("--challenge", default="free",
                    help="free (default), tour (a short hover route) or a flying "
                         "challenge: agility, gust, soaring")
    ap.add_argument("--seconds", type=float, default=6.0, help="simulated seconds (default 6)")
    ap.add_argument("--fps", type=float, default=30.0, help="output frame rate (default 30)")
    ap.add_argument("--subframes", type=int, default=16,
                    help="samples per frame, for motion blur (default 16)")
    ap.add_argument("--seed", type=int, default=None, help="episode seed (default: challenge's)")
    ap.add_argument("--colors", default=None,
                    help="colourway of the drawing only: model (default), style (the style's "
                         "default colours) or name=#hex,... overrides")
    ap.add_argument("--out", required=True, help="output .npz")
    args = ap.parse_args(argv)
    meta = export_flight(args.model, args.out, args.challenge, args.seconds, args.fps,
                         args.subframes, args.seed, args.colors)
    end = "crashed" if meta["crashed"] else ("course ended" if meta["stopped"] else "ok")
    print(f"{meta['model']}: {meta['challenge']}, {meta['seconds']:.2f} s, {meta['n_frames']} "
          f"frames x {meta['subframes']} subframes, {len(meta['meshes'])} meshes, {end} "
          f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
