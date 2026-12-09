"""Render an exported ornithopter flight in Blender with realistic scenery.

Runs inside Blender (headless)::

    blender -b -P tools/blender/render_flight.py -- --flight crow.npz --scene meadow --out out/crow
    blender -b -P tools/blender/render_flight.py -- --flight hb.npz --scene garden --out out/hb \
        --still 1920x1080 --still-time 2.4
    blender -b -P tools/blender/render_flight.py -- --flight crow.npz --scene meadow \
        --out out/crow --sequence 7          # stroboscopic multi-exposure still

The flight file comes from ``python -m ornizoo.export`` (see that module for
the format). What is REAL here: the flight path, body attitude and wing
motion (sampled ``subframes`` times per frame from the simulation, keyed on
fractional frames so motion blur sweeps the true wing arcs) and the
ornithopter geometry (the engine's own visual model). What is ART: the
scenery (Poly Haven CC0 assets fetched by ``tools/fetch_assets.py``,
procedural terrain/water), the materials, the lighting and the camera. The
flight is placed in the scene by a pure translation.

Scenes (small functions sharing one look, see :data:`SCENES`): ``garden``
(hummingbird, macro), ``pond`` (dragonfly, golden hour), ``meadow`` /
``hills`` (crow, open landscape).

Outputs in ``--out``: ``frames/f_0001.png ...`` (animation), ``clip.mp4``
(Blender's bundled FFmpeg), ``still.png`` / ``sequence.png``. GIF/WebP and
montages are made from the frames by ``tools/blender/render_all.py`` (normal
Python), which also runs the whole pipeline for every model.

Assets are read from ``$ORNIZOO_CACHE/assets`` (default
``~/.cache/ornithopter-zoo/assets``); the script stops with a clear message
when they are missing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

# =====================================================================================
# Arguments, cache, checks
# =====================================================================================


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="render_flight.py")
    ap.add_argument("--flight", required=True, help="flight .npz from ornizoo.export")
    ap.add_argument("--scene", default=None, help="garden | pond | meadow | hills (default by style)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--engine", default="auto", choices=["auto", "eevee", "cycles"],
                    help="auto = Cycles (measured fastest here); eevee is supported")
    ap.add_argument("--samples", type=int, default=0, help="render samples (0 = engine default)")
    ap.add_argument("--res", default="1280x720", help="clip resolution WxH")
    ap.add_argument("--start", type=float, default=None, help="clip start, flight seconds")
    ap.add_argument("--seconds", type=float, default=None, help="clip length, flight seconds")
    ap.add_argument("--slowmo", type=float, default=1.0,
                    help="playback slow-down (2 = half speed); clip frames = seconds*fps*slowmo")
    ap.add_argument("--fps", type=float, default=None, help="playback fps (default: export fps)")
    ap.add_argument("--frames", default=None, help="render only frames a:b (1-based, inclusive)")
    ap.add_argument("--still", default=None, help="render one still at WxH instead of the clip")
    ap.add_argument("--still-time", type=float, default=None, help="flight time of the still")
    ap.add_argument("--sequence", type=int, default=0,
                    help="render a stroboscopic still with N instants of the flight")
    ap.add_argument("--no-mp4", action="store_true", help="do not encode clip.mp4")
    ap.add_argument("--exact-time", action="store_true",
                    help="render the still exactly at --still-time (no wing-spread search)")
    ap.add_argument("--view", default=None, choices=["top", "bottom", "side", "front"],
                    help="still only: orthographic check view in the model's body frame "
                         "(compare with the engine's own views)")
    ap.add_argument("--shutter", type=float, default=None,
                    help="motion-blur shutter in frames (0 = off; default per scene)")
    ap.add_argument("--camera", default=None,
                    help="camera overrides, e.g. azimuth=70,distance=4.2,fstop=8 (metres/deg)")
    ap.add_argument("--extra", action="append", default=[],
                    help="still only: pose another flight beside the main one, "
                         "FLIGHT.npz:t:fwd:left:up:yaw[:scale[:roll[:key_gain]]] (flight time s; offsets "
                         "in metres in the main model's heading frame; yaw deg relative to its "
                         "heading; scale != 1 and roll (extra bank, deg) are staging cheats; key_gain "
                         "adds a key light on that model only, in units of the studio key)")
    ap.add_argument("--seed", type=int, default=7, help="scenery seed")
    ap.add_argument("--density", type=float, default=1.0, help="scatter density factor")
    ap.add_argument("--save-blend", action="store_true", help="also save scene.blend")
    ap.add_argument("--mb-steps", type=int, default=0,
                    help="motion-blur steps (EEVEE) / transform steps exponent (Cycles)")
    ap.add_argument("--device", default="cpu", choices=["gpu", "cpu"],
                    help="Cycles device (default cpu: faster than the iGPU here)")
    ap.add_argument("--bench", type=int, default=0,
                    help="time one frame (this frame number) with several engine settings")
    ap.add_argument("--cache", default=None, help="cache root (default $ORNIZOO_CACHE or "
                                                  "~/.cache/ornithopter-zoo)")
    ap.add_argument("--inspect-assets", action="store_true",
                    help="print the objects/LODs/sizes of every cached asset and exit")
    return ap.parse_args(argv)


def cache_root(arg=None) -> Path:
    if arg:
        return Path(arg).expanduser()
    if os.environ.get("ORNIZOO_CACHE"):
        return Path(os.environ["ORNIZOO_CACHE"]).expanduser()
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "ornithopter-zoo"
    return Path.home() / ".cache" / "ornithopter-zoo"


def fail(msg: str):
    print(f"\nrender_flight.py: ERROR: {msg}\n", file=sys.stderr)
    sys.exit(2)


class Assets:
    """Paths of the cached Poly Haven assets (see tools/assets_manifest.json)."""

    def __init__(self, root: Path):
        self.root = root / "assets"

    def path(self, aid: str) -> Path:
        folder = self.root / aid
        hits = sorted(folder.glob(f"{aid}_*.blend")) + sorted(folder.glob(f"{aid}_*.exr"))
        if not hits:
            fail(f"asset '{aid}' is missing from {folder}.\n"
                 f"  Download the assets first:  python tools/fetch_assets.py\n"
                 f"  (or set ORNIZOO_CACHE / --cache to the cache that holds them)")
        return hits[0]

    def require(self, ids):
        for aid in ids:
            self.path(aid)


# =====================================================================================
# Small helpers
# =====================================================================================

def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def set_in(node, names, value):
    """Set the first existing input among ``names`` (socket names change
    between Blender versions)."""
    for n in ([names] if isinstance(names, str) else names):
        if n in node.inputs:
            node.inputs[n].default_value = value
            return node.inputs[n]
    return None


def sock(node, names, out=False):
    coll = node.outputs if out else node.inputs
    for n in ([names] if isinstance(names, str) else names):
        if n in coll:
            return coll[n]
    raise KeyError(f"{node.bl_idname}: none of {names}")


def try_set(obj, attr, value):
    try:
        setattr(obj, attr, value)
        return True
    except (AttributeError, TypeError, ValueError):
        return False


def new_material(name):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        try_set(mat, "use_nodes", True)
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return mat, nt, out


def link(nt, a, b):
    nt.links.new(a, b)


def link_object(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


# =====================================================================================
# Flight import
# =====================================================================================

class Flight:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.a = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.a.pop("meta")))
        m = self.meta
        if not str(m.get("format", "")).startswith("ornizoo-flight/"):
            fail(f"{path} is not an ornizoo flight export")
        self.fps = float(m["fps"])
        self.time = self.a["time"]
        self.span = float(m["wingspan"])

    def index(self, t):
        return int(np.clip(np.searchsorted(self.time, t), 0, len(self.time) - 1))

    def body(self, t):
        return self.a["body_pos"][self.index(t)].astype(float)


def _dedupe_faces(verts, faces):
    """Drop faces that coincide with an earlier face (two-sided duplicates
    MuJoCo needs because it culls back faces; Blender renders both sides)."""
    q = np.round(verts / 1e-6).astype(np.int64)
    key = q[faces] @ np.array([1, 1000003, 1000003 ** 2], np.int64)
    key = np.sort(key, axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    keep = np.zeros(len(faces), bool)
    keep[first] = True
    area = np.linalg.norm(np.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                                   verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1)
    return keep & (area > 1e-14)


ALBEDO = 0.8


def albedo_scale(fl: Flight) -> float:
    """Factor putting the model's whitest surfaces (99th percentile of the
    linear luminance over all faces) at :data:`ALBEDO`. The engine's palette
    is tuned for MuJoCo's lighting (its whites are deliberately a little
    darker, e.g. #bcc1c8); Blender's physical lights want the true albedo.
    Colours keep their ratios, so stripes darken or lighten with the whites."""
    lum = []
    for k, m in enumerate(fl.meta["meshes"]):
        if m["look"] in ("eye", "glint", "glow"):
            continue
        c = srgb_to_linear(fl.a[f"mesh{k}_colors"].reshape(-1, 4)[:, :3])
        lum.append(c @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    top = float(np.percentile(np.concatenate(lum), 99)) if lum else 1.0
    return float(np.clip(ALBEDO / max(top, 1e-3), 0.6, 1.5))


def build_ornithopter(fl: Flight, mats: dict, coll) -> list:
    """One object per visual body (fuselage, wing0 ...), every mesh of that
    body merged with a material slot per look. Returns the objects."""
    meshes = fl.meta["meshes"]
    scale = albedo_scale(fl)
    print(f"{fl.meta['model']}: albedo scale {scale:.2f}")
    objs = []
    for b, part in enumerate(fl.meta["parts"]):
        V, F, C, UV, MI, slots = [], [], [], [], [], []
        off = 0
        for k, m in enumerate(meshes):
            if m["body"] != b:
                continue
            v = fl.a[f"mesh{k}_verts"].astype(np.float64)
            f = fl.a[f"mesh{k}_faces"].astype(np.int64)
            keep = _dedupe_faces(v, f)
            f = f[keep]
            look = m["look"]
            if look not in slots:
                slots.append(look)
            V.append(v)
            F.append(f + off)
            C.append(fl.a[f"mesh{k}_colors"][keep])
            UV.append(fl.a[f"mesh{k}_uv"][keep])
            MI.append(np.full(len(f), slots.index(look)))
            off += len(v)
        if not V:
            continue
        verts, faces = np.concatenate(V), np.concatenate(F)
        me = bpy.data.meshes.new(f"orni_{part}")
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.validate(clean_customdata=False)
        cols = np.concatenate(C).reshape(-1, 4).copy()
        # Engine colours are sRGB: converted to linear exactly once, here
        # (the Attribute node passes float colours through unchanged), then
        # scaled so the model's whites have a physical albedo (see
        # albedo_scale): real white foam/plastic reflects ~80 %, so sunlit
        # white keeps its shading instead of clipping.
        cols[:, :3] = srgb_to_linear(cols[:, :3]) * scale
        if len(me.loops) == len(cols):
            attr = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
            attr.data.foreach_set("color", cols.ravel())
            uv = me.uv_layers.new(name="UVMap")
            uv.data.foreach_set("uv", np.concatenate(UV).reshape(-1).astype(np.float32))
        me.polygons.foreach_set("material_index", np.concatenate(MI).astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        try:
            me.set_sharp_from_angle(angle=math.radians(50))
        except (AttributeError, TypeError):
            pass
        for look in slots:
            me.materials.append(mats.get(look) or mats["default"])
        obj = bpy.data.objects.new(f"orni_{part}", me)
        obj.rotation_mode = "QUATERNION"
        link_object(obj, coll)
        try_set(obj, "visible_shadow", True)
        objs.append(obj)
    return objs


def _fcurves(obj):
    ad = obj.animation_data
    act = ad.action
    try:   # Blender 4.4+: slotted actions (5.0 removed Action.fcurves)
        from bpy_extras.anim_utils import action_get_channelbag_for_slot
        cb = action_get_channelbag_for_slot(act, ad.action_slot)
        if cb is not None:
            return cb.fcurves
    except ImportError:
        pass
    return act.fcurves


def key_transforms(obj, frames, locs=None, quats=None):
    """Key location / quaternion of ``obj`` at (fractional) ``frames`` with
    linear interpolation, writing the F-curves in bulk."""
    paths = []
    if locs is not None:
        obj.location = Vector(locs[0])
        obj.keyframe_insert("location", frame=float(frames[0]))
        paths.append(("location", np.asarray(locs, float)))
    if quats is not None:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Quaternion(quats[0])
        obj.keyframe_insert("rotation_quaternion", frame=float(frames[0]))
        paths.append(("rotation_quaternion", np.asarray(quats, float)))
    fcs = _fcurves(obj)
    frames = np.asarray(frames, float)
    for path, values in paths:
        for i in range(values.shape[1]):
            fc = next(f for f in fcs if f.data_path == path and f.array_index == i)
            fc.keyframe_points.clear()
            fc.keyframe_points.add(len(frames))
            co = np.empty(2 * len(frames), np.float32)
            co[0::2], co[1::2] = frames, values[:, i]
            fc.keyframe_points.foreach_set("co", co)
            fc.keyframe_points.foreach_set(
                "interpolation", np.full(len(frames), _linear_enum(), np.int32))
            fc.update()


_LINEAR = None


def _linear_enum():
    global _LINEAR
    if _LINEAR is None:
        items = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items
        _LINEAR = items["LINEAR"].value
    return _LINEAR


# =====================================================================================
# Ornithopter materials: one project look
# =====================================================================================

def _color_attr(nt):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "Col"
    try_set(a, "attribute_type", "GEOMETRY")
    return sock(a, "Color", out=True)


def _principled(nt, col, rough=0.3, coat=0.0, metal=0.0, emit=0.0, alpha=1.0, film=0.0,
                sss=0.0):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if col is not None:
        link(nt, col, sock(p, "Base Color"))
    set_in(p, "Roughness", rough)
    set_in(p, "Metallic", metal)
    set_in(p, ["Coat Weight", "Clearcoat"], coat)
    set_in(p, ["Coat Roughness", "Clearcoat Roughness"], 0.06)
    set_in(p, "Alpha", alpha)
    set_in(p, ["Subsurface Weight", "Subsurface"], sss)
    if film:
        set_in(p, "Thin Film Thickness", film)
        set_in(p, "Thin Film IOR", 1.38)
    if emit and col is not None:
        link(nt, col, sock(p, ["Emission Color", "Emission"]))
        set_in(p, "Emission Strength", emit)
    return p


def ornithopter_materials(meta) -> dict:
    """Materials per engine ``look``: glossy coated shells, translucent
    feather blades that glow when backlit, clear iridescent membranes,
    subtle emissive accents."""
    mats = {}
    looks = {m["look"]: m for m in meta["meshes"]}

    def finish(mat, blend=False):
        try_set(mat, "surface_render_method", "BLENDED" if blend else "DITHERED")
        try_set(mat, "use_transparent_shadow", True)
        try_set(mat, "blend_method", "HASHED")
        try_set(mat, "shadow_method", "HASHED")
        try_set(mat, "use_backface_culling", False)
        return mat

    for look, info in looks.items():
        mat, nt, out = new_material(f"orni_{look}")
        col = _color_attr(nt)
        alpha = float(info["rgba"][3])
        if look == "blade":
            # Feather blade: paper-thin MATTE foam strip. Mostly diffuse,
            # a strong share of diffuse transmission (soft glow when backlit),
            # a faint sheen, a little see-through. Not glassy, not shiny.
            tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
            link(nt, col, sock(tr, "Color"))
            gl = _principled(nt, col, rough=0.72)
            set_in(gl, ["Specular IOR Level", "Specular"], 0.25)
            set_in(gl, ["Sheen Weight", "Sheen"], 0.25)
            mix1 = nt.nodes.new("ShaderNodeMixShader")
            mix1.inputs[0].default_value = 0.38
            link(nt, sock(gl, "BSDF", True), mix1.inputs[1])
            link(nt, sock(tr, "BSDF", True), mix1.inputs[2])
            tp = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix2 = nt.nodes.new("ShaderNodeMixShader")
            mix2.inputs[0].default_value = float(np.clip(alpha + 0.12, 0.8, 0.95))
            link(nt, sock(tp, "BSDF", True), mix2.inputs[1])
            link(nt, mix1.outputs[0], mix2.inputs[2])
            link(nt, mix2.outputs[0], out.inputs["Surface"])
            finish(mat)
        elif look == "membrane":
            # Insect wing: clear film. A faintly tinted see-through layer, a
            # trace of diffuse (so it reads at all), plus a pure specular
            # thin-film layer (black base) on top for the iridescent sheen.
            # (The old version mixed a white diffuse principled in by alpha +
            # facing and came out milky/opaque.)
            tint = nt.nodes.new("ShaderNodeMix")
            tint.data_type = "RGBA"
            tint.inputs["Factor"].default_value = 0.18
            tint.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
            link(nt, col, tint.inputs[7])
            tp = nt.nodes.new("ShaderNodeBsdfTransparent")
            link(nt, tint.outputs[2], sock(tp, "Color"))
            df = nt.nodes.new("ShaderNodeBsdfDiffuse")
            link(nt, col, sock(df, "Color"))
            base = nt.nodes.new("ShaderNodeMixShader")
            base.inputs[0].default_value = float(np.clip(alpha * 0.25, 0.03, 0.1))
            link(nt, sock(tp, "BSDF", True), base.inputs[1])
            link(nt, sock(df, "BSDF", True), base.inputs[2])
            pr = _principled(nt, None, rough=0.06, film=350.0)
            set_in(pr, "Base Color", (0.0, 0.0, 0.0, 1.0))
            set_in(pr, ["Specular IOR Level", "Specular"], 0.7)
            add = nt.nodes.new("ShaderNodeAddShader")
            link(nt, base.outputs[0], add.inputs[0])
            link(nt, sock(pr, "BSDF", True), add.inputs[1])
            link(nt, add.outputs[0], out.inputs["Surface"])
            finish(mat)
        elif look in ("eye", "glint", "glow"):
            lum = float(np.dot(info["rgba"][:3], [0.2126, 0.7152, 0.0722]))
            emit = 2.5 if look in ("glint", "glow") else (1.2 if lum > 0.3 else 0.0)
            p = _principled(nt, col, rough=0.03, coat=1.0, emit=emit)
            link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
        else:
            rough = {"shell": 0.3, "glossy": 0.14, "metal": 0.22, "satin": 0.42, "sheen": 0.32,
                     "matte": 0.62, "panel": 0.34}.get(look, 0.4)
            # Body shell glossy; the wing's leading-edge panel only slightly.
            coat = {"shell": 0.55, "glossy": 0.6, "sheen": 0.3, "panel": 0.2}.get(look, 0.0)
            metal = 1.0 if look == "metal" else 0.0
            p = _principled(nt, col, rough=rough, coat=coat, metal=metal,
                            sss=0.0)   # (default SSS radii tint white shells red)
            link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
        mats[look] = mat
    mat, nt, out = new_material("orni_default")
    p = _principled(nt, _color_attr(nt))
    link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
    mats["default"] = mat
    return mats


# =====================================================================================
# World: HDRI sky + a sun lamp matched to it
# =====================================================================================

def hdri_sun(img) -> tuple[Vector, float]:
    """Direction (unrotated world) and peak value of the brightest region of
    an equirectangular image."""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]
    lum = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # Smooth a little so a single hot pixel does not win.
    k = max(1, w // 512)
    small = lum[: h - h % k, : w - w % k].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    iy, ix = np.unravel_index(np.argmax(small), small.shape)
    u = (ix + 0.5) / small.shape[1]
    v = (iy + 0.5) / small.shape[0]            # row 0 = bottom in Blender images
    phi = (u - 0.5) * 2 * math.pi
    theta = (v - 0.5) * math.pi
    d = Vector((-math.cos(phi) * math.cos(theta), math.sin(phi) * math.cos(theta),
                math.sin(theta)))
    return d.normalized(), float(small.max())


def setup_world(exr: Path, strength: float, sun_azimuth_deg: float, sun_strength: float,
                sun_tint=(1.0, 0.96, 0.9), sun_angle_deg: float = 1.2, clamp: float = 8.0,
                haze: float = 0.0, haze_color=(0.75, 0.82, 0.92)):
    """HDRI world rotated so its sun sits at ``sun_azimuth_deg`` (world
    azimuth, 0 = +x, CCW), a sun lamp along the same direction, and the
    HDRI's own sun clamped for lighting rays (camera rays see it unclamped)
    so the sun is not counted twice. Optional thin volumetric haze."""
    img = bpy.data.images.load(str(exr), check_existing=True)
    d, _ = hdri_sun(img)
    az0 = math.degrees(math.atan2(d.y, d.x))
    rot = math.radians(sun_azimuth_deg - az0)
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    try_set(world, "use_nodes", True)
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, rot)
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    link(nt, tc.outputs["Generated"], mp.inputs["Vector"])
    link(nt, mp.outputs["Vector"], env.inputs["Vector"])
    vmin = nt.nodes.new("ShaderNodeVectorMath")
    vmin.operation = "MINIMUM"
    vmin.inputs[1].default_value = (clamp, clamp, clamp)
    link(nt, env.outputs["Color"], vmin.inputs[0])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    link(nt, lp.outputs["Is Camera Ray"], mix.inputs["Factor"])
    link(nt, vmin.outputs["Vector"], mix.inputs[6])     # A (RGBA inputs are 6/7)
    link(nt, env.outputs["Color"], mix.inputs[7])       # B
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    link(nt, mix.outputs[2], bg.inputs["Color"])
    wo = nt.nodes.new("ShaderNodeOutputWorld")
    link(nt, bg.outputs["Background"], wo.inputs["Surface"])
    if haze > 0:
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        set_in(vol, "Color", (*haze_color, 1.0))
        set_in(vol, "Density", haze)
        set_in(vol, "Anisotropy", 0.55)
        link(nt, sock(vol, "Volume", True), wo.inputs["Volume"])
    # EEVEE: no automatic sun extraction (the lamp is the sun).
    try_set(world, "sun_threshold", 1e6)
    # Sun lamp along the rotated HDRI sun direction.
    dr = Matrix.Rotation(rot, 3, "Z") @ d
    if dr.z < 0.03:
        dr.z = 0.03
        dr.normalize()
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = sun_strength
    sun.color = sun_tint
    sun.angle = math.radians(sun_angle_deg)
    try_set(sun, "shadow_soft_size", math.radians(sun_angle_deg))
    obj = bpy.data.objects.new("sun", sun)
    obj.rotation_euler = (-dr).to_track_quat("-Z", "Y").to_euler()
    link_object(obj)
    return dr


# =====================================================================================
# Poly Haven assets: append, pick LODs, group variants, scatter by instancing
# =====================================================================================

class Library:
    """Poly Haven assets appended into collections that are NOT linked to
    the scene; scatters instance them through geometry nodes.

    Poly Haven .blend layout: a collection ``<id>`` holding ``<id>_LOD<n>``
    collections (baked meshes, one object per variant, laid out side by
    side, sometimes with an unapplied rotation/scale), or ``<id>_static``,
    or the objects directly; ``*_geometry_nodes`` sub-collections are the
    procedural source and are skipped."""

    def __init__(self, assets: Assets):
        self.assets = assets
        self.cache = {}
        self.root = bpy.data.collections.new("asset_library")    # not in the scene

    def collections(self, aid):
        if aid in self.cache:
            return self.cache[aid]
        path = self.assets.path(aid)
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            dst.collections = list(src.collections)
        colls = {c.name: c for c in dst.collections if c is not None}
        self.cache[aid] = colls
        return colls

    def objects(self, aid):
        return sorted({o for c in self.collections(aid).values() for o in c.objects},
                      key=lambda o: o.name)

    def variants(self, aid, lod="near", max_variants=16):
        """A collection with one child collection per variant, each holding
        a copy of the variant (sharing its mesh) moved so its base centre is
        at the origin. ``lod`` = "near" (LOD0), "far" (coarsest LOD; for
        trees LOD1) or an int."""
        key = (aid, lod)
        if key in self.cache:
            return self.cache[key]
        colls = self.collections(aid)
        lods = {}
        for name in colls:
            m = re.fullmatch(re.escape(aid) + r"_LOD(\d+)", name)
            if m:
                lods[int(m.group(1))] = colls[name]
        if lods:
            levels = sorted(lods)
            want = levels[0] if lod == "near" else levels[-1] if lod == "far" else int(lod)
            src = lods[min(levels, key=lambda x: abs(x - want))]
        elif f"{aid}_static" in colls:
            src = colls[f"{aid}_static"]
        else:
            src = colls.get(aid) or next(iter(colls.values()))
        objs = [o for o in src.objects if o.type == "MESH"][:max_variants]
        top = bpy.data.collections.new(f"{aid}_{lod}")
        self.root.children.link(top)
        for gi, o in enumerate(objs):
            cp = o.copy()                     # shares the mesh data
            cp.parent = None
            cp.location = (0.0, 0.0, 0.0)
            mb = cp.matrix_basis.copy()
            pts = [mb @ Vector(c) for c in o.bound_box]
            lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            cp.location = (-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)
            vc = bpy.data.collections.new(f"{aid}_{lod}_{gi}")
            top.children.link(vc)
            vc.objects.link(cp)
            vc["height"] = float(hi.z - lo.z)
            vc["radius"] = float(max(hi.x - lo.x, hi.y - lo.y) / 2)
        self.cache[key] = top
        return top

    def sizes(self, top):
        kids = list(top.children)
        return (np.array([c.get("height", 1.0) for c in kids]),
                np.array([c.get("radius", 0.5) for c in kids]))


def _scatter_group(top):
    """Geometry-node group: instance the children of collection ``top`` on
    the points of the mesh, picking child ``idx`` with euler ``rot`` and
    ``scale``."""
    ng = bpy.data.node_groups.new(f"scatter_{top.name}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    ci = n.new("GeometryNodeCollectionInfo")
    ci.transform_space = "ORIGINAL"
    set_in(ci, "Separate Children", True)
    set_in(ci, "Reset Children", False)
    iop = n.new("GeometryNodeInstanceOnPoints")
    set_in(iop, "Pick Instance", True)
    attrs = {}
    for name, dtype in (("idx", "INT"), ("rot", "FLOAT_VECTOR"), ("scale", "FLOAT_VECTOR")):
        a = n.new("GeometryNodeInputNamedAttribute")
        a.data_type = dtype
        a.inputs["Name"].default_value = name
        attrs[name] = sock(a, "Attribute", out=True)
    ci.inputs["Collection"].default_value = top
    ng.links.new(gi.outputs[0], iop.inputs["Points"])
    ng.links.new(sock(ci, ["Instances", "Geometry"], out=True), iop.inputs["Instance"])
    ng.links.new(attrs["idx"], iop.inputs["Instance Index"])
    ng.links.new(attrs["rot"], iop.inputs["Rotation"])
    ng.links.new(attrs["scale"], iop.inputs["Scale"])
    ng.links.new(iop.outputs["Instances"], go.inputs[0])
    return ng


def scatter(name, top, pts, rot, scale, idx, coll=None):
    """Instance the variants of ``top`` (see :meth:`Library.variants`) at
    ``pts`` (N, 3), euler ``rot`` (N, 3), ``scale`` (N,) or (N, 3), variant
    ``idx`` (N,). One object, instances only: memory stays flat."""
    pts = np.asarray(pts, np.float32).reshape(-1, 3)
    if not len(pts):
        return None
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.ravel())
    for aname, dtype, data, field in (
            ("idx", "INT", np.asarray(idx, np.int32), "value"),
            ("rot", "FLOAT_VECTOR", np.asarray(rot, np.float32).reshape(-1, 3), "vector"),
            ("scale", "FLOAT_VECTOR",
             np.broadcast_to(np.asarray(scale, np.float32).reshape(len(pts), -1),
                             (len(pts), 3)).copy(), "vector")):
        at = me.attributes.new(aname, dtype, "POINT")
        at.data.foreach_set(field, data.ravel())
    obj = bpy.data.objects.new(name, me)
    link_object(obj, coll)
    mod = obj.modifiers.new("scatter", "NODES")
    mod.node_group = _scatter_group(top)
    return obj


# =====================================================================================
# Terrain, ground and water
# =====================================================================================

def fbm2(x, y, seed=0, octaves=5, base=1.0):
    """Cheap smooth 2D noise (sum of random sinusoids), numpy, deterministic."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(x, dtype=float)
    amp, freq = 1.0, base
    for _ in range(octaves):
        for _ in range(3):
            a = rng.uniform(0, 2 * math.pi)
            ph = rng.uniform(0, 2 * math.pi)
            out += amp / 3 * np.sin(freq * (x * math.cos(a) + y * math.sin(a)) + ph)
        amp *= 0.5
        freq *= 2.03
    return out


class Terrain:
    """Height-field grid, denser near the centre (power-warped spacing)."""

    def __init__(self, height_fn, half=1500.0, n=360, warp=2.6, centre=(0.0, 0.0)):
        self.height_fn = height_fn
        u = np.linspace(-1, 1, n)
        s = np.sign(u) * np.abs(u) ** warp * half
        self.cx, self.cy = centre
        X, Y = np.meshgrid(s + self.cx, s + self.cy, indexing="ij")
        Z = height_fn(X, Y)
        self.X, self.Y, self.Z = X, Y, Z
        self.n = n

    def height(self, x, y):
        return self.height_fn(np.asarray(x, float), np.asarray(y, float))

    def object(self, name, mat, coll=None):
        n = self.n
        verts = np.stack([self.X, self.Y, self.Z], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
        a = (i * n + j).ravel()
        faces = np.stack([a, a + n, a + n + 1, a + 1], 1)
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(mat)
        obj = bpy.data.objects.new(name, me)
        link_object(obj, coll)
        return obj


def ground_material(name, palette, scale=1.0, wet=False, far_fade=None):
    """Procedural ground: grass / dry grass / soil mixed by noise, micro bump,
    optional aerial fade to the horizon colour with distance."""
    mat, nt, out = new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n1, "Scale", 0.08 / scale)
    set_in(n1, "Detail", 8.0)
    set_in(n1, "Roughness", 0.62)
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n2, "Scale", 1.6 / scale)
    set_in(n2, "Detail", 10.0)
    for nn in (n1, n2):
        link(nt, tc.outputs["Object"], nn.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.30, (*srgb_to_linear(palette[0]), 1.0)
    els[1].position, els[1].color = 0.62, (*srgb_to_linear(palette[1]), 1.0)
    e = els.new(0.80)
    e.color = (*srgb_to_linear(palette[2]), 1.0)
    mixf = nt.nodes.new("ShaderNodeMath")
    mixf.operation = "MULTIPLY_ADD"
    link(nt, sock(n1, "Fac", True), mixf.inputs[0])
    mixf.inputs[1].default_value = 0.8
    link(nt, sock(n2, "Fac", True), mixf.inputs[2])
    mixf2 = nt.nodes.new("ShaderNodeMath")
    mixf2.operation = "MULTIPLY"
    mixf2.inputs[1].default_value = 0.62
    link(nt, mixf.outputs[0], mixf2.inputs[0])
    link(nt, mixf2.outputs[0], ramp.inputs["Fac"])
    bump = nt.nodes.new("ShaderNodeBump")
    set_in(bump, "Strength", 0.35)
    set_in(bump, "Distance", 0.02 * scale)
    n3 = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n3, "Scale", 40.0 / scale)
    set_in(n3, "Detail", 4.0)
    link(nt, tc.outputs["Object"], n3.inputs["Vector"])
    link(nt, sock(n3, "Fac", True), bump.inputs["Height"])
    p = _principled(nt, None, rough=0.25 if wet else 0.85)
    set_in(p, ["Specular IOR Level", "Specular"], 0.25)
    base = ramp.outputs["Color"]
    if far_fade is not None:
        cam = nt.nodes.new("ShaderNodeCameraData")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = far_fade[0]
        mr.inputs["From Max"].default_value = far_fade[1]
        link(nt, cam.outputs["View Distance"], mr.inputs["Value"])
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        link(nt, mr.outputs["Result"], mx.inputs["Factor"])
        link(nt, base, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb_to_linear(far_fade[2]), 1.0)
        base = mx.outputs[2]
    link(nt, base, sock(p, "Base Color"))
    link(nt, bump.outputs["Normal"], p.inputs["Normal"])
    link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
    return mat


def water_material(fps):
    """Pond water: dark, clear, mirror-like with wind ripples (animated noise
    normals), Fresnel reflection."""
    mat, nt, out = new_material("water")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    try_set(nz, "noise_dimensions", "4D")
    set_in(nz, "Scale", 3.0)
    set_in(nz, "Detail", 3.0)
    link(nt, tc.outputs["Object"], nz.inputs["Vector"])
    try:
        drv = nz.inputs["W"].driver_add("default_value").driver
        drv.type = "SCRIPTED"
        drv.expression = f"frame/{fps:.3f}*0.35"
    except Exception:  # noqa: BLE001
        pass
    wave = nt.nodes.new("ShaderNodeTexWave")
    set_in(wave, "Scale", 1.4)
    set_in(wave, "Distortion", 6.0)
    set_in(wave, "Detail", 3.0)
    link(nt, tc.outputs["Object"], wave.inputs["Vector"])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    link(nt, sock(nz, "Fac", True), add.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.25
    link(nt, sock(wave, "Fac", True), mul.inputs[0])
    link(nt, mul.outputs[0], add.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    set_in(bump, "Strength", 0.12)
    set_in(bump, "Distance", 0.004)
    link(nt, add.outputs[0], bump.inputs["Height"])
    p = _principled(nt, None, rough=0.03)
    set_in(p, "Base Color", (0.012, 0.018, 0.014, 1.0))
    set_in(p, "IOR", 1.333)
    set_in(p, ["Specular IOR Level", "Specular"], 0.5)
    link(nt, bump.outputs["Normal"], p.inputs["Normal"])
    link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
    return mat


def reed_material():
    mat, nt, out = new_material("reed")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    link(nt, tc.outputs["Generated"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].color = (*srgb_to_linear((0.20, 0.27, 0.10)), 1)
    els[1].position = 0.85
    els[1].color = (*srgb_to_linear((0.55, 0.52, 0.30)), 1)
    link(nt, sep.outputs["Z"], ramp.inputs["Fac"])
    p = _principled(nt, ramp.outputs["Color"], rough=0.55, sss=0.0)
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    link(nt, ramp.outputs["Color"], sock(tr, "Color"))
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.25
    link(nt, sock(p, "BSDF", True), mx.inputs[1])
    link(nt, sock(tr, "BSDF", True), mx.inputs[2])
    link(nt, mx.outputs[0], out.inputs["Surface"])
    try_set(mat, "use_backface_culling", False)
    return mat


def apply_aerial(color, distance, strength=1.0, skip=("orni_", "water")):
    """Aerial perspective in every scenery material: blend towards the haze
    colour with the camera distance d, fac = strength * (1 - exp(-d / distance)).
    Alpha-cut leaves stay cut (the haze is masked by their alpha)."""
    col = (*srgb_to_linear(color), 1.0)
    for mat in list(bpy.data.materials):
        if mat.name.startswith(skip) or not mat.node_tree:
            continue
        nt = mat.node_tree
        outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
        if not outs or not outs[0].inputs["Surface"].links:
            continue
        out = outs[0]
        surf = out.inputs["Surface"].links[0].from_socket
        alpha_src, alpha_val = None, 1.0
        for n in nt.nodes:
            if n.bl_idname == "ShaderNodeBsdfPrincipled" and "Alpha" in n.inputs:
                if n.inputs["Alpha"].links:
                    alpha_src = n.inputs["Alpha"].links[0].from_socket
                else:
                    alpha_val = min(alpha_val, n.inputs["Alpha"].default_value)
        cam = nt.nodes.new("ShaderNodeCameraData")
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "MULTIPLY"
        m1.inputs[1].default_value = -1.0 / distance
        link(nt, cam.outputs["View Distance"], m1.inputs[0])
        ex = nt.nodes.new("ShaderNodeMath")
        ex.operation = "EXPONENT"
        link(nt, m1.outputs[0], ex.inputs[0])
        fac = nt.nodes.new("ShaderNodeMath")
        fac.operation = "MULTIPLY_ADD"          # (exp) * (-s) + s = s (1 - exp)
        fac.inputs[1].default_value = -strength
        fac.inputs[2].default_value = strength
        link(nt, ex.outputs[0], fac.inputs[0])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = col
        haze = em.outputs[0]
        if alpha_src is not None or alpha_val < 1.0:
            tp = nt.nodes.new("ShaderNodeBsdfTransparent")
            ma = nt.nodes.new("ShaderNodeMixShader")
            if alpha_src is not None:
                link(nt, alpha_src, ma.inputs[0])
            else:
                ma.inputs[0].default_value = alpha_val
            link(nt, tp.outputs[0], ma.inputs[1])
            link(nt, em.outputs[0], ma.inputs[2])
            haze = ma.outputs[0]
        mix = nt.nodes.new("ShaderNodeMixShader")
        link(nt, fac.outputs[0], mix.inputs[0])
        link(nt, surf, mix.inputs[1])
        link(nt, haze, mix.inputs[2])
        link(nt, mix.outputs[0], out.inputs["Surface"])


def reed_library(n_variants=6, seed=3):
    """Procedural reeds: clumps of thin, tapered, gently bent blades, built
    as small meshes and grouped like an asset (for :func:`scatter`)."""
    rng = np.random.default_rng(seed)
    top = bpy.data.collections.new("reeds")
    mat = reed_material()
    for v in range(n_variants):
        verts, faces = [], []
        for _ in range(rng.integers(9, 18)):
            h = rng.uniform(0.7, 1.5)
            w0 = rng.uniform(0.006, 0.012)
            lean = rng.uniform(0.05, 0.25) * h
            ang = rng.uniform(0, 2 * math.pi)
            ox, oy = rng.normal(0, 0.05, 2)
            bend_dir = np.array([math.cos(ang), math.sin(ang), 0.0])
            side = np.array([-math.sin(ang + 1.2), math.cos(ang + 1.2), 0.0])
            seg = 10
            base = len(verts)
            for k in range(seg + 1):
                s = k / seg
                c = np.array([ox, oy, 0.0]) + bend_dir * lean * s * s + np.array([0, 0, h * s])
                w = w0 * (1 - s) ** 0.7 + 0.0004
                verts += [tuple(c - side * w), tuple(c + side * w)]
            for k in range(seg):
                a = base + 2 * k
                faces.append((a, a + 1, a + 3, a + 2))
        me = bpy.data.meshes.new(f"reed_{v}")
        me.from_pydata(verts, [], faces)
        me.materials.append(mat)
        obj = bpy.data.objects.new(f"reed_{v}", me)
        vc = bpy.data.collections.new(f"reeds_{v}")
        vc.objects.link(obj)
        vc["height"] = 1.2
        vc["radius"] = 0.1
        top.children.link(vc)
    return top


# =====================================================================================
# Placement helpers
# =====================================================================================

class Keepout:
    """Points the scenery must stay clear of: the flight path and the
    camera's lines of sight to the animal."""

    def __init__(self, pts):
        pts = np.asarray(pts, float)
        self.tree = KDTree(len(pts))
        for i, p in enumerate(pts):
            self.tree.insert(Vector(p), i)
        self.tree.balance()

    def clear(self, base, height, radius):
        """Mask of props (vertical segments base..base+height) at least
        ``radius`` (+ their own) away from every keep-out point."""
        base = np.asarray(base, float)
        h = np.broadcast_to(np.asarray(height, float), (len(base),))
        r = np.broadcast_to(np.asarray(radius, float), (len(base),))
        ok = np.ones(len(base), bool)
        for i in range(len(base)):
            for s in (0.15, 0.5, 0.85, 1.0):
                p = Vector((base[i, 0], base[i, 1], base[i, 2] + s * h[i]))
                _, _, d = self.tree.find(p)
                if d is not None and d < r[i]:
                    ok[i] = False
                    break
        return ok


def sample_disc(rng, n, centre, r0, r1, sector=None):
    """``n`` random points in the annulus r0..r1 around ``centre`` (xy);
    optional angular ``sector`` (a0, a1) in radians."""
    a0, a1 = sector if sector else (0.0, 2 * math.pi)
    a = rng.uniform(a0, a1, n)
    r = np.sqrt(rng.uniform(r0 * r0, r1 * r1, n))
    return np.stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)], 1)


def place(name, lib_top, xy, terrain, rng, keep=None, scale=(0.8, 1.2), sink=0.02,
          tilt=0.06, coll=None, rel_radius=1.0, max_slope=None):
    """Scatter variants of ``lib_top`` at ``xy`` on the terrain (random yaw,
    slight tilt and scale, base sunk ``sink`` x height so nothing floats),
    dropping points too close to the keep-out set."""
    if not len(xy):
        return None
    heights, radii = lib_top_sizes(lib_top)
    k = len(heights)
    idx = rng.integers(0, k, len(xy))
    sc = rng.uniform(scale[0], scale[1], len(xy))
    z = terrain.height(xy[:, 0], xy[:, 1])
    hh = heights[idx] * sc
    pts = np.column_stack([xy, z - sink * hh])
    mask = np.ones(len(xy), bool)
    if keep is not None:
        mask = keep.clear(pts, hh, 0.05 + rel_radius * radii[idx] * sc)
    rot = np.column_stack([rng.normal(0, tilt, len(xy)), rng.normal(0, tilt, len(xy)),
                           rng.uniform(0, 2 * math.pi, len(xy))])
    return scatter(name, lib_top, pts[mask], rot[mask], sc[mask], idx[mask], coll)


def lib_top_sizes(top):
    kids = list(top.children)
    return (np.array([c.get("height", 1.0) for c in kids], float),
            np.array([c.get("radius", 0.5) for c in kids], float))


# =====================================================================================
# Camera
# =====================================================================================

def smooth(times, values, sigma):
    dt = float(np.median(np.diff(times)))
    n = max(1, int(round(3 * sigma / dt)))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * dt / max(sigma, 1e-9)) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(values[:1], n, 0), values, np.repeat(values[-1:], n, 0)])
    return np.stack([np.convolve(pad[:, a], k, mode="valid") for a in range(values.shape[1])], 1)


def camera_rig(fl, offset, t_frames, frame_numbers, style, coll):
    """A camera that follows the smoothed flight: azimuth relative to the
    smoothed heading (0 = from ahead, 90 = from the left), elevation,
    distance; a slow orbit over the clip for parallax; focus on the body."""
    tr_t, tr_p = fl.a["track_t"], fl.a["track_pos"].astype(float)
    sp = smooth(tr_t, tr_p, style.get("sigma", 0.6))
    vel = np.gradient(sp, tr_t, axis=0)
    pos = np.stack([np.interp(t_frames, tr_t, sp[:, i]) for i in range(3)], 1) + offset
    v = np.stack([np.interp(t_frames, tr_t, vel[:, i]) for i in range(3)], 1)
    speed = np.linalg.norm(v[:, :2], axis=1)
    if not style.get("body_heading") and (style.get("fixed_heading") is not None
                                          or float(np.median(speed)) < 0.6):
        hd = math.radians(style.get("fixed_heading") or 0.0)
        heading = np.full(len(t_frames), hd)
    elif style.get("body_heading"):
        # Follow where the body points (lightly smoothed): the azimuth is
        # then the angle on the model itself, through turns too.
        qs = [fl.a["body_quat"][fl.index(t)].astype(float) for t in t_frames]
        heading = np.unwrap([_heading(q) for q in qs])
        heading = smooth(np.asarray(t_frames), heading[:, None], style["body_heading"])[:, 0]
    else:
        heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        heading = smooth(np.asarray(t_frames), heading[:, None], 0.8)[:, 0]
    u = np.linspace(0, 1, len(t_frames))
    az = np.radians(style["azimuth"] + style.get("orbit", 0.0) * (u - 0.5)) + heading
    el = np.radians(style["elevation"] + style.get("rise", 0.0) * (u - 0.5))
    dist = style["distance"] * (1 + style.get("dolly", 0.0) * (u - 0.5))
    # The camera rides on the heavily smoothed path; it AIMS at a lightly
    # smoothed one, so the animal stays framed through a slalom.
    sl = smooth(tr_t, tr_p, style.get("look_sigma", 0.15))
    aim = np.stack([np.interp(t_frames, tr_t, sl[:, i]) for i in range(3)], 1) + offset
    look = aim + np.asarray(style.get("look_offset", (0, 0, 0)), float)
    cam_pos = pos + np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)],
                              1) * dist[:, None]
    if style.get("min_z") is not None:
        cam_pos[:, 2] = np.maximum(cam_pos[:, 2], style["min_z"])
    cam = bpy.data.cameras.new("camera")
    cam.lens = style["lens"]
    cam.sensor_width = 36.0
    cam.clip_start = max(0.005, 0.02 * style["distance"])
    cam.clip_end = 6000.0
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = style["fstop"]
    try_set(cam.dof, "aperture_blades", 7)
    obj = bpy.data.objects.new("camera", cam)
    link_object(obj, coll)
    target = bpy.data.objects.new("camera_target", None)
    link_object(target, coll)
    key_transforms(obj, frame_numbers, locs=cam_pos)
    key_transforms(target, frame_numbers, locs=look)
    con = obj.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    bpy.context.scene.camera = obj
    return obj, cam_pos, look


# =====================================================================================
# Scenes
# =====================================================================================

SCENES = {}


def scene(name, *aliases):
    def deco(fn):
        SCENES[name] = fn
        for a in aliases:
            SCENES[a] = fn
        return fn
    return deco


class Ctx:
    """What a scene function gets: the flight window, keep-out points, the
    library, a seeded rng, the target collection."""

    def __init__(self, fl, lib, rng, coll, density, keep_pts_fn):
        self.fl, self.lib, self.rng, self.coll, self.density = fl, lib, rng, coll, density
        self.keep_pts_fn = keep_pts_fn


@scene("garden")
def garden(ctx: Ctx):
    """Hummingbird: a sunlit flower bed in the morning, macro framing."""
    return {
        "anchor": (0.0, 0.0, 0.30),          # the animal hovers at 30 cm, above the flowers
        "hdri": "bloem_field_sunrise", "hdri_strength": 0.9, "sun_strength": 3.2,
        "sun_tint": (1.0, 0.86, 0.68), "sun_rel_azimuth": 150.0, "sun_angle": 1.5,
        "haze": 0.0,
        "camera": {"azimuth": 70.0, "elevation": 4.0, "distance": 5.5 * ctx.fl.span,
                   "lens": 100.0,
                   "fstop": 2.8, "orbit": 18.0, "sigma": 0.5, "fixed_heading": 0.0,
                   "dolly": -0.08},
        "shutter": 0.35,
        "build": build_garden,
    }


def build_garden(ctx: Ctx, cam_pos, look):
    rng, lib, coll = ctx.rng, ctx.lib, ctx.coll
    d = ctx.density

    def h(x, y):
        return 0.04 * fbm2(x, y, 11, 3, 0.6) + 0.0004 * (x * x + y * y) ** 0.5

    ter = Terrain(h, half=400.0, n=300, warp=3.0, centre=(look[:, 0].mean(), look[:, 1].mean()))
    ter.object("ground", ground_material("garden_soil", [(0.20, 0.25, 0.10), (0.30, 0.34, 0.14),
                                                         (0.34, 0.28, 0.18)], scale=0.3,
                                         far_fade=(30, 250, (0.62, 0.66, 0.55))), coll)
    keep = Keepout(ctx.keep_pts_fn(0.04))
    c = (float(look[:, 0].mean()), float(look[:, 1].mean()))
    # Flowers: a bed right under and behind the bird, clearing the flight.
    for aid, n, r0, r1, sc in (("dandelion_01", 70, 0.05, 1.4, (0.9, 1.3)),
                               ("flower_gazania", 45, 0.10, 1.6, (0.9, 1.25)),
                               ("celandine_01", 60, 0.10, 1.8, (0.9, 1.3)),
                               ("periwinkle_plant", 55, 0.10, 2.0, (0.9, 1.4))):
        xy = sample_disc(rng, int(n * d), c, r0, r1)
        place(aid, lib.variants(aid), xy, ter, rng, keep, scale=sc, coll=coll, rel_radius=0.4)
    # Grass and fern carpet near, sparser far; shrubs and trees behind as bokeh.
    for aid, lod, n, r0, r1, sc in (("grass_medium_01", "near", 900, 0.2, 7.0, (0.6, 1.0)),
                                    ("grass_medium_02", "near", 700, 0.2, 7.0, (0.6, 1.0)),
                                    ("fern_02", "near", 40, 0.8, 5.0, (0.7, 1.1)),
                                    ("shrub_01", "near", 20, 2.5, 9.0, (0.8, 1.3)),
                                    ("shrub_03", "near", 26, 2.0, 9.0, (0.8, 1.3)),
                                    ("tree_small_02", "far", 9, 9.0, 30.0, (0.8, 1.2)),
                                    ("island_tree_02", "far", 5, 18.0, 45.0, (0.8, 1.1))):
        xy = sample_disc(rng, int(n * d), c, r0, r1)
        place(f"{aid}_s", lib.variants(aid, lod), xy, ter, rng, keep, scale=sc, coll=coll,
              rel_radius=0.5)
    return ter


@scene("pond")
def pond(ctx: Ctx):
    """Dragonfly: golden hour over a still pond; reflections, reeds, rocks."""
    return {
        "anchor": (0.0, 0.0, 0.38),
        "hdri": "belfast_sunset_puresky", "hdri_strength": 0.8, "sun_strength": 2.6,
        "sun_tint": (1.0, 0.72, 0.45), "sun_rel_azimuth": 35.0, "sun_angle": 1.2,
        "haze": 0.0,
        "camera": {"azimuth": 80.0, "elevation": 2.0, "distance": 3.5 * ctx.fl.span,
                   "lens": 85.0,
                   "fstop": 4.0, "orbit": 20.0, "sigma": 0.5, "fixed_heading": 0.0,
                   "min_z": 0.12},
        "shutter": 0.3,
        "build": build_pond,
    }


def build_pond(ctx: Ctx, cam_pos, look):
    rng, lib, coll = ctx.rng, ctx.lib, ctx.coll
    d = ctx.density
    c = np.array([float(look[:, 0].mean()), float(look[:, 1].mean())])
    R = 7.0

    def rad(x, y):
        a = np.arctan2(y - c[1], x - c[0])
        return R * (1 + 0.18 * np.sin(3 * a + 1.0) + 0.1 * np.sin(5 * a + 2.0))

    def h(x, y):
        r = np.hypot(x - c[0], y - c[1])
        t = np.clip((r - rad(x, y)) / 2.5, -1, 1)
        bank = 0.12 + 0.35 * np.clip((r - rad(x, y) - 2.5) / 40, 0, 1) + 0.05 * fbm2(x, y, 5, 3, 0.4)
        return np.where(t < 0, -0.4 * np.sqrt(-t) - 0.02, bank * (t ** 0.6)) + 0.015 * fbm2(x, y, 9, 2, 3)

    ter = Terrain(h, half=600.0, n=320, warp=2.8, centre=tuple(c))
    ter.object("ground", ground_material("pond_bank", [(0.12, 0.13, 0.06), (0.22, 0.25, 0.10),
                                                      (0.30, 0.25, 0.14)], scale=0.4,
                                         far_fade=(40, 400, (0.75, 0.6, 0.45))), coll)
    me = bpy.data.meshes.new("water")
    s = 60.0
    me.from_pydata([(c[0] - s, c[1] - s, 0), (c[0] + s, c[1] - s, 0), (c[0] + s, c[1] + s, 0),
                    (c[0] - s, c[1] + s, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(water_material(bpy.context.scene.render.fps))
    link_object(bpy.data.objects.new("water", me), coll)
    keep = Keepout(ctx.keep_pts_fn(0.08))

    def shore(n, inner, outer):
        a = rng.uniform(0, 2 * math.pi, n)
        rr = rad(c[0] + np.cos(a), c[1] + np.sin(a))
        r = rr + rng.uniform(inner, outer, n)
        return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])

    # Reeds in the shallows, grass/fern/shrubs on the bank, rocks at the edge.
    place("reeds", reed_library(), shore(int(160 * d), -1.2, 0.2), ter, rng, keep,
          scale=(0.7, 1.2), sink=0.0, tilt=0.04, coll=coll, rel_radius=0.4)
    for aid, n, a, b, sc, lod in (("grass_medium_01", 900, 0.0, 6.0, (0.7, 1.1), "near"),
                                  ("grass_medium_02", 700, 0.0, 6.0, (0.7, 1.1), "near"),
                                  ("fern_02", 60, 0.5, 5.0, (0.8, 1.2), "near"),
                                  ("shrub_01", 30, 2.0, 10.0, (0.9, 1.4), "near"),
                                  ("shrub_03", 30, 1.5, 10.0, (0.9, 1.4), "near"),
                                  ("boulder_01", 8, -0.4, 1.0, (0.25, 0.6), "near"),
                                  ("rock_moss_set_01", 16, -0.6, 1.2, (0.3, 0.8), "near"),
                                  ("island_tree_01", 6, 14.0, 40.0, (0.8, 1.1), "far"),
                                  ("island_tree_02", 6, 14.0, 40.0, (0.8, 1.1), "far"),
                                  ("tree_small_02", 10, 9.0, 30.0, (0.8, 1.2), "far")):
        place(f"{aid}_s", lib.variants(aid, lod), shore(int(n * d), a, b), ter, rng, keep,
              scale=sc, coll=coll, sink=0.08 if "rock" in aid or "boulder" in aid else 0.02,
              rel_radius=0.5)
    return ter


@scene("meadow", "hills")
def meadow(ctx: Ctx):
    """Crow (and swift): rolling meadow, scattered trees, hills on the
    horizon under an autumn sky, atmospheric haze."""
    b = ctx.fl.span
    return {
        "anchor": (0.0, 0.0, 3.8),           # flies ~4 m above the meadow
        "hdri": "autumn_field_puresky", "hdri_strength": 1.0, "sun_strength": 4.0,
        "sun_tint": (1.0, 0.86, 0.7), "sun_rel_azimuth": 125.0, "sun_angle": 0.9,
        "aerial": ((0.72, 0.79, 0.88), 2200.0, 0.6),
        "camera": {"azimuth": 95.0, "elevation": 4.0, "distance": 3.2 * b / 0.95, "lens": 85.0,
                   "fstop": 5.6, "orbit": 25.0, "sigma": 0.8, "body_heading": 0.35},
        "shutter": 0.5,
        "still_shutter": 0.03,    # the model slaloms across the frame: keep it crisp
        "build": build_meadow,
    }


def build_meadow(ctx: Ctx, cam_pos, look):
    rng, lib, coll = ctx.rng, ctx.lib, ctx.coll
    d = ctx.density
    cam_pos = np.asarray(cam_pos)
    c = np.array([float(look[:, 0].mean()), float(look[:, 1].mean())])
    cam_c = cam_pos[:, :2].mean(0)
    view = c - cam_c
    view /= max(np.linalg.norm(view), 1e-6)
    side = np.array([-view[1], view[0]])

    def h(x, y):
        # Gentle meadow near the flight, a shallow valley floor, hills that
        # rise from ~250 m in front of the camera to frame the horizon.
        rel = np.stack([x - c[0], y - c[1]], -1)
        fwd = rel @ view
        r = np.hypot(rel[..., 0], rel[..., 1])
        near = 0.6 * fbm2(x, y, 21, 4, 0.025) + 0.15 * fbm2(x, y, 23, 3, 0.4)
        ridge = np.clip((np.maximum(fwd, 0.35 * r) - 220) / 700, 0, 1) ** 1.3
        hills = 85.0 * ridge * (0.55 + 0.45 * fbm2(x, y, 4, 4, 0.006))
        return near + hills

    ter = Terrain(h, half=4000.0, n=440, warp=2.9, centre=tuple(c))
    ter.object("ground", ground_material("meadow", [(0.17, 0.26, 0.06), (0.36, 0.44, 0.12),
                                                   (0.56, 0.50, 0.22)], scale=1.0), coll)
    keep = Keepout(ctx.keep_pts_fn(0.6))

    def band(n, f0, f1, s0, s1):
        """Points f0..f1 m beyond the flight centre along the view, s0..s1 to the side."""
        f = rng.uniform(f0, f1, n)
        s = rng.uniform(s0, s1, n)
        return c + np.outer(f, view) + np.outer(s, side)

    def clumps(n_clumps, per, spread, f0, f1, s0, s1):
        centres = band(n_clumps, f0, f1, s0, s1)
        pts = np.repeat(centres, per, 0) + rng.normal(0, spread, (n_clumps * per, 2))
        return pts

    trees = ("island_tree_01", "island_tree_02", "tree_small_02")
    # Mid-ground: groups of trees 25-110 m behind the flight (the backdrop of
    # the hero shot), a hedgerow line further back, sparse trees to the sides.
    for k, aid in enumerate(trees):
        place(f"{aid}_groups", lib.variants(aid, "near"),
              clumps(int(5 * d) + 1, 4, 7.0, 25, 110, -120, 120), ter, rng, keep,
              scale=(0.9, 1.5), coll=coll, rel_radius=0.3, sink=0.03)
        hedge = band(int(40 * d), 120, 160, -400, 400)
        place(f"{aid}_hedge", lib.variants(aid, "far"), hedge, ter, rng, None,
              scale=(0.9, 1.6), coll=coll, sink=0.03)
        place(f"{aid}_far", lib.variants(aid, "far"),
              np.concatenate([band(int(450 * d), 170, 1600, -1700, 1700),
                              band(int(40 * d), -300, 25, -300, -40),
                              band(int(40 * d), -300, 25, 40, 300)]),
              ter, rng, keep, scale=(0.9, 1.6), coll=coll, sink=0.03, rel_radius=0.3)
    # Ground cover in the camera's view: grass everywhere near, flowers and
    # shrubs in drifts, a few rocks.
    for aid, n, f0, f1, s, sc in (("grass_medium_01", 16000, -15, 90, 70, (1.4, 2.4)),
                                  ("grass_medium_02", 9000, -15, 90, 70, (1.2, 2.0)),
                                  ("dandelion_01", 1200, -10, 60, 50, (1.0, 1.6)),
                                  ("celandine_01", 500, -10, 60, 50, (0.9, 1.4)),
                                  ("shrub_01", 160, 5, 110, 110, (1.5, 3.0)),
                                  ("shrub_03", 160, 5, 110, 110, (1.5, 3.0)),
                                  ("fern_02", 80, 5, 90, 90, (1.0, 1.6)),
                                  ("boulder_01", 5, 15, 90, 80, (0.5, 1.1)),
                                  ("rock_moss_set_01", 8, 15, 120, 100, (0.4, 1.0))):
        pts = band(int(n * d), f0, f1, -s, s)
        place(f"{aid}_s", lib.variants(aid, "near"), pts, ter, rng, keep, scale=sc, coll=coll,
              sink=0.15 if aid.startswith(("boulder", "rock")) else 0.02, rel_radius=0.3)
    return ter


@scene("studio")
def studio(ctx: Ctx):
    """Product shot: near-black backdrop, a faint perspective grid on a dark
    floor that fades into the dark, three area lights (key, strong rim
    behind the model for the backlit glow of the blades, soft fill). No
    downloaded assets needed."""
    b = ctx.fl.span
    return {
        "anchor": (0.0, 0.0, max(0.9 * b, 0.2)),
        "studio": True,
        "camera": {"azimuth": 55.0, "elevation": 12.0, "distance": 3.4 * b, "lens": 85.0,
                   # small models are shot close: stop down to keep them sharp
                   "fstop": float(np.clip(16.0 * (0.5 / b) ** 0.5, 16.0, 22.0)),
                   "orbit": 16.0, "sigma": 0.6, "body_heading": 0.35},
        "shutter": 0.35,
        "still_shutter": 0.02,
        "exposure": -0.9,     # white shells keep their shading under AgX
        "build": build_studio,
    }


def studio_world(level=0.006):
    world = bpy.data.worlds.new("studio")
    bpy.context.scene.world = world
    try_set(world, "use_nodes", True)
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (level, level * 1.05, level * 1.25, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    wo = nt.nodes.new("ShaderNodeOutputWorld")
    link(nt, bg.outputs["Background"], wo.inputs["Surface"])


def grid_floor_material(spacing, width, fade_near, fade_far):
    """Dark graphite floor, slightly glossy, with thin grid lines; lines and
    floor both fade out with the distance from the camera."""
    mat, nt, out = new_material("studio_floor")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    link(nt, geo.outputs["Position"], sep.inputs[0])
    lines = []
    for axis in ("X", "Y"):
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "MULTIPLY_ADD"
        m1.inputs[1].default_value = 1.0 / spacing
        m1.inputs[2].default_value = 0.5
        link(nt, sep.outputs[axis], m1.inputs[0])
        fr = nt.nodes.new("ShaderNodeMath")
        fr.operation = "FRACT"
        link(nt, m1.outputs[0], fr.inputs[0])
        d = nt.nodes.new("ShaderNodeMath")
        d.operation = "SUBTRACT"
        d.inputs[1].default_value = 0.5
        link(nt, fr.outputs[0], d.inputs[0])
        ab = nt.nodes.new("ShaderNodeMath")
        ab.operation = "ABSOLUTE"
        link(nt, d.outputs[0], ab.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = 0.5 * width / spacing
        mr.inputs["From Max"].default_value = width / spacing
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        link(nt, ab.outputs[0], mr.inputs["Value"])
        lines.append(mr)
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    link(nt, lines[0].outputs[0], mx.inputs[0])
    link(nt, lines[1].outputs[0], mx.inputs[1])
    cd = nt.nodes.new("ShaderNodeCameraData")
    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.interpolation_type = "SMOOTHSTEP"
    fade.inputs["From Min"].default_value = fade_near
    fade.inputs["From Max"].default_value = fade_far
    fade.inputs["To Min"].default_value = 1.0
    fade.inputs["To Max"].default_value = 0.0
    link(nt, cd.outputs["View Distance"], fade.inputs["Value"])
    lf = nt.nodes.new("ShaderNodeMath")
    lf.operation = "MULTIPLY"
    link(nt, mx.outputs[0], lf.inputs[0])
    link(nt, fade.outputs[0], lf.inputs[1])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    link(nt, lf.outputs[0], mix.inputs["Factor"])
    mix.inputs[6].default_value = (0.005, 0.0052, 0.006, 1.0)
    mix.inputs[7].default_value = (0.024, 0.026, 0.03, 1.0)
    # The floor itself sinks into black further away (no visible horizon).
    dim = nt.nodes.new("ShaderNodeMix")
    dim.data_type = "RGBA"
    link(nt, fade.outputs[0], dim.inputs["Factor"])
    dim.inputs[6].default_value = (0.004, 0.004, 0.005, 1.0)
    link(nt, mix.outputs[2], dim.inputs[7])
    p = _principled(nt, None, rough=0.45)
    link(nt, dim.outputs[2], sock(p, "Base Color"))
    set_in(p, ["Specular IOR Level", "Specular"], 0.03)
    # Lines glow faintly (the key/fill lights do not reach the floor, see
    # build_studio), so the grid reads near the camera too.
    set_in(p, ["Emission Color", "Emission"], (0.012, 0.013, 0.016, 1.0))
    link(nt, lf.outputs[0], sock(p, "Emission Strength"))
    link(nt, sock(p, "BSDF", True), out.inputs["Surface"])
    return mat


def area_light(name, power, size, color, local, parent, target, coll, receivers=None):
    li = bpy.data.lights.new(name, "AREA")
    li.shape = "DISK"
    li.size = size
    li.energy = power
    li.color = color
    try_set(li, "spread", math.radians(120))
    obj = bpy.data.objects.new(name, li)
    link_object(obj, coll)
    obj.parent = parent
    obj.location = Vector(local)
    try_set(obj, "visible_camera", False)
    try_set(obj, "visible_glossy", True)
    con = obj.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    if receivers is not None:      # Cycles light linking: light only these
        try:
            obj.light_linking.receiver_collection = receivers
        except AttributeError:
            pass
    return obj


def build_studio(ctx: Ctx, cam_pos, look, D=None):
    """Floor + three lights riding with the camera (positions in the camera
    frame, aimed at the camera target), so the lighting stays the same
    while the camera follows the flight."""
    coll = ctx.coll
    b = ctx.fl.span
    D = D or float(np.median(np.linalg.norm(np.asarray(look) - np.asarray(cam_pos), axis=1)))
    studio_world()
    spacing = 0.5 * b if b >= 0.3 else 0.25 * max(b, 0.1)
    me = bpy.data.meshes.new("studio_floor")
    c = np.asarray(look)[:, :2].mean(0)
    s = 300.0 * max(b, 0.2)
    me.from_pydata([(c[0] - s, c[1] - s, 0), (c[0] + s, c[1] - s, 0), (c[0] + s, c[1] + s, 0),
                    (c[0] - s, c[1] + s, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(grid_floor_material(spacing, 0.035 * spacing, 1.0 * D, 3.5 * D))
    link_object(bpy.data.objects.new("studio_floor", me), coll)
    cam = bpy.context.scene.camera
    tgt = bpy.data.objects["camera_target"]
    models = bpy.data.collections.get("ornithopter")
    # Camera frame: -Z = towards the subject (at z = -D), +X right, +Y up.
    # Key, kicker and fill light only the models (light linking): no hot
    # spots on the floor near the camera; the rim (backlit blades) too, as it
    # would rake across the floor towards the camera. A soft top light makes
    # the pool on the floor under the model.
    lights = (("key", (-0.95 * D, 0.75 * D, -0.45 * D), 0.9 * D, (1.0, 0.97, 0.93), 11.0, models),
              ("rim", (0.55 * D, 0.85 * D, -2.4 * D), 0.6 * D, (0.92, 0.96, 1.0), 40.0, models),
              ("pool", (0.0, 1.1 * D, -1.15 * D), 1.0 * D, (0.95, 0.97, 1.0), 1.6, None),
              ("kicker", (-0.8 * D, 0.25 * D, -2.0 * D), 0.4 * D, (0.95, 0.97, 1.0), 12.0, models),
              ("fill", (1.0 * D, 0.45 * D, -0.3 * D), 0.8 * D, (0.9, 0.94, 1.0), 3.0, models))
    for name, loc, size, color, k, rec in lights:
        dist = float(np.linalg.norm(np.asarray(loc) - np.array([0.0, 0.0, -D])))
        area_light(f"studio_{name}", k * dist * dist, size, color, loc, cam, tgt, coll, rec)
    return None


# =====================================================================================
# Render settings
# =====================================================================================

def gpu_backend():
    """Enable a GPU for Cycles if one is usable; returns the backend name."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return None
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except (TypeError, ValueError):
            continue
        devs = [d for d in prefs.devices if d.type == backend]
        if devs:
            for d in prefs.devices:
                d.use = d.type == backend
            return backend
    return None


def configure(engine, res, samples, shutter, fps, still=False, mb_steps=0, device="auto"):
    sc = bpy.context.scene
    r = sc.render
    w, h = map(int, res.lower().split("x"))
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.fps = int(round(fps))
    r.fps_base = r.fps / fps
    r.use_motion_blur = True
    r.motion_blur_shutter = shutter
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    vs = sc.view_settings
    try_set(vs, "view_transform", "AgX")
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Base Contrast"):
        if try_set(vs, "look", look):
            break
    vs.exposure = 0.0
    if engine == "cycles":
        r.engine = "CYCLES"
        backend = gpu_backend() if device == "gpu" else None
        sc.cycles.device = "GPU" if backend else "CPU"
        sc.cycles.samples = samples or (160 if still else 24)
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.02
        sc.cycles.use_denoising = True
        try_set(sc.cycles, "denoiser", "OPENIMAGEDENOISE")
        sc.cycles.max_bounces = 8
        sc.cycles.diffuse_bounces = 3 if still else 2
        sc.cycles.glossy_bounces = 3 if still else 2
        sc.cycles.transmission_bounces = 8 if still else 6
        try_set(sc.cycles, "caustics_reflective", False)
        try_set(sc.cycles, "caustics_refractive", False)
        try_set(sc.cycles, "denoising_prefilter", "ACCURATE")
        r.use_persistent_data = True          # keep the BVH between frames
        sc.cycles.transparent_max_bounces = 16
        sc.cycles.volume_bounces = 0
        try_set(sc.cycles, "volume_step_rate", 4.0)
        try_set(sc.cycles, "texture_limit_render", "2048")
        print(f"engine: Cycles on {backend or 'CPU'}, {sc.cycles.samples} samples")
    else:
        for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            if try_set(r, "engine", name):
                break
        ee = sc.eevee
        try_set(ee, "taa_render_samples", samples or (128 if still else 64))
        try_set(ee, "use_raytracing", True)
        try_set(ee, "ray_tracing_method", "SCREEN")
        try_set(ee.ray_tracing_options if hasattr(ee, "ray_tracing_options") else ee,
                "resolution_scale", "2")
        try_set(ee, "use_shadows", True)
        try_set(ee, "shadow_ray_count", 2)
        try_set(ee, "shadow_step_count", 8)
        try_set(ee, "shadow_resolution_scale", 1.0)
        try_set(ee, "motion_blur_steps", mb_steps or 4)
        try_set(ee, "use_volumetric_shadows", True)
        try_set(ee, "volumetric_tile_size", "4")
        try_set(ee, "volumetric_end", 3000.0)
        try_set(ee, "use_gtao", True)
        try_set(ee, "fast_gi_method", "GLOBAL_ILLUMINATION")
        print(f"engine: {r.engine}, {getattr(ee, 'taa_render_samples', '?')} samples")
    for obj in sc.objects:
        if obj.name.startswith("orni_"):
            try:
                obj.cycles.motion_steps = mb_steps or 4   # 2^(n-1)+1 samples: curved wing arcs
            except AttributeError:
                pass


class FrameTimer:
    def __init__(self):
        self.times, self._t = [], None
        bpy.app.handlers.render_pre.append(self.pre)
        bpy.app.handlers.render_post.append(self.post)

    def pre(self, *_):
        self._t = time.perf_counter()

    def post(self, sc, *_):
        if self._t is not None:
            dt = time.perf_counter() - self._t
            self.times.append(dt)
            print(f"frame {sc.frame_current}: {dt:.1f} s", flush=True)


def encode_mp4(frames_dir: Path, pattern_files, out: Path, fps: float, res):
    """Encode the PNG frames with Blender's bundled FFmpeg (H.264 MP4)."""
    main = bpy.context.window.scene if bpy.context.window else bpy.context.scene
    enc = bpy.data.scenes.new("encode")
    w, h = map(int, res.lower().split("x"))
    enc.render.resolution_x, enc.render.resolution_y = w, h
    enc.render.resolution_percentage = 100
    enc.render.fps = int(round(fps))
    enc.render.fps_base = enc.render.fps / fps
    se = enc.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences  # 4.4+ / older
    files = sorted(pattern_files)
    st = strips.new_image("frames", str(frames_dir / files[0]), channel=1, frame_start=1)
    for f in files[1:]:
        st.elements.append(f)
    enc.frame_start, enc.frame_end = 1, len(files)
    try_set(enc.view_settings, "view_transform", "Standard")
    im = enc.render.image_settings
    try_set(im, "media_type", "VIDEO")
    im.file_format = "FFMPEG"
    ff = enc.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    try_set(ff, "constant_rate_factor", "HIGH")
    try_set(ff, "ffmpeg_preset", "GOOD")
    ff.gopsize = int(round(fps))
    enc.render.use_sequencer = True
    enc.render.filepath = str(out)
    bpy.ops.render.render(animation=True, scene=enc.name)
    produced = sorted(out.parent.glob(out.name + "*"))
    if produced and produced[0] != out:
        produced[0].replace(out)
    del main


# =====================================================================================
# Main
# =====================================================================================

DEFAULT_SCENE = {"bionic_hummingbird": "garden", "hummingbird": "garden",
                 "bionic_dragonfly": "pond", "dragonfly": "pond"}


def inspect_assets(assets: Assets, manifest: Path):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    lib = Library(assets)
    for a in data["assets"]:
        if a["type"] != "model":
            continue
        top = lib.variants(a["id"], "near")
        hs, rs = lib_top_sizes(top)
        names = sorted(o.name for o in lib.objects(a["id"]))
        print(f"{a['id']}: {len(names)} objects, {len(hs)} variants (LOD near), "
              f"height {hs.min():.2f}-{hs.max():.2f} m, radius {rs.min():.2f}-{rs.max():.2f} m")
        print("   ", ", ".join(names[:16]), "..." if len(names) > 16 else "")


def main():
    args = parse_args()
    assets = Assets(cache_root(args.cache))
    repo = Path(__file__).resolve().parents[2]
    if args.inspect_assets:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        inspect_assets(assets, repo / "tools" / "assets_manifest.json")
        return
    fl = Flight(args.flight)
    meta = fl.meta
    scene_name = args.scene or DEFAULT_SCENE.get(meta.get("style"), "meadow")
    if scene_name not in SCENES:
        fail(f"unknown scene {scene_name!r}; choose from {sorted(SCENES)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    playback_fps = args.fps or fl.fps
    sc.render.fps = int(round(playback_fps))
    lib = Library(assets)
    rng = np.random.default_rng(args.seed)

    # --- clip window and frame mapping (fractional frames = subframes) -------------
    t_end = float(fl.time[-1])
    start = args.start if args.start is not None else min(0.5, 0.1 * t_end)
    length = args.seconds if args.seconds is not None else t_end - start
    length = min(length, t_end - start)
    n_frames = max(1, int(round(length * playback_fps * args.slowmo)))
    sim_per_frame = length / n_frames                       # flight seconds per frame
    sel = (fl.time >= start - 1e-9) & (fl.time <= start + length + 1e-9)
    t_keys = fl.time[sel]
    f_keys = 1.0 + (t_keys - start) / sim_per_frame
    t_frames = start + np.arange(n_frames) * sim_per_frame
    frame_numbers = np.arange(1, n_frames + 1, dtype=float)

    spec = SCENES[scene_name](Ctx(fl, lib, rng, None, args.density, None))
    anchor = np.asarray(spec["anchor"], float)
    mid = np.mean([fl.body(t) for t in t_frames], axis=0)
    offset = anchor - mid

    # --- ornithopter -----------------------------------------------------------------
    orni = collection("ornithopter")
    mats = ornithopter_materials(meta)
    parts = build_ornithopter(fl, mats, orni)
    pp, pq = fl.a["part_pos"], fl.a["part_quat"]
    for k, obj in enumerate(parts):
        b = fl.meta["parts"].index(obj.name[len("orni_"):])
        key_transforms(obj, f_keys, locs=pp[sel, b].astype(float) + offset,
                       quats=pq[sel, b].astype(float))

    # --- camera ------------------------------------------------------------------------
    rig = collection("rig")
    cam_style = dict(spec["camera"])
    for kv in filter(None, (args.camera or "").split(",")):
        k, v = (x.strip() for x in kv.split("="))
        if k in ("look_x", "look_y", "look_z"):     # aim offset (m), e.g. a group's centre
            lo = list(cam_style.get("look_offset", (0.0, 0.0, 0.0)))
            lo["xyz".index(k[-1])] = float(v)
            cam_style["look_offset"] = tuple(lo)
        else:
            cam_style[k] = float(v)
    cam_obj, cam_pos, look = camera_rig(fl, offset, t_frames, frame_numbers, cam_style, rig)
    cam_obj.data.dof.focus_object = parts[0]

    # --- environment -------------------------------------------------------------------
    view_az = math.degrees(math.atan2(*(look.mean(0) - cam_pos.mean(0))[[1, 0]]))
    if not spec.get("studio"):
        setup_world(assets.path(spec["hdri"]), spec["hdri_strength"],
                    view_az + spec["sun_rel_azimuth"], spec["sun_strength"], spec["sun_tint"],
                    spec["sun_angle"], haze=spec.get("haze", 0.0),
                    haze_color=spec.get("haze_color", (0.75, 0.82, 0.92)))

    def keep_pts(step):
        """Keep-out: body path (window +-0.5 s) and camera sight lines."""
        tt = fl.time[(fl.time >= start - 0.5) & (fl.time <= start + length + 0.5)]
        body = np.array([fl.body(t) for t in tt[:: max(1, len(tt) // 400)]]) + offset
        lines = []
        for cp, lk in zip(cam_pos[:: max(1, len(cam_pos) // 40)], look[:: max(1, len(look) // 40)]):
            n = max(2, int(np.linalg.norm(lk - cp) / step))
            s = np.linspace(0.08, 1.0, n)[:, None]
            lines.append(cp + s * (lk - cp))
        return np.concatenate([body] + lines)

    env = collection("environment")
    ctx = Ctx(fl, lib, rng, env, args.density, keep_pts)
    spec["build"](ctx, cam_pos, look)
    if spec.get("aerial"):
        apply_aerial(*spec["aerial"])

    sc.frame_start, sc.frame_end = 1, n_frames
    timer = FrameTimer()
    shutter = spec["shutter"] if not (args.still or args.sequence) else spec.get("still_shutter", 0.12)
    if args.shutter is not None:
        shutter = args.shutter
    still = args.still or (args.res if args.sequence else None)
    engine = args.engine
    if engine == "auto":
        # Measured on the reference machine (Ryzen AI 9 365, Radeon 880M):
        # Cycles on the CPU beats EEVEE and Cycles-HIP on this iGPU.
        engine = "cycles"
    configure(engine, still or args.res, args.samples, shutter, playback_fps, bool(still),
              args.mb_steps, args.device)
    sc.view_settings.exposure = spec.get("exposure", 0.0)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))

    if args.bench:
        sc.frame_set(args.bench)
        for name, eng, smp, steps, dev in (("eevee_64s_4st", "eevee", 64, 4, "auto"),
                                            ("eevee_32s_2st", "eevee", 32, 2, "auto"),
                                            ("eevee_64s_8st", "eevee", 64, 8, "auto"),
                                            ("cycles_gpu_64s", "cycles", 64, 4, "gpu"),
                                            ("cycles_cpu_64s", "cycles", 64, 4, "cpu")):
            configure(eng, args.res, smp, shutter, playback_fps, False, steps, dev)
            for rep in range(2 if eng == "eevee" else 1):     # 1st EEVEE pass compiles shaders
                t0 = time.perf_counter()
                sc.render.filepath = str(out / f"bench_{name}.png")
                bpy.ops.render.render(write_still=True)
                print(f"BENCH {name} pass {rep}: {time.perf_counter() - t0:.1f} s", flush=True)
        return
    if args.sequence:
        render_sequence(fl, parts, offset, start, length, args.sequence, out, cam_obj)
    elif args.still:
        t = args.still_time if args.still_time is not None else start + 0.5 * length
        if not args.exact_time:
            t = spread_pose_time(fl, t, start, start + length, sim_per_frame)
        print(f"still at flight time {t:.3f} s")
        for ex in args.extra:
            pose_extra(ex, fl, t, offset, bpy.data.collections["ornithopter"],
                       exact=args.exact_time)
        sc.frame_set(int(math.floor(1 + (t - start) / sim_per_frame)),
                     subframe=float((1 + (t - start) / sim_per_frame) % 1.0))
        # A still is sharp on the body: freeze the camera (no camera-motion
        # blur) and keep motion blur on the wings only.
        mw = cam_obj.matrix_world.copy()
        cam_obj.constraints.clear()
        cam_obj.animation_data_clear()
        cam_obj.matrix_world = mw
        cam_obj.data.dof.focus_distance = (parts[0].matrix_world.translation
                                           - mw.translation).length
        cam_obj.data.dof.focus_object = parts[0]
        try:
            parts[0].cycles.use_motion_blur = False
        except AttributeError:
            pass
        if args.view:
            sc.camera = ortho_view(fl, t, offset, args.view, parts[0])
            sc.render.use_motion_blur = False
        if shutter <= 0:
            sc.render.use_motion_blur = False
        sc.render.filepath = str(out / "still.png")
        bpy.ops.render.render(write_still=True)
    else:
        frames_dir = out / "frames"
        frames_dir.mkdir(exist_ok=True)
        a, b = 1, n_frames
        if args.frames:
            a, b = (int(x) for x in args.frames.split(":"))
        sc.frame_start, sc.frame_end = a, b
        sc.render.filepath = str(frames_dir / "f_####")
        # Resume: frames already on disk are kept (re-run to continue a
        # stopped clip; delete the folder to start over).
        sc.render.use_overwrite = False
        bpy.ops.render.render(animation=True)
        if not args.no_mp4 and not args.frames:
            files = sorted(p.name for p in frames_dir.glob("f_*.png"))
            encode_mp4(frames_dir, files, out / "clip.mp4", playback_fps, args.res)
    if timer.times:
        print(f"render time: {len(timer.times)} frame(s), mean {np.mean(timer.times):.1f} s/frame, "
              f"total {np.sum(timer.times) / 60:.1f} min")
    (out / "render_info.json").write_text(json.dumps({
        "flight": str(args.flight), "model": meta["model"], "scene": scene_name,
        "engine": engine, "start": start, "seconds": length, "slowmo": args.slowmo,
        "frames": n_frames, "fps": playback_fps,
        "seconds_per_frame": float(np.mean(timer.times)) if timer.times else None},
        indent=2), encoding="utf-8")


def ortho_view(fl, t, offset, view, body_obj):
    """An orthographic camera in the body frame of the model at time ``t``:
    top (from +z, nose up), bottom (from -z, nose up), side (from +y, nose
    right), front (from +x). For checking geometry against the engine."""
    i = fl.index(t)
    R = Quaternion(fl.a["body_quat"][i].astype(float)).to_matrix()
    c = Vector(fl.a["body_pos"][i].astype(float) + offset)
    b = fl.span
    d, up = {"top": ((0, 0, 1), (1, 0, 0)), "bottom": ((0, 0, -1), (1, 0, 0)),
             "side": ((0, 1, 0), (0, 0, 1)), "front": ((1, 0, 0), (0, 0, 1))}[view]
    d, up = R @ Vector(d), R @ Vector(up)
    cam = bpy.data.cameras.new(f"ortho_{view}")
    cam.type = "ORTHO"
    cam.ortho_scale = 1.15 * b
    cam.clip_start, cam.clip_end = 0.01, 20 * b
    obj = bpy.data.objects.new(f"ortho_{view}", cam)
    link_object(obj)
    obj.location = c + d * 4 * b
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
    # roll so that ``up`` points up in the image
    m = obj.rotation_quaternion.to_matrix()
    y_img = m @ Vector((0, 1, 0))
    ang = math.atan2((y_img.cross(up)).dot(-d), y_img.dot(up))
    obj.rotation_quaternion = Quaternion(-d, -ang) @ obj.rotation_quaternion
    # A check view sees only the model, evenly lit: hide the ground, grey sky.
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and not o.name.startswith("orni_"):
            o.hide_render = True
    w = bpy.context.scene.world
    if w and w.node_tree and "Background" in w.node_tree.nodes:
        bg = w.node_tree.nodes["Background"]
        if not bg.inputs["Color"].is_linked:
            bg.inputs["Color"].default_value = (0.35, 0.37, 0.4, 1.0)
    return obj


def _heading(q):
    x = Quaternion(q).to_matrix() @ Vector((1.0, 0.0, 0.0))
    return math.atan2(x.y, x.x)


def pose_extra(spec_str, fl, t_main, offset, coll, exact=False):
    """Freeze another flight's pose (static, no motion blur) next to the
    main model: for the group shot. Same real scale, same materials code."""
    fields = spec_str.split(":")
    nums = []
    # Numbers from the end (a Windows path has a drive colon of its own).
    while fields and len(nums) < 8:
        try:
            nums.insert(0, float(fields[-1]))
        except ValueError:
            break
        fields.pop()
    path = ":".join(fields)
    t, fwd, left, up, yaw = nums[:5]
    scale = nums[5] if len(nums) >= 6 else 1.0
    roll = nums[6] if len(nums) >= 7 else 0.0
    gain = nums[7] if len(nums) >= 8 else 0.0
    ex = Flight(path)
    if not exact:
        t = spread_pose_time(ex, t, 0.0, float(ex.time[-1]), 1.0 / ex.fps)
    i = ex.index(t)
    im = fl.index(t_main)
    h_main = _heading(fl.a["body_quat"][im].astype(float))
    target = (fl.a["body_pos"][im].astype(float) + offset
              + np.array([math.cos(h_main), math.sin(h_main), 0.0]) * fwd
              + np.array([-math.sin(h_main), math.cos(h_main), 0.0]) * left
              + np.array([0.0, 0.0, up]))
    dyaw = h_main + math.radians(yaw) - _heading(ex.a["body_quat"][i].astype(float))
    rz = Quaternion((0.0, 0.0, 1.0), dyaw)
    # Optional extra bank (staging): about the new heading, + = left wing up.
    head = Vector((math.cos(h_main + math.radians(yaw)), math.sin(h_main + math.radians(yaw)), 0))
    rz = Quaternion(head, math.radians(roll)) @ rz
    mats = ornithopter_materials(ex.meta)
    parts = build_ornithopter(ex, mats, coll)
    bp = ex.a["body_pos"][i].astype(float)
    for obj in parts:
        b = ex.meta["parts"].index(obj.name.split(".")[0][len("orni_"):])
        rel = Vector(ex.a["part_pos"][i, b].astype(float) - bp) * scale
        obj.location = Vector(target) + rz @ rel
        obj.scale = (scale, scale, scale)
        obj.rotation_quaternion = rz @ Quaternion(ex.a["part_quat"][i, b].astype(float))
    key = bpy.data.objects.get("studio_key")
    if gain > 0 and key is not None:
        # Optional extra key light (studio): a copy of the key, linked to
        # this model only, at ``gain`` times its power (a darker model).
        lift = bpy.data.collections.new(f"lift_{ex.meta['model']}")
        for obj in parts:
            lift.objects.link(obj)
        lamp = key.copy()
        lamp.data = key.data.copy()
        lamp.data.energy *= gain
        lamp.name = f"studio_key_{ex.meta['model']}"
        for c in key.users_collection:
            c.objects.link(lamp)
        lamp.light_linking.receiver_collection = lift
    print(f"extra {ex.meta['model']} at t={t:.2f}s, pos {np.round(target, 3)}, key gain {gain}")
    return parts


def spread_pose_time(fl, t, t0, t1, dt_frame, window=0.25):
    """The frame time near ``t`` where the wings are most spread (their span
    axes closest to horizontal): a readable silhouette for a still."""
    best, score = t, 1e9
    for tc in np.arange(max(t0, t - window), min(t1, t + window), dt_frame / 4):
        i = fl.index(tc)
        wings = [k for k, n in enumerate(fl.meta["parts"]) if n.startswith("wing")]
        q = fl.a["part_quat"][i, wings].astype(float)
        zs = [abs((Quaternion(qq).to_matrix() @ Vector((0, 1, 0))).z) for qq in q]
        sc = float(np.mean(zs))
        if sc < score:
            best, score = float(tc), sc
    return best


def render_sequence(fl, parts, offset, start, length, n, out, cam_obj):
    """Stroboscopic still: ``n`` instants of the flight frozen as static
    copies (shared mesh data) in one frame, like a sequence photograph. The
    camera is fixed, framing the whole manoeuvre."""
    sc = bpy.context.scene
    times = np.linspace(start, start + length, n)
    coll = collection("sequence")
    pts = []
    for t in times:
        i = fl.index(t)
        for obj in parts:
            b = fl.meta["parts"].index(obj.name[len("orni_"):])
            cp = bpy.data.objects.new(f"{obj.name}_{t:.2f}", obj.data)
            cp.rotation_mode = "QUATERNION"
            cp.location = Vector(fl.a["part_pos"][i, b].astype(float) + offset)
            cp.rotation_quaternion = Quaternion(fl.a["part_quat"][i, b].astype(float))
            link_object(cp, coll)
        pts.append(fl.a["body_pos"][i].astype(float) + offset)
    for obj in parts:
        obj.hide_render = True
    pts = np.array(pts)
    # Side-on view of the manoeuvre, slightly below. The frame is fitted to
    # the path as seen from the side (along-path width and height, plus a
    # wingspan of margin), so the birds are as large as the path allows.
    path_dir = pts[-1] - pts[0]
    path_dir[2] = 0
    path_dir /= max(np.linalg.norm(path_dir), 1e-9)
    side = np.array([-path_dir[1], path_dir[0], 0.0])
    along = pts @ path_dir
    centre = pts.mean(0) + path_dir * (0.5 * (along.max() + along.min()) - along.mean())
    aspect = sc.render.resolution_x / sc.render.resolution_y
    width = max(np.ptp(along) + 1.6 * fl.span, (np.ptp(pts[:, 2]) + 1.6 * fl.span) * aspect)
    cam = cam_obj
    cam.animation_data_clear()
    cam.constraints.clear()
    lens = 50.0
    dist = width * lens / 36.0
    cam.data.lens = lens
    cam.data.dof.focus_object = None
    cam.data.dof.focus_distance = dist
    cam.data.dof.aperture_fstop = 11.0
    cam.location = Vector(centre + side * dist + np.array([0, 0, -0.08 * dist]))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = Vector(centre - np.asarray(cam.location)).to_track_quat("-Z", "Y")
    sc.render.use_motion_blur = False
    sc.render.filepath = str(out / "sequence.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
