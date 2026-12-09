"""Procedural visual models: what an ornithopter LOOKS like.

Everything here is cosmetic. The simulation integrates one rigid body with an
explicit mass and inertia, collides through the invisible ``hull`` capsule,
and computes aerodynamics on the wing strips; the meshes built here are
extra geoms with ``contype = conaffinity = 0`` on the fuselage and on the
wing mocap bodies, so they change no mass, inertia, contact, force or score.

A model chooses its look with the optional ``visual:`` block of
``model.yaml`` (see ``models/_template/model.yaml``)::

    visual:
      style: bird            # bird | hummingbird | dragonfly | generic
      colors: {body: "#101018", belly: "#0c0c10", accent: "#3a3470"}
      proportions: {head: 1.1, beak: 1.0, tail: 1.2, girth: 1.0, posture_deg: 0}

Without the block (or with an unknown style) the model gets the generic
look: a streamlined fuselage of its own length and radius, its tail
surfaces, and translucent membrane wings on its own planform. Every mesh is
generated here with numpy (no downloaded assets); a model may instead supply
its own mesh files (``visual.body_mesh`` / ``visual.wing_mesh``).

Wings are drawn in the engine's wing frame (x = chord towards the leading
edge, y = span outwards, z = x cross y) on the model's planform
(``WingPairSpec.chord_at``), so the drawn wing is the simulated one: same
span, chord distribution, hinge, stroke and feathering. Right wings use a
copy mirrored in z, because the wing frame of a right wing has z pointing
down. Wings are rigid in the simulation and are drawn rigid.

The main entry point is :func:`build` (cached), used by
:func:`ornizoo.sim.build_mjcf` and by the showcase renderer.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from .spec import VISUAL_STYLES, ModelSpec

PREFIX = "viz_"

# =====================================================================================
# Small maths
# =====================================================================================


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _smooth(x):
    return x * x * (3 - 2 * x)


def smoothstep(a: float, b: float, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _mix(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.asarray(t, float)[..., None]
    return a * (1 - t) + b * t


def bezier(p0, p1, p2, n: int = 8) -> np.ndarray:
    """Quadratic Bezier curve through control points (stems, feathers)."""
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * (1 - t) * t * np.asarray(p1, float) \
        + t**2 * np.asarray(p2, float)


def spline(points, n: int) -> np.ndarray:
    """``n`` samples of the uniform Catmull-Rom curve through the rows of
    ``points`` (K, D): smooth lofts from a few hand-placed stations."""
    P = np.asarray(points, float)
    K = len(P)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    s = np.linspace(0, K - 1, n)
    i = np.minimum(s.astype(int), K - 2)
    t = (s - i)[:, None]
    p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                  + (3 * p1 - p0 - 3 * p2 + p3) * t**3)


def quat_axis(axis, angle: float) -> np.ndarray:
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * _unit(axis)])


def quat_z(angle: float) -> np.ndarray:
    return quat_axis([0, 0, 1], angle)


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotate(q, v) -> np.ndarray:
    """Rotate vector(s) ``v`` (3,) or (N, 3) by unit quaternion ``q`` (w, x, y, z)."""
    w, u = float(q[0]), np.asarray(q[1:], float)
    v = np.asarray(v, float)
    c = np.cross(u, v)
    return v + 2 * w * c + 2 * np.cross(u, c)


def quat_from_to(a, b) -> np.ndarray:
    """Shortest rotation taking direction ``a`` to direction ``b``."""
    a, b = _unit(a), _unit(b)
    c = np.cross(a, b)
    w = 1.0 + float(np.dot(a, b))
    if w < 1e-8:
        return np.array([0.0, 1.0, 0.0, 0.0])
    return _unit(np.concatenate([[w], c]))


def rot_y(angle: float) -> np.ndarray:
    """Matrix of a rotation by ``angle`` about y (positive = nose up)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


# =====================================================================================
# Textures
# =====================================================================================


def png_bytes(image: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array (or float in [0, 1]) as PNG bytes.

    Pure numpy + zlib, so models and scenes need no image library."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w = img.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img.reshape(h, w * 3)], axis=1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))


def fbm(shape: tuple[int, int], rng: np.random.Generator, base: int = 4, octaves: int = 5,
        persistence: float = 0.5) -> np.ndarray:
    """Tileable fractal value noise in [0, 1] (sum of smoothly interpolated
    random lattices, doubling the frequency each octave)."""
    h, w = shape
    out = np.zeros(shape)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = base * 2**o
        lattice = rng.random((n, n))
        y = np.arange(h) * n / h
        x = np.arange(w) * n / w
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = _smooth(y - y0)[:, None], _smooth(x - x0)[None, :]
        y1, x1 = (y0 + 1) % n, (x0 + 1) % n
        y0, x0 = y0 % n, x0 % n
        top = lattice[y0][:, x0] * (1 - fx) + lattice[y0][:, x1] * fx
        bot = lattice[y1][:, x0] * (1 - fx) + lattice[y1][:, x1] * fx
        out += amp * (top * (1 - fy) + bot * fy)
        total += amp
        amp *= persistence
    return out / total


_GROUND: dict = {}


def ground_texture(size: int = 512) -> bytes:
    """Soft meadow texture for the engine's ground plane (PNG bytes): low
    contrast greens with mown-looking bands, so motion over the ground reads
    without the distraction of a checkerboard."""
    if size not in _GROUND:
        rng = np.random.default_rng(5)
        big = fbm((size, size), rng, base=2, octaves=4)
        fine = fbm((size, size), rng, base=16, octaves=3)
        band = 0.5 + 0.5 * np.sin(2 * math.pi * 4 * np.arange(size) / size)[None, :]
        t = np.clip(0.60 * big + 0.12 * fine + 0.10 * band, 0, 1)
        img = _mix((0.32, 0.42, 0.23), (0.50, 0.58, 0.32), t)
        img = img * (0.97 + 0.03 * fbm((size, size), rng, base=64, octaves=1))[..., None]
        _GROUND[size] = png_bytes(img)
    return _GROUND[size]


# =====================================================================================
# Meshes
# =====================================================================================


class Palette:
    """A small texture of colour ramps. Meshes get their colours through
    texture coordinates: v selects a ramp, u the position along it, so one
    texture gives smooth gradients (dark back, light belly) on every part."""

    WIDTH, ROWS_PER_RAMP, MAX_RAMPS = 64, 4, 128

    def __init__(self):
        self.ramps: list[np.ndarray] = []
        self._index: dict = {}

    def ramp(self, *colours) -> float:
        """v coordinate of a ramp through ``colours`` (evenly spaced)."""
        stops = np.clip(np.asarray([np.asarray(c, float)[:3] for c in colours]), 0, 1)
        key = tuple(map(tuple, np.round(stops, 3)))
        if key not in self._index:
            if len(self.ramps) >= self.MAX_RAMPS:
                raise ValueError("palette full: reuse ramps")
            x = np.linspace(0, 1, self.WIDTH)
            xs = np.linspace(0, 1, len(stops))
            self.ramps.append(np.stack([np.interp(x, xs, stops[:, c]) for c in range(3)], -1))
            self._index[key] = len(self.ramps) - 1
        k = self._index[key]
        return (k * self.ROWS_PER_RAMP + self.ROWS_PER_RAMP / 2) / (self.MAX_RAMPS * self.ROWS_PER_RAMP)

    @staticmethod
    def u(t) -> np.ndarray:
        """Texture u of position ``t`` in [0, 1] along a ramp (texel centres)."""
        return (0.5 + np.clip(t, 0, 1) * (Palette.WIDTH - 1)) / Palette.WIDTH

    def image(self) -> np.ndarray:
        img = np.zeros((self.MAX_RAMPS * self.ROWS_PER_RAMP, self.WIDTH, 3))
        for k, r in enumerate(self.ramps):
            img[k * self.ROWS_PER_RAMP:(k + 1) * self.ROWS_PER_RAMP] = r
        return img


def _transport_frames(path: np.ndarray, up=None):
    """Tangents and a twist-free normal/binormal pair along a polyline."""
    t = _unit(np.gradient(path, axis=0))
    ref = np.asarray(up if up is not None else ([0, 0, 1] if abs(t[0, 2]) < 0.9 else [1, 0, 0]),
                     float)
    n = _unit(ref - np.dot(ref, t[0]) * t[0])
    normals, binormals = [], []
    for ti in t:
        n = _unit(n - np.dot(n, ti) * ti)
        normals.append(n)
        binormals.append(np.cross(ti, n))
    return t, np.array(normals), np.array(binormals)


_ICO_CACHE: dict = {}


def icosphere(subdiv: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere (vertices, outward-wound faces)."""
    if subdiv in _ICO_CACHE:
        return _ICO_CACHE[subdiv]
    p = (1 + 5**0.5) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p),
         (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(subdiv):
        cache, new_f = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                verts.append(_unit(verts[a] + verts[b]))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_f += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = new_f
    vs, fs = np.array(verts), np.array(f)
    _ICO_CACHE[subdiv] = (vs, _outward(vs, fs))
    return _ICO_CACHE[subdiv]


def _orient(verts: np.ndarray, faces: np.ndarray, inside) -> np.ndarray:
    """Wind faces so that their normals point away from ``inside``."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    n = np.cross(b - a, c - a)
    out = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.asarray(inside, float))
    faces = faces.copy()
    faces[out < 0] = faces[out < 0][:, ::-1]
    return faces


def _outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Wind a closed, consistently wound surface outwards (positive volume)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
    return faces if volume >= 0 else faces[:, ::-1].copy()


class MeshBuilder:
    """Accumulates smooth triangle geometry (with palette texture
    coordinates) into one MuJoCo mesh. Every shape is closed or two-sided,
    because MuJoCo culls back faces."""

    def __init__(self, palette: Palette | None = None):
        self.palette = palette
        self._v: list[np.ndarray] = []
        self._f: list[np.ndarray] = []
        self._uv: list[np.ndarray] = []
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def add(self, verts, faces, uv=None) -> None:
        verts = np.asarray(verts, float).reshape(-1, 3)
        uv = np.zeros((len(verts), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2)
        self._v.append(verts)
        self._uv.append(uv)
        self._f.append(np.asarray(faces, int).reshape(-1, 3) + self._n)
        self._n += len(verts)

    def transform(self, R=None, t=(0.0, 0.0, 0.0)) -> None:
        """Apply x -> R x + t to everything added so far."""
        R = np.eye(3) if R is None else np.asarray(R, float)
        self._v = [v @ R.T + np.asarray(t, float) for v in self._v]

    def translated(self, d) -> "MeshBuilder":
        """Copy moved by ``d`` (3,)."""
        out = MeshBuilder(self.palette)
        for v, f, uv in zip(self._v, self._f, self._uv):
            out._v.append(v + np.asarray(d, float))
            out._f.append(f.copy())
            out._uv.append(uv)
        out._n = self._n
        return out

    def mirrored_z(self) -> "MeshBuilder":
        """Copy reflected in z (faces re-wound): right wings."""
        out = MeshBuilder(self.palette)
        for v, f, uv in zip(self._v, self._f, self._uv):
            out._v.append(v * [1, 1, -1])
            out._f.append(f[:, ::-1].copy())
            out._uv.append(uv)
        out._n = self._n
        return out

    # --- shapes -------------------------------------------------------------------
    def tube(self, path, radius, ramp: float = 0.0, t=None, sides: int = 8, radius2=None,
             up=None, around: bool = False, caps: bool = True, u_range=(0.0, 1.0)) -> None:
        """Tube along ``path`` (K, 3) with (elliptical: ``radius`` sideways,
        ``radius2`` along ``up``) radius per point. Colour runs along the
        ramp with ``t`` (default: along the length), or from top (u = 0) to
        bottom (u = 1) of the cross-section when ``around``."""
        path = np.asarray(path, float)
        K = len(path)
        r1 = np.broadcast_to(np.asarray(radius, float), (K,))
        r2 = r1 if radius2 is None else np.broadcast_to(np.asarray(radius2, float), (K,))
        t = np.linspace(0, 1, K) if t is None else np.asarray(t, float)
        tan, nor, bin_ = _transport_frames(path, up)
        th = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        ring = (path[:, None] + r2[:, None, None] * np.cos(th)[None, :, None] * nor[:, None]
                + r1[:, None, None] * np.sin(th)[None, :, None] * bin_[:, None])
        verts = ring.reshape(-1, 3)
        if around:
            u = np.broadcast_to(((1 - np.cos(th)) / 2)[None], (K, sides)).ravel()
        else:
            u = np.repeat(t, sides)
        u = u_range[0] + (u_range[1] - u_range[0]) * u
        uv = np.stack([Palette.u(u), np.full(len(verts), ramp)], 1)
        i, j = np.meshgrid(np.arange(K - 1), np.arange(sides), indexing="ij")
        a, b = i * sides + j, i * sides + (j + 1) % sides
        c, d = (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j
        faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                                np.stack([a, c, d], -1).reshape(-1, 3)])
        if caps:
            extra_v, extra_uv = [], []
            for end, sign in ((0, -1), (K - 1, 1)):
                centre = len(verts) + len(extra_v)
                extra_v.append(path[end] + sign * 0.3 * min(r1[end], r2[end]) * tan[end])
                extra_uv.append([Palette.u(u_range[0] + (u_range[1] - u_range[0])
                                           * (t[end] if not around else 0.5)), ramp])
                ring_idx = end * sides + np.arange(sides)
                fan = np.stack([np.full(sides, centre), np.roll(ring_idx, -1), ring_idx], 1)
                faces = np.vstack([faces, fan if sign > 0 else fan[:, ::-1]])
            verts = np.vstack([verts, extra_v])
            uv = np.vstack([uv, extra_uv])
            faces = _outward(verts, faces)
        else:
            faces = _orient(verts, faces, path.mean(0))
        self.add(verts, faces, uv)

    def ribbon(self, path, width, normal, ramp: float = 0.0, t=None, fold: float = 0.0,
               two_sided: bool = True, thickness: float = 0.0) -> None:
        """Thin blade along ``path``: width per point, lying across
        ``normal`` (a direction or one per point); ``fold`` lifts the midrib
        by that fraction of the width (leaves, feathers)."""
        path = np.asarray(path, float)
        K = len(path)
        w = np.broadcast_to(np.asarray(width, float), (K,))
        t = np.linspace(0, 1, K) if t is None else np.broadcast_to(np.asarray(t, float), (K,))
        tan = _unit(np.gradient(path, axis=0))
        nrm = np.broadcast_to(np.asarray(normal, float), (K, 3))
        side = _unit(np.cross(tan, nrm))
        lift = _unit(np.cross(side, tan))
        rows = [path - side * w[:, None] / 2, path + lift * (fold * w)[:, None],
                path + side * w[:, None] / 2]
        verts = np.stack(rows, 1).reshape(-1, 3)
        uv = np.stack([Palette.u(np.repeat(t, 3)), np.full(3 * K, ramp)], 1)
        faces = []
        for i in range(K - 1):
            for j in range(2):
                a, b = i * 3 + j, i * 3 + j + 1
                c, d = (i + 1) * 3 + j + 1, (i + 1) * 3 + j
                faces += [(a, b, c), (a, c, d)]
        faces = np.array(faces)
        # Front faces towards +lift.
        n0 = np.cross(verts[faces[0, 1]] - verts[faces[0, 0]], verts[faces[0, 2]] - verts[faces[0, 0]])
        if np.dot(n0, lift[0]) < 0:
            faces = faces[:, ::-1]
        self.add(verts, faces, uv)
        if two_sided:   # separate vertices so each side gets its own normals
            eps = max(thickness, 1e-4 * float(w.max()))
            back = (verts.reshape(K, 3, 3) - lift[:, None] * eps).reshape(-1, 3)
            self.add(back, faces[:, ::-1], uv)

    def blob(self, centre, radii, rng: np.random.Generator | None = None, ramp: float = 0.0,
             subdiv: int = 2, noise: float = 0.0, waves: int = 6, rot: float = 0.0,
             shade: tuple = (0.0, 1.0), R=None) -> None:
        """(Noise-displaced) ellipsoid. Colour runs from ``shade[0]`` at the
        bottom to ``shade[1]`` at the top of the ramp."""
        v, f = icosphere(subdiv)
        disp = np.zeros(len(v))
        if noise > 0 and rng is not None:
            for _ in range(waves):
                k = _unit(rng.normal(size=3)) * rng.uniform(1.5, 4.0)
                disp += np.sin(v @ k + rng.uniform(0, 2 * math.pi)) / waves ** 0.5
        p = v * (1 + noise * disp)[:, None] * np.asarray(radii, float)
        c, s = math.cos(rot), math.sin(rot)
        p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        if R is not None:
            p = p @ np.asarray(R, float).T
        h = (v[:, 2] + 1) / 2
        u = shade[0] + (shade[1] - shade[0]) * h
        self.add(p + np.asarray(centre, float), f, np.stack([Palette.u(u), np.full(len(v), ramp)], 1))

    def disc(self, centre, radius: float, ramp: float = 0.0, segments: int = 28,
             notch: float = 0.0, rim: float = 0.0, normal=(0, 0, 1), angle: float = 0.0) -> None:
        """Two-sided disc (lily pad) with an optional notch (radians wide)
        and a slightly raised rim; colour from centre (0) to edge (1)."""
        a = angle + notch / 2 + np.linspace(0, 2 * math.pi - notch, segments)
        edge = np.stack([np.cos(a), np.sin(a), np.full_like(a, rim / max(radius, 1e-9))], 1) * radius
        verts = np.vstack([[0, 0, 0], edge])
        q = quat_from_to([0, 0, 1], normal)
        verts = rotate(q, verts) + np.asarray(centre, float)
        uv = np.stack([Palette.u(np.r_[0.0, np.ones(segments)]), np.full(segments + 1, ramp)], 1)
        faces = np.array([(0, i, i + 1) for i in range(1, segments)])
        faces = _orient(verts, faces, np.asarray(centre) - rotate(q, [0, 0, 1]))
        self.add(verts, faces, uv)
        self.add(verts - 1e-4 * rotate(q, [0, 0, 1]), faces[:, ::-1], uv)

    def wing_surface(self, r, le, te, thickness, camber=0.0, ramp: float = 0.0, z=None,
                     top=(0.0, 0.4), bottom=(0.6, 1.0), n: int = 7) -> None:
        """Closed cambered wing (rounded leading edge, sharp trailing edge)
        between leading/trailing edge curves ``le``/``te`` (x, wing frame) at
        span stations ``r`` (y), with maximum ``thickness`` and ``camber``
        (absolute, per station or scalar) and an optional mid-surface
        height ``z``. Colour: ``top`` / ``bottom`` ranges of the ramp, from
        the leading to the trailing edge."""
        r = np.asarray(r, float)
        K = len(r)
        le, te = np.broadcast_to(le, (K,)), np.broadcast_to(te, (K,))
        th = np.broadcast_to(np.asarray(thickness, float), (K,))
        cb = np.broadcast_to(np.asarray(camber, float), (K,))
        z0 = np.zeros(K) if z is None else np.broadcast_to(np.asarray(z, float), (K,))
        s = (1 - np.cos(np.linspace(0, math.pi, n))) / 2               # LE 0 .. TE 1
        yt = 0.2969 * np.sqrt(s) - 0.1260 * s - 0.3516 * s**2 + 0.2843 * s**3 - 0.1036 * s**4
        yt = yt / yt.max() / 2                                           # half thickness, max 0.5
        yc = 4 * s * (1 - s)
        x = le[:, None] - s[None] * (le - te)[:, None]                   # (K, n)
        mid = z0[:, None] + cb[:, None] * yc[None]
        half = th[:, None] * yt[None]
        top_xyz = np.stack([x, np.repeat(r[:, None], n, 1), mid + half], -1)
        bot_xyz = np.stack([x, np.repeat(r[:, None], n, 1), mid - half], -1)
        # Ring: top TE -> LE, then bottom from just behind the LE to just before the TE.
        ring = np.concatenate([top_xyz[:, ::-1], bot_xyz[:, 1:-1]], 1)  # (K, 2n-2, 3)
        m = ring.shape[1]
        u = np.r_[top[0] + (top[1] - top[0]) * s[::-1], bottom[0] + (bottom[1] - bottom[0]) * s[1:-1]]
        verts = ring.reshape(-1, 3)
        uv = np.stack([Palette.u(np.tile(u, K)), np.full(K * m, ramp)], 1)
        i, j = np.meshgrid(np.arange(K - 1), np.arange(m), indexing="ij")
        a, b = i * m + j, i * m + (j + 1) % m
        c, d = (i + 1) * m + (j + 1) % m, (i + 1) * m + j
        faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                                np.stack([a, c, d], -1).reshape(-1, 3)])
        caps_v, caps_uv = [], []
        for end in (0, K - 1):
            centre = len(verts) + len(caps_v)
            caps_v.append(ring[end].mean(0))
            caps_uv.append([Palette.u(top[1]), ramp])
            idx = end * m + np.arange(m)
            fan = np.stack([np.full(m, centre), idx, np.roll(idx, -1)], 1)
            faces = np.vstack([faces, fan if end == 0 else fan[:, ::-1]])
        verts = np.vstack([verts, caps_v])
        uv = np.vstack([uv, caps_uv])
        self.add(verts, _outward(verts, faces), uv)

    # --- output -------------------------------------------------------------------
    def arrays(self):
        return (np.concatenate(self._v), np.concatenate(self._uv), np.concatenate(self._f))

    def msh(self) -> bytes:
        """MuJoCo binary mesh: counts, positions, (no normals), texcoords, faces."""
        v, uv, f = self.arrays()
        v, uv, f = v.astype("<f4"), uv.astype("<f4"), f.astype("<i4")
        return struct.pack("<4i", len(v), 0, len(uv), len(f)) + v.tobytes() + uv.tobytes() + f.tobytes()


def loft(mesh: MeshBuilder, stations, ramp: float, sides: int = 20, around: bool = True,
         R=None, offset=(0, 0, 0), n: int | None = None, u_range=(0.0, 1.0)) -> None:
    """Smooth body through ``stations`` = [(x, z, half-width, half-height),
    ...] along the body x axis (Catmull-Rom between stations), rotated by
    ``R`` and shifted by ``offset``; colour from back (top) to belly."""
    st = np.asarray(stations, float)
    fine = spline(st, n or 8 * len(st))
    x, z, w, h = fine.T
    w, h = np.maximum(w, 1e-5), np.maximum(h, 1e-5)
    R = np.eye(3) if R is None else np.asarray(R, float)
    path = np.stack([x, np.zeros_like(x), z], 1) @ R.T + np.asarray(offset, float)
    mesh.tube(path, w, ramp, radius2=h, up=R @ [0, 0, 1], around=around, sides=sides,
              u_range=u_range)


# =====================================================================================
# Styles
# =====================================================================================

#: Default colours per style (RGB, or RGBA for ``wing``: membranes are translucent).
DEFAULT_COLORS = {
    "bird": dict(body=(0.036, 0.036, 0.042), belly=(0.030, 0.030, 0.034),
                 wing=(0.036, 0.036, 0.042, 1.0), accent=(0.22, 0.20, 0.46),
                 beak=(0.030, 0.030, 0.034), eye=(0.015, 0.012, 0.010)),
    "mecha_bird": dict(body=(0.085, 0.090, 0.105), belly=(0.055, 0.058, 0.068),
                       wing=(0.070, 0.074, 0.086, 1.0), accent=(1.00, 0.36, 0.10),
                       beak=(0.50, 0.52, 0.56), eye=(1.00, 0.30, 0.08)),
    "bionic_bird": dict(body=(0.92, 0.93, 0.95), belly=(0.86, 0.88, 0.91),
                        wing=(0.97, 0.98, 1.00, 0.80), accent=(0.27, 0.40, 0.62),
                        beak=(0.10, 0.10, 0.12), eye=(0.04, 0.05, 0.07)),
    "bionic_swift": dict(body=(0.87, 0.88, 0.90), belly=(0.80, 0.82, 0.85),
                         wing=(0.90, 0.92, 0.95, 0.62), accent=(0.27, 0.40, 0.62),
                         beak=(0.10, 0.10, 0.12), eye=(0.04, 0.05, 0.07)),
    "bionic_hummingbird": dict(body=(0.93, 0.94, 0.95), belly=(0.84, 0.86, 0.88),
                               wing=(0.97, 0.98, 1.00, 0.72), accent=(0.05, 0.62, 0.48),
                               beak=(0.10, 0.10, 0.12), eye=(0.04, 0.05, 0.07)),
    "bionic_dragonfly": dict(body=(0.12, 0.13, 0.15), belly=(0.62, 0.66, 0.72),
                             wing=(0.92, 0.96, 1.00, 0.30), accent=(0.12, 0.45, 0.90),
                             beak=(0.92, 0.93, 0.95), eye=(0.08, 0.30, 0.40)),
    "hummingbird": dict(body=(0.10, 0.48, 0.26), belly=(0.86, 0.87, 0.83),
                        wing=(0.26, 0.25, 0.24, 0.62), accent=(0.85, 0.05, 0.22),
                        beak=(0.035, 0.035, 0.035), eye=(0.01, 0.01, 0.01)),
    "dragonfly": dict(body=(0.12, 0.42, 0.78), belly=(0.03, 0.04, 0.06),
                      wing=(0.86, 0.82, 0.64, 0.26), accent=(0.16, 0.52, 0.36),
                      beak=(0.05, 0.05, 0.05), eye=(0.10, 0.40, 0.44)),
    "generic": dict(body=(0.86, 0.84, 0.78), belly=(0.66, 0.65, 0.60),
                    wing=(0.80, 0.87, 0.94, 0.50), accent=(0.95, 0.45, 0.14),
                    beak=(0.95, 0.45, 0.14), eye=(0.05, 0.05, 0.06)),
}

#: Surface finishes (palette-textured materials).
FINISHES = {
    "sheen": dict(specular=0.4, shininess=0.7),       # glossy plumage, metallic insects
    "satin": dict(specular=0.25, shininess=0.30),
    "matte": dict(specular=0.06, shininess=0.10),
    "glossy": dict(specular=0.85, shininess=0.90),    # beaks, eyes, chitin
    "metal": dict(specular=1.0, shininess=0.80),      # robot shells and blades
    "shell": dict(specular=0.9, shininess=0.85, emission=0.05),   # bionic shells: lit-through
    "panel": dict(specular=0.45, shininess=0.5, emission=0.04),   # wing leading panel: satin
}


class Kit:
    """What a style draws with: the palette, one mesh per (part, finish),
    primitive geoms (eyes) and the model's colours and proportions."""

    def __init__(self, spec: ModelSpec, style: str):
        self.spec = spec
        self.style = style
        self.palette = Palette()
        self.rng = np.random.default_rng(11)
        self.colors = {k: np.asarray(v, float) for k, v in DEFAULT_COLORS[style].items()}
        for k, v in spec.visual.colors:
            self.colors[k] = np.asarray(v, float)
        self.parts: dict[tuple[str, str], MeshBuilder] = {}
        self.prims: dict[str, list] = {}
        # Separate feathers (for a later mechanism pass): one record per
        # blade with its part, group ("arm" = secondaries, "hand" =
        # primaries, "tail"), root, tip and stacking height.
        self.feathers: list[dict] = []
        # Moving parts: hands (part ``hand{p}``, wing frame, folding about
        # the wrist at span ``wrists[p]``) and fanning tail feathers (part
        # ``tail{k}``, body frame, swinging about ``tail_roots[k]`` =
        # (root, base angle)); see :class:`Visuals`.
        self.wrists: dict[int, float] = {}
        self.tail_roots: dict[int, tuple] = {}

    def mesh(self, part: str, finish: str) -> MeshBuilder:
        return self.parts.setdefault((part, finish), MeshBuilder(self.palette))

    def prim(self, part: str, xml: str) -> None:
        self.prims.setdefault(part, []).append(xml)

    def rgb(self, key: str, k: float = 1.0) -> np.ndarray:
        return np.clip(self.colors[key][:3] * k, 0, 1)

    def rgba(self, key: str) -> np.ndarray:
        c = self.colors[key]
        return np.r_[c[:3], c[3] if len(c) > 3 else 1.0]

    def ramp(self, *colours) -> float:
        return self.palette.ramp(*colours)

    def prop(self, name: str, default: float = 1.0) -> float:
        return float(self.spec.visual.proportion(name, default))


def _f(values, fmt: str = "{:.6g}") -> str:
    return " ".join(fmt.format(v) for v in np.ravel(values))


def _sphere(material: str, radius: float, pos) -> str:
    return (f'<geom type="sphere" size="{radius:.6g}" pos="{_f(pos)}" material="{PREFIX}{material}" '
            f'contype="0" conaffinity="0" group="1"/>')


# --- bird (crow) ------------------------------------------------------------------------

def _feather(m: MeshBuilder, base, direction, length: float, width: float, ramp: float,
             shade: float, up=(0, 0, 1), curl: float = 0.0, notch: float = 0.0,
             n: int = 9, thickness: float = 0.0, mecha: bool = False) -> None:
    """One flight feather: a slightly folded blade with a rounded tip,
    ``notch`` narrowing its outer part (emarginated primaries), ``curl``
    lifting the tip along ``up``. ``mecha``: a rigid blade with a
    chamfered tip."""
    t = np.linspace(0, 1, n)
    w = width * (0.75 + 0.25 * np.sin(np.clip(t, 0, 0.5) * math.pi))
    w = w * (1 - notch * smoothstep(0.35, 0.55, t))
    if mecha:
        w = w * np.clip((1 - t) / 0.22, 0.05, 1)
    else:
        w = w * np.sqrt(np.clip(1 - ((t - 0.80) / 0.20).clip(0) ** 2, 0.04, 1))
    pts = np.asarray(base, float) + np.outer(t, np.asarray(direction, float) * length) \
        + np.outer(t**2, np.asarray(up, float) * curl * length)
    m.ribbon(pts, w, up, ramp, t=np.full(n, shade), fold=0.02 if mecha else 0.06,
             thickness=thickness)


def _section_at(stations, x: float, n: int = 200):
    """(z, half-width, half-height) of a loft at body station ``x``."""
    fine = spline(np.asarray(stations, float), n)
    order = np.argsort(fine[:, 0])
    return tuple(float(np.interp(x, fine[order, 0], fine[order, i])) for i in (1, 2, 3))


def _seam(m: MeshBuilder, stations, x: float, radius: float, ramp: float, grow: float = 1.0,
          sides: int = 48) -> None:
    """A thin ring hugging a loft at station ``x`` (panel seam, glowing collar)."""
    z, w, h = _section_at(stations, x)
    th = np.linspace(0, 2 * math.pi, sides + 1)
    path = np.stack([np.full_like(th, x), w * grow * np.sin(th), z + h * grow * np.cos(th)], 1)
    m.tube(path, radius, ramp, sides=6, caps=False)


def _bird_body(kit: Kit, mecha: bool = False) -> None:
    """Corvid: a stout lofted body with a thick neck, a big head with a steep
    forehead, a heavy slightly hooked beak, eyes, and a rounded tail fan
    blended in with coverts. Reference: a 0.45 m crow.

    ``mecha``: the same smooth crow built as a robot: gunmetal shell with
    panel seams and a glowing collar, steel beak in two parts, glowing eyes,
    tail blades with steel shafts on a hinge."""
    spec = kit.spec
    L = spec.body.length
    s = L / 0.45
    g = s * kit.prop("girth") * float(np.clip((spec.body.radius / L) / (0.04 / 0.45), 0.7, 1.4))
    hd, bk, tl = s * kit.prop("head"), s * kit.prop("beak"), s * kit.prop("tail")
    body, belly, accent = kit.rgb("body"), kit.rgb("belly"), kit.rgb("accent")
    if mecha:
        shell = kit.ramp(body * 2.2, body * 1.4, body, _mix(body, belly, 0.6), belly)
        m = kit.mesh("body", "metal")
    else:
        sheen = body * 1.3 + accent * 0.05
        shell = kit.ramp(sheen, _mix(sheen, body, 0.6), body, body * 0.95, belly)
        m = kit.mesh("body", "sheen")
    torso = [(-0.118 * s, 0.012 * s, 0.020 * g, 0.013 * g),
             (-0.092 * s, 0.008 * s, 0.034 * g, 0.027 * g),
             (-0.050 * s, 0.002 * s, 0.047 * g, 0.042 * g),
             (0.000, 0.000, 0.052 * g, 0.049 * g),
             (0.050 * s, 0.005 * s, 0.047 * g, 0.046 * g),
             (0.090 * s, 0.014 * s, 0.037 * g, 0.037 * g),
             (0.114 * s, 0.020 * s, 0.031 * hd, 0.032 * hd),
             (0.136 * s, 0.025 * s, 0.035 * hd, 0.034 * hd),
             (0.156 * s, 0.027 * s, 0.034 * hd, 0.032 * hd),
             (0.172 * s, 0.023 * s, 0.025 * hd, 0.024 * hd),
             (0.183 * s, 0.019 * s, 0.014 * hd, 0.015 * hd)]
    loft(m, torso, shell, sides=28, n=110)
    # Beak: deep and heavy at the base, culmen curving down to a slight hook.
    beak = kit.ramp(kit.rgb("beak", 3.0), kit.rgb("beak", 1.4), kit.rgb("beak"))
    Lb = 0.058 * bk
    t = np.linspace(0, 1, 16)
    x0, z0 = 0.166 * s, 0.017 * s
    path = np.stack([x0 + Lb * t, np.zeros_like(t), z0 - Lb * (0.04 * t + 0.20 * t**3)], 1)
    prof = np.clip(1 - t, 0, 1) ** 0.75 + 0.03
    kit.mesh("body", "metal" if mecha else "glossy").tube(
        path, 0.0105 * hd * prof, beak, radius2=0.0135 * hd * prof, up=(0, 0, 1), sides=16,
        around=True)
    if mecha:
        dark = kit.ramp((0.015, 0.015, 0.018), (0.03, 0.03, 0.035))
        seams = kit.mesh("body", "matte")
        # Gape: the line between the two mandibles, on both sides of the beak.
        gape = path[:12] + np.outer(prof[:12], [0, 0, -0.0035 * hd])
        for side in (1, -1):
            seams.tube(gape + np.outer(prof[:12], [0, side * 0.0098 * hd, 0]), 0.0009 * hd, dark,
                       sides=5)
        # Panel seams around the shell, and a glowing collar at the neck.
        for x in (-0.075 * s, 0.035 * s, 0.140 * s):
            _seam(seams, torso, x, 0.0012 * s, dark, grow=1.004)
        _seam(kit.mesh("body", "glow"), torso, 0.104 * s, 0.0016 * s, dark, grow=1.01)
        # Dorsal seam from the crown to the tail.
        xs = np.linspace(-0.11 * s, 0.165 * s, 40)
        top = np.array([[x, 0.0, sum(_section_at(torso, x)[::2]) + 0.0004 * s] for x in xs])
        seams.tube(top, 0.0010 * s, dark, sides=5)
        for side in (1, -1):        # glowing eyes in dark sockets
            e = np.array([0.159 * s, side * 0.0282 * hd, 0.034 * s])
            kit.prim("body", _sphere("socket", 0.0074 * hd, e - [0, side * 0.0018 * hd, 0]))
            kit.prim("body", _sphere("glow", 0.0056 * hd, e + [0.0006 * hd, side * 0.0016 * hd, 0]))
    else:
        for side in (1, -1):        # eyes with a catch-light
            e = np.array([0.159 * s, side * 0.0285 * hd, 0.034 * s])
            kit.prim("body", _sphere("eye", 0.0052 * hd, e))
            kit.prim("body", _sphere("glint", 0.0013 * hd, e + [0.0025 * hd, side * 0.004 * hd,
                                                                  0.0022 * hd]))
    # Tail: coverts blending into a rounded fan of overlapping feathers.
    loft(m, [(-0.100 * s, 0.010 * s, 0.026 * g, 0.014 * g), (-0.135 * s, 0.009 * s, 0.032 * tl, 0.008 * g),
             (-0.165 * s, 0.008 * s, 0.034 * tl, 0.004 * g), (-0.185 * s, 0.008 * s, 0.020 * tl, 0.002 * g)],
         shell, sides=16)
    nf = 12
    base = np.array([-0.105 * s, 0.0, 0.009 * s])
    steel = kit.ramp(kit.rgb("beak", 1.3), kit.rgb("beak", 0.8))
    for k in range(nf):
        f = (k - (nf - 1) / 2) / ((nf - 1) / 2)              # -1 .. 1
        a = math.radians(26) * f
        d = np.array([-math.cos(a), math.sin(a), -0.02])
        length = 0.165 * tl * (1 - 0.07 * f * f)
        p0 = base + [0, 0, -0.0012 * s * abs(f) * 3]
        _feather(m, p0, d, length, 0.034 * tl, shell, 0.30 + 0.06 * (k % 2),
                 thickness=0.0015 * s, mecha=mecha)
        if mecha:                   # steel shaft on every blade
            kit.mesh("body", "glossy").tube(
                p0 + np.outer(np.linspace(0.05, 0.85, 6), d * length) + [0, 0, 0.0012 * s],
                np.linspace(0.0011, 0.0005, 6) * s, steel, sides=5)
    if mecha:                       # tail hinge
        y = np.linspace(-0.026, 0.026, 6) * g
        kit.mesh("body", "glossy").tube(np.stack([np.full_like(y, -0.110 * s), y,
                                                  np.full_like(y, 0.011 * s)], 1),
                                        0.0065 * s, steel, sides=12)


def _bird_wing(kit: Kit, wing, p: int, mecha: bool = False) -> None:
    """Bird wing on the model's planform: a thick covert surface with a
    rounded leading edge and a forward wrist, then individual flight
    feathers: secondaries along the arm's trailing edge and broad, splayed,
    emarginated primaries ('fingers') out to the model's span. The sweep
    moves leading and trailing edges together, so the chord at every span
    station stays the model's.

    ``mecha``: armoured covert panel with a steel leading-edge spar,
    shoulder and wrist joints, rigid blades with steel shafts."""
    S = wing.span
    part = f"wing{p}"
    m = kit.mesh(part, "metal" if mecha else "sheen")
    c_root = float(np.asarray(wing.chord_at(np.array([0.0])))[0])
    wing_rgb = kit.rgb("wing")
    if mecha:
        ramp = kit.ramp(wing_rgb * 2.4, wing_rgb * 1.5, wing_rgb, wing_rgb * 0.8, wing_rgb * 0.7)
    else:
        sheen = wing_rgb * 1.3 + kit.rgb("accent") * 0.05
        under = _mix(wing_rgb, (0.55, 0.55, 0.58), 0.12)
        ramp = kit.ramp(sheen, _mix(sheen, wing_rgb, 0.6), wing_rgb, under, under * 0.9)

    def chord(y):
        return np.asarray(wing.chord_at(np.asarray(y, float)), float)

    def sweep(u):           # x shift of the chord: wrist forward, hand swept back
        u = np.asarray(u, float)
        return c_root * (0.10 * np.exp(-((u - 0.42) / 0.20) ** 2) - 0.28 * smoothstep(0.45, 1.0, u))

    def le_x(y):
        return 0.30 * chord(y) + sweep(np.asarray(y) / S)

    # Coverts: front 62 % of the chord on the arm, rounding off over the hand.
    r = np.linspace(0.0, 0.74 * S, 40)
    u = r / S
    c = chord(r)
    hand = np.sqrt(np.clip(1 - ((u - 0.56) / 0.18).clip(0) ** 2, 0.05, 1))
    le = le_x(r)
    te = le - 0.62 * c * hand
    thick = c * (0.13 - 0.08 * u / 0.74) * (0.4 + 0.6 * hand)
    m.wing_surface(r, le, te, thick, 0.04 * c, ramp, top=(0.0, 0.35), bottom=(0.7, 0.8), n=9)
    # Secondaries: from under the coverts to the trailing edge.
    ns = 11
    ys = np.linspace(0.02 * S, 0.56 * S, ns)
    for k, y in enumerate(ys):
        cy = float(chord(y))
        x0 = float(le_x(y)) - 0.45 * cy
        length = 0.57 * cy
        a = math.radians(4 + 10 * y / S)             # pointing back and slightly out
        _feather(m, [x0, y, -0.004 * cy], [-math.cos(a), math.sin(a), 0], length,
                 1.9 * (ys[1] - ys[0]), ramp, 0.42 + 0.06 * (k % 2), thickness=0.006 * cy,
                 mecha=mecha)
    # Primaries: inner ones overlap, the outer six separate into fingers.
    steel = kit.ramp(kit.rgb("beak", 1.3), kit.rgb("beak", 0.8))
    npf = 8
    for k in range(npf):
        f = k / (npf - 1)
        y0 = (0.60 - 0.10 * f) * S
        c0 = float(chord(y0))
        base = np.array([float(le_x(y0)) - (0.05 + 0.40 * f) * c0, y0, -0.003 * c0])
        a = math.radians(3 - 42 * f ** 1.2)           # from spanwise to swept back
        d = np.array([math.sin(a), math.cos(a), 0.0])
        reach = (1.0 - 0.10 * f ** 1.5) * S           # rounded wing tip
        length = (reach - base[1]) / max(d[1], 0.35)
        curl = 0.05 * (1 - f)
        _feather(m, base, d, length, 0.26 * c0 * (1 - 0.15 * f), ramp, 0.40 + 0.05 * (k % 2),
                 curl=curl, notch=0.40 if k < 6 else 0.1, n=12, thickness=0.006 * c0,
                 mecha=mecha)
        if mecha:
            t = np.linspace(0.0, 0.88, 8)
            shaft = base + np.outer(t, d * length) + np.outer(t**2, [0, 0, curl * length]) \
                + [0, 0, 0.004 * c0]
            kit.mesh(part, "glossy").tube(shaft, np.linspace(0.016, 0.006, 8) * c0, steel, sides=6)
    if not mecha:
        return
    # Steel leading-edge spar (the "bone") with shoulder and wrist joints.
    spar = np.stack([le - 0.04 * c, r, 0.02 * c], 1)
    kit.mesh(part, "glossy").tube(spar[:-3], 0.30 * thick[:-3], steel, sides=10)
    joint = kit.ramp(kit.rgb("beak", 1.1), kit.rgb("beak", 0.6))
    kit.mesh(part, "metal").blob((0.40 * le[0], 0.01 * S, 0.0), (0.12 * c_root, 0.04 * S, 0.09 * c_root),
                                 ramp=ramp, subdiv=3, shade=(0.6, 0.0))
    iw = int(0.45 * (len(r) - 1))
    kit.mesh(part, "glossy").blob(spar[iw], np.full(3, 0.45 * thick[iw]), ramp=joint, subdiv=2)
    kit.mesh(part, "glow").blob(spar[iw] + [0, 0, 0.30 * thick[iw]], np.full(3, 0.20 * thick[iw]),
                                ramp=joint, subdiv=2)
    # Panel seam along the covert panel.
    seam = np.stack([le - 0.42 * c * hand, r, 0.04 * c * 0.96 + 0.40 * thick + 0.0006 * S], 1)
    dark = kit.ramp((0.015, 0.015, 0.018), (0.03, 0.03, 0.035))
    kit.mesh(part, "matte").tube(seam[1:-4], 0.0016 * S, dark, sides=5)


# --- bionic (robot ornithopter) design language -----------------------------------------
#
# Engineered versions of the animals: a glossy shell body, wings and tails
# built from separate, overlapping, translucent feather blades (lamellae)
# fanned out from a slender leading-edge arm, a coloured accent on a few
# blades. The blade tips lie on the model's own planform outline, so the
# drawn wing keeps the simulated span and chord distribution.

def _blade(m: MeshBuilder, root, tip, width: float, ramp: float, notch: float = 0.0,
           z_of=None, n: int = 10, thickness: float = 0.0, rib: MeshBuilder | None = None,
           rib_ramp: float = 0.0) -> None:
    """A straight lamella from ``root`` to ``tip`` (wing plane z = 0 plus
    ``z_of(y)``): narrow at the root, full width beyond 40 %, rounded tip;
    ``notch`` narrows the outer half (separated 'finger' tips). ``rib``
    draws a stiffening rod along the blade's leading edge (its 'shaft')."""
    t = np.linspace(0, 1, n)
    pts = np.asarray(root, float) + np.outer(t, np.asarray(tip, float) - np.asarray(root, float))
    if z_of is not None:
        pts[:, 2] += z_of(pts[:, 1])
    w = width * (0.40 + 0.60 * smoothstep(0.0, 0.45, t))
    w = w * (1 - notch * smoothstep(0.45, 0.70, t))
    w = w * np.sqrt(np.clip(1 - ((t - 0.82) / 0.18).clip(0) ** 2, 0.05, 1))
    m.ribbon(pts, w, [0, 0, 1], ramp, t=0.15 + 0.85 * t, fold=0.03, thickness=thickness)
    if rib is not None:
        d = _unit(pts[-1] - pts[0])
        side = _unit(np.cross([0, 0, 1], d))           # toward the blade's leading edge
        if side @ [1, 0, 0] < 0:
            side = -side
        k = slice(0, n - 1)
        rib.tube(pts[k] + np.outer(0.42 * w[k], side) + [0, 0, 0.6 * thickness],
                 np.linspace(0.05, 0.025, n - 1) * width, rib_ramp, sides=5)


def _lamella_wing(kit: Kit, wing, p: int, blades: int = 14, arm_end: float = 0.70,
                  accent: tuple = (4, 9), fingers: int = 5, arch: float = 0.05,
                  tip_round: float = 0.12) -> None:
    """Wing of separate blades fanned from a leading-edge arm with a wrist
    bend: inner blades point aft, outer ones spanwise; tips on the model's
    trailing edge and a rounded wing tip at the model's span."""
    S = wing.span
    part = f"wing{p}"

    def chord(y):
        return np.asarray(wing.chord_at(np.asarray(y, float)), float)

    c_root = float(chord(0.0))

    def le_x(y):
        u = np.asarray(y, float) / S
        return 0.28 * chord(y) + c_root * (0.10 * np.exp(-((u - 0.42) / 0.20) ** 2)
                                           - 0.22 * smoothstep(0.45, 1.0, u))

    def z_of(y):            # gentle static arch of the whole (rigid) wing
        u = np.clip(np.asarray(y, float) / S, 0, 1)
        return arch * S * 4 * u * (1 - u)

    # Outline the tips must reach: trailing edge, then a rounded tip.
    y_te = np.linspace(0.02 * S, (1 - tip_round) * S, 80)
    te = np.stack([le_x(y_te) - chord(y_te), y_te], 1)
    phi = np.linspace(0, math.pi / 2, 30)[1:]
    x_end, x_tip = te[-1, 0], float(le_x(S)) - 0.35 * float(chord(S))
    arc = np.stack([x_end + (x_tip - x_end) * (1 - np.cos(phi)),
                    (1 - tip_round) * S + tip_round * S * np.sin(phi)], 1)
    outline = np.vstack([te, arc])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))]
    targets = np.stack([np.interp(np.linspace(0, dist[-1], blades), dist, outline[:, i])
                        for i in range(2)], 1)
    spacing = dist[-1] / (blades - 1)
    plain, shade, tinted, rib = _blade_ramps(kit)
    m = kit.mesh(part, "blade")
    for k in range(blades):
        f = k / (blades - 1)
        y0 = 0.02 * S + (arm_end - 0.02) * S * f ** 0.9
        root = np.array([float(le_x(y0)) - 0.03 * float(chord(y0)), y0, 0.0012 * c_root * k])
        tip = np.r_[targets[k], 0.0012 * c_root * k]
        _blade(m, root, tip, 1.12 * spacing,
               tinted if k in accent else (shade if k % 2 else plain),
               notch=0.55 if k >= blades - fingers else 0.0, z_of=z_of,
               thickness=0.004 * c_root, rib=kit.mesh(part, "shell"), rib_ramp=rib)
    # Leading-edge arm with shoulder and wrist joints.
    y = np.linspace(0.0, arm_end * S + 0.02 * S, 30)
    arm = np.stack([le_x(y), y, z_of(y) + 0.004 * c_root], 1)
    shell = kit.ramp(kit.rgb("body", 1.05), kit.rgb("body"), kit.rgb("belly"))
    r = (0.055 - 0.030 * y / y[-1]) * c_root
    kit.mesh(part, "shell").tube(arm, r, shell, sides=12, around=True)
    kit.mesh(part, "shell").blob(arm[0], np.full(3, 1.3 * r[0]), ramp=shell, subdiv=2)
    iw = int(0.62 * (len(y) - 1))
    kit.mesh(part, "shell").blob(arm[iw], np.full(3, 1.35 * r[iw]), ramp=shell, subdiv=2)
    kit.mesh(part, "shell").blob(arm[iw] + [0, 0, 0.9 * r[iw]], np.full(3, 0.6 * r[iw]),
                                  ramp=tinted, subdiv=1)


def _vane(m: MeshBuilder, root, tip, width: float, ramp: float, notch: float = 0.0,
          n: int = 14, thickness: float = 0.0, point: float = 0.35,
          shaft: MeshBuilder | None = None, shaft_ramp: float = 0.0,
          edge: MeshBuilder | None = None, edge_ramp: float = 0.0, quill: float = 0.22,
          shaft_offset: float = 0.0, shaft_from: float = 0.0) -> np.ndarray:
    """One broad feather blade from ``root`` to ``tip`` in the plane z =
    const: a short narrow quill, a broad vane, a rounded-to-slightly-pointed
    tip (``point`` 0 = round, 1 = pointed); ``notch`` narrows the outer half
    (emarginated 'finger' primaries). ``shaft`` draws the rachis, a thin
    rod along the centre line on the upper face."""
    t = np.linspace(0, 1, n) ** 0.85
    root, tip = np.asarray(root, float), np.asarray(tip, float)
    pts = root + np.outer(t, tip - root)
    w = width * (quill + (1 - quill) * smoothstep(0.0, 0.28, t))
    w = w * (1 - notch * smoothstep(0.30, 0.58, t))
    end = np.clip((t - 0.70) / 0.30, 0, 1)
    w = w * (np.sqrt(np.clip(1 - end ** 2, 0, 1)) * (1 - point) + (1 - end) * point)
    w = np.maximum(w, 0.02 * width)
    m.ribbon(pts, w, [0, 0, 1], ramp, t=0.15 + 0.85 * t, fold=0.025, thickness=thickness)
    side = _unit(np.cross([0, 0, 1], tip - root))
    outline = np.vstack([pts + np.outer(0.5 * w, side), pts - np.outer(0.5 * w, side)])
    if shaft is not None:
        k = (t <= 0.93) & (t >= shaft_from)
        r = width * np.interp(t[k], [0, 0.3, 1], [0.050, 0.030, 0.012])
        lead = _unit(np.cross([0, 0, 1], tip - root))
        lead = lead if lead[0] >= 0 else -lead          # toward the blade's leading edge
        shaft.tube(pts[k] + np.outer(shaft_offset * w[k], lead) + [0, 0, 0.025 * width + thickness],
                   r, shaft_ramp, sides=6)
    if edge is not None:            # a thin coloured stripe along the leading edge
        d = _unit(tip - root)
        side = _unit(np.cross([0, 0, 1], d))
        if side @ [1, 0, 0] < 0:
            side = -side
        k = (t >= 0.25) & (t <= 0.9)
        for lift in (1, -1):        # on both faces, so it reads from below too
            edge.ribbon(pts[k] + np.outer(0.36 * w[k], side)
                        + [0, 0, lift * (2.5 * thickness + 1e-4)],
                        0.12 * w[k], [0, 0, 1], edge_ramp, thickness=thickness)
    return outline


def _shaft_ramp(kit: Kit, base) -> float:
    """Rachis colour: a contrasting line on light or dark vanes."""
    base = np.asarray(base, float)
    lum = float(base @ [0.3, 0.59, 0.11])
    tone = base * 0.55 if lum > 0.45 else _mix(base, (1, 1, 1), 0.45)
    return kit.ramp(_mix(tone, kit.rgb("accent"), 0.2), tone)


def _shingle_wing(kit: Kit, wing, p: int, feathers: int = 8, width: float = 1.0,
                  arch: float = 0.0, tip_round: float = 0.24,
                  accent_edge: bool | None = None, accent: str = "stripe",
                  panel: float = 0.20, panel_end: float | None = None, quill_edge: bool = False) -> None:
    """Crow wing of a few broad, shingled flight feathers. Arm (secondaries,
    roughly perpendicular to the arm, overlapping into a closed surface) and
    hand (primaries pivoting about the wrist, progressively swept, the outer
    ones separating into fingers). Each feather lies on top of its more
    distal neighbour, one stacking step higher, so the overlaps read as
    shingle lines. One solid, smooth leading panel (the front ``panel``
    fraction of the chord inboard, tapering to a point along the outer
    primaries' leading edge at the tip) encloses the roots, so the feathers
    grow out from under it; with a wrist it splits into overlapping arm and
    hand pieces. ``panel_end`` is ignored (kept for old callers). ``quill_edge`` moves
    the dark shaft toward each blade's leading edge. Tips on the planform."""
    S = wing.span
    part = f"wing{p}"

    def chord(y):
        return np.asarray(wing.chord_at(np.asarray(y, float)), float)

    c_root = float(chord(0.0))

    def le_x(y):
        u = np.asarray(y, float) / S
        return 0.28 * chord(y) + c_root * (0.10 * np.exp(-((u - 0.42) / 0.20) ** 2)
                                           - 0.22 * smoothstep(0.45, 1.0, u))

    def z_of(y):
        u = np.clip(np.asarray(y, float) / S, 0, 1)
        return arch * S * 4 * u * (1 - u)

    y_te = np.linspace(0.02 * S, (1 - tip_round) * S, 120)
    te = np.stack([le_x(y_te) - chord(y_te), y_te], 1)
    phi = np.linspace(0, math.pi / 2, 40)[1:]
    x_end, x_tip = te[-1, 0], float(le_x(S)) - 0.30 * float(chord(S))
    arc = np.stack([x_end + (x_tip - x_end) * (1 - np.cos(phi)),
                    (1 - tip_round) * S + tip_round * S * np.sin(phi)], 1)
    outline = np.vstack([te, arc])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))]

    def on_outline(d):
        return np.array([np.interp(d, dist, outline[:, 0]), np.interp(d, dist, outline[:, 1])])

    folds = wing.wrist is not None
    y_w = (wing.wrist if folds else 0.50) * S       # wrist
    hand_part = f"hand{p}" if folds else part      # the hand swings about the wrist
    if folds:
        kit.wrists[p] = y_w
    n = int(np.clip(round(feathers), 4, 16))
    n_arm = max(2, int(round(0.45 * n)))
    n_hand = n - n_arm
    d0 = float(np.interp(0.03 * S, te[:, 1], dist[:len(te)]))
    d_w = float(np.interp(y_w, te[:, 1], dist[:len(te)]))
    s_arm = (d_w - d0) / n_arm
    s_hand = (dist[-1] - d_w) / n_hand
    fingers = min(4, n_hand)
    eps = 0.0045 * c_root                          # stacking step: just clear of z-fighting
    thick = 0.003 * c_root
    plain, shade, tinted, _ = _blade_ramps(kit)
    shaft_ramp = _shaft_ramp(kit, kit.rgb("wing"))
    if accent_edge is not None:                    # older keyword
        accent = "stripe" if accent_edge else "feather"
    accent_edge = accent == "stripe"
    accent = {"stripe": {n_arm - 1, n_arm}, "feather": {n_arm}}.get(accent, set())
    hand_root_end = 0.80 * S
    outlines = []

    def panel_frac(y):              # chord fraction under the leading panel
        u = np.clip(np.asarray(y, float), 0, None) / S
        return np.interp(u, [0.0, y_w / S, hand_root_end / S], [panel, 0.55 * panel, 0.40 * panel])

    def cover(y):                   # feather length hidden under the panel
        return float((panel_frac(y) - 0.03) * chord(y))
    for k in range(n):
        if k < n_arm:                               # secondaries
            group = "arm"
            tip = on_outline(d0 + (k + 0.5) * s_arm)
            y0 = float(np.clip(0.96 * tip[1], 0.03 * S, y_w))
            w = 1.75 * width * s_arm
            notch = 0.0
        else:                                       # primaries, pivoting at the wrist
            group = "hand"
            j = k - n_arm
            g = ((j + 0.75) / n_hand) ** 0.75         # tips crowd onto the rounded tip
            tip = on_outline(d_w + (dist[-1] - d_w) * g)
            y0 = y_w + (hand_root_end - y_w) * (j / max(n_hand - 1, 1)) ** 1.2
            f = j / max(n_hand - 1, 1)
            w = width * s_hand * (1.6 - 0.7 * f)
            notch = 0.5 * smoothstep(n_hand - fingers - 0.5, n_hand - 0.5, j + 0.5)
        z = z_of(np.array([0.5 * (y0 + tip[1])]))[0] + (n - 1 - k) * eps
        # The quill starts under the leading-edge arm: feathers grow from it.
        root = np.array([float(le_x(y0)) - 0.005 * float(chord(y0)), y0, z])
        tipv = np.array([tip[0], tip[1], z])
        ramp = (tinted if k in accent and not accent_edge else (shade if k % 2 else plain))
        where = part if group == "arm" else hand_part
        vanes, shafts = kit.mesh(where, "blade"), kit.mesh(where, "shell")
        outlines.append((where, _vane(vanes, root, tipv, w, ramp, notch=notch, thickness=thick,
              point=0.25 if group == "arm" else 0.45, shaft=shafts, shaft_ramp=shaft_ramp,
              quill=0.45, shaft_offset=0.38 if quill_edge else 0.0,
              shaft_from=0.7 * cover(y0) / float(np.linalg.norm(tipv - root)),
              edge=kit.mesh(where, "shell") if accent_edge and k in accent else None,
              edge_ramp=tinted)))
        kit.feathers.append(dict(part=where, group=group, index=k, root=root, tip=tipv, z=z))

    # The leading panel: one slim, solid shell along the whole leading
    # edge, root to tip, with a rounded nose: ~20 % of the chord at the root,
    # ~11 % at the wrist, then a fine line along the leading edge of the
    # outer primaries to the tip, always ahead of every feather edge. It
    # wraps the feather roots (above and below them) and the quills run on
    # under it, so the feathers visibly grow out from beneath it.
    pts = np.vstack([o for _, o in outlines])
    hand_pts = np.vstack([o for w_, o in outlines[n_arm:]])
    y_end = float(pts[:, 1].max()) - 0.004 * S
    y = np.r_[np.linspace(-0.04 * S, hand_root_end, 40),
              np.linspace(hand_root_end, y_end, 26)[1:]]
    yy = np.clip(y, 0, None)
    c = chord(yy)
    base_le = le_x(yy) + 0.02 * c
    need = base_le.copy()                       # the edge must lie ahead of these
    for q, yq in enumerate(yy):
        hs = np.abs(hand_pts[:, 1] - yq) < 0.03 * S
        if hs.any() and yq > y_w:
            need[q] = max(need[q], float(hand_pts[hs, 0].max()) + 0.010 * c_root)

    def smooth(v, sigma):
        g = np.exp(-0.5 * ((yy[:, None] - yy[None]) / sigma) ** 2)
        return (g @ v) / g.sum(1)

    def running_max(v, half):
        return np.array([v[np.abs(yy - q) <= half].max() for q in yy])

    # A clean, gently curving edge line: smooth a running maximum, then make
    # sure no point falls behind what it must cover.
    le = np.maximum(smooth(running_max(need, 0.05 * S), 0.035 * S), need)
    le = np.maximum(smooth(le, 0.015 * S), need)
    u = yy / S
    frac = np.interp(u, [0.0, y_w / S, hand_root_end / S], [panel, 0.55 * panel, 0.40 * panel])
    t_tip = np.clip((y - hand_root_end - 0.03 * S) / (y_end - hand_root_end - 0.03 * S), 0, 1)
    taper = np.sqrt(np.clip(1 - t_tip ** 2, 0, 1))
    width_p = np.maximum(frac * c * taper, 0.004 * c_root)
    # ... and reaching back over every quill root (the panel's rear edge
    # runs just behind the line of roots).
    roots = np.array([f["root"][:2] for f in kit.feathers if f["part"] in (part, hand_part)
                      and f["group"] in ("arm", "hand")])
    o = np.argsort(roots[:, 1])
    root_line = np.interp(yy, roots[o, 1], roots[o, 0]) - 0.012 * c_root
    root_line = np.where(yy <= roots[:, 1].max() + 0.02 * S, root_line, np.inf)
    width_p = np.maximum(width_p, smooth(np.where(np.isfinite(root_line), le - root_line, 0),
                                         0.02 * S))
    width_p = np.maximum(width_p, np.where(np.isfinite(root_line), le - root_line, 0))
    te = le - width_p
    # Height: only the feathers under the panel's own footprint count.
    z_hi = np.zeros(len(y))
    z_lo = np.zeros(len(y))
    for q, yq in enumerate(yy):
        sel = (np.abs(pts[:, 1] - yq) < 0.025 * S) & (pts[:, 0] > te[q] - 0.01 * c_root)
        if sel.any():
            z_hi[q], z_lo[q] = pts[sel, 2].max(), pts[sel, 2].min()
        else:
            z_hi[q], z_lo[q] = (z_hi[q - 1], z_lo[q - 1]) if q else (0.0, 0.0)
    z_hi, z_lo = smooth(running_max(z_hi, 0.03 * S), 0.02 * S), -smooth(running_max(-z_lo, 0.03 * S), 0.02 * S)
    top_s = z_hi + 0.5 * thick + 0.0030 * c_root
    bot_s = z_lo - 0.5 * thick - 0.0030 * c_root
    z_top = 0.5 * (top_s + bot_s)
    th = np.maximum(top_s - bot_s, 0.09 * width_p)
    th = th * np.maximum(taper, 0.35)                                     # fine at the tip
    shell = kit.ramp(kit.rgb("body"), _mix(kit.rgb("body"), kit.rgb("belly"), 0.5),
                     kit.rgb("belly", 0.86))
    _panel_split(kit, part, hand_part if folds else None, y, le, te, th, z_top, y_w, S, shell,
                 top=(0.0, 0.75), bottom=(0.6, 1.0))
    # Shoulder fairing: a smooth body-coloured blister centred on the hinge
    # axis (stays seated while the wing flaps), blending panel into body.
    kit.mesh(part, "panel").blob((-0.08 * c_root, 0.0, float(z_top[0])),
                                 (0.34 * c_root, 0.08 * c_root, 0.06 * c_root), ramp=shell, subdiv=3)


def _panel_split(kit: Kit, part: str, hand_part: str | None, y, le, te, th, z, y_w: float,
                 S: float, ramp: float, top=(0.0, 0.75), bottom=(0.6, 1.0),
                 finish: str = "panel") -> None:
    """A leading panel (``wing_surface`` stations ``y``), split at the wrist
    when the hand folds. The hand swings about the wrist point (x = 0,
    y = ``y_w``), so the joint is a disc around it: inside the disc both
    pieces are present (the hand piece slightly slimmer, hidden inside the
    arm piece), outside it each piece keeps its side. Any fold keeps the
    joint closed and the unfolded panel reads as one continuous surface."""
    y, le, te, th, z = (np.asarray(v, float) for v in (y, le, te, th, z))

    def piece(where, y0, y1, clip, scale):
        ys = np.unique(np.r_[y[(y > y0) & (y < y1)], np.linspace(y0, y1, 9)])
        f = lambda q: np.interp(ys, y, q)
        le_, te_, th_, z_ = f(le), f(te), f(th), f(z)
        if clip is not None:
            lim = np.sqrt(np.clip(R * R - (ys - y_w) ** 2, 0, None))
            inside = clip(ys)
            new_le = np.where(inside, np.minimum(le_, lim), le_)
            new_te = np.where(inside, np.maximum(te_, -lim), te_)
            keep = new_le - new_te > 1e-4
            ratio = (new_le - new_te) / np.maximum(le_ - te_, 1e-9)
            ys, le_, te_, z_ = ys[keep], new_le[keep], new_te[keep], z_[keep]
            th_ = (th_ * np.sqrt(np.clip(ratio, 0, 1)))[keep]
        sc = scale(ys)
        mid, half = 0.5 * (le_ + te_), 0.5 * (le_ - te_) * sc
        kit.mesh(where, finish).wing_surface(ys, mid + half, mid - half, th_ * sc, 0.0, ramp,
                                             z=z_, top=top, bottom=bottom, n=12)

    if hand_part is None:
        piece(part, y[0], y[-1], None, np.ones_like)
        return
    R = 1.03 * float(max(abs(np.interp(y_w, y, le)), abs(np.interp(y_w, y, te))))
    piece(part, y[0], min(y_w + R, y[-1]), lambda q: q > y_w, np.ones_like)
    # The hand piece is a little slimmer where the arm piece encloses it,
    # back to full size where the arm piece ends (disc edge).
    piece(hand_part, max(y_w - R, y[0]), y[-1], lambda q: q < y_w,
          lambda q: 0.95 + 0.05 * smoothstep(y_w + 0.6 * R, y_w + R, q))


def _shingle_tail(kit: Kit, base, length: float, count: int = 6, spread_deg: float = 22.0,
                  streamer_deg: float = 10.0, streamer_swing_deg: float = 14.0,
                  width: float = 1.0, accent: str = "stripe", fork: float = 0.0) -> None:
    """A wedge-to-fan tail of ``count`` broad shingled feathers: the central
    pair on top, each outer feather one stacking step lower. ``fork`` > 0
    makes a swallow fork: two long outer streamers (``streamer_deg`` off the
    axis, nearly parallel at rest, swinging out by ``streamer_swing_deg``
    per unit of fan) over short broad inner blades. With a
    fanning tail (``tail.fan_min`` < ``fan_max``) every feather is its own
    part ``tail{k}``, which the simulation spreads with ``tail_fan``."""
    plain, shade, tinted, _ = _blade_ramps(kit)
    shaft_ramp = _shaft_ramp(kit, kit.rgb("wing"))
    half = (count - 1) / 2
    spacing = 2 * length * math.sin(math.radians(spread_deg)) / max(count - 1, 1)
    for k in range(count):
        f = (k - half) / max(half, 1)
        outer = abs(f) > 0.99
        a = math.radians(spread_deg) * f
        swing = a
        if fork > 0 and outer:      # streamers: nearly parallel at rest, swing wide when fanned
            a = math.copysign(math.radians(streamer_deg), f)
            swing = math.copysign(math.radians(streamer_swing_deg), f)
        d = np.array([-math.cos(a), math.sin(a), -0.04])
        if fork > 0:                # swallow fork: two long streamers, short broad inner blades
            lk = length if outer else length * (0.34 + 0.16 * abs(f)) * min(1.0, 1.4 / (1 + fork))
        else:
            lk = length * (1 - 0.12 * f * f)
        root = np.asarray(base, float) + [0, 0.25 * spacing * f, -0.012 * length * abs(f) * half]
        ramp = tinted if outer and accent == "feather" else (shade if k % 2 else plain)
        part = f"tail{k}" if kit.spec.tail.fans else "body"
        if part != "body":
            kit.tail_roots[k] = (root, swing)
        _vane(kit.mesh(part, "blade"), root, root + d * lk,
              1.7 * width * spacing * (0.8 if outer and fork > 0 else 1.0), ramp,
              thickness=0.003 * length, point=(0.95 if outer else 0.55) if fork > 0 else 0.2,
              shaft=kit.mesh(part, "shell"), shaft_ramp=shaft_ramp,
              edge=kit.mesh(part, "shell") if outer and accent == "stripe" else None,
              edge_ramp=tinted)
        kit.feathers.append(dict(part=part, group="tail", index=k, root=root,
                                 tip=root + d * lk, z=root[2]))


def _blade_ramps(kit: Kit):
    """Ramps for lamellae: plain and alternate shades (darker toward the
    root), the accent blade, and the stiffening ribs."""
    white = kit.rgb("wing")
    plain = kit.ramp(_mix(white, kit.rgb("belly"), 0.6), white, white)
    shade = kit.ramp(_mix(white, kit.rgb("belly"), 0.8), _mix(white, kit.rgb("belly"), 0.35), white)
    acc = kit.rgb("accent")
    tinted = kit.ramp(acc * 0.8, acc, _mix(acc, white, 0.25))
    rib = kit.ramp(_mix(kit.rgb("belly"), acc, 0.25) * 0.8, kit.rgb("belly") * 0.9)
    return plain, shade, tinted, rib


def _blade_fan(kit: Kit, m: MeshBuilder, base, length: float, width: float, count: int,
               spread_deg: float, accent: tuple, droop: float = -0.03) -> None:
    """A tail of ``count`` blades fanned ``spread_deg`` either side of aft."""
    plain, shade, tinted, rib = _blade_ramps(kit)
    for k in range(count):
        f = (k - (count - 1) / 2) / max((count - 1) / 2, 1)
        a = math.radians(spread_deg) * f
        d = np.array([-math.cos(a), math.sin(a), droop])
        lk = length * (1 - 0.10 * f * f)
        root = np.asarray(base, float) + [0, 0, -0.002 * length * abs(f)]
        _blade(m, root, root + d * lk, width, tinted if k in accent else (shade if k % 2 else plain),
               n=8, thickness=0.004 * width, rib=kit.mesh("body", "shell"), rib_ramp=rib)


def _bionic_bird_body(kit: Kit) -> None:
    """Minimalist robot crow: one continuous glossy shell from the tail to a
    short, slightly pointed nose cone (the silhouette only suggests the
    stout bill; no eyes, no separate beak), and a shingled blade tail.
    Reference: a 0.45 m crow."""
    spec = kit.spec
    L = spec.body.length
    s = L / 0.45
    g = s * kit.prop("girth") * float(np.clip((spec.body.radius / L) / (0.04 / 0.45), 0.7, 1.4))
    hd, bk, tl = s * kit.prop("head"), s * kit.prop("beak"), s * kit.prop("tail")
    shell = kit.ramp(kit.rgb("body", 0.97), kit.rgb("body"), kit.rgb("body"),
                     kit.rgb("belly"), kit.rgb("belly", 0.92))
    m = kit.mesh("body", "shell")
    n = 0.058 * bk                  # nose length beyond the crown
    stations = [(-0.150 * s, 0.010 * s, 0.008 * g, 0.006 * g), (-0.112 * s, 0.006 * s, 0.028 * g, 0.024 * g),
                (-0.050 * s, 0.000, 0.047 * g, 0.045 * g), (0.010 * s, 0.000, 0.053 * g, 0.051 * g),
                (0.070 * s, 0.006 * s, 0.047 * g, 0.046 * g), (0.112 * s, 0.015 * s, 0.037 * hd, 0.037 * hd),
                (0.145 * s, 0.021 * s, 0.033 * hd, 0.032 * hd), (0.170 * s, 0.022 * s, 0.026 * hd, 0.024 * hd),
                (0.170 * s + 0.30 * n, 0.0205 * s, 0.0195 * hd, 0.0175 * hd),
                (0.170 * s + 0.60 * n, 0.0185 * s, 0.0115 * hd, 0.0100 * hd),
                (0.170 * s + 0.88 * n, 0.0165 * s, 0.0045 * hd, 0.0040 * hd),
                (0.170 * s + n, 0.016 * s, 0.0012 * hd, 0.0012 * hd)]
    loft(m, stations, shell, sides=32, n=130)
    _shingle_tail(kit, (-0.105 * s, 0.0, 0.012 * s), 0.19 * tl,
                  count=int(np.clip(round(kit.prop("tail_feathers", 6)), 3, 12)),
                  accent=kit.spec.visual.accent or "stripe")


def _bionic_swift_body(kit: Kit) -> None:
    """Robot swift / swallow: a short shell, plump at the chest and tapering
    to the tail, with the crow's minimal pointed head (no face detail), and
    a deeply forked tail: two long outer streamers and short broad inner
    blades, spreading with ``tail_fan``. Reference: a 0.16 m swift."""
    spec = kit.spec
    L = spec.body.length
    s = L / 0.16
    g = s * kit.prop("girth") * float(np.clip((spec.body.radius / L) / (0.014 / 0.16), 0.7, 1.4))
    hd, tl = s * kit.prop("head"), s * kit.prop("tail")
    shell = kit.ramp(kit.rgb("body", 0.97), kit.rgb("body"), kit.rgb("body"),
                     kit.rgb("belly"), kit.rgb("belly", 0.9))
    loft(kit.mesh("body", "shell"),
         [(-0.058 * s, 0.003 * s, 0.0025 * g, 0.0022 * g), (-0.044 * s, 0.002 * s, 0.0070 * g, 0.0064 * g),
          (-0.022 * s, 0.000, 0.0125 * g, 0.0120 * g), (0.004 * s, -0.001 * s, 0.0168 * g, 0.0165 * g),
          (0.024 * s, 0.000, 0.0165 * g, 0.0160 * g), (0.040 * s, 0.002 * s, 0.0135 * hd, 0.0128 * hd),
          (0.052 * s, 0.003 * s, 0.0100 * hd, 0.0092 * hd), (0.060 * s, 0.003 * s, 0.0068 * hd, 0.0060 * hd),
          (0.066 * s, 0.0028 * s, 0.0036 * hd, 0.0031 * hd), (0.0705 * s, 0.0025 * s, 0.0012 * hd, 0.0011 * hd),
          (0.0720 * s, 0.0024 * s, 0.0003 * hd, 0.0003 * hd)],
         shell, sides=28, n=100)
    _shingle_tail(kit, (-0.046 * s, 0.0, 0.003 * s), 0.105 * tl,
                  count=int(np.clip(round(kit.prop("tail_feathers", 6)), 3, 12)), spread_deg=11,
                  width=1.5, accent=kit.spec.visual.accent or "stripe", fork=1.0)


def _swift_wing(kit: Kit, wing, p: int, ribs: int = 7) -> None:
    """Scythe-shaped swift wing: a short, slightly forward-swept arm, a
    sharp wrist, and a long hand curving back to a fine pointed tip. The
    drawn planform has the model's span and area (the chord is
    redistributed along the span: broad at the arm, tapering over the hand
    to the point); the hand is a separate part that the simulation swings
    about the wrist by the fold. A slim solid leading panel, then a
    translucent skin over dark ribs: two across the arm, the rest fanning
    out from the wrist over the hand. Muted accent: a thin stripe at the
    wrist along the panel's rear edge."""
    S = wing.span
    part = f"wing{p}"
    folds = wing.wrist is not None
    u_w = wing.wrist if folds else 0.35
    y_w = u_w * S
    hand_part = f"hand{p}" if folds else part
    if folds:
        kit.wrists[p] = y_w
    area = float(wing.area)

    def shape(u):                   # un-normalised chord: broad arm, pointed hand
        u = np.clip(np.asarray(u, float), 0, 1)
        v = np.clip((u - u_w) / (1 - u_w), 0, 1)
        arm = 1.0 - 0.10 * u / u_w
        hand = 0.90 * np.clip(1 - v ** 1.5, 0, 1) ** 0.75
        return np.where(u <= u_w, arm, hand)

    uu = np.linspace(0, 1, 401)
    su = shape(uu)
    k_c = area / (S * float(np.sum(0.5 * (su[1:] + su[:-1]) * np.diff(uu))))

    def chord(y):
        return k_c * shape(np.asarray(y, float) / S)

    c_root = float(chord(0.0))
    c_w = float(chord(y_w))

    def le_x(y):
        u = np.clip(np.asarray(y, float) / S, 0, 1)
        v = np.clip((u - u_w) / (1 - u_w), 0, 1)
        fwd = 0.45 * c_root * smoothstep(0.0, u_w, u)          # arm sweeps slightly forward
        back = (1 - u_w) * S * (0.35 * v + 0.55 * v ** 2.2)    # hand sweeps, then curves back
        return 0.30 * c_root + fwd - back

    frac = 0.24
    th_skin = 0.012 * c_root
    shell = kit.ramp(kit.rgb("body"), _mix(kit.rgb("body"), kit.rgb("belly"), 0.5),
                     kit.rgb("belly", 0.88))
    skin = kit.ramp(_mix(kit.rgb("wing"), kit.rgb("belly"), 0.5), kit.rgb("wing"), kit.rgb("wing"))
    rib = _shaft_ramp(kit, kit.rgb("wing"))
    acc = kit.rgb("accent")
    tinted = kit.ramp(acc * 0.85, acc)
    y = np.r_[np.linspace(-0.03 * S, y_w, 20), np.linspace(y_w, 0.997 * S, 50)[1:]]
    yy = np.clip(y, 0, None)
    c, le = chord(yy), le_x(yy)
    w_p = np.maximum(frac * c, 0.006 * c_root)
    _panel_split(kit, part, hand_part if folds else None, y, le, le - w_p,
                 np.maximum(0.12 * w_p, 0.012 * c_root) * np.clip(c / c_w, 0.25, 1),
                 np.zeros_like(y), y_w, S, shell, top=(0.0, 0.55), bottom=(0.5, 1.0))
    lap = 0.006 * S                 # arm and hand skins overlap a little: no crack
    for (y0, y1, where) in ((-0.03 * S, y_w + lap, part), (y_w - lap, 0.997 * S, hand_part)):
        ys = np.linspace(y0, y1, max(int(60 * (y1 - y0) / S), 6))
        yc = np.clip(ys, 0, None)
        cs, ls = chord(yc), le_x(yc)
        kit.mesh(where, "blade").wing_surface(ys, ls - 0.7 * frac * cs, ls - np.maximum(cs, 0.9 * frac * cs + 1e-4),
                                              th_skin * np.ones_like(ys), 0.0, skin, n=6)
    # Ribs: two straight across the arm; over the hand they fan out from
    # just behind the wrist to points spread along the hand's trailing edge.
    z_r = 0.5 * th_skin + 0.0015 * c_root
    for u0 in (0.12 * u_w + 0.02, 0.60 * u_w):
        y0 = u0 * S
        c0 = float(chord(y0))
        t = np.linspace(0, 1, 6)
        x = float(le_x(y0)) - frac * c0 * 0.8 - t * c0 * (1 - 0.8 * frac) * 0.94
        kit.mesh(part, "shell").tube(np.stack([x, np.full_like(t, y0), np.full_like(t, z_r)], 1),
                                     0.016 * c_root * (1 - 0.5 * t), rib, sides=6)
    hub = np.array([float(le_x(y_w)) - frac * c_w * 0.9, y_w + 0.02 * S])
    n_h = int(np.clip(round(ribs) - 2, 2, 10))
    for j in range(n_h):
        v = 0.12 + 0.80 * (j / max(n_h - 1, 1)) ** 0.9
        ye = (u_w + v * (1 - u_w)) * S
        end = np.array([float(le_x(ye)) - 0.95 * float(chord(ye)), ye])
        t = np.linspace(0, 1, 10)[:, None]
        ys0 = hub[1] + 0.25 * v * (ye - hub[1])
        start = np.array([float(le_x(ys0)) - frac * float(chord(ys0)) * 0.9, ys0])
        path = start + t * (end - start)
        under = le_x(path[:, 1]) - 0.85 * frac * chord(path[:, 1])   # stay inside the skin
        te_p = le_x(path[:, 1]) - 0.93 * chord(path[:, 1])
        path[:, 0] = np.clip(path[:, 0], te_p, under)
        kit.mesh(hand_part, "shell").tube(np.c_[path, np.full(len(t), z_r)],
                                          0.015 * c_root * (1 - 0.6 * t[:, 0]), rib, sides=6)
    # Accent: a thin stripe along the panel's rear edge at the wrist.
    ys = np.linspace(0.55 * y_w, 0.97 * y_w, 12)
    cs = chord(ys)
    path = np.stack([le_x(ys) - frac * cs - 0.05 * cs, ys, np.zeros_like(ys)], 1)
    for lift in (1, -1):
        kit.mesh(part, "shell").ribbon(path + [0, 0, lift * (0.5 * th_skin + 0.0006 * c_root)],
                                       0.06 * cs, [0, 0, 1], tinted, thickness=0.001 * c_root)
    # Shoulder fairing.
    kit.mesh(part, "panel").blob((0.05 * c_root, 0.0, 0.0), (0.35 * c_root, 0.08 * c_root,
                                                            0.07 * c_root), ramp=shell, subdiv=3)


def _bionic_hummingbird_body(kit: Kit) -> None:
    """Small glossy shell, held nose-up as in hover: iridescent back panel,
    pale belly, a long slender bill continuing the shell (no eyes or other
    face detail), short blade tail."""
    spec = kit.spec
    s = spec.body.length / 0.08
    g = s * kit.prop("girth")
    hd, bk, tl = s * kit.prop("head"), s * kit.prop("beak"), s * kit.prop("tail")
    R = rot_y(math.radians(kit.prop("posture_deg", 32.0)))
    root_z = spec.wings[0].root[2]
    off = np.array([0.0, 0.0, min(max(root_z - 0.016 * g, 0.0), 0.5 * spec.body.radius)])
    acc = kit.rgb("accent")
    shell = kit.ramp(_mix(acc, (0.6, 1.0, 0.9), 0.25), acc, _mix(acc, kit.rgb("body"), 0.6),
                     kit.rgb("body"), kit.rgb("belly"))
    m = kit.mesh("body", "shell")
    loft(m, [(-0.040 * s, 0.002 * s, 0.003 * g, 0.003 * g), (-0.026 * s, 0.002 * s, 0.009 * g, 0.009 * g),
             (-0.008 * s, 0.003 * s, 0.0128 * g, 0.0132 * g), (0.012 * s, 0.004 * s, 0.0118 * g, 0.0122 * g),
             (0.028 * s, 0.006 * s, 0.0098 * hd, 0.0098 * hd), (0.040 * s, 0.007 * s, 0.0100 * hd, 0.0096 * hd),
             (0.048 * s, 0.007 * s, 0.0058 * hd, 0.0054 * hd), (0.052 * s, 0.0063 * s, 0.0016 * hd, 0.0016 * hd)],
         shell, sides=24)
    t = np.linspace(0, 1, 10)
    Lb = 0.030 * bk
    path = np.stack([0.047 * s + (Lb + 0.002 * s) * t, np.zeros_like(t),
                     0.006 * s - Lb * 0.10 * t**2], 1)
    bill = _mix(_mix(acc, kit.rgb("body"), 0.55), (0, 0, 0), 0.2)
    kit.mesh("body", "shell").tube(path, (0.0019 - 0.0015 * t ** 0.8) * hd,
                                    kit.ramp(bill, bill * 0.92), sides=10)
    _blade_fan(kit, kit.mesh("body", "blade"), (-0.032 * s, 0.0, 0.002 * s), 0.030 * tl,
               0.011 * tl, 5, 24, accent=(2,), droop=-0.15)
    for (part, _), mesh in kit.parts.items():
        if part == "body":
            mesh.transform(R, off)


def _bionic_dragonfly_body(kit: Kit) -> None:
    """Glossy thorax shell, a sleek head of two low smooth domes in the shell colour
    (no contrasting eyes), and a slender carbon-rod abdomen with ten bright
    joint rings."""
    spec = kit.spec
    s = spec.body.length / 0.28
    g = s * kit.prop("girth")
    hd, tl = s * kit.prop("head"), s * kit.prop("tail")
    R = rot_y(math.radians(kit.prop("posture_deg", 0.0)))
    shell_c = kit.rgb("beak")
    shell = kit.ramp(_mix(shell_c, (1, 1, 1), 0.3), shell_c, _mix(shell_c, kit.rgb("accent"), 0.25),
                     kit.rgb("belly"))
    m = kit.mesh("body", "shell")
    loft(m, [(-0.036 * s, 0.000, 0.005 * g, 0.005 * g), (-0.024 * s, 0.002 * s, 0.012 * g, 0.014 * g),
             (-0.004 * s, 0.004 * s, 0.015 * g, 0.017 * g), (0.016 * s, 0.005 * s, 0.013 * g, 0.015 * g),
             (0.034 * s, 0.004 * s, 0.009 * g, 0.010 * g)], shell, sides=20)
    m.blob((0.040 * s, 0, 0.001 * s), (0.008 * hd, 0.010 * hd, 0.008 * hd), ramp=shell, subdiv=3)
    for side in (1, -1):
        m.blob((0.042 * s, 0.0050 * side * hd, 0.0012 * hd), (0.0078 * hd, 0.0062 * hd, 0.0046 * hd),
               ramp=shell, subdiv=3)
    carbon = kit.ramp(kit.rgb("body", 1.6), kit.rgb("body"), kit.rgb("body", 0.7))
    K = 80
    u = np.linspace(0, 1, K)
    length = 0.190 * tl
    path = np.stack([-0.030 * s - length * u, np.zeros_like(u), -0.002 * s - 0.012 * s * u**2], 1)
    kit.mesh("body", "matte").tube(path, 0.0042 * g * (1 - 0.35 * u), carbon, sides=12, around=True)
    rings = kit.ramp(kit.rgb("belly", 1.2), kit.rgb("belly"))
    for k in range(1, 11):
        i = int(k / 10.5 * (K - 1))
        q = path[i]
        d = _unit(path[min(i + 1, K - 1)] - path[max(i - 1, 0)])
        kit.mesh("body", "shell").tube(np.array([q - d * 0.0018 * s, q + d * 0.0018 * s]),
                                         0.0055 * g * (1 - 0.35 * u[i]), rings, sides=12)
    kit.mesh("body", "shell").blob(path[-1], np.full(3, 0.0035 * g), ramp=kit.ramp(
        kit.rgb("accent"), kit.rgb("accent", 0.7)), subdiv=2)
    for (part, _), mesh in kit.parts.items():
        if part == "body":
            mesh.transform(R)


# --- hummingbird ------------------------------------------------------------------------

def _hummingbird_body(kit: Kit) -> None:
    """Compact trochilid: green back, pale belly, ruby gorget, long thin
    bill, short fanned tail, held nose-up as in hover. Reference: 8 cm."""
    spec = kit.spec
    s = spec.body.length / 0.08
    g = s * kit.prop("girth")
    hd, bk, tl = s * kit.prop("head"), s * kit.prop("beak"), s * kit.prop("tail")
    R = rot_y(math.radians(kit.prop("posture_deg", 32.0)))
    root_z = spec.wings[0].root[2]
    off = np.array([0.0, 0.0, min(max(root_z - 0.016 * g, 0.0), 0.5 * spec.body.radius)])
    back, belly = kit.rgb("body"), kit.rgb("belly")
    feathers = kit.ramp(_mix(back, (0.6, 0.9, 0.3), 0.15), back, back * 0.85,
                        _mix(back, belly, 0.5), belly)
    m = kit.mesh("body", "satin")
    loft(m, [(-0.040 * s, 0.002 * s, 0.003 * g, 0.003 * g),
             (-0.030 * s, 0.002 * s, 0.008 * g, 0.008 * g),
             (-0.014 * s, 0.002 * s, 0.0125 * g, 0.0130 * g),
             (0.004 * s, 0.003 * s, 0.0128 * g, 0.0132 * g),
             (0.018 * s, 0.004 * s, 0.0100 * g, 0.0102 * g),
             (0.026 * s, 0.005 * s, 0.0080 * g, 0.0080 * g)], feathers, sides=22)
    # Head and throat: green crown, ruby gorget from the chin to the breast.
    accent = kit.rgb("accent")
    gorget = kit.ramp(_mix(back, (0.6, 0.9, 0.3), 0.15), back, back, back * 0.8,
                      _mix(accent, (1, 1, 1), 0.15), accent * 0.7)
    loft(m, [(0.008 * s, 0.002 * s, 0.0092 * g, 0.0106 * g),
             (0.020 * s, 0.004 * s, 0.0102 * hd, 0.0108 * hd),
             (0.030 * s, 0.006 * s, 0.0106 * hd, 0.0104 * hd),
             (0.039 * s, 0.007 * s, 0.0110 * hd, 0.0104 * hd),
             (0.047 * s, 0.007 * s, 0.0082 * hd, 0.0074 * hd),
             (0.052 * s, 0.006 * s, 0.0034 * hd, 0.0034 * hd)], gorget, sides=22)
    head = np.array([0.040 * s, 0.0, 0.007 * s])
    bill = kit.ramp(kit.rgb("beak"), kit.rgb("beak", 1.8))
    t = np.linspace(0, 1, 10)
    Lb = 0.030 * bk
    path = head + np.stack([0.006 * hd + Lb * t, np.zeros_like(t), -Lb * (0.06 * t + 0.10 * t**2)], 1)
    kit.mesh("body", "glossy").tube(path, (0.0019 - 0.0013 * t) * hd, bill, sides=8,
                                     radius2=(0.0016 - 0.0011 * t) * hd)
    for side in (1, -1):
        kit.prim("body", _sphere("eye", 0.0024 * hd, R @ (head + [0.004 * hd, side * 0.0074 * hd,
                                                                 0.0028 * hd]) + off))
    # Short rounded tail.
    tail = kit.ramp(back * 0.7, back * 0.35, (0.05, 0.05, 0.05))
    base = np.array([-0.034 * s, 0.0, 0.002 * s])
    for k in range(5):
        f = (k - 2) / 2
        a = math.radians(22) * f
        d = np.array([-math.cos(a), math.sin(a), -0.15])
        length = 0.028 * tl * (1 - 0.08 * f * f)
        u = np.linspace(0, 1, 6)
        w = 0.0095 * tl * (0.5 + 0.5 * np.sin(np.clip(u, 0, 0.5) * math.pi)) \
            * np.sqrt(np.clip(1 - ((u - 0.75) / 0.25).clip(0) ** 2, 0.05, 1))
        m.ribbon(bezier(base, base + d * 0.5 * length, base + d * length, 6), w, [0, 0, 1], tail,
                 t=u, fold=0.04)
    for (part, _), mesh in kit.parts.items():
        if part == "body":
            mesh.transform(R, off)


# --- dragonfly --------------------------------------------------------------------------

def _dragonfly_body(kit: Kit) -> None:
    """Anisopteran: metallic thorax, long segmented abdomen, big head that is
    mostly two compound eyes, tucked legs. Reference: 0.28 m long."""
    spec = kit.spec
    s = spec.body.length / 0.28
    g = s * kit.prop("girth")
    hd, tl = s * kit.prop("head"), s * kit.prop("tail")
    R = rot_y(math.radians(kit.prop("posture_deg", 0.0)))
    thorax_c = kit.rgb("accent")
    thorax = kit.ramp(_mix(thorax_c, (0.9, 0.9, 0.5), 0.2), thorax_c, thorax_c * 0.6,
                      kit.rgb("belly", 2.0))
    m = kit.mesh("body", "sheen")
    loft(m, [(-0.036 * s, 0.000, 0.006 * g, 0.006 * g), (-0.024 * s, 0.002 * s, 0.012 * g, 0.014 * g),
             (-0.004 * s, 0.004 * s, 0.015 * g, 0.017 * g), (0.016 * s, 0.005 * s, 0.013 * g, 0.015 * g),
             (0.030 * s, 0.005 * s, 0.008 * g, 0.009 * g)], thorax, sides=18)
    # Abdomen: ten segments, each a slight swelling with a dark ring at its joint.
    n_seg = 10
    abd = kit.rgb("body")
    stripes = []
    for k in range(n_seg):
        stripes += [_mix(abd, (1, 1, 1), 0.12), abd, abd * 0.8, kit.rgb("belly")]
    ramp_abd = kit.ramp(*stripes)
    K = 12 * n_seg
    u = np.linspace(0, 1, K)
    length = 0.190 * tl
    x = -0.028 * s - length * u
    path = np.stack([x, np.zeros_like(x), -0.002 * s - 0.016 * s * u**2], 1)
    seg = (u * n_seg) % 1.0
    radius = 0.0066 * g * (1 - 0.5 * u) * (1 + 0.35 * np.exp(-((u - 0.03) / 0.03) ** 2)) \
        * (0.9 + 0.1 * np.sin(np.pi * seg))
    radius[-1] *= 0.5
    m.tube(path, radius, ramp_abd, t=u, sides=14)
    # Claspers at the tip.
    for side in (1, -1):
        p = path[-1]
        m.tube(bezier(p, p + [-0.006 * s, side * 0.002 * s, 0], p + [-0.010 * s, side * 0.003 * s,
                                                                    0.001 * s], 4),
               0.0012 * g, ramp_abd, sides=5, t=np.full(4, 0.99))
    # Head: two large compound eyes meeting on top, face below.
    eyes = kit.ramp(kit.rgb("eye", 0.6), kit.rgb("eye"), _mix(kit.rgb("eye"), (1, 1, 1), 0.35))
    for side in (1, -1):
        kit.mesh("body", "glossy").blob((0.046 * s, 0.0095 * side * hd, 0.0085 * hd),
                                        (0.0125 * hd, 0.0118 * hd, 0.0130 * hd), ramp=eyes,
                                        subdiv=3, shade=(0.0, 1.0))
    m.blob((0.041 * s, 0, 0.000), (0.0085 * hd, 0.0110 * hd, 0.0085 * hd), ramp=thorax,
           shade=(1.0, 0.3))
    legs = kit.ramp((0.03, 0.03, 0.03), (0.10, 0.09, 0.08))
    for side in (1, -1):
        for x0 in (0.016, 0.004, -0.008):
            x0 *= s
            kit.mesh("body", "matte").tube(
                bezier((x0, 0.006 * side * g, -0.010 * g), (x0 + 0.006 * s, 0.012 * side * s, -0.016 * s),
                       (x0 + 0.013 * s, 0.007 * side * s, -0.019 * s), 6), 0.0008 * s, legs, sides=5)
    for (part, _), mesh in kit.parts.items():
        if part == "body":
            mesh.transform(R)


# --- generic (robot ornithopter) -------------------------------------------------------

def _generic_body(kit: Kit) -> None:
    """Fallback: a streamlined fuselage of the model's own length and
    radius, a nose cone, and its tail surfaces as thin aerofoils."""
    spec = kit.spec
    L, r = spec.body.length, spec.body.radius * kit.prop("girth")
    body = kit.ramp(_mix(kit.rgb("body"), (1, 1, 1), 0.3), kit.rgb("body"), kit.rgb("belly"))
    m = kit.mesh("body", "satin")
    loft(m, [(-0.50 * L, 0, 0.25 * r, 0.25 * r), (-0.30 * L, 0, 0.70 * r, 0.70 * r),
             (-0.05 * L, 0, 1.00 * r, 1.00 * r), (0.25 * L, 0, 0.92 * r, 0.95 * r),
             (0.42 * L, 0, 0.62 * r, 0.62 * r), (0.50 * L, 0, 0.10 * r, 0.10 * r)], body, sides=22)
    nose = kit.ramp(kit.rgb("accent", 1.1), kit.rgb("accent", 0.8))
    kit.mesh("body", "glossy").blob((0.44 * L, 0, 0), (0.07 * L, 0.66 * r, 0.66 * r), ramp=nose,
                                     subdiv=3)
    tail = kit.ramp(kit.rgb("accent", 1.1), kit.rgb("accent", 0.75))
    if spec.tail.h_area > 0:
        span = math.sqrt(3 * spec.tail.h_area)
        c = spec.tail.h_area / span
        y = np.linspace(-span / 2, span / 2, 13)
        m.wing_surface(y, -spec.tail.h_arm + c / 2, -spec.tail.h_arm - c / 2, 0.08 * c, 0.0, tail)
    if spec.tail.v_area > 0:
        h = math.sqrt(1.5 * spec.tail.v_area)
        c = spec.tail.v_area / h
        fin = MeshBuilder(kit.palette)
        fin.wing_surface(np.linspace(0, h, 9), -spec.tail.v_arm + c / 2,
                         -spec.tail.v_arm - c / 2 + 0.3 * c * np.linspace(0, 1, 9), 0.08 * c, 0.0, tail)
        fin.transform(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))   # span y -> z
        v, uv, f = fin.arrays()
        m.add(v, f, uv)
    for side in (1, -1):        # camera "eyes"
        kit.prim("body", _sphere("eye", 0.18 * r, (0.36 * L, side * 0.55 * r, 0.35 * r)))


# --- membrane wings (insects, hummingbirds, robots) -------------------------------------

@dataclass
class MembraneLook:
    le_frac: float = 0.35       # share of the chord ahead of the span axis
    tip_round: float = 6.0      # exponent of the rounded tip (larger = squarer)
    tip_point: float = 0.0      # 1 = the tip is at the leading edge (swept, pointed)
    root_pinch: float = 0.0     # span fraction over which the root narrows
    veins: int = 3              # longitudinal veins
    radial: bool = False        # veins fan out from the wrist (feather shafts) instead
    cross_veins: int = 0
    pterostigma: bool = False
    costa: float = 2.4          # leading-edge spar thickness, in vein thicknesses


MEMBRANES = {
    "hummingbird": MembraneLook(le_frac=0.30, tip_round=2.2, tip_point=0.8, root_pinch=0.12,
                                veins=7, radial=True, costa=3.0),
    "dragonfly": MembraneLook(le_frac=0.40, tip_round=4.0, tip_point=0.25, root_pinch=0.16,
                              veins=5, cross_veins=26, pterostigma=True, costa=2.6),
    "generic": MembraneLook(le_frac=0.35, tip_round=6.0, veins=3, cross_veins=0, costa=3.5),
    "bionic_dragonfly": MembraneLook(le_frac=0.40, tip_round=4.0, tip_point=0.25, root_pinch=0.16,
                                     veins=6, cross_veins=34, pterostigma=True, costa=3.4),
}


def wing_outline(wing, look: MembraneLook, stations: int = 28):
    """Span stations r and leading/trailing edge x (wing frame) of the
    model's own planform, with a rounded (optionally swept, pointed) tip
    and an optional narrow root."""
    r = np.linspace(0.0, wing.span, stations)
    c = np.asarray(wing.chord_at(r), dtype=float)
    u = r / wing.span
    shrink = np.sqrt(np.clip(1 - u ** look.tip_round, 0, 1))
    if look.root_pinch > 0:
        shrink = shrink * (0.35 + 0.65 * smoothstep(0, look.root_pinch, u))
    ce = np.maximum(c * shrink, 0.02 * wing.chord)
    le = look.le_frac * (ce + look.tip_point * (c - ce))
    return r, le, le - ce


def _membrane_wing(kit: Kit, wing, look: MembraneLook, skin: MeshBuilder,
                   veins: MeshBuilder) -> None:
    r, le, te = wing_outline(wing, look)
    skin.wing_surface(r, le, te, 0.006 * wing.chord, 0.0, kit.ramp((1, 1, 1)), n=5)
    vein_rgb = (kit.rgb("wing", 0.25) if kit.style not in ("generic", "bionic_dragonfly")
                else np.array([0.12, 0.12, 0.13]))
    vr = kit.ramp(vein_rgb * 0.7, vein_rgb)
    th = 0.004 * wing.chord + 0.00015
    up = [0, 0, 1]
    costa = np.stack([le - 0.02 * (le - te), r, np.zeros_like(r)], 1)[:-1]
    veins.tube(costa, np.linspace(look.costa, 0.8, len(costa)) * th, vr, sides=6,
               radius2=np.linspace(look.costa, 0.8, len(costa)) * th * 0.8)
    if look.radial:
        wrist = np.array([0.5 * le[len(r) // 5], 0.2 * wing.span, 0.0])
        for k in range(look.veins):
            f = (k + 1) / (look.veins + 1)
            i = int(len(r) * (0.35 + 0.62 * (1 - f) ** 0.7)) - 1
            end = np.array([le[i] + (te[i] - le[i]) * (0.25 + 0.75 * f), r[i], 0.0])
            veins.ribbon(bezier(wrist, (wrist + end) / 2, end, 6), 1.1 * th, up, vr)
    else:
        for k in range(look.veins):
            f = (k + 1) / (look.veins + 1)
            x = le + (te - le) * f
            reach = len(r) - 1 - int(len(r) * 0.22 * f)
            veins.ribbon(np.stack([x, r, np.zeros_like(r)], 1)[:reach], 1.2 * th, up, vr)
    for k in range(look.cross_veins):
        i = int((k + 0.5) / look.cross_veins * (len(r) - 3))
        veins.ribbon(np.array([[le[i], r[i], 0], [te[i], r[i] + 0.006 * wing.span, 0]]),
                     0.7 * th, up, vr)
    if look.pterostigma:
        i0, i1 = int(0.80 * (len(r) - 1)), int(0.88 * (len(r) - 1))
        x = le[i0] - 0.06 * (le[i0] - te[i0])
        stig = ((kit.rgb("accent", 0.7), kit.rgb("accent")) if kit.style.startswith("bionic")
                else ((0.10, 0.06, 0.03), (0.22, 0.13, 0.05)))
        veins.ribbon(np.array([[x, r[i0], 0], [x, r[i1], 0]]), 0.16 * (le[i0] - te[i0]), up,
                     kit.ramp(*stig))


# =====================================================================================
# Assembly
# =====================================================================================

BODIES = {"bird": _bird_body, "mecha_bird": lambda kit: _bird_body(kit, mecha=True),
          "bionic_bird": _bionic_bird_body, "bionic_swift": _bionic_swift_body,
          "bionic_hummingbird": _bionic_hummingbird_body,
          "bionic_dragonfly": _bionic_dragonfly_body, "hummingbird": _hummingbird_body,
          "dragonfly": _dragonfly_body, "generic": _generic_body}


@dataclass
class Visuals:
    """MJCF fragments of a model's visual model (all names start with
    ``viz_``): ``assets`` (asset children), ``body`` (geoms of the fuselage
    body), ``wings[i]`` (geoms of mocap body ``wing{i}``, engine order: left,
    right for each pair) and in-memory asset ``files`` (name -> bytes)."""
    assets: str
    body: str
    wings: list[str]
    files: dict = field(default_factory=dict)
    #: Folding hands: ``hands[i]`` = geoms of mocap body ``hand{i}`` (same
    #: order as ``wings``; "" without a wrist joint), in a frame parallel to
    #: the wing frame with its origin at the wrist, ``wrist[i]`` metres out
    #: along the span. ``Simulation.update_visuals`` swings it by the fold.
    hands: list = field(default_factory=list)
    wrist: list = field(default_factory=list)
    #: Fanning tail: ``tail[k]`` = geoms of mocap body ``tail{k}`` (body
    #: frame axes, origin at ``tail_root[k]``), whose spread angle
    #: ``tail_angle[k]`` (rad, about body z) scales with ``tail_fan``.
    tail: list = field(default_factory=list)
    tail_root: list = field(default_factory=list)
    tail_angle: list = field(default_factory=list)


def moving_part_poses(vis: Visuals, pos, R, root, span, chord, hand_span, tail_fan: float):
    """World poses of the moving visual parts: yields (mocap body name,
    position, rotation matrix). ``pos``/``R`` = fuselage pose; ``root``,
    ``span``, ``chord``, ``hand_span`` = (W, 3) wing hinges and unit vectors
    in the body frame (``hand_span`` = span direction of the hand after the
    fold, as ``Simulation.wing_visual_state``); ``tail_fan`` = tail area
    factor. Hands: the wing frame swung about the wrist by the rotation
    taking the arm span to the hand span. Tail feathers: spread angle
    scales with ``tail_fan`` (area of a fan ~ its angle)."""
    pos, R = np.asarray(pos, float), np.asarray(R, float)
    for i, geoms in enumerate(vis.hands):
        if not geoms:
            continue
        s_arm, s_hand = np.asarray(span[i], float), np.asarray(hand_span[i], float)
        basis = np.column_stack((chord[i], s_arm, np.cross(chord[i], s_arm)))
        axis = np.cross(s_arm, s_hand)
        n = float(np.linalg.norm(axis))
        if n > 1e-9:
            basis = _axis_angle(axis / n, math.atan2(n, float(s_arm @ s_hand))) @ basis
        yield f"hand{i}", pos + R @ (np.asarray(root[i], float) + vis.wrist[i] * s_arm), R @ basis
    for k, (r0, angle) in enumerate(zip(vis.tail_root, vis.tail_angle)):
        a = -angle * (tail_fan - 1.0)                   # feather heading: pi - angle
        ca, sa = math.cos(a), math.sin(a)
        yield f"tail{k}", pos + R @ np.asarray(r0, float), R @ np.array([[ca, -sa, 0], [sa, ca, 0],
                                                                         [0, 0, 1.0]])


def _axis_angle(k, a: float) -> np.ndarray:
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def style_of(spec: ModelSpec) -> str:
    style = spec.visual.style
    return style if style in VISUAL_STYLES else "generic"


_CACHE: dict[str, Visuals] = {}


def build(spec: ModelSpec) -> Visuals:
    """The visual model of ``spec`` (cached per geometry + visual block)."""
    key = repr((spec.name, spec.body, spec.wings, spec.tail, spec.visual))
    if key not in _CACHE:
        if len(_CACHE) > 32:
            _CACHE.clear()
        _CACHE[key] = _build(spec)
    return _CACHE[key]


def _build(spec: ModelSpec) -> Visuals:
    style = style_of(spec)
    kit = Kit(spec, style)
    vis = spec.visual
    files: dict[str, bytes] = {}
    assets: list[str] = []
    body_xml: list[str] = []
    wing_xml: list[list[str]] = [[] for _ in range(2 * len(spec.wings))]
    hand_xml: list[list[str]] = [[] for _ in range(2 * len(spec.wings))]

    if vis.body_mesh is None:
        BODIES[style](kit)
    if vis.wing_mesh is None:
        for p, wing in enumerate(spec.wings):
            if style in ("bird", "mecha_bird"):
                _bird_wing(kit, wing, p, mecha=style == "mecha_bird")
            elif style == "bionic_bird":
                _shingle_wing(kit, wing, p, feathers=kit.prop("feathers", 8),
                              width=kit.prop("feather_width", 1.0),
                              accent=vis.accent or "stripe")
            elif style == "bionic_swift":
                _swift_wing(kit, wing, p, ribs=kit.prop("feathers", 7))
            elif style == "bionic_hummingbird":
                _lamella_wing(kit, wing, p, blades=9, arm_end=0.55, accent=(1,), fingers=0,
                              arch=0.02, tip_round=0.25)
            else:
                _membrane_wing(kit, wing, MEMBRANES[style], kit.mesh(f"wing{p}", "membrane"),
                               kit.mesh(f"wing{p}", "glossy"))

    # Materials: palette-textured finishes, eyes, the translucent membrane.
    files[f"{PREFIX}palette.png"] = png_bytes(kit.palette.image() if kit.palette.ramps
                                              else np.ones((8, 8, 3)))
    assets.append(f'<texture name="{PREFIX}palette" type="2d" file="{PREFIX}palette.png"/>')
    for name, fin in FINISHES.items():
        assets.append(f'<material name="{PREFIX}{name}" texture="{PREFIX}palette" '
                      f'specular="{fin["specular"]}" shininess="{fin["shininess"]}" '
                      f'emission="{fin.get("emission", 0)}"/>')
    assets.append(f'<material name="{PREFIX}eye" rgba="{_f(kit.rgba("eye"))}" specular="1" '
                  f'shininess="1"/>')
    assets.append(f'<material name="{PREFIX}glint" rgba="0.9 0.9 0.9 1" emission="0.6" '
                  f'specular="0"/>')
    assets.append(f'<material name="{PREFIX}glow" rgba="{_f(kit.rgba("eye"))}" emission="1" '
                  f'specular="0"/>')
    assets.append(f'<material name="{PREFIX}socket" rgba="0.02 0.02 0.025 1" specular="0.3" '
                  f'shininess="0.5"/>')
    wing_rgba = kit.rgba("wing")
    assets.append(f'<material name="{PREFIX}blade" texture="{PREFIX}palette" '
                  f'rgba="1 1 1 {wing_rgba[3]:.3g}" specular="0.08" shininess="0.1" emission="0.10"/>')
    assets.append(f'<material name="{PREFIX}membrane" rgba="{_f(wing_rgba)}" specular="0.6" '
                  f'shininess="0.9"/>')

    def mesh_geom(name: str, mesh: MeshBuilder, material: str) -> str:
        files[f"{name}.msh"] = mesh.msh()
        assets.append(f'<mesh name="{name}" file="{name}.msh" inertia="shell" maxhullvert="4"/>')
        return (f'<geom type="mesh" mesh="{name}" material="{PREFIX}{material}" contype="0" '
                f'conaffinity="0" group="1"/>')

    for (part, finish), mesh in kit.parts.items():
        if not len(mesh):
            continue
        if part == "body":
            body_xml.append(mesh_geom(f"{PREFIX}body_{finish}", mesh, finish))
        elif part.startswith("tail"):
            continue
        elif part.startswith("hand"):
            p = int(part[4:])
            local = mesh.translated((0.0, -kit.wrists[p], 0.0))
            hand_xml[2 * p].append(mesh_geom(f"{PREFIX}{part}l_{finish}", local, finish))
            hand_xml[2 * p + 1].append(mesh_geom(f"{PREFIX}{part}r_{finish}", local.mirrored_z(),
                                                 finish))
        else:
            p = int(part[4:])
            wing_xml[2 * p].append(mesh_geom(f"{PREFIX}{part}l_{finish}", mesh, finish))
            wing_xml[2 * p + 1].append(mesh_geom(f"{PREFIX}{part}r_{finish}", mesh.mirrored_z(),
                                                 finish))
    body_xml += kit.prims.get("body", [])

    # Mesh files supplied with the model.
    for which, mf in (("body", vis.body_mesh), ("wing", vis.wing_mesh)):
        if mf is None:
            continue
        name = f"{PREFIX}user_{which}"
        files[name + mf.file.suffix.lower()] = mf.file.read_bytes()
        material = f"{PREFIX}user_{which}"
        if mf.texture is not None:
            files[name + ".png"] = mf.texture.read_bytes()
            assets.append(f'<texture name="{name}" type="2d" file="{name}.png"/>')
            assets.append(f'<material name="{material}" texture="{name}" specular="0.3" '
                          f'shininess="0.3"/>')
        else:
            rgba = mf.color if mf.color is not None else (
                kit.rgba("wing") if which == "wing" else np.r_[kit.rgb("body"), 1.0])
            assets.append(f'<material name="{material}" rgba="{_f(rgba)}" specular="0.3" '
                          f'shininess="0.3"/>')
        sc = mf.scale
        variants = [("", (sc, sc, sc))] if which == "body" else [("", (sc, sc, sc)),
                                                                 ("_r", (sc, sc, -sc))]
        for suffix, scale in variants:
            assets.append(f'<mesh name="{name}{suffix}" file="{name}{mf.file.suffix.lower()}" '
                          f'scale="{_f(scale)}" inertia="shell" maxhullvert="4"/>')
        geom = (f'type="mesh" material="{material}" pos="{_f(mf.pos)}" euler="{_f(mf.euler_deg)}" '
                f'contype="0" conaffinity="0" group="1"')
        if which == "body":
            body_xml.append(f'<geom mesh="{name}" {geom}/>')
        else:
            for i in range(len(wing_xml)):
                pos = np.asarray(mf.pos) * ([1, 1, 1] if i % 2 == 0 else [1, 1, -1])
                euler = np.asarray(mf.euler_deg) * ([1, 1, 1] if i % 2 == 0 else [-1, -1, 1])
                wing_xml[i].append(
                    f'<geom mesh="{name}{"" if i % 2 == 0 else "_r"}" type="mesh" '
                    f'material="{material}" pos="{_f(pos)}" euler="{_f(euler)}" contype="0" '
                    f'conaffinity="0" group="1"/>')

    tails = sorted(kit.tail_roots)
    tail_xml = []
    for k in tails:
        root = np.asarray(kit.tail_roots[k][0], float)
        tail_xml.append("".join(mesh_geom(f"{PREFIX}{part}_{finish}", mesh.translated(-root), finish)
                                for (part, finish), mesh in kit.parts.items()
                                if part == f"tail{k}" and len(mesh)))
    return Visuals(assets="".join(assets), body="".join(body_xml),
                   wings=["".join(w) for w in wing_xml], files=files,
                   hands=["".join(h) for h in hand_xml],
                   wrist=[kit.wrists.get(i // 2, 0.0) for i in range(len(wing_xml))],
                   tail=tail_xml, tail_root=[tuple(kit.tail_roots[k][0]) for k in tails],
                   tail_angle=[float(kit.tail_roots[k][1]) for k in tails])


def debug_colors(model, alpha: float = 0.8) -> None:
    """Paint the wings of a compiled engine model flat blue (left) and red
    (right), the old debugging colours (``ornizoo view --debug-colors``)."""
    import mujoco

    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if name.startswith("wing"):
            right = int(name[4:]) % 2 == 1
            model.geom_matid[g] = -1
            model.geom_rgba[g] = (0.9, 0.3, 0.3, alpha) if right else (0.2, 0.6, 0.9, alpha)
