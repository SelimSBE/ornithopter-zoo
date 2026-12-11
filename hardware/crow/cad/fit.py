"""Fit check of the crow assembly: every part against the fuselage shell and
against every other part, through the whole range of motion.

    python -m hardware.crow.cad.fit          # full check -> data/fit.json + table

What is checked (DESIGN.md 8.2):

* **Enclosed parts** (gearbox, drive, avionics, battery, servos in the body,
  tail-node, ...): every point of the part must lie inside the shell's cavity
  with at least ``P.FIT_MARGIN`` to the shell's inner surface, at every crank
  angle (``CRANK_STEP_DEG`` steps over a full turn; the wings follow through the
  linkage), wing incidence and tail setting that moves it.
* **Pass-through parts** (yoke and wing root through the shoulder openings,
  pitot probe through the nose port, tail carriage through the tail opening,
  ...): every point must keep ``P.FIT_MARGIN`` from the shell material (i.e. from
  the edges of its opening) through the whole travel.
* **External parts** (wing outboard, tail fan, fin): the same clearance to the
  shell material.
* **Part against part**: no point of a solid may lie inside another solid by more
  than ``PRESS_TOL`` (press / bonded fits are drawn with up to 0.05 mm of
  interference), at every pose of the sweep; intended overlaps (gear teeth in
  mesh with a tip-circle stand-in, ...) are listed in ``ALLOWED`` with a reason.

The geometry is the real CAD: every part's solid tessellated (``assembly``), the
shell pieces with their openings. Distances are exact point-to-triangle distances
from points sampled on each part's surface (refined to ``FINE_MM`` edges where
the part comes within a few mm of the shell), so the reported clearance is a lower
bound: sampled minimum minus FINE_MM / sqrt(3). Whether a point is inside the
cavity is decided by the analytic body sections the shell is lofted through
(``geom.body_inside``). Meshes are cached in ``data/assembly_meshes.npz`` keyed
on a hash of the CAD sources, so the tests run without the CAD kernel when the
cache is current.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from functools import lru_cache

import numpy as np

from . import geom as G
from . import meshgeo as M
from . import params as P

CRANK_STEP_DEG = 5.0            # crank sweep step (72 poses): envelope error < 0.03 mm at r = 25 mm
INCIDENCE_SWEEP_DEG = (-20.0, -10.0, 0.0, 10.0, 20.0)     # wing pitch range (DESIGN.md 3)
ELEVATOR_SWEEP_DEG = tuple(np.arange(-P.ELEVATOR_MAX_DEG, P.ELEVATOR_MAX_DEG + 0.1, 5.0))
RUDDER_SWEEP_DEG = (-P.RUDDER_MAX_DEG, -15.0, 0.0, 15.0, P.RUDDER_MAX_DEG)
FAN_SWEEP = (P.FAN_MIN, 1.0, P.FAN_MAX)
COARSE_MM = 4.0                 # first sampling of each part surface
FINE_MM = 0.6                   # refinement where a part comes near the shell / another part
FINE_BOUND = FINE_MM / math.sqrt(3.0)
REPORT_RANGE_MM = 6.0           # clearances are resolved up to FIT_MARGIN + this (more: "> ...")
FIT_TESS = (0.03, 0.12)         # tessellation of the fit meshes: chord error < 0.03 mm (r 25: 0.045 mm)
PRESS_TOL = 0.06                # mm: deeper than this is an interference, not a drawn press fit
FILM_CONTACT_MM = 1.0           # feather films may touch the shell up to this (film_contact)
CACHE = P.HW / "data" / "assembly_meshes.npz"
REPORT = P.HW / "data" / "fit.json"

# --- which part is what -----------------------------------------------------------------
# Every non-shell body is ENCLOSED unless listed here. PASS_THROUGH names the opening a
# part goes through; EXTERNAL parts live outside the shell (they still must not touch it).
PASS_THROUGH = {
    "yoke": "shoulder opening", "incidence servo": "shoulder opening", "spar_horn": "shoulder opening",
    "arm spar": "shoulder opening", "pitot probe": "nose port", "tail_node": "tail opening",
    "tail_carriage": "tail opening", "cartridge_cap": "shoulder opening",
}
EXTERNAL_KINDS = {"wing", "hand", "tail", "film"}          # kinds not enclosed (unless in PASS_THROUGH)
ENCLOSED_TAIL = set()                                        # tail parts inside a tail fairing (none)

# Intended overlaps between solids: (name A, name B) -> reason. Checked by name, both orders.
ALLOWED = {
    ("motor pinion", "gear_stage1"): "gear mesh: the pinion stand-in is its tip-circle cylinder",
    ("stage-2 pinion", "gear_output"): "gear mesh: the pinion stand-in is its tip-circle cylinder",
    ("gear_output", "gear_output"): "the two output gears mesh (teeth interleave)",
}


# --- rest-pose meshes ---------------------------------------------------------------------
def _source_hash() -> str:
    h = hashlib.sha256()
    files = sorted(list((P.HW / "cad").glob("*.py")) + list((P.HW / "cad" / "parts").glob("*.py")))
    files.append(P.MODEL_YAML)
    h.update(repr(FIT_TESS).encode())
    for f in files:
        if f.name in ("fit.py", "meshgeo.py"):
            continue
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _build_rest_bodies():
    """Every body of the assembly at the rest pose (crank at the glide angle, wings
    level, incidence 0, tail neutral, fan 1, glide lock out), from the CAD."""
    from . import assembly as A
    A.TESS = FIT_TESS
    A._part_tris.cache_clear()
    items, pose = A.assemble(theta_deg=None, elevator=0.0, tail_fan=1.0, with_shell=True)
    out = []
    count = {}
    for it in items:
        t = np.asarray(it["tris"], float)
        if len(t) == 0:
            continue
        name = it["name"]
        kind = "film" if it.get("edge") else it["kind"]
        side = 0
        ym = float(t[..., 1].mean())
        if abs(ym) > 3.0:
            side = 1 if ym > 0 else -1
        if name == "flap-spring tube rod":             # bonded in the LEFT eye end: moves with the left pin
            side = 1
        elif name == "flap-spring inner rod":          # screwed into the RIGHT eye end
            side = -1
        elif name == "flap-spring coil":               # floats on the centre line (up / down only)
            side = 0
        k = count.get(name, 0)
        count[name] = k + 1
        out.append(dict(name=name, kind=kind, side=side, inst=k, tris=t.astype(np.float32)))
    return out, pose["theta_deg"]


def load_bodies(path):
    """(bodies, theta_rest) from a mesh file written by rest_bodies (no source check)."""
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return [dict(m, tris=d[f"t{i}"].astype(float)) for i, m in enumerate(meta)], float(d["theta_rest"])


def rest_bodies(rebuild=False):
    """(bodies, theta_rest). From the cache if it matches the CAD sources, else built
    with the CAD kernel (and cached)."""
    key = _source_hash()
    if CACHE.exists() and not rebuild:
        d = np.load(CACHE, allow_pickle=False)
        if str(d["key"]) == key:
            meta = json.loads(str(d["meta"]))
            bodies = [dict(m, tris=d[f"t{i}"].astype(float)) for i, m in enumerate(meta)]
            return bodies, float(d["theta_rest"])
    bodies, th = _build_rest_bodies()
    arrays = {f"t{i}": b["tris"].astype(np.float32) for i, b in enumerate(bodies)}
    meta = [{k: v for k, v in b.items() if k != "tris"} for b in bodies]
    np.savez_compressed(CACHE, key=key, meta=json.dumps(meta), theta_rest=th, **arrays)
    return [dict(b, tris=b["tris"].astype(float)) for b in bodies], th


def cache_is_current() -> bool:
    if not CACHE.exists():
        return False
    d = np.load(CACHE, allow_pickle=False)
    return str(d["key"]) == _source_hash()


# --- classification -----------------------------------------------------------------------
def category(b) -> str:
    if b["name"].startswith("shell"):
        return "shell"
    if b["name"] in PASS_THROUGH:
        return "pass"
    if b["kind"] == "tail" and b["name"] in ENCLOSED_TAIL:
        return "enclosed"
    if b["kind"] in EXTERNAL_KINDS:
        return "external"
    return "enclosed"


def label(b) -> str:
    s = {1: " L", -1: " R", 0: ""}[b["side"]]
    return b["name"] + s + (f" #{b['inst'] + 1}" if b["name"] in ("tail_blade_root",) else "")


# --- motion -------------------------------------------------------------------------------
DRIVE_ROT = {"gear_output", "crank pin", "glide-lock hole"}
CARTRIDGE_L = {"cartridge_cap", "flap-spring tube rod"}
CARTRIDGE_R = {"flap-spring inner rod"}
PITCH_PARTS = {"spar_horn", "arm spar", "hand spar", "le_panel_arm", "le_panel_hand", "spar_splice",
               "spar_end_fitting", "blade_clip_arm", "blade_clip_hand", "quill 6", "quill 7", "quill 8", "covert"}


def _is_pitch(name):
    return name in PITCH_PARTS or name.startswith("blade ")


def moves_with(b) -> set:
    """Which pose variables move this body: subset of {theta, inc, elev, rud, fan}."""
    n, k = b["name"], b["kind"]
    s = set()
    base = n.split(" (")[0]
    if base in DRIVE_ROT or n.startswith("crank pin") or n == "conrod":
        s.add("theta")
    if k in ("wing", "hand") or (k == "film" and n.startswith(("blade", "covert"))):
        s.add("theta")
        if _is_pitch(n):
            s.add("inc")
    if n in CARTRIDGE_L or n in CARTRIDGE_R or n.startswith("flap-spring"):
        s.add("theta")
    if k == "tail" or (k == "film" and n.startswith(("tail blade", "fin"))):
        s.add("elev")
        if n in ("fin_root", "fin"):
            s.add("rud")
        if n in ("tail_blade_root", "tail_fan_slider") or n.startswith("tail blade"):
            s.add("fan")
    return s


@lru_cache(maxsize=None)
def _linkage(theta_deg):
    from ..calc import linkage
    phi, mu, Pp, Q = linkage.solve(np.array([math.radians(theta_deg)]))
    return float(phi[0]), (float(Q[0, 0]), float(Q[1, 0])), (float(Pp[0, 0]), float(Pp[1, 0]))


def _spar_axis():
    p0 = np.array(G.spar_point(0.0))
    p1 = np.array(G.spar_point(100.0))
    return p0, p1 - p0


def _pose_left(b, t, st, th0):
    """Pose a LEFT-side (or centre-line) body from the rest pose to state st."""
    n = b["name"]
    mv = moves_with(b)
    if "theta" in mv:
        th = st["theta"]
        phi, Q, Pp = _linkage(th)
        base = n.split(" (")[0]
        if base in DRIVE_ROT or n.startswith("crank pin"):
            y, z = P.gear_centres()["out_l"]
            t = M.rotate(t, (0.0, y, z), (1, 0, 0), math.radians(th - th0))
        elif n == "conrod":
            _, Q0, P0 = _linkage(th0)
            a0 = math.atan2(P0[1] - Q0[1], P0[0] - Q0[0])
            a1 = math.atan2(Pp[1] - Q[1], Pp[0] - Q[0])
            t = M.rotate(t, (0.0, Q0[0], Q0[1]), (1, 0, 0), a1 - a0)
            t = t + np.array([0.0, Q[0] - Q0[0], Q[1] - Q0[1]])
        elif n in CARTRIDGE_L or n in CARTRIDGE_R or n.startswith("flap-spring"):
            a = P.FLAP_HORN_R
            dz = -a * math.cos(phi) + a
            dy = a * math.sin(phi) if b["side"] != 0 else 0.0     # right side: mirrored by pose()
            t = t + np.array([0.0, dy, dz])
        else:                                                   # flapping wing parts
            if "inc" in mv and st.get("inc"):
                o, ax = _spar_axis()
                t = M.rotate(t, o, ax, -math.radians(st["inc"]))     # + = leading edge up
            t = M.rotate(t, (0.0, P.HINGE_Y, P.HINGE_Z), (1, 0, 0), phi)
    if "elev" in mv:
        if "fan" in mv and st.get("fan", 1.0) != 1.0:
            f = st["fan"]
            if n == "tail_fan_slider":
                t = t + np.array([G.SLIDER_TRAVEL * (f - 1.0) / (P.FAN_MAX - P.FAN_MIN), 0.0, 0.0])
            else:
                k = b["inst"] if n == "tail_blade_root" else int(n.split()[-1])
                da = G.tail_blade_angles(f)[k] - G.tail_blade_angles(1.0)[k]
                t = M.rotate(t, (G.FAN_PIVOT_X, 0.0, 0.0), (0, 0, 1), -math.radians(da))
        if "rud" in mv and st.get("rud"):
            t = M.rotate(t, (G.FIN_PIVOT_X, 0.0, 0.0), (0, 0, 1), -math.radians(st["rud"]))
        if st.get("elev"):
            t = M.rotate(t, (P.TAIL_PIVOT_X, 0.0, P.TAIL_PIVOT_Z), (0, 1, 0), -math.radians(st["elev"]))
    return t


def pose(b, t, st, th0):
    """Body triangles t (rest pose) at state st = dict(theta, inc, elev, rud, fan)."""
    if b["side"] < 0 and moves_with(b) & {"theta", "inc"}:
        return M.mirror_y(_pose_left(dict(b, side=1), M.mirror_y(t), st, th0))
    return _pose_left(b, t, st, th0)


def rest_state(th0):
    return dict(theta=th0, inc=0.0, elev=0.0, rud=0.0, fan=1.0)


def states_for(b, th0, crank_step=CRANK_STEP_DEG):
    """The poses that matter for body b (its own motion variables only)."""
    mv = moves_with(b)
    base = rest_state(th0)
    out = [base]
    if "theta" in mv:
        ths = list(np.arange(0.0, 360.0, crank_step))
        incs = INCIDENCE_SWEEP_DEG if "inc" in mv else (0.0,)
        out = [dict(base, theta=float(th), inc=float(i)) for th in ths for i in incs]
    if "elev" in mv:
        rud = RUDDER_SWEEP_DEG if "rud" in mv else (0.0,)
        fan = FAN_SWEEP if "fan" in mv else (1.0,)
        out = [dict(base, elev=float(e), rud=float(r), fan=float(f))
               for e in ELEVATOR_SWEEP_DEG for r in rud for f in fan]
    return out


# --- shell --------------------------------------------------------------------------------
class Shell:
    def __init__(self, bodies):
        sh = [b for b in bodies if category(b) == "shell"]
        self.pieces = sh
        self.tris = np.concatenate([b["tris"] for b in sh])
        self.dist = M.MeshDistance(self.tris)

    def in_material(self, pts):
        res = np.zeros(len(pts), bool)
        for b in self.pieces:
            lo, hi = M.bbox(b["tris"])
            m = np.all((pts >= lo) & (pts <= hi), axis=1)
            if m.any():
                res[m] |= M.inside_closed(pts[m], b["tris"])
        return res


def _clearance(shell, pts, enclosed, upper):
    """Signed clearance of points to the shell; values above ``upper`` come back as
    inf. Enclosed parts: outside the cavity (geom.body_inside, the analytic body
    the shell is lofted through) the value is minus the in-section depth beyond the
    inner outline, inside it the exact distance to the shell mesh. Other parts: the
    exact distance to the shell mesh, negative where the point is in the material."""
    c = np.full(len(pts), np.inf)
    if enclosed:
        ins = G.body_inside(pts, inset=G.SHELL_T)
        out = ~ins
        if out.any():
            c[out] = -np.maximum(G.section_distance(pts[out], inset=G.SHELL_T, n=180), 1e-3)
        if ins.any() and upper > 0:
            idx = np.nonzero(ins)[0]
            c[idx] = _shell_distance(shell, pts[idx], upper)
        return c
    if upper <= 0:
        upper = 1e-6
    d = _shell_distance(shell, pts, upper)
    close = d < 0.5
    if close.any():
        idx = np.nonzero(close)[0]
        mat = shell.in_material(pts[idx])
        d[idx[mat]] = -d[idx[mat]]
    return d


# Analytic pre-filter: a point whose in-section distance to the body's mid-wall outline,
# times PREFILTER_COS (the wall is never steeper than ~36 deg to the body axis), minus
# PREFILTER_SLACK (half the wall, lips up to 2 mm inside it, outline sampling, tessellation)
# is beyond reach cannot be within reach of the shell mesh, and skips the exact query.
PREFILTER_COS = 0.8
PREFILTER_SLACK = 3.5


def _shell_distance(shell, pts, reach):
    d = np.full(len(pts), np.inf)
    lim = (reach + PREFILTER_SLACK) / PREFILTER_COS
    # cheap bound first: the section lies within |y| <= a, |z - zc| <= max(hu, hl)
    x0, x1 = G.shell_x()
    xc = np.clip(pts[:, 0], x0, x1)
    zc, a, hu, hl, _, _ = G.section_params(xc)
    lb0 = np.maximum(np.maximum(np.abs(pts[:, 1]) - a, np.abs(pts[:, 2] - zc) - np.maximum(hu, hl)), 0.0)
    lb0 = np.hypot(lb0, pts[:, 0] - xc)
    m = lb0 <= lim
    if m.any():
        idx = np.nonzero(m)[0]
        m[idx] = G.section_distance(pts[idx], inset=0.5 * G.SHELL_T, n=180) <= lim
    if m.any():
        d[m], _ = shell.dist.query(pts[m], upper=reach)
    return d


def body_clearance(b, sts, shell, enclosed, upper, th0):
    """Worst signed clearance of body b to the shell over states sts: (clearance, point,
    state). The rest surface is subdivided to COARSE_MM edges; its vertices are posed at
    every state and measured (the minimum over a state's vertices is an upper bound of
    that state's true minimum, that minimum minus COARSE_MM / sqrt(3) a lower bound).
    States whose lower bound beats the best found are re-checked on the coarse
    triangles that can hold the minimum, re-sampled at FINE_MM."""
    coarse = M.subdivide(b["tris"], COARSE_MM)
    nt = len(coarse)
    pts0, inv = np.unique(np.round(coarse.reshape(-1, 3), 5), axis=0, return_inverse=True)
    inv = inv.reshape(nt, 3)
    cb = COARSE_MM / math.sqrt(3.0)        # every surface point is within cb of a vertex
    reach = upper + cb
    lows, highs, tric = [], [], []
    per = max(1, 200_000 // max(len(pts0), 1))
    for s0 in range(0, len(sts), per):
        grp = sts[s0:s0 + per]
        P_ = np.concatenate([pose(b, pts0[:, None, :], st, th0)[:, 0, :] for st in grp])
        c = _clearance(shell, P_, enclosed, reach).reshape(len(grp), -1)
        for k in range(len(grp)):
            ct = c[k][inv].min(axis=1)                 # per coarse triangle: min over its vertices
            m = float(ct.min())
            lows.append(m - cb if np.isfinite(m) else np.inf)
            highs.append(m)
            tric.append(ct)
    best = (np.inf, None, None)
    for k in np.argsort(lows, kind="stable"):
        if not np.isfinite(lows[k]) or lows[k] >= best[0]:
            break
        up = min(highs[k], best[0])
        cand = np.nonzero(tric[k] - 2.0 * cb <= up)[0]
        fp = M.sample_points(coarse[cand], FINE_MM)
        q = pose(b, fp[:, None, :], sts[k], th0)[:, 0, :]
        c = _clearance(shell, q, enclosed, up + FINE_BOUND + 1e-6)
        c = np.where(c >= 0, c - FINE_BOUND, c)
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best = (float(c[i]), q[i], sts[k])
    return best


_W = {}


def _winit(path, crank_step):
    bodies, th0 = load_bodies(path)
    _W.update(bodies=bodies, th0=th0, step=crank_step, shell=Shell(bodies))


def film_contact(b, c):
    """Reason string if body b's clearance c is an allowed light contact, else None.
    Owner's rule: feather films may touch the shell and each other, as a real bird's
    feathers do. A 25-50 um PET film (kind "film") that reaches the shell by less than
    FILM_CONTACT_MM is free to flex or slide over it; rigid parts (quills, clips,
    fittings, drive parts, servos) are never allowed this."""
    if b["kind"] == "film" and np.isfinite(c) and -FILM_CONTACT_MM < c < P.FIT_MARGIN:
        return (f"film contact allowed (owner's rule: feathers may touch, as a bird's do): "
                f"flexible PET film, {c:.2f} mm (bound) > -{FILM_CONTACT_MM:g} mm")
    return None


def _shell_row(i):
    b, th0, shell = _W["bodies"][i], _W["th0"], _W["shell"]
    cat = category(b)
    upper = P.FIT_MARGIN + REPORT_RANGE_MM
    c, where, st = body_clearance(b, states_for(b, th0, _W["step"]), shell, cat == "enclosed", upper, th0)
    contact = film_contact(b, c)
    return dict(part=label(b), name=b["name"], category=cat, opening=PASS_THROUGH.get(b["name"]),
                clearance_mm=None if not np.isfinite(c) else round(c, 2),
                at_mm=None if where is None else [round(float(v), 1) for v in where],
                at_state=None if st is None or not np.isfinite(c) else
                {k: round(v, 1) for k, v in st.items() if k in _state_keys(b)},
                kind=b["kind"], allowed_contact=contact,
                ok=bool(c >= P.FIT_MARGIN or contact is not None))


def _pool(path, crank_step, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                               initializer=_winit, initargs=(str(path), crank_step))


def default_workers():
    import os
    return max(1, min(16, (os.cpu_count() or 2) - 2))


def shell_check(path=None, crank_step=CRANK_STEP_DEG, names=None, verbose=False, workers=None):
    """Worst clearance of every non-shell body to the shell over its motion (bodies from
    the mesh file ``path``, default the current cache). Rows sorted by clearance;
    clearances above FIT_MARGIN + REPORT_RANGE_MM are reported as None (= more)."""
    path = path or _current_cache()
    bodies, _ = load_bodies(path)
    idx = [i for i, b in enumerate(bodies)
           if category(b) != "shell" and not (names and b["name"] not in names)]
    rows = []
    workers = workers or default_workers()
    if workers == 1:
        _winit(path, crank_step)
        it = map(_shell_row, idx)
    else:
        ex = _pool(path, crank_step, workers)
        it = ex.map(_shell_row, idx)
    for r in it:
        rows.append(r)
        if verbose:
            print(f"  {r['part']:52s} {r['category']:9s} {str(r['clearance_mm']):>8s}  {r['at_state']}", flush=True)
    if workers != 1:
        ex.shutdown()
    rows.sort(key=lambda r: (np.inf if r["clearance_mm"] is None else r["clearance_mm"]))
    return rows


def _current_cache():
    rest_bodies()                       # builds / refreshes the cache if needed
    return CACHE


def _state_keys(b):
    mv = moves_with(b)
    ks = []
    if "theta" in mv:
        ks += ["theta"]
    if "inc" in mv:
        ks += ["inc"]
    if "elev" in mv:
        ks += ["elev"]
    if "rud" in mv:
        ks += ["rud"]
    if "fan" in mv:
        ks += ["fan"]
    return ks


# --- part against part --------------------------------------------------------------------
def _allowed(a, b):
    return ALLOWED.get((a, b)) or ALLOWED.get((b, a))


_SAMPLES, _GRID, _MD, _RBOX = {}, {}, {}, {}
_REF = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
GRID_MM = 2.0                    # voxel size of the near-surface grid (broad phase)


PAIR_SAMPLE_MM = 0.5             # lattice spacing of the pair-check surface points


def surface_points(tris, h=PAIR_SAMPLE_MM):
    """Points on a mesh on a lattice of spacing <= h along two edges of every triangle,
    plus its third edge (every surface point is within about h of one). Unlike
    meshgeo.sample_points this does not split long thin triangles into equal-sided ones:
    a tube's facets (500 mm x 0.5 mm) gave 2 million points per tube that way."""
    t = np.asarray(tris, float)
    # start each triangle at the corner opposite its longest edge, so the lattice runs
    # along its two shortest edges (a sliver then gets ~length / h points, not its square)
    L = np.stack([np.linalg.norm(t[:, (k + 2) % 3] - t[:, (k + 1) % 3], axis=1) for k in range(3)], axis=1)
    k0 = np.argmax(L, axis=1)
    r = np.arange(len(t))
    t = np.stack([t[r, k0], t[r, (k0 + 1) % 3], t[r, (k0 + 2) % 3]], axis=1)
    A, AB, AC = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    n1 = np.maximum(1, np.ceil(np.linalg.norm(AB, axis=1) / h)).astype(int)
    n2 = np.maximum(1, np.ceil(np.linalg.norm(AC, axis=1) / h)).astype(int)
    n3 = np.maximum(1, np.ceil(np.linalg.norm(AC - AB, axis=1) / h)).astype(int)
    out = [t.reshape(-1, 3)]
    for k in np.flatnonzero((n1 > 1) | (n2 > 1) | (n3 > 1)):
        i, j = np.meshgrid(np.arange(n1[k] + 1) / n1[k], np.arange(n2[k] + 1) / n2[k], indexing="ij")
        m = i + j <= 1.0 + 1e-9
        e = (np.arange(1, n3[k]) / n3[k])[:, None]
        out += [A[k] + i[m][:, None] * AB[k] + j[m][:, None] * AC[k],
                A[k] + AB[k] + e * (AC[k] - AB[k])]
    return np.unique(np.round(np.concatenate(out), 3), axis=0)


def _samples(b):
    """Surface points of a solid in its rest pose, sampled once per body (they are posed
    with the body; sampling every pose again made the pair check take hours)."""
    k = id(b)
    if k not in _SAMPLES:
        _SAMPLES[k] = surface_points(b["tris"])
    return _SAMPLES[k]


def _keys(ijk):
    ijk = ijk + 20000
    return (ijk[:, 0] * 40001 + ijk[:, 1]) * 40001 + ijk[:, 2]


def _grid(b):
    """Sorted keys of the GRID_MM voxels within one voxel of the solid's surface (rest
    pose). A surface point of another solid that is inside this one by less than GRID_MM
    lies in one of them, so points outside them cannot start a penetration."""
    k = id(b)
    if k not in _GRID:
        c = np.unique(np.floor(_samples(b) / GRID_MM).astype(np.int64), axis=0)
        off = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)])
        _GRID[k] = np.unique(_keys((c[:, None, :] + off[None]).reshape(-1, 3)))
    return _GRID[k]


def _rest_box(b):
    k = id(b)
    if k not in _RBOX:
        _RBOX[k] = M.bbox(b["tris"])
    return _RBOX[k]


def _md(b):
    k = id(b)
    if k not in _MD:
        _MD[k] = M.MeshDistance(b["tris"])
    return _MD[k]


def _rigid(b, st, th0):
    """(R, t) of body b at state st: world = rest @ R.T + t (every solid moves rigidly)."""
    if not moves_with(b):
        return np.eye(3), np.zeros(3)
    q = pose(b, _REF[None] * 100.0, st, th0)[0]
    return ((q[1:] - q[0]) / 100.0).T, q[0]


def _inside(pts, tb):
    """inside_closed against only the triangles a ray from the points could hit."""
    r = M._RAY
    u = np.cross(r, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(r, u)
    pr = [pts @ v for v in (r, u, w)]
    tr = [(tb @ v) for v in (r, u, w)]
    keep = (tr[0].max(axis=1) >= pr[0].min())
    for k in (1, 2):
        keep &= (tr[k].max(axis=1) >= pr[k].min()) & (tr[k].min(axis=1) <= pr[k].max())
    return M.inside_closed(pts, tb[keep])


def _penetration(pts, c):
    """Deepest of the points `pts` (in the rest frame of solid c) inside c: (depth, point)."""
    lo, hi = _rest_box(c)
    pts = pts[np.all((pts >= lo - 0.01) & (pts <= hi + 0.01), axis=1)]
    if len(pts) == 0:
        return 0.0, None
    g = _grid(c)
    k = _keys(np.floor(pts / GRID_MM).astype(np.int64))
    j = np.searchsorted(g, k)
    near = g[np.minimum(j, len(g) - 1)] == k
    # one far point too: a solid wholly inside the other has no point near its surface
    far = np.flatnonzero(~near)[:1]
    cand = np.concatenate([pts[near], pts[far]])
    if not _inside(cand, c["tris"]).any():
        return 0.0, None
    ins = _inside_all(pts, c["tris"])          # overlapping: now every point, for the depth
    if not ins.any():
        return 0.0, None
    # depths: first within 2 mm (exact there, and few candidate triangles), then up to 60 mm
    # for the points left over; the same distances as one 60 mm query, much faster
    d, _ = _md(c).query(pts[ins], upper=2.0)
    far = ~np.isfinite(d)
    if far.any():
        d[far], _ = _md(c).query(pts[ins][far], upper=60.0)
    i = int(np.argmax(d))
    return float(d[i]), pts[ins][i]


TUBE_MM = 3.0                    # cross-section of the ray tubes _inside_all groups points in


def _inside_all(pts, tb):
    """_inside for every point, in groups of points that share a TUBE_MM ray tube: each group
    is tested only against the triangles its tube crosses. Same answer as one _inside call
    over all points (the ray test per point is unchanged); testing all points against the
    triangles in their joint bounding box kept a few touching pairs running for over an hour."""
    r = M._RAY
    u = np.cross(r, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(r, u)
    pr = [pts @ v for v in (r, u, w)]
    tr = [tb @ v for v in (r, u, w)]
    tmax = [t.max(axis=1) for t in tr]
    tmin = [None] + [t.min(axis=1) for t in tr[1:]]
    cell = np.floor(np.stack([pr[1], pr[2]], axis=1) / TUBE_MM).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros(len(pts), bool)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    for grp in np.split(order, cuts):
        keep = tmax[0] >= pr[0][grp].min()          # the same triangle filter as _inside
        for k in (1, 2):
            keep &= (tmax[k] >= pr[k][grp].min()) & (tmin[k] <= pr[k][grp].max())
        out[grp] = M.inside_closed(pts[grp], tb[keep])
    return out


def motion_group(b):
    """Bodies with the same group move rigidly together (their relative pose never changes)."""
    n, mv, side = b["name"], moves_with(b), b["side"]
    base = n.split(" (")[0]
    if not mv:
        return ("fixed", 0)
    if base in DRIVE_ROT or n.startswith("crank pin"):
        return ("drive", side)
    if n == "conrod":
        return ("conrod", side)
    if n in CARTRIDGE_L or n in CARTRIDGE_R or n.startswith("flap-spring"):
        return ("cartridge", side)
    if "theta" in mv:
        return ("pitch" if "inc" in mv else "wing", side)
    return ("tail", tuple(sorted(mv)), n, b["inst"]) if mv & {"rud", "fan"} else ("tail", 0)


def _pair_rows(i):
    """Interferences of solid i with every later solid, over the poses that move either."""
    bodies, th0, step = _W["bodies"], _W["th0"], _W["step"]
    solids = [k for k, b in enumerate(bodies) if b["kind"] != "film"]
    a = bodies[i]
    out = []
    for j in solids:
        if j <= i:
            continue
        c = bodies[j]
        mva, mvc = moves_with(a), moves_with(c)
        sa, sc = motion_group(a), motion_group(c)
        if sa == sc:                           # moving together (or both fixed): one pose
            sts = [rest_state(th0)]
        elif {sa[0], sc[0]} <= {"wing", "pitch"} and sa[1] == sc[1]:
            sts = [dict(rest_state(th0), inc=float(i)) for i in INCIDENCE_SWEEP_DEG]   # only pitch moves
        else:
            sts = _pair_states(mva | mvc, th0, step) if (mva | mvc) else [rest_state(th0)]
        la, ha = _swept_box(a, sts, th0)
        lc, hc = _swept_box(c, sts, th0)
        if np.any(ha < lc) or np.any(hc < la):
            continue
        worst = (0.0, None, None)
        for st in sts:
            Ra, ta = _rigid(a, st, th0)
            Rc, tc = _rigid(c, st, th0)
            d1, p1 = _penetration((_samples(a) @ Ra.T + ta - tc) @ Rc, c)    # a's surface in c
            d2, p2 = _penetration((_samples(c) @ Rc.T + tc - ta) @ Ra, a)    # c's surface in a
            if d1 >= d2 and p1 is not None:
                dd, pp = d1, p1 @ Rc.T + tc
            elif p2 is not None:
                dd, pp = d2, p2 @ Ra.T + ta
            else:
                continue
            if dd > worst[0]:
                worst = (dd, pp, st)
        if worst[0] > PRESS_TOL:
            rec = dict(a=label(a), b=label(c), depth_mm=round(worst[0], 2),
                       at_mm=[round(float(v), 1) for v in worst[1]],
                       at_state={k: round(v, 1) for k, v in worst[2].items()},
                       reason=_allowed(a["name"], c["name"]))
            out.append(rec)
    return out


def interference_check(path=None, crank_step=CRANK_STEP_DEG, verbose=False, workers=None):
    """Pairs of solids that overlap by more than PRESS_TOL at any pose. Films are not
    solids and are left out (blade films overlap by design; sim_planform.rom_check
    covers the wing blades). Returns (interferences, allowed overlaps)."""
    path = path or _current_cache()
    bodies, _ = load_bodies(path)
    idx = [k for k, b in enumerate(bodies) if b["kind"] != "film"]
    workers = workers or default_workers()
    t0 = time.time()
    if workers == 1:
        _winit(path, crank_step)
        it = map(_pair_rows, idx)
    else:
        from concurrent.futures import as_completed
        ex = _pool(path, crank_step, workers)
        it = (f.result() for f in as_completed([ex.submit(_pair_rows, i) for i in idx]))
    found, allowed = [], []
    for n, recs in enumerate(it, 1):
        for r in recs:
            (allowed if r["reason"] else found).append(r)
            if verbose:
                print(f"  {'ALLOWED ' if r['reason'] else 'INTERFERE'} {r['a']} / {r['b']}: "
                      f"{r['depth_mm']} mm at {r['at_state']}", flush=True)
        if verbose and (n % 10 == 0 or n == len(idx)):
            print(f"  pair check: {n}/{len(idx)} solids done ({time.time() - t0:.0f} s)", flush=True)
    if workers != 1:
        ex.shutdown()
    key = lambda r: (r["a"], r["b"])
    found.sort(key=key)
    allowed.sort(key=key)
    for r in found:
        r.pop("reason")
    return found, allowed


def _pair_states(mv, th0, crank_step):
    base = rest_state(th0)
    out = [base]
    if "theta" in mv:
        incs = INCIDENCE_SWEEP_DEG if "inc" in mv else (0.0,)
        out = [dict(base, theta=float(th), inc=float(i)) for th in np.arange(0.0, 360.0, crank_step)
               for i in incs]
    if mv & {"elev", "rud", "fan"}:
        rud = RUDDER_SWEEP_DEG if "rud" in mv else (0.0,)
        fan = FAN_SWEEP if "fan" in mv else (1.0,)
        tail = [dict(base, elev=float(e), rud=float(r), fan=float(f))
                for e in ELEVATOR_SWEEP_DEG for r in rud for f in fan]
        out = tail if "theta" not in mv else out + tail
    return out


_BOX_CACHE = {}


def _swept_box(b, sts, th0):
    key = (id(b), len(sts))
    if key in _BOX_CACHE:
        return _BOX_CACHE[key]
    if not moves_with(b):
        r = M.bbox(b["tris"])
    else:
        v = b["tris"].reshape(-1, 3)
        v = v[:: max(1, len(v) // 600)]
        boxes = [M.bbox(pose(b, v[None], st, th0)) for st in sts]
        r = (np.min([x[0] for x in boxes], axis=0), np.max([x[1] for x in boxes], axis=0))
        r = (r[0] - 1.0, r[1] + 1.0)
    _BOX_CACHE[key] = r
    return r


# --- body drag ----------------------------------------------------------------------------
RHO = 1.225                     # kg/m^3, as the simulator (ornizoo.aero.RHO)


# Frontal area of the body as received (before the fit fix): geom.frontal_area() run on the
# BODY_STATIONS of that design (largest section at x = 20 mm).
FRONTAL_BEFORE_MM2 = 9148.0


def drag_estimate(frontal_mm2=None):
    """Body drag at cruise (ESTIMATE): the simulator's body drag area (model.yaml body.CdA
    on the sim radius) gives a drag coefficient on frontal area, applied to the shell's
    largest section; power = drag x CRUISE_V. Converted to battery power and endurance
    with the time-domain drivetrain result (data/drivetrain_td.json: battery power per
    watt of aerodynamic power at cruise, cruise battery current, usable capacity), and
    compared with the body as received (FRONTAL_BEFORE_MM2)."""
    import yaml
    m = yaml.safe_load(P.MODEL_YAML.read_text(encoding="utf-8"))
    cda_sim, r_sim = float(m["body"]["CdA"]), float(m["body"]["radius"])
    cd = cda_sim / (math.pi * r_sim ** 2)
    if frontal_mm2 is None:
        frontal_mm2, _ = G.frontal_area()
    td = json.loads((P.HW / "data" / "drivetrain_td.json").read_text())
    k_batt = td["endurance"]["P_batt_drive_W"] / td["margin"]["P_air_cruise_W"]
    v_eff = td["endurance"]["P_batt_drive_W"] / td["endurance"]["I_batt_drive_A"]

    def p_air(a_mm2):
        return 0.5 * RHO * P.CRUISE_V ** 3 * cd * a_mm2 * 1e-6

    dp_batt = (p_air(frontal_mm2) - p_air(FRONTAL_BEFORE_MM2)) * k_batt
    i_tot = td["endurance"]["I_batt_total_A"] + dp_batt / v_eff
    return dict(cd_frontal=round(cd, 3), frontal_area_mm2=round(frontal_mm2, 0),
                frontal_before_mm2=FRONTAL_BEFORE_MM2,
                frontal_change_rel=round(frontal_mm2 / FRONTAL_BEFORE_MM2 - 1.0, 3),
                CdA_m2=round(cd * frontal_mm2 * 1e-6, 6), cruise_v=P.CRUISE_V,
                P_body_air_W=round(p_air(frontal_mm2), 3),
                P_body_air_before_W=round(p_air(FRONTAL_BEFORE_MM2), 3),
                battery_per_air_W=round(k_batt, 3), dP_battery_W=round(dp_batt, 3),
                dP_battery_rel=round(dp_batt / td["endurance"]["P_batt_drive_W"], 4),
                endurance_before_min=round(td["endurance"]["minutes"], 2),
                endurance_min=round(td["endurance"]["usable_Ah"] / i_tot * 60.0, 2))


# --- report -------------------------------------------------------------------------------
def run(verbose=True, crank_step=CRANK_STEP_DEG, workers=None):
    t0 = time.time()
    path = _current_cache()
    bodies, th0 = load_bodies(path)
    if verbose:
        print(f"{len(bodies)} bodies, rest crank angle {th0:.2f} deg ({time.time() - t0:.1f} s)")
    rows = shell_check(path, crank_step, verbose=verbose, workers=workers)
    if verbose:
        print(f"shell check done ({time.time() - t0:.1f} s)")
    bad, allowed = interference_check(path, crank_step, verbose=verbose, workers=workers)
    res = dict(margin_mm=P.FIT_MARGIN, report_range_mm=P.FIT_MARGIN + REPORT_RANGE_MM,
               crank_step_deg=crank_step, incidence_deg=list(INCIDENCE_SWEEP_DEG),
               elevator_deg=[float(e) for e in ELEVATOR_SWEEP_DEG], rudder_deg=list(RUDDER_SWEEP_DEG),
               fan=list(FAN_SWEEP), sample_bound_mm=round(FINE_BOUND, 2), press_tol_mm=PRESS_TOL,
               source_key=_source_hash(),
               shell=rows, interferences=bad, allowed_overlaps=allowed,
               all_enclosed_ok=all(r["ok"] for r in rows if r["category"] == "enclosed"),
               all_pass_through_ok=all(r["ok"] for r in rows if r["category"] == "pass"),
               all_external_ok=all(r["ok"] for r in rows if r["category"] == "external"),
               body_drag=drag_estimate(),
               seconds=round(time.time() - t0, 1))
    return res


def table(res, cats=("enclosed", "pass", "external")) -> str:
    lines = ["| part | kind | worst clearance (mm) | where (x, y, z) | when |", "|---|---|---:|---|---|"]
    for r in res["shell"]:
        if r["category"] not in cats:
            continue
        if r["clearance_mm"] is None:
            lines.append(f"| {r['part']} | {r['category']} | > {res['report_range_mm']:.1f} | | |")
            continue
        kind = r["category"] + (f" ({r['opening']})" if r["opening"] else "")
        st = ", ".join(f"{k} {v:g}" for k, v in (r["at_state"] or {}).items())
        flag = " FAIL" if not r["ok"] else (" (allowed film contact)" if r.get("allowed_contact") else "")
        lines.append(f"| {r['part']} | {kind} | {r['clearance_mm']:.1f}{flag} | "
                     f"{tuple(r['at_mm']) if r['at_mm'] else ''} | {st} |")
    return "\n".join(lines)


if __name__ == "__main__":
    # -q: quiet; -j N: N worker processes (default: default_workers())
    nj = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else None
    res = run(verbose="-q" not in sys.argv, workers=nj)
    REPORT.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(table(res))
    print("interferences:", json.dumps(res["interferences"], indent=1))
    print("enclosed ok", res["all_enclosed_ok"], "pass ok", res["all_pass_through_ok"],
          "external ok", res["all_external_ok"], f"({res['seconds']} s)")
    sys.exit(0)
