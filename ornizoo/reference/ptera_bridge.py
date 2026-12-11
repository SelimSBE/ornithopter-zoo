"""Optional bridge to Ptera Software, an independent unsteady vortex-lattice
solver (https://github.com/camUrban/PteraSoftware, MIT licence; Urban C and
the Ptera Software contributors, doi:10.5281/zenodo.19229119).

ornizoo does NOT depend on Ptera Software: nothing here imports it. A case
is exported to JSON, ``tools/ptera_runner.py`` is executed with the Python
interpreter of an environment where Ptera Software is installed (given by
the caller: ``--ptera-python`` or the ``PTERA_PYTHON`` environment
variable), and its result JSON is read back. The same case is flown here by
both of our aerodynamic models in a wing-only wind-tunnel rig
(:func:`ours_flapping`, :func:`ours_glide`). ``tools/ptera_compare.py``
drives the comparison; docs/physics.md, "Reference solver: Ptera Software",
reports it.

Case JSON (``export_*``):

* ``mode``: "steady" (fixed geometry, ``operating.alphas_deg``) or
  "unsteady" (one wingbeat of geometry, ``freq``, ``run``);
* ``geometry``: the RIGHT wing (our side s = -1; Ptera mirrors it), at
  ``M`` spanwise stations and ``K`` phase samples (K = 1 when steady, else
  K = ``run.steps_per_cycle``, sample k at wingbeat phase 2 pi k / K):
  ``le`` (K, M, 3) leading points, ``chord_dir`` (K, M, 3) unit chord
  direction trailing edge -> leading edge, ``normal`` (K, M, 3) unit upper
  normal, ``chord`` (M,) chord lengths, ``r`` (M,) unfolded radius from the
  hinge. Body frame of ornizoo: x forward, y left, z up, origin at the
  centre of mass, metres. ``body_carry`` (optional, true): the first
  station is a copy of the root section next to the plane of symmetry,
  i.e. the root is carried through the body (the runner then also reports
  the wings' share of the loads, without those panels);
* ``airfoil``: ``camber_hc`` (parabolic mean line, = delta / 2 of our
  camber shift delta in rad), ``thickness`` (ignored by the vortex lattice);
* ``mesh``: ``chordwise`` panels, ``spanwise_per_segment`` (M - 1,);
* ``operating``: ``speed`` (m/s), ``rho``, ``nu``, ``alpha_deg`` (body x to
  the flight path, > 0 nose up) or ``alphas_deg``;
* ``kinematics``: the parametric description the samples came from
  (stroke amplitude, plane, frequency, feather bias/amplitude, gains, twist,
  fold, ...), for the record;
* ``s_ref``, ``b_ref``, ``c_ref``: reference area, span, chord.

Result JSON (from the runner): ``force``, ``moment`` (per step or per
alpha; body frame, N and N m about the centre of mass), ``power`` (W, the
power the wings put into the air, -sum_panels F . v_panel, with the panel
load applied at its bound-vortex (quarter-panel) line or its centroid),
``strips_last_cycle`` / ``strip_force`` (spanwise loading of the right
wing), ``geometry_check_m`` (largest distance between the case's edge
points and Ptera's panel corners), timing.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ..aero import RHO, InducedFlow
from ..controller import Command, CommandIndex as C
from ..kinematics import WingKinematics, cross3
from ..spec import ModelSpec, TailSpec
from ..unsteady import NU, AeroOptions, make_aero, resolve_aero_model

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "ptera_runner.py"
ENV_VAR = "PTERA_PYTHON"
G = 9.81

#: Our unsteady model with the wing inertia switched off: aerodynamic loads
#: and aerodynamic power only (what a vortex-lattice method computes).
UNSTEADY_AERO = AeroOptions(inertia=False, springs=False)


# --- locating Ptera ---------------------------------------------------------------

def find_ptera_python(explicit: str | None = None) -> str | None:
    """Path of a Python interpreter that can import Ptera Software: the
    explicit argument, else the ``PTERA_PYTHON`` environment variable; None
    when neither names an existing file."""
    for cand in (explicit, os.environ.get(ENV_VAR)):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def run_ptera(case: dict, ptera_python: str, workdir: str | Path | None = None,
              timeout: float = 3600.0) -> dict:
    """Run one case with ``tools/ptera_runner.py`` under ``ptera_python`` and
    return the result dict. Writes only into ``workdir`` (default: a new
    temporary folder) and the Numba cache (``NUMBA_CACHE_DIR`` if set, else
    a folder in the system temp directory): no byte-code and no Numba cache
    in the Ptera installation (PYTHONDONTWRITEBYTECODE, NUMBA_CACHE_DIR)."""
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="ptera_case_"))
    work.mkdir(parents=True, exist_ok=True)
    name = case.get("name", "case")
    src, dst = work / f"{name}.case.json", work / f"{name}.result.json"
    src.write_text(json.dumps(case))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # A short path of our own (Windows path-length limit), never Ptera's folder.
    env["NUMBA_CACHE_DIR"] = os.environ.get("NUMBA_CACHE_DIR") or str(
        Path(tempfile.gettempdir()) / "ornizoo_ptera_numba")
    env["MPLBACKEND"] = "Agg"
    t0 = time.time()
    proc = subprocess.run([ptera_python, "-B", str(RUNNER), str(src), str(dst)], cwd=str(work),
                          env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Ptera runner failed for {name}:\n{proc.stderr[-4000:]}")
    res = json.loads(dst.read_text())
    res["subprocess_seconds"] = time.time() - t0
    return res


# --- specs --------------------------------------------------------------------------

def wing_only(spec: ModelSpec, body_drag: bool = False) -> ModelSpec:
    """The spec without tail surfaces and (unless ``body_drag``) without
    fuselage drag, so the rig measures the wings alone."""
    body = spec.body if body_drag else dataclasses.replace(spec.body, CdA=0.0)
    return dataclasses.replace(spec, tail=TailSpec(), body=body)


def with_wing(spec: ModelSpec, **changes) -> ModelSpec:
    """The spec with fields of its (single) wing pair changed."""
    wing = dataclasses.replace(spec.wings[0], **changes)
    return dataclasses.replace(spec, wings=(wing,) + tuple(spec.wings[1:]))


# --- geometry of the stations -------------------------------------------------------

def stations(wing, n_arm: int, n_hand: int, tip_chord_floor: float = 0.04):
    """Spanwise stations (radius from the hinge) and their chords: n_arm
    equal segments from the hinge to the wrist and n_hand to the tip (a
    wing without a wrist uses n_arm + n_hand equal segments). An elliptical
    planform's tip chord (zero) is floored at ``tip_chord_floor`` x the
    root chord (Ptera needs a positive chord)."""
    L = wing.span
    if wing.folds:
        rw = wing.wrist * L
        r = np.concatenate((np.linspace(0.0, rw, n_arm + 1), np.linspace(rw, L, n_hand + 1)[1:]))
    else:
        r = np.linspace(0.0, L, n_arm + n_hand + 1)
    c = np.asarray(wing.chord_at(r), float)
    c = np.maximum(c, tip_chord_floor * float(wing.chord_at(0.0)))
    return r, c


def station_geometry(spec: ModelSpec, cmd: np.ndarray, phases: np.ndarray, fold: np.ndarray,
                     r: np.ndarray, chord: np.ndarray, wing_index: int = 1):
    """Leading points, chord directions and normals (n, M, 3) of one wing
    (default: the right wing of pair 0) at stations ``r`` for phases (n,)
    and fold angles (n,) of that wing, with exactly the kinematics of
    ``WingKinematics.strip_geometry`` (feather axis on the span line, the
    leading edge c/4 ahead of it)."""
    kin = WingKinematics(spec)
    w = wing_index
    wing = spec.wings[kin.pair[w]]
    n = len(phases)
    cmds = np.repeat(np.asarray(cmd, float)[None], n, axis=0)
    amp, offset, bias, feather_amp, beta, _, _, ph = kin.params(phases, cmds)
    amp, offset, bias, feather_amp, beta, ph = (a[:, w] for a in (amp, offset, bias, feather_amp,
                                                                  beta, ph))
    s = kin.side[w]
    phi = offset + amp * np.sin(ph)
    flip = np.tanh(kin.flip_k[w] * np.cos(ph + kin.feather_phase[w])) * kin.flip_norm[w]
    famp = feather_amp * flip
    cp, sp, cb, sb = np.cos(phi), np.sin(phi), np.cos(beta), np.sin(beta)
    z = np.zeros(n)
    span = np.stack((sp * cb, s * cp, sp * sb), -1)
    e_phi = np.stack((cp * cb, -s * sp, cp * sb), -1)
    n_beta = np.stack((-sb, z, cb), -1)
    if kin.deviates:
        eps = -kin.dev_half[w] * np.cos(2.0 * ph + kin.dev_phase[w])
        ce, se = np.cos(eps)[:, None], np.sin(eps)[:, None]
        span, n_beta = ce * span + se * n_beta, ce * n_beta - se * span
    if kin.swept:                       # shoulder sweep: turn the wing frame about body z
        cw, sw = kin._sweep_c[w], kin._sweep_s[w]

        def turn(v):
            return np.stack((cw * v[:, 0] - sw * v[:, 1], sw * v[:, 0] + cw * v[:, 1], v[:, 2]), -1)

        span, e_phi, n_beta = turn(span), turn(e_phi), turn(n_beta)
    x = r / wing.span
    twist = np.radians(wing.twist_root_deg + (wing.twist_tip_deg - wing.twist_root_deg) * x)
    gain = wing.feather_root_gain + (wing.feather_tip_gain - wing.feather_root_gain) * x
    theta = bias[:, None] + twist[None] + gain[None] * famp[:, None]          # (n, M)
    ct, st = np.cos(theta)[..., None], np.sin(theta)[..., None]
    cdir = ct * e_phi[:, None] + st * n_beta[:, None]
    nrm = ct * n_beta[:, None] - st * e_phi[:, None]
    root = kin.root[w]
    if wing.folds and kin.general_fold:
        # General wrist (tilted axis, rest sweep): the engine's own rotation,
        # evaluated for this wing alone.
        rw = kin.wrist_r[w]
        xw = rw / wing.span
        th_w = bias + math.radians(wing.twist_root_deg + (wing.twist_tip_deg - wing.twist_root_deg)
                                   * xw) + (wing.feather_root_gain + (wing.feather_tip_gain
                                                                     - wing.feather_root_gain)
                                            * xw) * famp
        hand = r > rw + 1e-12
        W = kin.n_wings
        sl = (slice(None), slice(w, w + 1))

        def widen(v):        # (n, ...) -> (n, W, ...) with this wing at index w
            out = np.zeros((n, W) + v.shape[1:])
            out[:, w] = v
            return out

        hand_w = np.zeros((W, len(r)), bool)
        hand_w[w] = hand
        cdir_w, nrm_w, hs = kin.fold_hand(widen(span), widen(e_phi), widen(n_beta), widen(th_w),
                                          widen(np.asarray(fold, float)), hand_w,
                                          widen(cdir), widen(nrm))
        cdir, nrm, hand_span = cdir_w[sl][:, 0], nrm_w[sl][:, 0], hs[:, w]
        arm_r = np.minimum(r, rw)
        hand_r = np.maximum(r - rw, 0.0)
        pos = (root + arm_r[None, :, None] * span[:, None] + hand_r[None, :, None]
               * hand_span[:, None])
    elif wing.folds and np.any(fold != 0):
        rw = kin.wrist_r[w]
        xw = rw / wing.span
        th_w = bias + math.radians(wing.twist_root_deg + (wing.twist_tip_deg - wing.twist_root_deg)
                                   * xw) + (wing.feather_root_gain + (wing.feather_tip_gain
                                                                     - wing.feather_root_gain)
                                            * xw) * famp
        k = np.cos(th_w)[:, None] * n_beta - np.sin(th_w)[:, None] * e_phi       # (n, 3)
        a = s * fold
        ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        hand_span = ca * span + sa * cross3(k, span)
        hand = r > rw + 1e-12
        a4 = np.where(hand[None], a[:, None], 0.0)
        c4, s4 = np.cos(a4)[..., None], np.sin(a4)[..., None]
        k4 = k[:, None, :]

        def rotate(v):
            kv = (k4 * v).sum(-1, keepdims=True)
            return v * c4 + cross3(k4, v) * s4 + k4 * kv * (1.0 - c4)

        cdir, nrm = rotate(cdir), rotate(nrm)
        arm_r = np.minimum(r, rw)
        hand_r = np.maximum(r - rw, 0.0)
        pos = (root + arm_r[None, :, None] * span[:, None] + hand_r[None, :, None]
               * hand_span[:, None])
    else:
        pos = root + r[None, :, None] * span[:, None]
    le = pos + 0.25 * chord[None, :, None] * cdir
    return le, cdir, nrm


def periodic_fold(spec: ModelSpec, cmd: np.ndarray, phases_cycle: np.ndarray, freq: float,
                  wing_index: int = 1) -> np.ndarray:
    """Fold angle of one wing over one wingbeat in the periodic state, with
    the engine's rate limit (fold_rate_max_deg_s), sampled at phases."""
    kin = WingKinematics(spec)
    if not kin.folds:
        return np.zeros(len(phases_cycle))
    K = 720
    ph = np.arange(K) * 2 * math.pi / K
    cmds = np.repeat(np.asarray(cmd, float)[None], K, axis=0)
    wanted = kin.fold_target(ph, cmds)[:, wing_index]
    rate = kin.fold_rate[wing_index] / (freq * K)
    psi = wanted[0]
    out = np.zeros(K)
    for _ in range(3):
        for j in range(K):
            psi = psi + np.clip(wanted[j] - psi, -rate, rate)
            out[j] = psi
    return np.interp(np.mod(phases_cycle, 2 * math.pi), np.append(ph, 2 * math.pi),
                     np.append(out, out[0]))


def _camber_hc(spec: ModelSpec) -> float:
    return math.radians(spec.wings[0].camber_deg) / 2.0


def _refs(spec: ModelSpec):
    wing = spec.wings[0]
    s_ref = 2.0 * wing.area
    b_ref = 2.0 * (abs(wing.root[1]) + wing.span)
    return s_ref, b_ref, wing.chord


def _kinematics_record(spec: ModelSpec, cmd: np.ndarray) -> dict:
    wing = spec.wings[0]
    return {
        "freq_hz": float(cmd[C.FREQ]), "stroke_amp_deg": math.degrees(cmd[C.STROKE_AMP]),
        "stroke_offset_deg": math.degrees(cmd[C.STROKE_OFFSET]),
        "stroke_plane_deg": wing.stroke_plane_deg + math.degrees(cmd[C.STROKE_PLANE]),
        "feather_neutral_deg": wing.feather_neutral_deg,
        "feather_bias_deg": math.degrees(cmd[C.FEATHER_BIAS]),
        "feather_amp_deg": math.degrees(cmd[C.FEATHER_AMP]), "flip_sharpness": wing.flip_sharpness,
        "feather_root_gain": wing.feather_root_gain, "feather_tip_gain": wing.feather_tip_gain,
        "twist_root_deg": wing.twist_root_deg, "twist_tip_deg": wing.twist_tip_deg,
        "wrist": wing.wrist, "fold_max_deg": wing.fold_max_deg,
        "fold_deg": math.degrees(cmd[C.FOLD]), "fold_stroke_deg": math.degrees(cmd[C.FOLD_STROKE]),
        "fold_rate_max_deg_s": wing.fold_rate_max_deg_s,
        "root": list(wing.root), "span": wing.span, "chord_mean": wing.chord,
        "taper": wing.taper, "planform": wing.planform, "camber_deg": wing.camber_deg,
        "surface": wing.surface,
    }


def command_array(spec: ModelSpec, command: Command | None) -> np.ndarray:
    return (command or Command()).to_array(spec.defaults)


def carry_through(r, c, le, cd, nr, gap: float = 1e-4):
    """Prepend a station just off the plane of symmetry (|y| = ``gap``)
    that copies the root station: the root section is extended through the
    body, so the two wings meet instead of leaving a gap of 2 x root_y with
    a trailing vortex at each inner edge. Returns (r, c, le, cd, nr, n_new)
    with r of the new station = -(root |y| - gap)."""
    le0 = le[:, :1].copy()
    y0 = abs(float(le0[0, 0, 1]))
    if y0 <= 2 * gap:
        return r, c, le, cd, nr, 0
    le0[..., 1] = -gap
    r = np.concatenate(([-(y0 - gap)], r))
    c = np.concatenate((c[:1], c))
    return (r, c, np.concatenate((le0, le), 1), np.concatenate((cd[:, :1], cd), 1),
            np.concatenate((nr[:, :1], nr), 1), 1)


def _mesh(chordwise, n_seg, per, n_carry, carry_panels=2):
    return {"chordwise": chordwise,
            "spanwise_per_segment": [carry_panels] * n_carry + [per] * n_seg,
            "chordwise_spacing": "uniform", "spanwise_spacing": "uniform"}


def export_flapping(spec: ModelSpec, command: Command | None, speed: float, alpha_deg: float,
                    name: str, steps_per_cycle: int | None = None, cycles: int = 4,
                    chordwise: int = 6, n_arm: int = 4, n_hand: int = 5,
                    panels_per_segment: int = 2, prescribed_wake: bool = True,
                    body_carry: bool = False, split_wrist: bool = False,
                    hand_offset: float = 0.0, fold_table=None) -> dict:
    """Case JSON of the model flapping with ``command`` at ``speed`` and body
    angle of attack ``alpha_deg`` (flight path horizontal in the tunnel).
    ``steps_per_cycle`` default: wake panels about as long as the trailing
    edge panels (Ptera's own rule), at least 40.

    ``split_wrist``: arm and hand become two separate lifting surfaces (two
    Ptera Wings) instead of one lattice with a kinked panel at the wrist;
    the hand's root section is the hand's own section at the wrist, and the
    hand is moved ``hand_offset`` (m) along its upper normal (folded
    feathers lie on top of the arm). With one lattice, an in-plane fold
    swings the hand's trailing edge inboard of the arm's, which folds the
    panel between them over itself (see docs/physics.md, "Ptera on folding
    wings"). ``fold_table``: optional fold angles (rad) at the K phases,
    replacing the engine's periodic fold (e.g. a passive wrist's)."""
    cmd = command_array(spec, command)
    freq = float(cmd[C.FREQ])
    wing = spec.wings[0]
    if steps_per_cycle is None:
        steps_per_cycle = max(40, int(round(speed / freq / (wing.chord / chordwise))))
    K = int(steps_per_cycle)
    ph = np.arange(K) * 2 * math.pi / K
    r, c = stations(wing, n_arm, n_hand)
    if fold_table is None:
        fold = periodic_fold(spec, cmd, ph, freq)
    else:
        ft = np.asarray(fold_table, float)
        fold = np.interp(ph, np.arange(len(ft)) * 2 * math.pi / len(ft), ft, period=2 * math.pi)
    surfaces = None
    if split_wrist:
        if not wing.folds:
            raise ValueError("split_wrist needs a wing with a wrist")
        iw = n_arm
        r = np.insert(r, iw + 1, r[iw] + 1e-9 * wing.span)
        c = np.insert(c, iw + 1, c[iw])
        surfaces = [[0, iw + 1], [iw + 1, len(r)]]
    le, cd, nr = station_geometry(spec, cmd, ph, fold, r, c)
    if split_wrist and hand_offset:
        le[:, surfaces[1][0]:] += hand_offset * nr[:, surfaces[1][0]:]
    n_seg = len(r) - 1
    nc = 0
    if body_carry:
        if split_wrist:
            raise ValueError("body_carry and split_wrist together are not supported")
        r, c, le, cd, nr, nc = carry_through(r, c, le, cd, nr)
    s_ref, b_ref, c_ref = _refs(spec)
    case = {
        "name": name, "mode": "unsteady", "freq": freq,
        "geometry": {"r": r.tolist(), "chord": c.tolist(), "le": le.tolist(),
                     "chord_dir": cd.tolist(), "normal": nr.tolist(),
                     "fold_deg": np.degrees(fold).tolist()},
        "airfoil": {"camber_hc": _camber_hc(spec), "thickness": 0.04},
        "mesh": _mesh(chordwise, n_seg, panels_per_segment, nc),
        "operating": {"speed": speed, "rho": RHO, "nu": NU, "alpha_deg": alpha_deg},
        "run": {"steps_per_cycle": K, "cycles": cycles, "prescribed_wake": prescribed_wake},
        "kinematics": _kinematics_record(spec, cmd),
        "s_ref": s_ref, "b_ref": b_ref, "c_ref": c_ref,
    }
    if nc:
        case["geometry"]["body_carry"] = True
    if surfaces is not None:
        case["geometry"]["surfaces"] = surfaces
        case["geometry"]["hand_offset"] = hand_offset
    return case


def wrist_panel_overlap(case: dict) -> dict:
    """Smallest spanwise extent (m) over the beat of the leading and trailing
    edges of the segment just outboard of the wrist (from the wrist station
    to the first hand station), measured along the arm's span. A negative
    trailing-edge extent means that panel strip is folded over itself (a
    degenerate, self-intersecting vortex ring)."""
    g = case["geometry"]
    kin = case["kinematics"]
    r = np.array(g["r"])
    le = np.array(g["le"])
    cd = np.array(g["chord_dir"])
    ch = np.array(g["chord"])
    te = le - ch[None, :, None] * cd
    iw = int(np.argmin(np.abs(r - kin["wrist"] * kin["span"])))
    s = le[:, iw] - le[:, 0]
    s /= np.linalg.norm(s, axis=1)[:, None]
    out = {}
    for name, P in (("le", le), ("te", te)):
        d = ((P[:, iw + 1] - P[:, iw]) * s).sum(1)
        out[name + "_min"] = float(d.min())
        out[name + "_inverted_steps"] = int((d < 0).sum())
    out["nominal"] = float(r[iw + 1] - r[iw])
    return out


def export_glide(spec: ModelSpec, speed: float, alphas_deg, name: str, chordwise: int = 6,
                 n_arm: int = 4, n_hand: int = 5, panels_per_segment: int = 2,
                 command: Command | None = None, body_carry: bool = False) -> dict:
    """Case JSON of the still, spread wings (glide: freq 0, stroke and feather
    amplitude 0, the model's feather bias) at body angles ``alphas_deg``."""
    cmd = command_array(spec, command or Command(freq=0.0, stroke_amp=0.0, feather_amp=0.0,
                                                 fold=0.0, fold_stroke=0.0))
    wing = spec.wings[0]
    r, c = stations(wing, n_arm, n_hand)
    le, cd, nr = station_geometry(spec, cmd, np.zeros(1), np.zeros(1), r, c)
    n_seg = len(r) - 1
    nc = 0
    if body_carry:
        r, c, le, cd, nr, nc = carry_through(r, c, le, cd, nr)
    s_ref, b_ref, c_ref = _refs(spec)
    case = {
        "name": name, "mode": "steady", "freq": 0.0,
        "geometry": {"r": r.tolist(), "chord": c.tolist(), "le": le.tolist(),
                     "chord_dir": cd.tolist(), "normal": nr.tolist()},
        "airfoil": {"camber_hc": _camber_hc(spec), "thickness": 0.04},
        "mesh": _mesh(chordwise, n_seg, panels_per_segment, nc),
        "operating": {"speed": speed, "rho": RHO, "nu": NU,
                      "alphas_deg": [float(a) for a in alphas_deg]},
        "kinematics": _kinematics_record(spec, cmd),
        "s_ref": s_ref, "b_ref": b_ref, "c_ref": c_ref,
    }
    if nc:
        case["geometry"]["body_carry"] = True
    return case


def export_plate(name: str, semispan: float, chord_root: float, taper: float, mode: str,
                 speed: float, alphas_deg=(), alpha_deg: float = 0.0, heave_amp: float = 0.0,
                 pitch_amp_deg: float = 0.0, pitch_phase_deg: float = 90.0, freq: float = 0.0,
                 steps_per_cycle: int = 40, cycles: int = 4, chordwise: int = 6,
                 n_sections: int = 11, panels_per_segment: int = 2, root_gap: float = 1e-3,
                 pivot: float = 0.25, x_offset: float = 0.0, max_wake_cycles: int = 0) -> dict:
    """Sanity-check geometry: a flat, straight, linearly tapered wing pair
    (root chord ``chord_root``, semi-span ``semispan``, quarter-chord line
    unswept), optionally heaving h = heave_amp sin(2 pi f t) (z up) and
    pitching about ``pivot`` x chord with amplitude ``pitch_amp_deg`` and
    phase lead ``pitch_phase_deg`` over the heave."""
    r = np.linspace(0.0, semispan, n_sections)
    c = chord_root * (1.0 + (taper - 1.0) * r / semispan)
    K = int(steps_per_cycle) if mode == "unsteady" else 1
    ph = np.arange(K) * 2 * math.pi / K
    h = heave_amp * np.sin(ph)
    th = math.radians(pitch_amp_deg) * np.sin(ph + math.radians(pitch_phase_deg))
    cd = np.stack((np.cos(th), 0 * th, np.sin(th)), -1)          # nose up for th > 0
    nr = np.stack((-np.sin(th), 0 * th, np.cos(th)), -1)
    axis_x = -(pivot - 0.25) * c                                  # pivot behind the c/4 line
    pos = np.zeros((K, len(r), 3))
    pos[..., 1] = -(root_gap + r)[None]
    pos[..., 2] = h[:, None]
    pos[..., 0] = axis_x[None] + x_offset
    le = pos + pivot * c[None, :, None] * cd[:, None, :]
    s_ref = 2 * semispan * chord_root * (1 + taper) / 2
    case = {
        "name": name, "mode": mode, "freq": freq,
        "geometry": {"r": r.tolist(), "chord": c.tolist(), "le": le.tolist(),
                     "chord_dir": np.repeat(cd[:, None], len(r), 1).tolist(),
                     "normal": np.repeat(nr[:, None], len(r), 1).tolist()},
        "airfoil": {"camber_hc": 0.0, "thickness": 0.04},
        "mesh": _mesh(chordwise, len(r) - 1, panels_per_segment, 0),
        "operating": {"speed": speed, "rho": RHO, "nu": NU, "alpha_deg": alpha_deg,
                      "alphas_deg": [float(a) for a in alphas_deg]},
        "run": {"steps_per_cycle": K, "cycles": cycles, "prescribed_wake": True,
                "max_wake_cycles": max_wake_cycles},
        "kinematics": {"heave_amp": heave_amp, "x_offset": x_offset, "pitch_amp_deg": pitch_amp_deg,
                       "pitch_phase_deg": pitch_phase_deg, "pivot": pivot, "taper": taper},
        "s_ref": s_ref, "b_ref": 2 * (semispan + root_gap), "c_ref": chord_root * (1 + taper) / 2,
    }
    return case


# --- our side: the same case in the wing-only rig ------------------------------------

@dataclasses.dataclass
class RigResult:
    phase: np.ndarray          # (K,) wingbeat phase of each sample of the last cycles
    force: np.ndarray          # (K, 3) wing force, body frame (N), phase-averaged
    moment: np.ndarray         # (K, 3) wing moment about the CoM, body frame (N m)
    power: np.ndarray          # (K,) counted power (clipped as the engine counts it), W
    power_net: np.ndarray      # (K,) unclipped aerodynamic power, W
    alpha_range_deg: np.ndarray    # (S, 2) min / max effective angle per strip of the right wing
    alpha_hist_deg: np.ndarray     # (K, S) effective angle (camber-shifted) of the right wing
    strip_r: np.ndarray        # (S,)
    induced: np.ndarray        # (3,) mean induced velocity (body frame)
    seconds: float


def ours_flapping(spec: ModelSpec, command: Command | None, speed: float, alpha_deg: float,
                  aero_model, steps_per_cycle: int = 400, settle_cycles: int = 4,
                  avg_cycles: int = 2, induced: bool = True, fold_table=None) -> RigResult:
    """Our model (``aero_model``: "quasi_steady", "unsteady" or an
    AeroOptions; use :data:`UNSTEADY_AERO` for aerodynamics only) on the
    wings alone (no tail, no fuselage drag), body fixed in a uniform stream
    at ``speed`` and angle of attack ``alpha_deg``, momentum inflow on. The
    engine's own kinematics, aerodynamics and induced flow are called step
    by step (as ``Simulation`` does, without the actuator filter and the
    governor). The last ``avg_cycles`` cycles are phase-averaged onto
    ``steps_per_cycle`` samples starting at phase 0. ``fold_table``: fold
    angles (rad) at equal phase steps over one beat, replacing the engine's
    periodic fold (both wings)."""
    t0 = time.time()
    spec2 = wing_only(spec)
    kin = WingKinematics(spec2)
    cmd = command_array(spec2, command)
    freq = float(cmd[C.FREQ])
    K = int(steps_per_cycle)
    dt = 1.0 / (freq * K)
    opts = resolve_aero_model(aero_model)
    a_model = make_aero(spec2, kin, opts, dt)
    twin = make_aero(spec2, kin, opts, dt)
    flow = InducedFlow(spec2, kin) if induced else None
    a = math.radians(alpha_deg)
    air = np.array([-speed * math.cos(a), 0.0, speed * math.sin(a)])   # air relative to body
    n_cyc = settle_cycles + avg_cycles
    n = n_cyc * K
    ph = 2 * math.pi * freq * dt * np.arange(-2, n)
    cmds = np.repeat(cmd[None], len(ph), 0)
    fold = np.zeros((len(ph), kin.n_wings))
    for w in range(kin.n_wings):
        if fold_table is None:
            fold[:, w] = periodic_fold(spec2, cmd, ph, freq, w)
        else:       # a given fold history over one beat (rad), e.g. a passive wrist's
            ft = np.asarray(fold_table, float)
            fold[:, w] = np.interp(np.mod(ph, 2 * math.pi), np.arange(len(ft)) * 2 * math.pi
                                   / len(ft), ft, period=2 * math.pi)
    geo = kin.strip_geometry(ph, cmds, fold)
    unsteady = hasattr(a_model, "prime")
    if unsteady:
        g2 = {k: geo[k][0] for k in ("chord", "normal", "pos")}
        g1 = {k: geo[k][1] for k in ("chord", "normal", "pos")}
        a_model.prime(g2, g1)
        twin.prime(g2, g1)
    pos_all = geo["pos"]
    x = np.zeros(10)
    x[:3] = air
    x[6] = 1.0
    N = kin.n_wings * kin.n_strips
    S = kin.n_strips
    F = np.zeros((n, 3))
    Mo = np.zeros((n, 3))
    P = np.zeros(n)
    Pn = np.zeros(n)
    alph = np.zeros((n, S))
    vind = np.zeros(3)
    camber = np.radians(spec2.wings[0].camber_deg)
    chunk = max(1, K // 20)
    for start in range(0, n, chunk):
        sl = slice(start + 2, min(n, start + chunk) + 2)
        m = sl.stop - sl.start
        vel = (pos_all[sl] - pos_all[sl.start - 1:sl.stop - 1]) / dt
        args = (geo["chord"][sl], geo["normal"][sl], pos_all[sl], vel, geo["area_factor"][sl],
                np.zeros((m, 2)), np.ones(m))
        plan = a_model.prepare(*args)
        plan_b = twin.prepare(*args)
        plan_b = dataclasses.replace(plan_b, power=-plan_b.power)
        if flow is not None:
            amp = kin.params(ph[sl.stop - 1], cmd)[0]
            flow.set_geometry(amp, fold[sl.stop - 1], freq, air, dt)
        for k in range(m):
            i = start + k
            u = plan.velocity[k] @ x
            uc, un = u[S:2 * S], u[N + S:N + 2 * S]           # right wing of pair 0
            alph[i] = np.degrees(np.arctan2(un, -uc)) + math.degrees(camber)
            wrench, p, wf = a_model.wrench(plan, k, x, dt)
            _, pb, _ = twin.wrench(plan_b, k, x, dt)
            if flow is not None:
                x[7:] = flow.update(wf, x[:3], dt)
            F[i], Mo[i], P[i], Pn[i] = wf, wrench[3:6], p, p - pb
            if i >= settle_cycles * K:
                vind += x[7:]
    last = slice(settle_cycles * K, n)

    def fold_avg(v):
        return v[last].reshape((avg_cycles, K) + v.shape[1:]).mean(0)

    al = alph[last]
    return RigResult(phase=np.arange(K) * 2 * math.pi / K, force=fold_avg(F), moment=fold_avg(Mo),
                     power=fold_avg(P), power_net=fold_avg(Pn),
                     alpha_range_deg=np.stack((al.min(0), al.max(0)), -1),
                     alpha_hist_deg=fold_avg(alph), strip_r=kin.strip_r[1].copy(),
                     induced=vind / (avg_cycles * K), seconds=time.time() - t0)


def ours_glide(spec: ModelSpec, speed: float, alpha_deg: float, aero_model,
               steps: int = 600, dt: float = 1e-3, induced: bool = True, strips: bool = False):
    """Our model on the still, spread wings alone (no tail, no fuselage) at
    body angle ``alpha_deg``: (force (3,), moment (3,), induced velocity
    (3,)) after ``steps`` physics steps (the induced flow and lags settle);
    with ``strips`` also the force of every strip of the right wing (S, 3),
    the strip radii and areas."""
    return _ours_static(spec, speed, alpha_deg, aero_model, steps, dt, induced, strips)


def _ours_static(spec, speed, alpha_deg, aero_model, steps, dt, induced, strips):
    spec2 = wing_only(spec)
    kin = WingKinematics(spec2)
    cmd = command_array(spec2, Command(freq=0.0, stroke_amp=0.0, feather_amp=0.0, fold=0.0,
                                       fold_stroke=0.0))
    opts = resolve_aero_model(aero_model)
    model = make_aero(spec2, kin, opts, dt)
    flow = InducedFlow(spec2, kin) if induced else None
    a = math.radians(alpha_deg)
    air = np.array([-speed * math.cos(a), 0.0, speed * math.sin(a)])
    ph = np.zeros(3)
    geo = kin.strip_geometry(ph, np.repeat(cmd[None], 3, 0), np.zeros((3, kin.n_wings)))
    g = {k: geo[k][:1] for k in geo}
    if hasattr(model, "prime"):
        one = {k: geo[k][0] for k in ("chord", "normal", "pos")}
        model.prime(one, one)
    plan = model.prepare(g["chord"], g["normal"], g["pos"], np.zeros_like(g["pos"]),
                         g["area_factor"], np.zeros((1, 2)), np.ones(1))
    if flow is not None:
        flow.set_geometry(np.zeros(kin.n_wings), np.zeros(kin.n_wings), 0.0, air, dt)
    x = np.zeros(10)
    x[:3] = air
    x[6] = 1.0
    for _ in range(steps):
        wrench, _, wf = model.wrench(plan, 0, x, dt)
        if flow is not None:
            x[7:] = flow.update(wf, x[:3], dt)
    out = (wf.copy(), wrench[3:6].copy(), x[7:].copy())
    if not strips:
        return out
    # Force of each strip of the right wing in the settled state: the plan's
    # area row masked to that strip (steady state, so the extra calls do not
    # change the lag states).
    S, N = kin.n_strips, kin.n_wings * kin.n_strips
    per = np.zeros((S, 3))
    for j in range(S):
        mask = np.zeros_like(plan.area)
        for base in range(0, plan.area.shape[1], N):
            if base + S + j < plan.area.shape[1]:
                mask[:, base + S + j] = plan.area[:, base + S + j]
        _, _, fj = model.wrench(dataclasses.replace(plan, area=mask), 0, x, dt)
        per[j] = fj
    return out + (per, kin.strip_r[1].copy(), kin.strip_area[1].copy())


def lift_drag(force, alpha_deg):
    """(lift, drag) of a body-frame force at body angle of attack alpha (the
    flight path horizontal): lift up, drag backwards."""
    a = math.radians(alpha_deg)
    f = np.asarray(force, float)
    lift = f[..., 0] * math.sin(a) + f[..., 2] * math.cos(a)
    drag = -(f[..., 0] * math.cos(a) - f[..., 2] * math.sin(a))
    return lift, drag


def profile_drag(spec: ModelSpec, speed: float, rule: str = "unsteady", n: int = 64) -> float:
    """Profile (skin-friction) drag of both wings, spread, at ``speed``:
    sum of 1/2 rho V^2 c dr CD0, with CD0 = the yaml's CD0 ("quasi_steady")
    or max(CD0, 2.656 / sqrt(Re)) per station (our unsteady model's rule)."""
    wing = spec.wings[0]
    r = (np.arange(n) + 0.5) / n * wing.span
    c = np.asarray(wing.chord_at(r))
    dr = wing.span / n
    cd0 = spec.aero.CD0 if wing.CD0 is None else wing.CD0
    if rule == "unsteady":
        cd = np.maximum(cd0, 2.656 / np.sqrt(speed * c / NU))
    else:
        cd = np.full(n, cd0)
    return float(2 * (0.5 * RHO * speed ** 2 * c * dr * cd).sum())


def body_drag(spec: ModelSpec, speed: float) -> float:
    return 0.5 * RHO * spec.body.CdA * speed ** 2


# --- analytic references for the sanity checks -------------------------------------

def lifting_line(aspect_ratio: float, taper: float, n: int = 60, a0: float = 2 * math.pi):
    """Prandtl lifting line (Glauert's series, ``n`` odd terms collocated)
    for a straight, untwisted, linearly tapered wing: (lift-curve slope per
    rad, span efficiency e)."""
    th = (np.arange(1, n + 1) - 0.5) * math.pi / (2 * n)      # half span, 0 < th < pi/2
    eta = np.cos(th)                                          # |2y/b|
    c = 2.0 / (1 + taper) * (1 + (taper - 1) * eta)           # chord / mean chord
    k = np.arange(1, 2 * n, 2)                                # odd terms
    mu = c * a0 / (4 * aspect_ratio)                          # c a0 / (4 b), b = AR c_mean
    Amat = np.sin(np.outer(th, k)) * (mu[:, None] * k[None] + np.sin(th)[:, None])
    A = np.linalg.solve(Amat, mu * np.sin(th))                # per unit alpha
    cl_a = math.pi * aspect_ratio * A[0]
    delta = float((k[1:] * (A[1:] / A[0]) ** 2).sum())
    return cl_a, 1.0 / (1.0 + delta)


def helmbold(aspect_ratio: float, a0: float = 2 * math.pi) -> float:
    """Helmbold's lift-curve slope (per rad) of a straight wing."""
    k = a0 / (math.pi * aspect_ratio)
    return a0 / (math.sqrt(1 + k * k) + k)


def theodorsen_heave_lift(k: float, speed: float, chord: float, h0: float, rho: float = RHO):
    """Complex amplitude of the 2-D lift per unit span (up) of a thin plate
    heaving z = h0 sin(omega t) (z up; the result multiplies exp(i omega t)
    with sin = Im): non-circulatory plus circulatory (Theodorsen 1935)."""
    from ..aero_validation import theodorsen
    b = chord / 2
    om = k * speed / b
    Ck = theodorsen(k)
    zdot = 1j * om * h0
    zddot = -om * om * h0
    return math.pi * rho * b * b * (-zddot) + 2 * math.pi * rho * speed * b * Ck * (-zdot)


__all__ = ["find_ptera_python", "run_ptera", "export_flapping", "export_glide", "export_plate",
           "ours_flapping", "ours_glide", "wing_only", "with_wing", "station_geometry",
           "stations", "periodic_fold", "lift_drag", "profile_drag", "body_drag",
           "UNSTEADY_AERO", "RigResult", "ENV_VAR", "lifting_line", "helmbold",
           "theodorsen_heave_lift"]
