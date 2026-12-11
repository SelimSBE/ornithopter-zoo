"""Prescribed wing kinematics and attitude helpers.

Wings are massless and move exactly as commanded. For each wing (side s = +1
left, -1 right; everything in the body frame, x forward, y left, z up):

* stroke plane, angle beta:  t = (cos b, 0, sin b)   in-plane "forward/up" axis
                             n = (-sin b, 0, cos b)  stroke-plane normal
  beta = 0: horizontal stroke plane (hummingbird hover, wings sweep fore/aft).
  beta = 90 deg: wings beat up and down (bird).
* stroke angle  phi(t) = phi0 + Phi * sin(phase + pair_phase_offset)
* span direction    s_hat = cos(phi) * s*y + sin(phi) * t
  sweep direction   e_phi = -sin(phi) * s*y + cos(phi) * t   (d s_hat / d phi)
  so phi > 0 swings the tips towards +t (forward, or up) on BOTH sides.
* feather angle theta(t) = theta0 + theta_amp * tanh(k cos(. + chi)) / tanh(k), chi =
  ``feather_phase_deg`` (default 0; > 0: the flip leads the stroke)
  chord direction (trailing -> leading edge)  c_hat = cos(theta) e_phi + sin(theta) n
  wing normal                                 n_hat = cos(theta) n - sin(theta) e_phi
  (n_hat = s * (c_hat x s_hat): the left and right wings are exact mirror
  images, so symmetric commands produce no side force, roll or yaw.)

  Hummingbird hover: theta0 = 90 deg, theta_amp = -(90 deg - alpha_mid): the
  chord points along the sweep direction, leading edge raised by alpha_mid,
  and flips at each stroke reversal.
  Bird: theta0 = -90 deg + incidence (chord along +x), theta_amp = twist.

Wing mechanisms (all optional, see docs/physics.md "Wing mechanisms"):

* Spanwise twist: strip j at r = rho * span has its own feather angle
  theta_j = theta_bias + twist(rho) + gain(rho) * theta_amp * flip(phase),
  twist and gain linear from root to tip (``twist_root/tip_deg``,
  ``feather_root/tip_gain``). Strips still sit on the span axis, so twisting
  moves no strip point.
* Stroke deviation: the span axis leaves the stroke plane by
  eps = -(E/2) cos(2 ph + psi) (``stroke_deviation_deg`` E peak-to-peak,
  ``stroke_deviation_phase_deg`` psi): s_hat' = cos(eps) s_hat + sin(eps) n,
  n' = cos(eps) n - sin(eps) s_hat, the whole wing rotating about e_phi.
  psi = 0 is the "U-shaped" tip path of hovering insects (Fry et al. 2005):
  up at both reversals, down at mid-stroke.
* Wrist fold: the wing is an arm (0 <= r <= r_w) and a hand (r_w < r <= span).
  A fold angle psi rotates the hand about the wrist, about the arm's normal at
  the wrist, sweeping it back towards the trailing edge:
  s_hand = cos(psi) s_hat - sin(psi) c_wrist. The hand strips (their chord
  and normal too) rotate rigidly with it, and their exposed area is
  multiplied by cos(psi) (the folded hand slides over / under the arm).
  Positions follow exactly, so the motion of the hand strips is seen by the
  aerodynamics and paid for in the power (finite differences in ``sim.py``).
  Per wing psi = fold + s*fold_diff/2 + fold_stroke*(1 + cos(ph))/2, clipped to
  [0, fold_max] of the pair (and rate-limited by the engine); fold_stroke
  peaks at ph = 0, where the stroke angle increases fastest (mid-upstroke for
  a bird with a 90 deg stroke plane).
* General wrist (optional wing keys; all defaults reproduce the fold above
  exactly, see ``fold_hand``): the spread hand may be swept back in the wing
  plane by ``hand_sweep_deg``; the fold then turns the hand's span s1 towards
  d1 = -(cos(tilt) c1 + sin(tilt) n_w) about k = s1 x d1, with tilt =
  ``fold_axis_tilt_deg`` (0: back in the wing plane, as above; 90: down
  below the wing about the chord line, like a bird's flexed hand on the
  upstroke). ``fold_overlap`` (0..1) scales the area lost:
  1 - overlap (1 - cos psi). ``fold_profile`` "cosine" (above), "plateau"
  (folded over ``fold_duty`` of the beat, edge sharpness
  ``fold_sharpness``) or "table" (``fold_table``, fractions 0..1 at equal
  phase steps), all shifted by ``fold_phase_deg``.

* Shoulder sweep (optional wing key ``shoulder_sweep_deg``, default 0): the
  whole wing frame (s_hat, e_phi, n, hence chord and normal) is turned about
  the body z axis through the hinge by -s * sweep, so sweep > 0 brings both
  tips forward (lift ahead of the CoM, a pitch-trim means). Default 0 leaves
  every vector untouched.

(s_hat, c_hat, n_hat) is an orthonormal triad per strip; the aerodynamics need
these vectors plus the strip positions and areas, see ``aero.py``.
"""

from __future__ import annotations

import math

import numpy as np

from .controller import COMMAND_FIELDS, CommandIndex as C
from .spec import ModelSpec

def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a x b over the last axis (faster than np.cross for small arrays)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out



#: Number of per-wing parameters mixed from the command vector.
N_PARAMS = 7   # amplitude, offset, feather bias, feather amplitude, stroke plane, fold, fold_stroke


class WingKinematics:
    """Per-wing constants and the command -> wing-geometry mapping.

    Wings are ordered [pair0-left, pair0-right, pair1-left, pair1-right]; each
    wing has ``n_strips`` strips, ordered root to tip.
    """

    def __init__(self, spec: ModelSpec):
        n_strips = spec.strips
        side, pair_sign, pair, root, beta0, offset, neutral, k = [], [], [], [], [], [], [], []
        span, area, cd0, r_mid, rho_mid, wrist_r, fold_max, fold_rate = [], [], [], [], [], [], [], []
        fphase, shoulder = [], []
        twist, gain, hand, dev, dev_phase = [], [], [], [], []
        tilt, sweep, overlap, profile = [], [], [], []
        two_pairs = len(spec.wings) == 2
        for p, wing in enumerate(spec.wings):
            # Strip layout: N equal strips, or, with a wrist, n_a equal arm strips
            # and n_h equal hand strips so that the joint is a strip boundary.
            L = wing.span
            if wing.folds:
                n_a = min(max(round(wing.wrist * n_strips), 1), n_strips - 1)
                rw = wing.wrist * L
                edges = np.concatenate((np.linspace(0.0, rw, n_a + 1),
                                        np.linspace(rw, L, n_strips - n_a + 1)[1:]))
            else:
                rw = L
                edges = np.linspace(0.0, L, n_strips + 1)
            r = 0.5 * (edges[1:] + edges[:-1])
            dr = np.diff(edges)
            x = r / L
            for s in (1.0, -1.0):
                side.append(s)
                pair.append(p)
                # fore_aft_amp_diff: +diff/2 on the front pair, -diff/2 on the rear.
                pair_sign.append((1.0 if p == 0 else -1.0) if two_pairs else 0.0)
                root.append((wing.root[0], s * wing.root[1], wing.root[2]))
                beta0.append(math.radians(wing.stroke_plane_deg))
                offset.append(math.radians(wing.phase_offset_deg))
                neutral.append(math.radians(wing.feather_neutral_deg))
                k.append(wing.flip_sharpness)
                fphase.append(math.radians(wing.feather_phase_deg))
                shoulder.append(math.radians(wing.shoulder_sweep_deg))
                span.append(L)
                r_mid.append(r)
                rho_mid.append(x)
                # Midpoint rule: exact for the area of a linear planform.
                area.append(wing.chord_at(r) * dr)
                cd0.append(spec.aero.CD0 if wing.CD0 is None else wing.CD0)
                wrist_r.append(rw)
                hand.append(r > rw)
                fold_max.append(math.radians(wing.fold_max_deg) if wing.folds else 0.0)
                fold_rate.append(math.radians(wing.fold_rate_max_deg_s))
                twist.append(np.radians(wing.twist_root_deg
                                        + (wing.twist_tip_deg - wing.twist_root_deg) * x))
                gain.append(wing.feather_root_gain
                            + (wing.feather_tip_gain - wing.feather_root_gain) * x)
                dev.append(0.5 * math.radians(wing.stroke_deviation_deg))
                dev_phase.append(math.radians(wing.stroke_deviation_phase_deg))
                general = wing.wrist is not None
                tilt.append(math.radians(wing.fold_axis_tilt_deg) if general else 0.0)
                sweep.append(math.radians(wing.hand_sweep_deg) if general else 0.0)
                overlap.append(wing.fold_overlap if general else 1.0)
                profile.append((wing.fold_profile, math.radians(wing.fold_phase_deg),
                                wing.fold_duty, wing.fold_sharpness,
                                None if wing.fold_table is None
                                else np.asarray(wing.fold_table, float)))

        self.n_wings = len(side)
        self.n_strips = n_strips
        self.side = np.array(side)
        self.pair = np.array(pair)
        self.pair_sign = np.array(pair_sign)
        self.root = np.array(root)                   # (W, 3) hinge positions
        self.beta0 = np.array(beta0)
        self.phase_offset = np.array(offset)
        self.feather_neutral = np.array(neutral)
        self.flip_k = np.array(k)
        self.flip_norm = 1.0 / np.tanh(self.flip_k)
        self.feather_phase = np.array(fphase)       # (W,) lead of the flip over the stroke
        self.span = np.array(span)                   # (W,) wing length (unfolded)
        self.strip_r = np.array(r_mid)               # (W, S) strip radius along the unfolded span
        self.strip_rho = np.array(rho_mid)           # (W, S) r / span
        self.strip_area = np.array(area)             # (W, S) chord * dr (unfolded)
        self.strip_chord_len = np.array([spec.wings[p].chord_at(r)
                                         for p, r in zip(pair, r_mid)])  # (W, S) local chord (m)
        self.cd0 = np.array(cd0)[:, None]            # (W, 1)
        self.wrist_r = np.array(wrist_r)             # (W,) = span without a wrist
        self.hand = np.array(hand)                   # (W, S) strips outboard of the wrist
        self.fold_max = np.array(fold_max)           # (W,) rad, 0 = no wrist
        self.fold_rate = np.array(fold_rate)         # (W,) rad/s
        self.folds = bool(np.any(self.fold_max > 0))
        self.twist = np.array(twist)                 # (W, S) static twist (rad)
        self.gain = np.array(gain)                   # (W, S) feather-amplitude gain
        self.twisted = bool(np.any(self.twist != 0) or np.any(self.gain != 1.0))
        self.dev_half = np.array(dev)                # (W,) half the peak-to-peak deviation (rad)
        self.dev_phase = np.array(dev_phase)         # (W,)
        self.deviates = bool(np.any(self.dev_half > 0))
        # Shoulder sweep: the whole wing frame turned about body z through the
        # hinge by -side * sweep (> 0: tips forward on both sides).
        self.shoulder_sweep = np.array(shoulder)    # (W,) rad
        self.swept = bool(np.any(self.shoulder_sweep != 0))
        self._sweep_c = np.cos(self.shoulder_sweep)
        self._sweep_s = -self.side * np.sin(self.shoulder_sweep)
        self.stroke_amp_max = math.radians(spec.limits.stroke_amp_max_deg)
        # Twist and gain at the wrist (fold axis), per wing.
        xw = self.wrist_r / self.span
        self.twist_wrist = np.array([np.interp(a, b, t) if b.size > 1 else t[0]
                                     for a, b, t in zip(xw, self.strip_rho, self.twist)])
        self.gain_wrist = np.array([np.interp(a, b, g) if b.size > 1 else g[0]
                                    for a, b, g in zip(xw, self.strip_rho, self.gain)])
        hand_len = self.span - self.wrist_r
        self.hand_len = hand_len                     # (W,)
        # General wrist (docs/physics.md "Wrist geometry and fold schedule").
        self.fold_tilt = np.array(tilt)              # (W,) rad, 0 = sweep in the wing plane
        self.hand_sweep = np.array(sweep)            # (W,) rad, built-in rest sweep
        self.fold_overlap = np.array(overlap)        # (W,) exposed hand area 1 - ov (1 - cos)
        self.general_fold = bool(np.any(self.fold_tilt != 0) or np.any(self.hand_sweep != 0))
        self.fold_profiles = profile                 # per wing: (kind, phase, duty, k, table)
        self.default_profile = all(p[0] == "cosine" and p[1] == 0.0 for p in profile)

        # The per-wing parameters (stroke amplitude, stroke offset, feather
        # bias, feather amplitude, stroke plane angle, fold, fold_stroke) are
        # linear in the command vector:  params = cmd @ mix + mix_offset.
        # "_diff" fields go +1/2 to the left wing and -1/2 to the right one;
        # fore_aft_amp_diff goes +1/2 to the front pair and -1/2 to the rear.
        n_w = self.n_wings
        half = 0.5 * self.side
        mix = np.zeros((len(COMMAND_FIELDS), N_PARAMS, n_w))
        mix[C.STROKE_AMP, 0] = 1.0
        mix[C.STROKE_AMP_DIFF, 0] = half
        mix[C.FORE_AFT_AMP_DIFF, 0] = 0.5 * self.pair_sign
        mix[C.STROKE_OFFSET, 1] = 1.0
        mix[C.STROKE_OFFSET_DIFF, 1] = half
        mix[C.FEATHER_BIAS, 2] = 1.0
        mix[C.FEATHER_BIAS_DIFF, 2] = half
        mix[C.FEATHER_AMP, 3] = 1.0
        mix[C.FEATHER_AMP_DIFF, 3] = half
        mix[C.STROKE_PLANE, 4] = 1.0
        mix[C.FOLD, 5] = 1.0
        mix[C.FOLD_DIFF, 5] = half
        mix[C.FOLD_STROKE, 6] = 1.0
        self.mix = mix.reshape(len(COMMAND_FIELDS), N_PARAMS * n_w)
        mix_offset = np.zeros((N_PARAMS, n_w))
        mix_offset[2] = self.feather_neutral
        mix_offset[4] = self.beta0
        self.mix_offset = mix_offset.ravel()

    # --- wing-level angles (the "reference" plate, as before the mechanisms) -----
    def params(self, phase, cmd: np.ndarray):
        """Per-wing parameters and phase: (amp, offset, bias, feather_amp,
        beta, fold, fold_stroke, ph), each (..., W)."""
        params = cmd @ self.mix + self.mix_offset
        out = params.reshape(params.shape[:-1] + (N_PARAMS, self.n_wings)).swapaxes(0, -2) \
            if params.ndim > 1 else params.reshape(N_PARAMS, self.n_wings)
        amp, offset, bias, feather_amp, beta, fold, fold_stroke = out
        amp = np.minimum(np.maximum(amp, 0.0), self.stroke_amp_max)
        ph = np.asarray(phase)[..., None] + self.phase_offset
        return amp, offset, bias, feather_amp, beta, fold, fold_stroke, ph

    def angles(self, phase, cmd: np.ndarray):
        """Stroke angle phi, (reference) feather angle theta and stroke-plane
        angle beta of every wing, given the wingbeat phase and the (filtered)
        command. theta is the commanded angle without spanwise twist (gain 1).

        Vectorised over time: ``phase`` (n,) and ``cmd`` (n, n_fields) give
        (n, W) arrays; a scalar phase and a (n_fields,) command give (W,).
        """
        amp, offset, bias, feather_amp, beta, _, _, ph = self.params(phase, cmd)
        phi = offset + amp * np.sin(ph)
        theta = bias + feather_amp * (np.tanh(self.flip_k * np.cos(ph + self.feather_phase))
                                      * self.flip_norm)
        return phi, theta, beta

    def fold_target(self, phase, cmd: np.ndarray) -> np.ndarray:
        """Wanted fold angle of every wing (before the engine's rate limit):
        fold + s fold_diff/2 + fold_stroke (1 + cos ph)/2, in [0, fold_max]."""
        _, _, _, _, _, fold, fold_stroke, ph = self.params(phase, cmd)
        if self.default_profile:
            psi = fold + fold_stroke * 0.5 * (1.0 + np.cos(ph))
        else:
            psi = fold + fold_stroke * self.fold_shape(ph)
        return np.minimum(np.maximum(psi, 0.0), self.fold_max)

    def fold_shape(self, ph) -> np.ndarray:
        """Fraction (0..1) of ``fold_stroke`` applied at wingbeat phases ``ph``
        (..., W), per wing, from its ``fold_profile``:

        * "cosine": (1 + cos(ph - ph0)) / 2 (the default, ph0 = 0);
        * "plateau": (tanh(k x) - tanh(k x_min)) / (tanh(k x_max) - tanh(k x_min)),
          x = cos(ph - ph0) - cos(pi duty): folded over about the fraction
          ``fold_duty`` of the beat, edges of sharpness k = ``fold_sharpness``;
        * "table": periodic linear interpolation of ``fold_table`` (equal
          phase steps from ph0).
        """
        ph = np.asarray(ph, float)
        out = np.empty(np.shape(ph))
        for w, (kind, ph0, duty, k, table) in enumerate(self.fold_profiles):
            p = ph[..., w] - ph0
            if kind == "plateau":
                c0 = math.cos(math.pi * duty)
                lo, hi = math.tanh(k * (-1.0 - c0)), math.tanh(k * (1.0 - c0))
                out[..., w] = (np.tanh(k * (np.cos(p) - c0)) - lo) / (hi - lo)
            elif kind == "table":
                n = len(table)
                u = np.mod(p, 2.0 * math.pi) / (2.0 * math.pi) * n
                i = np.floor(u).astype(int) % n
                f = u - np.floor(u)
                out[..., w] = table[i] * (1.0 - f) + table[(i + 1) % n] * f
            else:
                out[..., w] = 0.5 * (1.0 + np.cos(p))
        return out

    def frames(self, phi: np.ndarray, theta: np.ndarray, beta: np.ndarray):
        """Span, chord and normal unit vectors of every wing, each (..., W, 3)."""
        (cp, ct, cb), (sp, st, sb) = np.cos((phi, theta, beta)), np.sin((phi, theta, beta))
        s = self.side
        ct_cp, st_cp = ct * cp, st * cp
        # Expanded forms of the definitions in the module docstring, written
        # into one (..., W, 3 vectors, 3 components) array.
        triad = np.empty(np.shape(phi) + (3, 3))
        triad[..., 0, 0] = sp * cb
        triad[..., 0, 1] = s * cp
        triad[..., 0, 2] = sp * sb
        triad[..., 1, 0] = ct_cp * cb - st * sb
        triad[..., 1, 1] = -s * ct * sp
        triad[..., 1, 2] = ct_cp * sb + st * cb
        triad[..., 2, 0] = -ct * sb - st_cp * cb
        triad[..., 2, 1] = s * st * sp
        triad[..., 2, 2] = ct * cb - st_cp * sb
        if self.swept:
            triad = self.sweep_rotate(triad.swapaxes(-3, -2)).swapaxes(-3, -2)
        return triad[..., 0, :], triad[..., 1, :], triad[..., 2, :]

    def sweep_rotate(self, v: np.ndarray) -> np.ndarray:
        """Turn body-frame vectors (..., W, 3) of every wing about body z by
        its shoulder sweep (-side * shoulder_sweep_deg)."""
        c, s = self._sweep_c, self._sweep_s
        x, y = v[..., 0], v[..., 1]
        out = np.array(v, dtype=float, copy=True)
        out[..., 0] = c * x - s * y
        out[..., 1] = s * x + c * y
        return out

    # --- strip geometry ------------------------------------------------------------
    def strip_geometry(self, phase, cmd: np.ndarray, fold: np.ndarray, stroke=None):
        """Geometry of every strip for n time steps.

        Args:
            phase: (n,) wingbeat phases; cmd: (n, n_fields) filtered commands;
            fold: (n, W) fold angle of every wing (already rate-limited);
            stroke: optional (n, W) stroke angles replacing offset + amp sin(ph)
                (any flap waveform, e.g. a crank-rocker's; the feathering
                still follows the phase).

        Returns a dict of arrays: ``chord``, ``normal``, ``pos`` (n, W, S, 3)
        strip chord/normal unit vectors and positions (body frame, from the
        CoM); ``area_factor`` (n, W, S) exposed-area factor (cos(fold) on the
        hand, 1 on the arm); ``span`` / ``chord_ref`` (n, W, 3) the arm's span
        direction and reference chord (no twist); ``hand_span`` (n, W, 3);
        ``wrist`` (n, W, 3) wrist positions.
        """
        amp, offset, bias, feather_amp, beta, _, _, ph = self.params(phase, cmd)
        phi = offset + amp * np.sin(ph) if stroke is None else np.asarray(stroke, float)
        flip = np.tanh(self.flip_k * np.cos(ph + self.feather_phase)) * self.flip_norm
        famp = feather_amp * flip                                    # (n, W)
        theta_ref = bias + famp
        cp, sp, cb, sb = np.cos(phi), np.sin(phi), np.cos(beta), np.sin(beta)
        s = self.side
        n_t = np.shape(phi)
        span = np.empty(n_t + (3,))
        span[..., 0] = sp * cb
        span[..., 1] = s * cp
        span[..., 2] = sp * sb
        e_phi = np.empty(n_t + (3,))
        e_phi[..., 0] = cp * cb
        e_phi[..., 1] = -s * sp
        e_phi[..., 2] = cp * sb
        n_beta = np.zeros(n_t + (3,))
        n_beta[..., 0] = -sb
        n_beta[..., 2] = cb
        if self.deviates:
            eps = -self.dev_half * np.cos(2.0 * ph + self.dev_phase)    # (n, W)
            ce, se = np.cos(eps)[..., None], np.sin(eps)[..., None]
            span, n_beta = ce * span + se * n_beta, ce * n_beta - se * span
        if self.swept:
            span, e_phi = self.sweep_rotate(span), self.sweep_rotate(e_phi)
            n_beta = self.sweep_rotate(np.broadcast_to(n_beta, span.shape))
        # Strip feather angles (n, W, S).
        if self.twisted:
            theta = bias[..., None] + self.twist + self.gain * famp[..., None]
        else:
            theta = np.broadcast_to(theta_ref[..., None], n_t + (self.n_strips,))
        ct, st = np.cos(theta)[..., None], np.sin(theta)[..., None]
        e4, n4 = e_phi[..., None, :], n_beta[..., None, :]
        chord = ct * e4 + st * n4
        normal = ct * n4 - st * e4
        ct_r, st_r = np.cos(theta_ref)[..., None], np.sin(theta_ref)[..., None]
        chord_ref = ct_r * e_phi + st_r * n_beta
        r = self.strip_r                                              # (W, S)
        root = self.root
        if not self.folds:
            pos = root[:, None, :] + r[..., None] * span[..., None, :]
            area_factor = np.ones(n_t + (self.n_strips,))
            wrist = root + self.span[:, None] * span
            return {"chord": chord, "normal": normal, "pos": pos, "area_factor": area_factor,
                    "span": span, "chord_ref": chord_ref, "hand_span": span.copy(),
                    "wrist": wrist}
        th_w = bias + self.twist_wrist + self.gain_wrist * famp       # (n, W)
        hand = self.hand                                              # (W, S)
        if self.general_fold:
            chord, normal, hand_span = self.fold_hand(span, e_phi, n_beta, th_w, fold, hand,
                                                      chord, normal)
        else:
            # Fold: rotate the hand about the wrist normal k by alpha = side * psi
            # (Rodrigues), so that s_hand = cos(psi) s - sin(psi) c_wrist.
            k = np.cos(th_w)[..., None] * n_beta - np.sin(th_w)[..., None] * e_phi   # (n, W, 3)
            alpha = s * fold                                          # (n, W)
            ca, sa = np.cos(alpha), np.sin(alpha)
            hand_span = (ca[..., None] * span + sa[..., None] * cross3(k, span))
            # (k . span = 0, so no third Rodrigues term for the span vector.)
            a4 = np.where(hand, alpha[..., None], 0.0)                # (n, W, S)
            c4, s4 = np.cos(a4)[..., None], np.sin(a4)[..., None]
            k4 = k[..., None, :]

            def rotate(v):
                kv = (k4 * v).sum(-1, keepdims=True)
                return v * c4 + cross3(k4, v) * s4 + k4 * kv * (1.0 - c4)

            chord = rotate(chord)
            normal = rotate(normal)
        rw = self.wrist_r
        wrist = root + rw[:, None] * span                             # (n, W, 3)
        arm_r = np.minimum(r, rw[:, None])                            # (W, S)
        hand_r = np.maximum(r - rw[:, None], 0.0)
        pos = (root[:, None, :] + arm_r[..., None] * span[..., None, :]
               + hand_r[..., None] * hand_span[..., None, :])
        area_factor = np.where(hand, self.hand_area_factor(fold)[..., None], 1.0)
        return {"chord": chord, "normal": normal, "pos": pos, "area_factor": area_factor,
                "span": span, "chord_ref": chord_ref, "hand_span": hand_span, "wrist": wrist}

    def hand_area_factor(self, fold: np.ndarray) -> np.ndarray:
        """Exposed-area factor of the hand strips at fold angles (..., W):
        1 - fold_overlap (1 - cos fold) (cos fold by default: the folded
        hand's feathers slide over each other and over the arm)."""
        if np.all(self.fold_overlap == 1.0):
            return np.cos(fold)
        return 1.0 - self.fold_overlap * (1.0 - np.cos(fold))

    def fold_hand(self, span, e_phi, n_beta, th_w, fold, hand, chord, normal):
        """General wrist: the hand is first swept back in the wing plane by
        ``hand_sweep`` (about the wrist normal n_w), then folded by ``fold``
        about the axis k = s1 x d1, which turns its span direction s1 towards

            d1 = -(cos(tilt) c1 + sin(tilt) n_w)

        (c1: the swept hand's chord direction at the wrist, leading edge
        forward; n_w: the wing's upper normal at the wrist). tilt = 0 is the
        default in-plane sweep (k = the wing normal); tilt = 90 deg drops the
        hand below the wing about its chord line (k = the chord); in between
        the hand goes back and down, as a bird's hand on the upstroke. The
        same rotations are applied to every hand strip's chord and normal.
        Returns (chord, normal, hand_span)."""
        s = self.side
        c_w = np.cos(th_w)[..., None] * e_phi + np.sin(th_w)[..., None] * n_beta     # (n, W, 3)
        n_w = np.cos(th_w)[..., None] * n_beta - np.sin(th_w)[..., None] * e_phi
        # 1. rest sweep about n_w by side * sweep (as the default fold).
        a1 = np.broadcast_to(s * self.hand_sweep, np.shape(th_w))

        def rodrigues(k, a, v):
            """Rotate v (..., S, 3) about unit k (..., 3) by a (..., S)."""
            k4 = k[..., None, :]
            c4, s4 = np.cos(a)[..., None], np.sin(a)[..., None]
            kv = (k4 * v).sum(-1, keepdims=True)
            return v * c4 + cross3(k4, v) * s4 + k4 * kv * (1.0 - c4)

        def rot1(k, a, v):
            return rodrigues(k, a[..., None], v[..., None, :])[..., 0, :]

        s1 = rot1(n_w, a1, span)
        c1 = rot1(n_w, a1, c_w)
        tl = self.fold_tilt
        d1 = -(np.cos(tl)[:, None] * c1 + np.sin(tl)[:, None] * n_w)
        k2 = cross3(s1, d1)
        hand_span = np.cos(fold)[..., None] * s1 + np.sin(fold)[..., None] * d1
        a1h = np.where(hand, a1[..., None], 0.0)
        a2h = np.where(hand, np.asarray(fold, float)[..., None], 0.0)
        chord = rodrigues(k2, a2h, rodrigues(n_w, a1h, chord))
        normal = rodrigues(k2, a2h, rodrigues(n_w, a1h, normal))
        return chord, normal, hand_span

    def hand_direction_local(self, fold: np.ndarray) -> np.ndarray:
        """Hand span direction in the arm's (span, chord, normal) frame at fold
        angles (..., W): (..., W, 3) components along s, c (forward) and n (up)."""
        fold = np.asarray(fold, float)
        sw, tl = self.hand_sweep, self.fold_tilt
        s1 = np.stack((np.cos(sw), -np.sin(sw), 0.0 * sw), -1)
        c1 = np.stack((np.sin(sw), np.cos(sw), 0.0 * sw), -1)
        d1 = -(np.cos(tl)[:, None] * c1 + np.sin(tl)[:, None] * np.array([0.0, 0.0, 1.0]))
        return np.cos(fold)[..., None] * s1 + np.sin(fold)[..., None] * d1

    def tip_distance(self, fold: np.ndarray) -> np.ndarray:
        """Hinge-to-tip distance of every wing at fold angles ``fold`` (W,)."""
        rw, h = self.wrist_r, self.hand_len
        return np.sqrt(rw * rw + h * h + 2.0 * rw * h * self._hand_cos(fold))

    def lateral_reach(self, fold: np.ndarray) -> np.ndarray:
        """Spanwise reach of every wing from its hinge at fold angles ``fold``
        (W,): arm + hand * cos(fold) (the projected semi-span; with a general
        wrist, the hand direction's component along the arm)."""
        reach = self.wrist_r + self.hand_len * self._hand_cos(fold)
        return reach * self._sweep_c if self.swept else reach

    def _hand_cos(self, fold):
        """Cosine of the angle between the hand and the arm span direction."""
        if not self.general_fold:
            return np.cos(fold)
        return self.hand_direction_local(fold)[..., 0]


# --- attitude helpers ----------------------------------------------------------

def euler_from_matrix(R: np.ndarray) -> np.ndarray:
    """(roll, pitch, yaw) from a body->world rotation matrix.

    roll > 0 = right wing down, pitch > 0 = nose up, yaw > 0 = nose left;
    R = Rz(yaw) @ Ry(-pitch) @ Rx(roll).
    """
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Quaternion (w, x, y, z) of Rz(yaw) @ Ry(-pitch) @ Rx(roll)."""
    def axis_quat(axis: int, angle: float) -> np.ndarray:
        q = np.zeros(4)
        q[0] = math.cos(angle / 2)
        q[1 + axis] = math.sin(angle / 2)
        return q

    return _quat_mul(_quat_mul(axis_quat(2, yaw), axis_quat(1, -pitch)), axis_quat(0, roll))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])
