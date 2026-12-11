"""Passive one-way wrist: the hand as a free hinge driven by the arm.

A study tool (offline; not used by the simulator or any score). The arm
moves as prescribed (the engine's kinematics: stroke, feathering, twist,
any stroke waveform and crank-speed ripple); the hand turns about the
wrist axis of ``WingKinematics.fold_hand`` (``fold_axis_tilt_deg``,
``hand_sweep_deg``) with one degree of freedom, the fold angle psi:

* a stop at ``stop_deg`` (open; the hand seats on it when the load pushes
  it open: on the downstroke, for a tilted axis) and one at ``max_deg``;
* a reopening torsion spring (stiffness ``k``, ``preload`` at the stop),
  viscous damping ``c``, an optional detent at the open stop (holds up to
  ``detent`` N m, fading over ``detent_width_deg``) and an optional light
  pull cable (``cable`` N m towards the fold, times the engine's fold shape
  of the wing, i.e. driven by the beat);
* aerodynamic loads on the hand strips: quasi-steady, attached thin-airfoil
  lift 2 pi sin(alpha + delta) normal to the relative air (with friction)
  blended into the separated normal force CN90 sin(alpha + delta) by the
  unsteady model's attached fraction (stall 12 deg), from the strip's
  velocity INCLUDING the fold rate, a uniform inflow, times ``aero_scale``;
  the 2-D added mass of air (rho pi c^2 / 4 per unit span) normal to each
  strip; the hand's own mass (point masses, two per strip, chordwise
  second moment c^2 / 12) and gravity.

Equation of motion (Lagrange, one coordinate psi; p_j(ph, psi) the mass
points and air strips, from the kinematics tabulated on a phase x psi grid,
derivatives by finite differences on that grid):

    M(psi) psi_dd = Q - B
    M = sum_j m_j |dp_j/dpsi|^2 + sum_i m22_i (n_i . dp_i/dpsi)^2
    B = sum_j m_j a0_j . dp_j/dpsi + sum_i m22_i (n_i . a0_i)(n_i . dp_i/dpsi)
    a0 = p_phph W^2 + p_ph dW/dt + 2 p_phpsi W psi_d + p_psipsi psi_d^2
    Q = sum_i F_aero,i . dp_i/dpsi + sum_j m_j g . dp_j/dpsi + M_hinge

with W = d(phase)/dt (constant 2 pi f for a sinusoid, the crank speed for a
crank-rocker). The contact with each stop is a stiff spring-damper (its
peak moment is the impact load). Integrated with RK4 until periodic.

Axis convention: psi > 0 folds (``WingKinematics.fold_hand``): the hand's
span turns towards d = -(cos(tilt) c + sin(tilt) n) (c: chord, leading
edge forward; n: the wing's upper normal at the wrist), so at tilt 90 deg it
drops below the wing about the chord line, at 0 it sweeps back in the wing
plane. An upward air load on the hand pushes it open (onto the stop) when
tilt > 0.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .aero import RHO
from .controller import CommandIndex as C
from .kinematics import WingKinematics
from .spec import ModelSpec
from .unsteady import CN90_HIGH, attached_fraction

G = 9.81


@dataclasses.dataclass(frozen=True)
class Hinge:
    """The wrist hinge elements (moments about the fold axis, N m; + folds)."""
    k: float = 0.05              # reopening spring, N m/rad
    preload: float = 0.0         # spring moment at the open stop, N m
    c: float = 0.0               # viscous damping, N m s/rad
    detent: float = 0.0          # holding moment of a detent at the open stop, N m
    detent_width_deg: float = 3.0
    cable: float = 0.0           # light pull cable: moment towards the fold x fold shape
    stop_deg: float = 0.0        # open stop
    max_deg: float = 90.0        # fold stop
    stop_k: float = 200.0        # contact stiffness of both stops, N m/rad
    stop_c: float = 0.3          # contact damping (only while in contact), N m s/rad

    def moment(self, psi, psi_d, shape=0.0):
        """Moment of the hinge elements on the hand (towards + fold), and the
        part carried by the stops."""
        p0 = math.radians(self.stop_deg)
        m = -self.preload - self.k * (psi - p0) - self.c * psi_d + self.cable * shape
        if self.detent > 0.0:
            w = math.radians(self.detent_width_deg)
            x = (psi - p0) / w
            if x < 1.0:                       # linear fade of a holding moment
                m -= self.detent * max(0.0, 1.0 - max(x, 0.0))
        stop = 0.0
        if psi < p0:
            stop = -self.stop_k * (psi - p0) - (self.stop_c * psi_d if psi_d < 0 else 0.0)
            stop = max(stop, 0.0)
        pm = math.radians(self.max_deg)
        if psi > pm:
            stop = -self.stop_k * (psi - pm) - (self.stop_c * psi_d if psi_d > 0 else 0.0)
            stop = min(stop, 0.0)
        return m + stop, stop


@dataclasses.dataclass
class WristResult:
    phase: np.ndarray            # (K,) phase samples of the last cycle (rad, 0 = mid-upstroke)
    t: np.ndarray                # (K,) time from the start of the last cycle (s)
    psi: np.ndarray              # (K,) fold angle (rad)
    psi_d: np.ndarray            # (K,) fold rate (rad/s)
    m_aero: np.ndarray           # (K,) aerodynamic moment about the fold axis (+ folds), N m
    m_inertia: np.ndarray        # (K,) - B (inertial drive from the arm motion), N m
    m_gravity: np.ndarray        # (K,) gravity moment, N m
    m_hinge: np.ndarray          # (K,) spring + damper + detent + cable + stops, N m
    m_stop: np.ndarray           # (K,) stop contact moment, N m
    wrist_moment: np.ndarray     # (K, 3) moment the arm applies to the hand about the wrist (N m)
    hand_force: np.ndarray       # (K, 3) aerodynamic force on the hand strips (body frame, N)
    periodic: bool               # last two cycles agree
    cycles: int
    meta: dict

    def summary(self) -> dict:
        deg = np.degrees(self.psi)
        p0 = self.meta["stop_deg"]
        open_ = deg <= p0 + 1.0
        ph = np.degrees(self.phase) % 360.0
        out = {"psi_max_deg": float(deg.max()), "psi_mean_deg": float(deg.mean()),
               "open_fraction": float(open_.mean()),
               "peak_stop_moment_Nm": float(np.abs(self.m_stop).max()),
               "peak_hinge_moment_Nm": float(np.abs(self.m_hinge).max()),
               "peak_wrist_moment_Nm": float(np.linalg.norm(self.wrist_moment, axis=1).max()),
               "periodic": bool(self.periodic)}
        # Reopening: first phase after the fold peak at which the hand is back
        # within 1 deg of the stop; seated: open from there to mid-downstroke.
        i_pk = int(np.argmax(deg))
        order = np.r_[i_pk:len(deg), 0:i_pk]
        back = [i for i in order if open_[i]]
        out["fold_peak_phase_deg"] = float(ph[i_pk])
        out["reopen_phase_deg"] = float(ph[back[0]]) if back else None
        # impact: closing speed when the hand reaches the stop
        hits = np.flatnonzero(open_ & ~np.roll(open_, 1))
        out["impact_speed_rad_s"] = float(max((-self.psi_d[i] for i in hits), default=0.0))
        down = (ph >= 150.0) & (ph <= 210.0)
        out["open_mid_downstroke"] = bool(open_[down].all())
        return out


class PassiveWrist:
    """Hand on a free wrist hinge of one wing (default the right wing of
    pair 0) of ``spec``, driven by the arm at command ``cmd`` (array or
    Command) flying at ``speed`` (m/s) with the body at ``body_alpha_deg``
    (flight path level; gravity along -z of the world)."""

    def __init__(self, spec: ModelSpec, cmd, speed: float, body_alpha_deg: float = 0.0,
                 strip_mass=None, mass_chord_frac=None, inflow=(0.0, 0.0, 0.0),
                 stroke_table=None, rate_table=None, aero_scale: float = 1.0,
                 wing_index: int = 1, n_phase: int = 360, psi_range_deg=(-8.0, 98.0),
                 psi_step_deg: float = 0.5, cd0: float | None = None, gravity: bool = True):
        if not hasattr(cmd, "shape"):
            cmd = cmd.to_array(spec.defaults)
        self.cmd = np.asarray(cmd, float)
        self.spec = spec
        self.kin = kin = WingKinematics(spec)
        if not kin.folds:
            raise ValueError("the spec needs a wrist (wrist, fold_max_deg)")
        self.w = w = wing_index
        self.freq = float(self.cmd[C.FREQ])
        self.speed = speed
        self.aero_scale = aero_scale
        a = math.radians(body_alpha_deg)
        self.air = np.array([-speed * math.cos(a), 0.0, speed * math.sin(a)]) + np.asarray(inflow)
        self.g = np.array([-G * math.sin(a), 0.0, -G * math.cos(a)]) * (1.0 if gravity else 0.0)
        hand = kin.hand[w]
        self.hand_idx = np.flatnonzero(hand)
        S = kin.n_strips
        if strip_mass is None:
            from .spec import AREAL_DENSITY, FOLD_JOINT_AREAL
            pair = spec.wings[kin.pair[w]]
            strip_mass = (AREAL_DENSITY[pair.surface] + FOLD_JOINT_AREAL) * kin.strip_area[w]
        strip_mass = np.asarray(strip_mass, float)
        if strip_mass.shape != (S,):
            raise ValueError(f"strip_mass needs {S} values")
        xm = np.full(S, 0.5) if mass_chord_frac is None else np.asarray(mass_chord_frac, float)
        hi = self.hand_idx
        self.c = kin.strip_chord_len[w, hi]
        self.area = kin.strip_area[w, hi]
        self.m22 = RHO * math.pi * self.c ** 2 / 4.0 * (self.area / self.c)
        self.cd0 = (spec.aero.CD0 if spec.wings[0].CD0 is None else spec.wings[0].CD0) \
            if cd0 is None else cd0
        self.delta = math.radians(spec.wings[kin.pair[w]].camber_deg)
        self.m_hand = strip_mass[hi]
        # two mass points per strip, at xm -/+ c / sqrt(12) from the leading edge
        off = (xm[hi] - 0.25)[:, None] + np.array([-1.0, 1.0]) / math.sqrt(12.0)   # behind c/4
        self.mass_off = (off * self.c[:, None]).ravel()        # (2H,) behind the feather axis
        self.mass_pt = np.repeat(self.m_hand / 2.0, 2)
        # --- phase x psi grid of the hand geometry ---
        K = int(n_phase)
        self.K = K
        self.ph = np.arange(K) * 2.0 * math.pi / K
        self.dph = 2.0 * math.pi / K
        p_lo, p_hi = (math.radians(v) for v in psi_range_deg)
        self.dpsi = math.radians(psi_step_deg)
        J = int(round((p_hi - p_lo) / self.dpsi)) + 1
        self.psi_grid = p_lo + np.arange(J) * self.dpsi
        self.J = J
        if stroke_table is None:
            stroke = None
        else:
            stroke = np.interp(self.ph, np.linspace(0, 2 * math.pi, len(stroke_table),
                                                    endpoint=False), np.asarray(stroke_table, float),
                               period=2 * math.pi)
        if rate_table is None:
            self.rate = np.full(K, 2.0 * math.pi * self.freq)
        else:
            self.rate = np.interp(self.ph, np.linspace(0, 2 * math.pi, len(rate_table),
                                                       endpoint=False),
                                  np.asarray(rate_table, float), period=2 * math.pi)
        self.rate_d = (np.roll(self.rate, -1) - np.roll(self.rate, 1)) / (2 * self.dph)  # dW/dph
        n = K * J
        phs = np.repeat(self.ph, J)
        cmds = np.repeat(self.cmd[None], n, 0)
        fold = np.zeros((n, kin.n_wings))
        fold[:, w] = np.tile(self.psi_grid, K)
        st = None
        if stroke is not None:
            st = np.repeat(np.repeat(stroke, J)[:, None], kin.n_wings, 1)
        geo = kin.strip_geometry(phs, cmds, fold, stroke=st)
        pos = geo["pos"][:, w, hi].reshape(K, J, len(hi), 3)
        chord = geo["chord"][:, w, hi].reshape(K, J, len(hi), 3)
        normal = geo["normal"][:, w, hi].reshape(K, J, len(hi), 3)
        self.area_f = geo["area_factor"][:, w, hi].reshape(K, J, len(hi))
        self.wrist = geo["wrist"][:, w].reshape(K, J, 3)
        mpos = (np.repeat(pos, 2, axis=2)
                - self.mass_off[None, None, :, None] * np.repeat(chord, 2, axis=2))
        self.shape = kin.fold_shape(np.repeat(self.ph[:, None], kin.n_wings, 1))[:, w]
        # One table (K, J, F) of every interpolated quantity, so each instant
        # needs a single bilinear interpolation.
        parts = []
        for P in (pos, mpos):
            P_ph = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) / (2 * self.dph)
            P_phph = (np.roll(P, -1, 0) - 2 * P + np.roll(P, 1, 0)) / self.dph ** 2
            P_psi = np.gradient(P, self.dpsi, axis=1)
            P_psipsi = np.gradient(P_psi, self.dpsi, axis=1)
            P_phpsi = (np.roll(P_psi, -1, 0) - np.roll(P_psi, 1, 0)) / (2 * self.dph)
            parts += [P, P_ph, P_phph, P_psi, P_psipsi, P_phpsi]
        H, Hm = len(hi), 2 * len(hi)
        bc = lambda v: np.broadcast_to(v[:, None, None], (K, J, 1))
        cols = [p.reshape(K, J, -1) for p in parts] + [
            normal.reshape(K, J, -1), chord.reshape(K, J, -1), self.area_f, self.wrist,
            bc(self.rate), bc(self.rate_d), bc(self.shape)]
        self.table = np.ascontiguousarray(np.concatenate(cols, axis=2))
        sizes = [H * 3] * 6 + [Hm * 3] * 6 + [H * 3, H * 3, H, 3, 1, 1, 1]
        edges = np.concatenate(([0], np.cumsum(sizes)))
        self._sl = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
        self._H = H

    # --- interpolation on the grid --------------------------------------------------
    def _w(self, ph, psi):
        u = (ph % (2 * math.pi)) / self.dph
        i0 = int(math.floor(u)) % self.K
        fu = u - math.floor(u)
        v = (min(max(psi, self.psi_grid[0]), self.psi_grid[-1] - 1e-12) - self.psi_grid[0]) / self.dpsi
        j0 = int(math.floor(v))
        fv = v - j0
        return i0, (i0 + 1) % self.K, fu, j0, fv

    def _state(self, ph, psi, psi_d):
        """Interpolated geometry and kinematics at one instant (all but psi_dd)."""
        i0, i1, fu, j0, fv = self._w(ph, psi)
        T = self.table
        row = ((1 - fu) * ((1 - fv) * T[i0, j0] + fv * T[i0, j0 + 1])
               + fu * ((1 - fv) * T[i1, j0] + fv * T[i1, j0 + 1]))
        s = self._sl
        W, Wd_ph, shape = row[s[16]][0], row[s[17]][0], row[s[18]][0]
        Wd = Wd_ph * W
        out = {}
        for name, b in (("a", 0), ("m", 6)):
            P, P_ph, P_phph, P_psi, P_psipsi, P_phpsi = (row[s[b + q]].reshape(-1, 3)
                                                         for q in range(6))
            v = P_ph * W + P_psi * psi_d
            a0 = P_phph * W * W + P_ph * Wd + 2 * P_phpsi * W * psi_d + P_psipsi * psi_d * psi_d
            out[name] = (P, P_psi, v, a0)
        n = row[s[12]].reshape(-1, 3)
        n = n / np.sqrt((n * n).sum(-1))[:, None]
        c = row[s[13]].reshape(-1, 3)
        c = c / np.sqrt((c * c).sum(-1))[:, None]
        af = row[s[14]]
        wrist = row[s[15]]
        return out, n, c, af, wrist, shape

    def _rate(self, ph):
        u = (ph % (2 * math.pi)) / self.dph
        i0 = int(u) % self.K
        f = u - int(u)
        return (1 - f) * self.rate[i0] + f * self.rate[(i0 + 1) % self.K]

    def _aero(self, n, c, af, v):
        """Quasi-steady strip forces (H, 3) from strip velocities v (H, 3)."""
        U = self.air[None] - v
        uc = (U * c).sum(-1)
        un = (U * n).sum(-1)
        U2 = uc * uc + un * un
        Um = np.sqrt(U2) + 1e-12
        alpha = np.arctan2(un, -uc)
        ae = alpha + self.delta
        f = attached_fraction(np.abs(((ae + math.pi / 2) % math.pi) - math.pi / 2))
        q = 0.5 * RHO * U2 * self.area * af * self.aero_scale
        lift_dir = (-un[:, None] * c - uc[:, None] * n) / Um[:, None]
        drag_dir = (uc[:, None] * c + un[:, None] * n) / Um[:, None]      # along the air
        F_att = (2 * math.pi * np.sin(ae) * np.cos(ae))[:, None] * lift_dir
        F_sep = (CN90_HIGH * np.sin(ae))[:, None] * n
        F = f[:, None] * F_att + (1 - f[:, None]) * F_sep + self.cd0 * drag_dir
        return q[:, None] * F

    def _accel(self, ph, psi, psi_d, hinge: Hinge, detail=False):
        st, n, c, af, wrist, shape = self._state(ph, psi, psi_d)
        Pa, Pa_psi, va, a0a = st["a"]
        Pm, Pm_psi, vm, a0m = st["m"]
        F = self._aero(n, c, af, va)
        npsi = (n * Pa_psi).sum(-1)
        M = float((self.mass_pt * (Pm_psi * Pm_psi).sum(-1)).sum() + (self.m22 * npsi ** 2).sum())
        B = float((self.mass_pt * (a0m * Pm_psi).sum(-1)).sum()
                  + (self.m22 * (n * a0a).sum(-1) * npsi).sum())
        Qa = float((F * Pa_psi).sum())
        Qg = float((self.mass_pt * (Pm_psi @ self.g)).sum())
        Mh, Ms = hinge.moment(psi, psi_d, shape)
        acc = (Qa + Qg + Mh - B) / M
        if not detail:
            return acc
        # moment of the arm on the hand about the wrist point = rate of change
        # of the hand's angular momentum minus the external moments
        am = a0m + Pm_psi * acc
        aa = a0a + Pa_psi * acc
        F_am = -(self.m22 * (n * aa).sum(-1))[:, None] * n
        ext = (np.cross(Pa - wrist, F + F_am).sum(0)
               + np.cross(Pm - wrist, self.mass_pt[:, None] * self.g[None]).sum(0))
        dH = np.cross(Pm - wrist, self.mass_pt[:, None] * am).sum(0)
        return acc, dict(m_aero=Qa, m_inertia=-B, m_gravity=Qg, m_hinge=Mh, m_stop=Ms,
                         wrist_moment=dH - ext, hand_force=F.sum(0))

    # --- integration -------------------------------------------------------------------
    def run(self, hinge: Hinge, cycles: int = 10, steps_per_cycle: int = 3000,
            psi0_deg: float | None = None, tol_deg: float = 0.05) -> WristResult:
        """Integrate from the open stop at mid-downstroke until two successive
        cycles agree within ``tol_deg`` (or ``cycles``); the last cycle is
        returned, sampled at every step."""
        psi = math.radians(hinge.stop_deg if psi0_deg is None else psi0_deg)
        psi_d = 0.0
        ph = math.pi
        T = 1.0 / self.freq
        dt = T / steps_per_cycle
        prev = None
        periodic = False
        for cyc in range(cycles):
            rec = np.zeros((steps_per_cycle, 3))
            for k in range(steps_per_cycle):
                rec[k] = (ph, psi, psi_d)
                ph, psi, psi_d = self._rk4(ph, psi, psi_d, dt, hinge)
            if prev is not None and np.abs(np.degrees(rec[:, 1] - prev[:, 1])).max() < tol_deg:
                periodic = True
                break
            prev = rec
        return self._result(rec, dt, hinge, periodic, cyc + 1)

    def _rk4(self, ph, psi, psi_d, dt, hinge):
        def f(p, s, sd):
            return self._rate(p), sd, self._accel(p, s, sd, hinge)
        k1 = f(ph, psi, psi_d)
        k2 = f(ph + 0.5 * dt * k1[0], psi + 0.5 * dt * k1[1], psi_d + 0.5 * dt * k1[2])
        k3 = f(ph + 0.5 * dt * k2[0], psi + 0.5 * dt * k2[1], psi_d + 0.5 * dt * k2[2])
        k4 = f(ph + dt * k3[0], psi + dt * k3[1], psi_d + dt * k3[2])
        return tuple(x + dt / 6 * (a + 2 * b + 2 * cc + d)
                     for x, a, b, cc, d in zip((ph, psi, psi_d), k1, k2, k3, k4))

    def _result(self, rec, dt, hinge, periodic, cycles):
        n = len(rec)
        cols = {k: [] for k in ("m_aero", "m_inertia", "m_gravity", "m_hinge", "m_stop",
                                "wrist_moment", "hand_force")}
        for ph, psi, psi_d in rec:
            _, d = self._accel(ph, psi, psi_d, hinge, detail=True)
            for k in cols:
                cols[k].append(d[k])
        meta = {"stop_deg": hinge.stop_deg, "max_deg": hinge.max_deg,
                "hinge": dataclasses.asdict(hinge), "speed": self.speed, "freq": self.freq,
                "hand_mass_kg": float(self.m_hand.sum()), "aero_scale": self.aero_scale}
        return WristResult(phase=rec[:, 0] % (2 * math.pi), t=np.arange(n) * dt, psi=rec[:, 1],
                           psi_d=rec[:, 2], periodic=periodic, cycles=cycles, meta=meta,
                           **{k: np.array(v) for k, v in cols.items()})

    def prescribed(self, psi_of_phase, n: int = 720) -> dict:
        """Hinge moment a drive must supply to impose the fold psi(phase)
        (callable, rad), e.g. a cable from an eccentric: (phase, psi, moment
        of the drive on the hand towards + fold) over one beat, at constant
        or tabulated phase rate. Positive work = the drive folds the hand."""
        ph = np.arange(n) * 2 * math.pi / n
        psi = np.array([psi_of_phase(p) for p in ph])
        W = np.interp(ph, self.ph, self.rate, period=2 * math.pi)
        dpsi = np.gradient(np.r_[psi[-1], psi, psi[0]], 2 * math.pi / n)[1:-1]
        ddpsi = np.gradient(np.r_[dpsi[-1], dpsi, dpsi[0]], 2 * math.pi / n)[1:-1]
        Wd = np.interp(ph, self.ph, self.rate_d, period=2 * math.pi) * W
        psi_d = dpsi * W
        psi_dd = ddpsi * W * W + dpsi * Wd
        free = Hinge(k=0.0, stop_deg=-1e3, max_deg=1e3)
        drive = np.array([psi_dd[i] - self._accel(ph[i], psi[i], psi_d[i], free)
                          for i in range(n)])
        # psi_dd = (Q + M_drive - B)/M  ->  M_drive = M (psi_dd - acc_free)
        Ms = np.array([self._mass(ph[i], psi[i]) for i in range(n)])
        return {"phase": ph, "psi": psi, "psi_d": psi_d, "moment": Ms * drive,
                "power": Ms * drive * psi_d}

    def _mass(self, ph, psi):
        st, n, c, af, wrist, shape = self._state(ph, psi, 0.0)
        Pa_psi = st["a"][1]
        Pm_psi = st["m"][1]
        npsi = (n * Pa_psi).sum(-1)
        return float((self.mass_pt * (Pm_psi * Pm_psi).sum(-1)).sum() + (self.m22 * npsi ** 2).sum())

    def hand_inertia_about_axis(self, ph: float = 0.0, psi: float = 0.0) -> float:
        """Moment of inertia of the hand (structure only) about the fold axis (kg m^2)."""
        st, *_ = self._state(ph, psi, 0.0)
        Pm_psi = st["m"][1]
        return float((self.mass_pt * (Pm_psi * Pm_psi).sum(-1)).sum())


__all__ = ["Hinge", "PassiveWrist", "WristResult"]
