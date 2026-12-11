"""Offline two-dimensional discrete-vortex reference solver.

NOT part of the simulation loop: it is used only to verify and calibrate
the fast strip models (``ornizoo/unsteady.py``). numpy only.

Formulation (docs/physics.md, "Reference solver: 2-D discrete-vortex
method"): the LESP-modulated discrete-vortex method (LDVM) of Ramesh,
Gopalarathnam, Granlund, Ol & Edwards (2014, J Fluid Mech 751:500-538),
generalised to an arbitrary rigid motion of the plate (sweep / heave,
pitch, plunge) in fluid at rest at infinity:

* thin plate (optionally a parabolic-arc camber line), bound vorticity by
  thin-aerofoil theory with the chordwise Fourier (Glauert) series
  gamma = 2 [B0 cot(tau/2) + sum_n Bn sin(n tau)], x = c/2 (1 - cos tau),
  B0 = (1/pi) int W dtau, Bn = -(2/pi) int W cos(n tau) dtau, W the normal
  velocity the sheet must induce (plate velocity minus the free vortices'
  induced velocity, along the local camber-line normal), evaluated by the
  midpoint rule on ``n_quad`` points (an exact discrete cosine transform);
  bound circulation Gamma_b = pi c (B0 + B1/2);
* a trailing-edge vortex is shed every step (Kutta condition) and a
  leading-edge vortex whenever the leading-edge suction parameter
  LESP = B0 / U_ref exceeds ``lesp_crit`` in magnitude (then its strength
  keeps |LESP| = lesp_crit). lesp_crit = 0 sheds at both edges every step
  (fully separated two-edge Kutta model, as in the low-Re flapping models
  of Ansari, Zbikowski & Knowles 2006 and Wang & Eldredge 2013);
  lesp_crit = inf never sheds at the leading edge (attached flow with full
  leading-edge suction: classical unsteady thin-aerofoil theory with a
  free wake). The new vortex strengths follow from Kelvin's theorem (total
  circulation zero) and the LESP condition: a 1x1 or 2x2 linear solve
  (the problem is linear in the strengths, so no iteration is needed);
* new vortices are placed at 1/3 of the way from the edge to the vortex
  shed from that edge at the previous step (Ramesh et al. 2014), or, at
  the first step of a shedding episode, where the edge was half a step
  earlier;
* free vortices are algebraic (Rosenhead-Krasny) blobs of core radius
  ``core`` (in chords), convected by forward Euler with the velocity
  induced by all free vortices and the bound sheet; a vortex that would
  cross the plate in a step is reflected back to its side;
* bounded cost: every ``merge_every`` steps, vortices farther than
  ``merge_distance`` chords from the plate are amalgamated per sign on
  square cells whose size doubles every time the distance doubles
  (circulation and impulse conserved exactly); beyond ``cutoff_distance``
  chords they are moved to a reservoir that keeps their circulation (for
  Kelvin's theorem) and their impulse (for the force) but induces no
  velocity;
* force on the plate from the rate of change of the fluid impulse,
  F = -rho d/dt sum_k Gamma_k (z_k, -x_k) over all vorticity, bound sheet
  included (the plate has no volume; e.g. Wu 1981; Wang 2000, J Fluid
  Mech 410:323) - the primary output; cross-check: unsteady Bernoulli on
  the bound sheet, dp = -rho [(u_t - V_t) gamma + d Gamma(x)/dt], plus the
  leading-edge suction rho pi c B0^2 (Ramesh et al. 2014), which also
  gives the pitching moment.

Units are free; the convenience motions use chord 1, density 1 and a
reference speed 1.

What a 2-D inviscid vortex method cannot do (see docs/physics.md): no
spanwise flow (the leading-edge vortex of a revolving wing is stabilised
by spanwise flow and rotational accelerations; here it grows and sheds),
no tip vortices or 3-D induced flow, no viscous diffusion or skin friction
(the Reynolds number enters only through ``lesp_crit``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * math.pi


# --- prescribed motions ---------------------------------------------------------------

@dataclass
class Motion:
    """Rigid motion of the plate: ``state(t)`` returns (x, z, psi, vx, vz,
    psid) for an array t: the pivot position, the angle psi of the chord
    unit vector e_c = (cos psi, sin psi) (from the leading to the trailing
    edge), and their time derivatives. ``pivot``: pivot position behind
    the leading edge, fraction of the chord."""

    state: callable
    pivot: float = 0.25
    info: dict = field(default_factory=dict)


def forward_motion(U=1.0, alpha0=0.0, h_amp=0.0, a_amp=0.0, k=0.0, phase=0.0, pivot=0.25,
                   chord=1.0):
    """Forward flight: the plate moves in -x at speed U (from rest at t = 0:
    an impulsive start), leading edge first, angle of attack
    alpha(t) = alpha0 + a_amp sin(omega t + phase) (nose up) and heave
    z(t) = h_amp sin(omega t) (up), omega = 2 k U / c (k: reduced frequency
    on the semichord). Angles in rad."""
    w = 2.0 * k * U / chord

    def state(t):
        t = np.asarray(t, float)
        al = alpha0 + a_amp * np.sin(w * t + phase)
        ald = a_amp * w * np.cos(w * t + phase)
        return (-U * t, h_amp * np.sin(w * t), -al, np.full_like(t, -U),
                h_amp * w * np.cos(w * t), -ald)

    return Motion(state, pivot, dict(kind="forward", U=U, k=k, omega=w))


def hover_motion(stroke=4.0, alpha_mid=math.radians(45.0), k_flip=3.0, flip_shift=0.0,
                 deviation=0.0, deviation_phase=0.0, pivot=0.25, stroke_shape=0.0, climb=0.0):
    """Section of a hovering wing (chord 1): sweep s(t) = stroke/2 sin(omega t)
    along x (``stroke``: peak-to-peak sweep in chords), with the frequency
    set so that the mean sweep speed 2 stroke f is 1 (time unit: chord /
    mean speed); feather angle as aero_validation.hover:
    theta = pi/2 - (pi/2 - alpha_mid) tanh(k_flip cos(omega t + 2 pi flip_shift)) / tanh(k_flip)
    (flip_shift > 0: advanced rotation, a fraction of the cycle), leading
    edge always first (psi = theta + pi); plunge (stroke deviation)
    z(t) = -deviation/2 cos(2 omega t + deviation_phase) (``deviation``:
    peak-to-peak, chords; U-shaped: up at both reversals).
    ``stroke_shape`` in [0, 1): 0 sinusoidal sweep, towards 1 triangular
    (aero_validation.smooth_triangle). ``climb``: constant upward speed,
    i.e. the section in a uniform downwash of that speed."""
    f = 1.0 / (2.0 * stroke)
    w = TWO_PI * f
    amp = 0.5 * stroke
    tk = math.tanh(k_flip)
    sh = TWO_PI * flip_shift
    kt = stroke_shape

    def state(t):
        t = np.asarray(t, float)
        ph = w * t
        if kt > 0.0:
            norm = math.asin(kt)
            x = amp * np.arcsin(kt * np.sin(ph)) / norm
            vx = amp * kt * np.cos(ph) * w / np.sqrt(1.0 - (kt * np.sin(ph)) ** 2) / norm
        else:
            x = amp * np.sin(ph)
            vx = amp * w * np.cos(ph)
        th_arg = k_flip * np.cos(ph + sh)
        tt = np.tanh(th_arg)
        theta = 0.5 * math.pi - (0.5 * math.pi - alpha_mid) * tt / tk
        thetad = (0.5 * math.pi - alpha_mid) / tk * (1.0 - tt * tt) * k_flip * np.sin(ph + sh) * w
        z = -0.5 * deviation * np.cos(2.0 * ph + deviation_phase) + climb * t
        vz = deviation * w * np.sin(2.0 * ph + deviation_phase) + climb
        return x, z, theta + math.pi, vx, vz, thetad

    return Motion(state, pivot, dict(kind="hover", stroke=stroke, f=f, omega=w,
                                     alpha_mid=alpha_mid, k_flip=k_flip, flip_shift=flip_shift,
                                     deviation=deviation, deviation_phase=deviation_phase))


# --- the solver ---------------------------------------------------------------------------

@dataclass
class DVMResult:
    """Time histories (n steps; index k is the state at t[k]).

    force: impulse force on the plate (x, z), per unit span, at t[k]
        (average of the two half-step derivatives around it);
    force_bernoulli: unsteady-Bernoulli force + leading-edge suction (x, z);
        a check for attached flow only (it disagrees with the impulse force
        once leading-edge vortices are shed);
    moment: Bernoulli pitching moment about the pivot (counter-clockwise +);
    circulation: bound circulation; lesp: B0 / U_ref (after shedding);
    lev_shed: True where a leading-edge vortex was shed;
    n_vortices: free vortices after the step; final: (x, z, gamma) of the
    free vortices at the end; snapshots: {t: (x, z, gamma, plate xz)};
    induced: velocity induced at the plate by the free vortices (x, z),
    chord average, after the step's shedding."""

    t: np.ndarray
    force: np.ndarray
    force_bernoulli: np.ndarray
    moment: np.ndarray
    circulation: np.ndarray
    lesp: np.ndarray
    lev_shed: np.ndarray
    n_vortices: np.ndarray
    final: tuple
    snapshots: dict
    induced: np.ndarray = None


class DVM:
    """2-D discrete-vortex solver for a thin plate in prescribed motion.

    chord, rho: units. camber: maximum camber of a parabolic-arc camber
    line, fraction of the chord, towards +e_n (e_n = e_c rotated by +90
    deg). lesp_crit: critical leading-edge suction parameter (0: shed at
    both edges always; inf: never at the leading edge). u_ref: speed that
    normalises LESP (None: the instantaneous speed of the pivot, floored
    at ``u_ref_floor``). n_quad: chordwise points; n_fourier: Fourier terms
    (default n_quad - 1). core: vortex core radius, chords (algebraic
    blob). plate_core: core seen by the plate's collocation points (a
    large one smooths the near-wake downwash: Theodorsen amplitude +14 %
    at k = 1 with 0.02). min_gap: smallest distance of a vortex from the
    plate (default: core); keep it at or below a quarter of the distance
    travelled per step, or the solution stops converging in dt. nu:
    kinematic viscosity for core spreading (delta^2 += 4 nu dt; 0: none).
    correct_impulse: account for the clamp/push displacements in the
    impulse. merge_distance, merge_cell, merge_every: same-sign merging
    beyond merge_distance chords on cells of merge_cell chords, every
    merge_every steps (0: never). cutoff_distance: vortices further away go
    to a reservoir that keeps their circulation and impulse.
    shed_fraction: a new vortex is placed this fraction of the way from the
    edge to the previous one (Ramesh et al. 2014: 1/3).
    """

    def __init__(self, chord=1.0, rho=1.0, camber=0.0, lesp_crit=0.0, u_ref=None,
                 u_ref_floor=1e-3, n_quad=80, n_fourier=None, core=0.02, plate_core=0.002,
                 min_gap=None, nu=0.0, correct_impulse=True, merge_distance=4.0,
                 merge_cell=0.2, merge_every=4, cutoff_distance=40.0, shed_fraction=1.0 / 3.0):
        self.c = float(chord)
        self.rho = float(rho)
        self.camber = float(camber)
        self.lesp_crit = float(lesp_crit)
        self.u_ref = u_ref
        self.u_ref_floor = u_ref_floor
        self.core = core * self.c
        self.plate_core2 = (plate_core * self.c) ** 2
        self.min_gap = (core if min_gap is None else min_gap) * self.c
        self.edge_offset = 0.25 * self.min_gap
        self.nu = float(nu)
        self.correct_impulse = correct_impulse
        self.merge_distance = merge_distance * self.c
        self.merge_cell = merge_cell * self.c
        self.merge_every = merge_every
        self.cutoff = cutoff_distance * self.c
        self.kappa = shed_fraction
        M = int(n_quad)
        NF = M - 1 if n_fourier is None else int(n_fourier)
        c = self.c
        tau = (np.arange(M) + 0.5) * math.pi / M
        self.tau = tau
        self.xi = 0.5 * c * (1.0 - np.cos(tau))               # from the leading edge
        h = self.camber * c
        self.eta = 4.0 * h * self.xi * (c - self.xi) / (c * c)
        self.deta = 4.0 * h * (c - 2.0 * self.xi) / (c * c)
        n = np.arange(1, NF + 1)
        cosn = np.cos(np.outer(n, tau))                         # (NF, M)
        sinn = np.sin(np.outer(tau, n))                         # (M, NF)
        # B = D W: B0 = mean(W), Bn = -(2/M) sum W cos(n tau)
        D = np.vstack((np.full((1, M), 1.0 / M), -(2.0 / M) * cosn))
        # Panel circulation G_i = gamma_i ds_i = c (pi/M) [B0 (1 + cos tau) + sin tau sum Bn sin n tau]
        E = np.hstack(((1.0 + np.cos(tau))[:, None], np.sin(tau)[:, None] * sinn))
        self.K = (c * math.pi / M) * (E @ D)                    # G = K W
        self.k0 = D[0]                                          # B0 = k0 . W
        self.kG = self.K.sum(axis=0)                            # Gamma_b = kG . W
        self.w_ds = 0.5 * c * np.sin(tau) * math.pi / M         # d xi of each point
        # Cumulative bound circulation from the LE to each point (midpoint): C G
        self.cum = np.tril(np.ones((M, M)), -1) + 0.5 * np.eye(M)

    # --- helpers ---------------------------------------------------------------------
    @staticmethod
    def _induced(tx, tz, sx, sz, gam, core2):
        """Velocity (u, w) at targets induced by blobs (sources)."""
        if sx.size == 0:
            return np.zeros_like(tx), np.zeros_like(tz)
        dx = tx[:, None] - sx[None, :]
        dz = tz[:, None] - sz[None, :]
        q = gam[None, :] / (TWO_PI * (dx * dx + dz * dz + core2[None, :]))
        return -(dz * q).sum(axis=1), (dx * q).sum(axis=1)

    def _plate(self, st, i):
        """Plate geometry at the motion state st (tuple of arrays) index i."""
        x, z, psi, vx, vz, psid = (a[i] for a in st)
        ec = np.array([math.cos(psi), math.sin(psi)])
        en = np.array([-ec[1], ec[0]])
        piv = np.array([x, z])
        le = piv - self.pivot * self.c * ec
        P = le[None, :] + self.xi[:, None] * ec[None, :] + self.eta[:, None] * en[None, :]
        nrm = en[None, :] - self.deta[:, None] * ec[None, :]
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        rel = P - piv
        V = np.column_stack((vx - psid * rel[:, 1], vz + psid * rel[:, 0]))
        te = le + self.c * ec
        v_le = np.array([vx, vz]) + psid * np.array([-(le - piv)[1], (le - piv)[0]])
        v_te = np.array([vx, vz]) + psid * np.array([-(te - piv)[1], (te - piv)[0]])
        return dict(ec=ec, en=en, le=le, te=te, P=P, nrm=nrm, V=V, piv=piv,
                    v_piv=np.array([vx, vz]), v_le=v_le, v_te=v_te)

    def _beyond_edge(self, p, pl, trailing):
        """Keep a new edge vortex beyond its edge in the chordwise direction
        (never over the plate, where it would sit on the bound sheet)."""
        rel = p - pl["le"]
        xi = rel @ pl["ec"]
        s = rel @ pl["en"]
        eps = self.edge_offset
        xi = max(xi, self.c + eps) if trailing else min(xi, -eps)
        return pl["le"] + xi * pl["ec"] + s * pl["en"]

    def _side(self, px, pz, pl):
        """Chordwise coordinate and signed distance from the camber line."""
        dx, dz = px - pl["le"][0], pz - pl["le"][1]
        xi = dx * pl["ec"][0] + dz * pl["ec"][1]
        ze = dx * pl["en"][0] + dz * pl["en"][1]
        h = self.camber * self.c
        xc = np.clip(xi, 0.0, self.c)
        return xi, ze - 4.0 * h * xc * (self.c - xc) / (self.c * self.c)

    # --- run -----------------------------------------------------------------------------
    def run(self, motion: Motion, t_end: float, dt: float, snapshot_times=(),
            drop_wake_times=()):
        """Integrate from rest at t = 0 to t_end. ``drop_wake_times``:
        times at which every free vortex is moved to the reservoir (keeps
        its circulation and impulse, induces nothing): a numerical
        experiment that removes the wake of earlier strokes."""
        self.pivot = motion.pivot
        rho, c = self.rho, self.c
        n = int(round(t_end / dt))
        t = np.arange(n + 2) * dt
        st = motion.state(t)
        core2_new = self.core ** 2
        fx = np.zeros(0)
        fz = np.zeros(0)
        fg = np.zeros(0)
        fc2 = np.zeros(0)
        res_gamma = 0.0
        res_imp = np.zeros(2)
        prev_tev = prev_lev = None
        I_prev = np.zeros(2)
        cum_prev = np.zeros(self.xi.size)
        F_half = np.zeros((n + 1, 2))
        out_fb = np.zeros((n, 2))
        out_m = np.zeros(n)
        out_gb = np.zeros(n)
        out_lesp = np.zeros(n)
        out_lev = np.zeros(n, bool)
        out_nv = np.zeros(n, int)
        out_ind = np.zeros((n, 2))
        snaps = {}
        snap_steps = {int(round(ts / dt)): ts for ts in snapshot_times}
        drop_steps = {int(round(td / dt)) for td in drop_wake_times}
        pl_prev = self._plate(st, 0)
        for k in range(1, n + 1):
            if k in drop_steps and fg.size:
                res_gamma += fg.sum()
                res_imp += rho * np.array([(fg * fz).sum(), -(fg * fx).sum()])
                fx, fz, fg, fc2 = (np.zeros(0),) * 4
                prev_tev = prev_lev = None
            pl = self._plate(st, k)
            P, nrm = pl["P"], pl["nrm"]
            # induced velocity ON the plate: small core (the plate resolves the
            # near wake; a vortex-size core there under-predicts its downwash)
            # (the part of a core grown by viscous spreading or merging is kept)
            pc2 = self.plate_core2 + np.maximum(fc2 - self.core ** 2, 0.0)
            uw, ww = self._induced(P[:, 0], P[:, 1], fx, fz, fg, pc2)
            W0 = ((pl["V"][:, 0] - uw) * nrm[:, 0] + (pl["V"][:, 1] - ww) * nrm[:, 1])
            g_old = fg.sum() + res_gamma
            # new trailing-edge vortex
            te = pl["te"]
            p_t = te + self.kappa * (prev_tev - te) if prev_tev is not None else te - 0.5 * dt * pl["v_te"]
            p_t = self._beyond_edge(p_t, pl, trailing=True)
            ut, wt = self._induced(P[:, 0], P[:, 1], np.array([p_t[0]]), np.array([p_t[1]]),
                                   np.ones(1), np.array([self.plate_core2]))
            g_t = ut * nrm[:, 0] + wt * nrm[:, 1]
            a_t = 1.0 - self.kG @ g_t
            G_t = -(self.kG @ W0 + g_old) / a_t
            G_l = 0.0
            B0 = self.k0 @ W0 - G_t * (self.k0 @ g_t)
            if self.u_ref is None:
                uref = max(float(np.hypot(*pl["v_piv"])), self.u_ref_floor)
            else:
                uref = float(self.u_ref)
            shed_lev = abs(B0) > self.lesp_crit * uref
            if shed_lev:
                le = pl["le"]
                p_l = le + self.kappa * (prev_lev - le) if prev_lev is not None else le - 0.5 * dt * pl["v_le"]
                p_l = self._beyond_edge(p_l, pl, trailing=False)
                ul, wl = self._induced(P[:, 0], P[:, 1], np.array([p_l[0]]), np.array([p_l[1]]),
                                       np.ones(1), np.array([self.plate_core2]))
                g_l = ul * nrm[:, 0] + wl * nrm[:, 1]
                target = math.copysign(self.lesp_crit * uref, B0)
                A = np.array([[a_t, 1.0 - self.kG @ g_l],
                              [-(self.k0 @ g_t), -(self.k0 @ g_l)]])
                rhs = np.array([-(self.kG @ W0) - g_old, target - self.k0 @ W0])
                G_t, G_l = np.linalg.lstsq(A, rhs, rcond=None)[0]
                W = W0 - G_t * g_t - G_l * g_l
                uw = uw + G_t * ut + G_l * ul
                ww = ww + G_t * wt + G_l * wl
            else:
                W = W0 - G_t * g_t
                uw = uw + G_t * ut
                ww = ww + G_t * wt
            B0 = float(self.k0 @ W)
            G = self.K @ W
            gb = float(G.sum())
            # append the new vortices
            fx = np.append(fx, p_t[0])
            fz = np.append(fz, p_t[1])
            fg = np.append(fg, G_t)
            fc2 = np.append(fc2, core2_new)
            i_tev = fx.size - 1
            i_lev = None
            if shed_lev:
                fx = np.append(fx, p_l[0])
                fz = np.append(fz, p_l[1])
                fg = np.append(fg, G_l)
                fc2 = np.append(fc2, core2_new)
                i_lev = fx.size - 1
            # impulse
            I = rho * np.array([(fg * fz).sum() + (G * P[:, 1]).sum(),
                                -(fg * fx).sum() - (G * P[:, 0]).sum()]) + res_imp
            F_half[k - 1] = -(I - I_prev) / dt
            I_prev = I
            # Bernoulli + suction
            ec, en = pl["ec"], pl["en"]
            cumG = self.cum @ G
            dGdt = (cumG - cum_prev) / dt
            cum_prev = cumG
            ut_rel = (uw - pl["V"][:, 0]) * ec[0] + (ww - pl["V"][:, 1]) * ec[1]
            dFn = -rho * (ut_rel * G + dGdt * self.w_ds)
            Fn = dFn.sum()
            suction = rho * math.pi * c * B0 * B0
            out_fb[k - 1] = Fn * en - suction * ec
            out_m[k - 1] = ((self.xi - self.pivot * c) * dFn).sum()
            out_gb[k - 1] = gb
            out_lesp[k - 1] = B0 / uref
            out_lev[k - 1] = shed_lev
            w_ds = self.w_ds / self.w_ds.sum()
            out_ind[k - 1] = (w_ds @ uw, w_ds @ ww)
            if k in snap_steps:
                snaps[snap_steps[k]] = (fx.copy(), fz.copy(), fg.copy(), P.copy())
            # convect (forward Euler) with free + bound induced velocity
            core_b = np.full(G.size, self.core ** 2)
            u1, w1 = self._induced(fx, fz, fx, fz, fg, fc2)
            u2, w2 = self._induced(fx, fz, P[:, 0], P[:, 1], G, core_b)
            nx = fx + dt * (u1 + u2)
            nz = fz + dt * (w1 + w2)
            ex, ez = nx.copy(), nz.copy()
            # no crossing of the plate: reflect a vortex back to its side
            pl_next = self._plate(st, k + 1)
            xi0, s0 = self._side(fx, fz, pl)
            xi1, s1 = self._side(nx, nz, pl_next)
            cross = (s0 * s1 < 0.0) & (xi1 > 0.0) & (xi1 < c) & (xi0 > 0.0) & (xi0 < c)
            enn = pl_next["en"]
            if cross.any():
                nx[cross] -= 2.0 * s1[cross] * enn[0]
                nz[cross] -= 2.0 * s1[cross] * enn[1]
                s1 = np.where(cross, -s1, s1)
            # ... and keep it at least one core radius off the plate surface
            # (a blob on the surface would induce an unbounded normal velocity)
            near = (np.abs(s1) < self.min_gap) & (xi1 > 0.0) & (xi1 < c)
            if near.any():
                side = np.where(s1 != 0.0, np.sign(s1), np.where(s0 != 0.0, np.sign(s0), 1.0))
                push = (side * self.min_gap - s1)[near]
                nx[near] += push * enn[0]
                nz[near] += push * enn[1]
            if self.correct_impulse:
                # the reflections and pushes are numerical fixes, not fluid
                # motion: their impulse change is not a force on the plate
                I_prev = I_prev + rho * np.array([(fg * (nz - ez)).sum(), -(fg * (nx - ex)).sum()])
            fx, fz = nx, nz
            if self.nu > 0.0:              # viscous core spreading (Lamb-Oseen)
                fc2 = fc2 + 4.0 * self.nu * dt
            prev_tev = np.array([fx[i_tev], fz[i_tev]])
            prev_lev = np.array([fx[i_lev], fz[i_lev]]) if i_lev is not None else None
            pl_prev = pl
            # bounded cost: amalgamate far vortices, cut off very far ones
            if self.merge_every and k % self.merge_every == 0 and fx.size > 50:
                fx, fz, fg, fc2, res_gamma, res_imp = self._merge(
                    fx, fz, fg, fc2, pl_next["piv"], res_gamma, res_imp)
                # the last shed vortices are near the plate: never merged
            out_nv[k - 1] = fx.size
        del pl_prev
        # impulse force at the step times: average of the half steps around them
        F = np.zeros((n, 2))
        F[:-1] = 0.5 * (F_half[:n - 1] + F_half[1:n])
        F[-1] = F_half[n - 1]
        return DVMResult(t[1:n + 1], F, out_fb, out_m, out_gb, out_lesp, out_lev, out_nv,
                         (fx, fz, fg), snaps, out_ind)

    def _merge(self, fx, fz, fg, fc2, centre, res_gamma, res_imp):
        d = np.hypot(fx - centre[0], fz - centre[1])
        far = d > self.cutoff
        if far.any():
            res_gamma += fg[far].sum()
            res_imp = res_imp + self.rho * np.array([(fg[far] * fz[far]).sum(),
                                                     -(fg[far] * fx[far]).sum()])
            keep = ~far
            fx, fz, fg, fc2, d = fx[keep], fz[keep], fg[keep], fc2[keep], d[keep]
        m = d > self.merge_distance
        if m.sum() < 2:
            return fx, fz, fg, fc2, res_gamma, res_imp
        x, z, g, c2 = fx[m], fz[m], fg[m], fc2[m]
        band = np.floor(np.log2(d[m] / self.merge_distance)).astype(np.int64)
        h = self.merge_cell * 2.0 ** band
        ix = np.floor(x / h).astype(np.int64)
        iz = np.floor(z / h).astype(np.int64)
        sg = (g > 0).astype(np.int64)
        keys = np.stack((band, sg, ix, iz), axis=1)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        nk = inv.max() + 1
        G = np.bincount(inv, g, nk)
        safe = np.where(G == 0.0, 1.0, G)
        X = np.bincount(inv, g * x, nk) / safe
        Z = np.bincount(inv, g * z, nk) / safe
        # core of a merged blob: circulation-weighted spread (never below the parts')
        spread = np.bincount(inv, g * ((x - X[inv]) ** 2 + (z - Z[inv]) ** 2 + c2), nk) / safe
        C2 = np.maximum(spread, np.bincount(inv, c2, nk) / np.bincount(inv, None, nk))
        ok = G != 0.0
        keep = ~m
        return (np.concatenate((fx[keep], X[ok])), np.concatenate((fz[keep], Z[ok])),
                np.concatenate((fg[keep], G[ok])), np.concatenate((fc2[keep], C2[ok])),
                res_gamma, res_imp)


__all__ = ["DVM", "DVMResult", "Motion", "forward_motion", "hover_motion"]
