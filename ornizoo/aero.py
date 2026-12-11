"""Quasi-steady blade-element aerodynamics with momentum-theory inflow.

Plate model
-----------
Every lifting surface (wing strip, tail, fin) is a plate with unit chord
direction c_hat (trailing -> leading edge) and unit normal n_hat. With u the
velocity of the AIR relative to the plate, minus its spanwise component:

    u_c = u . c_hat,   u_n = u . n_hat,   alpha = atan2(u_n, -u_c)
    CL = CL_max sin(2 alpha),   CD = CD0 + (CD_max - CD0) sin^2(alpha)
    dF = 1/2 rho |u|^2 c dr (CL l_hat + CD u_hat),
    l_hat = (u_n c_hat - u_c n_hat) / |u|   (perpendicular to u)

So air arriving at the leading edge with a small positive alpha (u_n > 0,
i.e. the air hits the -n_hat face, the "lower surface") gives a force mostly
along +n_hat, and the drag acts along the air velocity. Each strip force is
f_c c_hat + f_n n_hat: two scalars per strip.

Surface types (per wing pair, see docs/physics.md "Wing mechanisms"):

* camber delta (zero-lift angle shift): CL = CL_max a sin(2 alpha + 2 delta),
  CD = CD0 + (CD_max - CD0) sin^2(alpha + delta), with the peak factor
  a = 1 + K_CAMBER sin(2 delta) l (l = load side, +1 when the lower surface is
  loaded). ``rigid``: delta = camber_deg, fixed. ``membrane``: delta =
  camber_deg * l_m, where l_m follows tanh(sin(alpha) / sin(MEMBRANE_ALPHA))
  (the membrane billows towards the loaded side, the more the higher the
  load) with a lag of MEMBRANE_CHORDS chord lengths of travel; CD0 +=
  MEMBRANE_CD0.
* ``feathered``: one-way valves. The pressure forces (lift and the CD_max
  part of the drag; skin friction CD0 is not a pressure force) are
  multiplied by 1 - permeability * open, open = (1 - tanh(sin(alpha) /
  sin(VALVE_ALPHA))) / 2: 0 when air presses on the lower surface, 1 on the
  upper surface, smooth in between. Closed valves leak through gaps:
  CL_max *= 1 - VALVE_CL_LOSS * permeability, CD0 += VALVE_CD0 * permeability.

Every surface force is lift (perpendicular to u) plus drag (along u, with a
positive coefficient), so in still air no plate can do positive work on the
body: the only energy source is paid-for wing motion (and the wind).

How the per-step cost is kept low
---------------------------------
Numpy calls have a fixed overhead of about a microsecond, so the code below
minimises the NUMBER of array operations per physics step. The air velocity at
strip j is linear in the augmented body state x = (air at CoM, omega, 1, v_i):

    u_j = air + v_i - omega x p_j - w_j      (p_j position, w_j flapping velocity)
    u_c = [c, c x p, -c . w, c] . x,   u_n = [n, n x p, -n . w, n] . x

(the v_i columns are zero for the tail surfaces, which see no downwash).
Since the wing motion over a control period is prescribed, :meth:`AeroModel.prepare`
stacks these rows into one (2N, 10) matrix per physics step in advance, and
:meth:`AeroModel.wrench` needs one matrix product for the strip velocities,
the plate formula, and one matrix product back to a body wrench, whose rows
[c, p x c] are the same numbers.

Induced velocity
----------------
:class:`InducedFlow`: uniform momentum-theory (Glauert) inflow over the
wings, along minus the cycle-filtered wing force, with a Pitt-Peters lag;
see its docstring and docs/physics.md "Induced velocity".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import WingKinematics, cross3
from .spec import ModelSpec

RHO = 1.225  # air density, kg/m^3

# --- surface-model constants (justified in docs/physics.md) -------------------
K_CAMBER = 0.4            # CL peak gain per unit sin(2 delta) of camber
MEMBRANE_ALPHA = math.radians(15.0)   # angle of attack at which the billow is 76 % developed
MEMBRANE_CHORDS = 2.0     # billow lag: chord lengths of travel
MEMBRANE_CD0 = 0.01       # flutter / trailing-edge drag of a membrane
VALVE_ALPHA = math.radians(3.0)       # width of the valve's open/close transition
VALVE_CL_LOSS = 0.2       # closed-valve leakage: CL_max x (1 - 0.2 permeability)
VALVE_CD0 = 0.02          # gaps and shafts: CD0 + 0.02 permeability
LOAD_ALPHA = math.radians(3.0)        # width of the load-side switch of a rigid camber

# --- induced-flow constants ----------------------------------------------------
J_HOVER = 0.3             # advance ratio at which the momentum area is half-way
                          #   between the swept area (hover) and the span disc (forward flight)
CYCLE_F_MIN = 5.0         # Hz: the cycle filter is at most 1 / (2 * 5 Hz) = 0.1 s
PITT_PETERS = 4.0 / (3.0 * math.pi)   # inflow time constant = 0.42 R / V_T
V_TAU_MIN = 0.2           # m/s floor of the through-flow in that time constant
V_IND_MAX = 50.0          # m/s: hard clamp (never reached in normal flight)


def plate_force(u_c, u_n, k_lift, k_drag0, k_drag_extra):
    """Flat-plate force components (f_c along c_hat, f_n along n_hat).

    ``u_c``, ``u_n``: air velocity components relative to the plate.
    Coefficients for a plate of area A (chord * dr):
    ``k_lift = -2 CL_max (rho/2) A``, ``k_drag0 = CD0 (rho/2) A``,
    ``k_drag_extra = (CD_max - CD0) (rho/2) A``. Uses
    sin(2 alpha) = -2 u_n u_c / |u|^2 and sin^2(alpha) = u_n^2 / |u|^2, so no
    trigonometry is needed. Works on scalars and on arrays.
    """
    speed = np.hypot(u_c, u_n)
    un_over_speed = u_n / np.maximum(speed, 1e-12)
    lift = k_lift * (u_c * un_over_speed)                            # (rho/2) A CL |u|
    drag = k_drag0 * speed + k_drag_extra * (u_n * un_over_speed)    # (rho/2) A CD |u|
    return lift * u_n + drag * u_c, drag * u_n - lift * u_c


def surface_force(u_c, u_n, half_rho_area, cl_max, cd0, cd_max, sin2d, cos2d, load, perm):
    """General plate force with camber shift and valve (module docstring).

    All arguments are arrays over strips (or scalars). ``sin2d``/``cos2d``:
    sin and cos of twice the camber shift delta; ``load``: load side in
    [-1, 1] used by the peak factor; ``perm``: valve permeability (0 = none).
    Returns (f_c, f_n, open) with ``open`` the valve opening in [0, 1].
    """
    s2 = np.maximum(u_c * u_c + u_n * u_n, 1e-24)
    speed = np.sqrt(s2)
    sin2a = (-2.0 * u_n * u_c) / s2
    cos2a = (u_c * u_c - u_n * u_n) / s2
    S2 = sin2a * cos2d + cos2a * sin2d                 # sin(2 alpha + 2 delta)
    C2 = cos2a * cos2d - sin2a * sin2d                 # cos(2 alpha + 2 delta)
    cl = cl_max * (1.0 + K_CAMBER * sin2d * load) * S2
    cd_extra = (cd_max - cd0) * 0.5 * (1.0 - C2)
    opening = 0.5 * (1.0 - np.tanh(u_n / (speed * math.sin(VALVE_ALPHA))))
    valve = 1.0 - perm * opening
    k = half_rho_area * speed
    lift = k * cl * valve
    drag = k * (cd0 + cd_extra * valve)
    return lift * u_n + drag * u_c, drag * u_n - lift * u_c, opening


def skew(v: np.ndarray) -> np.ndarray:
    """Matrices S with (row vector a) @ S = a x v, for each row v of (K, 3)."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    o = np.zeros_like(x)
    return np.stack((np.stack((o, -z, y), axis=-1),
                     np.stack((z, o, -x), axis=-1),
                     np.stack((-y, x, o), axis=-1)), axis=1)


@dataclass
class AeroPlan:
    """Per-physics-step matrices for the n steps of a control period, for N
    surfaces (W*S wing strips, then the tail surfaces).

    velocity[k] @ x = [u_c (N), u_n (N)], with x = (air, omega, 1, v_i) (10,).
    f @ wrench_map[k] = (force, torque, wing force) (9,), f = [f_c (N), f_n (N)]
        scaled by area[k]; the last three columns sum the wing strips only.
    area[k] (2N,): exposed-area factor (folded hand, fanned tail), twice.
    power[k] (2N,): minus the flapping velocity of each strip along c and n.
    """

    velocity: np.ndarray         # (n, 2N, 10)
    wrench_map: np.ndarray       # (n, 2N, 9)
    area: np.ndarray             # (n, 2N)
    power: np.ndarray            # (n, 2N)


class AeroModel:
    """Aerodynamic wrench on the body from wings, tail surfaces and fuselage."""

    def __init__(self, spec: ModelSpec, kin: WingKinematics):
        half_rho = 0.5 * RHO
        self.kin = kin
        # Tail surfaces sit on the body x axis behind the CoM. At zero
        # deflection the chord is +x; a deflection d turns it about the
        # surface's span axis: c_hat = cos(d) x - sin(d) a,
        # n_hat = cos(d) a + sin(d) x, with a = z (tail) or y (fin). Positive
        # elevator = trailing edge up, positive rudder = trailing edge left.
        pos, axis, area, cmd_index = [], [], [], []
        tail = spec.tail
        if tail.h_area > 0:
            pos.append((-tail.h_arm, 0.0, 0.0))
            axis.append((0.0, 0.0, 1.0))
            area.append(tail.h_area)
            cmd_index.append(0)
        if tail.v_area > 0:
            pos.append((-tail.v_arm, 0.0, 0.0))
            axis.append((0.0, 1.0, 0.0))
            area.append(tail.v_area)
            cmd_index.append(1)
        n_tail = len(area)
        self.n_tail = n_tail
        self.tail_pos = np.array(pos).reshape(n_tail, 3)
        self.tail_axis = np.array(axis).reshape(n_tail, 3)
        self.tail_cmd = np.array(cmd_index, dtype=int)  # 0 = elevator, 1 = rudder
        self.tail_fans = np.array([c == 0 for c in cmd_index], dtype=bool)
        self.x_hat = np.array([1.0, 0.0, 0.0])

        self.n_wings = kin.n_wings
        self.n_strips = kin.n_strips
        self.n_wing_strips = kin.n_wings * kin.n_strips
        self.n = self.n_wing_strips + n_tail
        aero = spec.aero

        # Per-surface constants (wing strips row-major (wing, strip), then tail).
        area_all = np.concatenate((kin.strip_area.ravel(), np.asarray(area, float)))
        self.half_rho_area = half_rho * area_all
        cl_max, cd0, perm, camber, membrane, chord = [], [], [], [], [], []
        for w in range(kin.n_wings):
            pair = spec.wings[kin.pair[w]]
            c0 = float(kin.cd0[w, 0])
            clm = aero.CL_max
            p = 0.0
            if pair.surface == "feathered":
                p = pair.permeability
            elif pair.surface == "membrane":
                c0 += MEMBRANE_CD0
            S = kin.n_strips
            # Valves on the strips whose centre lies outboard of valve_from
            # (default 0: the whole wing), e.g. free outer feathers as slats.
            valved = kin.strip_rho[w] >= pair.valve_from
            p_s = np.where(valved, p, 0.0)
            cl_max += list(clm * (1.0 - VALVE_CL_LOSS * p_s))
            cd0 += list(c0 + VALVE_CD0 * p_s)
            perm += list(p_s)
            camber += [math.radians(pair.camber_deg)] * S
            membrane += [pair.surface == "membrane"] * S
            chord += list(kin.strip_chord_len[w])
        cl_max += [aero.CL_max] * n_tail
        cd0 += [aero.CD0] * n_tail
        perm += [0.0] * n_tail
        camber += [0.0] * n_tail
        membrane += [False] * n_tail
        chord += [1.0] * n_tail
        self.cl_max = np.array(cl_max)
        self.cd0 = np.array(cd0)
        self.cd_max = aero.CD_max
        self.perm = np.array(perm)
        self.camber = np.array(camber)
        self.membrane = np.array(membrane)
        self.local_chord = np.array(chord)
        self.any_perm = bool(np.any(self.perm > 0))
        self.any_membrane = bool(np.any(self.membrane))
        self.rigid_camber = bool(np.any((self.camber != 0) & ~self.membrane))
        # Plain flat plates everywhere: the cheaper original formula.
        self.plain = not (self.any_perm or self.any_membrane or self.rigid_camber)
        self.k_lift = -2.0 * self.cl_max * self.half_rho_area
        self.k_drag0 = self.cd0 * self.half_rho_area
        self.k_drag_extra = (self.cd_max - self.cd0) * self.half_rho_area
        self.sin2d0 = np.sin(2.0 * self.camber)
        self.cos2d0 = np.cos(2.0 * self.camber)
        self.load_m = np.zeros(self.n)      # membrane load side state, in [-1, 1]
        self.opening = np.zeros(self.n)     # last valve openings (feathered strips)
        self.camber_now = np.where(self.membrane, 0.0, self.camber)  # current shift (rad)
        self.body_k = half_rho * spec.body.CdA
        self.tail_downwash = 0.0            # see prepare(); wind_tunnel(tail_downwash=)
        self.tail_downwash_model = None     # "momentum": set per control period by the sim
        self.h_tail_pos = (np.array((-tail.h_arm, 0.0, 0.0)) if tail.h_area > 0 else None)
        self._sign = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
        self._wrench_cols = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9])

    def reset(self) -> None:
        self.load_m[:] = 0.0
        self.opening[:] = 0.0
        self.camber_now = np.where(self.membrane, 0.0, self.camber)

    def tail_frames(self, deflections: np.ndarray):
        """Chord and normal of the tail surfaces, (n, T, 3) each, from
        (n, 2) (elevator, rudder) deflections."""
        delta = deflections[:, self.tail_cmd][..., None]
        cos_d, sin_d = np.cos(delta), np.sin(delta)
        chord = cos_d * self.x_hat - sin_d * self.tail_axis
        normal = cos_d * self.tail_axis + sin_d * self.x_hat
        return chord, normal

    def prepare(self, chord, normal, pos, vel, area_factor, deflections, tail_fan) -> AeroPlan:
        """Build the per-step matrices for n physics steps.

        Args:
            chord, normal, pos, vel: (n, W, S, 3) strip chord / normal unit
                vectors, positions and flapping velocities (body frame).
            area_factor: (n, W, S) exposed-area factor of the strips.
            deflections: (n, 2) elevator and rudder angles.
            tail_fan: (n,) horizontal-tail area factor.
        """
        n = chord.shape[0]
        nw = self.n_wing_strips
        c = chord.reshape(n, nw, 3)
        nn = normal.reshape(n, nw, 3)
        p = pos.reshape(n, nw, 3)
        w = vel.reshape(n, nw, 3)
        af = area_factor.reshape(n, nw)
        if self.n_tail:
            tc, tn = self.tail_frames(deflections)
            c = np.concatenate((c, tc), axis=1)
            nn = np.concatenate((nn, tn), axis=1)
            p = np.concatenate((p, np.broadcast_to(self.tail_pos, (n, self.n_tail, 3))), axis=1)
            w = np.concatenate((w, np.zeros((n, self.n_tail, 3))), axis=1)
            fan = np.where(self.tail_fans, tail_fan[:, None], 1.0)
            af = np.concatenate((af, fan), axis=1)
        N = self.n
        v = np.zeros((n, 2 * N, 10))
        cn = np.concatenate((c, nn), axis=1)                          # (n, 2N, 3)
        p2 = np.concatenate((p, p), axis=1)
        w2 = np.concatenate((w, w), axis=1)
        v[..., :3] = cn
        v[..., 3:6] = cross3(cn, p2)
        v[..., 6] = -(cn * w2).sum(-1)
        v[:, :nw, 7:] = c[:, :nw]
        v[:, N:N + nw, 7:] = nn[:, :nw]
        # Wrench rows (c, p x c) = (c, -(c x p)); the wing-force columns are
        # the v_i columns (c or n on wing rows, 0 on tail rows).
        wrench_map = v[..., self._wrench_cols] * self._sign
        if self.tail_downwash and self.n_tail:
            # Offline sensitivity only (default 0: the tail sees the free
            # stream): the tail sees tail_downwash x the wings' induced
            # velocity. Set after wrench_map, so the tail's force does not
            # enter the momentum disc.
            v[:, nw:N, 7:] = self.tail_downwash * c[:, nw:]
            v[:, N + nw:, 7:] = self.tail_downwash * nn[:, nw:]
        return AeroPlan(v, wrench_map, np.concatenate((af, af), axis=1), v[..., 6])

    def wrench(self, plan: AeroPlan, step: int, x: np.ndarray, dt: float = 0.0):
        """Aerodynamic wrench about the CoM in the body frame, power and the
        wings' own force.

        Args:
            plan: from :meth:`prepare`; ``step`` indexes its physics steps.
            x: (10,) augmented state: air velocity relative to the CoM (wind -
                v, body frame), body angular velocity, 1, induced velocity.
            dt: physics step, for the membrane lag.

        Returns:
            wrench (6,): force (N) and torque (N m), body frame.
            power (W): aerodynamic power the wings put into the air, the sum
                over strips of max(0, -F . v_flap).
            wing_force (3,): total force of the wing strips (body frame).
        """
        N = self.n
        u = np.dot(plan.velocity[step], x)
        u_c, u_n = u[:N], u[N:]
        if self.plain:
            f_c, f_n = plate_force(u_c, u_n, self.k_lift, self.k_drag0, self.k_drag_extra)
        else:
            f_c, f_n = self._general(u_c, u_n, dt)
        f = np.concatenate((f_c, f_n))
        f *= plan.area[step]
        out = np.dot(f, plan.wrench_map[step])
        wrench, wing_force = out[:6], out[6:]
        work = f * plan.power[step]                                      # -F . v_flap terms
        power = float(np.maximum(work[:N] + work[N:], 0.0).sum())

        ax, ay, az = x[:3].tolist()                                      # fuselage drag
        drag = self.body_k * math.sqrt(ax * ax + ay * ay + az * az)
        wrench[0] += drag * ax
        wrench[1] += drag * ay
        wrench[2] += drag * az
        return wrench, power, wing_force

    def _general(self, u_c, u_n, dt):
        """Surface model with camber, membrane billow and valves."""
        if self.any_membrane:
            speed = np.sqrt(u_c * u_c + u_n * u_n) + 1e-12
            target = np.tanh(u_n / (speed * math.sin(MEMBRANE_ALPHA)))
            a = 1.0 - np.exp(-dt * speed / (MEMBRANE_CHORDS * self.local_chord))
            self.load_m += np.where(self.membrane, a * (target - self.load_m), 0.0)
            delta = np.where(self.membrane, self.camber * self.load_m, self.camber)
            self.camber_now = delta
            sin2d, cos2d = np.sin(2.0 * delta), np.cos(2.0 * delta)
            load = np.where(self.membrane, self.load_m, 0.0)
        else:
            sin2d, cos2d = self.sin2d0, self.cos2d0
            load = 0.0
        if self.rigid_camber:
            speed = np.sqrt(u_c * u_c + u_n * u_n) + 1e-12
            rigid_load = np.tanh(u_n / (speed * math.sin(LOAD_ALPHA)))
            load = np.where(self.membrane, load, rigid_load)
        f_c, f_n, opening = surface_force(u_c, u_n, self.half_rho_area, self.cl_max, self.cd0,
                                          self.cd_max, sin2d, cos2d, load, self.perm)
        if self.any_perm:
            self.opening = opening
        return f_c, f_n


def lens_area(r1: float, r2: float, d: float) -> float:
    """Overlap area of two circles of radii r1, r2 with centres d apart."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a = r1 * r1 * math.acos(max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2 * d * r1))))
    b = r2 * r2 * math.acos(max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2 * d * r2))))
    c = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return a + b - c


def momentum_ratio(x: float, p: float) -> float:
    """Induced velocity over its hover value, u = v_i / v_h, from momentum
    theory with axial through-flow x = V_c / v_h (> 0: climb-like, the air
    already flows through the disc in the induced direction) and edgewise
    flow p = V_p / v_h.

    * x >= 0 (normal working state): u^2 ((x + u)^2 + p^2) = 1 (Glauert).
    * x < 0 (descent): u = min(u_edge, u_axial) with u_edge the x = 0 root and
      u_axial = 1 for -2 <= x < 0 (the vortex-ring state, where momentum
      theory has no valid solution, is held at the hover value) and the
      windmill-brake root -x/2 - sqrt(x^2/4 - 1) for x < -2.
    Single-valued and continuous in x and p, never NaN.
    """
    xc = x if x > 0.0 else 0.0
    # Newton on g(u) = u^2 ((xc + u)^2 + p^2) - 1 (monotone for u > 0).
    u = 1.0 / max(1.0, math.hypot(xc, p))
    for _ in range(8):
        a = xc + u
        q = a * a + p * p
        g = u * u * q - 1.0
        dg = 2.0 * u * q + 2.0 * u * u * a
        step = g / dg
        u = u - step if u - step > 0.5 * u else 0.5 * u
        if abs(step) < 1e-10 * u:
            break
    if x < -2.0:
        u = min(u, -0.5 * x - math.sqrt(0.25 * x * x - 1.0))
    return u


def wake_tail_factor(tail_pos, centre, air, v_ind, area: float, edge: float = 0.1) -> float:
    """Multiple k of the wings' induced velocity seen at a tail point, from
    a uniformly loaded actuator disc (offline option ``tail_downwash=
    "momentum"``; the default model gives the tail the free stream).

    The disc (area ``area``, radius R = sqrt(area / pi), centre ``centre``)
    sheds its wake along e = (air + v_ind) / |air + v_ind| (body frame; ``air``
    is the velocity of the air relative to the body at the CoM, ``v_ind`` the
    induced velocity at the disc). On the wake axis the induced velocity grows
    from its disc value to twice that far downstream:
    g(xi) = 1 + xi / sqrt(xi^2 + R^2), xi the distance from the disc along e
    (upstream, xi < 0, it decays). Downstream the slipstream contracts by
    continuity to R_w = R sqrt(|air + v| / |air + g v|). A point at a radial
    distance r from the axis gets k = g (1 - tanh((r - R_w) / (edge R))) / 2:
    the full g inside the slipstream, nothing outside it.
    """
    air = np.asarray(air, float)
    v = np.asarray(v_ind, float)
    u0 = air + v
    n0 = float(np.linalg.norm(u0))
    if area <= 0.0 or n0 < 1e-9 or float(np.linalg.norm(v)) < 1e-9:
        return 0.0
    e = u0 / n0
    R = math.sqrt(area / math.pi)
    d = np.asarray(tail_pos, float) - np.asarray(centre, float)
    xi = float(d @ e)
    r = float(np.linalg.norm(d - xi * e))
    g = 1.0 + xi / math.sqrt(xi * xi + R * R)
    r_w = R
    if xi > 0.0:
        r_w = R * math.sqrt(n0 / max(float(np.linalg.norm(air + g * v)), 1e-9))
    return float(g * 0.5 * (1.0 - math.tanh((r - r_w) / (edge * R))))


class InducedFlow:
    """Uniform momentum-theory inflow over all wing strips (body frame).

    Each physics step, with F the total force of the wing strips:

    1. Cycle filter: F_bar += a (F - F_bar), time constant
       1 / (2 max(f, 5 Hz)): half a wingbeat (at most 0.1 s when gliding).
    2. Disc: T = |F_bar|, induced direction d = -F_bar / T. Per wing pair,
       the momentum area blends the area swept by the wings in hover,
       Phi_pp R_tip^2 (Phi_pp = 2 x stroke amplitude <= pi, R_tip = hinge
       offset + hinge-to-tip distance), with the Prandtl span disc
       pi R_span^2 (R_span = half the projected tip-to-tip span) of forward
       flight: A = Phi R_tip^2 (1 - w) + pi R_span^2 w, w = J^2 / (J0^2 + J^2),
       J = V_edge / U_flap the advance ratio (edgewise airspeed over mean tip
       flapping speed 4 f A_half R_tip; w = 1 when the wings do not flap),
       never below the pair's planform area. Two pairs share their air: the
       area is the union of two discs of those areas, centres at the pairs'
       hinges (lens overlap).
    3. Glauert: v_h^2 = T / (2 rho A); steady magnitude v_ss = v_h
       momentum_ratio(V_c / v_h, V_p / v_h) with V_c = V . d, V_p the rest of
       the airspeed V (air relative to the aircraft): v_ss = T / (2 rho A
       |V + v_ss d|) in normal working states.
    4. Pitt-Peters lag: v += (1 - exp(-dt / tau)) (v_ss d - v), tau =
       0.42 R / V_T, R = sqrt(A / pi), V_T = |V + v_ss d| (>= 0.2 m/s).
    """

    def __init__(self, spec: ModelSpec, kin: WingKinematics):
        self.kin = kin
        self.n_pairs = len(spec.wings)
        self.pair_wings = [np.flatnonzero(kin.pair == p) for p in range(self.n_pairs)]
        self.root_y = np.array([abs(w.root[1]) for w in spec.wings])
        self.centre = np.array([(w.root[0], 0.0, w.root[2]) for w in spec.wings])
        self.plan_area = np.array([2.0 * w.area for w in spec.wings])
        self.hand_area_frac = np.array([
            float(kin.strip_area[self.pair_wings[p][0]][kin.hand[self.pair_wings[p][0]]].sum()
                  / kin.strip_area[self.pair_wings[p][0]].sum()) for p in range(self.n_pairs)])
        self.reset()

    def reset(self) -> None:
        self.force = np.zeros(3)     # cycle-filtered wing force (body frame)
        self.v = np.zeros(3)         # induced velocity of the air at the wings (body frame)
        self.area = 0.0
        self.v_h = 0.0
        self.thrust = 0.0
        # Per-pair disc geometry for the current control period.
        self.r_tip = np.zeros(self.n_pairs)
        self.r_span = np.zeros(self.n_pairs)
        self.phi_pp = np.zeros(self.n_pairs)
        self.u_flap = np.zeros(self.n_pairs)
        self.a_min = self.plan_area.copy()
        self._a_c, self._k_h, self._tau_r = 0.1, 0.0, 0.0

    def set_geometry(self, amp: np.ndarray, fold: np.ndarray, freq: float,
                     air: np.ndarray | None = None, dt: float | None = None) -> None:
        """Disc geometry and momentum area for the next control period, from
        the per-wing stroke amplitude (rad), fold (rad), the effective
        wingbeat frequency and the current airspeed (body frame; it sets the
        advance ratio). The area is held over the control period (at most
        10 ms)."""
        kin = self.kin
        tip = kin.tip_distance(fold)
        reach = kin.lateral_reach(fold)
        for p, idx in enumerate(self.pair_wings):
            a_half = float(np.mean(amp[idx]))
            self.r_tip[p] = self.root_y[p] + float(np.mean(tip[idx]))
            self.r_span[p] = self.root_y[p] + float(np.mean(reach[idx]))
            self.phi_pp[p] = min(math.pi, 2.0 * a_half)
            self.u_flap[p] = 4.0 * freq * a_half * self.r_tip[p]
            exposed = 1.0 - self.hand_area_frac[p] * (
                1.0 - float(np.mean(kin.hand_area_factor(fold)[idx])))
            self.a_min[p] = self.plan_area[p] * exposed
        if dt is not None:
            self._a_c = 1.0 - math.exp(-dt * 2.0 * max(freq, CYCLE_F_MIN))
        # Edgewise airspeed relative to the current disc axis (the filtered
        # force; body z before any force has built up).
        T = float(np.linalg.norm(self.force))
        d = -self.force / T if T > 1e-12 else np.array([0.0, 0.0, -1.0])
        air = np.zeros(3) if air is None else np.asarray(air, float)
        vp = float(np.linalg.norm(air - (air @ d) * d))
        areas = []
        for p in range(self.n_pairs):
            uf = self.u_flap[p]
            if uf > 1e-9:
                j2 = (vp / uf) ** 2
                w = j2 / (J_HOVER * J_HOVER + j2)
            else:
                w = 1.0
            rt, rs = self.r_tip[p], self.r_span[p]
            a = self.phi_pp[p] * rt * rt * (1.0 - w) + math.pi * rs * rs * w
            areas.append(max(a, self.a_min[p]))
        if self.n_pairs == 1:
            A = areas[0]
        else:
            r1, r2 = math.sqrt(areas[0] / math.pi), math.sqrt(areas[1] / math.pi)
            dc = float(np.linalg.norm(self.centre[0] - self.centre[1]))
            A = areas[0] + areas[1] - lens_area(r1, r2, dc)
        self.area = A
        self._k_h = 1.0 / (2.0 * RHO * A)
        self._tau_r = PITT_PETERS * math.sqrt(A / math.pi)

    _a_c = 0.1
    _k_h = 0.0
    _tau_r = 0.0

    def update(self, wing_force: np.ndarray, air: np.ndarray, dt: float, freq: float = 0.0
               ) -> np.ndarray:
        """Advance one physics step; returns the induced velocity (body frame).
        (``freq`` is unused: the cycle filter rate is set by set_geometry.)"""
        fb = self.force
        fb += self._a_c * (wing_force - fb)
        fx, fy, fz = fb.tolist()
        T = math.sqrt(fx * fx + fy * fy + fz * fz)
        self.thrust = T
        v = self.v
        if T < 1e-12 or self._k_h <= 0.0:
            tx = ty = tz = 0.0
            v_t_flow = 0.0
            self.v_h = 0.0
        else:
            dx, dy, dz = -fx / T, -fy / T, -fz / T
            vx, vy, vz = air.tolist()
            vc = vx * dx + vy * dy + vz * dz
            px, py, pz = vx - vc * dx, vy - vc * dy, vz - vc * dz
            vp = math.sqrt(px * px + py * py + pz * pz)
            v_h = math.sqrt(T * self._k_h)
            self.v_h = v_h
            v_ss = v_h * momentum_ratio(vc / v_h, vp / v_h)
            tx, ty, tz = v_ss * dx, v_ss * dy, v_ss * dz
            v_t_flow = math.sqrt(vp * vp + (vc + v_ss) ** 2)
        if self._tau_r <= 0.0:
            return v
        a_i = 1.0 - math.exp(-dt * max(v_t_flow, V_TAU_MIN) / self._tau_r)
        v[0] += a_i * (tx - v[0])
        v[1] += a_i * (ty - v[1])
        v[2] += a_i * (tz - v[2])
        mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if mag > V_IND_MAX:
            v *= V_IND_MAX / mag
        return v
