"""Slow flight, hover, descent and take-off: the force balance of a flapping
model in any flight direction and body attitude (offline study tool; no
score uses it, the default aerodynamic model is unchanged).

The wind tunnel (``sim.wind_tunnel``) holds the body still in a stream given
in the body frame. Slow flight needs that stream in *world* terms: airspeed
``V`` along a flight path at angle ``gamma`` (positive climbing, negative
descending) with the body pitched ``pitch`` nose-up. A bird in slow flight
pitches its body up 30-60 deg; with a body-fixed stroke plane this tilts the
stroke path down-and-forward / up-and-back. :func:`flight_point` returns the
mean aerodynamic force in world axes (horizontal along the path heading,
vertical up), the pitching moment and the power, so that

* level, unaccelerated flight at ``V`` needs ``fx = 0``, ``fz = W`` and
  ``ty = 0`` (``W`` = m g; gravity is not in the tunnel);
* hover is ``V = 0`` (any ``gamma``);
* a steady descent at sink rate ``w`` and ground speed ``u`` is ``V =
  hypot(u, w)``, ``gamma = -atan2(w, u)``, again with ``fx = 0``, ``fz = W``.

:func:`trim` solves the force balance for chosen unknowns (pitch, elevator,
flap rate, ...) by a damped Broyden iteration inside bounds; it reports
whether a solution was found and which unknowns ended on a bound, so a
missing trim is never confused with a limit of the search. With
``pitch_free=True`` the pitching moment is left out of the equations (and
reported): the force balance with the pitch moment unbalanced, which the
caller must label as such.

:func:`minimize_box` is a small deterministic Nelder-Mead in a box (no extra
dependency): the optimiser of the slow-flight study, with a fixed budget of
evaluations so runs are reproducible.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import mujoco
import numpy as np

from .controller import Command
from .kinematics import quat_from_euler
from .sim import GRAVITY, wind_tunnel
from .spec import ModelSpec

D = math.pi / 180.0


@dataclass
class FlightPoint:
    """Mean loads at one flight condition (world axes, gravity excluded)."""
    V: float                    # airspeed (m/s)
    gamma_deg: float            # flight-path angle, > 0 climbing
    pitch_deg: float            # body pitch, nose up > 0
    fx: float                   # horizontal force along the heading (N), > 0 forward
    fz: float                   # vertical force (N), > 0 up
    ty: float                   # pitching moment about the CoM (N m), > 0 nose DOWN
    power: float                # counted aerodynamic (+ inertial) power (W)
    weight: float               # m g (N)
    induced: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tail_downwash: float = 0.0  # mean multiple of the induced velocity at the tail

    @property
    def along_path(self) -> float:
        """Force along the flight path (N), > 0 accelerates."""
        if self.V <= 0.0:
            return self.fx
        g = self.gamma_deg * D
        return self.fx * math.cos(g) + self.fz * math.sin(g)

    @property
    def normal_to_path(self) -> float:
        """Force normal to the path, upward side (N)."""
        g = self.gamma_deg * D
        return -self.fx * math.sin(g) + self.fz * math.cos(g)

    @property
    def vertical_ratio(self) -> float:
        """Vertical force over the weight."""
        return self.fz / self.weight


def body_rotation(pitch_deg: float) -> np.ndarray:
    """Body -> world rotation for a pure pitch (nose up > 0)."""
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, quat_from_euler(0.0, pitch_deg * D, 0.0))
    return R.reshape(3, 3)


def flight_point(spec: ModelSpec, command: Command, V: float, gamma_deg: float = 0.0,
                 pitch_deg: float = 0.0, aero_model=None, cycles: int = 4,
                 governor: bool = True, settle: float | None = None,
                 tail_downwash: float | str = 0.0) -> FlightPoint:
    """Wind-tunnel the model flying at airspeed ``V`` along a path at
    ``gamma_deg`` with the body pitched ``pitch_deg``; forces in world axes."""
    R = body_rotation(pitch_deg)
    g = gamma_deg * D
    v_world = V * np.array([math.cos(g), 0.0, math.sin(g)])
    r = wind_tunnel(spec, command, airspeed=R.T @ v_world, euler=(0.0, pitch_deg * D, 0.0),
                    cycles=cycles, aero_model=aero_model, governor=governor, settle=settle,
                    tail_downwash=tail_downwash)
    F = R @ r.force
    return FlightPoint(V=float(V), gamma_deg=float(gamma_deg), pitch_deg=float(pitch_deg),
                       fx=float(F[0]), fz=float(F[2]), ty=float(r.torque[1]),
                       power=float(r.power), weight=spec.mass * GRAVITY,
                       induced=R @ r.induced if r.induced is not None else np.zeros(3),
                       tail_downwash=float(r.tail_downwash))


# --------------------------------------------------------------------------------------
# trim
# --------------------------------------------------------------------------------------
@dataclass
class TrimResult:
    ok: bool                    # residuals within tolerance and no unknown on a bound
    x: dict                     # unknown -> value (deg, Hz or factor)
    point: FlightPoint
    residual: np.ndarray        # (fx - fx_target, fz - fz_target[, ty]) at the end
    on_bound: list              # unknowns that ended on a bound
    evaluations: int
    pitch_free: bool            # True: the pitching moment was NOT balanced


#: Unknowns trim() knows: name -> (Command field or "pitch", scale to SI)
_UNKNOWNS = {"pitch": ("pitch", 1.0), "elevator": ("elevator", D), "freq": ("freq", 1.0),
             "feather_bias": ("feather_bias", D), "feather_amp": ("feather_amp", D),
             "tail_fan": ("tail_fan", 1.0)}


def trim(spec: ModelSpec, command: Command, V: float, gamma_deg: float = 0.0,
         unknowns: Sequence[str] = ("pitch", "elevator", "freq"), guess: Sequence[float] = (),
         bounds: dict | None = None, fx_target: float = 0.0, fz_target: float | None = None,
         pitch_free: bool = False, pitch_deg: float = 0.0, aero_model=None, cycles: int = 4,
         governor: bool = True, tail_downwash: float | str = 0.0, tol_force: float = 0.02, tol_moment: float = 0.003, max_iter: int = 14,
         steps: dict | None = None) -> TrimResult:
    """Solve the force balance at airspeed ``V`` on the path ``gamma_deg``.

    Equations: ``fx = fx_target`` (default 0), ``fz = fz_target`` (default
    the weight) and, unless ``pitch_free``, ``ty = 0``. ``unknowns`` (as
    many as equations) are names of :data:`_UNKNOWNS`; ``pitch`` and angle
    fields in degrees, ``freq`` in Hz, ``tail_fan`` a factor. ``bounds``:
    name -> (lo, hi); defaults pitch -30..90 deg, elevator within the
    tail's limit, freq 0..f_max, feather fields +/-limits, tail fan within
    the spec. Every other command field comes from ``command``.
    """
    unknowns = list(unknowns)
    n_eq = 2 if pitch_free else 3
    if len(unknowns) != n_eq:
        raise ValueError(f"{n_eq} equations need {n_eq} unknowns, got {unknowns}")
    lim = spec.limits
    b = {"pitch": (-30.0, 90.0), "elevator": (-spec.tail.elevator_max_deg, spec.tail.elevator_max_deg),
         "freq": (0.0, lim.f_max), "feather_bias": (-lim.feather_bias_max_deg, lim.feather_bias_max_deg),
         "feather_amp": (0.0, lim.feather_amp_max_deg),
         "tail_fan": (spec.tail.fan_min, spec.tail.fan_max)}
    b.update(bounds or {})
    lo = np.array([b[u][0] for u in unknowns], float)
    hi = np.array([b[u][1] for u in unknowns], float)
    base = dataclasses.asdict(command)
    start = {"pitch": 10.0, "elevator": 0.0, "freq": base.get("freq") or lim.f_max,
             "feather_bias": math.degrees(base.get("feather_bias") or 0.0),
             "feather_amp": math.degrees(base.get("feather_amp") or 0.0),
             "tail_fan": base.get("tail_fan") or 1.0}
    x = np.array([guess[i] if i < len(guess) else start[u] for i, u in enumerate(unknowns)], float)
    x = np.clip(x, lo, hi)
    W = spec.mass * GRAVITY
    fz_t = W if fz_target is None else fz_target
    step = {"pitch": 2.0, "elevator": 3.0, "freq": 0.2, "feather_bias": 2.0, "feather_amp": 2.0,
            "tail_fan": 0.1}
    step.update(steps or {})
    count = [0]

    def evaluate(xv):
        kw = dict(base)
        pitch = float(pitch_deg)
        for u, v in zip(unknowns, xv):
            name, scale = _UNKNOWNS[u]
            if name == "pitch":
                pitch = float(v)
            else:
                kw[name] = float(v) * scale
        count[0] += 1
        p = flight_point(spec, Command(**kw), V, gamma_deg, pitch, aero_model=aero_model,
                         cycles=cycles, governor=governor, tail_downwash=tail_downwash)
        res = [p.fx - fx_target, p.fz - fz_t] + ([] if pitch_free else [p.ty])
        return np.array(res), p

    scale = np.array([1.0, 1.0] + ([] if pitch_free else [1.0 / 0.15]))   # moment ~ force x 0.15 m
    r, p = evaluate(x)
    J = np.zeros((n_eq, n_eq))
    for j, u in enumerate(unknowns):
        h = step[u] * (1.0 if x[j] + step[u] <= hi[j] else -1.0)
        xp = x.copy()
        xp[j] += h
        rp, _ = evaluate(xp)
        J[:, j] = (rp - r) / h
    tol = np.array([tol_force, tol_force] + ([] if pitch_free else [tol_moment]))
    best = (np.abs(r * scale).sum(), x.copy(), r.copy(), p)
    for _ in range(max_iter):
        if np.all(np.abs(r) <= tol):
            break
        try:
            dx = -np.linalg.lstsq(J * scale[:, None], r * scale, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        dx = np.clip(dx, -4 * np.array([step[u] for u in unknowns]),
                     4 * np.array([step[u] for u in unknowns]))
        xn = np.clip(x + dx, lo, hi)
        s = xn - x
        if np.linalg.norm(s) < 1e-9:
            break
        rn, pn = evaluate(xn)
        J += np.outer(rn - r - J @ s, s) / (s @ s)       # Broyden update
        x, r, p = xn, rn, pn
        if np.abs(r * scale).sum() < best[0]:
            best = (np.abs(r * scale).sum(), x.copy(), r.copy(), p)
    _, x, r, p = best
    on_bound = [u for u, v, a, z in zip(unknowns, x, lo, hi)
                if v <= a + 1e-6 or v >= z - 1e-6]
    ok = bool(np.all(np.abs(r) <= tol) and not on_bound)
    return TrimResult(ok=ok, x=dict(zip(unknowns, map(float, x))), point=p, residual=r,
                      on_bound=on_bound, evaluations=count[0], pitch_free=pitch_free)


# --------------------------------------------------------------------------------------
# bounded Nelder-Mead
# --------------------------------------------------------------------------------------
@dataclass
class OptResult:
    x: np.ndarray               # best point (original units)
    f: float                    # best objective value (minimised)
    evaluations: int
    history: list               # (x, f, extra) of every evaluation, in order


def minimize_box(fun: Callable, x0: Sequence[float], lo: Sequence[float], hi: Sequence[float],
                 budget: int = 150, step: float = 0.2, ftol: float = 1e-4) -> OptResult:
    """Minimise ``fun(x)`` over the box [lo, hi] with Nelder-Mead on
    coordinates scaled to [0, 1] (points are clipped into the box).
    ``fun`` returns a float, or (float, extra) to keep ``extra`` in the
    history. Deterministic: the same inputs give the same evaluations.
    Stops after ``budget`` evaluations or when the simplex's values agree
    within ``ftol``."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = np.where(hi > lo, hi - lo, 1.0)
    n = len(lo)
    history = []

    def f(u):
        u = np.clip(u, 0.0, 1.0)
        x = lo + u * span
        out = fun(x)
        val, extra = (out if isinstance(out, tuple) else (out, None))
        val = float(val) if math.isfinite(val) else 1e30
        history.append((x.copy(), val, extra))
        return val

    u0 = np.clip((np.asarray(x0, float) - lo) / span, 0.0, 1.0)
    simplex = [u0]
    for i in range(n):
        u = u0.copy()
        u[i] = u[i] + step if u[i] + step <= 1.0 else u[i] - step
        simplex.append(u)
    simplex = np.array(simplex)
    vals = np.array([f(u) for u in simplex])
    while len(history) < budget:
        order = np.argsort(vals, kind="stable")
        simplex, vals = simplex[order], vals[order]
        if abs(vals[-1] - vals[0]) <= ftol * (1.0 + abs(vals[0])):
            break
        centroid = simplex[:-1].mean(axis=0)
        ur = np.clip(centroid + (centroid - simplex[-1]), 0.0, 1.0)
        fr = f(ur)
        if fr < vals[0]:
            ue = np.clip(centroid + 2.0 * (centroid - simplex[-1]), 0.0, 1.0)
            fe = f(ue)
            simplex[-1], vals[-1] = (ue, fe) if fe < fr else (ur, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = ur, fr
        else:
            uc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), 0.0, 1.0)
            fc = f(uc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = uc, fc
            else:                                            # shrink towards the best
                for i in range(1, n + 1):
                    if len(history) >= budget:
                        break
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i])
    k = int(np.argmin([h[1] for h in history]))
    return OptResult(x=history[k][0], f=history[k][1], evaluations=len(history), history=history)
