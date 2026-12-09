"""Flapping crank-rocker: kinematics, synthesis and comparison with the sim.

Planar four-bar in the front (y-z) plane of the LEFT wing; the right wing is
its mirror image, driven by the counter-rotating twin of the crank gear, so
both wings always move symmetrically (the simulator's symmetric stroke).

    H  flap hinge (y = HINGE_Y, z = HINGE_Z), the yoke (rocker) turns about it
    P  conrod pin on the yoke lever, |HP| = ROCKER_R, at angle
       psi = phi + pi + delta from +y (delta = ROCKER_DELTA_DEG): the lever
       points inboard, so when the wing goes up (phi > 0) the lever goes down
    O  crank centre (y = OUT_GEAR_Y, z = HINGE_Z + CRANK_DZ)
    Q  crank pin, |OQ| = CRANK_A at crank angle theta (from +y, counter-
       clockwise seen from the front)
    |PQ| = CONROD_B

phi is the simulator's stroke angle (ornizoo/kinematics.py: phi > 0 swings
the tip up for a 90 deg stroke plane). Pure numpy.
"""

from __future__ import annotations

import math

import numpy as np

from ..cad import params as P


def geometry(R=None, delta_deg=None, a=None, b=None, crank_dz=None, crank_y=None):
    R = P.ROCKER_R if R is None else R
    delta = math.radians(P.ROCKER_DELTA_DEG if delta_deg is None else delta_deg)
    a = P.CRANK_A if a is None else a
    b = P.CONROD_B if b is None else b
    H = np.array([P.HINGE_Y, P.HINGE_Z])
    O = np.array([P.OUT_GEAR_Y if crank_y is None else crank_y,
                  P.HINGE_Z + (P.CRANK_DZ if crank_dz is None else crank_dz)])
    return H, O, R, delta, a, b


def solve(theta, **kw):
    """Stroke angle phi (rad), transmission angle mu (rad), and the pin
    positions P, Q (2, n) for crank angles ``theta`` (rad, array)."""
    H, O, R, delta, a, b = geometry(**kw)
    theta = np.atleast_1d(np.asarray(theta, float))
    Q = O[:, None] + a * np.vstack([np.cos(theta), np.sin(theta)])
    d = Q - H[:, None]
    dist = np.hypot(d[0], d[1])
    cosg = (R * R + dist ** 2 - b * b) / (2.0 * R * dist)
    if np.any(np.abs(cosg) > 1.0):
        raise ValueError("linkage cannot be assembled (Grashof / length error)")
    psi = np.arctan2(d[1], d[0]) - np.arccos(cosg)
    phi = np.unwrap(psi - math.pi - delta)
    phi = (phi + math.pi) % (2.0 * math.pi) - math.pi
    Pp = H[:, None] + R * np.vstack([np.cos(psi), np.sin(psi)])
    rod, lever = Pp - Q, Pp - H[:, None]
    mu = np.arccos(np.clip((rod * lever).sum(0) / (np.hypot(*rod) * R), -1.0, 1.0))
    return phi, mu, Pp, Q


def harmonic_fit(theta, phi):
    """First-harmonic fit phi ~ c0 + A sin(theta - theta0). Returns
    (A, theta0, c0, rms residual), angles in rad."""
    M = np.vstack([np.sin(theta), np.cos(theta), np.ones_like(theta)]).T
    coef, *_ = np.linalg.lstsq(M, phi, rcond=None)
    A = math.hypot(coef[0], coef[1])
    # A sin(t - t0) = A cos t0 sin t - A sin t0 cos t
    theta0 = math.atan2(-coef[1], coef[0])
    rms = float(np.sqrt(np.mean((phi - M @ coef) ** 2)))
    return A, theta0, float(coef[2]), rms


def summary(n: int = 721) -> dict:
    """Stroke amplitude and quality of the as-designed linkage."""
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    phi, mu, _, _ = solve(th)
    A, th0, c0, rms = harmonic_fit(th, phi)
    dphi = np.gradient(np.unwrap(phi), th)
    mu_dev = np.minimum(mu, math.pi - mu)
    return {
        "amplitude_deg": math.degrees(A),            # first harmonic
        "phase_theta0_deg": math.degrees(th0),       # crank angle of phi = 0, rising
        "mean_deg": math.degrees(c0),
        "peak_up_deg": math.degrees(phi.max()),
        "peak_down_deg": math.degrees(phi.min()),
        "rms_vs_sine_deg": math.degrees(rms),
        "transmission_min_deg": math.degrees(mu_dev.min()),
        "dphi_dtheta_max": float(np.abs(dphi).max()),
    }


def crank_angle_level(descending: bool = True) -> float:
    """Crank angle (deg) where phi = 0 exactly, on the downstroke (glide
    park / assembly position) or the upstroke."""
    th = np.linspace(0.0, 2.0 * math.pi, 3601)
    phi = solve(th)[0]
    d = np.diff(np.sign(phi))
    idx = np.where(d < 0)[0] if descending else np.where(d > 0)[0]
    i = int(idx[0])
    t = th[i] - phi[i] * (th[i + 1] - th[i]) / (phi[i + 1] - phi[i])
    return math.degrees(t)


FOLD_ANCHOR = (31.0, -3.0)     # (y, z) where the fold-cable housing is anchored (front-plate tab)


def fold_lead_deg() -> float:
    """Angle (deg) by which the fold eccentric pin must lead the crank pin
    on the left output gear so that the cable pull (distance eccentric ->
    housing anchor) peaks at simulator phase ph = 0 (mid-upstroke), where
    the simulator's fold_stroke term (1 + cos ph)/2 peaks."""
    O = np.array([P.OUT_GEAR_Y, P.CRANK_Z])
    away = O - np.array(FOLD_ANCHOR)
    alpha = math.degrees(math.atan2(away[1], away[0]))        # eccentric direction at max pull
    theta_ph0 = summary()["phase_theta0_deg"]                 # crank angle at ph = 0
    return (alpha - theta_ph0) % 360.0


def fold_profile(ph):
    """Hand fold (deg) produced by the eccentric + cable + horn at phase ph,
    exact geometry (cable stays parallel to itself); compare 15 + 15 cos ph."""
    O = np.array([P.OUT_GEAR_Y, P.CRANK_Z])
    T = np.array(FOLD_ANCHOR)
    th = np.radians(np.asarray(ph, float) + summary()["phase_theta0_deg"] + fold_lead_deg())
    E = O[:, None] + P.FOLD_ECC * np.vstack([np.cos(th), np.sin(th)])
    L = np.hypot(*(E - T[:, None]))
    pull = L - L.min()
    return np.degrees(pull / P.WRIST_HORN_R)


def sim_phase_to_crank(ph):
    """Crank angle for simulator phase ph (phi_sim = A sin ph): theta = ph + theta0."""
    s = summary()
    return np.asarray(ph) + math.radians(s["phase_theta0_deg"])


# --- synthesis (how the numbers in params.py were found) -------------------------
def _nelder_mead(f, x0, iters=3000, tol=1e-10):
    n = len(x0)
    x0 = np.asarray(x0, float)
    pts = [x0] + [x0 + np.eye(n)[i] * (abs(x0[i]) * 0.2 + 0.5) for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        o = np.argsort(vals)
        pts, vals = [pts[i] for i in o], [vals[i] for i in o]
        if abs(vals[-1] - vals[0]) < tol:
            break
        c = np.mean(pts[:-1], 0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]
                vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def synthesise(amp_deg: float = None, R: float = None, crank_y: float = None):
    """Find (crank_dz, a, b, delta) for a first-harmonic amplitude amp_deg,
    zero mean, smallest deviation from a sine, transmission angle >= 45 deg
    and the crank circle no lower than 64 mm below the hinge."""
    amp = math.radians(P.STROKE_AMP_DEG if amp_deg is None else amp_deg)
    R = P.ROCKER_R if R is None else R
    cy = P.OUT_GEAR_Y if crank_y is None else crank_y
    th = np.linspace(0, 2 * math.pi, 361)

    def cost(q):
        dz, a, b, dl = q
        try:
            phi, mu, _, _ = solve(th, R=R, delta_deg=math.degrees(dl), a=a, b=b,
                                  crank_dz=dz, crank_y=cy)
        except ValueError:
            return 1e3
        A, _, c0, rms = harmonic_fit(th, phi)
        mu_min = np.min(np.minimum(mu, math.pi - mu))
        return (rms + 50 * max(0.0, math.radians(45) - mu_min) + 500 * (A - amp) ** 2
                + 500 * c0 ** 2 + 0.01 * max(0.0, -(dz - a) - 64) ** 2)

    best = None
    for dz in (-35.0, -45.0, -55.0):
        for dl in (-0.8, -0.3, 0.3, 0.8):
            x, fv = _nelder_mead(cost, [dz, 14.0, abs(dz) + 10.0, dl])
            if best is None or fv < best[1]:
                best = (x, fv)
    dz, a, b, dl = best[0]
    return {"crank_dz": dz, "crank_a": a, "conrod_b": b, "delta_deg": math.degrees(dl)}


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=1))
