"""The fast strip models on a single 2-D section, driven by the same
prescribed motion as the discrete-vortex reference (``dvm.Motion``), so
that both can be compared section by section.

The fast models live in SI units (``aero.RHO``, ``unsteady.NU``); the
reference works in units of chord, density and a reference speed. A
section of physical chord ``chord_m`` at Reynolds number ``re`` (on the
reference speed) is evaluated and its force per unit span is returned in
reference units (rho U^2 c per unit span), in the reference's inertial
frame (x, z).

Conventions: the fast strip's chord vector c_hat points from the trailing
to the leading edge and its normal is n_hat = -e_n, i.e. (c_hat, n_hat) =
(-e_c, -e_n) of the reference; its feather axis is the quarter chord
(``unsteady.FEATHER_AXIS``), so the motion's pivot must be 0.25.
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np

from ..aero import RHO, AeroModel, plate_force
from ..kinematics import WingKinematics
from ..unsteady import FEATHER_AXIS, NU, UnsteadyAeroModel, resolve_aero_model
from .dvm import Motion

_SECTION_WING = {
    "name": "section", "mass": 0.01,
    "body": {"length": 0.08, "radius": 0.012, "CdA": 0.0003},
    "aero": {"CL_max": 1.8, "CD_max": 3.0, "CD0": 0.0001},
    "wings": [{"root": [0.0, 0.0, 0.0], "span": 0.1, "chord": 0.01, "planform": "linear",
               "taper": 1.0, "stroke_plane_deg": 0, "feather_neutral_deg": 90,
               "flip_sharpness": 3}],
    "limits": {"f_max": 10, "stroke_amp_max_deg": 80},
    "defaults": {"freq": 5, "stroke_amp_deg": 60},
    "strips": 2,
}


def _section_model(aero_model, chord_m, cd0, camber_deg, surface):
    from ..aero_validation import _unchecked_spec
    data = copy.deepcopy(_SECTION_WING)
    data["wings"][0].update(chord=chord_m, span=10 * chord_m, camber_deg=camber_deg,
                            surface=surface)
    data["aero"]["CD0"] = cd0
    spec = _unchecked_spec(data)
    kin = WingKinematics(spec)
    opt = resolve_aero_model(aero_model)
    if opt is None:
        return AeroModel(spec, kin), kin, None
    opt = dataclasses.replace(opt, inertia=False, springs=False)
    return UnsteadyAeroModel(spec, kin, opt, dt=1e-4), kin, opt


def fast_section(motion: Motion, t_end: float, dt: float, aero_model="unsteady", re=1.0e3,
                 chord_m=0.01, cd0=0.0, camber_deg=0.0, surface="rigid", inflow=None,
                 wake_model=None, from_rest=None):
    """Force history (n, 2) per unit span, reference units, of the fast
    model ``aero_model`` ("quasi_steady", "unsteady" or AeroOptions) on a
    section in ``motion`` (reference units: chord 1, reference speed 1)
    at Reynolds number ``re``, at the times dt, 2 dt, ..., t_end.

    ``inflow``: optional callable t -> (n, 2) array of the air velocity at
    the section (reference units), e.g. a measured wake-induced velocity.
    ``wake_model``: optional object with ``reset()``, ``step(t, geom, f)``
    -> air velocity (2,) used by the next step (the wake correction under
    calibration). ``from_rest``: start from rest with no circulation
    (default: True for forward motions, which start impulsively; hover
    motions start at their periodic state). Returns (t, F)."""
    if abs(motion.pivot - FEATHER_AXIS) > 1e-12:
        raise ValueError("the fast models feather about the quarter chord: use pivot=0.25")
    U = re * NU / chord_m                     # physical reference speed
    model, kin, opt = _section_model(aero_model, chord_m, cd0, camber_deg, surface)
    model.reset()
    if from_rest is None:
        from_rest = motion.info.get("kind") == "forward"
    if from_rest:                    # impulsive start: no circulation before t = 0
        model._fresh = False
        if opt is not None:
            model._fc_am = 0.0
    n = int(round(t_end / dt))
    t = np.arange(1, n + 1) * dt
    x, z, psi, vx, vz, psid = motion.state(t)
    dt_s = dt * chord_m / U
    span = float(kin.strip_area.ravel()[0] / kin.strip_chord_len.ravel()[0])
    scale = 1.0 / (RHO * U * U * chord_m * span)      # strip force -> reference units per span
    ec = np.stack((np.cos(psi), np.sin(psi)), -1)
    en = np.stack((-ec[:, 1], ec[:, 0]), -1)
    ch, nh = -ec, -en
    V = np.stack((vx, vz), -1)
    air = np.zeros((n, 2)) if inflow is None else np.asarray(inflow(t), float)
    if wake_model is not None:
        wake_model.reset()
    nw = model.n_wing_strips
    F = np.zeros((n, 2))
    w_add = np.zeros(2)
    for k in range(n):
        rel = (air[k] + w_add - V[k]) * U
        u_c = np.full(nw, rel @ ch[k])
        u_n = np.full(nw, rel @ nh[k])
        if opt is None:
            if model.plain:
                f_c, f_n = plate_force(u_c, u_n, model.k_lift[:nw], model.k_drag0[:nw],
                                       model.k_drag_extra[:nw])
            else:
                f_c, f_n = model._general(u_c, u_n, dt_s)
                f_c, f_n = f_c[:nw], f_n[:nw]
        else:
            r = np.full(nw, psid[k] * U / chord_m)
            if opt.polar == "plate":
                raise ValueError("use aero_model='quasi_steady' for the plate polar")
            f_c, f_n, _ = model._literature(u_c, u_n, r, dt_s)
            model._fresh = False
        f = (f_c[0] * ch[k] + f_n[0] * nh[k]) * scale
        F[k] = f
        if wake_model is not None:
            w_add = wake_model.step(t[k], dict(x=x[k], z=z[k], ec=ec[k], en=en[k], V=V[k]), f)
    return t, F


__all__ = ["fast_section"]
