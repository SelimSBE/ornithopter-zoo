"""The declared training and test sets of hovering-section kinematics used
to calibrate the wake correction of the fast model against the 2-D
discrete-vortex reference, and the runner that produces the reference
data (``tools/dvm_reference.py`` calls :func:`run_case`; the results are
stored in ``hover_reference.json`` next to this file).

Every case is a 2-D section (chord 1, mean sweep speed 1) with a
sinusoidal sweep of ``stroke`` chords peak-to-peak, the tanh flip of
aero_validation.hover (``k_flip``, mid-stroke angle ``alpha`` in deg,
``shift``: flip advance as a fraction of the cycle) and an optional
stroke deviation (``dev`` chords peak-to-peak at twice the wingbeat
frequency, ``dev_phase`` deg), flapping in a uniform downwash
``downwash`` (default 0.25 of the mean sweep speed: the momentum-theory
induced velocity of a hovering fly or hummingbird is 0.2-0.33 of the mean
stroke speed at the radius of gyration). The downwash carries the wake
away as the 3-D induced flow does; without it a 2-D wake stays at the
wing and the flow becomes chaotic (cycle means of CL scattering by +-50 %
in trials), which no 3-D wing sees. The fast model is compared in the
same downwash (its momentum inflow), so the difference "wake minus no
wake" is exactly the stroke-to-stroke wake structure that a uniform
inflow lacks. The reference uses the fully separated
two-edge model (lesp_crit = 0) with viscous core spreading at Re 150
(nu = 1/150), dt = 0.02 and 10 cycles; cycles 3-10 are phase-averaged.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .dvm import DVM, hover_motion

REF_SETTINGS = dict(lesp_crit=0.0, nu=1.0 / 150.0, merge_distance=1.5, merge_cell=0.1,
                    core=0.02)
DT = 0.02
CYCLES = 10
SKIP = 2
BINS = 50

_BASE = dict(stroke=4.0, alpha=45.0, shift=0.0, k_flip=3.0, dev=0.0, dev_phase=0.0,
             downwash=0.25)


def _case(**kw):
    c = dict(_BASE)
    c.update(kw)
    return c


#: Fitted on these.
TRAINING = {
    "A3_sym": _case(stroke=3.0),
    "A3_adv": _case(stroke=3.0, shift=0.08),
    "A3_del": _case(stroke=3.0, shift=-0.08),
    "A6_sym": _case(stroke=6.0),
    "A6_adv": _case(stroke=6.0, shift=0.08),
    "A6_del": _case(stroke=6.0, shift=-0.08),
    "A4_a30": _case(alpha=30.0),
    "A4_a60": _case(alpha=60.0),
    "A4_devU": _case(dev=0.5),
}
#: Never used in the fit.
TEST = {
    "A4_sym": _case(),
    "A4_adv": _case(shift=0.08),
    "A4_del": _case(shift=-0.08),
    "A8_sym": _case(stroke=8.0),
    "A8_adv": _case(stroke=8.0, shift=0.08),
    "A8_del": _case(stroke=8.0, shift=-0.08),
    "A4_dev45": _case(dev=0.5, dev_phase=45.0),
    "A4_kflip5": _case(k_flip=5.0),
}


def motion(case):
    """The section's motion; it climbs at the case's ``downwash``, i.e. it
    flaps in a uniform downwash of that speed."""
    return hover_motion(case["stroke"], math.radians(case["alpha"]), k_flip=case["k_flip"],
                        flip_shift=case["shift"], deviation=case["dev"],
                        deviation_phase=math.radians(case["dev_phase"]),
                        climb=case["downwash"])


def period(case):
    return 2.0 * case["stroke"]


def phase_average(t, F, T, skip=SKIP, bins=BINS):
    """Phase-averaged (bins, 2) force of the cycles after ``skip``, the
    per-cycle means (cycles, 2) and the phase-averaged |F_x|."""
    ncyc = int(round(t[-1] / T))
    ph = (t / T) % 1.0
    cyc = np.minimum((t / T).astype(int), ncyc - 1)
    m = cyc >= skip
    b = np.minimum((ph * bins).astype(int), bins - 1)
    trace = np.zeros((bins, 2))
    for j in range(bins):
        sel = m & (b == j)
        trace[j] = F[sel].mean(axis=0)
    means = np.array([[F[cyc == i, 1].mean(), np.abs(F[cyc == i, 0]).mean()] for i in range(ncyc)])
    return trace, means


def run_case(case, wake=True, settings=None, dt=DT, cycles=CYCLES):
    """Reference run of one case. ``wake=False``: the wake is dropped at
    every stroke reversal (numerical experiment without wake capture).
    Returns a JSON-ready dict: phase-averaged force (on 1/2 rho U^2 c,
    U the mean sweep speed), per-cycle mean CL and mean |CD|, run time."""
    T = period(case)
    drops = () if wake else [T / 4 + j * T / 2 for j in range(2 * cycles)]
    kw = dict(REF_SETTINGS)
    kw.update(settings or {})
    t0 = time.time()
    r = DVM(**kw).run(motion(case), cycles * T, dt, drop_wake_times=drops)
    trace, means = phase_average(r.t, r.force / 0.5, T)
    return dict(trace=trace.tolist(), cycle_means=means.tolist(),
                CL=float(means[SKIP:, 0].mean()), CD=float(means[SKIP:, 1].mean()),
                CL_sem=float(means[SKIP:, 0].std(ddof=1) / math.sqrt(cycles - SKIP)),
                seconds=time.time() - t0, max_vortices=int(r.n_vortices.max()))


__all__ = ["TRAINING", "TEST", "REF_SETTINGS", "motion", "period", "phase_average", "run_case"]
