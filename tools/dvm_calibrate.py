"""Fit the rotational gain of the unsteady model to the 2-D discrete-vortex
reference (docs/physics.md, "Reference solver").

    python tools/dvm_calibrate.py

Reads ornizoo/reference/hover_reference.json (tools/dvm_reference.py), runs
the fast model's 2-D section (ornizoo/reference/section.py, Re 150, same
motion and downwash) on every case of hoverset.TRAINING and hoverset.TEST
for a range of gains, and prints, per gain and set, the common scale
fast / reference and the rms of log(fast / reference) about it (the shape
error, in %). Only the 45-deg cases enter the shape error: the inviscid
reference is not a credible source for the angle-of-attack dependence of
the separated polar (the measured polars are), so A4_a30 and A4_a60 are
printed but not fitted. The gain is chosen on TRAINING only. About one
minute.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ornizoo.reference.hoverset import TEST, TRAINING, motion, period, phase_average  # noqa: E402
from ornizoo.reference.section import fast_section  # noqa: E402
from ornizoo.unsteady import AeroOptions  # noqa: E402

REF = ROOT / "ornizoo" / "reference" / "hover_reference.json"
GAINS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
CASES = {**TRAINING, **TEST}


def fast_cl(job):
    name, gain = job
    c = CASES[name]
    T = period(c)
    t, F = fast_section(motion(c), 6 * T, 0.02, AeroOptions(rot_gain=gain), re=150.0)
    _, means = phase_average(t, F / 0.5, T)
    return job, float(means[2:, 0].mean())


def main():
    ref = json.loads(REF.read_text())
    jobs = [(n, g) for n in CASES for g in GAINS]
    with ProcessPoolExecutor() as ex:
        cl = dict(ex.map(fast_cl, jobs))
    print("| gain | set | scale fast/ref | shape rms (45 deg cases) | per case fast/ref / scale |")
    print("|---|---|---|---|---|")
    for g in GAINS:
        for label, S in (("training", TRAINING), ("test", TEST)):
            names = [n for n in S if S[n]["alpha"] == 45.0]
            r = np.log([cl[(n, g)] / ref[n]["no_wake"]["CL"] for n in names])
            scale = float(np.exp(r.mean()))
            per = ", ".join(f"{n} {cl[(n, g)] / ref[n]['no_wake']['CL'] / scale:.2f}"
                            for n in S)
            print(f"| {g:g} | {label} | {scale:.3f} | {100 * r.std():.1f} % | {per} |")


if __name__ == "__main__":
    main()
