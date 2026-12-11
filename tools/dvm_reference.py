"""Run the 2-D discrete-vortex reference on the declared hover training and
test sets (ornizoo/reference/hoverset.py) and store the results in
ornizoo/reference/hover_reference.json (used by the calibration of the
wake correction and by tests/test_dvm.py).

    python tools/dvm_reference.py                 # all cases, in parallel
    python tools/dvm_reference.py A4_sym A6_adv   # some cases (merged into the file)

Each case runs twice (with and without the wake of earlier strokes); about
1-3 minutes per run, so the whole set takes 5-10 minutes on a multi-core
machine. Offline only: nothing here runs in the simulation loop.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ornizoo.reference.hoverset import TEST, TRAINING, run_case  # noqa: E402

OUT = ROOT / "ornizoo" / "reference" / "hover_reference.json"


def _job(args):
    name, case, wake = args
    return name, wake, run_case(case, wake=wake)


def main(names=None):
    cases = {**TRAINING, **TEST}
    if names:
        cases = {k: cases[k] for k in names}
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = [(k, c, w) for k, c in cases.items() for w in (True, False)]
    with ProcessPoolExecutor() as ex:
        for name, wake, res in ex.map(_job, jobs):
            entry = data.setdefault(name, {"case": cases[name],
                                           "set": "training" if name in TRAINING else "test"})
            entry["wake" if wake else "no_wake"] = res
            print(f"{name:10s} {'wake' if wake else 'no wake':8s} CL {res['CL']:.3f} "
                  f"+- {res['CL_sem']:.3f}  CD {res['CD']:.3f}  {res['seconds']:.0f} s", flush=True)
            OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
