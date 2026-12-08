"""Featherweight challenge -- which model is the most lightweight?

Rules
-----
No extra simulation. A model takes part if it is ``qualified`` in the gust
challenge, i.e. it survived the calm first 5 s of every gust seed (stayed
within the fail radius of its pace target without crashing).

Score
-----
Model mass in grams; LOWER is better. Unqualified models are listed as "not
qualified" below the ranking.

When ``ornizoo run`` is asked for featherweight without gust, it flies only
the calm 5 s of each gust seed to decide qualification (same result as the
full gust run, much cheaper).
"""

from __future__ import annotations

from . import gust
from .common import ChallengeResult, Timer, rnd

NAME = "featherweight"
TITLE = "Featherweight"
QUESTION = "Which model is the most lightweight?"
UNIT = "g"
HIGHER_IS_BETTER = False


def run(entry, gust_result: ChallengeResult | None = None) -> ChallengeResult:
    """Score from the gust result if given, else run the gust qualification."""
    with Timer() as timer:
        if gust_result is not None and gust_result.error is None:
            qualified = bool(gust_result.details["qualified"])
        else:
            qualified = gust.qualify(entry)
    mass_g = entry.spec.mass * 1000.0
    return ChallengeResult(name=NAME, score=mass_g, unit=UNIT,
                           details={"qualified": qualified, "mass_g": rnd(mass_g, 3)},
                           runtime_s=timer.seconds)


def summary(details: dict) -> str:
    return "qualified in gust" if details["qualified"] else "NOT qualified (gust calm phase)"
