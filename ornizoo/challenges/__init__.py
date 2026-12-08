"""Challenge registry.

Each challenge is a module of this package exposing:

* ``NAME``, ``TITLE``, ``QUESTION``, ``UNIT``, ``HIGHER_IS_BETTER``;
* ``run(entry, ...) -> ChallengeResult`` (keyword arguments such as
  ``duration`` let tests run shortened versions);
* ``summary(details) -> str``: one line of key details for the leaderboard.

The module docstrings are the official rules: read them before tuning a
controller. Every challenge starts the model at (0, 0, 20) m heading +x with
its ``launch`` speed/pitch, and passes a task dict ``{"name": <challenge>, ...}``
to ``Controller(spec, task)`` so a controller can tell which one it flies.

    from ornizoo import load_model
    from ornizoo.challenges import run_challenges
    results = run_challenges(load_model("models/crow"), ["agility"])
    print(results["agility"].score)
"""

from __future__ import annotations

import traceback

from . import agility, efficiency, featherweight, gust, soaring
from .common import ChallengeResult, ControllerError, error_result, rnd

#: All challenges, in display order.
CHALLENGES = {m.NAME: m for m in (gust, soaring, agility, efficiency, featherweight)}

#: Challenges that fly an episode: their module has ``episode(spec, ...)``
#: returning an :class:`~ornizoo.challenges.common.Episode` (task, course,
#: wind, battery), used by ``ornizoo fly/view --challenge`` and ``render_gif``.
FLYING = {name: m for name, m in CHALLENGES.items() if hasattr(m, "episode")}


def make_episode(spec, name: str | None):
    """A fresh Episode of the named flying challenge (first gust seed), or a
    free flight (empty task, no target, still air) for ``None``/"free"."""
    from .common import Episode
    if name in (None, "free"):
        return Episode(task={}, duration=float("inf"))
    if name not in FLYING:
        raise ValueError(f"unknown challenge {name!r}; choose from {['free', *FLYING]}")
    return FLYING[name].episode(spec)


def run_challenges(entry, names=None, params: dict | None = None,
                   verbose_errors: bool = False) -> dict[str, ChallengeResult]:
    """Run the named challenges (default: all) on a loaded model.

    ``params`` maps a challenge name to extra keyword arguments for its
    ``run`` (e.g. ``{"gust": {"duration": 10}}``). A controller that raises
    or returns NaN gives that challenge a score of 0 with an ``error`` note
    instead of propagating the exception. With ``verbose_errors`` the
    traceback is printed as well.
    """
    names = list(CHALLENGES) if names is None else list(names)
    params = params or {}
    unknown = [n for n in names if n not in CHALLENGES]
    if unknown:
        raise ValueError(f"unknown challenge(s) {unknown}; choose from {list(CHALLENGES)}")
    results: dict[str, ChallengeResult] = {}
    for name in names:
        module = CHALLENGES[name]
        kwargs = dict(params.get(name, {}))
        if name == "featherweight" and "gust" in results:
            kwargs.setdefault("gust_result", results["gust"])
        try:
            results[name] = module.run(entry, **kwargs)
        except Exception as err:  # noqa: BLE001 - model code may fail in any way
            if verbose_errors:
                traceback.print_exc()
            results[name] = error_result(name, module.UNIT, err)
    return results


def results_json(spec, folder: str, results: dict[str, ChallengeResult],
                 previous: dict | None = None) -> dict:
    """The ``results/<model>.json`` document. No timestamps or machine
    information, so identical code gives identical files. Challenges present
    in ``previous`` (an existing file for the same model) but not in
    ``results`` are carried over."""
    from .. import __version__

    challenges = {}
    old = (previous or {}).get("challenges", {}) if (previous or {}).get("folder") == folder else {}
    for name in CHALLENGES:
        if name in results:
            challenges[name] = results[name].to_json()
        elif name in old:
            challenges[name] = old[name]
    return {
        "model": spec.name,
        "folder": folder,
        "author": spec.author,
        "mass_g": rnd(spec.mass * 1000.0, 3),
        "wingspan_m": rnd(spec.wingspan, 4),
        "ornizoo_version": __version__,
        "challenges": challenges,
    }


__all__ = ["CHALLENGES", "FLYING", "ChallengeResult", "ControllerError", "make_episode",
           "run_challenges", "results_json"]
