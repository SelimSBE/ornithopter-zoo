"""``ornizoo run --plot``: top and side views of challenge trajectories.

matplotlib is an optional dependency (``pip install ornithopter-zoo[plot]``);
it is imported only here. We build a bare ``Figure`` (Agg canvas) instead of
using pyplot: no GUI backend, no global state, safe in CI and in threads.
"""

from __future__ import annotations

import numpy as np

from ..wind import RibbonUpdraft
from .common import START_POS


def plot_results(spec, results: dict, path) -> None:
    """One row per challenge with trajectories: top view (x-y), side view (x-z)."""
    try:
        from matplotlib.figure import Figure
    except ImportError:
        raise SystemExit("--plot needs matplotlib: pip install matplotlib") from None

    rows = [r for r in results.values() if r.tracks]
    if not rows:
        raise SystemExit("--plot: nothing to plot (featherweight has no trajectory)")
    fig = Figure(figsize=(13, 3.8 * len(rows)))
    axes = fig.subplots(len(rows), 2, squeeze=False)
    for (top, side), result in zip(axes, rows):
        xmax = max(float(np.nanmax(tr[:, 0])) for _, tr in result.tracks)
        xmin = min(float(np.nanmin(tr[:, 0])) for _, tr in result.tracks)
        _draw_course(result, top, side, xmin, xmax)
        for label, track in result.tracks:
            top.plot(track[:, 0], track[:, 1], lw=1.2, label=label)
            side.plot(track[:, 0], track[:, 2], lw=1.2, label=label)
        top.set_title(f"{spec.name} - {result.name}: score {result.score:.2f} {result.unit} (top view)")
        side.set_title("side view")
        top.set_xlabel("x (m)")
        top.set_ylabel("y (m)")
        side.set_xlabel("x (m)")
        side.set_ylabel("z (m)")
        top.set_aspect("equal", adjustable="datalim")
        side.axhline(0.0, color="saddlebrown", lw=1)
        top.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def _draw_course(result, top, side, xmin, xmax) -> None:
    d = result.drawing
    if result.name == "gust":
        # Pace target path and the fail corridor (radius around the target)
        # up to the longest episode; a circle for a hovering (fixed) target.
        r = d["radius"]
        x0, y0, z0 = START_POS
        xe = x0 + d["pace_speed"] * d["t_end"]
        if xe - x0 < 1e-6:
            top.add_patch(_circle(top, (x0, y0), r))
            side.add_patch(_circle(side, (x0, z0), r))
            top.plot([x0], [y0], "k+", label="target")
        else:
            top.plot([x0, xe], [y0, y0], "k--", lw=0.8, label="pace target path")
            top.fill_between([x0 - r, xe + r], y0 - r, y0 + r, color="0.88", zorder=0)
            side.fill_between([x0 - r, xe + r], z0 - r, z0 + r, color="0.88", zorder=0)
    elif result.name == "soaring":
        ribbon = RibbonUpdraft.from_dict(d["ridge"])
        xs = np.linspace(min(xmin, 0.0) - 5, max(xmax, 50.0) + 5, 400)
        yc = np.array([ribbon.centreline(x) for x in xs])
        top.fill_between(xs, yc - ribbon.width, yc + ribbon.width, color="lightskyblue",
                         alpha=0.5, zorder=0, label="updraft ribbon (+/- width)")
        top.plot(xs, yc, color="steelblue", lw=0.8)
    elif result.name == "agility":
        r = d["radius"]
        for i, (gx, gy, gz) in enumerate(d["gates"], 1):
            top.plot([gx, gx], [gy - r, gy + r], color="darkorange", lw=3,
                     label="gates" if i == 1 else None)
            side.plot([gx, gx], [gz - r, gz + r], color="darkorange", lw=3)
            top.annotate(str(i), (gx, gy + r), fontsize=7, ha="center", va="bottom")


def _circle(ax, centre, r):
    import matplotlib.patches as mpatches
    return mpatches.Circle(centre, r, fill=False, ls=":", color="k")
