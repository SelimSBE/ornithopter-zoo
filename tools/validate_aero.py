"""Compare the aerodynamic models with published measurements.

    python tools/validate_aero.py            # tables (markdown) + plots in docs/media/
    python tools/validate_aero.py --no-plots

Prints the validation and hover tables used in docs/physics.md ("Unsteady
aerodynamic model", validation) for three models: quasi_steady (the
default), unsteady with the stage-0 polar (``polar="d99"``) and unsteady
(the current literature polar), plus the unsteady model with the
rotational gain fitted to the 2-D discrete-vortex reference
(``UNSTEADY_DVM``). Writes docs/media/aero_revolving.png,
aero_robotic_wing.png, aero_glide_polar.png and aero_hover.png. The sources
and the numbers are in ornizoo/aero_validation.py (SOURCES, MEASURED,
HOVER_CASES). Takes about two minutes. Uses matplotlib's object API only
(no pyplot).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ornizoo import load_model
from ornizoo.aero_validation import (HOVER_CASES, MEASURED, SOURCES, glide_polar, hover,
                                     jackdaw_spec, kruyt_anna, kruyt_anna_inverted,
                                     revolving_wing, robotic_wing_stroke)
from ornizoo.unsteady import UNSTEADY_D99, UNSTEADY_DVM

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"quasi_steady": "quasi_steady", "unsteady (d99, stage 0)": UNSTEADY_D99,
          "unsteady": "unsteady", "unsteady + DVM rot. gain": UNSTEADY_DVM}
ALPHAS_REV = (5, 10, 15, 20, 30, 45, 60, 75, 90)
ALPHAS_ROBO = (20, 30, 40, 50, 60, 70)
RE_REV = 1.0e4
KRUYT_CAMBER = 9.0      # deg: camber of the model of the Kruyt wing (fitted with the polar)


def hover_case(case, model, amplitude=None):
    """Weight support and power over the case's angle-of-attack scan; the
    aerodynamic power alone for the unsteady models (the quasi-steady model
    has no wing inertia)."""
    c = HOVER_CASES[case]
    rows = [(a,) + hover(case, a, amplitude, aero_model=model,
                         aero_only=model != "quasi_steady") for a in c["alphas"]]
    return np.array(rows)


def run() -> dict:
    out = {}
    for name, m in MODELS.items():
        rev = np.array([revolving_wing(a, RE_REV, m, camber_deg=KRUYT_CAMBER)
                        for a in ALPHAS_REV])
        rev_inv = np.array([revolving_wing(a, RE_REV, m, camber_deg=-KRUYT_CAMBER)
                            for a in ALPHAS_REV])
        rev_flat = np.array([revolving_wing(a, RE_REV, m) for a in ALPHAS_REV])
        robo = np.array([robotic_wing_stroke(a, aero_model=m)[0] for a in ALPHAS_ROBO])
        flips = {s: robotic_wing_stroke(50, flip_shift=s, aero_model=m)[0]
                 for s in (0.08, 0.0, -0.08)}
        jd = glide_polar(jackdaw_spec(), m, np.arange(6.0, 12.01, 0.5))
        sw = glide_polar(load_model(ROOT / "models" / "swift").spec, m, np.arange(4.0, 14.01, 1.0))
        hv = {"drosophila": hover_case("drosophila", m)}
        for amp in HOVER_CASES["hummingbird"]["amplitude_bracket"] + (None,):
            hv[f"hummingbird {amp or 140:g}"] = hover_case("hummingbird", m, amp)
        for amp in HOVER_CASES["robot_lim2025"]["amplitude_scan"]:
            hv[f"robot {amp:g}"] = hover_case("robot_lim2025", m, amp)
        out[name] = dict(rev=rev, rev_inv=rev_inv, rev_flat=rev_flat, robo=robo, flips=flips, jackdaw=jd, swift=sw, hover=hv)
    return out


def best(polar):
    i = int(np.nanargmax(polar["LD"]))
    return polar["LD"][i], polar["speed"][i]


def _opened(key):
    return SOURCES[key]["opened"].split(";")[0].split("(")[0].strip()


def table(res) -> str:
    rows = []
    names = list(MODELS)

    def row(quantity, vals, measured, source, role):
        rows.append(f"| {quantity} | " + " | ".join(vals) + f" | {measured} | {source} | "
                    f"{_opened(source)} | {role} |")

    m = MEASURED
    for name, key in (("jackdaw", "jackdaw"), ("zoo swift", "swift")):
        b = [best(res[n][key]) for n in names]
        meas = m["jackdaw_LD_max"] if key == "jackdaw" else m["swift_LD_max"]
        vmeas = m["jackdaw_V_LD_max"] if key == "jackdaw" else m["swift_V_LD_max"]
        row(f"{name} glide: max L/D", [f"{x[0]:.1f}" for x in b], f"{meas[0]:g}", meas[1],
            "held out")
        row(f"{name} glide: speed of max L/D (m/s)", [f"{x[1]:.1f}" for x in b],
            f"{vmeas[0]:g}", vmeas[1], "held out")
    for a in (10, 20, 45, 60, 90):
        i = ALPHAS_REV.index(a)
        cl, cd = kruyt_anna(a)
        cli, cdi = kruyt_anna_inverted(a)
        row(f"revolving wing, upright (camber +{KRUYT_CAMBER:g}): CL / CD at {a} deg",
            [f"{res[n]['rev'][i][0]:.2f} / {res[n]['rev'][i][1]:.2f}" for n in names],
            f"{cl:.2f} / {cd:.2f}", "kruyt2014", "fit (CN90, tilt, camber at Re 1e4)")
        row(f"revolving wing, inverted (camber -{KRUYT_CAMBER:g}): CL / CD at {a} deg",
            [f"{res[n]['rev_inv'][i][0]:.2f} / {res[n]['rev_inv'][i][1]:.2f}" for n in names],
            f"{cli:.2f} / {cdi:.2f}", "kruyt2014", "held out (same formula, sign flipped)")
        row(f"revolving wing, flat plate: CL / CD at {a} deg",
            [f"{res[n]['rev_flat'][i][0]:.2f} / {res[n]['rev_flat'][i][1]:.2f}" for n in names],
            f"inverted {cli:.2f} / {cdi:.2f}", "kruyt2014", "held out (comparison)")
    row("robotic wing, 180 deg stroke: alpha of max mean lift (deg)",
        [f"{ALPHAS_ROBO[int(np.argmax(res[n]['robo']))]}" for n in names],
        f"{m['robofly_best_alpha'][0]:g}", "sane2001", "held out")
    row("robotic wing: mean CL advanced / symmetric / delayed flip",
        [" / ".join(f"{res[n]['flips'][s]:.2f}" for s in (0.08, 0.0, -0.08)) for n in names],
        "advanced, symmetric high; delayed very low", "sane2001", "held out")
    head = ("| quantity | " + " | ".join(names) + " | measured | source | opened | role |\n"
            "|---|" + "---|" * len(names) + "---|---|---|---|")
    return head + "\n" + "\n".join(rows)


def hover_table(res) -> str:
    """Best weight support over the angle-of-attack scan (and that angle), and
    the power there."""
    names = list(MODELS)
    rows = []
    cases = [("drosophila", "drosophila", "Drosophila, 140 deg", "fry2005")]
    for amp in (103, 140, 170):
        cases.append((f"hummingbird {amp}", "hummingbird", f"hummingbird, {amp} deg",
                      "haque2023"))
    for key, case, label, src in cases:
        c = HOVER_CASES[case]
        cells = []
        for n in names:
            h = res[n]["hover"][key]
            i = int(np.argmax(h[:, 1]))
            cells.append(f"{h[i, 1]:.2f} at {h[i, 0]:g} deg, {h[i, 2]:.0f} W/kg")
        lo, hi = c["p_aero"]
        meas = f"1.00; P_aero {lo:.0f}" + (f"-{hi:.0f}" if hi != lo else "") + " W/kg"
        rows.append(f"| {label} | " + " | ".join(cells) + f" | {meas} | {src} | "
                    f"{_opened(src)} | held out |")
    cells = []
    for n in names:
        parts = []
        for amp in (100, 140, 180):
            h = res[n]["hover"][f"robot {amp}"]
            i = int(np.argmax(h[:, 1]))
            parts.append(f"{amp}: {h[i, 1]:.2f}")
        cells.append(", ".join(parts))
    rows.append("| robot (Lim 2025), best alpha 45-60: support at stroke 100 / 140 / 180 deg | "
                + " | ".join(cells) + f" | 1.00 at 14.16 Hz (amplitude not given); "
                f"electrical {HOVER_CASES['robot_lim2025']['p_total'][1]:.0f} W/kg | lim2025 | "
                f"{_opened('lim2025')} | held out |")
    head = ("| case (stroke amplitude) | " + " | ".join(names)
            + " | measured | source | opened | role |\n"
            "|---|" + "---|" * len(names) + "---|---|---|---|")
    return head + "\n" + "\n".join(rows)


COLORS = {"quasi_steady": "#888888", "unsteady (d99, stage 0)": "#e08a2c", "unsteady": "#1f6fb2",
          "unsteady + DVM rot. gain": "#2ca05a"}


def plots(res, folder: Path) -> None:
    from matplotlib.figure import Figure

    # 1. revolving wing
    fig = Figure(figsize=(9, 3.6))
    ax1, ax2 = fig.subplots(1, 2)
    a = np.linspace(0, 90, 91)
    cl, cd = kruyt_anna(a)
    cli, cdi = kruyt_anna_inverted(a)
    for ax, k, meas, inv, lab in ((ax1, 0, cl, cli, "CL"), (ax2, 1, cd, cdi, "CD")):
        ax.plot(a, meas, "k-", label="Calypte anna upright (Kruyt 2014; fitted)")
        ax.plot(a, inv, "k--", label="same wing inverted (held out)")
        for m in MODELS:
            ax.plot(ALPHAS_REV, res[m]["rev"][:, k], "o-", color=COLORS[m],
                    label=f"{m}, camber +{KRUYT_CAMBER:g}", ms=4)
            ax.plot(ALPHAS_REV, res[m]["rev_inv"][:, k], "v--", color=COLORS[m],
                    label=f"{m}, camber -{KRUYT_CAMBER:g}", ms=3, alpha=0.7)
        ax.set_xlabel("angle of attack (deg)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=6)
    fig.suptitle(f"Revolving wing (spinner), Re = {RE_REV:g}, momentum inflow on", fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / "aero_revolving.png", dpi=110)
    # 2. robotic wing
    fig = Figure(figsize=(5, 3.4))
    ax = fig.subplots()
    for m in MODELS:
        ax.plot(ALPHAS_ROBO, res[m]["robo"], "o-", color=COLORS[m], label=m, ms=4)
    ax.axvline(MEASURED["robofly_best_alpha"][0], color="k", ls=":",
               label="optimum, Sane & Dickinson 2001")
    ax.set_xlabel("mid-stroke angle of attack (deg)")
    ax.set_ylabel("mean lift coefficient")
    ax.set_title("Robotic wing, 180 deg stroke, Re 150", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "aero_robotic_wing.png", dpi=110)
    # 3. glide polars
    fig = Figure(figsize=(9, 3.6))
    ax1, ax2 = fig.subplots(1, 2)
    for ax, key, title, ld, v in ((ax1, "jackdaw", "Jackdaw geometry", "jackdaw_LD_max",
                                   "jackdaw_V_LD_max"),
                                  (ax2, "swift", "Zoo swift (as published)", "swift_LD_max",
                                   "swift_V_LD_max")):
        for m in MODELS:
            p = res[m][key]
            ax.plot(p["speed"], p["LD"], "o-", color=COLORS[m], label=m, ms=4)
        ax.plot([MEASURED[v][0]], [MEASURED[ld][0]], "k*", ms=12, label="measured max L/D")
        ax.set_xlabel("airspeed (m/s)")
        ax.set_ylabel("L/D")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "aero_glide_polar.png", dpi=110)
    # 4. hover: weight support and aerodynamic power vs angle of attack
    fig = Figure(figsize=(10, 3.8))
    ax1, ax2 = fig.subplots(1, 2)
    for ax, key, title, case in ((ax1, "drosophila", "Drosophila (Fry et al. 2005), 140 deg",
                                  "drosophila"),
                                 (ax2, "hummingbird 170", "Rivoli's hummingbird (Haque et al. "
                                  "2023), 170 deg, camber 9 membrane", "hummingbird")):
        for m in MODELS:
            h = res[m]["hover"][key]
            ax.plot(h[:, 0], h[:, 1], "o-", color=COLORS[m], label=f"{m}: weight support", ms=4)
        ax.axhline(1.0, color="k", ls=":")
        axp = ax.twinx()
        for m in MODELS:
            h = res[m]["hover"][key]
            axp.plot(h[:, 0], h[:, 2], "s--", color=COLORS[m], ms=3, alpha=0.7)
        lo, hi = HOVER_CASES[case]["p_aero"]
        axp.axhspan(lo * 0.97, hi * 1.03, color="k", alpha=0.08)
        axp.set_ylabel("aero power, W/kg (dashed; grey: measured)", fontsize=8)
        ax.set_xlabel("mid-stroke angle of attack (deg)")
        ax.set_ylabel("mean vertical force / weight")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(folder / "aero_hover.png", dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media"))
    args = ap.parse_args()
    res = run()
    print(table(res))
    print()
    print(hover_table(res))
    print()
    for key, s in SOURCES.items():
        print(f"- {key}: {s['cite']} [opened: {s['opened']}]")
    if not args.no_plots:
        plots(res, Path(args.out))
        print(f"\nplots written to {args.out}")


if __name__ == "__main__":
    main()
