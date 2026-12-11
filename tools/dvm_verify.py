"""Verification table and figures of the 2-D discrete-vortex reference
(ornizoo/reference/dvm.py) for docs/physics.md.

    python tools/dvm_verify.py            # table + docs/media/dvm_verification.png,
                                          #   docs/media/dvm_hover.png
    python tools/dvm_verify.py --no-plots

About 3-5 minutes. Uses matplotlib's object API only (no pyplot). The hover
figure needs ornizoo/reference/hover_reference.json (tools/dvm_reference.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ornizoo.reference.dvm import DVM, forward_motion  # noqa: E402
from ornizoo.reference.hoverset import REF_SETTINGS, TRAINING, motion, period  # noqa: E402
from ornizoo.reference.section import fast_section  # noqa: E402
from ornizoo.reference.theory import theodorsen_lift, wagner  # noqa: E402
from ornizoo.unsteady import JONES_A, JONES_B  # noqa: E402

REF = ROOT / "ornizoo" / "reference" / "hover_reference.json"


def harmonic(t, f, omega, period_):
    m = t > t[-1] - period_
    return 2.0 * np.mean(f[m] * np.exp(-1j * omega * t[m]))


def run():
    out = {}
    a = math.radians(3.0)
    for dt in (0.02, 0.01):
        r = DVM(lesp_crit=np.inf).run(forward_motion(1.0, a), 10.0, dt)
        out[f"wagner_{dt}"] = (2 * r.t, r.force[:, 1] / 0.5 / (2 * math.pi * math.sin(a)),
                               r.force_bernoulli[:, 1] / 0.5 / (2 * math.pi * math.sin(a)))
    rows = []
    for k in (0.1, 0.25, 0.5, 1.0, 2.0):
        T = math.pi / k
        for kind in ("plunge", "pitch"):
            h, al = (0.05, 0.0) if kind == "plunge" else (0.0, math.radians(2.0))
            for dt in (min(0.02, T / 150), min(0.01, T / 300)):
                r = DVM(lesp_crit=np.inf).run(
                    forward_motion(1.0, 0.0, h_amp=h, a_amp=al, k=k), (2 if k < 0.2 else 3) * T, dt)
                lift = harmonic(r.t, r.force[:, 1], 2 * k, T)
                th = theodorsen_lift(k, h_amp=h, a_amp=al) * np.exp(-0.5j * math.pi)
                rows.append((k, kind, dt, abs(lift) / abs(th), math.degrees(np.angle(lift / th))))
                print(f"Theodorsen k {k} {kind} dt {dt:.4f}: amplitude ratio {rows[-1][3]:.4f}, "
                      f"phase error {rows[-1][4]:+.2f} deg", flush=True)
    out["theodorsen"] = rows
    r = DVM(lesp_crit=0.0).run(forward_motion(1.0, math.radians(45.0)), 8.0, 0.02)
    out["plate45"] = (r.t, r.force / 0.5)
    t, F = fast_section(forward_motion(1.0, math.radians(45.0)), 8.0, 0.02, "unsteady", re=150)
    out["plate45_fast"] = (t, F / 0.5)
    return out


def plots(res, folder):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 3.8))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    s = np.linspace(0, 20, 201)
    ax1.plot(s, wagner(s), "k-", lw=2, label="Wagner (exact, Fourier inversion)")
    ax1.plot(s, 1 - (JONES_A[None] * np.exp(-JONES_B[None] * s[:, None])).sum(1), "k:",
             label="Jones approximation (fast model)")
    for dt, col in ((0.02, "#1f6fb2"), (0.01, "#e08a2c")):
        ss, cl, clb = res[f"wagner_{dt}"]
        m = ss <= 20
        ax1.plot(ss[m], cl[m], color=col, label=f"DVM impulse, dt {dt}")
    ss, cl, clb = res["wagner_0.02"]
    m = (ss <= 20) & (ss > 0.3)
    ax1.plot(ss[m], clb[m], "--", color="#1f6fb2", lw=0.8, label="DVM Bernoulli, dt 0.02")
    ax1.set_ylim(0.4, 1.05)
    ax1.set_xlabel("s (semichords)")
    ax1.set_ylabel("CL / (2 pi sin a)")
    ax1.set_title("Step in angle of attack (3 deg)", fontsize=9)
    ax1.legend(fontsize=6)
    ax1.grid(alpha=0.3)
    rows = np.array([(k, 0 if kind == "plunge" else 1, dt, amp, ph)
                     for k, kind, dt, amp, ph in res["theodorsen"]], float)
    for j, (lab, mk) in enumerate((("plunge", "o"), ("pitch", "s"))):
        for fine, ls in ((0, "-"), (1, "--")):
            sel = rows[(rows[:, 1] == j)]
            sel = sel[fine::2]
            ax2.plot(sel[:, 0], sel[:, 3], mk + ls, ms=4,
                     label=f"{lab}, {'dt/2' if fine else 'default dt'}")
    ax2.axhline(1.0, color="k", lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("reduced frequency k")
    ax2.set_ylabel("|L| DVM / |L| Theodorsen")
    ax2.set_title("Harmonic plunge (0.05 c) and pitch (2 deg)", fontsize=9)
    ax2.legend(fontsize=6)
    ax2.grid(alpha=0.3)
    t, f = res["plate45"]
    ax3.plot(t, f[:, 1], color="#1f6fb2", label="DVM, CL")
    ax3.plot(t, f[:, 0], color="#1f6fb2", ls="--", lw=0.8, label="DVM, CD")
    t, f = res["plate45_fast"]
    ax3.plot(t, f[:, 1], color="#888888", label="fast unsteady model, CL (Re 150)")
    ax3.set_ylim(0, 4)
    ax3.set_xlabel("chords travelled")
    ax3.set_title("Impulsive start at 45 deg, fully separated", fontsize=9)
    ax3.legend(fontsize=6)
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "dvm_verification.png", dpi=110)

    if not REF.exists():
        return
    data = json.loads(REF.read_text())
    fig = Figure(figsize=(12, 3.8))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    names = sorted(data)
    x = np.arange(len(names))
    for key, col, lab in (("no_wake", "#e08a2c", "reference, wake dropped at each reversal"),
                          ("wake", "#1f6fb2", "reference, full wake")):
        m = [data[n][key]["CL"] for n in names]
        e = [2 * data[n][key]["CL_sem"] for n in names]
        ax1.errorbar(x, m, yerr=e, fmt="o", color=col, ms=4, capsize=2, label=lab)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=70, fontsize=6)
    ax1.set_ylabel("mean CL (on mean sweep speed), +- 2 s.e.")
    ax1.legend(fontsize=6)
    ax1.grid(alpha=0.3)
    ax1.set_title("2-D hover set (Re 150, downwash 0.25)", fontsize=9)
    c = TRAINING["A3_adv"]
    for ax, key in ((ax2, "wake"), (ax3, "no_wake")):
        cm = np.array(data["A3_adv"][key]["cycle_means"])
        ax.plot(np.arange(1, len(cm) + 1), cm[:, 0], "o-", color="#1f6fb2")
        ax.set_xlabel("cycle")
        ax.set_ylabel("cycle-mean CL")
        ax.set_title(f"A3_adv, {'full wake' if key == 'wake' else 'wake dropped'}", fontsize=9)
        ax.grid(alpha=0.3)
    del c
    fig.tight_layout()
    fig.savefig(folder / "dvm_hover.png", dpi=110)
    # vortex snapshot of the full-wake case
    c = TRAINING["A3_adv"]
    T = period(c)
    times = [4 * T + f * T for f in (0.0, 0.125, 0.25)]
    r = DVM(**REF_SETTINGS).run(motion(c), 4.3 * T, 0.02, snapshot_times=times)
    fig = Figure(figsize=(10, 3.4))
    for ax, tt in zip(fig.subplots(1, 3), times):
        xv, zv, g, P = r.snapshots[tt]
        ax.scatter(xv, zv, c=np.sign(g), s=np.clip(np.abs(g) * 400, 1, 40), cmap="bwr",
                   vmin=-1, vmax=1)
        ax.plot(P[:, 0], P[:, 1], "k-", lw=2)
        ax.plot(P[0, 0], P[0, 1], "go", ms=4)
        ax.set_xlim(-3, 3)
        ax.set_ylim(P[:, 1].mean() - 4, P[:, 1].mean() + 1.5)
        ax.set_aspect("equal")
        i = int(np.argmin(np.abs(r.t - tt)))
        ax.set_title(f"A3_adv, phase {(tt / T) % 1:.3f}, CL {r.force[i, 1] / 0.5:.1f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "dvm_hover_snapshot.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media"))
    args = ap.parse_args()
    res = run()
    if not args.no_plots:
        plots(res, Path(args.out))
        print(f"plots written to {args.out}")


if __name__ == "__main__":
    main()
