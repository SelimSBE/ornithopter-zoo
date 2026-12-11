"""Figures for STRUCTURAL.md, from data/structural.json (run calc/structural.py first).

    python -m hardware.crow.calc.structural_figures

Uses matplotlib.figure.Figure directly (no pyplot)."""

from __future__ import annotations

import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..cad import params as P
from . import materials as MAT

IMG = P.HW / "img"
DATA = P.HW / "data"
CASES = ("cruise", "max_rate", "gust_pullup")
COL = {"cruise": "#1f77b4", "max_rate": "#ff7f0e", "gust_pullup": "#d62728"}


def _save(fig, name):
    FigureCanvasAgg(fig)
    IMG.mkdir(exist_ok=True)
    fig.savefig(IMG / name, dpi=110)


def load_histories(d, before=None):
    fig = Figure(figsize=(10, 7.5))
    axs = fig.subplots(2, 2)
    items = [("F_rod_N", "conrod force (N), + = compression"), ("T_crank_both_Nm", "crank torque, both wings (N m)"),
             ("M_spar_root_Nm", "arm-spar moment at the outer spar bearing (N m)"), ("M_splice_hand_Nm", "hand-spar moment at the splice mouth (N m)")]
    for ax, (k, title) in zip(axs.flat, items):
        for c in CASES:
            h = d["histories"][c]
            ax.plot(h["crank_deg"], h[k], color=COL[c], label=f"{c} ({d['cases'][c]['freq_Hz']:.2f} Hz)")
        if before:
            hs = before["histories"]["cruise"]
            kb = {"M_splice_hand_Nm": "M_wrist_hand_Nm"}.get(k, k)
            if kb in hs:
                ax.plot(hs["crank_deg"], hs[kb], "k--", lw=1, label="cruise BEFORE (folding wrist, 779 g)")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("crank angle (deg)")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Predicted load histories over one wingbeat, rigid wing, flap spring, %.1f Hz cap "
                 "(per wing unless noted)" % d["meta"]["f_cap"])
    fig.tight_layout()
    _save(fig, "structural_loads.png")


def sn_plot(d):
    fig = Figure(figsize=(8, 5.5))
    ax = fig.subplots()
    N = np.logspace(3, 8, 100)
    A, B = MAT.PETG_BASQUIN
    s_ar = 10 ** ((np.log10(N) - A) / B)
    ax.loglog(N, s_ar, "b-", label="PETG in-plane, Basquin fit (martins2024, R=-1 equiv.)")
    ax.loglog(N, s_ar * MAT.K_INTERLAYER[0], "b--", label="PETG interlayer (x 0.49, amza2021)")
    kp = MAT.PA_CF["uts_inplane"][0] / MAT.PETG_UTS_XY
    ax.loglog(N, s_ar * kp, "g-", label="PA-CF in-plane: PETG shape x UTS ratio (ASSUMPTION, no data)")
    sn = MAT.PETG_SN_DATA
    sar = [s * 0.4 / (1 - s * 0.6 / MAT.PETG_UTS_XY) for s, _ in sn]
    ax.loglog([n for _, n in sn], sar, "bo", ms=4, label="martins2024 data (Goodman to R=-1)")
    ax.axvspan(2e5, 1e8, color="0.9", zorder=0)
    ax.text(3e5, 0.6, "no PETG test data\n(extrapolated)", fontsize=8)
    f = d["cases"]["cruise"]["freq_Hz"]
    for r in d["checks"]:
        if not any(m in r.get("material", "") for m in ("PETG", "PA-CF")) or "fatigue_blocks" not in r:
            continue
        b = r["fatigue_blocks"]["cruise"]
        if b["sa"] <= 0:
            continue
        ax.loglog([f * 3600 * 1.0], [b["sa"]], "r^" if "PETG" in r["material"] else "g^", ms=5)
    T = d["targets"]["life_h"]
    ax.axvline(f * 3600 * T, color="r", lw=0.8)
    ax.text(f * 3600 * T * 1.1, 40, f"{T:g} h at cruise (target)", color="r", fontsize=8)
    ax.text(f * 3600 * 1.15, 40, "red: printed-part cruise\namplitudes (1 h marker)", color="r", fontsize=8)
    ax.set_xlabel("cycles to failure")
    ax.set_ylabel("stress amplitude, fully reversed equivalent (MPa)")
    ax.set_ylim(0.5, 100)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Printed-part S-N basis and the cruise stress amplitudes (red PETG, green PA-CF)")
    fig.tight_layout()
    _save(fig, "structural_sn.png")


def spar_plot(d):
    fig = Figure(figsize=(10, 4.2))
    axs = fig.subplots(1, 3)
    for which, mk in (("arm", "o-"), ("hand", "s-")):
        rows = [r for r in d["spar_sizing"] if r["which"] == which]
        m = [r["tubes_g_per_wing"] for r in rows]
        lab = [f"{r['od']}x{r['id']}" for r in rows]
        axs[0].plot(m, [r["SF_gust_250"] for r in rows], mk, label=which)
        axs[1].plot(m, [r["tip_defl_cruise_peak_mm_E28"] for r in rows], mk, label=which + " (E 28)")
        axs[2].plot(m, [r["f1_E70_Hz"] for r in rows], mk, label=which + " (E 70)")
        for x, s, l in zip(m, [r["SF_gust_250"] for r in rows], lab):
            axs[0].annotate(l, (x, s), fontsize=7)
    axs[0].axhline(1.5, color="r", lw=0.8)
    axs[0].set_ylabel("static SF in the gust case (250 MPa)")
    axs[1].set_ylabel("tip deflection at the cruise peak (mm)")
    axs[2].set_ylabel("first spar bending mode (Hz)")
    for c in (1, 2, 3, 4):
        axs[2].axhline(c * d["cases"]["cruise"]["freq_Hz"], color="0.6", lw=0.6, ls=":")
    for ax in axs:
        ax.set_xlabel("spar tubes per wing (g)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Spar sizing: one tube changed at a time (the other kept as drawn)")
    fig.tight_layout()
    _save(fig, "structural_spars.png")


def freq_plot(d):
    fr = d["frequencies"]
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    modes = fr["modes_list"]
    y = np.arange(len(modes))
    ax.barh(y, [m["f_Hz"] for m in modes], color="0.6")
    ax.set_yticks(y)
    ax.set_yticklabels([m["mode"] for m in modes], fontsize=7)
    for c, ls in (("cruise", "-"), ("max_rate", "--")):
        f = d["cases"][c]["freq_Hz"]
        for n in range(1, 7):
            ax.axvline(n * f, color=COL[c], ls=ls, lw=0.8)
    ax.set_xlabel("frequency (Hz); lines: harmonics 1-6 of cruise (solid) and max rate (dashed)")
    ax.set_xlim(0, 60)
    ax.set_title("Predicted natural frequencies vs flap-rate harmonics")
    fig.tight_layout()
    _save(fig, "structural_frequencies.png")


def margins_plot(d):
    """Before / after static SF per failure mode, with the target."""
    rows = [r for r in d["before_after"] if r["after_SF"] is not None]
    fig = Figure(figsize=(10, 0.22 * len(rows) + 1.5))
    ax = fig.subplots()
    y = np.arange(len(rows))[::-1]
    cap = lambda v: min(v, 6.0) if isinstance(v, (int, float)) else np.nan
    ax.barh(y + 0.2, [cap(r["before_SF"]) if r["before_SF"] is not None else np.nan for r in rows], 0.4,
            color="0.7", label="before (folding-wrist design, 779 g)")
    ax.barh(y - 0.2, [cap(r["after_SF"]) for r in rows], 0.4,
            color=["tab:green" if r["meets"] else "tab:red" for r in rows], label="after (green: meets SF and life targets)")
    ax.scatter([r["SF_target"] for r in rows], y - 0.2, marker="|", color="k", s=60, label="target SF")
    ax.set_yticks(y)
    ax.set_yticklabels([r["item"][:48] for r in rows], fontsize=6)
    ax.set_xlim(0, 6)
    ax.set_xlabel("static safety factor over all cases (capped at 6 for display)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Predicted margins before (folding wrist) and after (rigid wing) (red = below the SF or the 30 h life target)")
    fig.tight_layout()
    _save(fig, "structural_margins.png")


def main():
    d = json.loads((DATA / "structural.json").read_text())
    bp = DATA / "structural_before.json"
    before = json.loads(bp.read_text()) if bp.exists() else None
    load_histories(d, before)
    margins_plot(d)
    sn_plot(d)
    spar_plot(d)
    freq_plot(d)


if __name__ == "__main__":
    main()
