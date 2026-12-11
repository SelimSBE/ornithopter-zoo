"""Cross-check our aerodynamic models against Ptera Software (unsteady
vortex-lattice method) at crow scale.

    python tools/ptera_compare.py --ptera-python <path to a python with pterasoftware>
    python tools/ptera_compare.py --ptera-python ... --only sanity|convergence|glide|cruise
    python tools/ptera_compare.py --report-only            # tables/plots from saved results

The Ptera interpreter can also be given by the PTERA_PYTHON environment
variable. Ptera Software is NOT a dependency of ornizoo: every Ptera run is a
subprocess (tools/ptera_runner.py) fed with a JSON case; see
ornizoo/reference/ptera_bridge.py. Results are cached in ``--out`` (one
JSON per case; a case is re-run only when its JSON changed), so an
interrupted run resumes. Prints the markdown tables used in docs/physics.md
("Reference solver: Ptera Software") and writes docs/media/ptera_*.png.
Uses matplotlib's object API only (no pyplot).

Cases (the owner's scope: the crow; the jackdaw glide is kept as the
measured reference closest to crow scale):

* sanity: steady flat wings (rectangular aspect ratio 6 and 12, tapered 0.5
  at aspect ratio 8) against Prandtl's lifting line and Helmbold; a
  moment-sign check; a heaving aspect-ratio-16 wing against Theodorsen;
* convergence: the published crow at its cruise point (no fold), panels,
  time step and cycles;
* glide: the published crow, the larger-wing candidate and the
  jackdaw-geometry glider (wings plus body drag), polars of both our
  models and of Ptera plus a profile-drag model;
* cruise: both crows at their trim point and at +-15 % frequency and twist
  amplitude 10 / 20 / 30 deg: cycle-averaged and phase-resolved lift,
  thrust, pitching moment and aerodynamic power of the wings alone.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np

from ornizoo import Command, load_model
from ornizoo.aero import RHO
from ornizoo.aero_validation import MEASURED, jackdaw_spec
from ornizoo.reference import ptera_bridge as pb

ROOT = Path(__file__).resolve().parent.parent

#: The larger-wing candidate (scratch copy of the hardware crow, candidate B):
#: the published crow with these changes (from its model.yaml, not in models/).
CANDB = dict(mass=0.638, root=(0.015, 0.04, 0.016), span=0.50, taper=0.8, camber_deg=6.0,
             fold_max_deg=30.0, fold_rate_max_deg_s=700.0, freq=4.45, feather_bias_deg=-10.0,
             speed=10.0)


def crow_spec():
    return load_model(ROOT / "models" / "crow").spec


def candb_spec(path: str | None = None):
    """The candidate from its model.yaml when given (``--candb``), else the
    published crow with the candidate's wing, mass and defaults (CANDB)."""
    import dataclasses
    if path:
        return load_model(path).spec
    spec = crow_spec()
    spec = pb.with_wing(spec, root=CANDB["root"], span=CANDB["span"], taper=CANDB["taper"],
                        camber_deg=CANDB["camber_deg"], fold_max_deg=CANDB["fold_max_deg"],
                        fold_rate_max_deg_s=CANDB["fold_rate_max_deg_s"])
    d = dataclasses.replace(spec.defaults, freq=CANDB["freq"],
                            feather_bias=math.radians(CANDB["feather_bias_deg"]))
    return dataclasses.replace(spec, mass=CANDB["mass"], defaults=d)


#: Trim points of the two crows: body angle of attack at which the
#: quasi-steady model (the published scores' model) carries the weight in the
#: wind tunnel (whole model, tail and body included) with the default
#: command, found by tools/ptera_compare.py trim (linear interpolation).
TRIM = {"crow": dict(speed=9.0, alpha=None), "candB": dict(speed=10.0, alpha=None)}


# --- infrastructure ---------------------------------------------------------------------

class Runner:
    def __init__(self, ptera_python, out: Path):
        self.py = ptera_python
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.log = []

    def ptera(self, case: dict) -> dict | None:
        name = case["name"]
        digest = hashlib.sha1(json.dumps(case, sort_keys=True).encode()).hexdigest()[:12]
        res_path = self.out / f"{name}.result.json"
        meta_path = self.out / f"{name}.digest"
        if res_path.exists() and meta_path.exists() and meta_path.read_text() == digest:
            return json.loads(res_path.read_text())
        if self.py is None:
            print(f"  [no Ptera interpreter: {name} skipped]")
            return None
        t0 = time.time()
        res = pb.run_ptera(case, self.py, self.out / "work")
        res_path.write_text(json.dumps(res))
        meta_path.write_text(digest)
        print(f"  Ptera {name}: {time.time() - t0:.0f} s (solver {res.get('solve_seconds', 0):.0f} s,"
              f" {res.get('n_panels', '')} panels)", flush=True)
        return res

    def save(self, key: str, data) -> None:
        (self.out / f"{key}.ours.json").write_text(json.dumps(data, default=_np))

    def load(self, key: str):
        p = self.out / f"{key}.ours.json"
        return json.loads(p.read_text()) if p.exists() else None


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def last_cycle_mean(res, key="force"):
    spc = res["steps_per_cycle"]
    a = np.array(res[key] if key != "power" else res["power"]["bound_vortex"])
    return a[-spc:].mean(0)


# --- sanity ----------------------------------------------------------------------------

def sanity(run: Runner) -> dict:
    out = {"steady": [], "theodorsen": [], "moment": None, "mesh": []}
    V = 10.0
    q = 0.5 * RHO * V * V
    for name, semi, cr, lam in (("rect_ar6", 3.0, 1.0, 1.0), ("rect_ar12", 6.0, 1.0, 1.0),
                                ("taper05_ar8", 4.0, 4.0 / 3.0, 0.5)):
        case = pb.export_plate(f"sanity_{name}", semi, cr, lam, "steady", V,
                               alphas_deg=[0.0, 2.0, 4.0], n_sections=21, panels_per_segment=2,
                               chordwise=6, root_gap=1e-4)
        r = run.ptera(case)
        if r is None:
            continue
        S = case["s_ref"]
        AR = (2 * semi) ** 2 / S
        lift = np.array([pb.lift_drag(f, a)[0] for f, a in zip(r["force"], r["alpha_deg"])])
        drag = np.array([pb.lift_drag(f, a)[1] for f, a in zip(r["force"], r["alpha_deg"])])
        cl = lift / (q * S)
        cdi = drag / (q * S)
        slope = (cl[2] - cl[0]) / math.radians(4.0)
        e = cl[2] ** 2 / (math.pi * AR * cdi[2])
        ll_a, ll_e = pb.lifting_line(AR, lam)
        out["steady"].append(dict(name=name, AR=AR, taper=lam, slope=slope, e=e,
                                  ll_slope=ll_a, ll_e=ll_e, helmbold=pb.helmbold(AR),
                                  geometry_check=r["geometry_check_m"],
                                  fz_at_0=r["force"][0][2], seconds=r["wall_seconds"]))
    # mesh refinement of the rectangular AR 6 wing
    for n_sec, per, nc in ((11, 1, 4), (21, 2, 6), (41, 2, 8)):
        case = pb.export_plate(f"sanity_rect_ar6_mesh_{n_sec}_{per}_{nc}", 3.0, 1.0, 1.0, "steady",
                               V, alphas_deg=[0.0, 4.0], n_sections=n_sec,
                               panels_per_segment=per, chordwise=nc, root_gap=1e-4)
        r = run.ptera(case)
        if r is None:
            continue
        lift = [pb.lift_drag(f, a) for f, a in zip(r["force"], r["alpha_deg"])]
        cl = lift[1][0] / (q * 6.0)
        e = cl ** 2 / (math.pi * 6.0 * lift[1][1] / (q * 6.0))
        out["mesh"].append(dict(spanwise=(n_sec - 1) * per, chordwise=nc,
                                slope=cl / math.radians(4.0), e=e, seconds=r["wall_seconds"]))
    # moment sign: the AR 6 wing with its quarter-chord line 0.5 chord behind the CoM
    case = pb.export_plate("sanity_moment", 3.0, 1.0, 1.0, "steady", V, alphas_deg=[4.0],
                           n_sections=11, panels_per_segment=2, x_offset=-0.5, root_gap=1e-4)
    r = run.ptera(case)
    if r is not None:
        f, m = np.array(r["force"][0]), np.array(r["moment"][0])
        out["moment"] = dict(fz=f[2], fx=f[0], my=m[1], expected_sign="+ (nose down, our T_y > 0)",
                             arm=m[1] / f[2])
    # heave vs Theodorsen: AR 16 rectangular wing, mid-span strip
    c, semi, h0 = 1.0, 8.0, 0.05
    for k in (0.2, 0.5, 1.0):
        om = 2 * k * V / c
        f = om / (2 * math.pi)
        spc = min(60, max(40, int(round(V / f / (c / 6)))))
        case = pb.export_plate(f"sanity_heave_k{k:g}", semi, c, 1.0, "unsteady", V, alpha_deg=0.0,
                               heave_amp=h0 * c, freq=f, steps_per_cycle=spc, cycles=3,
                               n_sections=17, panels_per_segment=1, chordwise=6,
                               max_wake_cycles=2, root_gap=1e-4)
        r = run.ptera(case)
        if r is None:
            continue
        strips = r["strips_last_cycle"]
        pos = np.array(strips[0]["pos"])
        ns = len(pos)
        mid = int(np.argmin(np.abs(np.abs(pos[:, 1]) - semi / 2)))
        width = semi / ns
        lz = np.array([s["force"][mid][2] for s in strips]) / width
        ph = 2 * math.pi * np.arange(spc) / spc
        # first harmonic: lz ~ Im(Lhat exp(i ph)) = Re(Lhat) sin + Im(Lhat) cos
        a_s = 2 * np.mean(lz * np.sin(ph))
        a_c = 2 * np.mean(lz * np.cos(ph))
        num = complex(a_s, a_c)
        th = pb.theodorsen_heave_lift(k, V, c, h0 * c)
        # 3-D factor: steady sectional lift slope at this station over 2 pi
        out["theodorsen"].append(dict(k=k, amp_ratio=abs(num) / abs(th),
                                      phase_deg=math.degrees(np.angle(num) - np.angle(th)),
                                      mean_cycle_drift=float(abs(np.array(r["force"])[-spc:, 2].mean())),
                                      steps_per_cycle=spc, seconds=r["wall_seconds"]))
    case = pb.export_plate("sanity_ar16_steady", semi, c, 1.0, "steady", V, alphas_deg=[2.0],
                           n_sections=17, panels_per_segment=1, chordwise=6, root_gap=1e-4)
    r = run.ptera(case)
    if r is not None:
        pos = np.array(r["strip_pos"][0])
        mid = int(np.argmin(np.abs(np.abs(pos[:, 1]) - semi / 2)))
        lz = r["strip_force"][0][mid][2] / (semi / len(pos))
        out["ar16_midspan_factor"] = lz / (q * c * 2 * math.pi * math.radians(2.0))
    run.save("sanity", out)
    return out


def sanity_tables(out) -> str:
    rows = ["| wing | aspect ratio | Ptera lift slope (1/rad) | lifting line | Helmbold | Ptera e | lifting-line e | geometry error (m) |",
            "|---|---|---|---|---|---|---|---|"]
    for s in out["steady"]:
        rows.append(f"| {s['name']} | {s['AR']:.1f} | {s['slope']:.3f} | {s['ll_slope']:.3f} | "
                    f"{s['helmbold']:.3f} | {s['e']:.3f} | {s['ll_e']:.3f} | {s['geometry_check']:.1e} |")
    rows += ["", "| rectangular AR 6 mesh (spanwise x chordwise per wing) | lift slope | e | run (s) |",
             "|---|---|---|---|"]
    for m in out["mesh"]:
        rows.append(f"| {m['spanwise']} x {m['chordwise']} | {m['slope']:.3f} | {m['e']:.3f} | {m['seconds']:.0f} |")
    if out.get("moment"):
        m = out["moment"]
        rows += ["", f"Moment sign: wing c/4 line 0.5 c behind the CoM, alpha 4 deg: lift {m['fz']:.2f} N, "
                 f"pitching moment {m['my']:+.2f} N m (our T_y, > 0 nose down), arm {m['arm']:+.3f} m."]
    if out["theodorsen"]:
        rows += ["", "| heave, AR 16, mid-span strip: k | amplitude / Theodorsen 2-D | phase - Theodorsen (deg) | steps per cycle | run (s) |",
                 "|---|---|---|---|---|"]
        for t in out["theodorsen"]:
            rows.append(f"| {t['k']:g} | {t['amp_ratio']:.3f} | {t['phase_deg']:+.1f} | {t['steps_per_cycle']} | {t['seconds']:.0f} |")
        if "ar16_midspan_factor" in out:
            rows.append(f"\nSteady mid-span lift of the same wing over 2 pi alpha: {out['ar16_midspan_factor']:.3f}.")
    return "\n".join(rows)


# --- trim of the crows (our quasi-steady model, whole model) -----------------------------

def trim_alpha(spec, speed, model="quasi_steady"):
    """Body angle (deg) at which the whole model (wings, tail, body) carries
    its weight in the wind tunnel with its default command."""
    from ornizoo import wind_tunnel
    vals = []
    for a in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        ar = math.radians(a)
        r = wind_tunnel(spec, None, airspeed=(speed * math.cos(ar), 0, -speed * math.sin(ar)),
                        aero_model=model, cycles=4)
        lift = r.force[0] * math.sin(ar) + r.force[2] * math.cos(ar)
        drag = -(r.force[0] * math.cos(ar) - r.force[2] * math.sin(ar))
        vals.append((a, lift / r.weight, -drag, r.torque[1], r.power))
    v = np.array(vals)
    i = int(np.argmax(v[:, 1] >= 1.0))
    a0, a1 = v[i - 1, 0], v[i, 0]
    w = (1.0 - v[i - 1, 1]) / (v[i, 1] - v[i - 1, 1])
    return float(a0 + w * (a1 - a0)), v


# --- flapping cruise -----------------------------------------------------------------------

MODELS = {"quasi_steady": "quasi_steady", "unsteady": pb.UNSTEADY_AERO}
#: Cruise also flies the unsteady model with the camber-moment option.
CRUISE_MODELS = dict(MODELS, unsteady_cm=dataclasses.replace(pb.UNSTEADY_AERO, camber_moment=True))


def cruise_case(run: Runner, spec, label, speed, alpha, command, cycles=3, joined=True, **mesh):
    """Our models and Ptera on one flapping case. Returns a dict of cycle
    means and phase histories (lift, thrust, pitching moment about the CoM,
    power) of the wings alone. ``ptera``: the two wings as they are, with
    the body gap between the roots; ``ptera_joined``: the root sections
    carried through the body, loads of the wings' share (this variant is
    numerically fragile when flapping: see ``usable``)."""
    key = f"cruise_{label}"
    ours = run.load(key)
    case = pb.export_flapping(spec, command, speed, alpha, key, cycles=cycles, **mesh)
    if ours is None or ours.get("digest") != _digest(case):
        ours = {"digest": _digest(case)}
    if any(name not in ours for name in CRUISE_MODELS):
        for name, m in CRUISE_MODELS.items():
            if name in ours:
                continue
            res = pb.ours_flapping(spec, command, speed, alpha, m, steps_per_cycle=400)
            lift, drag = pb.lift_drag(res.force, alpha)
            ours[name] = dict(phase=res.phase, lift=lift, thrust=-drag, my=res.moment[:, 1],
                              power=res.power, power_net=res.power_net,
                              alpha_range=res.alpha_range_deg, alpha_hist=res.alpha_hist_deg,
                              strip_r=res.strip_r, induced=res.induced, seconds=res.seconds)
        run.save(key, ours)
    out = {"label": label, "speed": speed, "alpha": alpha, "ours": ours}
    r = run.ptera(case)
    if r is not None:
        out["ptera"] = ptera_summary(case, r, alpha, wings=False)
    if joined:
        case_c = pb.export_flapping(spec, command, speed, alpha, key + "_carry", cycles=cycles,
                                    body_carry=True, **mesh)
        r = run.ptera(case_c)
        if r is not None:
            out["ptera_joined"] = ptera_summary(case_c, r, alpha, wings=True)
    return out


def ptera_summary(case, r, alpha, wings=True):
    spc = r["steps_per_cycle"]
    sfx = "_wings" if wings and "force_wings" in r else ""
    F = np.array(r["force" + sfx])
    M = np.array(r["moment" + sfx])
    lift, drag = pb.lift_drag(F, alpha)
    P = np.array(r["power"]["bound_vortex" + sfx])
    Pc = np.array(r["power"]["centroid" + sfx])
    per = [np.array(w) for w in r["power"]["per_wing_bound_vortex"]]
    n = len(F)
    cyc = [slice(n - (j + 1) * spc, n - j * spc) for j in range(min(3, n // spc))]
    dev = np.abs(F[-spc:] - np.median(F[-spc:], 0)).max(1)
    return dict(
        phase=(2 * math.pi * np.arange(spc) / spc).tolist(),
        lift=lift[-spc:].tolist(), thrust=(-drag[-spc:]).tolist(), my=M[-spc:, 1].tolist(),
        power=P[-spc:].tolist(), power_centroid=Pc[-spc:].tolist(),
        power_counted=float(sum(np.maximum(w[-spc:], 0).mean() for w in per)),
        cycle_means=[dict(lift=float(lift[s].mean()), thrust=float(-drag[s].mean()),
                          power=float(P[s].mean())) for s in cyc],
        alpha_implied=ptera_alpha(case, r, alpha),
        spikes=int(np.sum(dev > 6 * dev.mean() + 1.0)),
        seconds=r["wall_seconds"], panels=r["n_panels"], spc=spc,
        geometry_check=r["geometry_check_m"])


def _digest(case):
    return hashlib.sha1(json.dumps(case, sort_keys=True).encode()).hexdigest()[:12]


def ptera_alpha(case, r, alpha):
    """Two-dimensional-equivalent effective angle of attack of every strip of
    Ptera's right wing through the last cycle: normal-force coefficient over
    2 pi (deg), with the local speed from the prescribed motion and the
    flight speed (no induced velocity: Ptera's loads already contain it).
    Returns (min, max) per strip and the strip radii."""
    g = case["geometry"]
    spc = r["steps_per_cycle"]
    le = np.array(g["le"])
    cd = np.array(g["chord_dir"])
    nr = np.array(g["normal"])
    ch = np.array(g["chord"])
    qc = le - 0.25 * ch[None, :, None] * cd                       # quarter-chord points (K, M, 3)
    dt = r["dt"]
    vel = (np.roll(qc, -1, 0) - np.roll(qc, 1, 0)) / (2 * dt)
    a = math.radians(alpha)
    air = np.array([-math.cos(a), 0, math.sin(a)]) * case["operating"]["speed"]
    per = case["mesh"]["spanwise_per_segment"]
    out = []
    for k, s in enumerate(r["strips_last_cycle"]):
        f = np.array(s["force"])                                   # (ns, 3)
        kk = k % spc
        row = []
        idx = 0
        carry = 1 if g.get("body_carry") else 0
        for j, nseg in enumerate(per):
            for i in range(nseg):
                if j < carry:
                    idx += 1
                    continue
                w = (i + 0.5) / nseg
                n_ = (1 - w) * nr[kk, j] + w * nr[kk, j + 1]
                v = (1 - w) * vel[kk, j] + w * vel[kk, j + 1]
                c = (1 - w) * ch[j] + w * ch[j + 1]
                span = np.linalg.norm((1 - w) * qc[kk, j] + w * qc[kk, j + 1] - qc[kk, j]) * 0 + \
                    np.linalg.norm(qc[kk, j + 1] - qc[kk, j]) / nseg
                u = air - v
                U2 = float(u @ u)
                cn = float(f[idx] @ n_) / (0.5 * RHO * U2 * c * span)
                row.append(math.degrees(cn / (2 * math.pi)))
                idx += 1
        out.append(row)
    out = np.array(out)
    return dict(min=out.min(0).tolist(), max=out.max(0).tolist())


def cruise(run: Runner, candb_path=None) -> dict:
    res = {}
    for label, spec_fn, speed in (("crow", crow_spec, 9.0), ("candB", lambda: candb_spec(candb_path), 10.0)):
        spec = spec_fn()
        trim = run.load(f"trim_{label}")
        if trim is None:
            a, table = trim_alpha(spec, speed)
            a_u, table_u = trim_alpha(spec, speed, "unsteady")
            trim = dict(alpha=a, table=table, alpha_unsteady=a_u, table_unsteady=table_u)
            run.save(f"trim_{label}", trim)
        alpha = round(trim["alpha"], 2)
        f0 = float(spec.defaults.freq)
        tw0 = float(spec.defaults.feather_amp)
        cases = {"trim": Command(fold_stroke=0.0)}
        for fac in (0.85, 1.15):
            cases[f"freq x{fac:g}"] = Command(fold_stroke=0.0, freq=f0 * fac)
        for tw in (10.0, 30.0):
            cases[f"twist {tw:g} deg"] = Command(fold_stroke=0.0, feather_amp=math.radians(tw))
        cases["trim, with fold"] = Command()
        out = {}
        for name, cmd in cases.items():
            tag = name.replace(" ", "_").replace(",", "").replace(".", "p")
            print(f" {label}: {name}", flush=True)
            out[name] = cruise_case(run, spec, f"{label}_{tag}", speed, alpha, cmd)
        res[label] = dict(alpha=alpha, speed=speed, cases=out, f0=f0,
                          twist0=math.degrees(tw0), weight=spec.mass * 9.81, trim=trim)
    return res


def convergence(run: Runner) -> list:
    spec = crow_spec()
    trim = run.load("trim_crow")
    alpha = round(trim["alpha"], 2) if trim else -2.1
    rows = []
    base = dict(chordwise=6, n_arm=4, n_hand=5, panels_per_segment=2)
    variants = [("base (6 x 18 per wing, 53 steps/cycle, 3 cycles)", base, None, 3),
                ("chordwise 4", dict(base, chordwise=4), None, 3),
                ("chordwise 9", dict(base, chordwise=9), None, 3),
                ("spanwise 9 per wing", dict(base, panels_per_segment=1), None, 3),
                ("spanwise 36 per wing", dict(base, panels_per_segment=4), None, 3),
                ("2x time steps (106/cycle)", base, 106, 3),
                ("5 cycles", base, None, 5)]
    for name, mesh, spc, cyc in variants:
        tag = f"conv_{len(rows)}"
        case = pb.export_flapping(spec, Command(fold_stroke=0.0), 9.0, alpha, tag, cycles=cyc,
                                  steps_per_cycle=spc, **mesh)
        r = run.ptera(case)
        if r is None:
            continue
        F = np.array(r["force"])
        n, s = len(F), r["steps_per_cycle"]
        lift, drag = pb.lift_drag(F, alpha)
        P = np.array(r["power"]["bound_vortex"])
        rows.append(dict(name=name, lift=float(lift[-s:].mean()), thrust=float(-drag[-s:].mean()),
                         power=float(P[-s:].mean()),
                         power_centroid=float(np.mean(r["power"]["centroid"][-s:])),
                         my=float(np.array(r["moment"])[-s:, 1].mean()),
                         prev_cycle_lift=float(lift[-2 * s:-s].mean()),
                         panels=r["n_panels"], seconds=r["wall_seconds"]))
    run.save("convergence", rows)
    return rows


def convergence_table(rows) -> str:
    out = ["| Ptera variant (published crow, cruise point, no fold) | lift (N) | thrust (N) | moment (N m) | power, bound vortex / centroid (W) | lift, previous cycle (N) | panels | run (s) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['name']} | {r['lift']:.3f} | {r['thrust']:+.3f} | {r['my']:+.4f} | "
                   f"{r['power']:.2f} / {r['power_centroid']:.2f} | {r['prev_cycle_lift']:.3f} | "
                   f"{r['panels']} | {r['seconds']:.0f} |")
    return "\n".join(out)


def usable(p) -> bool:
    """A Ptera flapping result without force spikes: no spike step and the
    implied effective angle of every strip within +-45 deg."""
    if not p:
        return False
    al = p["alpha_implied"]
    return p["spikes"] == 0 and min(al["min"]) > -45 and max(al["max"]) < 45


def cruise_tables(res) -> str:
    def m(x):
        return float(np.mean(x))

    lines = []
    for label, d in res.items():
        lines.append(f"\n**{label}** (speed {d['speed']:g} m/s, body angle {d['alpha']:+.2f} deg, "
                     f"weight {d['weight']:.2f} N; wings alone. Ptera: body gap / roots joined, "
                     f"'spikes' = result unusable)\n")
        lines.append("| case | lift (N): QS / unst. / Ptera | thrust (N): QS / unst. / Ptera | "
                     "pitching moment (N m, + nose down): QS / unst. / unst. + camber moment / Ptera | "
                     "power (W): QS counted / unst. net / Ptera net | effective angle (deg): unst. / Ptera gap |")
        lines.append("|---|---|---|---|---|---|")
        for name, c in d["cases"].items():
            o = c["ours"]
            qs, un, cm = o["quasi_steady"], o["unsteady"], o["unsteady_cm"]
            p, pj = c.get("ptera"), c.get("ptera_joined")

            def two(key, fmt):
                a = fmt.format(m(p[key])) if usable(p) else ("spikes" if p else "-")
                b = fmt.format(m(pj[key])) if usable(pj) else ("spikes" if pj else "-")
                return f"{a} / {b}"
            ar_u = np.array(un["alpha_range"])
            ap = (f"{min(p['alpha_implied']['min']):.0f} to {max(p['alpha_implied']['max']):.0f}"
                  if usable(p) else "-")
            lines.append(f"| {name} | {m(qs['lift']):.2f} / {m(un['lift']):.2f} / {two('lift', '{:.2f}')} | "
                         f"{m(qs['thrust']):+.2f} / {m(un['thrust']):+.2f} / {two('thrust', '{:+.2f}')} | "
                         f"{m(qs['my']):+.3f} / {m(un['my']):+.3f} / {m(cm['my']):+.3f} / "
                         f"{two('my', '{:+.3f}')} | "
                         f"{m(qs['power']):.2f} / {m(un['power_net']):.2f} / {two('power', '{:.2f}')} | "
                         f"{ar_u.min():.0f} to {ar_u.max():.0f} / {ap} |")
    return "\n".join(lines)


# --- gliding ---------------------------------------------------------------------------------

GLIDES = {"crow": dict(speeds=np.arange(6.0, 16.01, 1.0)),
          "candB": dict(speeds=np.arange(6.0, 16.01, 1.0)),
          "jackdaw": dict(speeds=np.arange(6.0, 12.01, 0.5))}
ALPHAS = np.arange(-4.0, 14.01, 2.0)


def glide(run: Runner, candb_path=None) -> dict:
    specs = {"crow": crow_spec(), "candB": candb_spec(candb_path), "jackdaw": jackdaw_spec()}
    out = {}
    for label, spec in specs.items():
        print(f" glide {label}", flush=True)
        case = pb.export_glide(spec, 10.0, ALPHAS, f"glide_{label}")
        r = run.ptera(case)
        case_c = pb.export_glide(spec, 10.0, ALPHAS, f"glide_{label}_carry", body_carry=True)
        rc = run.ptera(case_c)
        ours = run.load(f"glide_{label}")
        speeds = GLIDES[label]["speeds"]
        if ours is None or ours.get("digest") != _digest(case):
            ours = {"digest": _digest(case)}
            for name, m in MODELS.items():
                tab = np.zeros((len(speeds), len(ALPHAS), 3))
                for i, v in enumerate(speeds):
                    for j, a in enumerate(ALPHAS):
                        f, mo, _ = pb.ours_glide(spec, float(v), float(a), m)
                        lift, drag = pb.lift_drag(f, a)
                        tab[i, j] = (lift, drag, mo[1])
                ours[name] = tab
                f, mo, vi, per, sr, sa = pb.ours_glide(spec, 10.0, 4.0, m, strips=True)
                ours[name + "_strips"] = dict(force=per, r=sr, area=sa)
            run.save(f"glide_{label}", ours)
        out[label] = dict(spec=spec, ours=ours, ptera=r, case=case, speeds=speeds,
                          ptera_carry=rc, case_carry=case_c)
    return out


def glide_polar_from(lift, drag, speeds, weight, extra):
    """Trim (lift = weight) at each speed by interpolation over alpha;
    returns arrays alpha, L/D (NaN when lift never reaches the weight)."""
    al, ld = [], []
    for i, v in enumerate(speeds):
        L = lift[i]
        D = drag[i] + extra(v)
        j = np.flatnonzero((L[:-1] < weight) & (L[1:] >= weight))
        if len(j) == 0:
            al.append(np.nan)
            ld.append(np.nan)
            continue
        j = j[0]
        w = (weight - L[j]) / (L[j + 1] - L[j])
        al.append(ALPHAS[j] + w * (ALPHAS[j + 1] - ALPHAS[j]))
        ld.append(weight / (D[j] + w * (D[j + 1] - D[j])))
    return np.array(al), np.array(ld)


PTERA_GLIDE = (("ptera_gap", "ptera", "force"),                  # two wings, body gap
               ("ptera_carry", "ptera_carry", "force_wings"),   # roots joined, wings' share
               ("ptera_carry_body", "ptera_carry", "force"))    # roots joined, body lift too


def glide_summary(g) -> dict:
    """Per glider: lift slope, CL, span efficiency and glide polars (wings +
    body drag) of QS, unsteady and three Ptera variants plus profile drag
    (max(CD0, Blasius) per station: our unsteady model's rule; with CD0 =
    0.03 it gives the same numbers at these Reynolds numbers)."""
    out = {}
    i0, i4 = list(ALPHAS).index(0.0), list(ALPHAS).index(4.0)
    for label, d in g.items():
        spec, ours = d["spec"], d["ours"]
        speeds = d["speeds"]
        W = spec.mass * 9.81
        S = 2 * spec.wings[0].area
        b = 2 * (abs(spec.wings[0].root[1]) + spec.wings[0].span)
        AR = b * b / S
        body = lambda v: pb.body_drag(spec, v)
        res = {"weight": W, "S": S, "speeds": speeds, "AR": AR}
        i10 = int(np.argmin(np.abs(speeds - 10.0)))
        q = 0.5 * RHO * speeds[i10] ** 2
        for name in MODELS:
            tab = np.array(ours[name])
            res[name] = dict(zip(("alpha", "LD"), glide_polar_from(tab[..., 0], tab[..., 1], speeds,
                                                                   W, body)))
            cl = tab[i10, :, 0] / (q * S)
            res[name]["CL_alpha"] = cl.tolist()
            res[name]["CD_alpha"] = (tab[i10, :, 1] / (q * S)).tolist()
            res[name]["Cm_alpha"] = tab[i10, :, 2].tolist()
            res[name]["slope"] = (cl[i4] - cl[i0]) / math.radians(4.0)
        for key, src, fkey in PTERA_GLIDE:
            r = d.get(src)
            if r is None or fkey not in r:
                continue
            q10 = 0.5 * RHO * 100.0
            L = np.array([pb.lift_drag(f, a)[0] for f, a in zip(r[fkey], r["alpha_deg"])])
            Di = np.array([pb.lift_drag(f, a)[1] for f, a in zip(r[fkey], r["alpha_deg"])])
            cl, cdi = L / (q10 * S), Di / (q10 * S)
            lift = np.array([cl * 0.5 * RHO * v * v * S for v in speeds])
            drag = np.array([cdi * 0.5 * RHO * v * v * S + pb.profile_drag(spec, v, "unsteady")
                             for v in speeds])
            a, ld = glide_polar_from(lift, drag, speeds, W, body)
            k = cdi / np.maximum(cl ** 2, 1e-9)
            res[key] = dict(alpha=a, LD=ld, CL_alpha=cl.tolist(), CDi_alpha=cdi.tolist(),
                            slope=(cl[i4] - cl[i0]) / math.radians(4.0),
                            e=float(1.0 / (math.pi * AR * np.median(k[cl > 0.3]))),
                            geometry_check=r["geometry_check_m"], seconds=r["wall_seconds"])
        out[label] = res
    return out


GLIDE_COLS = (("quasi_steady", "quasi-steady"), ("unsteady", "unsteady"),
              ("ptera_gap", "Ptera, body gap"), ("ptera_carry", "Ptera, roots joined (wings' share)"),
              ("ptera_carry_body", "Ptera, roots joined (+ body lift)"))


def glide_table(s) -> str:
    head = " | ".join(c for _, c in GLIDE_COLS)
    lines = [f"| glider | quantity | {head} | measured |",
             "|---|---|" + "---|" * len(GLIDE_COLS) + "---|"]
    meas = {"jackdaw": f"{MEASURED['jackdaw_LD_max'][0]:g} at {MEASURED['jackdaw_V_LD_max'][0]:g} m/s"}
    i4 = list(ALPHAS).index(4.0)
    for label, d in s.items():
        def best(p):
            ld = np.array(p["LD"], float)
            if np.all(np.isnan(ld)):
                return "-"
            i = int(np.nanargmax(ld))
            return f"{ld[i]:.1f} at {d['speeds'][i]:g} m/s"

        def cell(k, f):
            return f(d[k]) if k in d else "-"
        lines.append(f"| {label} | max L/D (wings + profile + body drag) | "
                     + " | ".join(cell(k, best) for k, _ in GLIDE_COLS) + f" | {meas.get(label, '-')} |")
        lines.append(f"| {label} | lift slope 0-4 deg (1/rad, wing area) | "
                     + " | ".join(cell(k, lambda p: f"{p['slope']:.2f}") for k, _ in GLIDE_COLS) + " | - |")
        lines.append(f"| {label} | CL at 4 deg body angle | "
                     + " | ".join(cell(k, lambda p: f"{p['CL_alpha'][i4]:.3f}") for k, _ in GLIDE_COLS) + " | - |")
        lines.append(f"| {label} | span efficiency e (CL > 0.3, AR {d['AR']:.1f}) | - | - | "
                     + " | ".join(cell(k, lambda p: f"{p['e']:.2f}") for k, _ in GLIDE_COLS[2:]) + " | - |")
    return "\n".join(lines)


# --- plots -----------------------------------------------------------------------------------

COL = {"quasi_steady": "#888888", "unsteady": "#1f6fb2", "ptera": "#c0392b"}
PTERA_STYLE = (("ptera_gap", "--"), ("ptera_carry", "-"), ("ptera_carry_body", ":"))
PTERA_LABEL = {"ptera_gap": "Ptera, body gap", "ptera_carry": "Ptera, roots joined (wings)",
               "ptera_carry_body": "Ptera, roots joined (+ body)"}


def plots(gs, g, cr, folder: Path):
    from matplotlib.figure import Figure
    folder.mkdir(parents=True, exist_ok=True)
    if gs:
        fig = Figure(figsize=(11, 3.4))
        axs = fig.subplots(1, len(gs))
        for ax, (label, d) in zip(np.atleast_1d(axs), gs.items()):
            for name in MODELS:
                ax.plot(d["speeds"], d[name]["LD"], "o-", color=COL[name], ms=3, label=name)
            for k, ls in PTERA_STYLE:
                if k in d:
                    ax.plot(d["speeds"], d[k]["LD"], ls, color=COL["ptera"], label=PTERA_LABEL[k])
            if label == "jackdaw":
                ax.plot([MEASURED["jackdaw_V_LD_max"][0]], [MEASURED["jackdaw_LD_max"][0]], "k*",
                        ms=11, label="measured (live bird)")
            ax.set_title(f"{label}: glide, wings + body", fontsize=9)
            ax.set_xlabel("airspeed (m/s)")
            ax.set_ylabel("L/D")
            ax.grid(alpha=0.3)
        np.atleast_1d(axs)[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(folder / "ptera_glide_polar.png", dpi=110)
        # lift curves and spanwise loading
        fig = Figure(figsize=(11, 3.4))
        axs = fig.subplots(1, 3)
        for ax, (label, d) in zip(axs, gs.items()):
            for name in MODELS:
                ax.plot(ALPHAS, d[name]["CL_alpha"], "o-", color=COL[name], ms=3, label=name)
            for k, ls in PTERA_STYLE:
                if k in d:
                    ax.plot(ALPHAS, d[k]["CL_alpha"], ls, color=COL["ptera"], label=PTERA_LABEL[k])
            ax.set_title(f"{label}: wing CL at 10 m/s", fontsize=9)
            ax.set_xlabel("body angle of attack (deg)")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "ptera_lift_curves.png", dpi=110)
    if g:
        fig = Figure(figsize=(10, 3.4))
        axs = fig.subplots(1, 3)
        for ax, (label, d) in zip(axs, g.items()):
            q = 0.5 * RHO * 100.0
            for name in MODELS:
                st = d["ours"][name + "_strips"]
                rr = np.array(st["r"])
                f = np.array(st["force"])
                width = np.array(st["area"]) / np.asarray(d["spec"].wings[0].chord_at(rr))
                lift = np.array([pb.lift_drag(x, 4.0)[0] for x in f]) / width / q
                ax.plot(rr, lift, "o-", color=COL[name], ms=3, label=name)
            for src, ls, lab in (("ptera", "--", "Ptera, body gap"),
                                 ("ptera_carry", "-", "Ptera, roots joined")):
                r = d.get(src)
                if r is None:
                    continue
                i = list(ALPHAS).index(4.0)
                pos = np.array(r["strip_pos"][i])
                f = np.array(r["strip_force"][i])
                y = -pos[:, 1] - abs(d["spec"].wings[0].root[1])
                mids = 0.5 * (y[1:] + y[:-1])
                edges = np.concatenate(([2 * y[0] - mids[0]], mids, [2 * y[-1] - mids[-1]]))
                lift = np.array([pb.lift_drag(x, 4.0)[0] for x in f]) / np.diff(edges) / q
                ax.plot(y, lift, ls, color=COL["ptera"], label=lab)
            ax.set_title(f"{label}: lift per span / q at 4 deg", fontsize=9)
            ax.set_xlabel("from the hinge (m; < 0: in the body)", fontsize=8)
            ax.set_ylabel("c cl (m)")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "ptera_span_loading.png", dpi=110)
    if cr:
        for label, d in cr.items():
            fig = Figure(figsize=(11, 6))
            axs = fig.subplots(2, 2).ravel()
            c = d["cases"]["trim"]
            for ax, key, lab in zip(axs, ("lift", "thrust", "my", "power"),
                                    ("lift (N)", "thrust (N)", "pitching moment (N m, + nose down)",
                                     "aerodynamic power (W)")):
                for name in MODELS:
                    o = c["ours"][name]
                    y = o["power_net"] if key == "power" else o[key]
                    ax.plot(np.degrees(o["phase"]), y, color=COL[name], label=name)
                for src, st, lab2 in (("ptera", "o-", "Ptera (body gap)"),
                                      ("ptera_joined", "x--", "Ptera, roots joined (wings' share)")):
                    if usable(c.get(src)):
                        p = c[src]
                        ax.plot(np.degrees(p["phase"]), p[key], st, ms=2.5, color=COL["ptera"],
                                label=lab2, alpha=1.0 if src == "ptera" else 0.6)
                ax.set_xlabel("wingbeat phase (deg; 90 = top of the stroke)")
                ax.set_ylabel(lab, fontsize=8)
                ax.grid(alpha=0.3)
            axs[0].legend(fontsize=7)
            fig.suptitle(f"{label}: wings alone at the cruise trim point (no fold), "
                         f"{d['speed']:g} m/s, body angle {d['alpha']:+.1f} deg", fontsize=10)
            fig.tight_layout()
            fig.savefig(folder / f"ptera_cruise_{label}.png", dpi=110)
        # sensitivities
        fig = Figure(figsize=(11, 3.6))
        axs = fig.subplots(1, 3)
        for ax, qty, lab in zip(axs, ("lift", "thrust", "power"), ("lift (N)", "thrust (N)", "power (W)")):
            for (label, d), mk in zip(cr.items(), ("o", "s")):
                names = ("freq x0.85", "trim", "freq x1.15")
                x = [0.85, 1.0, 1.15]
                for name in MODELS:
                    y = [np.mean(d["cases"][n]["ours"][name]["power_net" if qty == "power" else qty])
                         for n in names]
                    ax.plot(x, y, mk + "-", color=COL[name], ms=4,
                            label=f"{label} {name}" if qty == "lift" else None)
                y = [np.mean(d["cases"][n]["ptera"][qty]) if usable(d["cases"][n].get("ptera"))
                     else np.nan
                     for n in names]
                ax.plot(x, y, mk + "--", color=COL["ptera"], ms=4,
                        label=f"{label} Ptera" if qty == "lift" else None)
            ax.set_xlabel("frequency / trim frequency")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=6)
        fig.suptitle("Frequency sensitivity, wings alone (no fold)", fontsize=10)
        fig.tight_layout()
        fig.savefig(folder / "ptera_cruise_frequency.png", dpi=110)
        fig = Figure(figsize=(11, 3.6))
        axs = fig.subplots(1, 3)
        for ax, qty, lab in zip(axs, ("lift", "thrust", "power"), ("lift (N)", "thrust (N)", "power (W)")):
            for (label, d), mk in zip(cr.items(), ("o", "s")):
                names = ("twist 10 deg", "trim", "twist 30 deg")
                x = [10, 20, 30]
                for name in MODELS:
                    y = [np.mean(d["cases"][n]["ours"][name]["power_net" if qty == "power" else qty])
                         for n in names]
                    ax.plot(x, y, mk + "-", color=COL[name], ms=4,
                            label=f"{label} {name}" if qty == "lift" else None)
                y = [np.mean(d["cases"][n]["ptera"][qty]) if usable(d["cases"][n].get("ptera"))
                     else np.nan
                     for n in names]
                ax.plot(x, y, mk + "--", color=COL["ptera"], ms=4,
                        label=f"{label} Ptera" if qty == "lift" else None)
            ax.set_xlabel("twist (feather) amplitude (deg)")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=6)
        fig.suptitle("Twist-amplitude sensitivity, wings alone (no fold)", fontsize=10)
        fig.tight_layout()
        fig.savefig(folder / "ptera_cruise_twist.png", dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ptera-python", default=None,
                    help=f"Python interpreter with pterasoftware (or ${pb.ENV_VAR})")
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "ornizoo_ptera"),
                    help="folder for cases and results (cache)")
    ap.add_argument("--only", default="all",
                    choices=("all", "sanity", "convergence", "glide", "cruise"))
    ap.add_argument("--candb", default=None, help="model folder of the larger-wing candidate "
                    "(default: built from the published crow with the candidate's numbers)")
    ap.add_argument("--report-only", action="store_true", help="no new runs")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--media", default=str(ROOT / "docs" / "media"))
    args = ap.parse_args()
    py = None if args.report_only else pb.find_ptera_python(args.ptera_python)
    if py is None and not args.report_only:
        print("No Ptera interpreter (use --ptera-python or PTERA_PYTHON): only cached Ptera "
              "results are used.")
    run = Runner(py, Path(args.out))
    t0 = time.time()
    s = g = gs = cr = None
    if args.only in ("all", "sanity"):
        s = sanity(run)
        print(sanity_tables(s))
    if args.only in ("all", "glide"):
        g = glide(run, args.candb)
        gs = glide_summary(g)
        print(glide_table(gs))
    if args.only in ("all", "cruise"):
        cr = cruise(run, args.candb)
        print(cruise_tables(cr))
    if args.only in ("all", "convergence"):
        print(convergence_table(convergence(run)))
    if not args.no_plots:
        plots(gs, g, cr, Path(args.media))
    print(f"\ntotal {time.time() - t0:.0f} s; results in {args.out}")


if __name__ == "__main__":
    main()
