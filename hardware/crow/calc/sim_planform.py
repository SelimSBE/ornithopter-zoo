"""The simulated crow's drawn planform, and the hardware wing next to it.

extract(): imports ornizoo.visuals READ-ONLY (nothing under ornizoo/ or models/
is written) and records, for the crow of models/crow/model.yaml, every flight
feather (root, tip, vane width, emargination, tip shape) and tail feather as
_shingle_wing / _shingle_tail draw them, plus the top-view triangles of the
drawn bird. Output: data/sim_planform.json (re-run after a change of the
model or of ornizoo/visuals.py; tests check params.WING_FEATHERS against it).

figure(): img/planform_vs_sim.png -- top views, same scale, same pose (wings
level, fold 0, tail_fan 1): the simulated crow as drawn, and the hardware.

    python -m hardware.crow.calc.sim_planform
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..cad import geom as G
from ..cad import params as P

DATA = P.HW / "data"
IMG = P.HW / "img"
OUT = DATA / "sim_planform.json"


def extract() -> dict:
    from ornizoo import spec as S
    from ornizoo import visuals as V
    import yaml
    # The hardware carries the candidate-B wing (params.HW_WING) before model.yaml does:
    # the drawing is evaluated, in memory only, for model.yaml with the wing keys replaced
    # by the hardware wing (span, taper, camber). Nothing on disk under models/ changes.
    data = yaml.safe_load(P.MODEL_YAML.read_text(encoding="utf-8"))
    for k in ("span", "taper", "camber_deg"):
        data["wings"][0][k] = P.HW_WING[k]
    sp = S.ModelSpec.from_dict(data, P.MODEL_YAML.parent)
    kit = V.Kit(sp, "bionic_bird")
    rec = []
    orig = V._vane

    def vane(m, root, tip, width, *a, **k):           # record the arguments, draw as usual
        o = orig(m, root, tip, width, *a, **k)
        rec.append(dict(width=float(width), notch=float(k.get("notch", 0.0)),
                        point=float(k.get("point", 0.35)), outline=o[:, :2].tolist()))
        return o
    V._vane = vane
    try:
        w = sp.wings[0]
        prop = dict(sp.visual.proportions or {})
        V._shingle_wing(kit, w, 0, feathers=prop.get("feathers", 8), width=prop.get("feather_width", 1.0),
                        accent=sp.visual.accent or "stripe")
        V._bionic_bird_body(kit)
    finally:
        V._vane = orig
    out = dict(source="ornizoo/visuals.py (_shingle_wing, _vane, _shingle_tail, _bionic_bird_body) with "
                      "models/crow/model.yaml, wing span/taper/camber replaced in memory by the hardware's "
                      "candidate-B wing (params.HW_WING), imported read-only by hardware/crow/calc/sim_planform.py",
               model_yaml_wing=dict(span=P.MODEL_SEMI_SPAN / 1000, taper=P.MODEL_TAPER),
               units="m; wing parts in the wing frame (x forward of the strip axis, y = r from the root); "
                     "body and tail in the body frame",
               wing=dict(root=list(w.root), span=w.span, chord=w.chord, taper=w.taper, wrist=w.wrist,
                         fold_max_deg=w.fold_max_deg),
               feathers=[], tail=[], triangles={})
    for f, r in zip(kit.feathers, rec):
        d = dict(group=f["group"], index=f["index"], root=[float(v) for v in f["root"]],
                 tip=[float(v) for v in f["tip"]], **r)
        (out["tail"] if f["group"] == "tail" else out["feathers"]).append(d)
    for (part, finish), mb in kit.parts.items():
        arr = mb.arrays()
        v, fcs = arr[0], arr[2]
        if len(fcs):
            key = f"{part}/{finish}"
            out["triangles"][key] = np.round(np.asarray(v)[np.asarray(fcs, int)][:, :, :2], 5).tolist()
    OUT.write_text(json.dumps(out))
    return out


def load() -> dict:
    return json.loads(OUT.read_text())


def figure(d: dict | None = None):
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    d = load() if d is None else d
    root = np.array(d["wing"]["root"][:2]) * 1000.0
    fig = Figure(figsize=(15, 6.2))
    axs = fig.subplots(1, 2, sharex=True, sharey=True)
    # --- simulated crow as drawn (mesh triangles, top view)
    ax = axs[0]
    for key, tris in d["triangles"].items():
        part = key.split("/")[0]
        t = np.asarray(tris) * 1000.0
        if part.startswith(("wing", "hand")):
            for s in (1, -1):
                tt = t.copy()
                tt[..., 0] += root[0]
                tt[..., 1] = s * (tt[..., 1] + root[1])
                ax.add_collection(PolyCollection(tt[..., [1, 0]], facecolor="#9fb3d1", edgecolor="none",
                                                 alpha=0.35))
        else:
            ax.add_collection(PolyCollection(t[..., [1, 0]], facecolor="#9fb3d1", edgecolor="none", alpha=0.35))
    for f in d["feathers"]:
        o = np.asarray(f["outline"]) * 1000.0
        for s in (1, -1):
            ax.plot(s * (o[:, 1] + root[1]), o[:, 0] + root[0], color="#33507a", lw=0.6)
    for f in d["tail"]:
        o = np.asarray(f["outline"]) * 1000.0
        ax.plot(o[:, 1], o[:, 0], color="#33507a", lw=0.6)
    ax.set_title("Simulated crow as drawn (ornizoo/visuals.py, bionic_bird), evaluated at the hardware wing:\n"
                 "span %.2f m, taper %.1f, camber %.0f deg (models/crow/model.yaml not yet updated)\n"
                 "hand spread (fold 0), tail_fan 1, top view" % (P.HW_WING["span"], P.HW_WING["taper"],
                                                                P.HW_WING["camber_deg"]), fontsize=9)
    # --- hardware
    ax = axs[1]
    for b in G.blades():
        o = np.asarray(G.blade_outline(b))
        for s in (1, -1):
            ax.fill(s * o[:, 1], o[:, 0], color="#d9c7a0", alpha=0.35, lw=0)
            ax.plot(s * o[:, 1], o[:, 0], color="#7a5a1e", lw=0.6)
            (sx, sy), (tx, ty) = b["spar_pt"], b["tip"]
            ax.plot([s * sy, s * ty], [sx, tx], color="#444", lw=0.5)
    rr = np.linspace(G.PANEL_Y0 - P.HINGE_Y, P.HAND_PANEL_END, 120)
    le = np.array([G.le_x(r) for r in rr])
    back = np.array([G.le_x(r) - G.panel_depth(r) for r in rr])
    rs = np.linspace(G.PANEL_Y0 - P.HINGE_Y, P.SPAR_END_R, 80)
    sp_ = np.array([G.spar_x(r) for r in rs])
    cv = np.asarray(G.covert_outline())
    for s in (1, -1):
        ax.fill(s * cv[:, 1], cv[:, 0], color="#c9c2b0", alpha=0.55, lw=0.5, ec="#8a7a5a")
        ax.fill(np.r_[s * (rr + P.HINGE_Y), s * (rr[::-1] + P.HINGE_Y)], np.r_[le, back[::-1]], color="#bbbbbb",
                alpha=0.8, lw=0)
        ax.plot(s * (rr + P.HINGE_Y), le, color="#555", lw=1.0)
        ax.plot(s * (rs + P.HINGE_Y), sp_, color="k", lw=1.0, ls="--")
    for n, g, poly, z in _rigid_items(0.0):
        if n.startswith(("spar splice", "spar-end fitting")):
            q = np.asarray(poly)
            for s in (1, -1):
                ax.fill(s * q[:, 1], q[:, 0], color="#6d6d6d", lw=0)
    ax.fill([], [], color="#6d6d6d", label="spar splice and spar-end fitting (both 7075)")
    ax.plot([], [], color="k", lw=1.0, ls="--", label="spar (pitch axis, under the panel), ends at %.0f %%"
            % (100 * P.SPAR_END_FRAC))
    ax.plot([], [], color="#444", lw=0.5, label="quills (blades 6-8 socketed in the spar-end fitting)")
    ax.fill([], [], color="#bbbbbb", label="leading-edge panel (outline = drawn LE)")
    ax.fill([], [], color="#c9c2b0", label="covert film")
    ax.fill([], [], color="#d9c7a0", alpha=0.5, label="blade films")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    for tb in G.tail_blades(1.0):
        o = np.asarray(tb["outline"])
        ax.fill(o[:, 1], o[:, 0], color="#d9c7a0", alpha=0.35, lw=0)
        ax.plot(o[:, 1], o[:, 0], color="#7a5a1e", lw=0.6)
    st = np.array(G.BODY_STATIONS)
    ax.fill(np.r_[st[:, 2], -st[::-1, 2]], np.r_[st[:, 0], st[::-1, 0]], color="#cfd3d8", lw=0.8, ec="#666")
    ax.set_title("Hardware (cad/geom.py, params.WING_FEATHERS), semi-span %.0f mm, RIGID wing\n"
                 "(fixed bend at %.0f %%: hand swept %.1f deg; spar to %.0f %%, outer blades on quills), tail_fan 1"
                 % (P.SEMI_SPAN, 100 * P.WRIST_FRAC, G.HAND_SWEEP_DEG, 100 * P.SPAR_END_FRAC), fontsize=9)
    for ax in axs:
        ax.set_aspect("equal")
        ax.set_xlim(-560, 560)
        ax.set_ylim(-470, 260)
        ax.axhline(0, color="#999", lw=0.4, ls=":")
        ax.axvline(0, color="#999", lw=0.4, ls=":")
        ax.set_xlabel("y (mm, + = left wing)")
    axs[0].set_ylabel("x (mm, + = forward; 0 = simulator CoM)")
    fig.tight_layout()
    fig.savefig(IMG / "planform_vs_sim.png", dpi=120, facecolor="white")
    return IMG / "planform_vs_sim.png"


def compare() -> dict:
    """Numbers for DESIGN.md 6.6: hardware vs drawn feathers (tips, angles, areas)."""
    d = load()
    out = []
    for f, b in zip(d["feathers"], G.blades()):
        tip_sim = np.array(f["tip"][:2]) * 1000.0
        ang_sim = math.degrees(math.atan2(tip_sim[1] - f["root"][1] * 1000, -(tip_sim[0] - f["root"][0] * 1000)))
        out.append(dict(index=f["index"], group=f["group"],
                        tip_error_mm=float(np.hypot(b["tip"][0] - P.HINGE_X - tip_sim[0],
                                                    b["tip"][1] - P.HINGE_Y - tip_sim[1])),
                        angle_sim_deg=ang_sim, angle_hw_deg=b["angle"],
                        root_shift_mm=b["clip_r"] - f["root"][1] * 1000.0,
                        length_sim_mm=float(np.hypot(*(tip_sim - np.array(f["root"][:2]) * 1000))),
                        length_hw_film_mm=b["length"], width_mm=b["width"]))
    a_sim_tail = sum(abs(_area(np.asarray(t["outline"]) * 1000)) for t in d["tail"])
    return dict(feathers=out, tail_len_hw_mm=G.TAIL_LEN, tail_len_sim_mm=P.TAIL_VIS_LEN,
                tail_union_area_sim_mm2=G.TAIL_VIS_AREA, tail_area_hw_mm2=P.TAIL_H_AREA,
                tail_sum_blade_area_sim_mm2=a_sim_tail, hand_sweep_deg=G.HAND_SWEEP_DEG)


def _area(o):
    x, y = o[:, 0], o[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


    print(json.dumps(compare(), indent=1))


# ---------------------------------------------------------------------------------------
# range of motion: blade twist (each CLIP blade about the spar, +/- its stop) -- rigid parts
# only; the PET films are meant to overlap and slide. The rigid wing has no fold to sweep.
# ---------------------------------------------------------------------------------------
def _sat(a, b):
    """Convex polygons a, b (lists of (x, y)) overlap? (separating-axis test)"""
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            nx, ny = y2 - y1, x1 - x2
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _rigid_items(twist=None):
    """(name, group, polygon, (z0, z1)) of the rigid parts of one wing (plan view).
    twist: dict blade index -> twist angle (deg) about the spar (clip blades)."""
    from ..cad.parts import _clip as C
    twist = twist or {}
    items = []
    fit = P.SPAR_END_FIT
    for b in G.blades():
        od = P.HAND_SPAR[0] if b["hand"] else P.ARM_SPAR[0]
        x, y = b["spar_pt"]
        ux, uy = b["dir"]
        th = math.radians(twist.get(b["index"], 0.0))
        c, sn = math.cos(th), math.sin(th)
        zt = -b["z_drop"]
        grp = "hand" if b["hand"] else "arm"

        def strip(a, e, w, z0, z1):
            # x-distance from the spar axis shrinks with cos(twist); z sweeps with sin(twist)
            pts = C._strip(x, y, ux, uy, a, e, w)
            pts = [(x + (px - x) * c, py) for px, py in pts]
            dz = [(px - x) * sn for px, _ in C._strip(x, y, ux, uy, a, e, w)]
            return pts, (min(z0 + min(dz), z0), max(z1 + max(dz), z1))
        if b["socket"]:
            q0 = fit["quill_socket"]
            zq = -b["quill_drop"]
            pts, zb = strip(q0, b["quill_len"], b["quill_d"], zq - b["quill_d"] / 2, zq + b["quill_d"] / 2)
            items.append((f"quill {b['index'] + 1}", grp, pts, zb))
            continue
        ring = [(x - od / 2 - 1.6, y - C.CLIP_W / 2), (x + od / 2 + 1.6, y - C.CLIP_W / 2),
                (x + od / 2 + 1.6, y + C.CLIP_W / 2), (x - od / 2 - 1.6, y + C.CLIP_W / 2)]
        items.append((f"clip {b['index'] + 1} ring", grp, ring, (-od / 2 - 1.6, od / 2 + 1.6)))
        pts, zb = strip(0.0, G.CLIP_TAIL, C.TAIL_W, zt - C.TAIL_T / 2, zt + C.TAIL_T / 2)
        items.append((f"clip {b['index'] + 1} tail", grp, pts, zb))
        q0 = od / 2 + 1.0
        pts, zb = strip(q0, q0 + b["quill_len"], b["quill_d"], zt + 0.4 - b["quill_d"] / 2, zt + 0.4 + b["quill_d"] / 2)
        items.append((f"quill {b['index'] + 1}", grp, pts, zb))
    # spar splice (arm socket + hand socket) and spar-end fitting (plan footprints)
    from ..cad.parts._clip import _strip
    sp = P.SPLICE
    ao, ho = P.ARM_SPAR[0], P.HAND_SPAR[0]
    ra = ao / 2 + sp["bond"] + sp["arm_wall"]
    rh = ho / 2 + sp["bond"] + sp["hand_wall"]
    xa0, ya0 = G.spar_x(P.WRIST_R - sp["arm_socket"]), G.y_of(P.WRIST_R - sp["arm_socket"])
    items.append(("spar splice arm socket", "arm", _strip(xa0, ya0, (G.WRIST_X - xa0) / sp["arm_socket"], 1.0 if False else
                                                          (G.WRIST_Y - ya0) / sp["arm_socket"], 0.0, sp["arm_socket"], 2 * ra),
                  (-ra, ra)))
    sw = math.radians(G.HAND_SWEEP_DEG)
    hx, hy_ = -math.sin(sw), math.cos(sw)
    items.append(("spar splice hand socket", "hand", _strip(G.WRIST_X, G.WRIST_Y, hx, hy_, 0.0,
                                                           sp["hand_socket"] / math.cos(sw), 2 * rh), (-rh, rh)))
    from ..cad.parts.spar_end_fitting import footprint
    for k, poly in enumerate(footprint()):
        items.append((f"spar-end fitting {k}", "hand", poly, (-ho / 2 - fit["wall"], ho / 2 + fit["wall"])))
    return items


def rom_check(step=1.0):
    """Blade twist to the stops (neighbouring CLIP blades at opposite stops), the quills
    of the socketed blades against each other and against the clip blades, and the
    spring-coil room between clips. (The rigid wing has no fold to sweep.)"""
    from ..cad.parts import _clip as C
    from .structures import twist_springs
    sp = {s["blade"]: s for s in twist_springs()}
    bl = G.blades()
    clips = [b["index"] for b in bl if not b["socket"]]
    tw_hits = []
    for k in clips[:-1]:
        for s1, s2 in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
            it = _rigid_items({k: s1 * sp[k]["stop_deg"], k + 1: s2 * sp[k + 1]["stop_deg"]})
            a = [i for i in it if i[0].endswith((f" {k + 1}", f"{k + 1} tail", f"{k + 1} ring"))]
            b = [i for i in it if i[0].endswith((f" {k + 2}", f"{k + 2} tail", f"{k + 2} ring"))]
            for an, _, ap, az in a:
                for bn, _, bp, bz in b:
                    if az[1] <= bz[0] or bz[1] <= az[0]:
                        continue
                    if _sat(ap, bp):
                        tw_hits.append(dict(pair=(an, bn), twist=(s1, s2)))
    # socketed quills: clear of each other and of the last clip blade (at its stops)
    q_hits = []
    last = clips[-1]
    for s1 in (1, -1, 0):
        it = _rigid_items({last: s1 * sp[last]["stop_deg"]})
        quills = [i for i in it if i[0].startswith("quill") and bl[int(i[0].split()[1]) - 1]["socket"]]
        others = [i for i in it if i[0].endswith((f" {last + 1}", f"{last + 1} tail", f"{last + 1} ring"))]
        for n1, _, p1, z1 in quills:
            for n2, _, p2, z2 in quills + others:
                if n1 >= n2 and (n2, n1) != (n1, n2) and n2 in [q[0] for q in quills]:
                    continue
                if n1 == n2 or z1[1] <= z2[0] or z2[1] <= z1[0]:
                    continue
                if _sat(p1, p2):
                    q_hits.append(dict(pair=(n1, n2), twist_last_clip=s1))
    # spring coil room: inboard of each clip ring, to the next rigid item
    room = []
    for k in clips:
        b = bl[k]
        lo = b["clip_r"] - C.CLIP_W / 2
        side = "inboard"
        if k == 0:                     # blade 1: the yoke's spar housing is right inboard -> spring outboard
            side = "outboard"
            lo, stop = bl[1]["clip_r"] - C.CLIP_W / 2, b["clip_r"] + C.CLIP_W / 2
        elif b["clip_r"] > P.WRIST_R:  # first clip past the bend: the splice's hand socket is inboard
            stop = P.WRIST_R + P.SPLICE["hand_socket"]
        else:
            stop = bl[k - 1]["clip_r"] + C.CLIP_W / 2
        avail = (lo - stop) / (math.cos(math.radians(G.HAND_SWEEP_DEG)) if b["hand"] else 1.0)
        room.append(dict(blade=k + 1, side=side, available_mm=avail, coil_length_mm=sp[k]["coil_length_mm"],
                         ok=avail >= sp[k]["coil_length_mm"] + 0.5))
    # the last arm clip must clear the splice's arm socket
    b3 = max((bl[k] for k in clips if not bl[k]["hand"]), key=lambda b: b["clip_r"])
    splice_gap = (P.WRIST_R - P.SPLICE["arm_socket"]) - (b3["clip_r"] + C.CLIP_W / 2)
    return dict(twist_interferences=tw_hits, quill_interferences=q_hits, spring_room=room,
                splice_clearance_mm=splice_gap,
                note="planform check with z bands (rigid parts: clip rings, tails, quills, splice, spar-end "
                     "fitting); films excluded (they overlap and slide by design); rigid wing: no fold")


def templates(path=None):
    """1:1 cutting templates of the 8 wing blades (left wing; flip for the right) as SVG in mm:
    outline, quill line, clip end, blade number, 100 mm scale bar."""
    path = path or (P.HW / "print" / "blade_templates.svg")
    out, x0, W, H = [], 10.0, 0.0, 0.0
    for b in G.blades():
        o = np.asarray(G.blade_outline(b))
        ux, uy = b["dir"]
        # rotate so the quill runs along +y (template frame: s along the quill, n across)
        sx, sy = b["spar_pt"]
        s_ = (o[:, 0] - sx) * ux + (o[:, 1] - sy) * uy
        n_ = (o[:, 0] - sx) * uy - (o[:, 1] - sy) * ux
        w = n_.max() - n_.min()
        px = x0 - n_.min()
        pts = " ".join(f"{px + n:.2f},{10 + s:.2f}" for n, s in zip(n_, s_))
        out.append(f'<polygon points="{pts}" fill="none" stroke="black" stroke-width="0.3"/>')
        q0 = (P.SPAR_END_FIT["quill_socket"] if b["socket"] else
              P.HAND_SPAR[0] / 2 + 1.0 if b["hand"] else P.ARM_SPAR[0] / 2 + 1.0)
        out.append(f'<line x1="{px:.2f}" y1="{10 + q0:.2f}" x2="{px:.2f}" y2="{10 + q0 + b["quill_len"]:.2f}" '
                   f'stroke="red" stroke-width="0.3" stroke-dasharray="2,1"/>')
        out.append(f'<line x1="{px - 4:.2f}" y1="{10 + G.CLIP_TAIL:.2f}" x2="{px + 4:.2f}" y2="{10 + G.CLIP_TAIL:.2f}" '
                   f'stroke="blue" stroke-width="0.3"/>')
        out.append(f'<text x="{px + 2:.2f}" y="{10 + s_.max() * 0.5:.2f}" font-size="5">blade {b["index"] + 1} '
                   f'({"socketed quill" if b["socket"] else "hand" if b["hand"] else "arm"}, left; flip for right)</text>')
        x0 += w + 8
        W = x0
        H = max(H, 20 + s_.max())
    H += 20
    cv = np.asarray(G.covert_outline())            # covert: x across, span along the sheet
    cy0, cx0 = cv[:, 1].min(), cv[:, 0].max()
    pts = " ".join(f"{x0 + (cx0 - x):.2f},{10 + (y - cy0):.2f}" for x, y in cv)
    out.append(f'<polygon points="{pts}" fill="none" stroke="black" stroke-width="0.3"/>')
    out.append(f'<text x="{x0 + 2:.2f}" y="{8:.2f}" font-size="5">covert (left; flip for right): '
               f'top edge under the panel, inboard end over blade 4</text>')
    W = x0 + (cx0 - cv[:, 0].min()) + 10
    H = max(H, 30 + cv[:, 1].max() - cy0)
    out.append(f'<line x1="10" y1="{H - 8}" x2="110" y2="{H - 8}" stroke="black" stroke-width="0.6"/>'
               f'<text x="10" y="{H - 2}" font-size="5">100 mm: print at 100 %. Red dashed: quill line. '
               f'Blue: clip end of the film (quill goes on into the clip or socket). Never built or tested.</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}mm" height="{H:.0f}mm" '
           f'viewBox="0 0 {W:.1f} {H:.1f}">' + "".join(out) + "</svg>")
    path.write_text(svg, encoding="utf-8")
    return path


if __name__ == "__main__":
    try:
        extract()
    except Exception as e:                      # simulator being edited: keep the last extraction
        print("extract() failed, using the saved data/sim_planform.json:", e)
    print(figure())
    print(templates())
