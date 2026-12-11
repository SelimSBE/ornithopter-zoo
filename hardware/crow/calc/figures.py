"""All images of hardware/crow/img (offscreen: matplotlib Figure + Agg).

    python -m hardware.crow.calc.figures            # all
    python -m hardware.crow.calc.figures stroke wiring   # some

Renders use the CAD assembly (cad/assembly.py) as flat-shaded triangles in
one depth-sorted collection; labels are placed in 2D with leader lines.
"""

from __future__ import annotations

import math
import sys

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from ..cad import geom as G
from ..cad import params as P
from . import linkage

IMG = P.HW / "img"
LIGHT = np.array([0.35, -0.45, 0.82])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _save(fig, name, dpi=130):
    IMG.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(IMG / name, dpi=dpi, facecolor="white")
    print("wrote", IMG / name)


# --- 3D rendering --------------------------------------------------------------------
def subdivide(t, lmax):
    """Split triangles until every edge is shorter than lmax (longest-edge
    bisection), so a crop box can cut long thin bodies cleanly."""
    out = []
    work = t
    for _ in range(14):
        e = np.stack([np.linalg.norm(work[:, 1] - work[:, 0], axis=1),
                      np.linalg.norm(work[:, 2] - work[:, 1], axis=1),
                      np.linalg.norm(work[:, 0] - work[:, 2], axis=1)], axis=1)
        big = e.max(axis=1) > lmax
        out.append(work[~big])
        w = work[big]
        if len(w) == 0:
            break
        k = e[big].argmax(axis=1)
        a = w[np.arange(len(w)), k]
        b = w[np.arange(len(w)), (k + 1) % 3]
        c = w[np.arange(len(w)), (k + 2) % 3]
        m = 0.5 * (a + b)
        work = np.concatenate([np.stack([a, m, c], axis=1), np.stack([m, b, c], axis=1)])
    else:
        out.append(work)
    return np.concatenate(out)


def _collect(items, box=None):
    polys, cols, edges = [], [], []
    for it in items:
        t = it["tris"]
        if len(t) == 0:
            continue
        if box is not None:
            span = float(np.max(np.asarray(box[1]) - np.asarray(box[0])))
            t = subdivide(t, span / 25.0)
            c = t.mean(axis=1)
            lo, hi = np.asarray(box[0]), np.asarray(box[1])
            keep = np.all((c >= lo) & (c <= hi), axis=1)
            t = t[keep]
            if len(t) == 0:
                continue
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nn = np.linalg.norm(n, axis=1)
        nn[nn == 0] = 1
        shade = 0.45 + 0.55 * np.abs((n / nn[:, None]) @ LIGHT)
        base = np.array(to_rgba(it["color"]))
        rgba = np.tile(base, (len(t), 1))
        rgba[:, :3] *= shade[:, None]
        rgba[:, 3] = it.get("alpha", 1.0)
        polys.append(t)
        cols.append(rgba)
        if it.get("edge"):
            # films are fans of triangles (centre, p[i], p[i+1]): the outline is edge 1-2
            edges.append(t[:, 1:3, :])
    return polys, cols, edges


def render(items, ax, elev, azim, box=None, ortho=True, zoom=1.25, exclude=()):
    items = [it for it in items if not any(it["name"].startswith(e) for e in exclude)]
    polys, cols, edges = _collect(items, box)
    T = np.concatenate(polys)
    C = np.concatenate(cols)
    pc = Poly3DCollection(T, facecolors=C, edgecolors="none", linewidths=0)
    ax.add_collection3d(pc)
    if edges:
        # film outlines (blade, covert, tail-blade and fin films): without them a film seen
        # edge-on (wings and tail fan in the side view) disappears
        from ..cad.assembly import COL
        ax.add_collection3d(Line3DCollection(np.concatenate(edges), colors=COL["film_edge"], linewidths=0.6))
    pts = T.reshape(-1, 3)
    lo, hi = (pts.min(0), pts.max(0)) if box is None else (np.asarray(box[0]), np.asarray(box[1]))
    if box is not None:
        lo = np.maximum(lo, pts.min(0))
        hi = np.minimum(hi, pts.max(0))
    r = np.maximum(hi - lo, 1.0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(r), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    if ortho:
        ax.set_proj_type("ortho")
    ax.set_axis_off()
    return ax


def label(fig, ax, xyz, text, xytext):
    """Leader-line label from a 3D point to a figure-fraction text position."""
    fig.canvas.draw()
    x2, y2, _ = proj3d.proj_transform(*xyz, ax.get_proj())
    disp = ax.transData.transform((x2, y2))
    ff = fig.transFigure.inverted().transform(disp)
    fig.add_artist(_arrow(ff, xytext))
    fig.text(xytext[0], xytext[1], text, fontsize=8.5, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#555555", lw=0.6))


def _arrow(p0, p1):
    from matplotlib.lines import Line2D
    return Line2D([p0[0], p1[0]], [p0[1], p1[1]], transform=None, color="#333333", lw=0.7,
                  marker="o", markersize=2.5, markevery=[0])


def _fix_arrow_transforms(fig):
    for a in fig.artists if hasattr(fig, "artists") else []:
        a.set_transform(fig.transFigure)


def _new3d(w=10, h=7.5):
    fig = Figure(figsize=(w, h))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 0.93], projection="3d")
    return fig, ax


def _labelled(fig, ax, labels):
    fig.canvas.draw()
    for xyz, text, pos in labels:
        x2, y2, _ = proj3d.proj_transform(*xyz, ax.get_proj())
        ff = fig.transFigure.inverted().transform(ax.transData.transform((x2, y2)))
        from matplotlib.lines import Line2D
        fig.add_artist(Line2D([ff[0], pos[0]], [ff[1], pos[1]], transform=fig.transFigure, color="#333333",
                              lw=0.7))
        fig.add_artist(Line2D([ff[0]], [ff[1]], transform=fig.transFigure, color="#c0392b", marker="o",
                              markersize=3))
        fig.text(pos[0], pos[1], text, fontsize=8.5, ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#555555", lw=0.6))


def fig_assembly():
    from ..cad import assembly as A
    views = {"assembly_top.png": (90, 180, "Top view (nose up), wings level (rigid wing)"),
             "assembly_side.png": (0, 90, "Left side view (nose left), wings level (edge-on)"),
             "assembly_34.png": (24, 40, "3/4 view from front left, wings level")}
    A.SHELL_ALPHA = 1.0                      # the body as it will look: shell opaque
    items, pose = A.assemble()
    for name, (el, az, title) in views.items():
        fig, ax = _new3d(10, 7.5 if "top" not in name else 9)
        render(items, ax, el, az, zoom={"assembly_top.png": 1.0, "assembly_side.png": 2.1}.get(name, 1.15))
        fig.suptitle(f"Crow hardware design (NOT built): {title}", fontsize=11)
        fig.text(0.01, 0.01, f"span {P.WINGSPAN:.0f} mm, body {P.BODY_LENGTH:.0f} mm; shell opaque; film outlines "
                 "drawn; bought parts as simple stand-ins", fontsize=8, color="#555555")
        _save(fig, name)
    # x-ray side view: the shell translucent, to see the drive inside it
    A.SHELL_ALPHA = 0.18
    items, pose = A.assemble()
    fig, ax = _new3d(10, 7.5)
    render(items, ax, 0, 90, zoom=2.1)
    fig.suptitle("Crow hardware design (NOT built): left side view, shell translucent (x-ray)", fontsize=11)
    fig.text(0.01, 0.01, "ventral fin (0.0198 m^2, all-moving rudder) under the tail; tail fan and wings edge-on "
             "(outlines)", fontsize=8, color="#555555")
    _save(fig, "assembly_side_xray.png")
    # exploded (shell opaque)
    A.SHELL_ALPHA = 1.0
    items, _ = A.assemble()
    items = A.explode(items)
    fig, ax = _new3d(11, 8)
    render(items, ax, 26, 40)
    fig.suptitle("Exploded view: shell pieces (nose, canopy, belly, tail upper, battery hatch), gearbox, avionics, "
                 "wings, tail", fontsize=10.5)
    _save(fig, "assembly_exploded.png")
    A.SHELL_ALPHA = 0.18


def fig_fit():
    """Body cross-sections at the gearbox (and battery) stations: the shell's real
    section (its mesh cut at x), the FIT_MARGIN line inside it, and every enclosed
    and pass-through part swept through its whole motion, sliced at the same x."""
    from matplotlib.lines import Line2D
    from ..cad import fit as F
    from ..cad import meshgeo as M
    bodies, th0 = F.rest_bodies()
    stations = [(23.0, "gearbox front plate"), (32.0, "output gears"), (43.0, "conrods"),
                (49.0, "right conrod (staggered)"), (100.0, "shoulder front frame"), (-78.0, "battery, avionics deck")]
    shell = [b for b in bodies if F.category(b) == "shell"]
    fig = Figure(figsize=(13, 9))
    FigureCanvasAgg(fig)
    cols = {"enclosed": "#c0392b", "pass": "#2e86c1"}
    for k, (xs, title) in enumerate(stations):
        ax = fig.add_subplot(2, 3, k + 1)
        # shell section: cut every shell triangle with the plane x = xs
        for b in shell:
            t = b["tris"]
            d = t[..., 0] - xs
            m = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
            for tri, dd in zip(t[m], d[m]):
                pts = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    if (dd[i] < 0) != (dd[j] < 0):
                        u = dd[i] / (dd[i] - dd[j])
                        pts.append(tri[i] + u * (tri[j] - tri[i]))
                if len(pts) == 2:
                    ax.plot([pts[0][1], pts[1][1]], [pts[0][2], pts[1][2]], color="#333333", lw=1.0)
        yi, zi = G.section_curve(xs, G.SHELL_T + P.FIT_MARGIN, 240)
        ax.plot(np.r_[yi, yi[:1]], np.r_[zi, zi[:1]], color="#7f8c8d", lw=0.7, ls="--")
        for b in bodies:
            cat = F.category(b)
            if cat not in cols:
                continue
            lo, hi = M.bbox(b["tris"])
            sts = F.states_for(b, th0, 10.0)
            if not (lo[0] - 20 <= xs <= hi[0] + 20):
                continue
            pts0 = M.sample_points(b["tris"], 1.0)
            pts0 = pts0[np.abs(pts0[:, 0] - xs) < 25.0]
            for st in sts[:: max(1, len(sts) // 72)]:
                q = F.pose(b, pts0[:, None, :], st, th0)[:, 0, :]
                q = q[np.abs(q[:, 0] - xs) < 0.6]
                if len(q):
                    ax.plot(q[:, 1], q[:, 2], ",", color=cols[cat], alpha=0.5)
        ax.set_aspect("equal")
        ax.set_xlim(-70, 70)
        ax.set_ylim(-75, 65)
        ax.set_title(f"x = {xs:g} mm: {title}", fontsize=10)
        ax.grid(alpha=0.25)
        if k % 3 == 0:
            ax.set_ylabel("z (mm)")
        if k >= 3:
            ax.set_xlabel("y (mm, + = left)")
    fig.legend(handles=[Line2D([], [], color="#333333", lw=1.0, label="shell section (wall 0.6 mm, real mesh)"),
                        Line2D([], [], color="#7f8c8d", lw=0.7, ls="--",
                               label=f"FIT_MARGIN = {P.FIT_MARGIN:g} mm inside the wall"),
                        Line2D([], [], color=cols["enclosed"], marker="o", ls="", ms=3,
                               label="enclosed parts, swept (crank turn, tail travel)"),
                        Line2D([], [], color=cols["pass"], marker="o", ls="", ms=3,
                               label="parts passing through an opening (yokes, spar, caps; incidence range)")],
               loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Fit check: body sections with the swept drive envelope inside the shell (cad/fit.py)",
                 fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.12, wspace=0.15, hspace=0.25)
    _save(fig, "fit_sections.png")


def fig_closeups():
    from ..cad import assembly as A
    c = P.gear_centres()
    hy, hz = P.HINGE_Y, P.HINGE_Z
    # gearbox: no shells, no wings beyond the yokes
    items, _ = A.assemble(with_shell=False)
    gb_box = ((-25, -70, -65), (110, 70, 50))
    fig, ax = _new3d(10, 7.5)
    render(items, ax, 18, 35, box=gb_box, exclude=("blade", "le_panel", "blade_clip"))
    fig.suptitle("Gearbox and flap linkage (shell removed), seen from front left", fontsize=11)
    oy, oz = c["out_l"]
    iy, iz = c["inter"]
    my, mz = c["motor"]
    q, p = __import__("hardware.crow.cad.parts.conrod", fromlist=["pins"]).pins()
    _labelled(fig, ax, [
        ((-6, my, mz), f"motor 2308 {P.MOTOR_KV:.0f} Kv, {P.BATTERY_CELLS}S\n(behind the plates)", (0.10, 0.80)),
        ((16, iy, iz + 22), f"stage 1: {P.Z_MOTOR}T/{P.Z_STAGE1}T m{P.MOD1}", (0.18, 0.18)),
        ((32, iy, iz), f"stage 2 pinion\n{P.Z_PINION2}T m{P.MOD2} steel", (0.50, 0.08)),
        ((36, oy, oz - 14), f"output gear L {P.Z_OUT}T on 2 x {P.OUT_BRG}\ncrank {P.CRANK_A} mm, overhung pin (no cheek)", (0.80, 0.14)),
        ((42, *(np.add(q, p) / 2)), f"conrod {P.CONROD_B} mm, 7075\n{P.ROD_BRG} eyes, {P.LINK_PIN_D:g} mm pins", (0.88, 0.42)),
        ((37, hy - 12, hz - 5), f"yoke clevis lever R {P.ROCKER_R} mm", (0.80, 0.80)),
        ((23, 0, 30), "CF front plate: Al stub bosses, fixed axles\n(G10 rear plate behind; slip clutch between)", (0.40, 0.88)),
        ((0.5 * sum(P.FLAP_HORN_X), 0, hz - P.FLAP_HORN_R), "flap-spring cartridge (F1)\nbetween the yoke horns", (0.10, 0.65)),
        ((23, -30, -10), "CF front plate 2 mm", (0.08, 0.50)),
    ])
    _save(fig, "closeup_gearbox.png")
    # shoulder: yoke, spar bearings, incidence servo
    sh_box = ((20, 5, -20), (110, 110, 50))
    fig, ax = _new3d(10, 7.5)
    render(items, ax, 24, 50, box=sh_box, exclude=("blade", "le_panel", "blade_clip"))
    fig.suptitle("Left shoulder: flap hinge (yoke) and wing pitch (incidence) joint", fontsize=11)
    _labelled(fig, ax, [
        ((66, hy, hz + 8), f"7075 yoke (machined) on 2x {P.YOKE_BRG}\n(flap axis // x)", (0.20, 0.85)),
        ((0.5 * sum(P.FLAP_HORN_X), hy - 8, hz - P.FLAP_HORN_R), "flap-spring horn + cartridge (F1)", (0.10, 0.55)),
        ((G.SPAR_ROOT_X, hy + 20, hz + 8.5), f"spar root in 2x {P.SPAR_BRG}\n({P.SPAR_BRG_SPACING:g} mm apart, pitch axis = spar)", (0.55, 0.90)),
        ((60, hy - 2, 8), f"incidence servo\n{P.SERVO_RATED_KGCM:g} kg cm class", (0.12, 0.30)),
        ((G.SPAR_ROOT_X, hy + 14, hz - 14), "clamped spar horn (PA-CF,\nno cross hole, 3:1 link)", (0.50, 0.10)),
        ((100, hy, hz), "front stub in Al boss\n(CF shoulder frame)", (0.85, 0.30)),
        (G.spar_point(70), f"arm spar {P.ARM_SPAR[0]:g}x{P.ARM_SPAR[1]:g} CF\n+ {P.ARM_SPAR_PLUG[0]:g}x{P.ARM_SPAR_PLUG[1]:g} plug inside", (0.85, 0.70)),
    ])
    _save(fig, "closeup_shoulder.png")
    # outer wing: splice at the bend, spar-end fitting, socketed quills (top view, nose up)
    items, pose = A.assemble()
    wy, xw = G.WRIST_Y, G.WRIST_X
    hw_box = ((-260, 150, -40), (130, 560, 60))
    fig, ax = _new3d(10, 7.5)
    render(items, ax, 90, 180, box=hw_box, zoom=1.15, exclude=("tail", "fin"))
    fig.suptitle("Left wing, top view: the rigid outer wing. Fixed bend at %.0f %% (spar splice), spar ends at "
                 "%.0f %%, blades 6-8 on quills" % (100 * P.WRIST_FRAC, 100 * P.SPAR_END_FRAC), fontsize=10.5)
    bl = G.blades()
    fx, fy = G.spar_x(P.SPAR_END_R - 8), G.y_of(P.SPAR_END_R - 8)
    sk = [b for b in bl if b["socket"]]
    _labelled(fig, ax, [
        ((xw, wy, hz), "spar splice, 7075 (fixed %.0f deg bend):\n%g x %g arm spar <-> %g x %g hand spar"
         % (G.HAND_SWEEP_DEG, *P.ARM_SPAR, *P.HAND_SPAR), (0.80, 0.90)),
        ((fx, fy, hz), "spar-end fitting, 7075:\nhand spar ends at r = %.0f mm" % P.SPAR_END_R, (0.86, 0.62)),
        ((*sk[1]["quill_mid"], hz - 2), "blades 6-8: %g mm carbon quills\nbonded in the fitting (no hinge)"
         % sk[1]["quill_d"], (0.14, 0.20)),
        ((G.te_x(150) + 60, 160, hz - 2), "arm blades 1-4 (clips + springs)", (0.86, 0.22)),
        ((*bl[4]["quill_mid"], hz - 2), "blade 5: clip on the hand spar", (0.50, 0.08)),
        (G.spar_point(300), "hand spar %g x %g CF, swept %.0f deg\n+ leading-edge panel to r = %.0f"
         % (*P.HAND_SPAR, G.HAND_SWEEP_DEG, P.HAND_PANEL_END), (0.14, 0.82)),
    ])
    _save(fig, "closeup_outer_wing.png")
    # tail
    items, _ = A.assemble(elevator=-10.0, tail_fan=1.0, with_shell=False)
    tx, tz = P.TAIL_PIVOT_X, P.TAIL_PIVOT_Z
    t_box = ((-380, -200, -150), (-60, 200, 60))
    fig, ax = _new3d(10, 7.5)
    render(items, ax, 30, 140, box=t_box, exclude=("battery", "avionics", "flight", "ESC", "BEC", "receiver",
                                                    "airspeed", "GPS", "shell"))
    fig.suptitle("Tail: pitching carriage (elevator -10 deg), 6-blade fan (tail_fan = 1), all-moving fin",
                 fontsize=10.5)
    fx = G.FAN_PIVOT_X
    _labelled(fig, ax, [
        ((tx, 12, tz), "tail pitch hinge\n3 mm pin (elevator)", (0.82, 0.86)),
        ((fx, 0, tz + 8), "fan pivot pin\n6 stacked blade roots", (0.48, 0.92)),
        ((fx - 20, 0, tz + 14), "cam slider\n(fan servo)", (0.18, 0.84)),
        ((tx + 28, 10, tz + 12), "elevator servo", (0.88, 0.60)),
        ((tx - 20, 0, tz - 14), "rudder servo\n(on carriage)", (0.85, 0.25)),
        ((G.FIN_PIVOT_X - 60, 0, -60), "all-moving ventral fin", (0.40, 0.10)),
        (tuple(min((it for it in items if it["name"].startswith("tail blade")),
                   key=lambda it: it["tris"][..., 1].mean())["tris"].reshape(-1, 3).mean(0)),
         "tail blades (PET film)", (0.88, 0.45)),
    ])
    _save(fig, "closeup_tail.png")


# --- 2D drawings ------------------------------------------------------------------------
def fig_linkage():
    fig = Figure(figsize=(10, 7))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.06, 0.08, 0.6, 0.84])
    H, O, R, delta, a, b = linkage.geometry()
    s = linkage.summary()
    th0 = math.radians(s["phase_theta0_deg"])
    c = P.gear_centres()
    for k, col in (("out_l", "#e8e2d0"), ("out_r", "#e8e2d0")):
        ax.add_patch(Circle(c[k], P.Z_OUT * P.MOD2 / 2, fc=col, ec="#888", lw=0.8))
    ax.add_patch(Circle(c["inter"], P.Z_PINION2 * P.MOD2 / 2, fc="#bbb", ec="#666", lw=0.8))
    ax.add_patch(Circle(c["inter"], P.Z_STAGE1 * P.MOD1 / 2, fc="none", ec="#aaa", lw=0.6, ls="--"))
    ax.add_patch(Circle(c["motor"], 14, fc="none", ec="#b04a3a", lw=0.8, ls="--"))
    ax.text(*c["motor"], "motor", ha="center", va="center", fontsize=8, color="#b04a3a")
    cols = {"wing up (phi max)": "#2471a3", "level (phi = 0)": "#222222", "wing down (phi min)": "#c0392b"}
    th_all = np.linspace(0, 2 * math.pi, 721)
    phi_all = linkage.solve(th_all)[0]
    picks = {"wing up (phi max)": th_all[np.argmax(phi_all)],
             "level (phi = 0)": math.radians(linkage.crank_angle_level()),
             "wing down (phi min)": th_all[np.argmin(phi_all)]}
    for lab, th in picks.items():
        phi, mu, Pp, Q = linkage.solve(np.array([th]))
        Pp, Q = Pp[:, 0], Q[:, 0]
        col = cols[lab]
        for sgn in (1, -1):
            m = np.array([sgn, 1])
            ax.plot(*np.c_[O * m, Q * m], color=col, lw=2.2)
            ax.plot(*np.c_[Q * m, Pp * m], color=col, lw=1.6)
            ax.plot(*np.c_[H * m, Pp * m], color=col, lw=2.2)
            tip = H * m + np.array([sgn * math.cos(phi[0]), math.sin(phi[0])]) * 120
            ax.plot(*np.c_[H * m, tip], color=col, lw=1.0, ls=":")
        ax.plot([], [], color=col, label=f"{lab}: {math.degrees(phi[0]):+.1f} deg")
    for sgn in (1, -1):
        ax.plot(*(H * np.array([sgn, 1])), "ko", ms=5)
        ax.plot(*(O * np.array([sgn, 1])), "k+", ms=8)
        ax.add_patch(Circle(O * np.array([sgn, 1]), a, fc="none", ec="#999", lw=0.6, ls=":"))
    ax.annotate("flap hinge H\n(y=%.0f, z=%.0f)" % tuple(H), H, (H[0] + 30, H[1] + 35), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("crank centre O\n= output gear L", O, (O[0] + 40, O[1] - 30), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.axhline(0, color="#ccc", lw=0.5)
    ax.axvline(0, color="#ccc", lw=0.5)
    ax.text(-128, -2, "CoM height (z = 0)", fontsize=7, color="#888", va="top")
    ax.set_aspect("equal")
    ax.set_xlim(-130, 130)
    ax.set_ylim(-75, 120)
    ax.set_xlabel("y (mm, + = left wing)")
    ax.set_ylabel("z (mm)")
    ax.legend(loc="upper center", fontsize=8, framealpha=0.95)
    ax.set_title("Flap crank-rocker, front view (seen from ahead; left wing on the right)", fontsize=10)
    tx = fig.add_axes([0.68, 0.08, 0.3, 0.84])
    tx.axis("off")
    txt = (f"Link lengths (mm)\n"
           f"  crank a (OQ)          {a:6.1f}\n"
           f"  conrod b (QP)         {b:6.1f}\n"
           f"  lever R (HP)          {R:6.1f}\n"
           f"  lever offset delta    {math.degrees(delta):6.1f} deg\n"
           f"  crank below hinge     {-P.CRANK_DZ:6.1f}\n"
           f"  crank |y|             {P.OUT_GEAR_Y:6.1f}\n\n"
           f"Result (calc/linkage.py)\n"
           f"  1st-harmonic amp  {s['amplitude_deg']:6.2f} deg\n"
           f"  sim stroke_amp    {P.STROKE_AMP_DEG:6.2f} deg\n"
           f"  mean              {s['mean_deg']:+6.2f} deg\n"
           f"  peaks        {s['peak_up_deg']:+.1f} / {s['peak_down_deg']:+.1f} deg\n"
           f"  rms vs sine       {s['rms_vs_sine_deg']:6.2f} deg\n"
           f"  min transmission  {s['transmission_min_deg']:6.1f} deg\n\n"
           f"Gears: {P.Z_MOTOR}/{P.Z_STAGE1} m{P.MOD1}, {P.Z_PINION2}/{P.Z_OUT} m{P.MOD2}\n"
           f"  ratio {P.GEAR_RATIO:.1f}:1; the two {P.Z_OUT}T output\n"
           f"  gears mesh at y = 0 and counter-\n"
           f"  rotate: mirror-symmetric stroke.\n\n"
           f"Rigid wing: no fold drive (the\n"
           f"  output gears carry only the crank\n"
           f"  pin and the glide-lock hole).")
    tx.text(0, 1, txt, va="top", family="monospace", fontsize=8.5)
    _save(fig, "linkage_diagram.png")


def fig_stroke():
    fig = Figure(figsize=(10, 6.5))
    FigureCanvasAgg(fig)
    s = linkage.summary()
    th0 = math.radians(s["phase_theta0_deg"])
    ph = np.linspace(0, 2 * math.pi, 721)
    phi = np.degrees(np.unwrap(linkage.solve(ph + th0)[0]))
    phi = (phi + 180) % 360 - 180
    sim = P.STROKE_AMP_DEG * np.sin(ph)
    ax = fig.add_axes([0.08, 0.40, 0.88, 0.52])
    ax.plot(np.degrees(ph), sim, color="#888", lw=2.5, label=f"simulator: {P.STROKE_AMP_DEG:.0f} sin(ph)")
    ax.plot(np.degrees(ph), phi, color="#c0392b", lw=1.6, label="crank-rocker (as designed)")
    A, t0, c0, rms = linkage.harmonic_fit(ph + th0, np.radians(phi))
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 45))
    ax.set_ylabel("angle (deg)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title(f"Stroke angle vs sim phase: first harmonic {s['amplitude_deg']:.2f} deg (sim 35), "
                 f"mean {s['mean_deg']:+.2f}, rms deviation {s['rms_vs_sine_deg']:.2f} deg", fontsize=10)
    ax2 = fig.add_axes([0.08, 0.08, 0.88, 0.24])
    ax2.plot(np.degrees(ph), phi - sim, color="#c0392b", lw=1.2)
    ax2.axhline(0, color="#888", lw=0.6)
    ax2.set_xlim(0, 360)
    ax2.set_xticks(range(0, 361, 45))
    ax2.set_xlabel("simulator phase ph (deg); crank angle = ph %+.1f deg" % s["phase_theta0_deg"])
    ax2.set_ylabel("linkage - sim (deg)")
    ax2.grid(alpha=0.3)
    _save(fig, "stroke_vs_sim.png")


def fig_wiring():
    fig = Figure(figsize=(11, 7.5))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.92])
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 75)
    ax.axis("off")
    fig.suptitle(f"Wiring diagram (crow, {P.BATTERY_CELLS}S). Power: thick; PWM / signals: thin. Never built.", fontsize=11)

    def blk(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)
        return (x, y, w, h)

    def wire(p, q, col="#333", lw=1.0, txt=None, ls="-"):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, ls=ls)
        if txt:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.8, txt, fontsize=7, ha="center", color=col)

    blk(2, 30, 14, 10, f"LiPo {P.BATTERY_CELLS}S\n{P.BATTERY_MAH:.0f} mAh\nXT30", "#f3e3a2")
    blk(24, 50, 16, 9, "ESC 30 A\n(current limit\n%.0f A)" % P.ESC_I_LIMIT_A, "#cfe8d6")
    blk(50, 52, 14, 7, f"motor 2308\n{P.MOTOR_KV:.0f} Kv", "#efc8bf")
    blk(24, 30, 16, 9, "BEC 5-6 V 3 A\n(servo rail)", "#cfe8d6")
    blk(24, 12, 16, 9, "FC power\n(5 V from FC\nregulator)", "#e6e6e6")
    fc = blk(52, 18, 22, 24, "FLIGHT CONTROLLER\n(ArduPilot-capable,\n20x20 mm)\n\nIMU + baro\n"
             "battery V / I sense", "#d6e4f5")
    blk(84, 63, 20, 7, "receiver (ELRS-class)\nUART + telemetry", "#e6e6e6")
    blk(84, 53, 20, 7, "GPS + compass\nUART + I2C", "#e6e6e6")
    blk(84, 43, 20, 7, "airspeed sensor\nI2C (pitot tubes)", "#e6e6e6")
    blk(84, 33, 20, 7, "Hall sensor (crank)\ndigital input", "#e6e6e6")
    servos = ["S1 incidence L", "S2 incidence R", "S3 elevator", "S4 rudder", "S5 tail fan", "S6 glide lock"]
    for i, sname in enumerate(servos):
        blk(84 - (0 if i < 3 else 0), 24 - 4.2 * i if False else 2 + 0 * i, 1, 1, "", "white") if False else None
    for i, sname in enumerate(servos):
        x = 4 + 13.0 * i if i < 6 else 0
        blk(x + 2, 2, 11, 5, sname, "#dfe3f0")
        wire((x + 7.5, 7.4), (60 if i < 3 else 66, 17.6), col="#3a4d7a", lw=0.8)
    # power
    wire((16, 36), (24, 54), col="#b03a2e", lw=3, txt="batt +/-")
    wire((16, 34), (24, 34), col="#b03a2e", lw=3)
    wire((16, 32), (24, 16), col="#b03a2e", lw=2)
    wire((40, 55), (50, 55), col="#b03a2e", lw=3, txt="3 phases")
    wire((40, 34), (52, 30), col="#b03a2e", lw=1.6, txt="5-6 V servo rail")
    wire((40, 16), (52, 22), col="#b03a2e", lw=1.6)
    # signals
    wire((32, 50), (56, 42), col="#3a4d7a", lw=0.9, txt="throttle PWM / DShot")
    for y in (66.5, 56.5, 46.5, 36.5):
        wire((84, y), (74, 40 - (66.5 - y) / 3), col="#3a4d7a", lw=0.8)
    ax.text(2, 70, "Notes\n- servo rail on its own BEC: 5-6 servos stall at > 3 A together\n"
            "- battery current sensed by the FC (power module or ESC current sensor)\n"
            "- Hall sensor gives crank phase once per beat: glide park + phase estimate\n"
            "- arm switch + prop-less style bench arming required (see BUILD.md)", fontsize=8, va="top")
    _save(fig, "wiring_diagram.png")


FIGS = {"stroke": fig_stroke, "linkage": fig_linkage, "wiring": fig_wiring, "assembly": fig_assembly,
        "closeups": fig_closeups, "fit": fig_fit}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
