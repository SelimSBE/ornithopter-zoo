"""Run one exported ornithopter-zoo case in Ptera Software.

This script is executed with the Python interpreter of an environment that
has Ptera Software (https://github.com/camUrban/PteraSoftware) installed,
NOT with the ornizoo environment:

    <ptera-python> tools/ptera_runner.py case.json result.json

It imports only numpy, json and pterasoftware (never ornizoo), reads a case
written by ``ornizoo.reference.ptera_bridge.export_case`` and writes the
cycle-resolved and cycle-averaged loads to ``result.json``. The format of
both files is documented in ``ornizoo/reference/ptera_bridge.py``.

Conventions (checked numerically on every run, see ``geometry_check`` in the
result): our body frame is x forward, y left, z up with the origin at the
centre of mass; Ptera's geometry axes are x aft, y right, z up. The two are
related by a 180 deg rotation about z, so a vector maps as (x, y, z) ->
(-x, -y, z) and the airplane's CG is put at our centre of mass. The right
wing (our s = -1) is built as a Ptera Wing with type-5 symmetry about the
body x-z plane; Ptera reflects it to make the left wing, as our model does.

Every wing cross section is placed exactly where the case puts it: the
root section's leading point and orientation become the Wing's
``Ler_Gs_Cgs`` and ``angles_Gs_to_Wn_ixyz``, every other section's leading
point and orientation become its ``Lp_Wcsp_Lpp`` and
``angles_Wcsp_to_Wcs_ixyz`` relative to the previous section, and each of
these numbers is prescribed through time as a periodic custom spacing
function sampled from the case (one wingbeat). Between cross sections
Ptera interpolates the surface linearly.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

import pterasoftware as ps

D = np.diag([-1.0, -1.0, 1.0])          # our body frame <-> Ptera geometry axes


def to_g(v):
    """Body-frame vectors (..., 3) to Ptera geometry axes (and back: D = D^-1)."""
    return np.asarray(v, float) @ D


def decompose_ixyz(R):
    """Angles (deg) of an active intrinsic x-y'-z'' rotation R = Rx Ry Rz."""
    b = math.asin(max(-1.0, min(1.0, R[0, 2])))
    a = math.atan2(-R[1, 2], R[2, 2])
    c = math.atan2(-R[0, 1], R[0, 0])
    return np.degrees([a, b, c])


def section_frames(le, chord_dir, normal):
    """Ptera wing-cross-section axes (columns x, y, z in geometry axes) from
    our leading points, chord directions (TE -> LE) and upper normals, all
    in the body frame. Arrays (..., M, 3); returns (..., M, 3, 3)."""
    c = to_g(chord_dir)
    n = to_g(normal)
    x = -c
    y = np.cross(c, n)
    return np.stack((x, y, n), axis=-1)


def ptera_parameters(case):
    """Per phase sample: Wing Ler and angles, and per non-root section Lp and
    angles relative to its parent. Returns dict of arrays (K, ...)."""
    g = case["geometry"]
    le = to_g(np.array(g["le"]))                       # (K, M, 3)
    B = section_frames(np.array(g["le"]), np.array(g["chord_dir"]), np.array(g["normal"]))
    K, M = le.shape[:2]
    ler = le[:, 0, :]
    wing_angles = np.array([decompose_ixyz(B[k, 0]) for k in range(K)])
    lp = np.zeros((K, M, 3))
    ang = np.zeros((K, M, 3))
    for k in range(K):
        for j in range(1, M):
            P = B[k, j - 1]
            lp[k, j] = P.T @ (le[k, j] - le[k, j - 1])
            ang[k, j] = decompose_ixyz(P.T @ B[k, j])
    return {"ler": ler, "wing_angles": wing_angles, "lp": lp, "angles": ang}


class PeriodicSignal:
    """Normalised periodic custom spacing function for Ptera: f(x) =
    (g(x) - g(0)) / amp with amp = (max g - min g) / 2, g sampled at K
    uniform phases over [0, 2 pi) and interpolated linearly (periodic)."""

    def __init__(self, samples, amp):
        self.s = (np.asarray(samples, float) - samples[0]) / amp
        self.K = len(self.s)

    def __call__(self, x):
        u = (float(x) % (2.0 * math.pi)) / (2.0 * math.pi) * self.K
        i = int(math.floor(u)) % self.K
        w = u - math.floor(u)
        return float(self.s[i] * (1.0 - w) + self.s[(i + 1) % self.K] * w)


def oscillation(samples, period, tol):
    """(amp, period, spacing, phase) of one prescribed scalar history for a
    Ptera movement; a constant history gives no motion."""
    samples = np.asarray(samples, float)
    amp = 0.5 * float(samples.max() - samples.min())
    if amp <= tol or period <= 0.0:
        return 0.0, 0.0, "sine", 0.0
    return amp, period, PeriodicSignal(samples, amp), 0.0


def make_airfoil(case):
    """Thin cambered section: parabolic mean line of maximum camber h/c (the
    camber shift delta = 2 h/c of our model), symmetric thickness t/c of a
    NACA 00xx form (the vortex lattice uses the mean line only)."""
    a = case["airfoil"]
    m = float(a.get("camber_hc", 0.0))
    t = float(a.get("thickness", 0.04))
    if abs(m) < 1e-9:
        return ps.Airfoil(name=f"naca00{int(round(t * 100)):02d}", outline_A_Lp=None,
                          resample=True, n_points_per_side=200)
    beta = np.linspace(0.0, math.pi, 121)
    x = 0.5 * (1.0 - np.cos(beta))
    yc = 4.0 * m * x * (1.0 - x)
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3
                    - 0.1015 * x ** 4)
    upper = np.column_stack((x, yc + yt))[::-1]
    lower = np.column_stack((x, yc - yt))[1:]
    outline = np.vstack((upper, lower))
    return ps.Airfoil(name="ornizoo_parabolic", outline_A_Lp=outline, resample=True,
                      n_points_per_side=200)


def surfaces(case):
    """Station index ranges [start, end) of the separate lifting surfaces of
    the right wing (``geometry.surfaces``; default: one surface). Each
    surface is its own Ptera Wing (reflected to make the left one), e.g. arm
    and hand of a folding wing as two wings."""
    M = len(case["geometry"]["chord"])
    return [tuple(s) for s in case["geometry"].get("surfaces", [[0, M]])]


def sub_case(case, start, end):
    """The case restricted to stations [start, end): geometry and mesh."""
    g = dict(case["geometry"])
    for key in ("r", "chord"):
        g[key] = g[key][start:end]
    for key in ("le", "chord_dir", "normal"):
        g[key] = [row[start:end] for row in g[key]]
    g.pop("surfaces", None)
    mesh = dict(case["mesh"])
    mesh["spanwise_per_segment"] = mesh["spanwise_per_segment"][start:end - 1]
    return dict(case, geometry=g, mesh=mesh)


def build_airplane(case, params, k=0):
    """Airplane at phase sample k (the base geometry for a movement); one
    Ptera Wing per surface (``params`` is then a list, one per surface)."""
    if "surfaces" in case["geometry"]:
        wings = []
        for (a, b), p in zip(surfaces(case), params):
            sub = sub_case(case, a, b)
            sub["wing_name"] = f"surface{len(wings)}"
            wings.append(build_wing(sub, p, k))
        return ps.Airplane(wings=wings, name=case.get("name", "case"), Cg_GP1_CgP1=(0.0, 0.0, 0.0),
                           weight=0.0, s_ref=float(case["s_ref"]), c_ref=float(case["c_ref"]),
                           b_ref=float(case["b_ref"]))
    return ps.Airplane(wings=[build_wing(case, params, k)], name=case.get("name", "case"),
                       Cg_GP1_CgP1=(0.0, 0.0, 0.0), weight=0.0, s_ref=float(case["s_ref"]),
                       c_ref=float(case["c_ref"]), b_ref=float(case["b_ref"]))


def build_wing(case, params, k=0):
    """One (symmetric) Ptera Wing of the case's stations at phase sample k."""
    g = case["geometry"]
    mesh = case["mesh"]
    chords = np.array(g["chord"], float)
    M = len(chords)
    per_seg = mesh["spanwise_per_segment"]
    airfoil = make_airfoil(case)
    sections = []
    for j in range(M):
        tip = j == M - 1
        sections.append(ps.WingCrossSection(
            airfoil=airfoil,
            num_spanwise_panels=None if tip else int(per_seg[j]),
            chord=float(chords[j]),
            Lp_Wcsp_Lpp=tuple(params["lp"][k, j]) if j else (0.0, 0.0, 0.0),
            angles_Wcsp_to_Wcs_ixyz=tuple(params["angles"][k, j]) if j else (0.0, 0.0, 0.0),
            control_surface_symmetry_type="symmetric",
            spanwise_spacing=None if tip else mesh.get("spanwise_spacing", "uniform"),
        ))
    wing = ps.Wing(
        wing_cross_sections=sections,
        name=case.get("wing_name", "wing"),
        Ler_Gs_Cgs=tuple(params["ler"][k]),
        angles_Gs_to_Wn_ixyz=tuple(params["wing_angles"][k]),
        symmetric=True,
        mirror_only=False,
        symmetryNormal_G=(0.0, 1.0, 0.0),
        symmetryPoint_G_Cg=(0.0, 0.0, 0.0),
        num_chordwise_panels=int(mesh["chordwise"]),
        chordwise_spacing=mesh.get("chordwise_spacing", "uniform"),
    )
    return wing


def wing_movement(wing, params, period, tol_len, tol_ang):
    """WingMovement of one (possibly reflected) Wing reproducing the sampled
    histories; reflected Wings take the same numbers (Ptera interprets them
    in the reflected geometry axes, which mirrors the motion)."""
    xs_moves = []
    M = len(wing.wing_cross_sections)
    for j, xs in enumerate(wing.wing_cross_sections):
        kw = {"base_wing_cross_section": xs}
        if j:
            lp = [oscillation(params["lp"][:, j, d], period, tol_len) for d in range(3)]
            an = [oscillation(params["angles"][:, j, d], period, tol_ang) for d in range(3)]
        else:
            lp = an = [(0.0, 0.0, "sine", 0.0)] * 3
        kw.update(ampLp_Wcsp_Lpp=[o[0] for o in lp], periodLp_Wcsp_Lpp=[o[1] for o in lp],
                  spacingLp_Wcsp_Lpp=[o[2] for o in lp], phaseLp_Wcsp_Lpp=[o[3] for o in lp],
                  ampAngles_Wcsp_to_Wcs_ixyz=[o[0] for o in an],
                  periodAngles_Wcsp_to_Wcs_ixyz=[o[1] for o in an],
                  spacingAngles_Wcsp_to_Wcs_ixyz=[o[2] for o in an],
                  phaseAngles_Wcsp_to_Wcs_ixyz=[o[3] for o in an])
        xs_moves.append(ps.WingCrossSectionMovement(**kw))
    assert len(xs_moves) == M
    le = [oscillation(params["ler"][:, d], period, tol_len) for d in range(3)]
    an = [oscillation(params["wing_angles"][:, d], period, tol_ang) for d in range(3)]
    return ps.WingMovement(
        base_wing=wing, wing_cross_section_movements=xs_moves,
        ampLer_Gs_Cgs=[o[0] for o in le], periodLer_Gs_Cgs=[o[1] for o in le],
        spacingLer_Gs_Cgs=[o[2] for o in le], phaseLer_Gs_Cgs=[o[3] for o in le],
        ampAngles_Gs_to_Wn_ixyz=[o[0] for o in an], periodAngles_Gs_to_Wn_ixyz=[o[1] for o in an],
        spacingAngles_Gs_to_Wn_ixyz=[o[2] for o in an], phaseAngles_Gs_to_Wn_ixyz=[o[3] for o in an])


def panel_list(airplane):
    """(wing index, panel) for every panel of the airplane, in solver order.
    Uses the Wing's private ``_panels`` array (read only): Ptera has no
    public accessor for a Wing's panels."""
    out = []
    for w, wing in enumerate(airplane.wings):
        for p in np.ravel(wing._panels):
            out.append((w, p))
    return out


def geometry_check(case, airplane, k):
    """Largest distance (m) between the case's leading and trailing points
    of the right wing and the corresponding Ptera panel corners at phase
    sample k (body frame). Spanwise stations sit on panel edges."""
    g = case["geometry"]
    le = np.array(g["le"])[k]
    cd = np.array(g["chord_dir"])[k]
    ch = np.array(g["chord"])
    te = le - ch[:, None] * cd
    wing = airplane.wings[0]
    panels = wing._panels                     # (chordwise, spanwise)
    nc, ns = panels.shape
    # leading edge corners along the span: front-left of each column, plus the
    # front-right of the last column (Ptera: "left" is the inboard side here)
    lead = [panels[0, i].Flpp_GP1_CgP1 for i in range(ns)] + [panels[0, ns - 1].Frpp_GP1_CgP1]
    trail = [panels[nc - 1, i].Blpp_GP1_CgP1 for i in range(ns)] + [panels[nc - 1, ns - 1].Brpp_GP1_CgP1]
    lead, trail = to_g(np.array(lead)), to_g(np.array(trail))
    idx = np.concatenate(([0], np.cumsum(case["mesh"]["spanwise_per_segment"])))
    err_le = np.abs(lead[idx] - le).max()
    err_te = np.abs(trail[idx] - te).max()
    return float(max(err_le, err_te)), lead.tolist(), trail.tolist()


def strip_loads(airplane, n_span):
    """Spanwise load per strip of the right wing: (force sums (S, 3) body
    frame, strip mid positions (S, 3) body frame)."""
    panels = airplane.wings[0]._panels
    nc, ns = panels.shape
    f = np.zeros((ns, 3))
    pos = np.zeros((ns, 3))
    for i in range(ns):
        for c in range(nc):
            p = panels[c, i]
            f[i] += p.forces_GP1
        p0 = panels[0, i]
        pos[i] = 0.5 * (p0.Flbvp_GP1_CgP1 + p0.Frbvp_GP1_CgP1)
    return to_g(f), to_g(pos)


def body_loads(airplane):
    F = to_g(airplane.forces_G)
    M = to_g(airplane.moments_G_Cg)
    return F, M


def carry_mask(case, airplane):
    """Boolean mask over panel_list(airplane): True for the panels of the
    body carry-through (inboard of the wing roots) when the case has one."""
    pl = panel_list(airplane)
    if not case["geometry"].get("body_carry"):
        return np.zeros(len(pl), bool)
    y_root = abs(float(case["geometry"]["le"][0][1][1]))
    y = np.array([0.25 * (p.Flpp_GP1_CgP1 + p.Frpp_GP1_CgP1 + p.Blpp_GP1_CgP1
                          + p.Brpp_GP1_CgP1)[1] for _, p in pl])
    return np.abs(y) < y_root - 1e-9


def wing_share(case, airplane, F, M):
    """Force and moment (body frame) of the wings without the body
    carry-through panels: the carry-through panels' loads (applied at their
    bound-vortex centre) are subtracted."""
    mask = carry_mask(case, airplane)
    if not mask.any():
        return F, M
    pl = panel_list(airplane)
    f = to_g(np.array([pl[i][1].forces_GP1 for i in np.flatnonzero(mask)]))
    r = to_g(np.array([0.5 * (pl[i][1].Flbvp_GP1_CgP1 + pl[i][1].Frbvp_GP1_CgP1)
                       for i in np.flatnonzero(mask)]))
    return F - f.sum(0), M - np.cross(r, f).sum(0)


def run_steady(case):
    params = case_parameters(case)
    op = case["operating"]
    out = {"alpha_deg": [], "force": [], "moment": [], "strip_force": [], "strip_pos": [],
           "force_wings": [], "moment_wings": []}
    check = None
    for a in op["alphas_deg"]:
        airplane = build_airplane(case, params, 0)
        point = ps.OperatingPoint(rho=float(op["rho"]), vCg__E=float(op["speed"]), alpha=float(a),
                                  beta=0.0, externalFX_W=0.0, nu=float(op.get("nu", 1.5e-5)))
        problem = ps.SteadyProblem(airplanes=[airplane], operating_point=point)
        solver = ps.SteadyRingVortexLatticeMethodSolver(steady_problem=problem)
        solver.run()
        ap = solver.airplanes[0]
        if check is None:
            first = sub_case(case, *surfaces(case)[0]) if "surfaces" in case["geometry"] else case
            check = geometry_check(first, ap, 0)[0]
        F, M = body_loads(ap)
        sf, sp = strip_loads(ap, None)
        out["alpha_deg"].append(float(a))
        out["force"].append(F.tolist())
        out["moment"].append(M.tolist())
        Fw, Mw = wing_share(case, ap, F, M)
        out["force_wings"].append(Fw.tolist())
        out["moment_wings"].append(Mw.tolist())
        out["strip_force"].append(sf.tolist())
        out["strip_pos"].append(sp.tolist())
    out["geometry_check_m"] = check
    return out


def case_parameters(case):
    """ptera_parameters of the case, or a list of them, one per surface."""
    if "surfaces" in case["geometry"]:
        return [ptera_parameters(sub_case(case, a, b)) for a, b in surfaces(case)]
    return ptera_parameters(case)


def run_unsteady(case):
    params = case_parameters(case)
    op = case["operating"]
    run = case["run"]
    freq = float(case["freq"])
    period = 1.0 / freq
    spc = int(run["steps_per_cycle"])
    cycles = int(run["cycles"])
    dt = period / spc
    airplane = build_airplane(case, params, 0)
    tol_len = 1e-9 * float(case["b_ref"])
    tol_ang = 1e-7
    if isinstance(params, list):
        # Ptera lists each symmetric Wing followed by its reflection.
        moves = [wing_movement(w, params[i // 2], period, tol_len, tol_ang)
                 for i, w in enumerate(airplane.wings)]
    else:
        moves = [wing_movement(w, params, period, tol_len, tol_ang) for w in airplane.wings]
    apm = ps.AirplaneMovement(base_airplane=airplane, wing_movements=moves)
    point = ps.OperatingPoint(rho=float(op["rho"]), vCg__E=float(op["speed"]),
                              alpha=float(op["alpha_deg"]), beta=0.0, externalFX_W=0.0,
                              nu=float(op.get("nu", 1.5e-5)))
    opm = ps.OperatingPointMovement(base_operating_point=point)
    kw = {}
    if run.get("max_wake_cycles"):
        kw["max_wake_cycles"] = int(run["max_wake_cycles"])
    movement = ps.Movement(airplane_movements=[apm], operating_point_movement=opm,
                           delta_time=dt, num_steps=cycles * spc, **kw)
    problem = ps.UnsteadyProblem(movement=movement)
    solver = ps.UnsteadyRingVortexLatticeMethodSolver(unsteady_problem=problem)
    t0 = time.time()
    solver.run(prescribed_wake=bool(run.get("prescribed_wake", True)),
               calculate_streamlines=False, show_progress=False,
               force_method=run.get("force_method", "joukowski"))
    t_solve = time.time() - t0
    n = cycles * spc
    sp = problem.steady_problems
    F = np.zeros((n, 3))
    Mo = np.zeros((n, 3))
    Fw = np.zeros((n, 3))
    Mw = np.zeros((n, 3))
    pts_bv, pts_c, forces = [], [], []
    for k in range(n):
        ap = sp[k].airplanes[0]
        f, m = body_loads(ap)
        F[k], Mo[k] = f, m
        Fw[k], Mw[k] = wing_share(case, ap, f, m)
        pl = panel_list(ap)
        forces.append(to_g(np.array([p.forces_GP1 for _, p in pl])))
        pts_bv.append(to_g(np.array([0.5 * (p.Flbvp_GP1_CgP1 + p.Frbvp_GP1_CgP1) for _, p in pl])))
        pts_c.append(to_g(np.array([0.25 * (p.Flpp_GP1_CgP1 + p.Frpp_GP1_CgP1 + p.Blpp_GP1_CgP1
                                             + p.Brpp_GP1_CgP1) for _, p in pl])))
    forces = np.array(forces)
    mask = carry_mask(case, sp[0].airplanes[0])
    power = {}
    for name, pts in (("bound_vortex", np.array(pts_bv)), ("centroid", np.array(pts_c))):
        vel = np.zeros_like(pts)
        vel[1:-1] = (pts[2:] - pts[:-2]) / (2 * dt)
        vel[0] = (pts[1] - pts[0]) / dt
        vel[-1] = (pts[-1] - pts[-2]) / dt
        work = -(forces * vel).sum(-1)                         # (n, panels) power into the air
        power[name] = work.sum(-1).tolist()
        power[name + "_wings"] = work[:, ~mask].sum(-1).tolist()
        if name == "bound_vortex":
            wings = np.array([w for w, _ in panel_list(sp[0].airplanes[0])])
            power["per_wing_bound_vortex"] = [work[:, wings == w].sum(-1).tolist()
                                              for w in np.unique(wings)]
    # spanwise loading at every step of the last cycle (right wing)
    strips = []
    for k in range(n - spc, n):
        sf, spos = strip_loads(sp[k].airplanes[0], None)
        strips.append({"force": sf.tolist(), "pos": spos.tolist()})
    first = sub_case(case, *surfaces(case)[0]) if "surfaces" in case["geometry"] else case
    checks = [geometry_check(first, sp[k].airplanes[0], k % spc)[0]
              for k in range(0, n, max(1, spc // 8))] if len(case["geometry"]["le"]) == spc else []
    return {"time": (np.arange(n) * dt).tolist(), "dt": dt, "steps_per_cycle": spc,
            "cycles": cycles, "force": F.tolist(), "moment": Mo.tolist(), "power": power,
            "force_wings": Fw.tolist(), "moment_wings": Mw.tolist(),
            "n_carry_panels": int(mask.sum()),
            "strips_last_cycle": strips, "geometry_check_m": max(checks) if checks else None,
            "n_panels": int(solver.num_panels), "solve_seconds": t_solve}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as fh:
        case = json.load(fh)
    t0 = time.time()
    if case["mode"] == "steady":
        res = run_steady(case)
    else:
        res = run_unsteady(case)
    res["wall_seconds"] = time.time() - t0
    res["ptera_version"] = getattr(ps, "__version__", "unknown")
    res["case_name"] = case.get("name")
    with open(dst, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
