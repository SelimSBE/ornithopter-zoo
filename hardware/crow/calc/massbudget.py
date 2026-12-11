"""Mass budget, CG and wing inertia of the crow hardware.

Bought parts: the list below (generic specifications; unit masses are
TYPICAL values for the class, i.e. estimates, except the carbon tubes,
steel pins and films, which are computed from their dimensions and
density). Printed parts: hardware/crow/data/printed_parts.json written by
``python -m hardware.crow.cad.build`` (CAD volume x density x an FDM
wall/infill model; CG from the CAD solid).

    python -m hardware.crow.calc.massbudget      # prints the table, writes data/mass_budget.json

The same BOUGHT list feeds BOM.csv (hardware/crow/calc/bom.py).
"""

from __future__ import annotations

import json
import math

from ..cad import geom as G
from ..cad import params as P
from . import materials as MAT

RHO_CARBON = 1.55e-3     # g/mm^3 (pultruded / roll-wrapped CFRP)
RHO_STEEL = 7.85e-3
RHO_PET = 1.39e-3


def tube_g(od, idd, length):
    return RHO_CARBON * math.pi / 4 * (od ** 2 - idd ** 2) * length


def rod_g(d, length, rho=RHO_CARBON):
    return rho * math.pi / 4 * d * d * length


ARM_SPAR_LEN = P.WRIST_R + 9.0 - 2.0                    # yoke root (-9) to 2 mm short of the splice vertex
HAND_SPAR_LEN = (P.SPAR_END_R - P.WRIST_R - 3.0) / math.cos(math.radians(G.HAND_SWEEP_DEG))   # splice -> spar end (swept)
KEEL_LEN = G.KEEL_X[1] - G.KEEL_X[0]


def blade_film_area(b) -> float:
    """Film area (mm^2) of a wing blade: shoelace of its outline."""
    return G.polygon_area(G.blade_outline(b))


def _spring_table():
    from .structures import twist_springs      # numpy only, no CAD kernel
    return {r["blade"]: r for r in twist_springs()}


_SPRINGS = _spring_table()

WING_SPECS = {
    f"CF tube {P.ARM_SPAR[0]:g}x{P.ARM_SPAR[1]:g} arm spar": f"carbon tube {P.ARM_SPAR[0]:g} x {P.ARM_SPAR[1]:g} mm "
        f"(roll-wrapped or pultruded), {ARM_SPAR_LEN:.0f} mm, hinge -> splice",
    "CF tube arm-spar plug": f"carbon tube {P.ARM_SPAR_PLUG[0]:g} x {P.ARM_SPAR_PLUG[1]:g} mm, "
        f"{P.ARM_SPAR_PLUG[2] + 9.0:.0f} mm, bonded inside the arm spar root (epoxy)",
    f"CF tube {P.HAND_SPAR[0]:g}x{P.HAND_SPAR[1]:g} hand spar": f"carbon tube {P.HAND_SPAR[0]:g} x {P.HAND_SPAR[1]:g} mm, "
        f"{HAND_SPAR_LEN:.0f} mm, splice -> spar end at {100 * P.SPAR_END_FRAC:.0f} % (swept {G.HAND_SWEEP_DEG:.1f} deg)",
    "CF tube spar plug": "carbon tube 8 x 6 (arm) / 4 x 2 (hand) mm, bonded inside a spar end at a socket "
                         "(epoxy), params.SPAR_PLUGS",
    "PET film blade": f"{P.BLADE_FILM_UM:.0f} um clear polyester (PET) film, cut to the CAD blade outline (DESIGN.md 6.3)",
    "CF rod quill": "1.5 / 2.5 mm carbon rod (per blade, params.WING_FEATHERS), glued along the blade's quill line; "
                    "blades 6-8: 2.5 mm, bonded in the spar-end fitting",
    "PET film covert": f"{P.BLADE_FILM_UM:.0f} um PET film over the blade roots (DESIGN.md 6.3)",
    "music-wire twist spring": "music (spring steel) wire torsion spring, wire / coils per DESIGN.md 6.4",
    "MR128ZZ bearings": "ball bearings 8 x 12 x 3.5 mm, spar root in the yoke (pitch axis)",
    "incidence servo": f"12-14 g class digital metal-gear servo, >= {P.SERVO_RATED_KGCM:g} kg cm (wing pitch)",
    "incidence link": "1 mm steel wire link with a clevis, ~20 mm",
    "MR85ZZ yoke bearings": "ball bearings 5 x 8 x 2.5 mm on the flap hinge stubs",
}


def wing_spec(name):
    for k, v in WING_SPECS.items():
        if name.startswith(k):
            return v
    return ""


def _wing_items():
    """Per-wing bought items (left wing) with their CG (x, y, z)."""
    z = P.HINGE_Z
    items = []
    r_a = 0.5 * (-9.0 + P.WRIST_R - 2.0)
    items.append((f"CF tube {P.ARM_SPAR[0]:g}x{P.ARM_SPAR[1]:g} arm spar", tube_g(*P.ARM_SPAR, ARM_SPAR_LEN),
                   G.spar_point(r_a)))
    pl = P.ARM_SPAR_PLUG
    items.append(("CF tube arm-spar plug", tube_g(pl[0], pl[1], pl[2] + 9.0), G.spar_point(0.5 * (pl[2] - 9.0))))
    for key, (od_p, id_p, l_p, r_end) in P.SPAR_PLUGS.items():
        r_mid = r_end + (0.5 * l_p if key == "arm_end" else -0.5 * l_p)
        items.append((f"CF tube spar plug {key}", tube_g(od_p, id_p, l_p), G.spar_point(r_mid)))
    r_h = 0.5 * (P.WRIST_R + 3.0 + P.SPAR_END_R)
    items.append((f"CF tube {P.HAND_SPAR[0]:g}x{P.HAND_SPAR[1]:g} hand spar", tube_g(*P.HAND_SPAR, HAND_SPAR_LEN),
                   G.spar_point(r_h)))
    film_t = P.BLADE_FILM_UM / 1000.0
    cv = G.covert_outline()
    items.append(("PET film covert", RHO_PET * film_t * G.polygon_area(cv),
                  (sum(p[0] for p in cv) / len(cv), sum(p[1] for p in cv) / len(cv), z)))
    for b in G.blades():
        pts = G.blade_outline(b)
        a = blade_film_area(b)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        items.append((f"PET film blade {b['index']}", RHO_PET * film_t * a, (cx, cy, z)))
        items.append((f"CF rod quill {b['quill_d']:g} mm {b['index']}", rod_g(b["quill_d"], b["quill_len"]),
                      (b["quill_mid"][0], b["quill_mid"][1], z)))
        if b["socket"]:
            continue                               # socketed quill: no spring (the quill flexes)
        sp = _SPRINGS[b["index"]]
        wire_len = sp["coils"] * math.pi * sp["coil_mean_d_mm"] + 2 * 15.0       # coils + two 15 mm legs
        items.append((f"music-wire twist spring {b['index']}", rod_g(sp["wire_d_mm"], wire_len, RHO_STEEL),
                      G.spar_point(b["clip_r"])))
    items.append((f"{P.SPAR_BRG} bearings x2", 2 * MAT.BEARING_MASS_G[P.SPAR_BRG], G.spar_point(17.0)))
    items.append((f"incidence servo ({P.SERVO_RATED_KGCM:g} kg cm metal-gear class)", P.SERVO_G,
                  (60.0, P.HINGE_Y + 0.0, 8.0)))
    items.append(("incidence link + clevis", 0.5, (G.SPAR_ROOT_X, P.HINGE_Y + 14.0, z - 12.0)))
    items.append((f"{P.YOKE_BRG} yoke bearings x2", 2 * MAT.BEARING_MASS_G[P.YOKE_BRG], (66.0, P.HINGE_Y, z)))
    return items


def _shell_y(x, z):
    """|y| of the shell's outer surface at (x, z) (for the screw positions)."""
    zc, a, hu, hl, nu, nl = (float(v) for v in G.section_params(x))
    h, n = (hu, nu) if z >= zc else (hl, nl)
    return a * max(0.0, 1.0 - abs((z - zc) / h) ** n) ** (1.0 / n)


def bought_items():
    """Every bought item: dict(name, spec, qty, unit_g, pos(list of xyz per instance),
    group, price_eur (low, high) estimate, mass_basis)."""
    out = []

    def add(name, spec, unit_g, positions, group, price, basis="typical (estimate)"):
        out.append(dict(name=name, spec=spec, qty=len(positions), unit_g=round(unit_g, 2),
                        positions=positions, group=group, price_eur=price, mass_basis=basis))

    c = P.gear_centres()
    hz = P.HINGE_Z
    mx, my, mz = -6.0, *c["motor"]
    # --- drivetrain
    add("Brushless outrunner motor", f"2308 class, {P.MOTOR_KV:.0f} Kv, 3S, R ~{1000 * P.MOTOR_R_OHM:.0f} mOhm, "
        f"{P.MOTOR_SHAFT_D:g} mm shaft cut to length, 16/19 mm M3 mount (sized in calc/drivetrain_td.py; "
        "datasheet values in materials.SOURCES tmotor_at2308)", P.MOTOR_G, [(mx, my, mz)], "drivetrain", (25, 45),
        "datasheet")
    add("Motor pinion", f"steel spur pinion m{P.MOD1} {P.Z_MOTOR}T, bore to suit motor shaft",
        0.8, [(16.0, my, mz)], "drivetrain", (2, 6))
    add("Stage-2 pinion", f"steel spur pinion m{P.MOD2} {P.Z_PINION2}T, 5 mm bore, face {P.FACE2:.0f} mm, "
        "grub screw", 2.5, [(31.0, *c["inter"])], "drivetrain", (3, 8))
    gx = P.GEARBOX_X
    BM = MAT.BEARING_MASS_G
    Li = P.INTER_SHAFT_X[1] - P.INTER_SHAFT_X[0]
    add("Intermediate shaft", f"5 mm hardened steel (silver steel) rod, {Li:g} mm, two 0.5 mm flats (DD), "
        "one e-clip groove (front end flush with the stage-2 pinion)", rod_g(5.0, Li, RHO_STEEL), [(0.5 * sum(P.INTER_SHAFT_X), *c["inter"])],
        "drivetrain", (1, 3), "computed")
    add("Slip clutch stack (F11)", "2 fibre washers 5.2 x 28 x 0.5, 2 M5 steel washers filed to a DD bore, "
        "3-4 disc springs for 5 mm shaft (set on the bench), 2 e-clips for 5 mm shaft", 3.0,
        [(0.5 * sum(gx["stage1"]), *c["inter"])], "drivetrain", (3, 8))
    da, di = P.OUTPUT_AXLE_D, P.OUTPUT_AXLE_ID
    for nm, ax, k in (("left", P.OUTPUT_AXLE_X, "out_l"), ("right", P.OUTPUT_AXLE_X_R, "out_r")):
        La = ax[1] - ax[0]
        m_ax = rod_g(da, La, RHO_STEEL) - rod_g(di, La, RHO_STEEL)
        spec = (f"{da:g} mm hardened steel, bored {di:g} mm, {La:g} mm, through both plates, ending at the "
                "gear's (boss's) front face")
        if nm == "left":                     # solid over the flat, flat ground 1.4 mm from the axis
            fl, so = P.OUTPUT_AXLE_FLAT_L, P.OUTPUT_AXLE_SOLID_L
            R_, c_ = 0.5 * da, fl["c"]
            seg = R_ * R_ * math.acos(c_ / R_) - c_ * math.sqrt(R_ * R_ - c_ * c_)     # mm^2 ground off
            m_ax += rod_g(di, so[1] - so[0], RHO_STEEL) - seg * (fl["x"][1] - fl["x"][0]) * RHO_STEEL
            spec = (f"{da:g} mm hardened steel, {La:g} mm, bored {di:g} mm blind from both ends (solid over "
                    f"x {so[0]:g}-{so[1]:g}), one flat {c_:g} mm from the axis over x {fl['x'][0]:g}-{fl['x'][1]:g} "
                    "facing the intermediate shaft; through both plates, ending at the gear's front face")
        add(f"Output axle ({nm}, fixed)", spec, m_ax, [(0.5 * sum(ax), *c[k])], "drivetrain", (1, 3),
            "computed")
    Ls = P.HINGE_STUB_LEN
    xf = gx["front_plate"][0]
    add("Flap hinge stubs (rear)", f"5 mm hardened steel rod, {Ls[0]:g} mm", rod_g(5.0, Ls[0], RHO_STEEL),
        [(xf + 0.5 * Ls[0], P.HINGE_Y, hz), (xf + 0.5 * Ls[0], -P.HINGE_Y, hz)], "drivetrain", (1, 3), "computed")
    xfs = G.FRONT_STUB_BOSS_X[1] - 0.5 * Ls[1]
    add("Flap hinge stubs (front)", f"5 mm hardened steel rod, {Ls[1]:g} mm", rod_g(5.0, Ls[1], RHO_STEEL),
        [(xfs, P.HINGE_Y, hz), (xfs, -P.HINGE_Y, hz)], "drivetrain", (1, 3), "computed")
    add(f"Ball bearing {P.INTER_BRG}", "5 x 10 x 4 mm", BM.get(P.INTER_BRG, 1.3),
        [(0.5 * sum(gx["rear_plate"]), *c["inter"]), (0.5 * sum(gx["front_plate"]), *c["inter"])],
        "drivetrain", (1, 3))
    xs2 = gx["stage2"]
    pos = [(0.5 * (b0 + b1), *c["out_l"]) for b0, b1 in P.OUT_BRG_X["L"]]
    for b0, b1 in P.OUT_BRG_X["R"]:
        nb = int(round((b1 - b0) / P.BRG_DIMS[P.OUT_BRG][2]))
        pos += [(b0 + (i + 0.5) * (b1 - b0) / nb, *c["out_r"]) for i in range(nb)]
    add(f"Ball bearing {P.OUT_BRG} (output gear hubs)", "%g x %g x %g mm" % P.BRG_DIMS[P.OUT_BRG][:3],
        BM[P.OUT_BRG], pos, "drivetrain", (2, 5), "catalogue (NSK)")
    xr, xrr = 0.5 * sum(gx["conrod"]), 0.5 * sum(gx["conrod_r"])      # staggered conrods
    add(f"Flanged bearing {P.ROD_BRG} (conrod eyes)", "%g x %g x %g mm, flange %g x %g" % P.BRG_DIMS[P.ROD_BRG], BM[P.ROD_BRG],
        [(xr, 21.0, -15.0), (xr, 15.0, 16.0), (xrr, -21.0, -15.0), (xrr, -15.0, 16.0)],
        "drivetrain", (1, 3), "catalogue (NSK)")
    cl = P.CRANK_PIN_LEN
    xs0 = gx["stage2"][0]
    for nm, L_, pos in (("crank pins (overhung)", (cl["L"], cl["R"]),
                         [(xs0 + 0.5 * cl["L"], 21.0, -20.0), (xs0 + 0.5 * cl["R"], -21.0, -20.0)]),
                        ("lever pins", (P.LEVER_PIN_LEN, P.LEVER_PIN_LEN),
                         [(0.5 * (G.LEVER_X[0] + G.LEVER_FRONT_X[1]), 15.0, 16.0),
                          (0.5 * (G.LEVER_X[0] + G.LEVER_FRONT_X[1]) + P.CONROD_STAGGER, -15.0, 16.0)])):
        add(f"Steel pins {P.LINK_PIN_D:g} mm: {nm}", f"{P.LINK_PIN_D:g} mm hardened dowel, {L_[0]:g} mm (left) + "
            f"{L_[1]:g} mm (right)", 0.5 * (rod_g(P.LINK_PIN_D, L_[0], RHO_STEEL) + rod_g(P.LINK_PIN_D, L_[1], RHO_STEEL)),
            pos, "drivetrain", (1, 3), "computed")
    add("Steel pins 3 mm", "3 mm hardened dowel, 12 mm (spring-horn pins)",
        rod_g(3.0, 12.0, RHO_STEEL), [(0.5 * sum(P.FLAP_HORN_X), P.HINGE_Y, hz - P.FLAP_HORN_R),
                                      (0.5 * sum(P.FLAP_HORN_X), -P.HINGE_Y, hz - P.FLAP_HORN_R)],
        "drivetrain", (1, 3), "computed")
    from . import flapspring
    fd = flapspring.design()
    add("Flap-spring cartridge (F1): spring", f"music-wire compression spring d {P.FLAP_SPRING['wire_d']:g}, "
        f"D {P.FLAP_SPRING['coil_D']:g}, {P.FLAP_SPRING['n_total']:g} coils, ends closed and ground "
        f"(free length {fd['L_free_mm']:.0f} mm)", fd["spring_mass_g"],
        [(0.5 * sum(P.FLAP_HORN_X), 0.0, hz - P.FLAP_HORN_R)], "drivetrain", (3, 10), "computed")
    add("Flap-spring cartridge (F1): push-pull rods + washers", f"steel tube {P.FLAP_ROD_TUBE[0]:g} x "
        f"{P.FLAP_ROD_TUBE[1]:g} mm, {fd['tube_len_mm']:.0f} mm; {P.FLAP_ROD_WIRE_D:g} mm steel rod, "
        f"{fd['rod_len_mm']:.0f} mm, M2.5 end; 2 steel washers {P.FLAP_WASHER[0]:g} x {P.FLAP_WASHER[1]:g} mm; "
        "collar + cross pins", fd["tube_mass_g"] + fd["rod_mass_g"] + fd["washer_mass_g"] + 0.5,
        [(0.5 * sum(P.FLAP_HORN_X), 0.0, hz - P.FLAP_HORN_R)], "drivetrain", (4, 10), "computed")
    ly = 0.0
    add("Glide-lock pin", f"{P.LOCK_PIN_D:g} mm steel pin, 12 mm", rod_g(P.LOCK_PIN_D, 12.0, RHO_STEEL),
        [(gx["front_plate"][0], 30.0, -10.0)], "drivetrain", (1, 2), "computed")
    add("Hall-effect sensor + magnet", "digital Hall switch on a small board, 3 x 1 mm magnet in the "
        "left output gear (crank phase / glide park)", 1.0, [(30.0, 10.0, -40.0)], "electronics", (2, 5))
    add("Glide-lock servo", "2-3 g class sub-micro servo (locks the crank at the glide position)",
        2.5, [G.box_centre(G.GLIDE_SERVO_BOX)], "actuators", (5, 12))
    # --- structure
    add("Keel tube", f"carbon tube {G.KEEL_D[0]:.0f} x {G.KEEL_D[1]:.0f} mm, {KEEL_LEN:.0f} mm",
        tube_g(*G.KEEL_D, KEEL_LEN), [(0.5 * sum(G.KEEL_X), 0.0, G.KEEL_Z)], "structure", (4, 10),
        "computed")
    add("Screws, nuts, spacers", "M2 x 6-12 and M3 x 6-8 steel screws, M2 standoffs 9 mm", 7.0,
        [(15.0, 0.0, 5.0)], "structure", (3, 8))
    add("Adhesive, tape, zip ties", "CA, 5-min epoxy fillets, PET tape, 2 mm zip ties", 5.0,
        [(0.0, 0.0, 0.0)], "structure", (5, 10))
    # shell fasteners: an M2 x 6 nylon pan-head screw (shank 2 x 6 mm, head 3.8 x 1.3 mm) and an
    # M2 nylon hex nut (4 mm across flats, 1.6 mm) in PA66 (1.14 g/cm^3) at every geom.SHELL_SCREWS point
    v_screw = math.pi * 1.0 ** 2 * 6.0 + math.pi * 1.9 ** 2 * 1.3
    v_nut = (1.5 * math.sqrt(3.0) * (4.0 / math.sqrt(3.0)) ** 2 - math.pi * 1.0 ** 2) * 1.6
    pts = [(x, s * _shell_y(x, z), z) for pts_ in G.SHELL_SCREWS.values() for x, z in pts_ for s in (1, -1)]
    add("Shell screws", "M2 x 6 nylon screws + M2 nylon nuts (shell joints, DESIGN.md 8.1)",
        (v_screw + v_nut) * 1.14e-3, pts, "structure", (2, 4), "computed")
    # --- wings (both): one entry per wing item, mirrored
    for name, g, (x, y, z) in _wing_items():
        group = "wing"
        add(name, wing_spec(name), g, [(x, y, z), (x, -y, z)], group, (0, 0), "computed" if
            any(k in name for k in ("CF", "PET", "music", "pin")) else "typical (estimate)")
    # --- tail
    tz = P.TAIL_PIVOT_Z
    fx = G.FAN_PIVOT_X
    tb = G.tail_blades(1.0)
    t_area = sum(G.polygon_area(b["outline"]) for b in tb) / len(tb)
    add("Tail blades: PET film", f"{P.BLADE_FILM_UM:.0f} um PET, {G.TAIL_BLADE_W:.0f} x {G.TAIL_LEN:.0f} mm "
        "(outer pair 12 % shorter)", RHO_PET * P.BLADE_FILM_UM / 1000 * t_area,
        [(fx - 0.5 * b["length"], 0.0, tz + 4) for b in tb], "tail", (0, 0), "computed")
    add("Tail blades: CF quill", "1 mm carbon rod", rod_g(1.0, 0.93 * G.TAIL_LEN),
        [(fx - 0.5 * b["length"], 0.0, tz + 4) for b in tb], "tail", (0, 0), "computed")
    fin_area = 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1]) * P.FIN_HEIGHT
    fin_cx = 0.5 * (G.FIN_ROOT[0] + G.FIN_TIP[0]) - 0.5 * 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1])
    add("Fin film", f"{P.BLADE_FILM_UM:.0f} um PET over a 1.5 mm carbon frame",
        RHO_PET * P.BLADE_FILM_UM / 1000 * fin_area + rod_g(1.5, 500.0),
        [(fin_cx, 0.0, -6.0 - 0.45 * P.FIN_HEIGHT)], "tail", (0, 0), "computed")
    add("Tail pins", "3 mm steel: pitch hinge 30 mm, fan pivot 20 mm", rod_g(3.0, 50.0, RHO_STEEL),
        [(P.TAIL_PIVOT_X - 10, 0.0, tz)], "tail", (1, 3), "computed")
    add("Elevator servo", f"12-14 g class digital metal-gear servo (>= {P.SERVO_RATED_KGCM:g} kg cm): it "
        "pitches the whole tail", P.SERVO_G,
        [(P.TAIL_PIVOT_X + 29.0, 10.0, tz + 10.0)], "actuators", (6, 15))
    add("Rudder servo", "5 g class digital micro servo", 5.0, [(P.TAIL_PIVOT_X - 20, 0.0, tz - 14.0)],
        "actuators", (6, 15))
    add("Tail-fan servo", "2.5-4 g class sub-micro servo", 3.0, [(P.TAIL_PIVOT_X + 16, 0.0, tz + 7.0)],
        "actuators", (5, 12))
    add("Pushrods and clevises", "0.8-1 mm steel wire / 1 mm carbon rod, Z-bends", 0.6,
        [(P.TAIL_PIVOT_X + 15, 5.0, tz + 12)] * 2 + [(P.TAIL_PIVOT_X - 15, 0.0, tz)], "tail", (2, 5))
    # --- electronics
    dz, FC_X = G.DECK_Z, G.FC_X
    add("Flight controller", "20 x 20 mm board, ArduPilot-capable F4/F7/H7 MCU, IMU + barometer, "
        ">= 6 PWM outputs, 2 UARTs, I2C", 6.0, [(FC_X, 0.0, dz + 4)], "electronics", (25, 60))
    add("Receiver", "2.4 GHz long-range protocol receiver (ExpressLRS-class), with telemetry", 2.0,
        [(-36.0, -12.0, dz + 3)], "electronics", (10, 20))
    add("ESC", f"single brushless ESC 30 A, 2-4S, motor-current limit settable (set {P.ESC_I_LIMIT_A:g} A), "
        "no BEC needed", 7.0,
        [(-90.0, 10.0, dz + 3)], "electronics", (8, 20))
    add("BEC", "5-6 V 3 A switching regulator for the servos", 3.0, [(-90.0, -10.0, dz + 3)],
        "electronics", (3, 8))
    add("GPS + compass", "M10-class GNSS module, ~15 x 15 mm, with magnetometer (under the "
        "canopy top, above the keel)", 5.0, [G.box_centre(G.GPS_BOX)], "electronics", (12, 25))
    add("Airspeed sensor", "digital differential-pressure sensor board (I2C), on the deck",
        3.0, [(-36.0, 12.0, dz + 3)], "electronics", (10, 30))
    add("Pitot-static probe", "2 mm pitot-static tube through the nose + 2 silicone tubes",
        1.5, [(150.0, 0.0, 18.0)], "electronics", (3, 10))
    bl, bw, bt = P.BATTERY_DIMS
    add("Battery", f"flat LiPo {P.BATTERY_CELLS}S {P.BATTERY_MAH:.0f} mAh 120C, XT30 lead, {bl:g} x {bw:g} x "
        f"{bt:g} mm (maker's mass +/- 5 g)", P.BATTERY_G,
        [(P.BATTERY_X, 0.0, P.BATTERY_Z)], "electronics", (8, 15), "maker's data")
    add("Wiring + connectors", "silicone wire 18-26 AWG, XT30 pair, servo leads", 8.0,
        [(-40.0, 0.0, 0.0)], "electronics", (3, 8))
    return out


def printed_items():
    path = P.HW / "data" / "printed_parts.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    out = []
    from ..cad.build_mass import mass_estimate, part_meta
    for name, r in data.items():
        meta = part_meta(name)
        r = dict(r, mass_g_each=round(mass_estimate(meta, r["volume_mm3"], r["area_mm2"])[0], 2),
                 qty=meta["qty"], material=meta["material"])
        if r.get("mass_g_right") is not None:
            # a right-hand part that is its own model (the staggered right yoke): the line
            # carries the mean of left and right (its CG offset, ~3 mm in x, is neglected)
            r["mass_g_each"] = round((r["mass_g_each"] * (r["qty"] - 1) + r["mass_g_right"]) / r["qty"], 2)
        x, y, z = r["cg_assembly_mm"]
        pos = [(x, y, z)]
        if r["qty"] > 1 and (r.get("mirrored") or meta.get("both_sides")):
            pos = [(x, y, z), (x, -y, z)] * (r["qty"] // 2)
        elif r["qty"] > 1:
            pos = [(x, y, z)] * r["qty"]
            if name.startswith("blade_clip"):
                pos = [(x, y, z)] * (r["qty"] // 2) + [(x, -y, z)] * (r["qty"] // 2)
        out.append(dict(name=name, spec=r["material"], qty=r["qty"], unit_g=r["mass_g_each"],
                        positions=pos, group="printed", mass_basis="CAD volume x density x FDM model"))
    return out


def wing_inertia_kg_m2() -> float:
    """One wing about its flap axis (x through the hinge): bought wing items
    + the printed / machined wing parts (yoke, panels, clips, splice, spar-end fitting, horn)."""
    hy, hz = P.HINGE_Y, P.HINGE_Z
    J = 0.0
    for name, g, (x, y, z) in _wing_items():
        if "servo" in name or "MR85" in name:
            continue                      # on the yoke near the axis: included with it below
        J += g * ((y - hy) ** 2 + (z - hz) ** 2)
    path = P.HW / "data" / "printed_parts.json"
    if path.exists():
        data = {it["name"]: dict(mass_g_each=it["unit_g"], cg_assembly_mm=list(it["positions"][0]))
                for it in printed_items()}
        per_wing = {"le_panel_arm": 1, "le_panel_hand": 1, "spar_splice": 1, "spar_end_fitting": 1,
                    "blade_clip_arm": 1, "blade_clip_hand": 1, "yoke": 1, "spar_horn": 1}
        for name, n in per_wing.items():
            if name not in data:
                continue
            r = data[name]
            x, y, z = r["cg_assembly_mm"]
            if name.startswith("blade_clip"):
                radii = [b["clip_r"] for b in G.blades() if b["hand"] == (name == "blade_clip_hand")
                         and not b["socket"]]
                J += sum(r["mass_g_each"] / len(radii) * rr ** 2 for rr in radii)   # one print set per wing
            else:
                J += n * r["mass_g_each"] * ((y - hy) ** 2 + (z - hz) ** 2)
    J += P.SERVO_G * 15.0 ** 2            # incidence servo ~15 mm off the axis
    return J * 1e-9                       # g mm^2 -> kg m^2


# Subsystem mass budget of the rigid-wing crow (DESIGN.md 9): every item of the model maps
# to one subsystem. The allocations are the design's targets per subsystem (they sum to the
# all-up target P.HW_MASS_TARGET_G); the design budget limit is P.HW_MASS_CAP_G (tests/test_hardware_crow.py).
SUBSYSTEMS = {
    "wings (both: spars, splices, spar-end fittings, blades, clips, panels, incidence servos)": dict(
        alloc_g=172.0, groups=("wing",),
        parts=("spar_splice", "spar_end_fitting", "blade_clip_arm", "blade_clip_hand", "le_panel_arm",
               "le_panel_hand", "spar_horn")),
    "flap drive (motor, gears, linkage, yokes, flap spring, hinge stubs, glide lock)": dict(
        alloc_g=365.0, groups=("drivetrain",), names=("Glide-lock servo",),
        parts=("gearbox_rear_plate", "gearbox_front_plate", "gear_stage1", "stub_boss_rear", "gear_output",
               "conrod", "yoke", "cartridge_cap", "shoulder_front_frame", "stub_boss_front")),
    "power (battery, ESC, BEC, wiring)": dict(
        alloc_g=75.0, names=("Battery", "ESC", "BEC", "Wiring + connectors")),
    "avionics (flight controller, radio, GPS, air data, crank sensor)": dict(
        alloc_g=19.0, names=("Flight controller", "Receiver", "GPS + compass", "Airspeed sensor", "Pitot-static probe",
                             "Hall-effect sensor + magnet")),
    "tail (carriage, blades, fin, tail servos)": dict(
        alloc_g=56.0, groups=("tail",), names=("Elevator servo", "Rudder servo", "Tail-fan servo"),
        parts=("tail_node", "tail_carriage", "tail_fan_slider", "tail_blade_root", "fin_root")),
    "body (shells, keel, avionics deck, fasteners, adhesive)": dict(
        alloc_g=53.0, groups=("structure",),
        parts=("avionics_deck", "shell_nose", "shell_mid_upper", "shell_mid_lower", "shell_tail_upper",
               "shell_tail_lower")),
}


def subsystem_of(it) -> str:
    for name, rule in SUBSYSTEMS.items():
        if it["name"] in rule.get("parts", ()) or it["name"] in rule.get("names", ()):
            return name
    for name, rule in SUBSYSTEMS.items():
        if it["group"] in rule.get("groups", ()):
            return name
    raise KeyError(f"mass item {it['name']!r} ({it['group']}) has no subsystem")


def subsystem_table(items) -> list[dict]:
    tot = {k: 0.0 for k in SUBSYSTEMS}
    for it in items:
        tot[subsystem_of(it)] += it["unit_g"] * len(it["positions"])
    return [dict(subsystem=k, allocation_g=v["alloc_g"], mass_g=round(tot[k], 1),
                 delta_g=round(tot[k] - v["alloc_g"], 1)) for k, v in SUBSYSTEMS.items()]


def budget(verbose=False) -> dict:
    items = bought_items() + printed_items()
    total = 0.0
    m = [0.0, 0.0, 0.0]
    groups = {}
    for it in items:
        for p in it["positions"]:
            total += it["unit_g"]
            for k in range(3):
                m[k] += it["unit_g"] * p[k]
        groups[it["group"]] = groups.get(it["group"], 0.0) + it["unit_g"] * it["qty"]
    cg = [v / total for v in m]
    lines_sum = sum(it["unit_g"] * it["qty"] for it in items)
    res = {
        "total_g": round(total, 1), "lines_sum_g": round(lines_sum, 1),
        "model_mass_g": P.MASS_TARGET_G,
        "target_g": P.HW_MASS_TARGET_G, "cap_g": P.HW_MASS_CAP_G,
        "margin_to_target_g": round(P.HW_MASS_TARGET_G - total, 1), "margin_to_cap_g": round(P.HW_MASS_CAP_G - total, 1),
        "subsystems": subsystem_table(items),
        "groups_g": {k: round(v, 1) for k, v in sorted(groups.items())},
        "cg_mm": [round(v, 1) for v in cg],
        "battery_x_for_cg0_mm": None,
        "wing_inertia_kg_m2": round(wing_inertia_kg_m2(), 6),
        "items": [{k: v for k, v in it.items() if k != "positions"} | {"line_g": round(it["unit_g"] * it["qty"], 2)}
                  for it in items],
    }
    batt = next(it for it in items if it["name"] == "Battery")
    res["battery_x_for_cg0_mm"] = round(P.BATTERY_X - m[0] / batt["unit_g"], 1)
    if verbose:
        for it in items:
            print(f"{it['group']:12s} {it['name'][:44]:44s} {it['qty']:3d} x {it['unit_g']:7.2f} = "
                  f"{it['unit_g'] * it['qty']:7.2f} g")
        print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
    return res


if __name__ == "__main__":
    r = budget(verbose=True)
    (P.HW / "data" / "mass_budget.json").write_text(json.dumps(r, indent=1))
