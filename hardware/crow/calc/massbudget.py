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

RHO_CARBON = 1.55e-3     # g/mm^3 (pultruded / roll-wrapped CFRP)
RHO_STEEL = 7.85e-3
RHO_PET = 1.39e-3


def tube_g(od, idd, length):
    return RHO_CARBON * math.pi / 4 * (od ** 2 - idd ** 2) * length


def rod_g(d, length, rho=RHO_CARBON):
    return rho * math.pi / 4 * d * d * length


ARM_SPAR_LEN = P.WRIST_R + 9.0 - 4.0                    # yoke root (-9) to the wrist socket end
HAND_SPAR_LEN = P.HAND_LEN - 2.0 + 14.0                 # into the hand socket
KEEL_LEN = G.KEEL_X[1] - G.KEEL_X[0]


def blade_film_area(b) -> float:
    """Film area (mm^2) of a wing blade: shoelace of its outline."""
    pts = G.blade_outline(b)
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1])))


def _spring_table():
    from .structures import twist_springs      # numpy only, no CAD kernel
    return {r["blade"]: r for r in twist_springs()}


_SPRINGS = _spring_table()

WING_SPECS = {
    "CF tube 8x6 arm spar": f"carbon tube 8 x 6 mm (roll-wrapped or pultruded), {ARM_SPAR_LEN:.0f} mm, hinge -> wrist",
    "CF tube 5x3 hand spar": f"carbon tube 5 x 3 mm, {HAND_SPAR_LEN:.0f} mm, wrist -> tip",
    "PET film blade": f"{P.BLADE_FILM_UM:.0f} um clear polyester (PET) film, cut to the CAD blade outline (DESIGN.md 6.3)",
    "CF rod 1 mm quill": "1 mm carbon rod, blade length, glued along the blade's front edge",
    "music-wire twist spring": "music (spring steel) wire torsion spring, wire / coils per DESIGN.md 6.4",
    "fold cable": "push-pull cable: 0.8 mm steel inner in a 2 mm PTFE/nylon housing, ~200 mm",
    "3 mm wrist pivot pin": "3 mm hardened steel pin, 16 mm",
    "MR128ZZ bearings": "ball bearings 8 x 12 x 3.5 mm, spar root in the yoke (pitch axis)",
    "incidence servo": "9 g class digital metal-gear servo, >= 2 kg cm (wing pitch)",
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
    r_a = 0.5 * (-9.0 + P.WRIST_R - 4.0)
    items.append(("CF tube 8x6 arm spar", tube_g(*P.ARM_SPAR, ARM_SPAR_LEN), G.spar_point(r_a)))
    r_h = 0.5 * (P.WRIST_R + P.SEMI_SPAN)
    items.append(("CF tube 5x3 hand spar", tube_g(*P.HAND_SPAR, HAND_SPAR_LEN), G.spar_point(r_h)))
    film_t = P.BLADE_FILM_UM / 1000.0
    for b in G.blades():
        pts = G.blade_outline(b)
        a = blade_film_area(b)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        items.append((f"PET film blade {b['index']}", RHO_PET * film_t * a, (cx, cy, z)))
        items.append((f"CF rod 1 mm quill {b['index']}", rod_g(1.0, b["length"]),
                      (b["root_x"] - 0.5 * b["length"], b["y"], z)))
        sp = _SPRINGS[b["index"]]
        wire_len = sp["coils"] * math.pi * sp["coil_mean_d_mm"] + 2 * 15.0       # coils + two 15 mm legs
        items.append((f"music-wire twist spring {b['index']}", rod_g(sp["wire_d_mm"], wire_len, RHO_STEEL),
                      G.spar_point(b["clip_r"])))
    items.append(("fold cable (inner + housing)", 2.0, G.spar_point(0.5 * P.WRIST_R)))
    items.append(("3 mm wrist pivot pin", rod_g(3.0, 16.0, RHO_STEEL), G.spar_point(P.WRIST_R)))
    items.append(("MR128ZZ bearings x2", 2 * 1.1, G.spar_point(10.0)))
    items.append(("incidence servo (9 g metal-gear class)", 10.0, (60.0, P.HINGE_Y + 0.0, 8.0)))
    items.append(("incidence link + clevis", 0.5, (G.SPAR_ROOT_X, P.HINGE_Y + 14.0, z - 12.0)))
    items.append(("MR85ZZ yoke bearings x2", 2 * 0.6, (66.0, P.HINGE_Y, z)))
    return items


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
    add("Brushless outrunner motor", f"22xx (2204-2206) class, ~{P.MOTOR_KV:.0f} Kv, 2S, 5 mm shaft "
        "cut to length, 16/19 mm M3 mount", 26.0, [(mx, my, mz)], "drivetrain", (12, 25))
    add("Motor pinion", f"steel spur pinion m{P.MOD1} {P.Z_MOTOR}T, bore to suit motor shaft",
        0.8, [(16.0, my, mz)], "drivetrain", (2, 6))
    add("Stage-2 pinion", f"steel spur pinion m{P.MOD2} {P.Z_PINION2}T, 5 mm bore, face {P.FACE2:.0f} mm, "
        "grub screw", 2.5, [(31.0, *c["inter"])], "drivetrain", (3, 8))
    add("Intermediate shaft", "5 mm hardened steel (silver steel) rod, 32 mm, one flat",
        rod_g(5.0, 32.0, RHO_STEEL), [(24.0, *c["inter"])], "drivetrain", (1, 3), "computed")
    add("Output axles", "5 mm hardened steel rod, 20 mm (pressed into the front plate)",
        rod_g(5.0, 20.0, RHO_STEEL), [(31.0, *c["out_l"]), (31.0, *c["out_r"])], "drivetrain", (1, 3),
        "computed")
    add("Flap hinge stubs", "5 mm hardened steel rod, 12 mm", rod_g(5.0, 12.0, RHO_STEEL),
        [(29.0, P.HINGE_Y, hz), (29.0, -P.HINGE_Y, hz), (99.0, P.HINGE_Y, hz), (99.0, -P.HINGE_Y, hz)],
        "drivetrain", (1, 3), "computed")
    add("Ball bearing MR105ZZ", "5 x 10 x 4 mm", 1.3, [(10.0, *c["inter"]), (22.0, *c["inter"])],
        "drivetrain", (1, 3))
    add("Ball bearing MR85ZZ (output gears)", "5 x 8 x 2.5 mm", 0.6,
        [(26.0, *c["out_l"]), (36.0, *c["out_l"]), (26.0, *c["out_r"]), (36.0, *c["out_r"])],
        "drivetrain", (1, 3))
    add("Ball bearing 683ZZ (conrod eyes)", "3 x 7 x 3 mm", 0.6,
        [(40.0, 21.0, -15.0), (40.0, 30.0, 10.0), (40.0, -21.0, -15.0), (40.0, -30.0, 10.0)],
        "drivetrain", (1, 3))
    add("Steel pins 3 mm", "3 mm hardened dowel / silver steel, 10 mm (crank, eccentric, lever pins)",
        rod_g(3.0, 10.0, RHO_STEEL), [(38.0, 21.0, -20.0), (38.0, -21.0, -20.0), (38.0, 21.0, -28.0),
                                      (38.0, -21.0, -28.0), (36.0, 26.0, 16.0), (36.0, -26.0, 16.0)],
        "drivetrain", (1, 3), "computed")
    add("Hall-effect sensor + magnet", "digital Hall switch on a small board, 3 x 1 mm magnet in the "
        "left output gear (crank phase / glide park)", 1.0, [(30.0, 10.0, -40.0)], "electronics", (2, 5))
    add("Glide-lock servo", "2-3 g class sub-micro servo (locks the crank at the glide position)",
        2.5, [(30.0, 0.0, -48.0)], "actuators", (5, 12))
    # --- structure
    add("Keel tube", f"carbon tube {G.KEEL_D[0]:.0f} x {G.KEEL_D[1]:.0f} mm, {KEEL_LEN:.0f} mm",
        tube_g(*G.KEEL_D, KEEL_LEN), [(0.5 * sum(G.KEEL_X), 0.0, G.KEEL_Z)], "structure", (4, 10),
        "computed")
    add("Screws, nuts, spacers", "M2 x 6-12 and M3 x 6-8 steel screws, M2 standoffs 9 mm", 7.0,
        [(15.0, 0.0, 5.0)], "structure", (3, 8))
    add("Adhesive, tape, zip ties", "CA, 5-min epoxy fillets, PET tape, 2 mm zip ties", 5.0,
        [(0.0, 0.0, 0.0)], "structure", (5, 10))
    add("Canopy magnets", "3 x 1.5 mm NdFeB discs", 0.1, [(30.0, 40.0, 8.0)] * 2 + [(-30.0, 40.0, 8.0)] * 2,
        "structure", (1, 3))
    # --- wings (both): one entry per wing item, mirrored
    for name, g, (x, y, z) in _wing_items():
        group = "wing"
        add(name, wing_spec(name), g, [(x, y, z), (x, -y, z)], group, (0, 0), "computed" if
            any(k in name for k in ("CF", "PET", "music", "pin")) else "typical (estimate)")
    # --- tail
    tz = P.TAIL_PIVOT_Z
    fx = G.FAN_PIVOT_X
    t_area = P.TAIL_LEN * P.TAIL_BLADE_W * 0.92
    add("Tail blades: PET film", f"{P.BLADE_FILM_UM:.0f} um PET, {P.TAIL_BLADE_W:.0f} x {P.TAIL_LEN:.0f} mm",
        RHO_PET * P.BLADE_FILM_UM / 1000 * t_area, [(fx - 0.5 * P.TAIL_LEN, 0.0, tz + 4)] * P.TAIL_FEATHERS,
        "tail", (0, 0), "computed")
    add("Tail blades: CF quill", "1 mm carbon rod", rod_g(1.0, P.TAIL_LEN),
        [(fx - 0.5 * P.TAIL_LEN, 0.0, tz + 4)] * P.TAIL_FEATHERS, "tail", (0, 0), "computed")
    fin_area = 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1]) * P.FIN_HEIGHT
    fin_cx = 0.5 * (G.FIN_ROOT[0] + G.FIN_TIP[0]) - 0.5 * 0.5 * (G.FIN_ROOT[1] + G.FIN_TIP[1])
    add("Fin film", f"{P.BLADE_FILM_UM:.0f} um PET over a 1.5 mm carbon frame",
        RHO_PET * P.BLADE_FILM_UM / 1000 * fin_area + rod_g(1.5, 500.0),
        [(fin_cx, 0.0, -6.0 - 0.45 * P.FIN_HEIGHT)], "tail", (0, 0), "computed")
    add("Tail pins", "3 mm steel: pitch hinge 30 mm, fan pivot 20 mm", rod_g(3.0, 50.0, RHO_STEEL),
        [(P.TAIL_PIVOT_X - 10, 0.0, tz)], "tail", (1, 3), "computed")
    add("Elevator servo", "9 g class digital metal-gear servo (>= 2 kg cm): it pitches the whole "
        "tail", 10.0,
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
    add("ESC", "single brushless ESC 20-30 A, 2S, current limit settable, no BEC needed", 6.0,
        [(-90.0, 10.0, dz + 3)], "electronics", (8, 20))
    add("BEC", "5-6 V 3 A switching regulator for the servos", 3.0, [(-90.0, -10.0, dz + 3)],
        "electronics", (3, 8))
    add("GPS + compass", "M10-class GNSS module, ~15 x 15 mm, with magnetometer (under the "
        "canopy top, aft)", 5.0, [(-60.0, 0.0, 36.0)], "electronics", (12, 25))
    add("Airspeed sensor", "digital differential-pressure sensor board (I2C), on the deck",
        3.0, [(-36.0, 12.0, dz + 3)], "electronics", (10, 30))
    add("Pitot-static probe", "2 mm pitot-static tube through the nose + 2 silicone tubes",
        1.5, [(150.0, 0.0, 18.0)], "electronics", (3, 10))
    add("Battery", f"LiPo 2S {P.BATTERY_MAH:.0f} mAh, >= 25C, XT30", P.BATTERY_G,
        [(P.BATTERY_X, 0.0, P.BATTERY_Z)], "electronics", (8, 15))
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
        x, y, z = r["cg_assembly_mm"]
        pos = [(x, y, z)]
        if r["qty"] > 1 and r.get("mirrored"):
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
    + the printed wing parts (yoke, panels, clips, wrist, horn)."""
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
        per_wing = {"le_panel_arm": 1, "le_panel_hand": 1, "wrist_arm": 1, "wrist_hand": 1,
                    "blade_clip_arm": 4, "blade_clip_hand": 4, "yoke": 1, "spar_horn": 1}
        for name, n in per_wing.items():
            if name not in data:
                continue
            r = data[name]
            x, y, z = r["cg_assembly_mm"]
            if name.startswith("blade_clip"):
                radii = [b["clip_r"] for b in G.blades() if b["hand"] == (name == "blade_clip_hand")]
                J += sum(r["mass_g_each"] * rr ** 2 for rr in radii)
            else:
                J += n * r["mass_g_each"] * ((y - hy) ** 2 + (z - hz) ** 2)
    J += 10.0 * 15.0 ** 2                 # incidence servo ~15 mm off the axis
    return J * 1e-9                       # g mm^2 -> kg m^2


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
        "target_g": P.MASS_TARGET_G, "margin_g": round(P.MASS_TARGET_G - total, 1),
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
