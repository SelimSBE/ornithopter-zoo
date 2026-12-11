"""Write hardware/crow/BOM.csv and the tables of BOM.md from the mass budget.

    python -m hardware.crow.calc.bom

Prices are ROUGH BANDS (EUR, 2025-2026 hobby retail, estimate) per line,
not quotes; no shop or part number is implied.
"""

from __future__ import annotations

import csv
import re

from ..cad import params as P
from . import massbudget

# price band (low, high) EUR per LINE for items whose band is not in massbudget
PRICE_BY_KEY = [
    (f"CF tube {P.ARM_SPAR[0]:g}x{P.ARM_SPAR[1]:g}", (6, 14),
     f"buy 1 x 0.5 m of {P.ARM_SPAR[0]:g} x {P.ARM_SPAR[1]:g} mm carbon tube (arm spars)"),
    ("CF tube arm-spar plug", (3, 8), f"buy 0.5 m of {P.ARM_SPAR_PLUG[0]:g} x {P.ARM_SPAR_PLUG[1]:g} mm carbon tube "
     "(arm-spar plugs; the same tube is the keel)"),
    (f"CF tube {P.HAND_SPAR[0]:g}x{P.HAND_SPAR[1]:g}", (4, 10),
     f"buy 1 x 1 m of {P.HAND_SPAR[0]:g} x {P.HAND_SPAR[1]:g} mm carbon tube"),
    ("PET film blade", (3, 8), "1-2 A4 sheets of 25 um clear PET (polyester) film"),
    ("CF tube spar plug", (3, 8), "8 x 6 mm carbon tube (arm-end plugs, from the arm-spar plug tube) and 0.5 m of "
     "4 x 2 mm carbon tube (hand-spar end plugs)"),
    ("CF rod quill", (4, 10), "1.5 mm and 2.5 mm carbon rod, 1 m each (2.5 mm: socketed quills of blades 6-8)"),
    ("PET film covert", (0, 0), "from the blade film sheets"),
    ("music-wire twist spring", (3, 6), "music (spring-steel) wire 0.8 / 0.9 / 1.0 / 1.1 mm, wind on a mandrel"),
    (f"{P.SPAR_BRG} bearings", (3, 8), "%g x %g x %g mm, 4 pcs" % P.BRG_DIMS[P.SPAR_BRG][:3]),
    ("incidence servo", (10, 24), "9 g class digital metal-gear servo, >= 2 kg cm at 6 V, >= 0.10 s/60 deg"),
    ("incidence link", (1, 3), "1 mm steel wire Z-bend or ball links"),
    (f"{P.YOKE_BRG} yoke", (3, 8), "%g x %g x %g mm, flange %g x %g, 4 pcs" % P.BRG_DIMS[P.YOKE_BRG]),
]


PRINTED_LOC = {
    "gearbox_rear_plate": "gearbox", "gearbox_front_plate": "gearbox", "gear_stage1": "gearbox",
    "gear_output": "gearbox (L + R cranks)", "conrod": "gearbox -> yokes", "yoke": "shoulders (L + R)",
    "spar_horn": "shoulders (L + R)", "shoulder_front_frame": "shoulders (front bearings)",
    "cartridge_cap": "flap-spring cartridge eye ends (shoulders)",
    "stub_boss_rear": "gearbox front plate (rear hinge stubs)", "stub_boss_front": "shoulder front frame (front stubs)",
    "spar_splice": "spar bend (L + R, fixed)", "spar_end_fitting": "spar ends (L + R, quills of blades 6-8)",
    "blade_clip_arm": "arm spars", "blade_clip_hand": "hand spars (blade 5)", "le_panel_arm": "arm spars",
    "le_panel_hand": "hand spars",
    "avionics_deck": "fuselage (keel)", "tail_node": "tail (keel end)", "tail_carriage": "tail",
    "tail_fan_slider": "tail", "tail_blade_root": "tail fan pivot", "fin_root": "tail (fin)",
    "shell_nose": "fuselage shell", "shell_mid_upper": "fuselage shell (canopy)",
    "shell_mid_lower": "fuselage shell (belly)", "shell_tail_upper": "fuselage shell (tail)",
    "shell_tail_lower": "fuselage shell (battery hatch)",
}


def _merge(items):
    """Merge the per-blade lines into one line per kind."""
    out = {}
    for it in items:
        name = re.sub(r" \d+$", "", it["name"])
        if name in out:
            o = out[name]
            o["mass"] += it["unit_g"] * it["qty"]
            o["qty"] += it["qty"]
        else:
            out[name] = dict(it, name=name, mass=it["unit_g"] * it["qty"])
    for o in out.values():
        o["unit_g"] = o["mass"] / o["qty"]
    return list(out.values())


def rows():
    rows = []
    bought = _merge(massbudget.bought_items())
    for it in bought:
        price, note = it.get("price_eur", (0, 0)), ""
        for key, band, n in PRICE_BY_KEY:
            if it["name"].startswith(key):
                price, note = band, n
        if it["group"] == "wing" and price == (0, 0):
            price = (0, 0)
        loc = {"drivetrain": "gearbox", "wing": "wings (L + R)", "tail": "tail",
               "electronics": "fuselage / deck", "actuators": "tail carriage / node", "structure": "fuselage"}[it["group"]]
        if it["name"].startswith("Glide-lock"):
            loc = "gearbox (front plate)"
        elif it["name"].startswith("Hall"):
            loc = "gearbox (front plate, facing the left output gear)"
        elif it["name"].startswith("Elevator servo"):
            loc = "tail node (fixed to the keel)"
        elif it["name"].startswith(("Rudder servo", "Tail-fan servo")):
            loc = "tail carriage (pitches with the tail)"
        rows.append({"type": "bought", "item": it["name"], "spec": note or it["spec"], "qty": it["qty"],
                     "unit_mass_g": round(it["unit_g"], 2), "line_mass_g": round(it["unit_g"] * it["qty"], 2),
                     "location": loc, "mass_basis": it["mass_basis"],
                     "price_band_eur_estimate": f"{price[0]}-{price[1]}" if price != (0, 0) else "from stock above"})
    for it in massbudget.printed_items():
        rows.append({"type": "printed", "item": it["name"], "spec": it["spec"], "qty": it["qty"],
                     "unit_mass_g": round(it["unit_g"], 2), "line_mass_g": round(it["unit_g"] * it["qty"], 2),
                     "location": PRINTED_LOC.get(it["name"], "-"), "mass_basis": it["mass_basis"],
                     "price_band_eur_estimate": _made_price(it)})
    rows.append({"type": "consumable", "item": "Filament", "spec": "PETG ~0.15 kg, PA-CF ~0.2 kg, LW-PLA ~0.1 kg", "qty": 1, "unit_mass_g": 0, "line_mass_g": 0,
                 "location": "-", "mass_basis": "-", "price_band_eur_estimate": "10-30"})
    return rows


def _made_price(it):
    from ..cad.build_mass import part_meta
    made = part_meta(it["name"]).get("made", "print")
    if made == "cut":
        return "5-15"              # sheet + routing (or by hand from the 1:1 template), estimate
    if made == "machined":
        return "10-30"             # small turned/milled aluminium part, estimate
    return "filament"


def write_markdown(rs, mass, lo, hi):
    mb = massbudget.budget()
    g = ", ".join(f"{k} {v:.1f}" for k, v in sorted(mb["groups_g"].items(), key=lambda t: -t[1]))
    txt = f"""# Crow hardware: bill of materials

> **Never built or flown.** Masses marked *typical (estimate)* are typical
> values for the generic part class, not weighed parts; *computed* masses
> come from the stated dimensions and material density; *catalogue (NSK)*
> bearing masses are from the NSK pages cited in STRUCTURAL.md; printed and
> cut/machined masses come from the CAD volume x density (x an FDM
> wall/infill model for printed parts, `cad/build_mass.py`). **Price bands
> are rough estimates** in EUR for hobby-retail single quantities in 2026,
> not quotes; no shop, brand or part number is implied. Machine-readable
> version: [BOM.csv](BOM.csv). This file and BOM.csv are written by
> `python -m hardware.crow.calc.bom`.

## Totals

| | value |
|---|---:|
| all-up mass (all lines) | {mb['total_g']:.0f} g |
| mass target / design budget limit | {mb['target_g']:.0f} g / {mb['cap_g']:.0f} g ({mb['margin_to_target_g']:+.1f} g to the target, {mb['margin_to_cap_g']:+.1f} g to the cap; DESIGN.md 9) |
| BOM lines | {len(rs)} |
| parts cost (estimate) | {lo}-{hi} EUR |

By group (g): {g}.
The full line-by-line budget with each item's position and the centre of
gravity is in `data/mass_budget.json` and DESIGN.md section 10.

Not included in the cost: a 2S LiPo charger, radio transmitter, tools
(BUILD.md 1), spare gears and blades.

Key bought mechanical parts (the redesign, STRUCTURAL.md):
* flap hinge: 4 x {P.YOKE_BRG}; output gear hubs: {sum(1 + P.OUT_BRG_FRONT_N[s] for s in "LR")} x {P.OUT_BRG}
  (2 in the left gear, 3 in the right: a front pair in its forward boss; no crank cheeks: overhung crank pins);
  conrod eyes: 4 x {P.ROD_BRG}; spar roots: 4 x {P.SPAR_BRG}; intermediate
  shaft: 2 x {P.INTER_BRG};
* output axles: {P.OUTPUT_AXLE_D:g} mm steel bored {P.OUTPUT_AXLE_ID:g} mm, {P.OUTPUT_AXLE_X[1] - P.OUTPUT_AXLE_X[0]:g} mm (left) and
  {P.OUTPUT_AXLE_X_R[1] - P.OUTPUT_AXLE_X_R[0]:g} mm (right), fixed in both gearbox plates;
* crank and lever pins: {P.LINK_PIN_D:g} mm hardened dowel; crank pins {P.CRANK_PIN_LEN["L"]:g} mm (left) and
  {P.CRANK_PIN_LEN["R"]:g} mm (right: the right conrod runs {P.CONROD_STAGGER:g} mm further forward);
* spars: {P.ARM_SPAR[0]:g} x {P.ARM_SPAR[1]:g} arm (with a {P.ARM_SPAR_PLUG[0]:g} x {P.ARM_SPAR_PLUG[1]:g} plug
  bonded inside the root), {P.HAND_SPAR[0]:g} x {P.HAND_SPAR[1]:g} hand;
* flap-spring cartridge (F1) and stage-1 slip clutch (F11): see the lines below.

## Bought parts

{markdown_table("bought")}

Notes
* The per-blade wing lines (film, quill, twist spring) are merged: 16 =
  8 blades x 2 wings. Blade outlines and spring sizes: DESIGN.md 6.3-6.4,
  cutting templates BUILD.md 5.
* *from stock above*: cut from material already listed.

## Printed, cut and machined parts

Print settings, orientation, supports, estimated print time and the STL
files: BUILD.md 2 and `print/`. *mirrored = yes*: one as is and one `_R`
(mirror) STL. Cut parts (CF plate, G10) are routed from the STL outline or
cut by hand from a 1:1 print of it; machined parts are small aluminium
6061-T6 turnings.

{markdown_table("printed")}

## Consumables

{markdown_table("consumable")}
"""
    (P.HW / "BOM.md").write_text(txt, encoding="utf-8")


def totals(rs):
    mass = sum(r["line_mass_g"] for r in rs)
    lo = hi = 0
    for r in rs:
        m = re.match(r"(\d+)-(\d+)", r["price_band_eur_estimate"])
        if m:
            lo += int(m.group(1))
            hi += int(m.group(2))
    return mass, lo, hi


def main():
    rs = rows()
    path = P.HW / "BOM.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
        w.writeheader()
        w.writerows(rs)
    mass, lo, hi = totals(rs)
    write_markdown(rs, mass, lo, hi)
    print(f"wrote {path} and BOM.md: {len(rs)} lines, {mass:.1f} g, {lo}-{hi} EUR (estimate)")
    return rs, mass, lo, hi


def markdown_table(kind):
    rs = [r for r in rows() if r["type"] == kind]
    lines = ["| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |",
             "|---|---|---:|---:|---:|---|---|---|"]
    for r in rs:
        lines.append(f"| {r['item']} | {r['spec']} | {r['qty']} | {r['unit_mass_g']:.2f} | {r['line_mass_g']:.1f} | "
                     f"{r['location']} | {r['mass_basis']} | {r['price_band_eur_estimate']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
