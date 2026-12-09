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
    ("CF tube 8x6", (6, 14), "buy 1 x 1 m of 8 x 6 mm carbon tube (arm spars + keel)"),
    ("CF tube 5x3", (4, 10), "buy 1 x 0.5-1 m of 5 x 3 mm carbon tube"),
    ("PET film blade", (3, 8), "1-2 A4 sheets of 25 um clear PET (polyester) film"),
    ("CF rod 1 mm", (2, 6), "1 mm carbon rod, 2-3 x 0.5 m"),
    ("music-wire twist spring", (3, 6), "music (spring-steel) wire 0.7 / 0.8 / 0.9 / 1.0 mm, wind on a mandrel"),
    ("fold cable", (3, 8), "push-pull cable: 0.8 mm steel inner in a PTFE or nylon sleeve"),
    ("wrist pivot pin", (1, 3), "3 mm steel dowel or silver steel"),
    ("MR128ZZ", (2, 6), "8 x 12 x 3.5 mm"),
    ("incidence servo", (10, 24), "9 g class digital metal-gear servo, >= 2 kg cm at 6 V, >= 0.10 s/60 deg"),
    ("incidence link", (1, 3), "1 mm steel wire Z-bend or ball links"),
    ("MR85ZZ yoke", (1, 4), "5 x 8 x 2.5 mm"),
]


PRINTED_LOC = {
    "gearbox_rear_plate": "gearbox", "gearbox_front_plate": "gearbox", "gear_stage1": "gearbox",
    "gear_output": "gearbox (L + R cranks)", "conrod": "gearbox -> yokes", "yoke": "shoulders (L + R)",
    "spar_horn": "shoulders (L + R)", "shoulder_front_frame": "shoulders (front bearings)",
    "wrist_arm": "wrists (L + R)", "wrist_hand": "wrists (L + R)", "blade_clip_arm": "arm spars",
    "blade_clip_hand": "hand spars", "le_panel_arm": "arm spars", "le_panel_hand": "hand spars",
    "avionics_deck": "fuselage (keel)", "tail_node": "tail (keel end)", "tail_carriage": "tail",
    "tail_fan_slider": "tail", "tail_blade_root": "tail fan pivot", "fin_root": "tail (fin)",
    "shell_nose": "fuselage shell", "shell_mid_upper": "fuselage shell (canopy)",
    "shell_mid_lower": "fuselage shell (belly)", "shell_tail_cone": "fuselage shell",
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
                     "price_band_eur_estimate": "filament"})
    rows.append({"type": "consumable", "item": "Filament", "spec": "PETG ~0.25 kg, LW-PLA ~0.1 kg, "
                 "PA-CF or POM gears optional", "qty": 1, "unit_mass_g": 0, "line_mass_g": 0,
                 "location": "-", "mass_basis": "-", "price_band_eur_estimate": "10-30"})
    return rows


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
    print(f"wrote {path}: {len(rs)} lines, {mass:.1f} g, {lo}-{hi} EUR (estimate)")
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
