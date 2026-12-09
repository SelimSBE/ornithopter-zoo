# Crow hardware: bill of materials

> **Never built or flown.** Masses marked *typical (estimate)* are typical
> values for the generic part class, not weighed parts; *computed* masses
> come from the stated dimensions and material density; printed masses come
> from the CAD volume x density x an FDM wall/infill model
> (`cad/build_mass.py`). **Price bands are rough estimates** in EUR for
> hobby-retail single quantities in 2026, not quotes; no shop, brand or part
> number is implied. Machine-readable version: [BOM.csv](BOM.csv)
> (regenerate with `python -m hardware.crow.calc.bom`).

## Totals

| | mass (g) | price band EUR (estimate) |
|---|---:|---|
| bought parts (44 lines) | 255.0 | 181-443 |
| printed parts (24 parts, 51 pieces) | 217.9 | filament, below |
| consumables (filament) | 0 (inside the printed mass) | 10-30 |
| **total flying mass** | **472.9** | **191-473** |
| model.yaml `mass` | 400 | |
| margin | **-72.9** (over) | |

By group (g): printed 217.9, electronics 73.5, wing 73.3, drivetrain 58.5, actuators 20.5, structure 18.7, tail 10.5.
The full line-by-line budget with each item's position and the centre of
gravity is in `data/mass_budget.json` and DESIGN.md section 10.

Not included in the cost: a 2S LiPo charger, radio transmitter, tools
(BUILD.md 1), spare gears and blades (budget a second set of printed gears,
two spare PET sheets and a spare stage-1 gear).

## Bought parts

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| Brushless outrunner motor | 22xx (2204-2206) class, ~2000 Kv, 2S, 5 mm shaft cut to length, 16/19 mm M3 mount | 1 | 26.00 | 26.0 | gearbox | typical (estimate) | 12-25 |
| Motor pinion | steel spur pinion m0.5 12T, bore to suit motor shaft | 1 | 0.80 | 0.8 | gearbox | typical (estimate) | 2-6 |
| Stage-2 pinion | steel spur pinion m1.0 12T, 5 mm bore, face 14 mm, grub screw | 1 | 2.50 | 2.5 | gearbox | typical (estimate) | 3-8 |
| Intermediate shaft | 5 mm hardened steel (silver steel) rod, 32 mm, one flat | 1 | 4.93 | 4.9 | gearbox | computed | 1-3 |
| Output axles | 5 mm hardened steel rod, 20 mm (pressed into the front plate) | 2 | 3.08 | 6.2 | gearbox | computed | 1-3 |
| Flap hinge stubs | 5 mm hardened steel rod, 12 mm | 4 | 1.85 | 7.4 | gearbox | computed | 1-3 |
| Ball bearing MR105ZZ | 5 x 10 x 4 mm | 2 | 1.30 | 2.6 | gearbox | typical (estimate) | 1-3 |
| Ball bearing MR85ZZ (output gears) | 5 x 8 x 2.5 mm | 4 | 0.60 | 2.4 | gearbox | typical (estimate) | 1-3 |
| Ball bearing 683ZZ (conrod eyes) | 3 x 7 x 3 mm | 4 | 0.60 | 2.4 | gearbox | typical (estimate) | 1-3 |
| Steel pins 3 mm | 3 mm hardened dowel / silver steel, 10 mm (crank, eccentric, lever pins) | 6 | 0.55 | 3.3 | gearbox | computed | 1-3 |
| Hall-effect sensor + magnet | digital Hall switch on a small board, 3 x 1 mm magnet in the left output gear (crank phase / glide park) | 1 | 1.00 | 1.0 | gearbox (front plate, facing the left output gear) | typical (estimate) | 2-5 |
| Glide-lock servo | 2-3 g class sub-micro servo (locks the crank at the glide position) | 1 | 2.50 | 2.5 | gearbox (front plate) | typical (estimate) | 5-12 |
| Keel tube | carbon tube 8 x 6 mm, 184 mm | 1 | 6.27 | 6.3 | fuselage | computed | 4-10 |
| Screws, nuts, spacers | M2 x 6-12 and M3 x 6-8 steel screws, M2 standoffs 9 mm | 1 | 7.00 | 7.0 | fuselage | typical (estimate) | 3-8 |
| Adhesive, tape, zip ties | CA, 5-min epoxy fillets, PET tape, 2 mm zip ties | 1 | 5.00 | 5.0 | fuselage | typical (estimate) | 5-10 |
| Canopy magnets | 3 x 1.5 mm NdFeB discs | 4 | 0.10 | 0.4 | fuselage | typical (estimate) | 1-3 |
| CF tube 8x6 arm spar | buy 1 x 1 m of 8 x 6 mm carbon tube (arm spars + keel) | 2 | 6.84 | 13.7 | wings (L + R) | computed | 6-14 |
| CF tube 5x3 hand spar | buy 1 x 0.5-1 m of 5 x 3 mm carbon tube | 2 | 4.89 | 9.8 | wings (L + R) | computed | 4-10 |
| PET film blade | 1-2 A4 sheets of 25 um clear PET (polyester) film | 16 | 0.39 | 6.3 | wings (L + R) | computed | 3-8 |
| CF rod 1 mm quill | 1 mm carbon rod, 2-3 x 0.5 m | 16 | 0.24 | 3.8 | wings (L + R) | computed | 2-6 |
| music-wire twist spring | music (spring-steel) wire 0.7 / 0.8 / 0.9 / 1.0 mm, wind on a mandrel | 16 | 0.39 | 6.2 | wings (L + R) | computed | 3-6 |
| fold cable (inner + housing) | push-pull cable: 0.8 mm steel inner in a PTFE or nylon sleeve | 2 | 2.00 | 4.0 | wings (L + R) | typical (estimate) | 3-8 |
| 3 mm wrist pivot pin | 3 mm hardened steel pin, 16 mm | 2 | 0.89 | 1.8 | wings (L + R) | computed | from stock above |
| MR128ZZ bearings x2 | 8 x 12 x 3.5 mm | 2 | 2.20 | 4.4 | wings (L + R) | typical (estimate) | 2-6 |
| incidence servo (9 g metal-gear class) | 9 g class digital metal-gear servo, >= 2 kg cm at 6 V, >= 0.10 s/60 deg | 2 | 10.00 | 20.0 | wings (L + R) | typical (estimate) | 10-24 |
| incidence link + clevis | 1 mm steel wire Z-bend or ball links | 2 | 0.50 | 1.0 | wings (L + R) | typical (estimate) | 1-3 |
| MR85ZZ yoke bearings x2 | 5 x 8 x 2.5 mm | 2 | 1.20 | 2.4 | wings (L + R) | typical (estimate) | 1-4 |
| Tail blades: PET film | 25 um PET, 58 x 210 mm | 6 | 0.39 | 2.3 | tail | computed | from stock above |
| Tail blades: CF quill | 1 mm carbon rod | 6 | 0.26 | 1.6 | tail | computed | from stock above |
| Fin film | 25 um PET over a 1.5 mm carbon frame | 1 | 2.06 | 2.1 | tail | computed | from stock above |
| Tail pins | 3 mm steel: pitch hinge 30 mm, fan pivot 20 mm | 1 | 2.77 | 2.8 | tail | computed | 1-3 |
| Elevator servo | 9 g class digital metal-gear servo (>= 2 kg cm): it pitches the whole tail | 1 | 10.00 | 10.0 | tail node (fixed to the keel) | typical (estimate) | 6-15 |
| Rudder servo | 5 g class digital micro servo | 1 | 5.00 | 5.0 | tail carriage (pitches with the tail) | typical (estimate) | 6-15 |
| Tail-fan servo | 2.5-4 g class sub-micro servo | 1 | 3.00 | 3.0 | tail carriage (pitches with the tail) | typical (estimate) | 5-12 |
| Pushrods and clevises | 0.8-1 mm steel wire / 1 mm carbon rod, Z-bends | 3 | 0.60 | 1.8 | tail | typical (estimate) | 2-5 |
| Flight controller | 20 x 20 mm board, ArduPilot-capable F4/F7/H7 MCU, IMU + barometer, >= 6 PWM outputs, 2 UARTs, I2C | 1 | 6.00 | 6.0 | fuselage / deck | typical (estimate) | 25-60 |
| Receiver | 2.4 GHz long-range protocol receiver (ExpressLRS-class), with telemetry | 1 | 2.00 | 2.0 | fuselage / deck | typical (estimate) | 10-20 |
| ESC | single brushless ESC 20-30 A, 2S, current limit settable, no BEC needed | 1 | 6.00 | 6.0 | fuselage / deck | typical (estimate) | 8-20 |
| BEC | 5-6 V 3 A switching regulator for the servos | 1 | 3.00 | 3.0 | fuselage / deck | typical (estimate) | 3-8 |
| GPS + compass | M10-class GNSS module, ~15 x 15 mm, with magnetometer (under the canopy top, aft) | 1 | 5.00 | 5.0 | fuselage / deck | typical (estimate) | 12-25 |
| Airspeed sensor | digital differential-pressure sensor board (I2C), on the deck | 1 | 3.00 | 3.0 | fuselage / deck | typical (estimate) | 10-30 |
| Pitot-static probe | 2 mm pitot-static tube through the nose + 2 silicone tubes | 1 | 1.50 | 1.5 | fuselage / deck | typical (estimate) | 3-10 |
| Battery | LiPo 2S 650 mAh, >= 25C, XT30 | 1 | 38.00 | 38.0 | fuselage / deck | typical (estimate) | 8-15 |
| Wiring + connectors | silicone wire 18-26 AWG, XT30 pair, servo leads | 1 | 8.00 | 8.0 | fuselage / deck | typical (estimate) | 3-8 |

Notes
* The per-blade wing lines (film, quill, twist spring) are merged: 16 =
  8 blades x 2 wings. Blade outlines and spring sizes: DESIGN.md 6.3-6.4.
* *from stock above*: cut from material already listed (the 1 m carbon
  tube, the PET sheets, the 1 mm carbon rod, the 3 mm steel rod).
* Gears for flight: the printed stage-1 and output gears are templates and
  bench parts. For flight buy (or have cut) moulded POM spur gears of the
  same spec (m0.5 96T face 8 with a 5 mm bore; m1.0 42T face 14, 8 mm bore
  for an MR85-pair hub, see DESIGN.md 5.2) or print them in PA-CF, and
  accept the gear-life risk of DESIGN.md 13.3.

## Printed parts

Print settings, orientation, supports, estimated print time and the STL
files: BUILD.md 2 and `print/`. *mirrored = yes*: print one as is and one
`_R` (mirror) STL.

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| gearbox_rear_plate | PETG | 1 | 9.10 | 9.1 | gearbox | CAD volume x density x FDM model | filament |
| gearbox_front_plate | PETG | 1 | 18.49 | 18.5 | gearbox | CAD volume x density x FDM model | filament |
| gear_stage1 | PA (nylon) or PETG | 1 | 5.68 | 5.7 | gearbox | CAD volume x density x FDM model | filament |
| gear_output | POM (bought) or PA/PETG (printed) | 2 | 13.83 | 27.7 | gearbox (L + R cranks) | CAD volume x density x FDM model | filament |
| conrod | PETG | 2 | 3.08 | 6.2 | gearbox -> yokes | CAD volume x density x FDM model | filament |
| yoke | PETG | 2 | 17.57 | 35.1 | shoulders (L + R) | CAD volume x density x FDM model | filament |
| spar_horn | PETG | 2 | 1.74 | 3.5 | shoulders (L + R) | CAD volume x density x FDM model | filament |
| shoulder_front_frame | PETG | 1 | 11.68 | 11.7 | shoulders (front bearings) | CAD volume x density x FDM model | filament |
| wrist_arm | PETG | 2 | 3.22 | 6.4 | wrists (L + R) | CAD volume x density x FDM model | filament |
| wrist_hand | PETG | 2 | 4.06 | 8.1 | wrists (L + R) | CAD volume x density x FDM model | filament |
| blade_clip_arm | PETG | 8 | 0.62 | 5.0 | arm spars | CAD volume x density x FDM model | filament |
| blade_clip_hand | PETG | 8 | 0.55 | 4.4 | hand spars | CAD volume x density x FDM model | filament |
| le_panel_arm | LW-PLA | 2 | 4.09 | 8.2 | arm spars | CAD volume x density x FDM model | filament |
| le_panel_hand | LW-PLA | 2 | 4.52 | 9.0 | hand spars | CAD volume x density x FDM model | filament |
| avionics_deck | PETG | 1 | 11.34 | 11.3 | fuselage (keel) | CAD volume x density x FDM model | filament |
| tail_node | PETG | 1 | 10.00 | 10.0 | tail (keel end) | CAD volume x density x FDM model | filament |
| tail_carriage | PETG | 1 | 11.11 | 11.1 | tail | CAD volume x density x FDM model | filament |
| tail_fan_slider | PETG | 1 | 1.29 | 1.3 | tail | CAD volume x density x FDM model | filament |
| tail_blade_root | PETG | 6 | 0.23 | 1.4 | tail fan pivot | CAD volume x density x FDM model | filament |
| fin_root | PETG | 1 | 0.96 | 1.0 | tail (fin) | CAD volume x density x FDM model | filament |
| shell_nose | LW-PLA | 1 | 5.39 | 5.4 | fuselage shell | CAD volume x density x FDM model | filament |
| shell_mid_upper | LW-PLA | 1 | 5.13 | 5.1 | fuselage shell (canopy) | CAD volume x density x FDM model | filament |
| shell_mid_lower | LW-PLA | 1 | 7.03 | 7.0 | fuselage shell (belly) | CAD volume x density x FDM model | filament |
| shell_tail_cone | LW-PLA | 1 | 5.74 | 5.7 | fuselage shell | CAD volume x density x FDM model | filament |

## Consumables

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| Filament | PETG ~0.25 kg, LW-PLA ~0.1 kg, PA-CF or POM gears optional | 1 | 0.00 | 0.0 | - | - | 10-30 |
