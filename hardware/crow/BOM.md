# Crow hardware: bill of materials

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
| all-up mass (all lines) | 754 g |
| mass target / design budget limit | 740 g / 755 g (-13.9 g to the target, +1.1 g to the cap; DESIGN.md 9) |
| BOM lines | 85 |
| parts cost (estimate) | 344-897 EUR |

By group (g): printed 310.7, drivetrain 177.3, wing 122.0, electronics 89.5, actuators 23.5, structure 19.2, tail 11.6.
The full line-by-line budget with each item's position and the centre of
gravity is in `data/mass_budget.json` and DESIGN.md section 10.

Not included in the cost: a 2S LiPo charger, radio transmitter, tools
(BUILD.md 1), spare gears and blades.

Key bought mechanical parts (the redesign, STRUCTURAL.md):
* flap hinge: 4 x F695ZZ; output gear hubs: 5 x 6800ZZ
  (2 in the left gear, 3 in the right: a front pair in its forward boss; no crank cheeks: overhung crank pins);
  conrod eyes: 4 x F695ZZ; spar roots: 4 x 6800ZZ; intermediate
  shaft: 2 x MR105ZZ;
* output axles: 10 mm steel bored 6 mm, 32.5 mm (left) and
  39 mm (right), fixed in both gearbox plates;
* crank and lever pins: 5 mm hardened dowel; crank pins 20 mm (left) and
  26.5 mm (right: the right conrod runs 6.5 mm further forward);
* spars: 10 x 8 arm (with a 8 x 6 plug
  bonded inside the root), 6 x 4 hand;
* flap-spring cartridge (F1) and stage-1 slip clutch (F11): see the lines below.

## Bought parts

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| Brushless outrunner motor | 2308 class, 1450 Kv, 3S, R ~90 mOhm, 4 mm shaft cut to length, 16/19 mm M3 mount (sized in calc/drivetrain_td.py; datasheet values in materials.SOURCES tmotor_at2308) | 1 | 47.00 | 47.0 | gearbox | datasheet | 25-45 |
| Motor pinion | steel spur pinion m0.5 12T, bore to suit motor shaft | 1 | 0.80 | 0.8 | gearbox | typical (estimate) | 2-6 |
| Stage-2 pinion | steel spur pinion m1.0 12T, 5 mm bore, face 14 mm, grub screw | 1 | 2.50 | 2.5 | gearbox | typical (estimate) | 3-8 |
| Intermediate shaft | 5 mm hardened steel (silver steel) rod, 33.5 mm, two 0.5 mm flats (DD), one e-clip groove (front end flush with the stage-2 pinion) | 1 | 5.16 | 5.2 | gearbox | computed | 1-3 |
| Slip clutch stack (F11) | 2 fibre washers 5.2 x 28 x 0.5, 2 M5 steel washers filed to a DD bore, 3-4 disc springs for 5 mm shaft (set on the bench), 2 e-clips for 5 mm shaft | 1 | 3.00 | 3.0 | gearbox | typical (estimate) | 3-8 |
| Output axle (left, fixed) | 10 mm hardened steel, 32.5 mm, bored 6 mm blind from both ends (solid over x 10.5-21.5), one flat 1.4 mm from the axis over x 11-21 facing the intermediate shaft; through both plates, ending at the gear's front face | 1 | 13.27 | 13.3 | gearbox | computed | 1-3 |
| Output axle (right, fixed) | 10 mm hardened steel, bored 6 mm, 39 mm, through both plates, ending at the gear's (boss's) front face | 1 | 15.39 | 15.4 | gearbox | computed | 1-3 |
| Flap hinge stubs (rear) | 5 mm hardened steel rod, 19 mm | 2 | 2.93 | 5.9 | gearbox | computed | 1-3 |
| Flap hinge stubs (front) | 5 mm hardened steel rod, 15 mm | 2 | 2.31 | 4.6 | gearbox | computed | 1-3 |
| Ball bearing MR105ZZ | 5 x 10 x 4 mm | 2 | 1.30 | 2.6 | gearbox | typical (estimate) | 1-3 |
| Ball bearing 6800ZZ (output gear hubs) | 10 x 19 x 5 mm | 5 | 5.00 | 25.0 | gearbox | catalogue (NSK) | 2-5 |
| Flanged bearing F695ZZ (conrod eyes) | 5 x 13 x 4 mm, flange 15 x 1 | 4 | 2.60 | 10.4 | gearbox | catalogue (NSK) | 1-3 |
| Steel pins 5 mm: crank pins (overhung) | 5 mm hardened dowel, 20 mm (left) + 26.5 mm (right) | 2 | 3.58 | 7.2 | gearbox | computed | 1-3 |
| Steel pins 5 mm: lever pins | 5 mm hardened dowel, 16 mm (left) + 16 mm (right) | 2 | 2.47 | 4.9 | gearbox | computed | 1-3 |
| Steel pins 3 mm | 3 mm hardened dowel, 12 mm (spring-horn pins) | 2 | 0.67 | 1.3 | gearbox | computed | 1-3 |
| Flap-spring cartridge (F1): spring | music-wire compression spring d 2.5, D 16, 10 coils, ends closed and ground (free length 46 mm) | 1 | 19.37 | 19.4 | gearbox | computed | 3-10 |
| Flap-spring cartridge (F1): push-pull rods + washers | steel tube 3.5 x 2.6 mm, 57 mm; 2.5 mm steel rod, 62 mm, M2.5 end; 2 steel washers 18 x 1 mm; collar + cross pins | 1 | 8.61 | 8.6 | gearbox | computed | 4-10 |
| Glide-lock pin | 2 mm steel pin, 12 mm | 1 | 0.30 | 0.3 | gearbox (front plate) | computed | 1-2 |
| Hall-effect sensor + magnet | digital Hall switch on a small board, 3 x 1 mm magnet in the left output gear (crank phase / glide park) | 1 | 1.00 | 1.0 | gearbox (front plate, facing the left output gear) | typical (estimate) | 2-5 |
| Glide-lock servo | 2-3 g class sub-micro servo (locks the crank at the glide position) | 1 | 2.50 | 2.5 | gearbox (front plate) | typical (estimate) | 5-12 |
| Keel tube | carbon tube 8 x 6 mm, 184 mm | 1 | 6.27 | 6.3 | fuselage | computed | 4-10 |
| Screws, nuts, spacers | M2 x 6-12 and M3 x 6-8 steel screws, M2 standoffs 9 mm | 1 | 7.00 | 7.0 | fuselage | typical (estimate) | 3-8 |
| Adhesive, tape, zip ties | CA, 5-min epoxy fillets, PET tape, 2 mm zip ties | 1 | 5.00 | 5.0 | fuselage | typical (estimate) | 5-10 |
| Shell screws | M2 x 6 nylon screws + M2 nylon nuts (shell joints, DESIGN.md 8.1) | 16 | 0.06 | 1.0 | fuselage | computed | 2-4 |
| CF tube 10x8 arm spar | buy 1 x 0.5 m of 10 x 8 mm carbon tube (arm spars) | 2 | 10.17 | 20.3 | wings (L + R) | computed | 6-14 |
| CF tube arm-spar plug | buy 0.5 m of 8 x 6 mm carbon tube (arm-spar plugs; the same tube is the keel) | 2 | 2.86 | 5.7 | wings (L + R) | computed | 3-8 |
| CF tube spar plug arm_end | 8 x 6 mm carbon tube (arm-end plugs, from the arm-spar plug tube) and 0.5 m of 4 x 2 mm carbon tube (hand-spar end plugs) | 2 | 1.19 | 2.4 | wings (L + R) | computed | 3-8 |
| CF tube spar plug hand_root | 8 x 6 mm carbon tube (arm-end plugs, from the arm-spar plug tube) and 0.5 m of 4 x 2 mm carbon tube (hand-spar end plugs) | 2 | 0.54 | 1.1 | wings (L + R) | computed | 3-8 |
| CF tube spar plug hand_end | 8 x 6 mm carbon tube (arm-end plugs, from the arm-spar plug tube) and 0.5 m of 4 x 2 mm carbon tube (hand-spar end plugs) | 2 | 0.44 | 0.9 | wings (L + R) | computed | 3-8 |
| CF tube 6x4 hand spar | buy 1 x 1 m of 6 x 4 mm carbon tube | 2 | 3.04 | 6.1 | wings (L + R) | computed | 4-10 |
| PET film covert | from the blade film sheets | 2 | 0.41 | 0.8 | wings (L + R) | computed | from stock above |
| PET film blade | 1-2 A4 sheets of 25 um clear PET (polyester) film | 16 | 0.42 | 6.8 | wings (L + R) | computed | 3-8 |
| CF rod quill 1.5 mm | 1.5 mm and 2.5 mm carbon rod, 1 m each (2.5 mm: socketed quills of blades 6-8) | 10 | 0.47 | 4.7 | wings (L + R) | computed | 4-10 |
| music-wire twist spring | music (spring-steel) wire 0.8 / 0.9 / 1.0 / 1.1 mm, wind on a mandrel | 10 | 0.79 | 7.9 | wings (L + R) | computed | 3-6 |
| CF rod quill 2.5 mm | 1.5 mm and 2.5 mm carbon rod, 1 m each (2.5 mm: socketed quills of blades 6-8) | 6 | 1.33 | 8.0 | wings (L + R) | computed | 4-10 |
| 6800ZZ bearings x2 | 10 x 19 x 5 mm, 4 pcs | 2 | 10.00 | 20.0 | wings (L + R) | typical (estimate) | 3-8 |
| incidence servo (3.5 kg cm metal-gear class) | 9 g class digital metal-gear servo, >= 2 kg cm at 6 V, >= 0.10 s/60 deg | 2 | 13.00 | 26.0 | wings (L + R) | typical (estimate) | 10-24 |
| incidence link + clevis | 1 mm steel wire Z-bend or ball links | 2 | 0.50 | 1.0 | wings (L + R) | typical (estimate) | 1-3 |
| F695ZZ yoke bearings x2 | 5 x 13 x 4 mm, flange 15 x 1, 4 pcs | 2 | 5.20 | 10.4 | wings (L + R) | typical (estimate) | 3-8 |
| Tail blades: PET film | 25 um PET, 71 x 278 mm (outer pair 12 % shorter) | 6 | 0.52 | 3.1 | tail | computed | from stock above |
| Tail blades: CF quill | 1 mm carbon rod | 6 | 0.31 | 1.9 | tail | computed | from stock above |
| Fin film | 25 um PET over a 1.5 mm carbon frame | 1 | 2.06 | 2.1 | tail | computed | from stock above |
| Tail pins | 3 mm steel: pitch hinge 30 mm, fan pivot 20 mm | 1 | 2.77 | 2.8 | tail | computed | 1-3 |
| Elevator servo | 12-14 g class digital metal-gear servo (>= 3.5 kg cm): it pitches the whole tail | 1 | 13.00 | 13.0 | tail node (fixed to the keel) | typical (estimate) | 6-15 |
| Rudder servo | 5 g class digital micro servo | 1 | 5.00 | 5.0 | tail carriage (pitches with the tail) | typical (estimate) | 6-15 |
| Tail-fan servo | 2.5-4 g class sub-micro servo | 1 | 3.00 | 3.0 | tail carriage (pitches with the tail) | typical (estimate) | 5-12 |
| Pushrods and clevises | 0.8-1 mm steel wire / 1 mm carbon rod, Z-bends | 3 | 0.60 | 1.8 | tail | typical (estimate) | 2-5 |
| Flight controller | 20 x 20 mm board, ArduPilot-capable F4/F7/H7 MCU, IMU + barometer, >= 6 PWM outputs, 2 UARTs, I2C | 1 | 6.00 | 6.0 | fuselage / deck | typical (estimate) | 25-60 |
| Receiver | 2.4 GHz long-range protocol receiver (ExpressLRS-class), with telemetry | 1 | 2.00 | 2.0 | fuselage / deck | typical (estimate) | 10-20 |
| ESC | single brushless ESC 30 A, 2-4S, motor-current limit settable (set 22 A), no BEC needed | 1 | 7.00 | 7.0 | fuselage / deck | typical (estimate) | 8-20 |
| BEC | 5-6 V 3 A switching regulator for the servos | 1 | 3.00 | 3.0 | fuselage / deck | typical (estimate) | 3-8 |
| GPS + compass | M10-class GNSS module, ~15 x 15 mm, with magnetometer (under the canopy top, above the keel) | 1 | 5.00 | 5.0 | fuselage / deck | typical (estimate) | 12-25 |
| Airspeed sensor | digital differential-pressure sensor board (I2C), on the deck | 1 | 3.00 | 3.0 | fuselage / deck | typical (estimate) | 10-30 |
| Pitot-static probe | 2 mm pitot-static tube through the nose + 2 silicone tubes | 1 | 1.50 | 1.5 | fuselage / deck | typical (estimate) | 3-10 |
| Battery | flat LiPo 3S 600 mAh 120C, XT30 lead, 74 x 24 x 12 mm (maker's mass +/- 5 g) | 1 | 53.00 | 53.0 | fuselage / deck | maker's data | 8-15 |
| Wiring + connectors | silicone wire 18-26 AWG, XT30 pair, servo leads | 1 | 8.00 | 8.0 | fuselage / deck | typical (estimate) | 3-8 |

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

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| gearbox_rear_plate | G10 | 1 | 10.14 | 10.1 | gearbox | CAD volume x density x FDM model | 5-15 |
| gearbox_front_plate | CF-plate | 1 | 13.19 | 13.2 | gearbox | CAD volume x density x FDM model | 5-15 |
| gear_stage1 | AL-7075 | 1 | 10.87 | 10.9 | gearbox | CAD volume x density x FDM model | 10-30 |
| stub_boss_rear | AL-6061 | 2 | 2.97 | 5.9 | gearbox front plate (rear hinge stubs) | CAD volume x density x FDM model | 10-30 |
| gear_output | AL-7075 | 2 | 25.83 | 51.7 | gearbox (L + R cranks) | CAD volume x density x FDM model | 10-30 |
| conrod | AL-7075 | 2 | 9.32 | 18.6 | gearbox -> yokes | CAD volume x density x FDM model | 10-30 |
| yoke | AL-7075 | 2 | 34.39 | 68.8 | shoulders (L + R) | CAD volume x density x FDM model | 10-30 |
| cartridge_cap | AL-7075 | 2 | 0.56 | 1.1 | flap-spring cartridge eye ends (shoulders) | CAD volume x density x FDM model | 10-30 |
| spar_horn | PA-CF | 2 | 2.49 | 5.0 | shoulders (L + R) | CAD volume x density x FDM model | filament |
| shoulder_front_frame | CF-plate | 1 | 8.03 | 8.0 | shoulders (front bearings) | CAD volume x density x FDM model | 5-15 |
| stub_boss_front | AL-6061 | 2 | 2.12 | 4.2 | shoulder front frame (front stubs) | CAD volume x density x FDM model | 10-30 |
| spar_splice | AL-7075 | 2 | 6.35 | 12.7 | spar bend (L + R, fixed) | CAD volume x density x FDM model | 10-30 |
| spar_end_fitting | AL-7075 | 2 | 4.30 | 8.6 | spar ends (L + R, quills of blades 6-8) | CAD volume x density x FDM model | 10-30 |
| blade_clip_arm | PA-CF | 2 | 2.40 | 4.8 | arm spars | CAD volume x density x FDM model | filament |
| blade_clip_hand | PA-CF | 2 | 0.58 | 1.2 | hand spars (blade 5) | CAD volume x density x FDM model | filament |
| le_panel_arm | LW-PLA | 2 | 6.28 | 12.6 | arm spars | CAD volume x density x FDM model | filament |
| le_panel_hand | LW-PLA | 2 | 4.26 | 8.5 | hand spars | CAD volume x density x FDM model | filament |
| avionics_deck | PETG | 1 | 11.47 | 11.5 | fuselage (keel) | CAD volume x density x FDM model | filament |
| tail_node | PETG | 1 | 9.36 | 9.4 | tail (keel end) | CAD volume x density x FDM model | filament |
| tail_carriage | PETG | 1 | 9.45 | 9.4 | tail | CAD volume x density x FDM model | filament |
| tail_fan_slider | PETG | 1 | 1.30 | 1.3 | tail | CAD volume x density x FDM model | filament |
| tail_blade_root | PA-CF | 6 | 0.23 | 1.4 | tail fan pivot | CAD volume x density x FDM model | filament |
| fin_root | PETG | 1 | 0.94 | 0.9 | tail (fin) | CAD volume x density x FDM model | filament |
| shell_nose | LW-PLA | 1 | 5.26 | 5.3 | fuselage shell | CAD volume x density x FDM model | filament |
| shell_mid_upper | LW-PLA | 1 | 8.68 | 8.7 | fuselage shell (canopy) | CAD volume x density x FDM model | filament |
| shell_mid_lower | LW-PLA | 1 | 10.28 | 10.3 | fuselage shell (belly) | CAD volume x density x FDM model | filament |
| shell_tail_upper | LW-PLA | 1 | 3.18 | 3.2 | fuselage shell (tail) | CAD volume x density x FDM model | filament |
| shell_tail_lower | LW-PLA | 1 | 3.49 | 3.5 | fuselage shell (battery hatch) | CAD volume x density x FDM model | filament |

## Consumables

| item | spec | qty | unit g | line g | location | mass basis | price band EUR (est.) |
|---|---|---:|---:|---:|---|---|---|
| Filament | PETG ~0.15 kg, PA-CF ~0.2 kg, LW-PLA ~0.1 kg | 1 | 0.00 | 0.0 | - | - | 10-30 |
